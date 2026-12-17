//! The model's weights, read straight from the GGUF file through a memory
//! map: nothing is copied until a tensor is used, and the operating system
//! keeps the hot parts in RAM. Most weights are stored compressed
//! ("quantised") in blocks of 256 numbers; `dequantise` turns a block back
//! into ordinary f32 numbers.

use super::gguf::{Gguf, TensorInfo};
use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use std::path::Path;

/// GGUF data types this engine reads (ggml's numbering).
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_K: u32 = 12;
pub const Q6_K: u32 = 14;

/// Numbers per block for the K-quant formats.
const QK: usize = 256;

/// (numbers per block, bytes per block) for a data type.
fn block_shape(kind: u32) -> Result<(usize, usize)> {
    Ok(match kind {
        F32 => (1, 4),
        F16 => (1, 2),
        // d, dmin (f16 each), 12 bytes of 6-bit scales and mins, 128 bytes of 4-bit values
        Q4_K => (QK, 2 + 2 + 12 + QK / 2),
        // 128 bytes low 4 bits, 64 bytes high 2 bits, 16 i8 scales, d (f16)
        Q6_K => (QK, QK / 2 + QK / 4 + QK / 16 + 2),
        other => bail!("data type {other} is not supported yet"),
    })
}

pub struct Weights {
    pub gguf: Gguf,
    map: Mmap,
}

/// One tensor: its description and its raw bytes inside the map.
pub struct Tensor<'a> {
    pub info: &'a TensorInfo,
    pub bytes: &'a [u8],
}

impl Weights {
    pub fn open(path: &Path) -> Result<Weights> {
        let gguf = Gguf::open(path)?;
        let file = std::fs::File::open(path)?;
        // Safety: the file is a model blob that nothing writes to while we run.
        let map = unsafe { Mmap::map(&file)? };
        Ok(Weights { gguf, map })
    }

    pub fn tensor(&self, name: &str) -> Result<Tensor<'_>> {
        let info = self
            .gguf
            .tensors
            .iter()
            .find(|t| t.name == name)
            .with_context(|| format!("the model has no tensor {name}"))?;
        let (per_block, block_bytes) = block_shape(info.kind)?;
        let n = info.dims.iter().product::<u64>() as usize;
        anyhow::ensure!(
            n.is_multiple_of(per_block),
            "{name} does not fill whole blocks"
        );
        let start = (self.gguf.data_start + info.offset) as usize;
        let end = start + n / per_block * block_bytes;
        let bytes = self
            .map
            .get(start..end)
            .with_context(|| format!("{name} runs past the end of the file"))?;
        Ok(Tensor { info, bytes })
    }
}

impl Tensor<'_> {
    pub fn len(&self) -> usize {
        self.info.dims.iter().product::<u64>() as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Length of one row (the first dimension; GGUF lists the fastest one first).
    pub fn row_len(&self) -> usize {
        self.info.dims[0] as usize
    }

    /// The whole tensor as f32 numbers.
    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.len()];
        dequantise(self.info.kind, self.bytes, &mut out).expect("checked in Weights::tensor");
        out
    }

    /// One row as f32 numbers, e.g. one word's embedding.
    pub fn row(&self, i: usize) -> Result<Vec<f32>> {
        let n = self.row_len();
        let (per_block, block_bytes) = block_shape(self.info.kind)?;
        anyhow::ensure!(n.is_multiple_of(per_block), "rows do not fill whole blocks");
        let row_bytes = n / per_block * block_bytes;
        let bytes = self
            .bytes
            .get(i * row_bytes..(i + 1) * row_bytes)
            .context("row out of range")?;
        let mut out = vec![0f32; n];
        dequantise(self.info.kind, bytes, &mut out)?;
        Ok(out)
    }
}

/// Raw bytes of one data type to f32 numbers. `out.len()` sets how many.
pub fn dequantise(kind: u32, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    match kind {
        F32 => {
            for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*b);
            }
        }
        F16 => {
            for (o, b) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = f16(b);
            }
        }
        Q4_K => {
            let blocks = bytes.as_chunks::<144>().0;
            for (o, b) in out.as_chunks_mut::<QK>().0.iter_mut().zip(blocks) {
                q4_k_block(b, o);
            }
        }
        Q6_K => {
            let blocks = bytes.as_chunks::<210>().0;
            for (o, b) in out.as_chunks_mut::<QK>().0.iter_mut().zip(blocks) {
                q6_k_block(b, o);
            }
        }
        other => bail!("data type {other} is not supported yet"),
    }
    Ok(())
}

/// IEEE half precision (2 bytes, little-endian) to f32.
fn f16(b: &[u8]) -> f32 {
    let h = u16::from_le_bytes([b[0], b[1]]) as u32;
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let man = h & 0x3ff;
    match exp {
        // Zero and subnormals: man * 2^-24, exact in f32.
        0 => f32::from_bits(sign | ((man as f32) * 2f32.powi(-24)).to_bits()),
        31 => f32::from_bits(sign | 0x7f80_0000 | (man << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (man << 13)),
    }
}

/// Q4_K: 8 groups of 32 numbers. Each group has a 6-bit scale and a 6-bit
/// minimum; a number is `d * scale * q - dmin * min` with q in 0..16.
fn q4_k_block(b: &[u8], out: &mut [f32]) {
    let d = f16(&b[0..2]);
    let dmin = f16(&b[2..4]);
    let scales = &b[4..16];
    let qs = &b[16..144];
    let scale_min = |j: usize| -> (f32, f32) {
        let (sc, m) = if j < 4 {
            (scales[j] & 63, scales[j + 4] & 63)
        } else {
            (
                (scales[j + 4] & 0xf) | ((scales[j - 4] >> 6) << 4),
                (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
            )
        };
        (d * sc as f32, dmin * m as f32)
    };
    // Each 32 bytes of qs hold two groups: low nibbles, then high nibbles.
    for (chunk, (q, o)) in qs
        .as_chunks::<32>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<64>().0)
        .enumerate()
    {
        let (d1, m1) = scale_min(2 * chunk);
        let (d2, m2) = scale_min(2 * chunk + 1);
        for l in 0..32 {
            o[l] = d1 * (q[l] & 0xf) as f32 - m1;
            o[l + 32] = d2 * (q[l] >> 4) as f32 - m2;
        }
    }
}

/// Q6_K: 16 groups of 16 numbers with an i8 scale each; a number is
/// `d * scale * (q - 32)` with q in 0..64, its 6 bits split 4 + 2.
fn q6_k_block(b: &[u8], out: &mut [f32]) {
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc = &b[192..208];
    let d = f16(&b[208..210]);
    for half in 0..2 {
        let ql = &ql[half * 64..];
        let qh = &qh[half * 32..];
        let sc = &sc[half * 8..];
        let o = &mut out[half * 128..];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            let s = |k: usize| d * (sc[is + k] as i8) as f32;
            o[l] = s(0) * q1 as f32;
            o[l + 32] = s(2) * q2 as f32;
            o[l + 64] = s(4) * q3 as f32;
            o[l + 96] = s(6) * q4 as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_precision() {
        let h = |v: u16| f16(&v.to_le_bytes());
        assert_eq!(h(0x3c00), 1.0);
        assert_eq!(h(0xc000), -2.0);
        assert_eq!(h(0x3555), 0.333_251_95);
        assert_eq!(h(0x0001), 5.960_464_5e-8); // smallest subnormal
        assert_eq!(h(0x8000), -0.0);
        assert!(h(0x7c00).is_infinite());
    }

    /// A Q4_K block built by hand: d = 1, dmin = 0.5, group 0 has scale 2 and
    /// min 3, and every 4-bit value is 5 (low) or 7 (high).
    #[test]
    fn q4_k_by_hand() {
        let mut b = vec![0u8; 144];
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        b[4] = 2; // scale of group 0
        b[8] = 3; // min of group 0
        b[5] = 4; // scale of group 1
        b[9] = 1; // min of group 1
        for q in &mut b[16..48] {
            *q = 5 | (7 << 4);
        }
        let mut out = [0f32; 256];
        dequantise(Q4_K, &b, &mut out).unwrap();
        assert_eq!(out[0], 2.0 * 5.0 - 0.5 * 3.0);
        assert_eq!(out[32], 4.0 * 7.0 - 0.5 * 1.0);
        assert_eq!(out[64], 0.0);
    }

    /// A Q6_K block: d = 0.5, scale of group 0 is -3, first value q = 40.
    #[test]
    fn q6_k_by_hand() {
        let mut b = vec![0u8; 210];
        b[0] = 40 & 0xf;
        b[128] = (40 >> 4) & 3;
        b[192] = (-3i8) as u8;
        b[208..210].copy_from_slice(&0x3800u16.to_le_bytes());
        let mut out = [0f32; 256];
        dequantise(Q6_K, &b, &mut out).unwrap();
        assert_eq!(out[0], 0.5 * -3.0 * (40 - 32) as f32);
    }
}
