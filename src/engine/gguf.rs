//! Reads GGUF, the single-file model format used by llama.cpp and Ollama:
//! a header, a list of key-value metadata (the tokenizer lives here), then
//! the tensor table and the weights. Only what is needed is read.

use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::UInt(v) => Some(*v),
            Value::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        if let Value::Array(a) = self {
            Some(a)
        } else {
            None
        }
    }
}

/// One tensor's name, shape, data type and offset in the file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
}

pub struct Gguf {
    pub version: u32,
    /// Where the weights start in the file; tensor offsets count from here.
    pub data_start: u64,
    pub metadata: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
}

struct R<T: Read>(T, u64);

impl<T: Read> R<T> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.0.read_exact(&mut b)?;
        self.1 += N as u64;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        anyhow::ensure!(n < 1 << 30, "string length {n} is not plausible");
        let mut b = vec![0u8; n];
        self.0.read_exact(&mut b)?;
        self.1 += n as u64;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn value(&mut self, kind: u32) -> Result<Value> {
        Ok(match kind {
            0 => Value::UInt(u8::from_le_bytes(self.bytes()?) as u64),
            1 => Value::Int(i8::from_le_bytes(self.bytes()?) as i64),
            2 => Value::UInt(u16::from_le_bytes(self.bytes()?) as u64),
            3 => Value::Int(i16::from_le_bytes(self.bytes()?) as i64),
            4 => Value::UInt(self.u32()? as u64),
            5 => Value::Int(i32::from_le_bytes(self.bytes()?) as i64),
            6 => Value::Float(f32::from_le_bytes(self.bytes()?) as f64),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let inner = self.u32()?;
                let n = self.u64()? as usize;
                anyhow::ensure!(n < 1 << 28, "array length {n} is not plausible");
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(inner)?);
                }
                Value::Array(v)
            }
            10 => Value::UInt(self.u64()?),
            11 => Value::Int(i64::from_le_bytes(self.bytes()?)),
            12 => Value::Float(f64::from_le_bytes(self.bytes()?)),
            other => bail!("unknown GGUF value type {other}"),
        })
    }
}

impl Gguf {
    /// Reads the header, metadata and tensor table (not the weights).
    pub fn open(path: &Path) -> Result<Gguf> {
        let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::read(BufReader::with_capacity(1 << 20, f))
    }

    pub fn read(r: impl Read) -> Result<Gguf> {
        let mut r = R(r, 0);
        if &r.bytes::<4>()? != b"GGUF" {
            bail!("not a GGUF file");
        }
        let version = r.u32()?;
        anyhow::ensure!(version >= 2, "GGUF version {version} is too old");
        let n_tensors = r.u64()?;
        let n_kv = r.u64()?;
        let mut metadata = HashMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let kind = r.u32()?;
            metadata.insert(key, r.value(kind)?);
        }
        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let kind = r.u32()?;
            let offset = r.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                kind,
                offset,
            });
        }
        let align = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32);
        let data_start = r.1.div_ceil(align) * align;
        Ok(Gguf {
            version,
            data_start,
            metadata,
            tensors,
        })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }
}

/// The weights file of an Ollama model such as "qwen3:8b", found through its manifest.
pub fn ollama_model_path(name: &str) -> Result<PathBuf> {
    let (model, tag) = name.split_once(':').unwrap_or((name, "latest"));
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    let root = std::env::var_os("OLLAMA_MODELS")
        .map(PathBuf::from)
        .unwrap_or(home.join(".ollama/models"));
    let manifest = root
        .join("manifests/registry.ollama.ai/library")
        .join(model)
        .join(tag);
    let m: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&manifest).with_context(|| format!("no Ollama model {name}"))?,
    )?;
    let digest = m["layers"]
        .as_array()
        .and_then(|ls| {
            ls.iter()
                .find(|l| l["mediaType"] == "application/vnd.ollama.image.model")
        })
        .and_then(|l| l["digest"].as_str())
        .context("the manifest has no model layer")?;
    Ok(root.join("blobs").join(digest.replace(':', "-")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny GGUF file written by hand: two metadata entries, one tensor.
    #[test]
    fn reads_a_small_file() {
        let mut b: Vec<u8> = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes()); // tensors
        b.extend(2u64.to_le_bytes()); // metadata
        let s = |b: &mut Vec<u8>, t: &str| {
            b.extend((t.len() as u64).to_le_bytes());
            b.extend(t.as_bytes());
        };
        s(&mut b, "general.name");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "tiny");
        s(&mut b, "tokenizer.ggml.tokens");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        s(&mut b, "a");
        s(&mut b, "b");
        s(&mut b, "token_embd.weight");
        b.extend(2u32.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());

        let g = Gguf::read(&b[..]).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.get("general.name").and_then(|v| v.as_str()), Some("tiny"));
        assert_eq!(
            g.get("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(|a| a.len()),
            Some(2)
        );
        assert_eq!(g.tensors[0].name, "token_embd.weight");
        assert_eq!(g.tensors[0].dims, vec![4, 2]);
        assert_eq!(g.data_start, (b.len() as u64).div_ceil(32) * 32);
    }

    #[test]
    fn rejects_other_files() {
        assert!(Gguf::read(&b"PK\x03\x04 not a model"[..]).is_err());
    }
}
