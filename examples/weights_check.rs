//! Dequantises every tensor of a model and prints a fingerprint of each one's
//! exact f32 bits, to compare with bench/weights/reference.py.
//!
//!     cargo run --release --example weights_check -- qwen3:8b > rust.jsonl

use localhand::engine::{gguf, weights::Weights};
use std::time::Instant;

fn fingerprint(v: &[f32]) -> u64 {
    v.iter().enumerate().fold(0u64, |h, (i, x)| {
        let w = (i as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1);
        h.wrapping_add((x.to_bits() as u64).wrapping_mul(w))
    })
}

fn main() -> anyhow::Result<()> {
    let name = std::env::args().nth(1).unwrap_or("qwen3:8b".into());
    let w = Weights::open(&gguf::ollama_model_path(&name)?)?;
    let (mut total, mut secs) = (0usize, 0f64);
    for t in &w.gguf.tensors {
        let tensor = w.tensor(&t.name)?;
        let start = Instant::now();
        let v = tensor.to_f32();
        secs += start.elapsed().as_secs_f64();
        total += v.len();
        println!(
            "{}",
            serde_json::json!({"name": t.name, "kind": t.kind, "n": v.len(), "fp": fingerprint(&v).to_string()})
        );
    }
    eprintln!(
        "{} tensors, {total} numbers, {secs:.1} s dequantising ({:.0} M numbers/s, one core)",
        w.gguf.tensors.len(),
        total as f64 / secs / 1e6
    );
    Ok(())
}
