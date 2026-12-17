//! Tokenizes each line of a JSON-lines file of strings with our tokenizer,
//! reading the vocabulary from an Ollama model, and prints JSON lines of ids.
//!     cargo run --release --example tokenize -- qwen3:8b corpus.jsonl > ours.jsonl

use localhand::engine::{gguf, tokenizer::Tokenizer};
use std::io::{BufRead, Write};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let t0 = Instant::now();
    let g = gguf::Gguf::open(&gguf::ollama_model_path(&args[1])?)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let load = t0.elapsed();
    let texts: Vec<String> = std::io::BufReader::new(std::fs::File::open(&args[2])?)
        .lines()
        .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
        .collect();
    let t1 = Instant::now();
    let all: Vec<Vec<u32>> = texts.iter().map(|t| tok.encode(t)).collect();
    let took = t1.elapsed();
    let mut out = std::io::stdout().lock();
    for ids in &all {
        writeln!(out, "{}", serde_json::to_string(ids)?)?;
    }
    let tokens: usize = all.iter().map(|v| v.len()).sum();
    let round_trip = texts
        .iter()
        .zip(&all)
        .filter(|(t, ids)| tok.decode(ids) == **t)
        .count();
    eprintln!(
        "vocab {} · load {:.2}s · {} texts, {} tokens in {:.3}s ({:.0} tokens/s) · decode round-trips {}/{}",
        tok.vocab_size(),
        load.as_secs_f64(),
        texts.len(),
        tokens,
        took.as_secs_f64(),
        tokens as f64 / took.as_secs_f64(),
        round_trip,
        texts.len()
    );
    Ok(())
}
