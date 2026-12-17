//! Lists texts whose decode(encode(text)) differs from the text.
use localhand::engine::{gguf, tokenizer::Tokenizer};
use std::io::BufRead;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let tok = Tokenizer::from_gguf(&gguf::Gguf::open(&gguf::ollama_model_path(&a[1])?)?)?;
    for l in std::io::BufReader::new(std::fs::File::open(&a[2])?).lines() {
        let t: String = serde_json::from_str(&l?)?;
        let back = tok.decode(&tok.encode(&t));
        if back != t {
            let nfc: String =
                unicode_normalization::UnicodeNormalization::nfc(t.as_str()).collect();
            println!(
                "same after NFC: {} | {:?}",
                back == nfc,
                t.chars().take(70).collect::<String>()
            );
        }
    }
    Ok(())
}
