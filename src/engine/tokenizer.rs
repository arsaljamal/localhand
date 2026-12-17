//! The tokenizer: turns text into the numbered pieces (tokens) a model reads,
//! and back. Qwen uses byte-level BPE, built here from the vocabulary and
//! merge rules stored in the model's GGUF file:
//!
//! 1. Special markers such as `<|im_start|>` are cut out first and become one
//!    token each.
//! 2. The rest is normalised (Unicode NFC) and split into pre-tokens by a
//!    pattern (words, single digits, punctuation runs, whitespace).
//! 3. Each pre-token's UTF-8 bytes are mapped to printable characters, then
//!    neighbouring pieces are merged in the order of the merge rules until no
//!    rule applies. Each final piece is looked up in the vocabulary.

use super::gguf::Gguf;
use anyhow::{Context, Result};
use fancy_regex::Regex;
use std::collections::HashMap;
use std::sync::Mutex;
use unicode_normalization::UnicodeNormalization;

/// Qwen2/Qwen3's pre-tokenizer pattern (from its tokenizer.json).
const QWEN2_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    pieces: Vec<String>,
    ids: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    /// Special markers, longest first, so `<|im_start|>` wins over shorter ones.
    specials: Vec<(String, u32)>,
    split: Regex,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

/// GPT-2's map from each byte to a printable character, so every byte
/// sequence can be written as text in the vocabulary.
fn byte_chars() -> [char; 256] {
    let mut printable: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut out = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let c = if printable.contains(&b) {
            b
        } else {
            extra += 1;
            255 + extra
        };
        out[b as usize] = char::from_u32(c).unwrap();
    }
    printable.clear();
    out
}

impl Tokenizer {
    /// Builds the tokenizer from a GGUF model file's metadata.
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        let pre = g
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        anyhow::ensure!(
            pre == "qwen2",
            "only the qwen2 pre-tokenizer is supported so far, this model uses {pre:?}"
        );
        let strings = |key: &str| -> Result<Vec<String>> {
            Ok(g.get(key)
                .and_then(|v| v.as_array())
                .with_context(|| format!("the model has no {key}"))?
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect())
        };
        let pieces = strings("tokenizer.ggml.tokens")?;
        let merges = strings("tokenizer.ggml.merges")?;
        let types: Vec<u64> = g
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect())
            .unwrap_or_default();
        Ok(Self::new(pieces, &merges, &types))
    }

    /// `types`: 1 normal, 3 control, 4 user-defined (3 and 4 are special markers).
    pub fn new(pieces: Vec<String>, merges: &[String], types: &[u64]) -> Tokenizer {
        let ids: HashMap<String, u32> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.clone(), i as u32))
            .collect();
        let ranks = merges
            .iter()
            .enumerate()
            .filter_map(|(i, m)| {
                m.split_once(' ')
                    .map(|(a, b)| ((a.to_string(), b.to_string()), i))
            })
            .collect();
        let mut specials: Vec<(String, u32)> = types
            .iter()
            .enumerate()
            .filter(|(_, t)| **t == 3 || **t == 4)
            .map(|(i, _)| (pieces[i].clone(), i as u32))
            .filter(|(p, _)| !p.is_empty())
            .collect();
        specials.sort_by_key(|(p, _)| std::cmp::Reverse(p.len()));
        let byte_to_char = byte_chars();
        let char_to_byte = byte_to_char
            .iter()
            .enumerate()
            .map(|(b, c)| (*c, b as u8))
            .collect();
        Tokenizer {
            pieces,
            ids,
            ranks,
            specials,
            split: Regex::new(QWEN2_SPLIT).expect("valid pattern"),
            byte_to_char,
            char_to_byte,
            cache: Mutex::new(HashMap::new()),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Text to token ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        let mut rest = text;
        while !rest.is_empty() {
            // The earliest special marker in the rest of the text.
            let next = self
                .specials
                .iter()
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|at| (at, s.len(), *id)))
                .min_by_key(|(at, len, _)| (*at, std::cmp::Reverse(*len)));
            match next {
                Some((at, len, id)) => {
                    self.encode_plain(&rest[..at], &mut out);
                    out.push(id);
                    rest = &rest[at + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let text: String = text.nfc().collect();
        for m in self.split.find_iter(&text).flatten() {
            let word = m.as_str();
            if let Some(ids) = self.cache.lock().unwrap().get(word) {
                out.extend(ids);
                continue;
            }
            let ids = self.bpe(word);
            out.extend(&ids);
            self.cache.lock().unwrap().insert(word.to_string(), ids);
        }
    }

    /// Byte-level BPE for one pre-token: start from single byte-characters and
    /// keep merging the neighbouring pair with the lowest rank.
    fn bpe(&self, word: &str) -> Vec<u32> {
        let mut parts: Vec<String> = word
            .bytes()
            .map(|b| self.byte_to_char[b as usize].to_string())
            .collect();
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..parts.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone()))
                    && best.is_none_or(|(br, _)| r < br)
                {
                    best = Some((r, i));
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts[i] = merged;
            parts.remove(i + 1);
        }
        parts
            .iter()
            .map(|p| self.ids.get(p).copied().unwrap_or(0))
            .collect()
    }

    /// Token ids back to text.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = vec![];
        for &id in ids {
            let Some(p) = self.pieces.get(id as usize) else {
                continue;
            };
            if self.specials.iter().any(|(_, s)| *s == id) {
                bytes.extend(p.as_bytes());
                continue;
            }
            for c in p.chars() {
                match self.char_to_byte.get(&c) {
                    Some(b) => bytes.push(*b),
                    None => bytes.extend(c.to_string().as_bytes()),
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny vocabulary: bytes for "h", "e", "l", "o", " ", plus merges that
    /// build "hello" and " hello", and one special marker.
    fn tiny() -> Tokenizer {
        let pieces: Vec<String> = [
            "h", "e", "l", "o", "Ġ", "he", "ll", "hell", "hello", "Ġhello", "<|end|>",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let merges: Vec<String> = ["h e", "l l", "he ll", "hell o", "Ġ hello"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let mut types = vec![1u64; pieces.len()];
        types[10] = 3;
        Tokenizer::new(pieces, &merges, &types)
    }

    #[test]
    fn merges_in_rank_order_and_round_trips() {
        let t = tiny();
        assert_eq!(t.encode("hello"), vec![8]);
        assert_eq!(t.encode("hello hello"), vec![8, 9]);
        assert_eq!(t.decode(&t.encode("hello hello")), "hello hello");
    }

    #[test]
    fn special_markers_are_single_tokens() {
        let t = tiny();
        assert_eq!(t.encode("hello<|end|>hello"), vec![8, 10, 8]);
        assert_eq!(t.decode(&[8, 10]), "hello<|end|>");
    }

    #[test]
    fn byte_map_covers_all_bytes_once() {
        let m = byte_chars();
        let unique: std::collections::HashSet<char> = m.iter().copied().collect();
        assert_eq!(unique.len(), 256);
        assert_eq!(m[b' ' as usize], 'Ġ');
        assert_eq!(m[b'A' as usize], 'A');
    }
}

#[cfg(test)]
mod against_qwen3 {
    use super::*;
    use crate::engine::gguf;

    /// Exact ids from the official Qwen3 tokenizer (Hugging Face `tokenizers`
    /// 0.23 with Qwen/Qwen3-8B tokenizer.json). Needs the qwen3:8b model in
    /// Ollama: `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn matches_the_official_tokenizer() {
        let g = gguf::Gguf::open(&gguf::ollama_model_path("qwen3:8b").unwrap()).unwrap();
        let t = Tokenizer::from_gguf(&g).unwrap();
        let cases: &[(&str, &[u32])] = &[
            ("Hello, world!", &[9707, 11, 1879, 0]),
            (
                "localhand runs on my Mac.",
                &[2438, 10661, 8473, 389, 847, 7401, 13],
            ),
            (
                "<|im_start|>user\nWhat is 12 times 7?<|im_end|>",
                &[
                    151644, 872, 198, 3838, 374, 220, 16, 17, 3039, 220, 22, 30, 151645,
                ],
            ),
            ("مرحبا 😀", &[124122, 29825, 124671, 90316]),
            ("  two  spaces", &[220, 1378, 220, 12621]),
        ];
        for (text, ids) in cases {
            assert_eq!(&t.encode(text), ids, "{text:?}");
            assert_eq!(t.decode(ids), *text);
        }
    }
}
