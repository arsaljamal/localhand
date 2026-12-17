//! Fixes names that speech-to-text gets wrong. A word is replaced only when it
//! is not an English word (per the system dictionary), starts with the same
//! letter as one of our words, and is spelled close to it: "Lachlven" becomes
//! "localhand", while real words such as "lord" are never touched.

use std::collections::HashSet;
use std::sync::LazyLock;

/// Words we expect to hear, with their correct spelling.
pub const VOCABULARY: &[&str] = &[
    "Claude",
    "localhand",
    "repovet",
    "grasp",
    "aisle",
    "Drill Down",
    "Rust",
    "GitHub",
    "LinkedIn",
    "Ollama",
    "Qwen",
    "Arsal",
    "Whisper",
];

static ENGLISH: LazyLock<HashSet<String>> = LazyLock::new(|| {
    std::fs::read_to_string("/usr/share/dict/words")
        .map(|t| t.lines().map(|w| w.trim().to_lowercase()).collect())
        .unwrap_or_default()
});

fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cur = row[j + 1];
            row[j + 1] = (row[j + 1] + 1)
                .min(row[j] + 1)
                .min(prev + usize::from(ca != *cb));
            prev = cur;
        }
    }
    row[b.len()]
}

/// The vocabulary word this unknown word was probably meant to be.
fn closest(word: &str, extra: &[String]) -> Option<String> {
    let w = word.to_lowercase();
    // Without a dictionary we cannot tell a misheard name from a real word,
    // so nothing is changed (only split names are joined, in `correct`).
    if ENGLISH.is_empty() || w.chars().count() < 4 || ENGLISH.contains(&w) {
        return None;
    }
    let all = VOCABULARY
        .iter()
        .map(|s| s.to_string())
        .chain(extra.iter().cloned());
    let mut best: Option<(f32, String)> = None;
    for v in all.filter(|v| !v.contains(' ')) {
        let lv = v.to_lowercase();
        if lv == w {
            return Some(v);
        }
        if lv.chars().next() != w.chars().next() {
            continue;
        }
        let ratio = distance(&w, &lv) as f32 / w.chars().count().max(lv.chars().count()) as f32;
        if ratio <= 0.6 && best.as_ref().is_none_or(|(r, _)| ratio < *r) {
            best = Some((ratio, v));
        }
    }
    best.map(|(_, v)| v)
}

/// Corrects misheard names in a transcript. `extra` adds words of your own.
pub fn correct(text: &str, extra: &[String]) -> String {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let split = |t: &str| {
            let start = t.find(|c: char| c.is_alphanumeric()).unwrap_or(t.len());
            let end = t
                .rfind(|c: char| c.is_alphanumeric())
                .map(|e| e + t[e..].chars().next().unwrap().len_utf8())
                .unwrap_or(start);
            (
                t[..start].to_string(),
                t[start..end].to_string(),
                t[end..].to_string(),
            )
        };
        // "local hand" -> "localhand": two words that join into one of ours.
        if i + 1 < tokens.len() {
            let (pre, a, _) = split(tokens[i]);
            let (_, b, post) = split(tokens[i + 1]);
            let joined = format!("{a}{b}").to_lowercase();
            let all = VOCABULARY
                .iter()
                .map(|s| s.to_string())
                .chain(extra.iter().cloned());
            if let Some(v) = all.into_iter().find(|v| v.to_lowercase() == joined) {
                out.push(format!("{pre}{v}{post}"));
                i += 2;
                continue;
            }
        }
        let (pre, core, post) = split(tokens[i]);
        match closest(&core, extra) {
            Some(v) => out.push(format!("{pre}{v}{post}")),
            None => out.push(tokens[i].to_string()),
        }
        i += 1;
    }
    out.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixes_misheard_names() {
        if ENGLISH.is_empty() {
            eprintln!("no /usr/share/dict/words on this machine: spelling fixes are off by design");
            assert_eq!(correct("my Lachlven folder", &[]), "my Lachlven folder");
            assert_eq!(
                correct("open local hand please", &[]),
                "open localhand please"
            );
            return;
        }
        assert_eq!(
            correct("What files are in my Lachlven project folder?", &[]),
            "What files are in my localhand project folder?"
        );
        assert_eq!(correct("run repovat on it", &[]), "run repovet on it");
        assert_eq!(correct("is olama running", &[]), "is Ollama running");
        assert_eq!(
            correct("open local hand please", &[]),
            "open localhand please"
        );
        assert_eq!(correct("hi arsel.", &[]), "hi Arsal.");
    }

    #[test]
    fn leaves_real_words_alone() {
        let s = "the lord clawed at the grasping hands";
        assert_eq!(correct(s, &[]), s);
        assert_eq!(correct("I am fine, thanks", &[]), "I am fine, thanks");
    }

    #[test]
    fn learns_extra_words() {
        if ENGLISH.is_empty() {
            return;
        }
        assert_eq!(
            correct("open Hungrybox", &["HungryBox".into()]),
            "open HungryBox"
        );
    }
}
