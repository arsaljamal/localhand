//! Memory in three levels, searched by meaning.
//!
//! - **Today:** every finished task, as a raw event in `events/<date>.jsonl`,
//!   kept for 7 days.
//! - **Daily summaries:** `days/<date>.md`, written by `localhand summarize`.
//! - **Permanent facts:** `learned.md`, written by the `remember` tool.
//!
//! `about-you.md` is the small core that goes into every prompt. Everything
//! else is searched: the question and each memory are turned into vectors by a
//! local embedding model, and only the closest memories go into the prompt,
//! next to the question. Keeping them out of the system prompt keeps its start
//! fixed, so the model can reuse its work on it (measured 12x faster first word).

use crate::memory::Memory;
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// Raw events older than this are deleted.
pub const KEEP_EVENTS_DAYS: i64 = 7;

/// Turns texts into vectors that are close when the meanings are close.
pub trait Embedder {
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

/// nomic-embed-text through Ollama, on this computer.
pub struct OllamaEmbedder {
    pub base_url: String,
    pub model: String,
}

impl Embedder for OllamaEmbedder {
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let url = format!("{}/api/embed", self.base_url.trim_end_matches('/'));
        let v: Value = ureq::post(&url)
            .send_json(json!({"model": self.model, "input": texts, "keep_alive": "30m"}))
            .context("could not reach Ollama for embeddings")?
            .body_mut()
            .read_json()?;
        let out: Vec<Vec<f32>> =
            serde_json::from_value(v.get("embeddings").cloned().unwrap_or(Value::Null))
                .context("Ollama returned no embeddings")?;
        anyhow::ensure!(
            out.len() == texts.len(),
            "expected {} embeddings, got {}",
            texts.len(),
            out.len()
        );
        Ok(out)
    }
}

/// One searchable memory.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub text: String,
    /// fact, summary YYYY-MM-DD, or event YYYY-MM-DD
    pub source: String,
}

/// Days since 1970-01-01 (UTC) for now.
pub fn today() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64 / 86_400)
        .unwrap_or(0)
}

/// "YYYY-MM-DD" for a day number (Howard Hinnant's civil-from-days).
pub fn date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

fn events_dir(m: &Memory) -> PathBuf {
    m.dir.join("events")
}

fn days_dir(m: &Memory) -> PathBuf {
    m.dir.join("days")
}

/// Saves a finished task as today's raw event, and deletes events older than a week.
pub fn record(m: &Memory, task: &str, answer: &str) -> Result<()> {
    let dir = events_dir(m);
    std::fs::create_dir_all(&dir)?;
    let line = json!({"task": task, "answer": answer, "at": SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs()});
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(format!("{}.jsonl", date(today()))))?;
    writeln!(f, "{line}")?;
    prune(m, today());
    Ok(())
}

fn prune(m: &Memory, now: i64) {
    let oldest = date(now - KEEP_EVENTS_DAYS);
    if let Ok(rd) = std::fs::read_dir(events_dir(m)) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.ends_with(".jsonl") && name[..name.len() - 6] < *oldest {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
}

/// Raw events of one day, as "task -> answer" lines.
pub fn events_of(m: &Memory, day: &str) -> Vec<String> {
    let text =
        std::fs::read_to_string(events_dir(m).join(format!("{day}.jsonl"))).unwrap_or_default();
    text.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .map(|v| {
            let s = |k: &str| {
                v.get(k)
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .replace('\n', " ")
            };
            let answer: String = s("answer").chars().take(300).collect();
            format!("asked: {} | answered: {}", s("task"), answer)
        })
        .collect()
}

/// Writes a day's summary.
pub fn save_summary(m: &Memory, day: &str, text: &str) -> Result<PathBuf> {
    std::fs::create_dir_all(days_dir(m))?;
    let p = days_dir(m).join(format!("{day}.md"));
    std::fs::write(&p, format!("# {day}\n{}\n", text.trim()))?;
    Ok(p)
}

/// Everything searchable: facts, daily summaries and the last week's events.
pub fn chunks(m: &Memory) -> Vec<Chunk> {
    let mut out = vec![];
    let facts = std::fs::read_to_string(m.dir.join("learned.md")).unwrap_or_default();
    for l in facts.lines().map(str::trim).filter(|l| l.len() > 2) {
        out.push(Chunk {
            text: l.trim_start_matches("- ").to_string(),
            source: "fact".into(),
        });
    }
    let mut days: Vec<PathBuf> = std::fs::read_dir(days_dir(m))
        .map(|rd| rd.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    days.sort();
    for p in days {
        let day = p
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        for l in std::fs::read_to_string(&p)
            .unwrap_or_default()
            .lines()
            .map(str::trim)
        {
            if l.len() > 2 && !l.starts_with('#') {
                out.push(Chunk {
                    text: l.trim_start_matches("- ").to_string(),
                    source: format!("summary {day}"),
                });
            }
        }
    }
    let now = today();
    for d in (now - KEEP_EVENTS_DAYS)..=now {
        let day = date(d);
        for e in events_of(m, &day) {
            out.push(Chunk {
                text: e,
                source: format!("event {day}"),
            });
        }
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Vectors already computed, keyed by text, so each memory is embedded once.
fn load_cache(m: &Memory) -> HashMap<String, Vec<f32>> {
    std::fs::read_to_string(m.dir.join("index.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

/// The latest `n` events, newest last: search by meaning cannot answer
/// "what did I ask earlier today?", so recent events always come along.
pub fn recent(m: &Memory, n: usize) -> Vec<Chunk> {
    let now = today();
    let mut out = vec![];
    for d in (now - KEEP_EVENTS_DAYS)..=now {
        let day = date(d);
        out.extend(events_of(m, &day).into_iter().map(|e| Chunk {
            text: e,
            source: format!("event {day}"),
        }));
    }
    let skip = out.len().saturating_sub(n);
    out.into_iter().skip(skip).collect()
}

/// The `k` memories closest in meaning to the question.
pub fn relevant(
    m: &Memory,
    embedder: &dyn Embedder,
    question: &str,
    k: usize,
) -> Result<Vec<Chunk>> {
    let all = chunks(m);
    if all.is_empty() {
        return Ok(vec![]);
    }
    let mut cache = load_cache(m);
    let missing: Vec<String> = all
        .iter()
        .map(|c| c.text.clone())
        .filter(|t| !cache.contains_key(t))
        .collect();
    if !missing.is_empty() {
        let docs: Vec<String> = missing
            .iter()
            .map(|t| format!("search_document: {t}"))
            .collect();
        for (t, v) in missing.into_iter().zip(embedder.embed(&docs)?) {
            cache.insert(t, v);
        }
        let keep: HashMap<&String, &Vec<f32>> = cache
            .iter()
            .filter(|(t, _)| all.iter().any(|c| &c.text == *t))
            .collect();
        let _ = std::fs::write(m.dir.join("index.json"), serde_json::to_string(&keep)?);
    }
    let q = embedder
        .embed(&[format!("search_query: {question}")])?
        .remove(0);
    let mut scored: Vec<(f32, &Chunk)> = all
        .iter()
        .map(|c| (cosine(&q, &cache[&c.text]), c))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    Ok(scored.into_iter().take(k).map(|(_, c)| c.clone()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in embedder: one dimension per known word, so tests need no model.
    struct Words;
    impl Embedder for Words {
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            const VOCAB: &[&str] = &[
                "drink",
                "tea",
                "dentist",
                "march",
                "rust",
                "repovet",
                "flight",
                "singapore",
            ];
            Ok(texts
                .iter()
                .map(|t| {
                    let t = t.to_lowercase();
                    VOCAB
                        .iter()
                        .map(|w| if t.contains(w) { 1.0 } else { 0.0 })
                        .collect()
                })
                .collect())
        }
    }

    fn mem() -> (tempfile::TempDir, Memory) {
        let dir = tempfile::tempdir().unwrap();
        let m = Memory {
            dir: dir.path().join("memory"),
            search: None,
        };
        std::fs::create_dir_all(&m.dir).unwrap();
        (dir, m)
    }

    #[test]
    fn dates() {
        assert_eq!(date(0), "1970-01-01");
        assert_eq!(date(20_803), "2026-12-16");
        assert_eq!(date(19_782), "2024-02-29");
    }

    #[test]
    fn levels_are_searched_by_meaning() {
        let (_d, m) = mem();
        std::fs::write(m.dir.join("learned.md"), "- The user's favourite drink is cardamom tea.\n- The user's dentist appointment is in March.\n").unwrap();
        save_summary(&m, "2026-12-15", "- Worked on repovet, a Rust tool.").unwrap();
        record(
            &m,
            "When is my flight to Singapore?",
            "I could not find it.",
        )
        .unwrap();

        let all = chunks(&m);
        let sources: Vec<&str> = all
            .iter()
            .map(|c| c.source.split(' ').next().unwrap())
            .collect();
        assert_eq!(sources, ["fact", "fact", "summary", "event"]);

        let top = relevant(&m, &Words, "what do I like to drink?", 1).unwrap();
        assert!(top[0].text.contains("cardamom tea"), "{top:?}");
        let top = relevant(&m, &Words, "what did I build in Rust?", 1).unwrap();
        assert_eq!(top[0].source, "summary 2026-12-15");
        assert!(m.dir.join("index.json").exists(), "vectors are cached");
        let latest = recent(&m, 3);
        assert_eq!(latest.len(), 1);
        assert!(latest[0].text.contains("flight to Singapore"));
    }

    #[test]
    fn old_events_are_deleted() {
        let (_d, m) = mem();
        let dir = events_dir(&m);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{}.jsonl", date(today() - 30))), "{}\n").unwrap();
        record(&m, "x", "y").unwrap();
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().collect();
        assert_eq!(left.len(), 1, "only today's file should remain");
    }
}
