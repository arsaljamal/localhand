//! The run log: one JSON object per line in .localhand/runs/<time>.jsonl,
//! so every step of every run can be read back later.

use anyhow::Result;
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Log {
    path: PathBuf,
    file: File,
    /// Also sends every event here, for a live view such as the desktop app.
    sink: Option<Sender<Value>>,
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

impl Log {
    pub fn create(root: &Path) -> Result<Log> {
        let dir = root.join(".localhand").join("runs");
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{}.jsonl", now_ms()));
        let file = OpenOptions::new()
            .create_new(true)
            .append(true)
            .open(&path)?;
        Ok(Log {
            path,
            file,
            sink: None,
        })
    }

    /// Sends a copy of every event to `sink` as well as the file.
    pub fn with_sink(mut self, sink: Sender<Value>) -> Log {
        self.sink = Some(sink);
        self
    }

    /// Adds one event to an existing run log, such as feedback given after
    /// the run ended.
    pub fn append(path: &Path, kind: &str, mut data: Value) -> Result<()> {
        if let Some(obj) = data.as_object_mut() {
            obj.insert("kind".into(), json!(kind));
            obj.insert("at_ms".into(), json!(now_ms() as u64));
        }
        let mut f = OpenOptions::new().append(true).open(path)?;
        writeln!(f, "{data}")?;
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Writes one event. A failed write must not stop the run, so it only warns.
    pub fn event(&mut self, kind: &str, mut data: Value) {
        if let Some(obj) = data.as_object_mut() {
            obj.insert("kind".into(), json!(kind));
            obj.insert("at_ms".into(), json!(now_ms() as u64));
        }
        if let Err(e) = writeln!(self.file, "{data}") {
            eprintln!("localhand: could not write the run log: {e}");
        }
        if let Some(s) = &self.sink {
            let _ = s.send(data);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedback_is_added_to_the_run() {
        let dir = tempfile::tempdir().unwrap();
        let mut log = Log::create(dir.path()).unwrap();
        log.event("task", json!({"task": "x"}));
        let path = log.path().to_path_buf();
        drop(log);
        Log::append(
            &path,
            "feedback",
            json!({"rating": "down", "correction": "better"}),
        )
        .unwrap();
        let lines: Vec<Value> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1]["kind"], "feedback");
        assert_eq!(lines[1]["correction"], "better");
    }
}
