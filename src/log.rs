//! The run log: one JSON object per line in .localhand/runs/<time>.jsonl,
//! so every step of every run can be read back later.

use anyhow::Result;
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Log {
    path: PathBuf,
    file: File,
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
        Ok(Log { path, file })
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
    }
}
