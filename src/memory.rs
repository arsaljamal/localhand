//! Memory: short notes about the person, their projects and preferences, kept
//! as markdown files in ~/.localhand/memory and read before every answer.
//! Facts are learned instantly: "remember that I prefer short answers" is a
//! note the next answer already follows.

use anyhow::Result;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// How much memory text goes into each prompt.
const MAX_CHARS: usize = 6000;

#[derive(Clone)]
pub struct Memory {
    pub dir: PathBuf,
    /// Ollama address for searching memory by meaning; None puts all notes
    /// into every prompt instead.
    pub search: Option<String>,
}

impl Memory {
    /// ~/.localhand/memory
    pub fn default_dir() -> PathBuf {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_default();
        home.join(".localhand").join("memory")
    }

    /// The small core that goes into every prompt: about-you.md.
    pub fn core(&self) -> String {
        std::fs::read_to_string(self.dir.join("about-you.md"))
            .unwrap_or_default()
            .trim()
            .to_string()
    }

    /// All notes, oldest file first, cut to a size the model can take.
    pub fn load(&self) -> String {
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return String::new();
        };
        let mut files: Vec<PathBuf> = rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "md"))
            .collect();
        files.sort();
        let mut out = String::new();
        for f in files {
            if let Ok(t) = std::fs::read_to_string(&f) {
                out.push_str(t.trim());
                out.push('\n');
            }
        }
        if out.len() > MAX_CHARS {
            let mut cut = out.len() - MAX_CHARS;
            while !out.is_char_boundary(cut) {
                cut += 1;
            }
            out = format!("(older notes left out)\n{}", &out[cut..]);
        }
        out.trim().to_string()
    }

    /// Adds one note to learned.md, dated.
    pub fn remember(&self, note: &str) -> Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let days = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() / 86_400)
            .unwrap_or(0);
        let line = format!("- {} (day {days})\n", note.trim().replace('\n', " "));
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join("learned.md"))?;
        f.write_all(line.as_bytes())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remembers_and_loads() {
        let dir = tempfile::tempdir().unwrap();
        let m = Memory {
            dir: dir.path().join("memory"),
            search: None,
        };
        assert_eq!(m.load(), "");
        std::fs::create_dir_all(&m.dir).unwrap();
        std::fs::write(m.dir.join("about-you.md"), "# About you\n- Name: Arsal").unwrap();
        m.remember("prefers short answers").unwrap();
        let text = m.load();
        assert!(text.starts_with("# About you"));
        assert!(text.contains("- prefers short answers (day "));
    }

    #[test]
    fn long_memory_is_cut_from_the_old_end() {
        let dir = tempfile::tempdir().unwrap();
        let m = Memory {
            dir: dir.path().into(),
            search: None,
        };
        std::fs::write(
            dir.path().join("a.md"),
            "x".repeat(MAX_CHARS * 2) + "\nnewest",
        )
        .unwrap();
        let t = m.load();
        assert!(t.starts_with("(older notes left out)") && t.ends_with("newest"));
    }
}
