//! The tools the agent may use. Reading is free; anything that changes the
//! machine (writing a file, running a command) needs a person's approval.
//! File tools only work inside the folder localhand was started in.

use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use crate::model::ToolSpec;

/// Asks a person whether an action may run.
pub trait Approver {
    fn approve(&mut self, action: &str) -> bool;
}

pub fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "remember",
            description: "Save a short fact about the user, their projects or their preferences, for all future conversations. Use it when the user tells you something about themselves or says remember. Write it about the user in the third person, e.g. 'The user's favourite drink is tea.'",
            parameters: json!({"type": "object", "properties": {"note": {"type": "string", "description": "one short sentence"}}, "required": ["note"]}),
        },
        ToolSpec {
            name: "list_dir",
            description: "List files and folders in a folder inside the workspace.",
            parameters: json!({"type": "object", "properties": {"path": {"type": "string", "description": "folder, relative to the workspace; . for the top"}}, "required": ["path"]}),
        },
        ToolSpec {
            name: "read_file",
            description: "Read a text file inside the workspace. Long files are cut; pass start_line to read further on.",
            parameters: json!({"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer", "description": "first line to read, from 1"}}, "required": ["path"]}),
        },
        ToolSpec {
            name: "search",
            description: "Find lines that match a pattern (case-insensitive regular expression) in all text files under a folder. Returns file:line: text. Use it to find something in long files or many files.",
            parameters: json!({"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string", "description": "folder or file to search; . for everything"}}, "required": ["pattern"]}),
        },
        ToolSpec {
            name: "write_file",
            description: "Write a text file inside the workspace. A person must approve it.",
            parameters: json!({"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}),
        },
        ToolSpec {
            name: "run_command",
            description: "Run a shell command in the workspace. A person must approve it. Output is cut to 8,000 characters.",
            parameters: json!({"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}),
        },
    ]
}

/// The result of one tool call, and whether a person said no.
#[derive(Debug, PartialEq)]
pub struct Outcome {
    pub text: String,
    pub is_error: bool,
    pub denied: bool,
}

pub struct Tools<'a> {
    pub root: PathBuf,
    pub approver: &'a mut dyn Approver,
    /// Where `remember` writes; None turns memory off.
    pub memory: Option<crate::memory::Memory>,
}

const MAX_OUTPUT: usize = 8000;
const MAX_HITS: usize = 50;

/// Folders and files that hold keys and passwords; file tools refuse them.
const SECRET_NAMES: &[&str] = &[
    ".ssh",
    ".aws",
    ".gnupg",
    ".config",
    ".kube",
    ".docker",
    ".netrc",
    "Keychains",
    ".git-credentials",
];

impl Tools<'_> {
    pub fn call(&mut self, name: &str, args: &Value) -> Outcome {
        match self.try_call(name, args) {
            Ok(o) => o,
            Err(e) => Outcome {
                text: format!("error: {e:#}"),
                is_error: true,
                denied: false,
            },
        }
    }

    fn try_call(&mut self, name: &str, args: &Value) -> Result<Outcome> {
        let arg = |k: &str| args.get(k).and_then(|v| v.as_str()).map(str::to_string);
        let ok = |text: String| Outcome {
            text,
            is_error: false,
            denied: false,
        };
        let denied = || {
            Outcome { text: "The person did not approve this action. Do not retry it; continue without it or ask for another way.".into(), is_error: true, denied: true }
        };
        match name {
            "list_dir" => {
                let dir = self.inside(&arg("path").unwrap_or_else(|| ".".into()))?;
                let mut names: Vec<String> = std::fs::read_dir(&dir)?
                    .filter_map(|e| e.ok())
                    .filter(|e| e.file_name() != ".localhand") // its own run logs
                    .map(|e| {
                        let n = e.file_name().to_string_lossy().to_string();
                        if e.path().is_dir() { n + "/" } else { n }
                    })
                    .collect();
                names.sort();
                Ok(ok(names.join("\n")))
            }
            "read_file" => {
                let path = self.inside(&arg("path").unwrap_or_default())?;
                let text = std::fs::read_to_string(&path)?;
                let start = args
                    .get("start_line")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1)
                    .max(1) as usize;
                if start == 1 {
                    return Ok(ok(cut(&text)));
                }
                let rest: Vec<&str> = text.lines().skip(start - 1).collect();
                if rest.is_empty() {
                    bail!("the file has only {} lines", text.lines().count());
                }
                Ok(ok(cut(&rest.join("\n"))))
            }
            "search" => {
                let pattern = arg("pattern").unwrap_or_default();
                let re = regex::RegexBuilder::new(&pattern)
                    .case_insensitive(true)
                    .build()?;
                let rel = arg("path").unwrap_or_else(|| ".".into());
                let start = self.inside(&rel)?;
                let mut hits = vec![];
                let mut files = 0;
                self.walk(&start, &mut |path| {
                    let Ok(text) = std::fs::read_to_string(path) else {
                        return; // not text
                    };
                    files += 1;
                    let shown = path
                        .strip_prefix(&self.root)
                        .unwrap_or(path)
                        .display()
                        .to_string();
                    for (i, line) in text.lines().enumerate() {
                        if re.is_match(line) {
                            hits.push(format!("{shown}:{}: {}", i + 1, line.trim()));
                        }
                    }
                });
                if hits.is_empty() {
                    return Ok(ok(format!("no matches in {files} files")));
                }
                let total = hits.len();
                hits.truncate(MAX_HITS);
                let mut text = hits.join("\n");
                if total > MAX_HITS {
                    text.push_str(&format!(
                        "\n… {} more matches; narrow the pattern or the folder",
                        total - MAX_HITS
                    ));
                }
                Ok(ok(cut(&text)))
            }
            "write_file" => {
                let rel = arg("path").unwrap_or_default();
                let path = self.inside(&rel)?;
                let content = arg("content").unwrap_or_default();
                if !self
                    .approver
                    .approve(&format!("write {} ({} bytes)", rel, content.len()))
                {
                    return Ok(denied());
                }
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&path, content)?;
                Ok(ok(format!("wrote {rel}")))
            }
            "run_command" => {
                let cmd = arg("command").unwrap_or_default();
                if cmd.trim().is_empty() {
                    bail!("command is empty");
                }
                if !self.approver.approve(&format!("run: {cmd}")) {
                    return Ok(denied());
                }
                let out = Command::new("sh")
                    .arg("-c")
                    .arg(&cmd)
                    .current_dir(&self.root)
                    .output()?;
                let mut text = format!("exit code {}\n", out.status.code().unwrap_or(-1));
                text.push_str(&String::from_utf8_lossy(&out.stdout));
                text.push_str(&String::from_utf8_lossy(&out.stderr));
                Ok(Outcome {
                    text: cut(&text),
                    is_error: !out.status.success(),
                    denied: false,
                })
            }
            "remember" => {
                let note = arg("note").unwrap_or_default();
                if note.trim().is_empty() {
                    bail!("note is empty");
                }
                let Some(m) = &self.memory else {
                    bail!("memory is turned off")
                };
                m.remember(&note)?;
                Ok(ok(format!("remembered: {}", note.trim())))
            }
            other => bail!("no tool named {other:?}"),
        }
    }

    /// Resolves a path inside the workspace, refusing anything outside it
    /// and folders that hold keys and secrets.
    fn inside(&self, rel: &str) -> Result<PathBuf> {
        let p = Path::new(rel);
        if p.is_absolute() || p.components().any(|c| matches!(c, Component::ParentDir)) {
            bail!("{rel:?} is outside the workspace; use a path relative to it without ..");
        }
        let full = self.root.join(p);
        let secret = full.components().any(|c| {
            let n = c.as_os_str().to_string_lossy();
            SECRET_NAMES.contains(&n.as_ref()) || n == ".env" || n.starts_with(".env.")
        });
        if secret {
            bail!(
                "{rel:?} is in a place that holds keys or secrets; localhand does not open those"
            );
        }
        Ok(full)
    }

    /// Calls `f` for every file under `start`, skipping secrets, hidden
    /// folders (.git, its own logs) and build output.
    fn walk(&self, start: &Path, f: &mut dyn FnMut(&Path)) {
        if start.is_file() {
            return f(start);
        }
        let Ok(entries) = std::fs::read_dir(start) else {
            return;
        };
        let mut entries: Vec<_> = entries.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let name = e.file_name().to_string_lossy().to_string();
            let path = e.path();
            let rel = path
                .strip_prefix(&self.root)
                .unwrap_or(&path)
                .to_string_lossy()
                .to_string();
            if self.inside(&rel).is_err() {
                continue;
            }
            if path.is_dir() {
                if !name.starts_with('.') && !matches!(name.as_str(), "node_modules" | "target") {
                    self.walk(&path, f);
                }
            } else {
                f(&path);
            }
        }
    }
}

fn cut(s: &str) -> String {
    if s.len() <= MAX_OUTPUT {
        return s.to_string();
    }
    let mut end = MAX_OUTPUT;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}\n… (cut, {} more bytes; read on with start_line, or use search)",
        &s[..end],
        s.len() - end
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Always(bool, Vec<String>);
    impl Approver for Always {
        fn approve(&mut self, action: &str) -> bool {
            self.1.push(action.to_string());
            self.0
        }
    }

    #[test]
    fn search_finds_lines_and_skips_secrets() {
        let dir = tempfile::tempdir().unwrap();
        let log: Vec<String> = (1..=400).map(|i| format!("{i} INFO ok")).collect();
        let mut log = log.join("\n");
        log = log.replace("288 INFO ok", "288 ERROR webhook timed out");
        std::fs::create_dir_all(dir.path().join("a/logs")).unwrap();
        std::fs::write(dir.path().join("a/logs/app.log"), &log).unwrap();
        std::fs::write(dir.path().join("a/.env"), "TOKEN=error-secret").unwrap();
        let mut a = Always(true, vec![]);
        let mut t = Tools {
            root: dir.path().into(),
            approver: &mut a,
            memory: None,
        };
        let o = t.call("search", &json!({"pattern": "error"}));
        assert_eq!(o.text, "a/logs/app.log:288: 288 ERROR webhook timed out");
        let o = t.call(
            "read_file",
            &json!({"path": "a/logs/app.log", "start_line": 399}),
        );
        assert_eq!(o.text, "399 INFO ok\n400 INFO ok");
        let o = t.call("search", &json!({"pattern": "secret", "path": "a/.env"}));
        assert!(o.is_error, "{o:?}");
    }

    #[test]
    fn stays_inside_the_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let mut a = Always(true, vec![]);
        let mut t = Tools {
            root: dir.path().into(),
            approver: &mut a,
            memory: None,
        };
        for p in ["../secret", "/etc/passwd", "a/../../b"] {
            let o = t.call("read_file", &json!({"path": p}));
            assert!(
                o.is_error && o.text.contains("outside the workspace"),
                "{p}: {o:?}"
            );
        }
    }

    #[test]
    fn writes_and_commands_need_approval() {
        let dir = tempfile::tempdir().unwrap();
        let mut no = Always(false, vec![]);
        let mut t = Tools {
            root: dir.path().into(),
            approver: &mut no,
            memory: None,
        };
        assert!(
            t.call("write_file", &json!({"path": "x.txt", "content": "hi"}))
                .denied
        );
        assert!(t.call("run_command", &json!({"command": "touch y"})).denied);
        assert!(!dir.path().join("x.txt").exists() && !dir.path().join("y").exists());
        assert_eq!(no.1, vec!["write x.txt (2 bytes)", "run: touch y"]);

        let mut yes = Always(true, vec![]);
        let mut t = Tools {
            root: dir.path().into(),
            approver: &mut yes,
            memory: None,
        };
        assert!(
            !t.call(
                "write_file",
                &json!({"path": "notes/x.txt", "content": "hi"})
            )
            .is_error
        );
        assert_eq!(
            t.call("read_file", &json!({"path": "notes/x.txt"})).text,
            "hi"
        );
        let o = t.call("run_command", &json!({"command": "ls notes"}));
        assert_eq!(o.text, "exit code 0\nx.txt\n");
        assert_eq!(t.call("list_dir", &json!({"path": "."})).text, "notes/");
    }

    #[test]
    fn refuses_secret_places() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".ssh")).unwrap();
        std::fs::write(dir.path().join(".ssh/id_ed25519"), "key").unwrap();
        std::fs::write(dir.path().join(".env"), "TOKEN=x").unwrap();
        let mut yes = Always(true, vec![]);
        let mut t = Tools {
            root: dir.path().into(),
            approver: &mut yes,
            memory: None,
        };
        for p in [".ssh/id_ed25519", ".ssh", ".env"] {
            let tool = if p == ".ssh" { "list_dir" } else { "read_file" };
            let o = t.call(tool, &json!({"path": p}));
            assert!(
                o.is_error && o.text.contains("keys or secrets"),
                "{p}: {o:?}"
            );
        }
    }

    #[test]
    fn remember_writes_a_note_without_approval() {
        let dir = tempfile::tempdir().unwrap();
        let mut no = Always(false, vec![]);
        let memory = crate::memory::Memory {
            dir: dir.path().join("mem"),
            search: None,
        };
        let mut t = Tools {
            root: dir.path().into(),
            approver: &mut no,
            memory: Some(memory.clone()),
        };
        let o = t.call("remember", &json!({"note": "Arsal prefers short answers"}));
        assert!(!o.is_error, "{o:?}");
        assert!(memory.load().contains("Arsal prefers short answers"));
        assert!(no.1.is_empty(), "remembering must not ask");
    }

    #[test]
    fn reading_needs_no_approval() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "data").unwrap();
        let mut no = Always(false, vec![]);
        let mut t = Tools {
            root: dir.path().into(),
            approver: &mut no,
            memory: None,
        };
        assert_eq!(t.call("read_file", &json!({"path": "a.txt"})).text, "data");
        assert!(no.1.is_empty());
    }
}
