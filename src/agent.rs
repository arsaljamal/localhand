//! The agent loop: ask the model, run the tools it asks for, repeat until it
//! answers, hits a limit or gets stuck. Every step goes to the run log.

use crate::log::Log;
use crate::model::{Message, Model};
use crate::tools::{Tools, specs};
use serde::Serialize;
use serde_json::json;

const SYSTEM: &str = "You are localhand, a careful assistant running on the user's own computer.
The folder you work in is the user's: their projects, notes and documents are there.
For general questions and conversation (facts, maths, advice), just answer; you do not need tools.
Anything about the user's own things (my projects, my notes, my deadline, what we decided, a bug in my code) is in the files:
look before you answer, starting with list_dir on \".\", and never ask the user where things are before you have looked.
Use search to find a word in many or long files. When notes disagree, the newest one (by date) wins.
Reading and searching are free; writing files and running commands need the user's approval, which the tool asks for.
When the user asks you to change something, make the change with write_file instead of describing it.
If a command fails, read the error and try a corrected command once.
If the user says no to an action, do not repeat it.
Only state what you read in a file or were told; never invent earlier conversations. Finish with a short answer.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stop {
    Done,
    MaxTurns,
    Stuck,
    ModelError,
}

pub struct RunResult {
    pub stop: Stop,
    pub turns: usize,
    pub answer: String,
    pub error: Option<String>,
}

pub struct Limits {
    pub max_turns: usize,
    /// The same tool call this many times in a row ends the run.
    pub max_repeats: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_turns: 20,
            max_repeats: 3,
        }
    }
}

/// Removes chat-template tags a small model sometimes leaks into its answer.
fn clean_answer(text: &str) -> String {
    let mut t = text.to_string();
    for tag in [
        "<tool_response>",
        "</tool_response>",
        "<tool_call>",
        "</tool_call>",
        "<think>",
        "</think>",
    ] {
        t = t.replace(tag, "");
    }
    t.trim().to_string()
}

/// The system prompt: instructions plus the person's memory notes. It is the
/// same for every request until the memory changes, so the model can reuse
/// its work on it (see `Ollama::warm`).
pub fn system_prompt(memory: Option<&crate::memory::Memory>) -> String {
    let mut system = SYSTEM.to_string();
    if let Some(m) = memory {
        system.push_str("\nWhen the user tells you a fact about themselves or asks you to remember something, call remember.");
        // With search on, only the small core is fixed here; the rest is
        // searched per question and sent with it (see recall.rs).
        let notes = if m.search.is_some() {
            m.core()
        } else {
            m.load()
        };
        if !notes.is_empty() {
            system.push_str("\n\nWhat you know about the user (your memory):\n");
            system.push_str(&notes);
        }
    }
    system
}

/// Adds the memories closest in meaning to the task, if search is on.
fn with_memories(memory: Option<&crate::memory::Memory>, task: &str, log: &mut Log) -> String {
    let Some(m) = memory else {
        return task.to_string();
    };
    let Some(url) = &m.search else {
        return task.to_string();
    };
    let embedder = crate::recall::OllamaEmbedder {
        base_url: url.clone(),
        model: "nomic-embed-text".into(),
    };
    let found = crate::recall::relevant(m, &embedder, task, 6).map(|mut found| {
        for c in crate::recall::recent(m, 3) {
            if !found.contains(&c) {
                found.push(c);
            }
        }
        found
    });
    match found {
        Ok(found) if !found.is_empty() => {
            log.event("recall", json!({"memories": found.iter().map(|c| format!("{} ({})", c.text, c.source)).collect::<Vec<_>>()}));
            let lines: Vec<String> = found
                .iter()
                .map(|c| format!("- {} ({})", c.text, c.source))
                .collect();
            format!(
                "{task}\n\n(Possibly relevant notes from your memory; use them only if they help:\n{})",
                lines.join("\n")
            )
        }
        Ok(_) => task.to_string(),
        Err(e) => {
            log.event("recall", json!({"error": format!("{e:#}")}));
            // Search is unavailable: fall back to all facts, like before.
            let facts = std::fs::read_to_string(m.dir.join("learned.md")).unwrap_or_default();
            if facts.trim().is_empty() {
                task.to_string()
            } else {
                format!("{task}\n\n(Notes from your memory:\n{})", facts.trim())
            }
        }
    }
}

pub fn run(
    model: &mut dyn Model,
    tools: &mut Tools,
    task: &str,
    limits: &Limits,
    log: &mut Log,
) -> RunResult {
    let system = system_prompt(tools.memory.as_ref());
    let mut messages = vec![
        Message::new("system", &system),
        Message::new("user", with_memories(tools.memory.as_ref(), task, log)),
    ];
    let specs = specs();
    // Exactly what the model was given, so a good run can become a training
    // example without guessing the prompt.
    log.event(
        "task",
        json!({"task": task, "system": system, "user": messages[1].content, "tools": specs}),
    );
    let (mut last, mut repeats) = (String::new(), 0);

    for turn in 1..=limits.max_turns {
        let reply = match model.chat(&messages, &specs) {
            Ok(r) => r,
            Err(e) => {
                log.event(
                    "stop",
                    json!({"turn": turn, "reason": "model_error", "error": format!("{e:#}")}),
                );
                return RunResult {
                    stop: Stop::ModelError,
                    turns: turn,
                    answer: String::new(),
                    error: Some(format!("{e:#}")),
                };
            }
        };
        log.event(
            "model",
            json!({"turn": turn, "content": reply.content, "tool_calls": reply.tool_calls}),
        );
        messages.push(reply.clone());

        if reply.tool_calls.is_empty() {
            log.event("stop", json!({"turn": turn, "reason": "done"}));
            if let Some(m) = tools.memory.as_ref().filter(|m| m.search.is_some()) {
                let _ = crate::recall::record(m, task, &clean_answer(&reply.content));
            }
            return RunResult {
                stop: Stop::Done,
                turns: turn,
                answer: clean_answer(&reply.content),
                error: None,
            };
        }
        for call in &reply.tool_calls {
            let key = format!("{}{}", call.function.name, call.function.arguments);
            if key == last {
                repeats += 1;
            } else {
                (last, repeats) = (key, 1);
            }
            if repeats >= limits.max_repeats {
                log.event(
                    "stop",
                    json!({"turn": turn, "reason": "stuck", "tool": call.function.name}),
                );
                return RunResult {
                    stop: Stop::Stuck,
                    turns: turn,
                    answer: String::new(),
                    error: Some(format!(
                        "{} was called {} times in a row with the same input",
                        call.function.name, repeats
                    )),
                };
            }
            let out = tools.call(&call.function.name, &call.function.arguments);
            log.event(
                "tool",
                json!({"turn": turn, "name": call.function.name, "args": call.function.arguments,
                       "denied": out.denied, "is_error": out.is_error, "result": out.text}),
            );
            let mut m = Message::new("tool", out.text);
            m.tool_name = Some(call.function.name.clone());
            messages.push(m);
        }
    }
    log.event(
        "stop",
        json!({"turn": limits.max_turns, "reason": "max_turns"}),
    );
    RunResult {
        stop: Stop::MaxTurns,
        turns: limits.max_turns,
        answer: String::new(),
        error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{FunctionCall, ToolCall, ToolSpec};
    use crate::tools::Approver;
    use anyhow::Result;
    use serde_json::Value;

    /// Replays fixed replies and records what it was sent.
    struct Script {
        replies: Vec<Message>,
        seen: Vec<Vec<Message>>,
    }
    impl Model for Script {
        fn chat(&mut self, m: &[Message], _: &[ToolSpec]) -> Result<Message> {
            self.seen.push(m.to_vec());
            if self.replies.is_empty() {
                anyhow::bail!("no more scripted replies");
            }
            Ok(self.replies.remove(0))
        }
    }
    struct Yes;
    impl Approver for Yes {
        fn approve(&mut self, _: &str) -> bool {
            true
        }
    }

    fn call(name: &str, args: Value) -> Message {
        let mut m = Message::new("assistant", "");
        m.tool_calls = vec![ToolCall {
            function: FunctionCall {
                name: name.into(),
                arguments: args,
            },
        }];
        m
    }

    fn setup() -> (tempfile::TempDir, Log) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("todo.txt"), "buy milk").unwrap();
        let log = Log::create(dir.path()).unwrap();
        (dir, log)
    }

    #[test]
    fn reads_then_answers_and_logs_every_step() {
        let (dir, mut log) = setup();
        let mut model = Script {
            replies: vec![
                call("read_file", json!({"path": "todo.txt"})),
                Message::new("assistant", "One item: buy milk."),
            ],
            seen: vec![],
        };
        let mut yes = Yes;
        let mut tools = Tools {
            root: dir.path().into(),
            approver: &mut yes,
            memory: None,
        };
        let r = run(
            &mut model,
            &mut tools,
            "What is on my list?",
            &Limits::default(),
            &mut log,
        );

        assert_eq!(
            (r.stop, r.turns, r.answer.as_str()),
            (Stop::Done, 2, "One item: buy milk.")
        );
        let last = model.seen[1].last().unwrap();
        assert_eq!(
            (last.role.as_str(), last.content.as_str()),
            ("tool", "buy milk")
        );
        let lines = std::fs::read_to_string(log.path()).unwrap();
        let kinds: Vec<String> = lines
            .lines()
            .map(|l| {
                serde_json::from_str::<Value>(l).unwrap()["kind"]
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .collect();
        assert_eq!(kinds, ["task", "model", "tool", "model", "stop"]);
    }

    #[test]
    fn leaked_template_tags_are_removed() {
        assert_eq!(clean_answer("Done.\n</tool_response>\n"), "Done.");
    }

    #[test]
    fn repeating_the_same_call_stops_the_run() {
        let (dir, mut log) = setup();
        let same = call("read_file", json!({"path": "todo.txt"}));
        let mut model = Script {
            replies: vec![same.clone(), same.clone(), same],
            seen: vec![],
        };
        let mut yes = Yes;
        let mut tools = Tools {
            root: dir.path().into(),
            approver: &mut yes,
            memory: None,
        };
        let r = run(&mut model, &mut tools, "loop", &Limits::default(), &mut log);
        assert_eq!(r.stop, Stop::Stuck);
    }

    #[test]
    fn model_failure_and_turn_limit() {
        let (dir, mut log) = setup();
        let mut yes = Yes;
        let mut tools = Tools {
            root: dir.path().into(),
            approver: &mut yes,
            memory: None,
        };
        let mut broken = Script {
            replies: vec![],
            seen: vec![],
        };
        assert_eq!(
            run(&mut broken, &mut tools, "x", &Limits::default(), &mut log).stop,
            Stop::ModelError
        );

        let mut busy = Script {
            replies: vec![
                call("list_dir", json!({"path": "."})),
                call("read_file", json!({"path": "todo.txt"})),
            ],
            seen: vec![],
        };
        let lim = Limits {
            max_turns: 2,
            max_repeats: 3,
        };
        assert_eq!(
            run(&mut busy, &mut tools, "x", &lim, &mut log).stop,
            Stop::MaxTurns
        );
    }
}
