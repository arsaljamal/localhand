use anyhow::Result;
use clap::{Parser, Subcommand};
use localhand::agent::{self, Limits, Stop};
use localhand::log::Log;
use localhand::model::Ollama;
use localhand::tools::{Approver, Tools};
use std::io::{BufRead, BufReader, Write};
use std::process::ExitCode;

/// A helping hand that runs on your own computer.
#[derive(Parser)]
#[command(name = "localhand", version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Do a task in the current folder.
    Run {
        task: String,
        /// Ollama model to use.
        #[arg(long, default_value = "qwen3:8b")]
        model: String,
        #[arg(long, default_value = "http://localhost:11434")]
        ollama: String,
        #[arg(long, default_value_t = 20)]
        max_turns: usize,
    },
    /// Shrink one day's tasks into a short summary in memory (default: today).
    Summarize {
        /// Day as YYYY-MM-DD.
        #[arg(long)]
        day: Option<String>,
        #[arg(long, default_value = "qwen3:8b")]
        model: String,
        #[arg(long, default_value = "http://localhost:11434")]
        ollama: String,
    },
}

/// Asks at the terminal. With no terminal (cron, CI) the answer is no.
struct Terminal;

impl Approver for Terminal {
    fn approve(&mut self, action: &str) -> bool {
        let Ok(mut tty) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/tty")
        else {
            return false;
        };
        let _ = write!(tty, "\nAllow localhand to {action}? [y/N] ");
        let mut line = String::new();
        let _ = BufReader::new(&tty).read_line(&mut line);
        matches!(line.trim().to_lowercase().as_str(), "y" | "yes")
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("localhand: {e:#}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode> {
    let (task, model, ollama, max_turns) = match Cli::parse().cmd {
        Cmd::Run {
            task,
            model,
            ollama,
            max_turns,
        } => (task, model, ollama, max_turns),
        Cmd::Summarize { day, model, ollama } => return summarize(day, model, ollama),
    };
    let root = std::env::current_dir()?;
    let mut log = Log::create(&root)?;
    let mut approver = Terminal;
    let mut tools = Tools {
        root,
        approver: &mut approver,
        memory: Some(localhand::memory::Memory {
            dir: localhand::memory::Memory::default_dir(),
            search: Some("http://localhost:11434".into()),
        }),
    };
    let mut m = Ollama {
        base_url: ollama,
        model,
    };
    let limits = Limits {
        max_turns,
        ..Limits::default()
    };

    let r = agent::run(&mut m, &mut tools, &task, &limits, &mut log);
    if !r.answer.is_empty() {
        println!("{}", r.answer.trim());
    }
    eprintln!(
        "\nstop={:?} turns={} log={}",
        r.stop,
        r.turns,
        log.path().display()
    );
    if let Some(e) = r.error {
        eprintln!("error: {e}");
    }
    Ok(if r.stop == Stop::Done {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

/// Commit subjects made on `day` in the git repositories directly under ~/personal.
fn personal_commits(day: &str) -> Vec<String> {
    let home = std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_default();
    let Ok(rd) = std::fs::read_dir(home.join("personal")) else {
        return vec![];
    };
    let mut out = vec![];
    for repo in rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join(".git").exists())
    {
        let name = repo
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let log = std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args([
                "log",
                "--all",
                &format!("--since={day} 00:00"),
                &format!("--until={day} 23:59:59"),
                "--pretty=%s",
            ])
            .output();
        if let Ok(o) = log {
            out.extend(
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .filter(|l| !l.is_empty())
                    .map(|l| format!("{name}: {l}")),
            );
        }
    }
    out
}

/// Writes days/<day>.md from that day's raw events, using the local model.
fn summarize(day: Option<String>, model: String, ollama: String) -> Result<ExitCode> {
    use localhand::model::{Message, Model};
    use localhand::recall;
    let memory = localhand::memory::Memory {
        dir: localhand::memory::Memory::default_dir(),
        search: None,
    };
    let day = day.unwrap_or_else(|| recall::date(recall::today()));
    let mut events = recall::events_of(&memory, &day);
    // Personal activity only: the work store is never summarised.
    let activity = localhand::journal::day_totals(
        &localhand::journal::default_root(),
        localhand::journal::Store::Personal,
        &day,
    );
    events.extend(
        activity
            .into_iter()
            .take(10)
            .map(|a| format!("spent time on: {a}")),
    );
    events.extend(
        personal_commits(&day)
            .into_iter()
            .map(|c| format!("committed: {c}")),
    );
    if events.is_empty() {
        eprintln!("nothing recorded on {day}; nothing to summarise");
        return Ok(ExitCode::SUCCESS);
    }
    let prompt = format!(
        "Below is what the user asked their assistant on {day}, what they spent time on, and what they committed to their projects.\n\
         Write at most {} short bullet points (at most one per line below) saying what the user asked or worked on.\n\
         Use only what is written below; do not add decisions, plans or details that are not there.\n\
         Write about \"the user\" in the third person. Leave out passwords, keys and tokens. Only the bullets.\n\n{}",
        events.len().min(6),
        events.join("\n")
    );
    let mut m = Ollama {
        base_url: ollama,
        model,
    };
    let reply = m.chat(&[Message::new("user", prompt)], &[])?;
    let text = reply.content.replace("</think>", "").replace("<think>", "");
    let path = recall::save_summary(&memory, &day, text.trim())?;
    println!("{}", text.trim());
    eprintln!("\nsaved {} ({} events)", path.display(), events.len());
    Ok(ExitCode::SUCCESS)
}
