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
    let Cmd::Run {
        task,
        model,
        ollama,
        max_turns,
    } = Cli::parse().cmd;
    let root = std::env::current_dir()?;
    let mut log = Log::create(&root)?;
    let mut approver = Terminal;
    let mut tools = Tools {
        root,
        approver: &mut approver,
        memory: Some(localhand::memory::Memory {
            dir: localhand::memory::Memory::default_dir(),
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
