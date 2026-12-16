# localhand

A helping hand that runs on your own computer, with a local model.

localhand is a small agent written in Rust. It works in the folder you start it in, uses a model running on your machine through [Ollama](https://ollama.com), and keeps three promises:

1. **It reads freely, but asks before it changes anything.** Writing a file or running a command needs your yes at the terminal. With no terminal (cron, CI), the answer is no.
2. **It stays in its folder.** File tools refuse absolute paths and `..`.
3. **It writes down every step.** Each run is logged to `.localhand/runs/<time>.jsonl`: the task, every model reply, every tool call, what you approved or refused, and why it stopped.

```sh
cd ~/notes
localhand run "Read my notes folder and tell me which task is most urgent and why. Do not change anything."
```

```text
The most urgent task is "Write LinkedIn post about repovet" because …
stop=Done turns=4 log=.localhand/runs/1797408275805.jsonl
```

The log shows what it actually did: `list_dir .`, `list_dir notes`, `read_file notes/todo.txt`, then the answer. It never opened the second file in the folder, so its "why" is a guess. Making that visible, and holding back answers that rest on guesses, is the next step (see the roadmap).

## Install

```sh
ollama pull qwen3:8b
cargo install --git https://github.com/arsaljamal/localhand
```

`localhand run "<task>" [--model qwen3:8b] [--ollama http://localhost:11434] [--max-turns 20]`

## Tools (v0.1)

| Tool | Needs approval |
|---|---|
| `list_dir`, `read_file` | no |
| `write_file` | yes |
| `run_command` (output cut to 8,000 characters) | yes |

A run stops when the model answers (`done`), at the turn limit (`max_turns`), when it repeats the same tool call three times (`stuck`) or when the model fails (`model_error`).

## Roadmap

- v0.2: evidence numbers on every tool result; the answer must cite them, and claims without evidence are marked as guesses (the same check as [Drill Down Harness](https://github.com/arsaljamal/drill-down-harness)'s `drill alert`).
- v0.3: MCP tools through the official Rust SDK; approvals for anything that leaves the machine (send, post, push).
- Later: a small model to route, a bigger one to work, a hosted model only with approval; first real chores (a daily job shortlist, repo upkeep).

## License

MIT
