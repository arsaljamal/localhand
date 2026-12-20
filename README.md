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

## Desktop app: a pill you talk to

<img src="docs/img/pill-listening.png" width="420" alt="Listening"> <img src="docs/img/pill-asking.png" width="420" alt="Asking before running a command">

localhand lives as a small glowing dot above the Dock, like Siri: always there, never in the way, no Dock icon. It opens on the screen your mouse is on, and clicks pass straight through everything except the pill.

- **Press ⌥Space** anywhere (or click the dot) and speak. The dot becomes a pill with a live waveform; press ⌥Space again or **Send** when you are done.
- While it works, the pill shows the current step ("📄 read notes/todo.txt").
- Before writing a file or running a command it asks: **"May I …?"** Say yes or no, or click.
- The answer appears in a card and is read aloud, then the card fades back to a dot. **Details** shows every step and its output.
- **👍 / 👎 / Teach it** (say or type the answer you wanted) are saved with the run. That is how its own (private) model learns.
- Right-click for settings (folder, model, speaking) and Quit. Drag it anywhere.

All of it stays on your Mac:

- the model runs in Ollama,
- your voice is turned into text by [Whisper](https://github.com/ggerganov/whisper.cpp) (`base.en`) on the Mac's GPU,
- answers are spoken with macOS's built-in voice (`say`).

Everything is on the [v0.2.0 release](https://github.com/arsaljamal/localhand/releases/tag/v0.2.0): the app for Apple Silicon Macs and the speech model.

```sh
mkdir -p ~/.localhand/models
curl -L -o ~/.localhand/models/ggml-base.en.bin \
  https://github.com/arsaljamal/localhand/releases/download/v0.2.0/ggml-base.en.bin   # 142 MB, once
```

Then either unzip `localhand-macos-arm64.zip` from the release into Applications (it is not notarized, so the first time right-click it and choose Open), or build it yourself:

```sh
scripts/macos-app.sh        # builds localhand.app into ~/Applications (needs cmake)
open ~/Applications/localhand.app
```

The app starts in `~/localhand`; change the folder at the top. The first time you press **Talk**, macOS asks for microphone access.

## Memory and hearing

- **Memory in three levels:** every finished task is saved as today's event (kept 7 days); `localhand summarize` shrinks a day into a summary; `remember` keeps permanent facts. Only `about-you.md` goes into every prompt; the rest is **searched by meaning** (local nomic-embed-text) and the closest notes, plus your latest questions, travel with each question. The start of the prompt stays fixed, so the model keeps reusing its work on it.
- **Memory:** notes about you live in `~/.localhand/memory/*.md` and are read before every answer. Say "remember that…" and it saves a note (`remember` tool, no approval needed; it only writes there). Edit the notes by hand any time.
- **Activity journal (optional, on by default, green light on the dot):** every 15 seconds it notes the app in front and its window title. Clearly personal things (your `~/personal` projects, your GitHub, job search) go to a **personal** store that feeds the daily summary; **everything else goes to a separate work store** that never leaves the Mac, is never summarised or trained on, and is deleted after 30 days. Keys, tokens, emails and long numbers are removed first; password managers are never recorded. Rules: `~/.localhand/journal-rules.json`. Right-click the dot to pause or to forget today. Window titles need Screen Recording permission (System Settings → Privacy & Security); without it only app names are seen, and those all go to the work store.
- **Hearing fix:** Whisper mishears names. Unknown words close to one of yours are corrected ("Lachlven" → localhand); real English words are never changed.
- How localhand will keep learning: [docs/learning-plan.md](docs/learning-plan.md).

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

File tools never open places that hold keys or secrets (`.ssh`, `.aws`, `.gnupg`, `.config`, `.kube`, `.docker`, `.env` files, Keychains), even inside the folder.

A run stops when the model answers (`done`), at the turn limit (`max_turns`), when it repeats the same tool call three times (`stuck`) or when the model fails (`model_error`).

## Roadmap

- v0.2: evidence numbers on every tool result; the answer must cite them, and claims without evidence are marked as guesses (the same check as [Drill Down Harness](https://github.com/arsaljamal/drill-down-harness)'s `drill alert`).
- v0.3: MCP tools through the official Rust SDK; approvals for anything that leaves the machine (send, post, push).
- Later: a small model to route, a bigger one to work, a hosted model only with approval; first real chores (a daily job shortlist, repo upkeep).

## License

MIT

## Paper

A preprint describing localhand's design, tests and measured results: [docs/paper](docs/paper/).
