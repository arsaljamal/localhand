# Tokenizer: proof against the official Qwen3 tokenizer

Our tokenizer (`src/engine/tokenizer.rs`) reads the vocabulary and merge rules
straight from the qwen3:8b GGUF file Ollama already has. The reference is
Hugging Face `tokenizers` 0.23 with `Qwen/Qwen3-8B` `tokenizer.json`.

```sh
python3 bench/tokenizer/make_corpus.py ~/personal > corpus.jsonl   # local only, never committed
cargo run --release --example tokenize -- qwen3:8b corpus.jsonl > ours.jsonl
python -m venv v && v/bin/pip install "tokenizers<1"
curl -L -o tokenizer.json https://huggingface.co/Qwen/Qwen3-8B/resolve/main/tokenizer.json
v/bin/python bench/tokenizer/reference.py tokenizer.json corpus.jsonl > ref.jsonl
```

## Result (2026-12-17, M4 Pro)

| | Ours (Rust) | Reference |
|---|---|---|
| Texts | 162,116 | 162,116 |
| Tokens | 5,192,639 | 5,192,639 |
| **Identical token sequences** | **162,116 / 162,116** | |
| Speed (one thread) | 4.4 M tokens/s | 1.25 M tokens/s |
| Vocabulary load | 0.05 s | |

The corpus: real code, docs and prose from the author's projects plus 32 edge
cases (whitespace runs, contractions, numbers, emoji, Arabic, Urdu, Japanese,
Greek, combining accents, `\r\n`, zero-width and non-breaking spaces, chat
markers such as `<|im_start|>` and `<think>`).

Caveats: the speed comparison is not like for like. Ours caches repeated
pre-tokens and the reference is called from a Python loop; treat it as "not
slower", not as a 3.5x win.

Round trip: decode(encode(text)) equals the text for 162,100 texts; the other
16 differ only by Unicode NFC normalisation (a letter followed by a separate
accent mark becomes one character), which the official tokenizer does by
design. All 16 equal NFC(text).
