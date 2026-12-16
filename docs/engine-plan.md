# Plan: our own memory, activity journal and LLM engine (agreed 2026-12-16)

Work through these one by one. Every step is measured and proved before the next.

## 1. Baseline (measure first)
Time to first word, words per second, memory use and load time for qwen3:8b in
Ollama, with a short prompt and with localhand's real prompt (system + memory).
This is the bar every later change must beat.

## 2. Memory, redesigned in three levels
- **Today:** raw events (runs, journal entries), kept 7 days.
- **Daily summaries:** written each night by the local model.
- **Permanent facts:** notes such as "the user prefers short answers".
- **Search by meaning:** embeddings (nomic-embed-text, local) so only the memories
  relevant to the question go into the prompt, not everything.

## 3. Activity journal
Observes this Mac and shrinks it into daily summaries for memory.
- Two stores: **work** (company apps, chats, repos, sites) is local-only, never
  trained on, never published, deleted after 30 days; **personal** feeds memory
  and, after review, training.
- No keystroke recording. Secrets filtered before saving. Visible "observing"
  dot, pause and forget-today controls. Nothing ever leaves the laptop.

## 4. Our own inference engine in Rust, part by part
| Part | Proof of correctness | Optimisation to try |
|---|---|---|
| Tokenizer | same tokens as the official Qwen3 tokenizer | speed |
| Weights loader (GGUF / safetensors) | same tensors as the reference | memory-mapped, instant load |
| Transformer forward pass (CPU, then Metal GPU) | same next-token probabilities as the reference | GPU kernels |
| KV cache | same output with and without cache | cache the system + memory prefix once |
| Quantisation (4-bit) | quality loss measured on the test suites | speed and memory |
| Sampler (CPU) | same choices for a fixed seed | overlap with GPU work |
| Speculative decoding | same output as plain decoding | 1.5-2x speed target |

Honest expectation: llama.cpp's raw speed is hard to beat; the goal is
understanding every part plus wins specific to localhand (memory prefix cache,
relevant-memory search, CPU and GPU working together). Every result goes into
the paper.
