# Benchmarks

`ollama_baseline.py` measures the model as localhand uses it today (Ollama),
the bar our own engine must beat. Results: `results/`.

## Baseline, 16 Dec 2026 (qwen3:8b, Apple M4 Pro 24 GB, median of 5)

| Situation | Time to first word | Prompt | Writing speed |
|---|---|---|---|
| Model not loaded (cold start) | 3.6-5.5 s to load | | |
| Short prompt | 0.06 s | 25 tokens | 48 tokens/s |
| localhand prompt, read from scratch | 1.27 s | 546 tokens at 430 tokens/s | 42 tokens/s |
| localhand prompt, new question (start reused) | 0.10 s | 524 tokens | 42 tokens/s |
| localhand prompt, same question | 0.03 s | 524 tokens | 41 tokens/s |

Loaded memory: about 7.3 GB. Ollama already reuses its work on a prompt that
starts the same way (12x faster first word), but only while the model stays
loaded, and it unloads after 5 minutes by default.

## Keep loaded + warm at launch

localhand now asks Ollama to keep the model for 30 minutes, and the desktop app
reads the instructions and memory into the model when it starts.
First question ("What is my name?") after the model was unloaded, whole
`localhand run`, 3 runs each:

| | Run 1 | Run 2 | Run 3 | Median |
|---|---|---|---|---|
| Cold | 11.93 s | 9.66 s | 9.28 s | 9.66 s |
| Warmed by the app | 5.27 s | 5.98 s | 6.94 s | 5.98 s |
