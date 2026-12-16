# How localhand learns (plan agreed 2026-12-16)

Goal: an assistant that gets smarter the more it is used, entirely on this Mac,
with nothing sent online. We do not train a language model from scratch (that
takes trillions of words and months on thousands of machines). We start from an
open model that already knows language (Qwen3) and make everything it learns
after that our own.

## The self-learning loop

1. **Observe.** It keeps a log of every task, every step and every correction
   (only what you allow; never secrets, never work data).
2. **Remember instantly.** New facts go into memory notes
   (`~/.localhand/memory/*.md`) and are read before every answer.
3. **Practise at night.** It retries past tasks and checks its answers with real
   tools (read the file, run the tests). Only proven answers are kept: a model
   that learns from its own unchecked answers learns its own mistakes.
4. **Train at night.** A small LoRA update to its own model
   ([localhand-model](https://github.com/arsaljamal/localhand-model)) from proven
   answers and your corrections.
5. **Keep only improvements.** Each new version is scored on the real-task test
   set; if it scores lower, it is thrown away.
6. **Our own small networks.** Designed and trained from scratch in Rust for
   focused jobs: a "Hey localhand" wake word, and a router for request types.

## Order

| Step | What | Status |
|---|---|---|
| 1 | Memory notes; hearing fix (correct names Whisper mishears); real-task test set | in progress |
| 2 | Night practice with tool-checked answers | |
| 3 | Night training with the keep-only-improvements gate | |
| 4 | Own wake-word network in Rust | |
| later | Mac tools (apps, reminders, web), conversation history, typing | |

Research angle (paper 2 candidate): "A personal assistant that teaches itself on
a laptop, safely".
