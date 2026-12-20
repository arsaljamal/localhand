# localhand: Building a Private, Self-Improving Voice Assistant on a Laptop

**Preprint, 20 December 2026. Work in progress:** parts marked *planned* in the paper are not yet built.

[Read the paper (PDF, 14 pages)](localhand-preprint-2026-12.pdf)

What it covers:
- The design of localhand and the safety rules it enforces in code.
- A learning loop that keeps only answers a checker can prove.
- Two test suites; on 15 hard tasks run three times each, the same model went from 27% to 60% after changes to the assistant alone.
- An inference engine built part by part in Rust, each part proved against a reference: the tokenizer matches the official one on 5.2 million tokens, and the weight loader reproduces all 8.19 billion weights bit for bit.
- A ternary track: what an answer really costs on cheap hardware, comparing ternary (1.58-bit) models with ordinary 4-bit ones.
- Lessons from testing the real application rather than its unit tests.

Author: Muhammad Arsal Jamal ([github.com/arsaljamal](https://github.com/arsaljamal)).
Feedback is welcome as an issue on this repository.
