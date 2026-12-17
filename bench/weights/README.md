# Weights loader check

Proves `src/engine/weights.rs` turns the compressed weights back into exactly
the same numbers as llama.cpp's own reader (`gguf-py`).

Both sides dequantise every tensor of qwen3:8b and print a fingerprint of the
exact f32 bit patterns (a position-weighted sum, so a wrong value or a wrong
order changes it).

```sh
pip install gguf numpy
python bench/weights/reference.py ~/.ollama/models/blobs/sha256-a3de86cd1c13… > reference.jsonl
cargo run --release --example weights_check -- qwen3:8b > rust.jsonl
```

## Result (2026-12-17, M4 Pro)

| | |
|---|---|
| Tensors | 399 (199 Q4_K, 19 Q6_K, 36 F16, 145 F32) |
| Numbers | 8,190,735,360 |
| Bit-identical to gguf-py | 399 of 399 |
| Distinct fingerprints | 399 (none zero) |
| Speed | 610 M numbers/s on one core, 13.4 s for the whole model |

Fixed-size blocks (`as_chunks::<N>`) doubled the speed from 305 M/s: the
compiler knows each block's length and drops the bounds checks.

The file is memory-mapped, so opening the 5.2 GB model reads only the header;
a tensor's bytes are loaded by the operating system the first time they are used.
