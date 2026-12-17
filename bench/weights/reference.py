"""Fingerprints every tensor with llama.cpp's own reader (gguf-py), using the
same formula as examples/weights_check.rs, so the two outputs can be diffed.

    python reference.py <model.gguf> > reference.jsonl
"""
import json, sys
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

MUL = np.uint64(0x9E3779B97F4A7C15)

def fingerprint(v):
    bits = v.reshape(-1).astype(np.float32).view(np.uint32).astype(np.uint64)
    h = np.uint64(0)
    step = 1 << 24
    with np.errstate(over="ignore"):
        for s in range(0, bits.size, step):
            idx = np.arange(s, min(s + step, bits.size), dtype=np.uint64)
            h += np.sum(bits[s:s + step] * (idx * MUL + np.uint64(1)), dtype=np.uint64)
    return int(h)

r = GGUFReader(sys.argv[1])
for t in r.tensors:
    v = dequantize(t.data, t.tensor_type)
    print(json.dumps({"name": t.name, "kind": int(t.tensor_type), "n": int(v.size), "fp": str(fingerprint(v))}), flush=True)
