import json, sys, time
from tokenizers import Tokenizer
t = Tokenizer.from_file(sys.argv[1])
texts = [json.loads(l) for l in open(sys.argv[2])]
t0 = time.perf_counter()
encs = [t.encode(x, add_special_tokens=False).ids for x in texts]
took = time.perf_counter() - t0
n = sum(map(len, encs))
print(f"reference: {len(texts)} texts, {n} tokens in {took:.3f}s ({n/took:.0f} tokens/s, one thread, Python loop)", file=sys.stderr)
for e in encs:
    print(json.dumps(e))
