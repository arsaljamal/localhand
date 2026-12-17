"""Builds a varied test corpus: real source and prose, plus edge cases that
trip tokenizers (whitespace runs, numbers, contractions, emoji, other scripts,
special markers, empty-ish strings)."""
import json, pathlib, random, sys
random.seed(7)
root = pathlib.Path(sys.argv[1])
out = []
for p in sorted(root.rglob("*")):
    if p.suffix in {".rs", ".md", ".py", ".toml", ".tex", ".json"} and "target" not in p.parts and p.stat().st_size < 200_000:
        text = p.read_text(errors="ignore")
        out += [l for l in text.splitlines() if l.strip()][:400]
        out += [text[i:i + 600] for i in range(0, min(len(text), 6000), 600)]
edge = [
    "", " ", "  ", "\n", "\n\n\n", "\t\tindent", "a  b   c    d", "trailing spaces   ", "   leading",
    "I'm can't won't they're we've you'll he'd IT'S DON'T", "12345678901234567890", "3.14159 and 1,000,000 and 2026-12-17",
    "x=1;y=2;\n  if(x>y){return;}", "emoji 😀🚀👍🏽 and flags 🇵🇰🇨🇦", "مرحبا بالعالم", "اردو میں ایک جملہ", "日本語のテキスト", "Ελληνικά κείμενα",
    "café naïve résumé", "Café (combining accent)", "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n", "<think>\nhmm\n</think>\n\nanswer",
    "https://github.com/arsaljamal/localhand?tab=readme#install", "snake_case CamelCase kebab-case SCREAMING_CASE", "!!!??? ...--- ***",
    "line one\r\nline two\r\n", " non-breaking space", "zero​width", "tab\there", "a\n \n b",
]
out += edge
random.shuffle(out)
for t in out:
    print(json.dumps(t, ensure_ascii=False))
