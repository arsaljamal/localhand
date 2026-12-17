"""Baseline speed and memory of a model in Ollama, the bar our own engine must beat.

    python3 bench/ollama_baseline.py --model qwen3:8b --runs 5 --json bench/results/baseline.json

Ollama reports nanosecond timings per request; from them:
  time to first word = load + prompt processing
  prompt speed       = prompt tokens / prompt time
  generation speed   = generated tokens / generation time
"""
import argparse
import json
import pathlib
import statistics
import subprocess
import time
import urllib.request

BASE = "http://localhost:11434"
SYSTEM = (pathlib.Path(__file__).parent.parent / "src" / "agent.rs").read_text().split('const SYSTEM: &str = "')[1].split('";')[0]
MEMORY = (pathlib.Path.home() / ".localhand/memory/about-you.md")
TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
         for n, d in [("list_dir", "List files in a folder"), ("read_file", "Read a text file"), ("write_file", "Write a file (needs approval)"),
                      ("run_command", "Run a command (needs approval)"), ("remember", "Save a fact about the user")]]


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def chat(model, messages, tools=None, keep_alive="10m"):
    body = {"model": model, "messages": messages, "stream": False, "think": False, "keep_alive": keep_alive,
            "options": {"temperature": 0, "num_predict": 64, "seed": 7}}
    if tools:
        body["tools"] = tools
    t0 = time.perf_counter()
    r = post("/api/chat", body)
    wall = time.perf_counter() - t0
    ns = 1e9
    return {
        "wall_s": round(wall, 3),
        "load_s": round(r.get("load_duration", 0) / ns, 3),
        "prompt_tokens": r.get("prompt_eval_count", 0),
        "prompt_s": round(r.get("prompt_eval_duration", 0) / ns, 3),
        "gen_tokens": r.get("eval_count", 0),
        "gen_s": round(r.get("eval_duration", 0) / ns, 3),
        "first_word_s": round((r.get("load_duration", 0) + r.get("prompt_eval_duration", 0)) / ns, 3),
    }


def runner_rss_mb():
    out = subprocess.run(["ps", "-axo", "rss=,comm="], capture_output=True, text=True).stdout
    return round(sum(int(l.split()[0]) for l in out.splitlines() if "ollama" in l.lower()) / 1024)


def summary(rows):
    def med(k):
        return statistics.median(r[k] for r in rows)
    ps = [r["prompt_tokens"] / r["prompt_s"] for r in rows if r["prompt_s"] > 0]
    gs = [r["gen_tokens"] / r["gen_s"] for r in rows if r["gen_s"] > 0]
    return {"runs": len(rows), "median_first_word_s": med("first_word_s"), "median_prompt_tokens": med("prompt_tokens"),
            "median_prompt_tok_per_s": round(statistics.median(ps), 1) if ps else None,
            "median_gen_tok_per_s": round(statistics.median(gs), 1) if gs else None, "median_wall_s": med("wall_s")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()
    memory = MEMORY.read_text() if MEMORY.exists() else ""
    system = SYSTEM + "\n\nWhat you know about the user (your memory):\n" + memory
    questions = ["What projects do I have?", "What language is repovet written in?", "Summarise my preferences.",
                 "Which project is about search?", "What is my name?", "What is 12 times 7?"]
    out = {"model": a.model, "date": time.strftime("%Y-%m-%d"), "machine": "Apple M4 Pro, 24 GB"}

    post("/api/generate", {"model": a.model, "keep_alive": 0})  # unload: the next call is a cold start
    time.sleep(2)
    cold = chat(a.model, [{"role": "user", "content": "Say hi in five words."}])
    out["cold_start"] = cold
    out["memory_mb_loaded"] = runner_rss_mb()

    out["short_prompt"] = summary([chat(a.model, [{"role": "user", "content": f"Say hi in five words. ({i})"}]) for i in range(a.runs)])

    same = [chat(a.model, [{"role": "system", "content": system}, {"role": "user", "content": questions[0]}], TOOLS) for _ in range(a.runs)]
    out["localhand_prompt_same_question"] = summary(same)
    diff = [chat(a.model, [{"role": "system", "content": system}, {"role": "user", "content": questions[i % len(questions)]}], TOOLS) for i in range(a.runs)]
    out["localhand_prompt_new_question"] = summary(diff)
    out["localhand_prompt_rows"] = diff
    # A different first line each time defeats Ollama's prefix reuse, so this
    # measures reading the whole prompt from scratch.
    fresh = [chat(a.model, [{"role": "system", "content": f"Session {time.time_ns()}.\n" + system}, {"role": "user", "content": questions[0]}], TOOLS) for _ in range(a.runs)]
    out["localhand_prompt_uncached"] = summary(fresh)

    print(json.dumps({k: v for k, v in out.items() if k != "localhand_prompt_rows"}, indent=1))
    if a.json:
        p = pathlib.Path(a.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
