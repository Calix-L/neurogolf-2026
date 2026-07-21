"""Improved LLM solver: two-step (analyze rule, then write code) + verify in Kaggle kernel."""
import json
import os
import sys
import math
import re
import requests
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score import load_bundle, fast_cost, score_task, NEUROGOLF_DIR

API_KEY = "8e5739f2-c8d5-4cad-a08e-6b5b056d0c58"
API_URL = "https://kspmas.ksyun.com/v1/chat/completions"
MODEL = "deepseek-v4-flash"  # cheap, fast, moderate reasoning

BASELINE_ZIP = "bundles/seddiktrk_neurogolf-2026-graph-surgeon/submission.zip"
OUT_DIR = Path(__file__).parent / "llm_solvers_v2"
OUT_DIR.mkdir(exist_ok=True)


def call_llm(prompt, max_tokens=8000, model=MODEL):
    headers = {"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
    }
    r = requests.post(API_URL, headers=headers, json=payload, timeout=600)
    if r.status_code != 200:
        print("  API error {}: {}".format(r.status_code, r.text[:300]))
        return ""
    data = r.json()
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    return content


def export_examples_compact(tid, max_examples=3):
    with open(NEUROGOLF_DIR / "task{:03d}.json".format(tid)) as f:
        d = json.load(f)
    lines = ["Task {}:".format(tid)]
    for i, ex in enumerate(d["train"][:max_examples]):
        inp, out = ex["input"], ex["output"]
        lines.append("EX{} in {}x{}:".format(i, len(inp), len(inp[0])))
        for row in inp[:8]:
            lines.append("".join(str(c) for c in row))
        lines.append("EX{} out:".format(i))
        for row in out[:8]:
            lines.append("".join(str(c) for c in row))
    return "\n".join(lines)


def step1_analyze(tid, examples_text):
    prompt = """Analyze this ARC-AGI task and describe the transformation rule in 2-3 sentences.

{}

Rule:""".format(examples_text)
    return call_llm(prompt, max_tokens=2000)


def step2_generate_code(tid, examples_text, rule):
    prompt = """You are an ONNX expert. Design a MINIMAL ONNX network for ARC task {}.

Rule: {}

{}

Constraints:
- Input tensor name MUST be "input", shape [1, 10, 30, 30] float32 (one-hot colors 0-9)
- Output tensor name MUST be "output", shape [1, 10, 30, 30] float32
- Opset 10, IR version 10
- BANNED ops: LOOP, SCAN, NONZERO, UNIQUE, SCRIPT, FUNCTION, COMPRESS, Sequence*
- Output binarized: (x > 0).astype(float)
- Score = max(1, 25 - ln(memory + params)). MINIMIZE memory+params!
- Each intermediate tensor counts as memory (bytes). Fewer nodes = better.
- Use fp16 Cast at start to halve memory: Cast input to FLOAT16, work in fp16, Cast back to FLOAT at end.
- Avoid large initializers. Use broadcasting instead of constant tensors where possible.

Write Python function build() returning onnx.ModelProto. Use onnx.helper. Only output code in ```python``` block.

```python
import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np
import math

def build():
    # ... your code ...
    return model
```
""".format(tid, rule, examples_text)
    return call_llm(prompt, max_tokens=8000)


def parse_code(text):
    if not text:
        return ""
    m = re.search(r"```python\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    # Fallback: find import onnx
    idx = text.find("import onnx")
    if idx >= 0:
        return text[idx:]
    return text


def try_build(code):
    ns = {"numpy_helper": __import__("onnx").numpy_helper}
    try:
        exec(code, ns)
    except Exception as e:
        return None, "exec: " + str(e)[:200]
    if "build" not in ns:
        return None, "no build()"
    try:
        m = ns["build"]()
        raw = m.SerializeToString()
        return raw, None
    except Exception as e:
        return None, "build: " + str(e)[:200]


def main():
    baseline = load_bundle(BASELINE_ZIP)
    print("Baseline: {} tasks".format(len(baseline)))

    # Get top 20 expensive
    tasks = []
    for tid_str, raw in baseline.items():
        tid = int(tid_str.replace("task", ""))
        if tid == 0: continue
        c = fast_cost(raw)
        if c == 0:
            r = score_task(tid, raw, verify_on_data=False)
            if r: c = r[1] + r[2]
        tasks.append((tid, c))
    tasks.sort(key=lambda x: -x[1])
    top = tasks[:20]
    print("Top 20 expensive:")
    for tid, c in top:
        print("  task{:03d}: {}".format(tid, c))

    # Process each
    successes = []
    for tid, cost in top:
        print("\n" + "=" * 60)
        print("task{:03d} (current cost={})".format(tid, cost))
        examples = export_examples_compact(tid)
        # Step 1: analyze
        print("  Step 1: analyze...")
        rule = step1_analyze(tid, examples)
        if not rule:
            print("  SKIP: no rule")
            continue
        rule = rule.strip()[:500]
        print("  Rule: " + rule[:200])
        # Step 2: generate code
        print("  Step 2: generate code...")
        code_text = step2_generate_code(tid, examples, rule)
        code = parse_code(code_text)
        if not code:
            print("  SKIP: no code")
            continue
        # Save code
        (OUT_DIR / "task{:03d}_solver.py".format(tid)).write_text(code)
        # Try build
        raw, err = try_build(code)
        if raw is None:
            print("  BUILD FAIL: " + err)
            continue
        new_cost = fast_cost(raw)
        (OUT_DIR / "task{:03d}.onnx".format(tid)).write_bytes(raw)
        delta = new_cost - cost
        print("  Built! new_cost={} delta={:+d}".format(new_cost, delta))
        if new_cost < cost:
            successes.append((tid, cost, new_cost))
            print("  *** IMPROVEMENT! ***")
        else:
            print("  (no improvement, but saved for verify)")

    print("\n" + "=" * 60)
    print("SUMMARY: {} improvements out of {}".format(len(successes), len(top)))
    for tid, old, new in successes:
        print("  task{:03d}: {} -> {}".format(tid, old, new))


if __name__ == "__main__":
    main()
