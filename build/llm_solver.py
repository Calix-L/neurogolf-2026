"""LLM-driven ONNX solver for NeuroGolf expensive tasks.

Strategy:
1. Use seddik's submission.zip (LB 7116.66) as baseline
2. For top expensive tasks, call LLM (star stream API) to analyze rule + generate ONNX code
3. Execute code locally, save ONNX
4. Push to Kaggle kernel for verification (local ORT 1.19 can't verify Max(13) etc)
5. Replace if cheaper and valid
"""
import json
import os
import sys
import math
import re
import requests
import zipfile
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score import load_bundle, fast_cost, score_task, NEUROGOLF_DIR

API_KEY = "8e5739f2-c8d5-4cad-a08e-6b5b056d0c58"
API_URL = "https://kspmas.ksyun.com/v1/chat/completions"
MODEL = "mimo-v2.5-pro"

BASELINE_ZIP = "bundles/seddiktrk_neurogolf-2026-graph-surgeon/submission.zip"
OUT_DIR = Path(__file__).parent / "llm_solvers"
OUT_DIR.mkdir(exist_ok=True)


def call_llm(prompt, max_tokens=8000, model=MODEL):
    headers = {
        "Authorization": "Bearer " + API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
    }
    r = requests.post(API_URL, headers=headers, json=payload, timeout=600)
    if r.status_code != 200:
        print("API error {}: {}".format(r.status_code, r.text[:500]))
        r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    if not content:
        # Maybe in reasoning_content
        reasoning = msg.get("reasoning_content") or ""
        if reasoning:
            print("  WARN: content empty, reasoning len={}".format(len(reasoning)))
            # Try to extract code from reasoning as fallback
            content = reasoning
    return content


def export_task_examples(tid, max_examples=5):
    """Export task examples as text for LLM."""
    with open(NEUROGOLF_DIR / "task{:03d}.json".format(tid)) as f:
        d = json.load(f)
    lines = []
    lines.append("Task {} examples:".format(tid))
    for i, ex in enumerate(d["train"][:max_examples]):
        inp = ex["input"]
        out = ex["output"]
        lines.append("\n--- Train example {} ---".format(i))
        lines.append("Input ({}x{}):".format(len(inp), len(inp[0])))
        for row in inp:
            lines.append("  " + str(row))
        lines.append("Output ({}x{}):".format(len(out), len(out[0])))
        for row in out:
            lines.append("  " + str(row))
    # Test example (no output shown to LLM)
    if d.get("test"):
        ex = d["test"][0]
        inp = ex["input"]
        lines.append("\n--- Test input ({}x{}) ---".format(len(inp), len(inp[0])))
        for row in inp:
            lines.append("  " + str(row))
    return "\n".join(lines)


def build_solver_prompt(tid, examples_text):
    prompt = """You are an expert at ARC-AGI puzzles and ONNX neural network design.

I need you to design a TINY ONNX network that solves ARC task {}.

The network:
- Input: tensor [1, 10, 30, 30] float32 (one-hot color encoding, 10 colors 0-9, 30x30 grid padded with zeros)
- Output: tensor [1, 10, 30, 30] float32 (one-hot color encoding of the answer)
- Score = max(1, 25 - ln(memory + params)) where memory = sum of tensor bytes, params = sum of initializer dims
- GOAL: minimize memory + params (each tensor byte counts!)

ONNX constraints:
- Opset 10, IR version 10
- File size <= 1.44 MB
- BANNED ops: LOOP, SCAN, NONZERO, UNIQUE, SCRIPT, FUNCTION, COMPRESS, any Sequence*
- Output is binarized: (x > 0.0).astype(float), so only sign matters
- All shapes must be statically inferred
- No multi-input/multi-output graphs

Allowed ops (use sparingly): Conv, Add, Sub, Mul, Div, Greater, Less, Equal, Or, And, Not, Cast, Concat, Split, Slice, Transpose, Reshape, ReduceMax, ReduceSum, ReduceMean, MaxPool, AvgPool, Pad, Gather, Where, Constant, Identity, Sigmoid, Reciprocal

{}

Write a Python function `build()` that returns an ONNX model (onnx.ModelProto) using onnx.helper. The function must be self-contained (only import onnx, numpy, math, itertools inside the function or at top).

Output ONLY the Python code, no explanation. Start with:
```python
import onnx
from onnx import helper, TensorProto
import math
import itertools

def build():
    ...
```
""".format(tid, examples_text)
    return prompt


def parse_llm_code(text):
    """Extract Python code from LLM response."""
    # Find ```python ... ``` block
    m = re.search(r"```python\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    # Fallback: find "import onnx" to end
    m = re.search(r"(import onnx.*?)(?:\n```|\Z)", text, re.DOTALL)
    if m:
        return m.group(1)
    return text


def try_build_and_score(tid, code):
    """Execute code, build ONNX, verify locally."""
    ns = {}
    try:
        exec(code, ns)
    except Exception as e:
        return None, "exec error: " + str(e)[:200]
    if "build" not in ns:
        return None, "no build() function"
    try:
        m = ns["build"]()
    except Exception as e:
        return None, "build() error: " + str(e)[:200]
    try:
        raw = m.SerializeToString()
    except Exception as e:
        return None, "SerializeToString error: " + str(e)[:200]
    # Try fast_cost
    c = fast_cost(raw)
    return (raw, c), None


def main():
    # Load baseline
    baseline = load_bundle(BASELINE_ZIP)
    print("Baseline loaded: {} tasks".format(len(baseline)))

    # Get top 20 most expensive tasks
    tasks = []
    for tid_str, raw in baseline.items():
        tid = int(tid_str.replace("task", ""))
        if tid == 0:
            continue
        c = fast_cost(raw)
        if c == 0:
            r = score_task(tid, raw, verify_on_data=False)
            if r:
                c = r[1] + r[2]
        tasks.append((tid, c, raw))
    tasks.sort(key=lambda x: -x[1])
    print("\nTop 20 expensive tasks:")
    for tid, c, _ in tasks[:20]:
        print("  task{:03d}: cost={}".format(tid, c))

    # Try to solve top N
    N = 5
    for tid, cost, _ in tasks[:N]:
        print("\n" + "=" * 60)
        print("Solving task{:03d} (current cost={})".format(tid, cost))
        examples_text = export_task_examples(tid, max_examples=2)
        prompt = build_solver_prompt(tid, examples_text)
        print("Calling LLM...")
        try:
            response = call_llm(prompt, max_tokens=16000)
        except Exception as e:
            print("LLM error: " + str(e)[:200])
            continue
        code = parse_llm_code(response)
        # Save code
        code_file = OUT_DIR / "task{:03d}_solver.py".format(tid)
        code_file.write_text(code)
        print("Code saved to {}".format(code_file))
        # Try build
        result, err = try_build_and_score(tid, code)
        if result is None:
            print("BUILD FAILED: " + err)
            continue
        raw, new_cost = result
        print("Built ONNX, new cost={}, delta={:+d}".format(new_cost, new_cost - cost))
        # Save ONNX
        onnx_file = OUT_DIR / "task{:03d}.onnx".format(tid)
        onnx_file.write_bytes(raw)
        print("ONNX saved to {}".format(onnx_file))


if __name__ == "__main__":
    main()
