# Architecture

This document describes the three-layer structure of `neurogolf-2026` and how a single-task ONNX rewrite flows from a `build_*.py` script all the way to a Kaggle submission.

## Overview

```
┌──────────────────────────────────────────────────────────────────┐
│  Layer 1: build/     (173 .py)                                   │
│  Cross-task infrastructure: scoring, search, mining, graph      │
│  surgery, LLM-assisted solvers, SGD training, Einsum rewrites.   │
└────────────┬─────────────────────────────────────────────────────┘
             │ produces candidate ONNX
             ▼
┌──────────────────────────────────────────────────────────────────┐
│  Layer 2: solvers/                                                │
│  ├── taskNNN/  (131 subdirs, 693 .py)                            │
│  │   └── taskNNN_<name>.py  — one ONNX build script per variant   │
│  └── *.py     (150 .py)  — cross-task graph-surgery utilities     │
└────────────┬─────────────────────────────────────────────────────┘
             │ emits candidate taskNNN.onnx
             ▼
┌──────────────────────────────────────────────────────────────────┐
│  Layer 3: pipeline/  (11 files)                                  │
│  Rolling ledger + manifest + submission.zip assembly.            │
│  build_submission_from_ledger.py is the final 400-onnx packer.    │
└──────────────────────────────────────────────────────────────────┘
```

## Data flow: from a rewrite idea to a Kaggle submission

### Step 1 — Candidate generation (Layer 2)

A task-specific build script in `solvers/taskNNN/` rewrites the ONNX graph for one ARC task. The output is a candidate `taskNNN.onnx` whose cost (`memory + params`) is smaller than the current rolling baseline, while still exactly matching all train + test + arc-gen examples.

```bash
python solvers/task080/task080_topk_line_color.py
# → produces candidate task080.onnx
```

### Step 2 — Local audit (Layer 1, `build/score.py`)

The candidate is scored locally to predict the LB gain. `build/score.py` mirrors the official `neurogolf_utils.py` scoring:

```python
points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
```

```bash
python build/score.py --bundle candidate.zip
# → prints per-task cost + total points
```

### Step 3 — Fresh-example validation (Layer 1, `build/batch_fresh_relative.py`)

Before a candidate is trusted, it must pass the **rolling gate**:

1. **fixed 265/266** official examples all pass — exact-match semantics preserved.
2. **fresh 10000** ARC-GEN examples — zero divergence from the generator's ground truth, zero new runtime errors.
3. **ORT 1.24.4 audit** — independent replay predicts the same `+gain` as the local scorer.

Only candidates that pass all three checks are eligible for the ledger.

### Step 4 — Rolling ledger update (Layer 3)

`pipeline/build_submission_from_ledger.py` reads a rolling ledger JSON and a directory of 400 ONNX models, then:

1. Verifies every accepted candidate's SHA-256 matches the ledger entry.
2. Asserts the directory contains exactly `task001.onnx … task400.onnx`.
3. Builds a deterministic `submission.zip` (DEFLATE level 9, fixed timestamp `2026-07-12 00:00` for reproducibility).
4. Verifies the archive's CRC and per-entry SHA-256.
5. Writes a `manifest.json` recording per-task `cost`, `gain`, `sha256`, and cumulative `expected_local_gain`.

```bash
python pipeline/build_submission_from_ledger.py \
    --source-version v323 \
    --version v324 \
    --models path/to/400_onnx/ \
    --ledger path/to/rolling_ledger.json \
    --full-audit path/to/full_audit.json
```

### Step 5 — Kaggle submission

The output `submission.zip` is uploaded via the Kaggle CLI. The submission ref, status, and public score are appended to `WORK_LOG_2026-07-11.md` under the next version slot. If the public score matches the predicted `+gain`, the candidate is permanently accepted; if it regresses (e.g., v323 task187 A/B test, −1.26), the candidate is permanently rejected and the ledger rolls back.

## The rolling ledger

The ledger is the single source of truth for which candidates are "live". It is a JSON file with this shape:

```json
{
  "accepted": {
    "task080": {
      "sha256": "abc123...",
      "candidate_cost": 4549,
      "gain": 0.03008
    },
    "task182": { "...": "..." }
  }
}
```

A new version = old version + exactly one task changed. The `build_submission_from_ledger.py` script enforces this invariant by checking that every accepted task's SHA-256 matches the model on disk, and that exactly 400 models are present.

## Why no neural network training?

The competition is scored on `cost = memory + params`, where `memory` is the ONNX file size in bytes and `params` is the count of learnable + constant tensors. A trained convnet has `params ≈ 10⁴` at minimum, which already costs `ln(10⁴) ≈ 9.2` points per task — far worse than a hand-built Einsum with `params ≈ 10` (`ln(10) ≈ 2.3` points). The toolkit therefore favors **symbolic ONNX graph surgery** over learned weights, with `sgd_*.py` reserved for the few tasks where a tiny low-rank probe genuinely wins.

## Cross-task graph-surgery utilities (`solvers/*.py`)

These 150 top-level utilities implement reusable ONNX rewrites that apply to any task:

| Family | Purpose |
|---|---|
| `absorb_*.py` | Fold constants, squeeze into Einsum, fold direct OneHot conv bias |
| `commute_*.py` | Cast / narrowing / widening / variadic reduction reordering |
| `compact_*.py` | Dynamic spatial pads / static pads / zero-lattice conv shrinking |
| `bool_cast_rewrites.py` | bool → int cast rewrites for Where/And fusion |
| `bitset_row_template.py` | Shared bitset template for bitset-query tasks |
| `verify_models.py` | Model shape + op validation |
| `batch_fresh_relative.py` | Fresh-example batch relative validation |

## Per-task subdirectories (`solvers/taskNNN/`)

Each of the 131 subdirectories contains one or more `taskNNN_*.py` build scripts that target a specific ARC task. Multiple variants per task reflect the iterative compression history (see [`WORK_LOG_2026-07-11.md`](WORK_LOG_2026-07-11.md) for the chronological log). For example, `solvers/task080/` contains 6+ variants that progressively took task080 from cost 5661 → 4549.

## Zero-cost Einsum search

`build/search_zero_einsum*.py` and `build/find_zero_cost_einsum.py` exhaustively enumerate two-copy and three-copy Einsum equations over all 400 tasks, looking for parameter-free solutions (`cost = 0`). Only tasks 067, 179, and 241 hit zero cost. See [`ZERO_COST_SEARCH_2026-07-12.md`](ZERO_COST_SEARCH_2026-07-12.md) for the search coverage table.

## Reproducibility

- ONNX Runtime is pinned to **1.24.4** (the version used on the Kaggle leaderboard) via `requirements.txt`.
- The submission archive uses a fixed timestamp (`2026-07-12 00:00`) and DEFLATE level 9 so that two runs over the same 400 models produce byte-identical zips.
- Every accepted candidate has a SHA-256 recorded in the ledger, so the rolling history is fully auditable.

## Related files

- [`README.md`](README.md) — top-level overview, badges, quickstart
- [`CHANGELOG.md`](CHANGELOG.md) — version milestones
- [`WORK_LOG_2026-07-11.md`](WORK_LOG_2026-07-11.md) — 3362-line chronological work log
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — how to add a new solver
- [`solvers/README.md`](solvers/README.md) — index of per-task subdirectories
