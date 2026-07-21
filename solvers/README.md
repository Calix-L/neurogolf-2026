# `solvers/` — Single-task ONNX build scripts

This directory contains **693 task-specific ONNX build scripts** organized into **131 per-task subdirectories** plus **150 cross-task utility modules** at the top level.

## Layout

```
solvers/
├── task001/              # 1 or more build scripts for task001
├── task002/
├── ...
├── task400/
├── absorb_*.py           # 150 cross-task graph-surgery utilities
├── commute_*.py
├── compact_*.py
├── bool_cast_rewrites.py
├── batch_fresh_relative.py
└── verify_models.py
```

## Per-task subdirectories

Each `solvers/taskNNN/` contains one or more build scripts that produce a candidate `taskNNN.onnx`. Multiple variants per task reflect the iterative compression history (see [`../WORK_LOG_2026-07-11.md`](../WORK_LOG_2026-07-11.md) for the full chronological log).

Naming: `solvers/taskNNN/taskNNN_<name>.py` — for example:

- `solvers/task080/task080_topk_line_color.py` — 3×30 UINT8 table + TopK line-color extractor (4688 → 4549 cost)
- `solvers/task118/task118_v4_fallback.py` — conservative ambiguity fallback merging v3 with the rolling baseline
- `solvers/task187/task187_rectangle_qconv.py` — rectangle multiscale QConv rewrite

### Largest subdirectories

| Task | Build scripts | Topic |
|---|---|---|
| task017 | 29 | mod-compact broadcast pair left + multiple repairs |
| task187 | 22 | rectangle multiscale / QConv / ablations |
| task158 | 20 | variadic fill max |
| task118 | 20 | binary red / compact baseline / v4 fallback |
| task018 | 20 | bool seed / CSE / pool fuse |

## Cross-task utilities (top-level `solvers/*.py`)

Graph-surgery helpers that operate on any ONNX model:

- `absorb_*.py` — fold constants / squeeze into Einsum / direct OneHot conv bias
- `commute_*.py` — cast / narrowing / widening / variadic reductions
- `compact_*.py` — dynamic spatial pads / static pads / zero-lattice convs
- `bool_cast_rewrites.py` — bool → int cast rewrites
- `bitset_row_template.py` — shared bitset template
- `verify_models.py` — model shape / op validation
- `batch_fresh_relative.py` — fresh-example batch relative validation

## Usage

```bash
# Build a single task candidate
python solvers/task080/task080_topk_line_color.py
# → writes task080.onnx candidate to cwd

# Validate against fresh 10000 ARC-GEN examples
python build/score.py --bundle path/to/test.zip
```

See [`../ARCHITECTURE.md`](../ARCHITECTURE.md) for how `solvers/` fits into the rolling-ledger pipeline.
