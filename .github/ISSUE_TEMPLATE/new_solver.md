---
name: New solver proposal
about: Propose a new or improved task-specific ONNX solver
title: "[SOLVER] "
labels: enhancement
assignees: ''
---

## Task

`taskNNN` (1..400)

## Idea

Describe the ONNX rewrite strategy (Einsum pattern, QLinearConv fusion, cast rewrites, etc).

## Expected gain

Predicted `cost` reduction (before → after) and `points` delta on the local scorer.

## Validation

- [ ] `fresh 10000` ARC-GEN examples zero-divergence
- [ ] `fixed 265/266` examples pass
- [ ] ORT 1.24.4 official复验预测 +`gain`
- [ ] No regression on other tasks

## Code

```python
# proposed build_*.py
```
