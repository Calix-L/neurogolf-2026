# PR Template

## Description

Brief description of what this PR changes.

## Type of change

- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New solver / new `build_taskNNN_*.py` script
- [ ] Refactor (semantic-preserving ONNX graph rewrite)
- [ ] Documentation update
- [ ] CI / tooling

## Which task(s) affected?

List `taskNNN` numbers. If global (pipeline / scoring), say "all".

## Validation

- [ ] `python -m py_compile <changed files>` passes
- [ ] `python build/score.py --bundle ...` returns expected local points
- [ ] `fresh 10000` ARC-GEN examples: zero divergence (if changing a solver)
- [ ] `fixed 265/266` examples: all pass (if changing a solver)
- [ ] ORT 1.24.4 复验预测 +gain 与 fresh 真值一致

## Checklist

- [ ] My code follows the style (`isort` + `black`, line length 100)
- [ ] I added a brief line in `WORK_LOG_2026-07-11.md` under the next version slot
- [ ] No new `*.onnx`, `*.pt`, `__pycache__/`, or large files committed
- [ ] `pre-commit run --all-files` passes (if installed)
