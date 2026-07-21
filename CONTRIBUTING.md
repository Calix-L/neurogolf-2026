# Contributing

Thank you for considering a contribution to **neurogolf-2026**. This repository is a personal Kaggle competition entry, but ONNX graph-surgery improvements are welcome.

## Scope

Accepted contributions fall into three buckets:

1. **New or improved task solver** — a new `solvers/taskNNN_<name>.py` that produces a smaller-cost ONNX for one of the 400 ARC tasks while keeping exact-match semantics on `fresh 10000` ARC-GEN examples.
2. **Pipeline improvement** — changes to `pipeline/build_submission_from_ledger.py` or related scripts that make archive assembly faster, safer, or more auditable.
3. **Documentation** — corrections or additions to `README.md`, `CHANGELOG.md`, `WORK_LOG_2026-07-11.md`, or any `*.md` notes.

**Out of scope:** submissions of finished `submission.zip` archives, Kaggle LB data dumps, or anything that leaks private test-set information.

## Before you start

- Python 3.11
- `pip install -r requirements.txt`
- `pip install pre-commit && pre-commit install`

## Workflow

1. Fork the repo, create a feature branch (`feat-taskNNN-<name>` or `fix-<scope>`).
2. Make your change. If it touches a task solver, also add a one-line entry to `WORK_LOG_2026-07-11.md` under the next version slot.
3. Run `pre-commit run --all-files` and fix any reported issues.
4. Validate the solver:
   ```bash
   python -m py_compile solvers/taskNNN_<name>.py
   python solvers/taskNNN_<name>.py   # must produce a taskNNN.onnx
   python build/score.py --bundle path/to/your/test.zip
   ```
5. For solver changes: verify zero divergence on `fresh 10000` ARC-GEN examples and all `fixed 265/266` examples.
6. Open a PR using the template in `.github/PULL_REQUEST_TEMPLATE.md`.

## Style

- `isort` + `black`, line length 100, Python 3.11+ syntax (PEP 604 unions, etc.).
- Docstrings at the top of each `build_*.py` describing the ONNX rewrite strategy.
- No `__pycache__/`, `*.pyc`, `*.onnx`, `*.pt`, or large files in commits.
- Conventional commit subjects: `feat:`, `fix:`, `refactor:`, `docs:`, `ci:`, `chore:`.

## License

By contributing you agree that your contributions will be licensed under the MIT license (see [`LICENSE`](LICENSE)).
