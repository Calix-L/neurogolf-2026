# Changelog

All notable changes to this repository are documented here.
The full per-version log (v1 → v325, 3362 lines) is in [`WORK_LOG_2026-07-11.md`](WORK_LOG_2026-07-11.md).

Format: Keep a Changelog 1.1.0, this project adheres to Semantic Versioning at the *submission-archive* level only — individual task solvers (`solvers/taskNNN_*.py`) are unversioned and evolve continuously.

## [Unreleased]

## [v325] — 2026-07-16

### Added
- `solvers/task118/task118_v4_fallback.py`: conservative ambiguity fallback merging task118 v3 with the rolling baseline.
- `solvers_agent_task118_lastday_semantic/` family: `build_v4_fallback.py`, `build_complete_cross.py`, `analyze_selector.py`, `search_reference.py`.

### Notes
- Original `submission.zip` for this version was lost during repository cleanup; the archive is not reproducible without rerunning the v4 fallback build over the v324 baseline.

## [v324] — 2026-07-13 — **LB 7411.14** (highest completed)

### Added
- Six semantic-equivalent tail compressions merged into the rolling baseline:
  - `task017`: 1498 → 1496
  - `task174`: 2350 → 2349
  - `task192`: 3948 → 3947
  - `task280`: 3575 → 3574
  - `task286`: 18458 → 18454
  - `task361`: 2955 → 2954
- Independent ORT 1.24.4 audit predicts **+0.00285**; all 6 fixed-example suites pass.
- Submission archive SHA-256: `57a8ffd83493f80df728ca9248c4e30775a736de1586eb2ce44584dcdab52b3a`.
- Kaggle submission ref `54740651`, status COMPLETE, Public **7411.14**.

## [v323] — 2026-07-13

### Notes
- A/B test for `task187` `rectangle_multiscale` semantic repair. The candidate reduces generator-distribution errors (554 → 25) but loses **−1.26** against the hidden set because of increased cost. Candidate **permanently rejected**, not rolled into the ledger.

## [v322] — 2026-07-13 — LB 7411.13

### Added
- Mechanical ONNX semantic-preserving scan across the rolling baseline; 14 tasks merged.
- Largest wins: `task101` 9478 → 8914, `task165` 2307 → 2277, `task286` 18567 → 18458.
- Additional CSE / dead-end / identity / initializer dedup on tasks 004, 017, 054, 092, 133, 219, 243, 346, 366, 367, 387.

## [v321] — 2026-07-12 — LB 7411.05

### Added
- `task367` boundary/vertical QConv strict fusion. The boundary score `s2` and vertical six-cell seed score `sv` satisfy `(s2 > 0) OR (sv > 0) == (5 * s2 + sv > 0)`, allowing the two same-column kernels to collapse into a 7×1 dual-channel QConv. `task367` 11469 → 11037.

## [v320] — 2026-07-12 — LB 7411.01

### Added
- `task191` direct zero-point renderer. Reuses the raw color codes (`bg=(0,1)`, `blue=(0,0)`, `yellow=(2,1)`) and a zero-bias linear decode with input zero-point = 1; right-bottom pad to 30×30. Removes the Max529 and the old Pad900. `task191` 9245 → 8879.

## [v319] — 2026-07-12 — LB 7400.97

### Added
- `task066` bitset-query structural rewrite (5254 → 4656), then further compressed (4656 → 4432) using UINT32 shifts in place of the row-3 MaxPool.
- `task080` table + TopK line-color extractor (4688 → 4549) replacing the FP16 renderer mod/div chain with a 3×30 UINT8 table.

## [v315] — 2026-07-11 — LB 7410.68

### Added
- `task080` legal-stride-only (3/4/5) dense three-branch selector bank sampling inside the Einsum, removing the dynamic 10×30 FLOAT OneHot. `task080` 5661 → 5111.
- `task182` 256-multiple encoding of gray-frame / target color with UINT8 modulo, keeping only the target color and fusing color-id with the binary mask. `task182` 5375 → 4962.

## Earlier milestones

| Version | Date | Public LB | Highlight |
|---|---|---|---|
| v109 | 2026-07-09 | 7051.67 | First personal submission, single-LGBM-style baseline |
| v56  | 2026-07-08 | ~7268  | Restored 1k v3 + task270 |
| v1   | 2026-07-11 | — | Repository intake from `/home/share/user/lzx/kaggle/neurogolf-2026/` |

[Unreleased]: https://github.com/calixlin/neurogolf-2026/compare/v325...HEAD
[v325]: https://github.com/calixlin/neurogolf-2026/releases/tag/v325
[v324]: https://github.com/calixlin/neurogolf-2026/releases/tag/v324
[v323]: https://github.com/calixlin/neurogolf-2026/releases/tag/v323
[v322]: https://github.com/calixlin/neurogolf-2026/releases/tag/v322
[v321]: https://github.com/calixlin/neurogolf-2026/releases/tag/v321
[v320]: https://github.com/calixlin/neurogolf-2026/releases/tag/v320
[v319]: https://github.com/calixlin/neurogolf-2026/releases/tag/v319
[v315]: https://github.com/calixlin/neurogolf-2026/releases/tag/v315
