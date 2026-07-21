# Zero-cost single-node search (2026-07-12)

## Reproducible hits

Only tasks **067, 179, and 241** passed every fixed example in the searched
legal parameter-free families.  These are already present in `tmp_v86` at
official local cost zero.

## Search coverage

- Audited the existing `find_zero_cost_einsum.py`.  Its ordinary two-copy
  family has 228 equations; its three-copy branch has only 64 compact
  equations.
- Exhausted 558 canonical two-copy Einsums including repeated spatial labels
  (diagonal extraction) over all 400 tasks.  Hits: 067/179/241 only.
- Exhausted the broader original two-copy family with up to four reduction
  labels over all 400 tasks.  Hits: 067/179/241 only.
- Exhausted 1,344 three-copy equations with one spatial reduction label over
  all 400 tasks.  Hits: 067/179/241 only.
- Exhausted 6,384 three-copy equations with two spatial reduction labels over
  all 400 tasks.  The 400 per-task result files are in
  `zero_scan_e3r2/task*.json`.  Hits: 067/179/241 only.
- Exhausted 18,720 four-copy equations on the most plausible relational tasks
  024/043/047/052/067/103/129/166/179/195/241/291/299/312/326/339/389.
  Hits: 067/179/241 only.
- Scanned 87,404 workspace ONNX paths with 32 processes.  There are only 19
  unique parameter-free, single-node, direct-output models; all valid ones are
  repetitions of the known task067 Einsum or task179/241 Transpose models.
- Tested all fixed examples for Identity, every shape-compatible Transpose,
  MatMul self-products, flips, full-canvas Pad translations, Pad edge/reflect
  shifts, Max/Average/LpPool support patterns (kernels through 30 and the only
  shape-compatible stride-2 case), old-opset Affine/Scale/ImageScaler/Crop,
  Trilu, LayerNormalization/RMSNormalization, and standard Attention including
  causal and QK-output modes.  No additional hit survived the fixed set.

## Search-speed improvements

`search_zero_einsum3_relational.py` and
`search_zero_einsum4_shortlist.py` use two exact reductions:

1. Positive Einsums can be evaluated on a square whose side is the maximum
   logical input/output dimension for that example.  Removing the all-zero
   tail of the 30x30 canvas cannot change a positive output or a reduction.
2. Since every operand is the same graph input, operand permutations are
   exactly equivalent.  Sorting operand specifications reduces the
   three-copy/two-reduction family from 6,384 equations to 1,100 (about 5.8x)
   and the four-copy family by almost 4! in the generic case.

The three-copy scanner also rejects tasks that create an output color absent
from the corresponding input example, a necessary impossibility condition for
the searched `c/k` channel-label family.

## Evidence interpretation

Kaggle discussion 715448 contains an unaccompanied claim of nine cost-zero
tasks.  Discussion 723801 (2026-07-08) says one community group had found four,
but does not reveal the fourth task or a model.  The legal reproducible evidence
available locally still establishes only the three known tasks; the remaining
claims may require an operator family not represented here, a private trick, or
may conflate full points (`cost <= 1`) with literal zero cost.
