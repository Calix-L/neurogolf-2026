# task091 scorer-size risk closure

Baseline: `tmp_v120/task091.onnx` (identical to `tmp_v121/task091.onnx`).

Candidates:

- `task091_output_pad.onnx`: keep the cropped label as UINT8, decode it to ten
  BOOL channels, and make Pad the final/free output operator.
- `task091_output_pad_float.onnx`: also remove the full 15x15 UINT8 Cast and
  retain FLOAT labels through the dynamic crop.

## Correctness

- Official fixed examples: 266/266 for both candidates.
- Independent relative ARC-GEN runs already passed 10,000 + 10,000 examples.
- Additional fresh run: UINT8 candidate 100,000/100,000 at seed 91910000,
  FLOAT candidate 100,000/100,000 at seed 191910000; zero differences and zero
  skipped baseline errors in both runs.

The rewrite is algebraically exact: Equal is elementwise and the final Pad uses
constant zero. Since `Equal(crop, decode)` is BOOL and zero-padding BOOL means
false, it is identical to `Equal(Pad(crop, zero), decode)` because none of the
decode labels is zero. The FLOAT variant is also exact because Conv produces
only the exactly representable integers 1, 2, and 3 before the removed Cast.

## Exhaustive legal-size profiling

The generator source selects input width/height independently in 9..15 and
zoom/output width/height independently in 3..input_dimension-1, so every legal
output dimension is in 3..14. `task091_size_profile.py` ran the ORT 1.24.4
official-style profiler for all 144 legal output-size pairs for all three
models. The observed cost depends only on output area `A = height * width` and
fits these exact formulas with zero exceptions:

```
baseline cost = 2186 + A
UINT8 candidate cost = 1286 + 11*A
FLOAT candidate cost = 1151 + 14*A
```

Therefore:

- UINT8 improves when `A < 90`, ties at `A = 90`, and worsens when `A > 90`.
  Among attainable areas the last improvement is A=88 and first worsening is
  A=91.
- FLOAT improves through attainable A=78 and worsens starting at A=80. Its
  real-valued crossover is A=1035/13=79.615...
- Worst legal 14x14 case: baseline 2382; UINT8 3442 (delta +1060, score gain
  -0.368112); FLOAT 3895 (delta +1513, score gain -0.491753).
- Best legal 3x3 case: baseline 2195; UINT8 1385 (delta -810, gain +0.460482);
  FLOAT 1277 (delta -918, gain +0.541668).

The complete 144-size profiler table and the 100,000-sample size histogram are
in `task091_size_profile_100k.json`.

## Fresh 100k single-example distribution

Seed 91091091:

| Candidate | Mean cost delta | Mean log-score gain | Improving | Equal | Worsening |
|---|---:|---:|---:|---:|---:|
| UINT8 | -408.88280 | +0.21606915 | 89.338% | 1.377% | 9.285% |
| FLOAT | -396.54764 | +0.21754085 | 84.319% | 0% | 15.681% |

If a grader profiles several independently generated cases in one trace, the
relevant area is their maximum. The empirical 100k CDF gives:

| Cases in one trace | UINT8 expected gain / P(gain>0) | FLOAT expected gain / P(gain>0) |
|---:|---:|---:|
| 1 | +0.21607 / 89.34% | +0.21754 / 84.32% |
| 3 | +0.08229 / 71.30% | +0.04669 / 59.95% |
| 5 | +0.02428 / 56.91% | -0.02572 / 42.62% |
| 10 | -0.04625 / 32.39% | -0.11239 / 18.17% |
| 50 | -0.17318 / 0.36% | -0.26487 / 0.02% |
| 250 | -0.25977 / approximately 0% | -0.36660 / approximately 0% |

## All-size-safe route audit

No high-gain all-size-safe variant was found in this tail-reordering family.
The fixed padded UINT8 label costs 900 bytes, while decoding before Pad costs
10 bytes per output cell (plus the cropped label); this creates the proven
crossover above. Keeping FLOAT removes the 225-byte full Cast but increases
the area slope further.

- ONNX `If` cannot provide a lazy size branch under this scorer: graph-valued
  node attributes make `calculate_memory` reject the model as unscorable.
- `Where` is eager, so both branches and both large intermediates are charged.
- A tighter fixed Conv crop is not valid for all generator inputs: legal 15x15
  inputs can place a 14x14 zoom against the last row and column.
- Keeping baseline's Equal-last tail is the only audited option in this family
  that avoids a large-output regression. The apparently duplicate `[2,3]`
  axes initializers cannot be aliased: Slice's starts/ends/axes share INT32,
  while Pad requires INT64. ONNX full shape inference rejects the attempted
  alias for inconsistent `Tind`.

Recommendation: do not treat either direct-output candidate as hidden-score
safe unless the competition grader is known to profile at most a few cases.
If accepting speculative single-case expected value, UINT8 has much lower tail
risk and nearly the same expected gain as FLOAT; it is the preferable candidate.
