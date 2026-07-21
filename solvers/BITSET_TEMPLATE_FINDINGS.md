# Packed row template findings

## Scorer constraint

`local_scorer.py` charges the sum of every inferred intermediate tensor.  A
30x30 boolean mask therefore costs 900 bytes each time it is materialized;
`uint8` does not improve that.  A row mask kept as `[1,1,30,1] UINT32` costs
120 bytes.  The useful pattern is therefore:

1. pack a selected one-hot channel with a strided `Conv` into row words;
2. perform propagation/boundary logic entirely on row words;
3. unpack exactly once, immediately before the final output-producing node.

The implementation is in `bitset_row_template.py`.

## task338 PoC

`build_task338_row_bitset.py` implements rectangle-side detection and a
parallel prefix XOR in packed rows.  Its interior mask matched 50,000/50,000
fresh ARC-GEN examples.  The produced ONNX has params=262, memory=7020 and
cost=7282.  It is intentionally not ledger-ready: task338 replaces all source
pixels with background, so the model also has to recreate the dynamic valid
grid and channel-0 plane.  Adding that output-domain reconstruction destroys
the required 0.5-log-point gain.  The PoC model only emits the channel-3 mask
and therefore does not pass the full fixed examples.

The packed rule is reusable:

```
red rows -> vertical-neighbor side events -> prefix_xor(events)
         -> remove outline -> interior row bits -> one final unpack
```

## task204 lower bound

task204 needs two independently colored spatial masks (red/orange), plus the
original blue outline and background.  Its v86 tail already uses the compact
minimum: a four-plane 20x20 `uint8` state (1600 bytes) consumed directly by the
final `QLinearConv`.  Packed detection saves memory, but unpacking two or three
independent planes costs more than the dense detector savings.  A 30-column
byte-chunk unpack was measured at about 3.66 KB per independent plane.  Thus a
cost below 6206 is not reachable with the available standard ONNX bitwise
operators unless a new operator can consume packed words directly into the
final output.

## Best next targets

The template should be applied only where the final node can preserve `input`
and overlay one constant color with a single broadcast `Where`.  Current
priority candidates are task367 (gray-box interiors to one yellow color), then
task064 (single-color row/column extension), then task025 (line-adjacent marker
propagation).  Avoid multi-color fills unless their labels remain packed until
a single output-producing operation.
