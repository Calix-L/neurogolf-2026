#!/usr/bin/env python3
"""Reuse task367's one-channel background slice in span detectors."""
from pathlib import Path
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v168_task148_concat_cast" / "task367.onnx"
OUT = Path(__file__).resolve().parent / "task367_shared_background.onnx"

m = onnx.load(SRC)
g = m.graph
for n in g.node:
    if n.output == ["v_z"]:
        n.CopyFrom(helper.make_node("Gather", ["v_u8", "st1"], ["v_z"], axis=1))
    elif n.output == ["v_s1h"]:
        n.input[0] = "v_z"
    elif n.output == ["v_s1v"]:
        n.input[0] = "v_z"
    elif n.output == ["v_col"]:
        # Only positivity is consumed before the first background-mask Min,
        # so channel max is exactly equivalent to the old sum convolution.
        n.CopyFrom(helper.make_node("ReduceMax", ["v_main", "en1"], ["v_col"], keepdims=1))

for name in ("Wh", "Wv"):
    old = next(x for x in g.initializer if x.name == name)
    arr = numpy_helper.to_array(old)[:, :1].copy()
    old.CopyFrom(numpy_helper.from_array(arr, name))
used = {x for n in g.node for x in n.input if x}
kept = [x for x in g.initializer if x.name in used]
del g.initializer[:]
g.initializer.extend(kept)
del g.value_info[:]
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
