#!/usr/bin/env python3
"""Run task009's exact equality contraction entirely in UINT8."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v89/task009.onnx"
OUT = Path(__file__).resolve().parent / "task009_uint8_einsum.onnx"

model = onnx.load(SOURCE)
nodes = list(model.graph.node)
by_out = {o: n for n in nodes for o in n.output}
cast = by_out["onehot16"]
next(a for a in cast.attribute if a.name == "to").i = TensorProto.UINT8

# UINT8 products and sums stay far below 255: a logical row/column has at most
# ten cells and the selected pairs for a target share one generator color.
by_out["h_between"].output[0] = "h_u8"
by_out["v_between"].output[0] = "v_u8"
nodes = [n for n in nodes if not (set(n.output) & {"h_u8", "v_u8"}) or n.op_type == "Einsum"]

for name in ("cv16", "sepA"):
    value = next(x for x in model.graph.initializer if x.name == name)
    arr = numpy_helper.to_array(value).astype(np.uint8)
    value.CopyFrom(numpy_helper.from_array(arr, name=name))

del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
