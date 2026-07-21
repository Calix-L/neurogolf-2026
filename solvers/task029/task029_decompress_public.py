#!/usr/bin/env python3
"""Remove the banned batch-axis Compress gate from a public task029 model."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "datasets/afr1ste_neurogolf-6323-15-controlled-public-artifact/task029.onnx"
OUTPUT = HERE / "task029_decompressed_public.onnx"

model = onnx.load(SOURCE)
nodes = list(model.graph.node)
compress = next(n for n in nodes if n.op_type == "Compress")
out = compress.output[0]
compress.CopyFrom(helper.make_node("Identity", ["input"], [out]))

# The public graph used a zero-length shape initializer to reshape length-one
# tensors to scalars.  The official parameter counter rejects zero dimensions;
# Squeeze expresses the same scalar conversion without that initializer.
for node in nodes:
    if node.op_type == "Reshape" and len(node.input) > 1 and node.input[1] == "int64_1036":
        node.op_type = "Squeeze"
        del node.input[1:]
        del node.attribute[:]
        axes = [0, 1, 2, 3] if node.output[0] in {"r0_s_1038", "c0_s_1040"} else [0]
        node.attribute.extend([helper.make_attribute("axes", axes)])

# Exact backward liveness removes the now-dead scalar gate.
needed = {x.name for x in model.graph.output}
live = []
for node in reversed(nodes):
    if any(name in needed for name in node.output if name):
        live.append(node)
        needed.update(name for name in node.input if name)
live.reverse()
del model.graph.node[:]
model.graph.node.extend(live)
kept = [x for x in model.graph.initializer if x.name in needed]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
