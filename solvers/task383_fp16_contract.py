#!/usr/bin/env python3
"""Use exact fp16 binary bases only for task383's final contraction."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task383_rank2_sparse.onnx"
OUTPUT = HERE / "task383_rank2_fp16.onnx"

model = onnx.load(SOURCE)
g = model.graph
by_output = {out: node for node in g.node for out in node.output}

# All final-contraction features and weights are small exact integers.  Cast
# only these compact vectors, leaving the reductions over float32 input intact.
names = ["Ich", "boxp", "br", "ebr", "rm", "gr2", "bc", "ebc", "cm", "gc2"]
for name in names:
    producer = by_output[name]
    pos = next(i for i, node in enumerate(g.node) if node is producer) + 1
    out = name + "_f16"
    g.node.insert(pos, helper.make_node("Cast", [name], [out], to=TensorProto.FLOAT16,
                                        name=out))

for target in ["V", "baseB", "baseC"]:
    node = by_output[target]
    node.input[:] = [name + "_f16" if name in names else name for name in node.input]

for tensor in g.initializer:
    if tensor.name in {"Zc", "W"}:
        array = numpy_helper.to_array(tensor).astype(np.float16)
        tensor.CopyFrom(numpy_helper.from_array(array, tensor.name))

g.output[0].type.tensor_type.elem_type = TensorProto.FLOAT16
del g.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
