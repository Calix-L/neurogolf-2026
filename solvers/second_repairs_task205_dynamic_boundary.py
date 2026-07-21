#!/usr/bin/env python3
"""Use the clean box columns, rather than a fixed count, to find boundaries."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+/task205.onnx"
OUT = Path(__file__).resolve().parent / "task205_dynamic_boundary.onnx"

model = onnx.load(SOURCE)
nodes = list(model.graph.node)
hit = next(n for n in nodes if "colHit" in n.output)
i = nodes.index(hit)
nodes[i:i + 1] = [
    helper.make_node("Greater", ["colCnt", "high"], ["fullCols"]),
    helper.make_node("Cast", ["fullCols"], ["fullColsF"], to=onnx.TensorProto.FLOAT),
    helper.make_node("ReduceSum", ["fullColsF", "axRed"], ["fullColCount"], keepdims=1),
    helper.make_node("Greater", ["fullColCount", "twohalf"], ["isTall10"]),
    helper.make_node("Where", ["isTall10", "high", "thr"], ["colThreshold"]),
    helper.make_node("Greater", ["colCnt", "colThreshold"], ["colHit"]),
]
del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.initializer.append(numpy_helper.from_array(np.asarray(9.5, np.float32), name="high"))
model.graph.initializer.append(numpy_helper.from_array(np.asarray(2.5, np.float32), name="twohalf"))
onnx.checker.check_model(model)
onnx.save(model, OUT)
print(OUT)
