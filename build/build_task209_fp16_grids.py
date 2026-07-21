#!/usr/bin/env python3
"""Probe FP16 GridSample coordinate tensors for task209."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v252_exact_rolling/task209.onnx"
OUT = ROOT / "solvers_agent_task209_grid_prune/task209_fp16_grids.onnx"

m = onnx.load(SRC)
OUT.parent.mkdir(exist_ok=True)
for i, init in enumerate(m.graph.initializer):
    if init.name == "grid_base":
        m.graph.initializer[i].CopyFrom(
            numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), "grid_base")
        )

nodes = []
for n in m.graph.node:
    if n.output == ["gridP_scaled"]:
        nodes.append(helper.make_node("Cast", ["s"], ["s_fp16"], to=TensorProto.FLOAT16))
        n.input[1] = "s_fp16"
    elif n.output == ["gridP"]:
        nodes.append(helper.make_node("Cast", ["originP"], ["originP_h"], to=TensorProto.FLOAT16))
        n.input[1] = "originP_h"
    elif n.output == ["gridK"]:
        nodes.append(helper.make_node("Cast", ["originK"], ["originK_h"], to=TensorProto.FLOAT16))
        n.input[1] = "originK_h"
    nodes.append(n)
del m.graph.node[:]
m.graph.node.extend(nodes)
del m.graph.value_info[:]
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
