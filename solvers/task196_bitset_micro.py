#!/usr/bin/env python3
"""Exact task196 packed-bitset solver with small vertical-neighbor cleanup."""
from pathlib import Path
import runpy
import onnx
from onnx import helper

HERE = Path(__file__).resolve().parent
SOURCE_BUILDER = HERE.parent / "solvers_agent_task196_bitset_lastday" / "build_bitset.py"
runpy.run_path(str(SOURCE_BUILDER), run_name="__main__")
src = SOURCE_BUILDER.parent / "task196_bitset.onnx"
m = onnx.load(src)
nodes = list(m.graph.node)
out = []
for n in nodes:
    if n.output == ["bn_padded"]:
        continue
    if n.output == ["bn_up"]:
        out.append(helper.make_node("Gather", ["packed4", "dilate_up_idx"], ["bn_up"], axis=1))
    elif n.output == ["bn_down"]:
        out.append(helper.make_node("Gather", ["packed4", "dilate_down_idx"], ["bn_down"], axis=1))
    else:
        out.append(n)
del m.graph.node[:]
m.graph.node.extend(out)
del m.graph.value_info[:]
onnx.checker.check_model(m, full_check=True)
dest = HERE / "task196_bitset_micro.onnx"
onnx.save(m, dest)
print(dest)
