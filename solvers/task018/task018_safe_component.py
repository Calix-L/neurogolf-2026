#!/usr/bin/env python3
"""Exact task018 component compaction without shortening mask propagation."""
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))
from opt_common import topological_sort  # pylint: disable=wrong-import-position

OUT = Path(__file__).resolve().parent / "task018_safe_component.onnx"
m = onnx.load(ROOT / "tmp_v98/task018.onnx")
removed = {"seed1_window", "seed2_window", "safe_name_431", "safe_name_122",
           "safe_name_437"}
nodes = []
for node in m.graph.node:
    if any(output in removed for output in node.output):
        continue
    node.input[:] = ["safe_name_430" if value == "safe_name_431" else value
                     for value in node.input]
    if node.output and node.output[0] == "safe_name_117":
        node.op_type = "Min"
        node.input[:] = ["seed1_rows", "seed1_cols", "safe_name_116"]
    if node.output and node.output[0] == "safe_name_432":
        node.op_type = "Min"
        node.input[:] = ["seed2_rows", "seed2_cols", "safe_name_430"]
    if node.output and node.output[0] in {
            "safe_name_123", "safe_name_148", "safe_name_438", "safe_name_467"}:
        old = node.output[0]
        source = "safe_name_121" if old in {"safe_name_123", "safe_name_148"} else "safe_name_436"
        axis = 2 if old in {"safe_name_123", "safe_name_438"} else 3
        temporary = "ana_" + old
        node.input[:] = [source]
        node.output[:] = [temporary]
        for attribute in node.attribute:
            if attribute.name == "axes":
                attribute.ints[:] = [axis]
        nodes.extend([node, helper.make_node("Reshape", [temporary, "ana_shape11"], [old])])
        continue
    nodes.append(node)

del m.graph.node[:]
m.graph.node.extend(nodes)
m.graph.initializer.append(numpy_helper.from_array(np.asarray([11], np.int64), "ana_shape11"))
kept = [value for value in m.graph.value_info if value.name not in removed]
del m.graph.value_info[:]
m.graph.value_info.extend(kept)
m = topological_sort(m)
m = onnx.shape_inference.infer_shapes(m, strict_mode=False)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
