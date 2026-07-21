#!/usr/bin/env python3
"""Collapse the final two masked dilation rounds into one radius-2 round."""
from pathlib import Path
import onnx
from onnx import helper

HERE = Path(__file__).resolve().parent
m = onnx.load(HERE / "task076_remap.onnx")
g = m.graph
for out in ("source_step1_pool", "source_step2_mask", "source_step2_pool", "source_step3_mask"):
    node = next(n for n in g.node if out in n.output)
    g.node.remove(node)
cast = next(n for n in g.node if n.output and n.output[0] == "source_component")
cast.input[0] = "source_wide_mask"
at = list(g.node).index(cast)
g.node.insert(at, helper.make_node("MaxPool", ["source_step1_mask"], ["source_wide_pool"],
                                   kernel_shape=[5,5], pads=[2,2,2,2], strides=[1,1],
                                   name="source_wide_pool"))
g.node.insert(at+1, helper.make_node("Where", ["all_mask", "source_wide_pool", "zero_u8"],
                                     ["source_wide_mask"], name="source_wide_mask"))
onnx.checker.check_model(m, full_check=True)
target=HERE/'task076_wide_propagation.onnx';onnx.save(m,target);print(target)
