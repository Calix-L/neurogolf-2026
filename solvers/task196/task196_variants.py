#!/usr/bin/env python3
"""Build fast flood-fill radius variants for task196."""
from pathlib import Path
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v91/task196.onnx"
OUT = Path(__file__).resolve().parent


def build(kernels):
    src = onnx.load(BASE)
    # Preserve crop/cast/QLinearConv and final Pad/Where. Replace the chain.
    nodes = list(src.graph.node[:3])
    cur = "bad"
    for i, k in enumerate(kernels):
        pooled = f"p{i}"
        nodes.append(helper.make_node("MaxPool", [cur], [pooled],
                                      kernel_shape=[k, k], pads=[k//2]*4,
                                      strides=[1, 1]))
        if i != len(kernels)-1:
            cur = f"b{i}"
            nodes.append(helper.make_node("Min", [pooled, "blue"], [cur]))
        else:
            cur = pooled
    nodes.append(helper.make_node("Less", [cur, "blue"], ["green"]))
    nodes.extend(list(src.graph.node[13:]))
    del src.graph.node[:]
    src.graph.node.extend(nodes)
    name = "x".join(map(str, kernels))
    out = OUT / f"task196_k{name}.onnx"
    onnx.checker.check_model(src, full_check=True)
    onnx.save(src, out)
    print(out)


for ks in ([3], [5], [7], [9], [11], [3,3], [5,5], [7,7], [3,5], [5,3], [3,7], [7,3]):
    build(ks)

for ks in ([3,3,3], [3,3,5], [3,5,3], [5,3,3], [5,5,3], [3,5,5],
           [3,3,3,3], [3,3,3,5], [3,3,5,3], [3,5,3,3], [5,3,3,3]):
    build(ks)
