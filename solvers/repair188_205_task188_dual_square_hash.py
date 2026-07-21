#!/usr/bin/env python3
"""Detect both square orientations and choose horizontal on an ambiguous tie."""
from pathlib import Path
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "task188_square_hash.onnx"
OUT = Path(__file__).resolve().parent / "task188_dual_square_hash.onnx"

model = onnx.load(SOURCE)
nodes = list(model.graph.node)
square_h = next(i for i, n in enumerate(nodes) if "square_h" in n.output)
patch = [
    helper.make_node("Einsum", ["input", "hash_ca", "hash_wa", "rda_2"], ["hha"],
                     equation="ncrs,c,r,s->n"),
    helper.make_node("Einsum", ["input", "hash_ca", "hash_wb", "rdb_2"], ["hhb"],
                     equation="ncrs,c,r,s->n"),
    helper.make_node("Abs", ["hha"], ["ahha"]),
    helper.make_node("Abs", ["hhb"], ["ahhb"]),
    helper.make_node("Less", ["ahha", "hash_tol"], ["hza"]),
    helper.make_node("Less", ["ahhb", "hash_tol"], ["hzb"]),
    helper.make_node("And", ["hza", "hzb"], ["horizontal_hash"]),
]
# Replace Not(vertical)->horizontal by direct horizontal equality.  This only
# changes the inherently ambiguous both-repeat case, choosing horizontal.
not_node = next(n for n in nodes if "horizontal_hash" in n.output)
nodes.remove(not_node)
square_h = next(i for i, n in enumerate(nodes) if "square_h" in n.output)
nodes[square_h:square_h] = patch
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
