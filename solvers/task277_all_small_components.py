#!/usr/bin/env python3
"""Mark every component smaller than the two full-size task277 sprites."""

from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task277.onnx")
graph = model.graph

reduce = next(node for node in graph.node if "min_size" in node.output)
reduce.op_type = "ReduceMax"
compare = next(node for node in graph.node if "red_flat" in node.output)
compare.op_type = "Less"

onnx.checker.check_model(model, full_check=True)
target = HERE / "task277_all_small_components.onnx"
onnx.save(model, target)
print(target)
