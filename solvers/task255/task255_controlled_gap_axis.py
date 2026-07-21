"""Repair task255 controlled solver's main-artery axis selection."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task255.onnx"
OUTPUT = Path(__file__).resolve().parent / "task255_controlled_gap_axis.onnx"


model = onnx.load(SOURCE)
nodes = list(model.graph.node)
cast_index = next(index for index, node in enumerate(nodes)
                  if node.output and node.output[0] == "hasv")
replacement = [
    onnx.helper.make_node("Sub", ["vfi", "vji"], ["vgap"]),
    onnx.helper.make_node("Sub", ["hfi", "hji"], ["hgap"]),
    onnx.helper.make_node("GreaterOrEqual", ["vgap", "hgap"], ["hasv"]),
]
nodes[cast_index:cast_index + 1] = replacement
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
