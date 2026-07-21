"""Repair public task205's color choice using same-color adjacency counts."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external/neurogolf7300/submission7300+" / "task205.onnx"
OUT = Path(__file__).with_name("task205_color_adjacency.onnx")

model = onnx.load(SOURCE)
nodes = list(model.graph.node)
assert nodes[0].op_type == "Einsum" and nodes[0].output[0] == "counts"
coords = np.asarray([[i, i + 1] for i in range(29)], dtype=np.int64)
adj = helper.make_sparse_tensor(
    numpy_helper.from_array(np.ones(29, dtype=np.float32), name="adj"),
    numpy_helper.from_array(coords, name="adj_indices"),
    [30, 30],
)
nodes[:1] = [
    helper.make_node("Einsum", ["input", "input", "adj"], ["hpair"],
                     equation="bkrc,bkrd,cd->bk"),
    helper.make_node("Einsum", ["input", "input", "adj"], ["vpair"],
                     equation="bkrc,bksc,rs->bk"),
    helper.make_node("Sum", ["hpair", "vpair"], ["counts"]),
]
del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.sparse_initializer.append(adj)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
