"""Blend public total count with a compact row-coherence color score."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external/neurogolf7300/submission7300+" / "task205.onnx"
HERE = Path(__file__).resolve().parent

for alpha in (0.05, 0.1, 0.25, 0.5, 0.75, 1.0):
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    # Keep raw counts, then send a mixed score to the existing ArgMax.
    nodes[0].output[0] = "raw_counts"
    nodes[1:1] = [
        helper.make_node("Einsum", ["input", "input", "alpha"], ["coherence"],
                         equation="nchw,ncha,->nc"),
        helper.make_node("Add", ["raw_counts", "coherence"], ["counts"]),
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.append(numpy_helper.from_array(
        np.asarray(alpha, dtype=np.float32), name="alpha"))
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, HERE / f"task205_mix_{alpha:.2f}.onnx")
