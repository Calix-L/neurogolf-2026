"""Derive task148 cyan-row occupancy from its already-computed marker column."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v90" / "task148.onnx"
OUTPUT = Path(__file__).resolve().parent / "task148_marker_argmax.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    reduce_i = next(i for i, n in enumerate(nodes) if n.output == ["row_c8_f"])
    cast_i = next(i for i, n in enumerate(nodes) if n.output == ["row_has_8"])
    assert cast_i == reduce_i + 1
    del nodes[reduce_i:cast_i + 1]
    marker_i = next(i for i, n in enumerate(nodes) if n.output == ["marker_col"])
    marker = nodes.pop(marker_i)
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([0], dtype=np.int64), "zero_i64")
    )
    nodes[reduce_i:reduce_i] = [
        marker,
        helper.make_node("Greater", ["marker_col", "zero_i64"], ["row_has_8"]),
    ]
    used = {name for n in nodes for name in n.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
