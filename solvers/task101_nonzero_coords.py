"""Replace task101's padded TopK red-coordinate list with exact dynamic NonZero."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v90" / "task101.onnx"
OUTPUT = Path(__file__).resolve().parent / "task101_nonzero_coords.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    start = next(i for i, node in enumerate(nodes) if node.output == ["bc"])
    end = next(i for i, node in enumerate(nodes) if node.output == ["bi"])
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([0], dtype=np.int64), "nz_axis0")
    )
    replacement = [
        helper.make_node("NonZero", ["3"], ["red_nz"]),
        helper.make_node("Squeeze", ["red_nz", "nz_axis0"], ["red_flat64"]),
        helper.make_node("Cast", ["red_flat64"], ["bg"], to=TensorProto.INT32),
        helper.make_node("Div", ["bg", "g"], ["bh"]),
        helper.make_node("Mod", ["bg", "g"], ["bi"], fmod=0),
    ]
    nodes = nodes[:start] + replacement + nodes[end + 1:]

    # Every NonZero entry is valid; the old bf mask only rejected padded TopK
    # slots.  Preserve the downstream name without allocating another tensor.
    valid = next(i for i, node in enumerate(nodes) if node.output == ["bt"])
    assert nodes[valid].op_type == "And" and list(nodes[valid].input) == ["bf", "bs"]
    nodes[valid] = helper.make_node("Identity", ["bs"], ["bt"])

    # Remove initializers used only by the deleted padded-ranking path.
    used = {name for node in nodes for name in node.input}
    kept = [item for item in model.graph.initializer if item.name in used]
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
