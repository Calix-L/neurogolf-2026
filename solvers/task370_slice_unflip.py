"""Replace task370's two dense unflip Gathers with one strided Slice."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v91" / "task370.onnx"
OUTPUT = Path(__file__).resolve().parent / "task370_slice_unflip.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    first = next(i for i, n in enumerate(nodes) if n.output == ["ridx"])
    last = next(i for i, n in enumerate(nodes) if n.output == ["T"])
    for name, values in {
        "sl_zero2": [0, 0],
        "sl_19x2": [19, 19],
        "sl_20x2": [20, 20],
        "sl_m21x2": [-21, -21],
        "sl_one2": [1, 1],
        "sl_mone2": [-1, -1],
    }.items():
        model.graph.initializer.append(
            numpy_helper.from_array(np.array(values, np.int64), name)
        )
    replacement = [
        helper.make_node("Concat", ["row_pos", "col_pos"], ["flip_pos"], axis=0),
        helper.make_node("Where", ["flip_pos", "sl_zero2", "sl_19x2"], ["sl_starts"]),
        helper.make_node("Where", ["flip_pos", "sl_20x2", "sl_m21x2"], ["sl_ends"]),
        helper.make_node("Where", ["flip_pos", "sl_one2", "sl_mone2"], ["sl_steps"]),
        helper.make_node("Slice", ["Tc", "sl_starts", "sl_ends", "ax23", "sl_steps"], ["T"]),
    ]
    nodes[first:last + 1] = replacement
    used = {name for n in nodes for name in n.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    # Keep the baseline's static T annotation: dynamic Slice bounds are known
    # by construction to select all 20 elements on each spatial axis.
    stale = {"ridx", "cidx", "tcr"}
    kept_vi = [vi for vi in model.graph.value_info if vi.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    for vi in model.graph.value_info:
        if vi.name == "T":
            del vi.type.tensor_type.shape.dim[:]
            for value in [1, 1, 20, 20]:
                vi.type.tensor_type.shape.dim.add().dim_value = value
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
