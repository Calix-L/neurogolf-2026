"""Use shared strided Slice controls for both task370 canonicalization flips."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "task370_slice_unflip.onnx"
OUTPUT = Path(__file__).resolve().parent / "task370_slice_both.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    first = next(i for i, n in enumerate(nodes) if n.output == ["ridx5"])
    last = next(i for i, n in enumerate(nodes) if n.output == ["crop_c"])
    for name, values in {
        "cr_zero2": [0, 0], "cr_4x2": [4, 4],
        "cr_5x2": [5, 5], "cr_m6x2": [-6, -6],
    }.items():
        model.graph.initializer.append(
            numpy_helper.from_array(np.array(values, np.int64), name)
        )
    replacement = [
        helper.make_node("Concat", ["row_pos", "col_pos"], ["flip_pos"], axis=0),
        helper.make_node("Where", ["flip_pos", "cr_zero2", "cr_4x2"], ["cr_starts"]),
        helper.make_node("Where", ["flip_pos", "cr_5x2", "cr_m6x2"], ["cr_ends"]),
        # sl_steps from the final unflip has the same +/-1 control.
        helper.make_node("Where", ["flip_pos", "sl_one2", "sl_mone2"], ["cr_steps"]),
        helper.make_node("Slice", ["crop5u", "cr_starts", "cr_ends", "ax23", "cr_steps"], ["crop_c"]),
    ]
    nodes[first:last + 1] = replacement
    # The final unflip no longer needs to create the shared orientation vector.
    late = next(i for i, n in enumerate(nodes)
                if n.op_type == "Concat" and n.output == ["flip_pos"] and i > first)
    nodes.pop(late)
    used = {name for n in nodes for name in n.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    stale = {"ridx5", "cidx5", "crop_r"}
    kept_vi = [vi for vi in model.graph.value_info if vi.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
