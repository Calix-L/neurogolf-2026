"""Exact structural compactions for the v175 task396 graph."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v175_fastbatch" / "task396.onnx"
OUTPUT = HERE / "task396_compact_structure.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)

    nodes = [deepcopy(old[0])]
    # Exclude background channel 0 by slicing the count vector. Adding one to
    # the resulting ArgMax restores the original channel index. This replaces
    # the dense nzmask Where path exactly.
    nodes.extend(
        [
            helper.make_node("Slice", ["cnt", "one_i", "ten_i", "one_i"], ["cnt_fg"]),
            helper.make_node("ArgMax", ["cnt_fg"], ["boxcolor0"], axis=1, keepdims=0),
            helper.make_node("Add", ["boxcolor0", "one_i"], ["boxcolor"]),
        ]
    )
    nodes.extend(deepcopy(node) for node in old[3:22])

    # mpow is monotonically increasing, so Sv is always a true prefix. The
    # old Cast+ReduceSum followed by row_iota<count is therefore exactly Sv
    # transposed from the width axis to the height axis.
    nodes.append(helper.make_node("Transpose", ["Sv"], ["rowok"], perm=[0, 1, 3, 2]))

    # Vbits has a singleton width. Reducing that axis before ArgMax is an
    # identity; ArgMax can consume Vbits directly and the existing Reshape
    # restores the required one-element vector.
    nodes.extend(
        [
            helper.make_node("ArgMax", ["Vbits"], ["brow3"], axis=2, keepdims=0),
            helper.make_node("Reshape", ["brow3", "one_i"], ["brow1"]),
        ]
    )
    nodes.extend(deepcopy(node) for node in old[28:38])
    # Opset 13 predates Pad's axes input, so retain the original full-rank Pad.
    nodes.append(deepcopy(old[38]))

    del model.graph.node[:]
    model.graph.node.extend(nodes)

    used = {name for node in nodes for name in node.input if name}
    initializers = [deepcopy(item) for item in model.graph.initializer if item.name in used]
    additions = [
        numpy_helper.from_array(np.array([10], dtype=np.int64), name="ten_i"),
    ]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers + additions)

    produced = {name for node in nodes for name in node.output if name}
    value_info = [deepcopy(item) for item in model.graph.value_info if item.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(value_info)

    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
