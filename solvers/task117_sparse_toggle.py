"""Replace task117's dense fixed XOR mask with exact sparse point toggles."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v174_followup" / "task117.onnx"
OUTPUT = HERE / "task117_sparse_toggle.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old_nodes = list(model.graph.node)

    # The old dense BOOL initializer contains five true entries and is XORed
    # with fgc. Gather, invert, and scatter those same five values. This is
    # exactly equivalent even if an input value at a toggle location is false.
    indices = np.array(
        [
            [0, 0, 5, 4],
            [0, 0, 5, 6],
            [0, 0, 6, 5],
            [0, 0, 7, 4],
            [0, 0, 7, 6],
        ],
        dtype=np.int64,
    )
    replacement = [
        helper.make_node("GatherND", ["fgc", "body_indices"], ["body_values"]),
        helper.make_node("Not", ["body_values"], ["body_toggled"]),
        helper.make_node("ScatterND", ["fgc", "body_indices", "body_toggled"], ["legc"]),
    ]
    nodes = [deepcopy(node) for node in old_nodes[:22]]
    nodes.extend(replacement)
    nodes.extend(deepcopy(node) for node in old_nodes[23:])
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    retained = [deepcopy(item) for item in model.graph.initializer if item.name != "body_mask"]
    retained.append(numpy_helper.from_array(indices, name="body_indices"))
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained)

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
