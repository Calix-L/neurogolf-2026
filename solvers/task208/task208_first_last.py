"""Select task208's other empty box from first/last axial response peaks."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent / "task208_onehot.onnx"
OUT = Path(__file__).resolve().parent / "task208_first_last.onnx"


def main():
    model = onnx.load(SRC)
    nodes = list(model.graph.node)

    next(node for node in nodes if "b0r1" in node.output).input[0] = "b0r"
    next(node for node in nodes if "b0c1" in node.output).input[0] = "b0c"

    # Cast the already scalar-shaped [1,1] top-left coordinates directly.
    remove_outputs = {"v133_208_b0r1_precast", "v133_208_b0c1_precast", "idx4", "idx14t", "zeroed"}
    kept = []
    for node in nodes:
        if any(name in remove_outputs for name in node.output):
            continue
        for index, name in enumerate(node.input):
            if name == "zeroed":
                node.input[index] = "convmap"
        kept.append(node)
    nodes = kept

    row_arg = next(i for i, node in enumerate(nodes) if "b1row" in node.output)
    col_arg = next(i for i, node in enumerate(nodes) if "b1col" in node.output)
    nodes[row_arg].output[0] = "b1row_first"
    nodes[col_arg].output[0] = "b1col_first"
    insert_at = col_arg + 1
    chooser = [
        helper.make_node(
            "Slice",
            ["rowmax", "reverse_start", "reverse_end", "reverse_axis", "reverse_step"],
            ["rowmax_reverse"],
            name="rowmax_reverse",
        ),
        helper.make_node("ArgMax", ["rowmax_reverse"], ["b1row_reverse"], axis=2, keepdims=0),
        helper.make_node("Sub", ["fifteen_i64", "b1row_reverse"], ["b1row_last"]),
        helper.make_node("Equal", ["b0r1", "b1row_first"], ["b1row_first_is_box0"]),
        helper.make_node(
            "Where", ["b1row_first_is_box0", "b1row_last", "b1row_first"], ["b1row"]
        ),
        helper.make_node(
            "Slice",
            ["colmax", "reverse_start", "reverse_end", "reverse_axis", "reverse_step"],
            ["colmax_reverse"],
            name="colmax_reverse",
        ),
        helper.make_node("ArgMax", ["colmax_reverse"], ["b1col_reverse"], axis=2, keepdims=0),
        helper.make_node("Sub", ["fifteen_i64", "b1col_reverse"], ["b1col_last"]),
        helper.make_node("Equal", ["b0c1", "b1col_first"], ["b1col_first_is_box0"]),
        helper.make_node(
            "Where", ["b1col_first_is_box0", "b1col_last", "b1col_first"], ["b1col"]
        ),
    ]
    nodes[insert_at:insert_at] = chooser

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.asarray([-1], np.int64), "reverse_start"),
            numpy_helper.from_array(np.asarray([-17], np.int64), "reverse_end"),
            numpy_helper.from_array(np.asarray([2], np.int64), "reverse_axis"),
            numpy_helper.from_array(np.asarray([-1], np.int64), "reverse_step"),
            numpy_helper.from_array(np.asarray(15, np.int64), "fifteen_i64"),
        ]
    )
    used = {name for node in model.graph.node for name in node.input}
    kept_initializers = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
