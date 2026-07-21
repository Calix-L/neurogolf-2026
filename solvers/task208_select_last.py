"""Use ArgMax(select_last_index=1) for task208 axial last peaks."""

from pathlib import Path

import onnx
from onnx import helper


HERE = Path(__file__).resolve().parent
SRC = HERE / "task208_first_last.onnx"
OUT = HERE / "task208_select_last.onnx"


def main():
    model = onnx.load(SRC)
    removed = {
        "rowmax_reverse",
        "b1row_reverse",
        "b1row_last",
        "colmax_reverse",
        "b1col_reverse",
        "b1col_last",
    }
    nodes = [node for node in model.graph.node if not any(name in removed for name in node.output)]
    insert_at = next(i for i, node in enumerate(nodes) if "b1col_first" in node.output) + 1
    nodes[insert_at:insert_at] = [
        helper.make_node(
            "ArgMax",
            ["rowmax"],
            ["b1row_last"],
            axis=2,
            keepdims=0,
            select_last_index=1,
            name="b1row_last",
        ),
        helper.make_node(
            "ArgMax",
            ["colmax"],
            ["b1col_last"],
            axis=2,
            keepdims=0,
            select_last_index=1,
            name="b1col_last",
        ),
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {name for node in model.graph.node for name in node.input}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
