"""Exact low-risk compactions for the active task208 box-completion graph."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v150_task110/task208.onnx"
OUT = Path(__file__).resolve().parent / "task208_onehot.onnx"


def main():
    model = onnx.load(SRC)
    nodes = list(model.graph.node)

    equal_index = next(i for i, node in enumerate(nodes) if "oh_b" in node.output)
    cast_index = next(i for i, node in enumerate(nodes) if "oh_f" in node.output)
    assert cast_index == equal_index + 1
    nodes[equal_index : cast_index + 1] = [
        helper.make_node("Unsqueeze", ["boxc"], ["boxc_111"], axes=[1, 2], name="boxc_111"),
        helper.make_node(
            "OneHot",
            ["boxc_111", "depth10", "zero_one_f"],
            ["oh_f"],
            axis=1,
            name="oh_f",
        ),
    ]

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.asarray(10, np.int64), "depth10"),
            numpy_helper.from_array(np.asarray([0.0, 1.0], np.float32), "zero_one_f"),
        ]
    )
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
