"""Replace task018's dense FP16 TopK mask scan with exact four-position NonZero."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v150_task110/task018.onnx"
OUT = Path(__file__).resolve().parent / "task018_nonzero4.onnx"


def main():
    model = onnx.load(SRC)
    nodes = list(model.graph.node)
    cast_index = next(i for i, n in enumerate(nodes) if "sparse_c1_flat" in n.output)
    topk_index = next(i for i, n in enumerate(nodes) if "sparse_c1_indices" in n.output)
    assert topk_index == cast_index + 1

    replacement = [
        helper.make_node("NonZero", ["safe_name_85"], ["sparse_c1_nonzero"], name="sparse_c1_nonzero4"),
        helper.make_node(
            "Reshape",
            ["sparse_c1_nonzero", "sparse_shape4"],
            ["sparse_c1_indices"],
            name="sparse_c1_indices4",
        ),
    ]
    del model.graph.node[cast_index : topk_index + 1]
    for offset, node in enumerate(replacement):
        model.graph.node.insert(cast_index + offset, node)

    valid = next(n for n in model.graph.node if "sparse_is_valid" in n.output)
    valid.op_type = "Equal"
    del valid.input[:]
    valid.input.extend(["sparse_c1_indices", "sparse_c1_indices"])
    del valid.attribute[:]

    model.graph.initializer.append(numpy_helper.from_array(np.array([4], dtype=np.int64), "sparse_shape4"))
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
