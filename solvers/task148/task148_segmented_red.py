"""Combine marker-row fold with parameter-free segmented red overlay."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "task148_marker_argmax.onnx"
OUTPUT = Path(__file__).resolve().parent / "task148_segmented_red.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    red_concat = next(i for i, n in enumerate(nodes) if n.output == ["red23_b"])
    nodes.pop(red_concat)
    overlay = next(i for i, n in enumerate(nodes) if n.output == ["label23"])
    assert nodes[overlay].op_type == "Where"
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([1, 6, 5], np.int64), "red_split")
    )
    replacement = [
        helper.make_node("Split", ["label_pre23", "red_split"],
                         ["label_left", "label_mid", "label_right"], axis=3),
        helper.make_node("Where", ["left_rows", "two_u8", "label_left"],
                         ["label_left_red"]),
        helper.make_node("Where", ["right_red_area_b", "two_u8", "label_right"],
                         ["label_right_red"]),
        helper.make_node("Concat", ["label_left_red", "label_mid", "label_right_red"],
                         ["label23"], axis=3),
    ]
    nodes[overlay:overlay + 1] = replacement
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
