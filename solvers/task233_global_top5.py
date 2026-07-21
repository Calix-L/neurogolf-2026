#!/usr/bin/env python3
"""Replace task233's two-pass dense NMS by a global top-five probe."""

from copy import deepcopy
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v250_exact_rolling" / "task233.onnx"
OUTPUT = Path(__file__).with_name("task233_global_top5.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    old_nodes = list(model.graph.node)
    first = next(i for i, n in enumerate(old_nodes)
                 if n.output and n.output[0] == "local_max_rank")
    last = next(i for i, n in enumerate(old_nodes)
                if n.output and n.output[0] == "clean_hit_colors")
    replacement = [
        helper.make_node("Shape", ["hit_rank"], ["hit_shape"]),
        helper.make_node("ConstantOfShape", ["hit_shape"], ["zero_hits"],
                         value=helper.make_tensor("v", TensorProto.UINT8, [1], [0])),
        helper.make_node("Flatten", ["hit_rank"], ["hit_flat"], axis=0),
        helper.make_node("TopK", ["hit_flat", "k5"],
                         ["top_values", "top_indices"], largest=1, sorted=1),
        helper.make_node("Flatten", ["zero_hits"], ["zero_flat"], axis=0),
        helper.make_node("ScatterElements", ["zero_flat", "top_indices", "top_values"],
                         ["selected_flat"], axis=0),
        helper.make_node("Reshape", ["selected_flat", "hit_shape"], ["selected_rank"]),
        helper.make_node("Mod", ["selected_rank", "sixteen_u8"],
                         ["clean_hit_colors"], fmod=0),
    ]
    nodes = [deepcopy(x) for x in old_nodes[:first]] + replacement + [
        deepcopy(x) for x in old_nodes[last + 1:]
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
