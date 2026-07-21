#!/usr/bin/env python3
"""Select three task219 ConvInteger shifts in reverse order without score gathers."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task219_concat_cast_valid.onnx"
OUTPUT = HERE / "task219_reverse_argmax.onnx"

TAGS = {
    "con_210": "arg_211",
    "con_362": "arg_363",
    "con_286": "arg_287",
}


def main() -> None:
    model = onnx.load(SOURCE)
    drop = set()
    replacements = {}
    by_output = {x: n for n in model.graph.node for x in n.output}
    for score, arg in TAGS.items():
        gather = by_output[score]
        reverse = gather.input[0]
        reshape = by_output[reverse]
        reverse4d = reshape.input[0]
        drop.update({reverse, score, arg})
        replacements[arg] = reverse4d

    special_arg = "arg_515"
    special_score2 = by_output[special_arg].input[0]
    special_gather2 = by_output[special_score2]
    special_score4 = special_gather2.input[0]
    special_gather4 = by_output[special_score4]
    special_reverse = special_gather4.input[0]
    special_reshape = by_output[special_reverse]
    special_reverse4d = special_reshape.input[0]
    drop.update({special_reverse, special_score4, special_score2, special_arg})

    nodes = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out == special_arg:
            nodes += [
                helper.make_node("Gather", [special_reverse4d, "reverse20_i64"],
                                 ["arg_515_direct_4d"], axis=3),
                helper.make_node("Reshape", ["arg_515_direct_4d", "shape_two_i64"],
                                 ["arg_515_direct_2"]),
                helper.make_node("ArgMax", ["arg_515_direct_2"], [out], axis=0,
                                 keepdims=1),
            ]
        elif out in replacements:
            reverse4d = replacements[out]
            tag = out + "_direct"
            nodes += [
                helper.make_node("ArgMax", [reverse4d], [tag + "_3d"], axis=3,
                                 keepdims=0, select_last_index=1),
                helper.make_node("Reshape", [tag + "_3d", "shape_one_i64"],
                                 [tag + "_rev"]),
                helper.make_node("Sub", ["three_vec_i64", tag + "_rev"], [out]),
            ]
        elif out in drop:
            continue
        else:
            nodes.append(deepcopy(node))

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray([1], np.int64), "shape_one_i64"),
        numpy_helper.from_array(np.asarray([3], np.int64), "three_vec_i64"),
        numpy_helper.from_array(np.asarray([2, 0], np.int64), "reverse20_i64"),
        numpy_helper.from_array(np.asarray([2], np.int64), "shape_two_i64"),
    ])
    used = {x for node in nodes for x in node.input if x}
    kept_init = [deepcopy(x) for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_init)
    produced = {x for node in nodes for x in node.output if x}
    kept_vi = [deepcopy(x) for x in model.graph.value_info if x.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
