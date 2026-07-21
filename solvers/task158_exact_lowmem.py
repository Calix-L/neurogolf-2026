#!/usr/bin/env python3
"""Reduce task158 memory while preserving the safe model's exact decisions."""

from pathlib import Path

import onnx
from onnx import helper
from onnx import TensorProto


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)


def build(target_name: str, simplify_nonbg: bool, direct_tail: bool):
    model = onnx.load(ROOT / "tmp_v114" / "task158.onnx")
    graph = model.graph

    # The generator palette is 1..9.  The old Where(color)->Clip path only
    # converted a non-background color to one, so choose one directly.
    if simplify_nonbg:
        nonbg_where = next(node for node in graph.node if "nonbg_values" in node.output)
        nonbg_where.input[2] = "one_u8"
        nonbg_where.output[0] = "nonbg_u8"
        graph.node.remove(next(node for node in graph.node if "nonbg_u8" in node.output
                               and node is not nonbg_where))

    # Rendering the filled scalar grid and then one-hot decoding it costs an
    # extra 26x25 tensor.  Pad the already boolean stamp mask, create the
    # scalar fill color's tiny one-hot vector, and select against the original
    # one-hot input instead.  This is algebraically identical on the real grid
    # and naturally leaves the zero-padded canvas untouched.
    if direct_tail:
        tail_names = {"painted_work_u8", "painted_valid_u8", "output"}
        tail_nodes = [node for node in graph.node if any(name in tail_names for name in node.output)]
        insert_at = min(list(graph.node).index(node) for node in tail_nodes)
        for node in tail_nodes:
            graph.node.remove(node)

        replacements = [
        helper.make_node(
            "Pad",
            ["fill_bool", "pad18_pads_68_39", "", "_st_2"],
            ["fill_valid_bool"],
            name="pad_fill_mask",
        ),
        helper.make_node(
            "Equal",
            ["fill_u8_4", "palette_u8"],
            ["fill_onehot_bool"],
            name="fill_color_onehot",
        ),
        helper.make_node(
            "Cast",
            ["fill_onehot_bool"],
            ["fill_onehot"],
            to=TensorProto.FLOAT,
            name="fill_color_float",
        ),
        helper.make_node(
            "Where",
            ["fill_valid_bool", "fill_onehot", "input"],
            ["output"],
            name="paint_onehot_direct",
        ),
        ]
        for offset, node in enumerate(replacements):
            graph.node.insert(insert_at + offset, node)

        graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT

    del graph.value_info[:]
    graph.value_info.append(
        helper.make_tensor_value_info("_fold_patch", TensorProto.UINT8, [1, 1, 3, 3])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / target_name
    onnx.save(model, target)
    print(target)


def main():
    build("task158_nonbg_direct.onnx", True, False)
    build("task158_tail_direct.onnx", False, True)
    build("task158_exact_lowmem.onnx", True, True)


if __name__ == "__main__":
    main()
