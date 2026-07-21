"""Fuse task023's three shape branches into multi-channel QLinearConv blocks."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v91" / "task023.onnx"
OUTPUT = Path(__file__).resolve().parent / "task023_multishape.onnx"


def qconv(x, w, y, *, scales="shape_scales"):
    return helper.make_node(
        "QLinearConv", [x, "safe_name_0", "safe_name_1", w, scales,
                        "safe_name_1", "safe_name_0", "safe_name_1"], [y],
        pads=[0, 0, 2, 2],
    )


def cover(x, w, y):
    return helper.make_node(
        "QLinearConv", [x, "safe_name_0", "safe_name_1", w, "safe_name_0",
                        "safe_name_1", "safe_name_0", "safe_name_1"], [y],
        pads=[2, 2, 0, 0],
    )


def block(inp, prefix, square_out, all_out, old_square=None, old_all=None,
          sticks_only=False):
    anchors, total = prefix + "a", prefix + "n"
    unique_b, unique_u = prefix + "b", prefix + "u"
    counts, selected = prefix + "c", prefix + "s"
    shape_square, shape_all = prefix + "q", prefix + "x"
    out = [
        qconv(inp, "shape_w", anchors),
        cover(anchors, "cover_w", total),
        helper.make_node("Equal", [total, "safe_name_9"], [unique_b]),
        helper.make_node("Cast", [unique_b], [unique_u], to=2),
        qconv(unique_u, "shape_w", counts, scales="safe_name_0"),
        helper.make_node("Mul", [counts, anchors], [selected]),
    ]
    if not sticks_only:
        if old_square is None:
            out += [cover(selected, "square_w", square_out),
                    cover(selected, "cover_w", all_out)]
        else:
            out += [cover(selected, "square_w", shape_square),
                    cover(selected, "cover_w", shape_all)]
            raw = prefix + "r"
            out += [helper.make_node("Add", [old_square, shape_square], [square_out]),
                    helper.make_node("Add", [old_all, shape_all], [raw]),
                    helper.make_node("Min", [raw, "safe_name_9"], [all_out])]
    else:
        raw = prefix + "r"
        out += [cover(selected, "sticks_w", shape_all),
                helper.make_node("Add", [old_all, shape_all], [raw]),
                helper.make_node("Min", [raw, "safe_name_9"], [all_out])]
    return out


def replace(nodes, start_output, end_output, replacement):
    first = next(i for i, n in enumerate(nodes) if start_output in n.output)
    last = next(i for i, n in enumerate(nodes) if end_output in n.output)
    nodes[first:last + 1] = replacement


def main() -> None:
    model = onnx.load(SOURCE)
    shape = np.zeros((3, 1, 3, 3), np.uint8)
    shape[0, 0, :2, :2] = 1
    shape[1, 0, 0, :] = 1
    shape[2, 0, :, 0] = 1
    cov = np.zeros((1, 3, 3, 3), np.uint8)
    cov[0, 0, 1:, 1:] = 1
    cov[0, 1, 2, :] = 1
    cov[0, 2, :, 2] = 1
    square = np.zeros_like(cov); square[0, 0, 1:, 1:] = 1
    sticks = np.zeros_like(cov); sticks[0, 1, 2, :] = 1; sticks[0, 2, :, 2] = 1
    for name, arr in [("shape_w", shape), ("cover_w", cov),
                      ("square_w", square), ("sticks_w", sticks),
                      ("shape_scales", np.array([1/7, 1/5, 1/5], np.float32))]:
        model.graph.initializer.append(numpy_helper.from_array(arr, name))
    nodes = list(model.graph.node)
    replace(nodes, "safe_name_21", "safe_name_43",
            block("safe_name_19", "r1", "safe_name_35", "safe_name_43"))
    replace(nodes, "safe_name_46", "safe_name_73",
            block("safe_name_44", "r2", "safe_name_61", "safe_name_73",
                  "safe_name_35", "safe_name_43"))
    replace(nodes, "safe_name_76", "safe_name_101",
            block("safe_name_74", "r3", "safe_name_91", "safe_name_101",
                  "safe_name_61", "safe_name_73"))
    replace(nodes, "safe_name_104", "safe_name_124",
            block("safe_name_102", "r4", "", "safe_name_124",
                  old_all="safe_name_101", sticks_only=True))
    used = {name for n in nodes for name in n.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    # Re-infer from scratch: every fused block has fixed 8x8 spatial shapes.
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
