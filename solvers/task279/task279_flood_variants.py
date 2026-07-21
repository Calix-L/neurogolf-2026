#!/usr/bin/env python3
"""Build task279 propagation and first-stage fusion probes."""

from pathlib import Path

import onnx
from onnx import helper
from onnx import numpy_helper
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)


def clean(model, target):
    graph = model.graph
    used = {name for node in graph.node for name in node.input if name}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    print(target)


def main():
    model = onnx.load(ROOT / "tmp_v117" / "task279.onnx")
    graph = model.graph
    for node in list(graph.node):
        if any(name in {"neighbor_1", "flood_1"} for name in node.output):
            graph.node.remove(node)
    cond = next(node for node in graph.node if "cond_crop" in node.output)
    cond.input[0] = "flood_0"
    clean(model, HERE / "task279_one_flood.onnx")

    source = ROOT / "tmp_v117" / "task279.onnx"
    for cores, floods in ((6, 2), (7, 1), (7, 2), (8, 0)):
        model = onnx.load(source)
        graph = model.graph
        core_name = f"core_{cores - 1}"
        for node in list(graph.node):
            if node.output and node.output[0].startswith("core_"):
                if int(node.output[0].split("_")[1]) >= cores:
                    graph.node.remove(node)
            if floods < 2 and any(name in {"neighbor_1", "flood_1"} for name in node.output):
                graph.node.remove(node)
            if floods < 1 and any(name in {"neighbor_0", "flood_0"} for name in node.output):
                graph.node.remove(node)
        if floods >= 1:
            neighbor0 = next(node for node in graph.node if "neighbor_0" in node.output)
            neighbor0.input[0] = core_name
            final = "flood_1" if floods == 2 else "flood_0"
        else:
            final = core_name
        cond = next(node for node in graph.node if "cond_crop" in node.output)
        cond.input[0] = final
        clean(model, HERE / f"task279_core{cores}_flood{floods}.onnx")

    model = onnx.load(source)
    graph = model.graph
    for node in list(graph.node):
        if any(name in {"neighbor_0", "flood_0", "neighbor_1", "flood_1"}
               for name in node.output):
            graph.node.remove(node)
    cond = next(node for node in graph.node if "cond_crop" in node.output)
    at = list(graph.node).index(cond)
    graph.node.insert(at, helper.make_node(
        "MaxPool", ["core_7"], ["neighbor_radius2"], kernel_shape=[5, 5],
        pads=[2, 2, 2, 2], name="two_step_square_dilation"
    ))
    graph.node.insert(at + 1, helper.make_node(
        "Min", ["neighbor_radius2", "blue"], ["flood_radius2"],
        name="constrain_two_step_dilation"
    ))
    cond.input[0] = "flood_radius2"
    clean(model, HERE / "task279_radius2_pool.onnx")

    model = onnx.load(source)
    graph = model.graph
    for node in list(graph.node):
        if any(name in {"neighbor_0", "flood_0", "neighbor_1", "flood_1"}
               for name in node.output):
            graph.node.remove(node)
    diamond = np.zeros((1, 1, 5, 5), np.uint8)
    for row in range(5):
        for col in range(5):
            if abs(row - 2) + abs(col - 2) <= 2:
                diamond[0, 0, row, col] = 1
    graph.initializer.append(numpy_helper.from_array(diamond, "radius2_diamond_k"))
    cond = next(node for node in graph.node if "cond_crop" in node.output)
    at = list(graph.node).index(cond)
    graph.node.insert(at, helper.make_node(
        "QLinearConv",
        ["core_7", "scale_f", "zero_u8", "radius2_diamond_k", "scale_f",
         "zero_u8", "scale_f", "zero_u8"],
        ["neighbor_radius2"], kernel_shape=[5, 5], pads=[2, 2, 2, 2],
        name="two_step_diamond_dilation"
    ))
    graph.node.insert(at + 1, helper.make_node(
        "Min", ["neighbor_radius2", "blue"], ["flood_radius2"],
        name="constrain_diamond_dilation"
    ))
    cond.input[0] = "flood_radius2"
    clean(model, HERE / "task279_radius2_diamond.onnx")

    model = onnx.load(source)
    graph = model.graph
    for node in list(graph.node):
        if any(name in {"neighbor_0", "flood_0", "neighbor_1", "flood_1"}
               for name in node.output):
            graph.node.remove(node)
    cond = next(node for node in graph.node if "cond_crop" in node.output)
    at = list(graph.node).index(cond)
    graph.node.insert(at, helper.make_node(
        "QLinearConv",
        ["core_7", "scale_f", "zero_u8", "degree_k", "scale_f",
         "zero_u8", "scale_f", "zero_u8"],
        ["neighbor_radius2"], kernel_shape=[3, 3], dilations=[2, 2],
        pads=[2, 2, 2, 2], name="two_step_cardinal_dilation"
    ))
    graph.node.insert(at + 1, helper.make_node(
        "Min", ["neighbor_radius2", "blue"], ["flood_1"],
        name="constrain_cardinal_dilation"
    ))
    cond.input[0] = "flood_1"
    clean(model, HERE / "task279_radius2_cardinal.onnx")


if __name__ == "__main__":
    main()
