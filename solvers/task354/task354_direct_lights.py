#!/usr/bin/env python3
"""Read task354's ten light cells directly instead of scanning 30 columns."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v196_pool" / "task354.onnx"
OUTPUT = Path(__file__).with_name("task354_direct_lights.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    nodes = []
    for node in graph.node:
        output = node.output[0] if node.output else ""
        if output == "Mfull_f":
            nodes.append(helper.make_node(
                "Conv", ["input", "key_w"], ["M_f"],
                kernel_shape=[1, 1], pads=[0, 0, -29, -20],
            ))
            continue
        if output == "Mfull":
            node.input[0] = "M_f"
            node.output[0] = "M"
        elif output == "M":
            continue
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)

    removed_initializers = {"c_starts", "c_ends", "c_axes"}
    initializers = [init for init in graph.initializer if init.name not in removed_initializers]
    del graph.initializer[:]
    graph.initializer.extend(initializers)

    changed = {"Mfull_f", "Mfull", "M_f", "M"}
    retained_info = [info for info in graph.value_info if info.name not in changed]
    del graph.value_info[:]
    graph.value_info.extend(retained_info)

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
