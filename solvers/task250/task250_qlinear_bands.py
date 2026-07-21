#!/usr/bin/env python3
"""Use two uint8 QLinearMatMul operations for task250's 4x4 band occupancy."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v196_pool" / "task250.onnx"
OUTPUT = Path(__file__).with_name("task250_qlinear_bands.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph

    nodes = []
    for node in graph.node:
        output = node.output[0] if node.output else ""
        if output == "Rr":
            # [10] labels -> [4,10], used as the left selection matrix.
            del node.attribute[:]
            node.attribute.extend([helper.make_attribute("axis", 0)])
        elif output == "Rc":
            # Emit [10,4] directly, avoiding a transpose before the second QMM.
            del node.attribute[:]
            node.attribute.extend([helper.make_attribute("axis", -1)])
        elif output == "gray_h":
            node.output[0] = "gray_u"
            next(attr for attr in node.attribute if attr.name == "to").i = TensorProto.UINT8
        elif output == "G4":
            nodes.extend([
                helper.make_node(
                    "QLinearMatMul",
                    ["Rr", "q_scale", "q_zero", "gray_u", "q_scale", "q_zero",
                     "q_scale", "q_zero"],
                    ["row_bands"],
                ),
                helper.make_node(
                    "QLinearMatMul",
                    ["row_bands", "q_scale", "q_zero", "Rc", "q_scale", "q_zero",
                     "q_scale", "q_zero"],
                    ["G4"],
                ),
            ])
            continue
        elif output == "G4_b":
            node = helper.make_node("Cast", ["G4"], ["G4_b"], to=TensorProto.BOOL)
        nodes.append(node)

    del graph.node[:]
    graph.node.extend(nodes)

    initializers = [
        init for init in graph.initializer if init.name not in {"oh_vals", "zero_h"}
    ]
    initializers.extend([
        numpy_helper.from_array(np.array([0, 1], dtype=np.uint8), "oh_vals"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), "q_scale"),
        numpy_helper.from_array(np.array(0, dtype=np.uint8), "q_zero"),
    ])
    del graph.initializer[:]
    graph.initializer.extend(initializers)

    changed = {"Rr", "Rc", "gray_h", "gray_u", "row_bands", "G4", "G4_b"}
    retained_info = [info for info in graph.value_info if info.name not in changed]
    del graph.value_info[:]
    graph.value_info.extend(retained_info)

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
