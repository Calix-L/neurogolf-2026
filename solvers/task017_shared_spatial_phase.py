#!/usr/bin/env python3
"""Share task017's row/column trigonometric spatial feature.

The repaired top and left borders are the same phase vector.  Instead of
building a separately shifted row feature, move its scalar -(b0+1) phase into
the output-channel phase.  The final cosine is unchanged:

  border[r] + border[c] - (b0 + 1 + channel)

This deletes one complete 30x3 padded feature branch while the final Einsum
simply consumes the remaining feature twice.
"""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task017_semantic_narrow" / "task017_phase_narrow_controls.onnx"
OUTPUT = Path(__file__).resolve().parent / "task017_shared_spatial_phase.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    remove = {
        "trig_row_values", "trig_row_angle", "trig_row_angle_3d",
        "trig_row_cos", "trig_row_sin", "trig_row21", "trig_row30",
    }
    nodes = []
    for node in model.graph.node:
        output = node.output[0] if node.output else ""
        if output in remove:
            continue
        if output == "trig_channel_angle":
            nodes.append(helper.make_node(
                "Add", ["trig_channel_k", "trig_b0_plus_one"],
                ["trig_shifted_channel_k"], name="trig_shifted_channel_k"))
            node.input[0] = "trig_shifted_channel_k"
        if output == "output":
            assert node.op_type == "Einsum"
            assert node.input[0] == "trig_row30" and node.input[1] == "trig_col30"
            node.input[0] = "trig_col30"
        nodes.append(node)

    used = {value for node in nodes for value in node.input if value}
    inits = [init for init in model.graph.initializer if init.name in used]
    graph = helper.make_graph(nodes, "task017_shared_spatial_phase",
                              list(model.graph.input), list(model.graph.output), inits)
    candidate = helper.make_model(graph, producer_name="task017_shared_spatial_phase",
                                  opset_imports=list(model.opset_import))
    candidate.ir_version = model.ir_version
    candidate = onnx.shape_inference.infer_shapes(candidate, strict_mode=True)
    onnx.checker.check_model(candidate, full_check=True)
    onnx.save(candidate, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
