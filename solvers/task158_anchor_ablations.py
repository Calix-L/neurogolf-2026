#!/usr/bin/env python3
"""Build safe task158 anchor-detector ablations for relative stress testing."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)


def remove_outputs(graph, outputs):
    for node in list(graph.node):
        if any(name in outputs for name in node.output):
            graph.node.remove(node)
    for value in list(graph.value_info):
        if value.name in outputs:
            graph.value_info.remove(value)


def prune_initializers(graph):
    used = {name for node in graph.node for name in node.input if name}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)


def main():
    source = ROOT / "tmp_v114" / "task158.onnx"

    # Rank only by the weighted non-background response.  Complete templates
    # have more visible body cells than every deliberately hidden copy.
    model = onnx.load(source)
    graph = model.graph
    remove_outputs(graph, {"diag_diff2", "diag_equal2", "diag_filtered2"})
    union = next(node for node in graph.node if "anchor_u8" in node.output)
    union.input[0] = "diag_nb2"
    prune_initializers(graph)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, HERE / "task158_anchor_strength_only.onnx")

    # Keep endpoint inequality as the ranking value and remove the explicit
    # non-background score.  This is expected to be weaker, but isolates the
    # contribution of each half of the original detector cheaply.
    model = onnx.load(source)
    graph = model.graph
    remove_outputs(graph, {"diag_nb2", "diag_filtered2"})
    union = next(node for node in graph.node if "anchor_u8" in node.output)
    union.input[0] = "diag_diff2"
    prune_initializers(graph)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, HERE / "task158_anchor_diff_only.onnx")


if __name__ == "__main__":
    main()
