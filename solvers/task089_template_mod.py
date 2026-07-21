#!/usr/bin/env python3
"""Replace task089 template-color validation chains with marker clearing."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)


def main():
    model = onnx.load(ROOT / "tmp_v119" / "task089.onnx")
    graph = model.graph
    remove = {"ctr2", "cb2", "v2", "eq2", "K2",
              "ctr3", "cb3", "v3", "eq3", "K3"}
    old_nodes = [node for node in graph.node if any(name in remove for name in node.output)]
    insert_at = min(list(graph.node).index(node) for node in old_nodes)
    for node in old_nodes:
        graph.node.remove(node)
    nodes = [
        helper.make_node("Mod", ["K2raw", "c15"], ["K2"], name="clear_red_marker"),
        helper.make_node("Mod", ["K3raw", "c15"], ["K3"], name="clear_green_marker"),
    ]
    for offset, node in enumerate(nodes):
        graph.node.insert(insert_at + offset, node)
    used = {name for node in graph.node for name in node.input if name}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / "task089_template_mod.onnx"
    onnx.save(model, target)
    print(target)


if __name__ == "__main__":
    main()
