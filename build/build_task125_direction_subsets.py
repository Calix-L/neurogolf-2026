"""Test whether task125 rectangle recovery needs all four directional rays."""

from copy import deepcopy
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v118/task125.onnx"
OUTDIR = ROOT / "solvers_agent_task125_subsets"


def build(directions: tuple[str, ...], name: str) -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    by_output = {node.output[0]: node for node in graph.node}
    bounded = deepcopy(by_output["bounded_u8"])
    bounded.input[:] = [f"{direction}_u8" for direction in directions]
    nodes = [by_output["p"], by_output["p_u8"]]
    nodes.extend(by_output[f"{direction}_u8"] for direction in directions)
    nodes.extend(
        [
            bounded,
            by_output["dilated15_u8"],
            by_output["bp13"],
            by_output["bp15"],
            by_output["color15"],
            by_output["color30"],
            by_output["output"],
        ]
    )
    del graph.node[:]
    graph.node.extend(nodes)
    used = {item for node in nodes for item in node.input if item}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTDIR / name)


for directions, name in (
    (("left", "right"), "task125_horizontal.onnx"),
    (("up", "down"), "task125_vertical.onnx"),
    (("left", "right", "up"), "task125_no_down.onnx"),
    (("left", "right", "down"), "task125_no_up.onnx"),
    (("left", "up", "down"), "task125_no_right.onnx"),
    (("right", "up", "down"), "task125_no_left.onnx"),
):
    build(directions, name)
