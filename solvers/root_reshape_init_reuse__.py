"""Reuse reshape-equivalent live initializers without materializing reshapes."""
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v214_pool"
OUT = Path(__file__).resolve().parent


def remove_initializer(model: onnx.ModelProto, name: str) -> None:
    for value in list(model.graph.initializer):
        if value.name == name:
            model.graph.initializer.remove(value)


def build101() -> None:
    model = onnx.load(SOURCE / "task101.onnx")
    changed = 0
    for node in model.graph.node:
        if node.op_type == "Einsum" and "blue_selector" in node.input:
            node.input[list(node.input).index("blue_selector")] = "P"
            equation = next(a for a in node.attribute if a.name == "equation")
            equation.s = equation.s.replace(b",c,", b",xcuv,")
            changed += 1
    assert changed == 2
    remove_initializer(model, "blue_selector")
    onnx.checker.check_model(model)
    onnx.save(model, OUT / "task101.onnx")


def build209() -> None:
    model = onnx.load(SOURCE / "task209.onnx")
    changed = 0
    for node in model.graph.node:
        if node.op_type == "Einsum" and "cval" in node.input:
            node.input[list(node.input).index("cval")] = "Wc"
            equation = next(a for a in node.attribute if a.name == "equation")
            equation.s = equation.s.replace(b",c->", b",xcuv->")
            changed += 1
    assert changed == 2
    remove_initializer(model, "cval")
    onnx.checker.check_model(model)
    onnx.save(model, OUT / "task209.onnx")


def build387() -> None:
    model = onnx.load(SOURCE / "task387.onnx")
    gather = next(n for n in model.graph.node if n.op_type == "Gather" and "class_ids" in n.input)
    gather.input[0] = "color_ids"
    axis = next(a for a in gather.attribute if a.name == "axis")
    axis.i = 1
    remove_initializer(model, "class_ids")
    onnx.checker.check_model(model)
    onnx.save(model, OUT / "task387.onnx")


if __name__ == "__main__":
    build101()
    build209()
    build387()
