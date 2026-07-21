#!/usr/bin/env python3
"""Remove redundant all-one operands from task215/task281 Einsums."""

from pathlib import Path

import onnx
from onnx import shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v211_pool"
OUT = Path(__file__).resolve().parent


def build_task215() -> Path:
    model = onnx.load(BASE / "task215.onnx")
    node = model.graph.node[0]
    assert node.op_type == "Einsum"
    assert list(node.input) == [
        "Ksel", "Csel", "input", "Vr", "Cext", "Vh", "input"
    ]
    node.input.pop(0)
    equation = next(attr for attr in node.attribute if attr.name == "equation")
    assert equation.s == b"u,v,burv,arp,afk,ahp,bkhc->bfrc"
    equation.s = b"v,burv,arp,afk,ahp,bkhc->bfrc"

    kept = [init for init in model.graph.initializer if init.name != "Ksel"]
    assert len(kept) + 1 == len(model.graph.initializer)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = OUT / "task215_no_ksel.onnx"
    onnx.save(model, target)
    return target


def build_task281() -> Path:
    model = onnx.load(BASE / "task281.onnx")
    rewrites = {
        "SHm": (b"bchw,c,h->b", b"bchw,h->b"),
        "SWm": (b"bchw,c,w->b", b"bchw,w->b"),
    }
    seen = set()
    for node in model.graph.node:
        output = node.output[0] if node.output else ""
        if output not in rewrites:
            continue
        assert node.op_type == "Einsum"
        assert list(node.input[:2]) == ["input", "wall"]
        node.input.pop(1)
        equation = next(attr for attr in node.attribute if attr.name == "equation")
        old, new = rewrites[output]
        assert equation.s == old
        equation.s = new
        seen.add(output)
    assert seen == set(rewrites)

    kept = [init for init in model.graph.initializer if init.name != "wall"]
    assert len(kept) + 1 == len(model.graph.initializer)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = OUT / "task281_no_wall.onnx"
    onnx.save(model, target)
    return target


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(build_task215())
    print(build_task281())


if __name__ == "__main__":
    main()
