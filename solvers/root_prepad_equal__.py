#!/usr/bin/env python3
from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
OUTDIR = Path(__file__).resolve().parent


def rewrite(task: int) -> Path:
    model = onnx.load(ROOT / "tmp_v256_exact_rolling" / f"task{task:03d}.onnx")
    pad, equal = model.graph.node[-2:]
    assert pad.op_type == "Pad" and equal.op_type == "Equal"
    assert list(equal.input) == [pad.output[0], equal.input[1]]
    assert list(equal.output) == ["output"]

    source, pads = pad.input[:2]
    axes = pad.input[3] if len(pad.input) >= 4 else ""
    level = equal.input[1]
    del model.graph.node[-2:]
    model.graph.node.extend(
        [
            helper.make_node("Equal", [source, level], ["small_onehot"]),
            helper.make_node(
                "Pad", ["small_onehot", pads, "", axes], ["output"], mode="constant"
            ),
        ]
    )
    onnx.checker.check_model(model, full_check=True)
    out = OUTDIR / f"task{task:03d}.onnx"
    onnx.save(model, out)
    return out


def main() -> None:
    for task in (8, 91, 233):
        print(rewrite(task))


if __name__ == "__main__":
    main()
