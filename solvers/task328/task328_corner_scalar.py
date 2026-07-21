#!/usr/bin/env python3
"""Project each one-hot corner directly to its scalar color label."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v303_safe165_216_exact" / "task328.onnx"
OUTPUT = Path(__file__).resolve().parent / "task328_corner_scalar.onnx"

EQUATIONS = {
    "TL_v": "nchw,c,h,w->n",
    "TR_v": "nchw,c,h,abdew->n",
    "BL_v": "nchw,c,abdeh,w->n",
    "BR_v": "nchw,c,abdeh,abdew->n",
}


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    rebuilt = []
    i = 0
    while i < len(nodes):
        node = nodes[i]
        out = node.output[0] if node.output else ""
        if out in EQUATIONS:
            assert nodes[i + 1].op_type == "ArgMax"
            assert nodes[i + 2].op_type == "Cast"
            inputs = list(node.input)
            inputs.insert(1, "color_weight_f")
            label_out = nodes[i + 2].output[0]
            rebuilt.extend([
                helper.make_node(
                    "Einsum", inputs, [out + "_scalar"],
                    equation=EQUATIONS[out], name=out + "_scalar",
                ),
                helper.make_node(
                    "Cast", [out + "_scalar"], [label_out],
                    to=TensorProto.UINT8, name=label_out,
                ),
            ])
            i += 3
            continue
        rebuilt.append(node)
        i += 1
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.append(
        numpy_helper.from_array(np.arange(10, dtype=np.float32), "color_weight_f")
    )
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
