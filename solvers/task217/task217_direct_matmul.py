#!/usr/bin/env python3
"""Build task217 without the redundant occupancy Einsum.

The generator overlays same-shaped 3x3 motifs at distinct residue positions, so
the folded color sum is zero exactly where the folded occupancy is zero.  Emit
the color fold in its broadcast layout, derive occupancy with Sign, and use
OneHot for the final channel expansion.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v207_pool" / "task217.onnx"
OUT = Path(__file__).resolve().parent / "task217_direct_matmul.onnx"


def main() -> None:
    model = onnx.load(BASE)
    arrays = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}

    keep_names = {"BH", "compact_pads_0", "pad_axes_2_3"}
    kept = [init for init in model.graph.initializer if init.name in keep_names]
    kept.extend(
        [
            # Singleton axes make Einsum emit [1,1,3,1,3] directly.
            numpy_helper.from_array(arrays["codeval"].reshape(1, 10, 1), "codeval"),
            numpy_helper.from_array(np.asarray([1, 9, 9], dtype=np.int64), "shape_out"),
            numpy_helper.from_array(arrays["levels_u8"], "levels_u8"),
        ]
    )
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    nodes = [
        helper.make_node(
            "Einsum",
            ["input", "codeval", "BH", "BH"],
            ["T2"],
            name="T2",
            equation="axhw,pxq,hi,wj->apiqj",
        ),
        helper.make_node("Cast", ["T2"], ["T2c"], name="T2c", to=onnx.TensorProto.UINT8),
        helper.make_node("Sign", ["T2c"], ["T1c"], name="T1c"),
        helper.make_node(
            "Transpose", ["T1c"], ["T1r"], name="T1r", perm=[0, 2, 1, 4, 3]
        ),
        helper.make_node("Mul", ["T1r", "T2c"], ["T3"], name="T3"),
        helper.make_node("Reshape", ["T3", "shape_out"], ["T5"], name="T5"),
        helper.make_node("Equal", ["T5", "levels_u8"], ["T6"], name="T6"),
        helper.make_node(
            "Pad",
            ["T6", "compact_pads_0", "", "pad_axes_2_3"],
            ["output"],
            name="output",
        ),
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.output[0].type.tensor_type.elem_type = onnx.TensorProto.BOOL

    del model.graph.value_info[:]
    model.producer_name = "codex-task217-direct-layout"
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
