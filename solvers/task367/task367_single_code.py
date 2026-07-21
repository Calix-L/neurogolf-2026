#!/usr/bin/env python3
"""Use the compact 0/1/2 color code directly in task367's main filters."""

from pathlib import Path
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v180_pool" / "task367.onnx"
DELTA = int(os.environ.get("BIAS_DELTA", "0"))
BIAS_VECTOR = np.array(
    [int(x) for x in os.environ.get("BIAS_VECTOR", "0,0,0").split(",")],
    dtype=np.int32,
)
VECTOR_TAG = "_".join(str(int(x)) for x in BIAS_VECTOR)
OUTPUT = Path(__file__).resolve().parent / (
    "task367_single_code.onnx"
    if DELTA == 0 and not np.any(BIAS_VECTOR)
    else f"task367_single_code_b{DELTA:+d}_v{VECTOR_TAG}.onnx"
)


def build():
    model = onnx.load(SOURCE)
    nodes = []
    for old in model.graph.node:
        name = old.output[0] if old.output else ""
        if name == "pair_b":
            nodes.extend([
                helper.make_node("Cast", ["code_f"], ["code_u8"],
                                 name="code_u8", to=TensorProto.UINT8),
                helper.make_node("Equal", ["code_u8", "black_code_u8"],
                                 ["black_b"], name="black_b"),
                helper.make_node("Cast", ["black_b"], ["v_z"],
                                 name="v_z", to=TensorProto.UINT8),
            ])
        elif name in {"v_u8", "v_z"}:
            continue
        else:
            n = onnx.NodeProto()
            n.CopyFrom(old)
            if name == "v_main":
                n.input[0] = "code_u8"
                n.input[3] = "Wm_code"
                n.input[8] = "Bm_code"
            nodes.append(n)

    wm_item = next(x for x in model.graph.initializer if x.name == "Wm")
    bm_item = next(x for x in model.graph.initializer if x.name == "Bm")
    wm = numpy_helper.to_array(wm_item).astype(np.int16)
    bm = numpy_helper.to_array(bm_item).astype(np.int32)
    black, gray = wm[:, 0], wm[:, 1]
    wm_code = (gray - black).astype(np.int8)[:, None]
    bm_code = (bm + (2 * black - gray).sum(axis=(1, 2)).astype(np.int32)
               + DELTA + BIAS_VECTOR)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend([
        numpy_helper.from_array(wm_code, name="Wm_code"),
        numpy_helper.from_array(bm_code, name="Bm_code"),
        numpy_helper.from_array(np.array(1, np.uint8), name="black_code_u8"),
    ])
    used = {x for nd in nodes for x in nd.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
