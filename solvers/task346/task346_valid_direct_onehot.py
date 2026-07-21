#!/usr/bin/env python3
"""Compact task346 with valid ring detection and direct rank-4 OneHot."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v199_pool" / "task346.onnx"
OUT = Path(__file__).resolve().parent / "task346_valid_direct_onehot.onnx"


def main() -> None:
    model = onnx.load(SRC)
    nodes = []
    for node in model.graph.node:
        if node.output and node.output[0] == "combined0_i8":
            # A padded-border 3x3 window has at least one zero outside the
            # crop, so it can never reach the exact ring score of eight.
            node.ClearField("attribute")
            node.attribute.extend([])
            nodes.append(node)
        elif node.output and node.output[0] == "outOneHot":
            nodes.append(helper.make_node(
                "Reshape", ["selIdx", "shape111"], ["selIdx111"]
            ))
            nodes.append(helper.make_node(
                "OneHot", ["selIdx111", "depth10", "onehot_vals"],
                ["outOneHot4d"], axis=1,
            ))
        elif node.output and node.output[0] == "outOneHot4d":
            continue
        else:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    # Preserve the source model's proven static shape for the dynamic channel
    # Slice.  Replace only values whose producer/shape changed.
    values = [
        vi for vi in model.graph.value_info
        if vi.name not in {"combined0_i8", "outOneHot"}
    ]
    del model.graph.value_info[:]
    model.graph.value_info.extend(values)
    model.graph.value_info.append(helper.make_tensor_value_info(
        "combined0_i8", onnx.TensorProto.INT8, [1, 1, 8, 8]
    ))
    kept = [x for x in model.graph.initializer if x.name != "reshape_1_10_1_1"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.initializer.append(
        numpy_helper.from_array(np.asarray([1, 1, 1], dtype=np.int64), name="shape111")
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
