#!/usr/bin/env python3
"""Keep task018's binary rare-pixel TopK input in INT8."""

from pathlib import Path

import onnx
import numpy as np
from onnx import TensorProto
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task018_compact_core.onnx"
OUTPUT = HERE / "task018_compact_sparse_i8.onnx"


def build():
    model = onnx.load(SOURCE)
    cast = next(
        node for node in model.graph.node
        if node.op_type == "Cast" and list(node.output) == ["sparse_c1_flat"]
    )
    to = next(attr for attr in cast.attribute if attr.name == "to")
    to.i = TensorProto.INT8
    model.graph.initializer.append(
        numpy_helper.from_array(np.array(0, dtype=np.int8), "sparse_i8_zero")
    )
    valid = next(
        node for node in model.graph.node
        if node.op_type == "Greater" and "sparse_c1_values" in node.input
    )
    valid.input[1] = "sparse_i8_zero"

    # Remove stale FP16 metadata for the changed Cast/TopK chain, then infer it.
    changed = {"sparse_c1_flat", "sparse_c1_values"}
    kept = [vi for vi in model.graph.value_info if vi.name not in changed]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
