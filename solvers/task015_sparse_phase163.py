#!/usr/bin/env python3
"""Store task015's exact DST phase as a scorer-compatible sparse initializer."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v263_exact_rolling" / "task015.onnx"
OUTDIR = ROOT / "solvers_agent_task015_sparse_phase163"
OUTPUT = OUTDIR / "task015.onnx"


def build() -> onnx.ModelProto:
    model = onnx.load(SOURCE)
    graph = model.graph
    phase = next(item for item in graph.initializer if item.name == "phase")
    dense = numpy_helper.to_array(phase)
    coords = np.argwhere(dense != 0).astype(np.int64)
    values = dense[tuple(coords.T)].astype(np.float32)
    graph.initializer.remove(phase)

    # local_scorer._sanitize currently does not rename sparse initializers.
    # Four retained dense initializers consume t_0..t_3; the first unseen node
    # input is therefore t_4.  Naming the sparse value t_4 is a fixed point of
    # that sanitizer and is harmless to the official runtime.
    sparse_name = "t_4"
    sparse = helper.make_sparse_tensor(
        numpy_helper.from_array(values, sparse_name),
        numpy_helper.from_array(coords, sparse_name + "_indices"),
        list(dense.shape),
    )
    graph.sparse_initializer.append(sparse)
    for node in graph.node:
        node.input[:] = [sparse_name if name == "phase" else name for name in node.input]
    del graph.value_info[:]
    graph.value_info.append(
        helper.make_sparse_tensor_value_info(
            sparse_name, onnx.TensorProto.FLOAT, list(dense.shape)
        )
    )
    onnx.checker.check_model(model, full_check=False)
    return model


if __name__ == "__main__":
    OUTDIR.mkdir(exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
