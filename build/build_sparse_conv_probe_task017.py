#!/usr/bin/env python3
"""Build the minimum 10-nnz depthwise sparse-Conv compatibility probe."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "tmp_sparse_conv_probe_task017" / "task017.onnx"


def main() -> None:
    values = numpy_helper.from_array(np.ones(10, dtype=np.float32), "t_0")
    indices = numpy_helper.from_array(
        np.stack(
            [np.arange(10, dtype=np.int64), np.zeros(10, dtype=np.int64),
             np.zeros(10, dtype=np.int64), np.zeros(10, dtype=np.int64)],
            axis=1,
        ),
        "t_0_indices",
    )
    weight = helper.make_sparse_tensor(values, indices, [10, 1, 1, 1])
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "t_0"], ["output"], group=10)],
        "task017_sparse_conv_probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        sparse_initializer=[weight],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=8,
        producer_name="task017-sparse-conv-probe",
    )
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
