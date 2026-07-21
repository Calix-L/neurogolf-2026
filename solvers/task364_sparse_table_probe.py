#!/usr/bin/env python3
"""Probe sparse task364 lookup tables with explicit logical value_info."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task364_deeper" / "task364_mod96_qpad.onnx"
OUTPUT = Path(__file__).resolve().parent / "task364_sparse_table_probe.onnx"


def sparse(tensor):
    array = numpy_helper.to_array(tensor)
    indices = np.flatnonzero(array).astype(np.int64)
    values = array[indices]
    return helper.make_sparse_tensor(
        numpy_helper.from_array(values, tensor.name),
        numpy_helper.from_array(indices),
        list(array.shape),
    )


def build():
    model = onnx.load(SOURCE)
    names = {"tabA", "tabB"}
    tables = [deepcopy(item) for item in model.graph.initializer if item.name in names]
    kept = [deepcopy(item) for item in model.graph.initializer if item.name not in names]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.sparse_initializer.extend([sparse(item) for item in tables])
    model.graph.value_info.extend([
        helper.make_tensor_value_info(name, TensorProto.UINT8, [96]) for name in sorted(names)
    ])
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__": print(build())
