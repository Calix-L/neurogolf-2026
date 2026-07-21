#!/usr/bin/env python3
"""Store task324's 39x39 X kernel as an exact sparse initializer."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v144_task096" / "task324.onnx"
OUTPUT = Path(__file__).resolve().parent / "task324_sparse_xkernel.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    dense = next(x for x in model.graph.initializer if x.name == "x_kernel")
    array = numpy_helper.to_array(dense)
    indices = np.argwhere(array != 0).astype(np.int64)
    values = array[tuple(indices.T)]
    kept = [x for x in model.graph.initializer if x.name != dense.name]
    sparse_name = f"t_{len(kept)}"
    sparse = helper.make_sparse_tensor(
        numpy_helper.from_array(values, sparse_name),
        numpy_helper.from_array(indices),
        list(array.shape),
    )
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.sparse_initializer.append(sparse)
    for node in model.graph.node:
        node.input[:] = [sparse_name if name == dense.name else name for name in node.input]
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(f"{OUTPUT} nonzeros={len(indices)}")


if __name__ == "__main__":
    main()
