#!/usr/bin/env python3
"""Direct dynamic-weight rewrite for task034.

Sparse initializers were investigated but rejected: ONNX type inference exposes
them as sparse tensors, while QLinearConv requires an ordinary tensor input.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v252_exact_rolling" / "task034.onnx"
OUT = ROOT / "solvers_agent_task034_sparse" / "task034_direct_wzp.onnx"


def sparse(name: str, array: np.ndarray) -> onnx.SparseTensorProto:
    flat = array.reshape(-1)
    indices = np.flatnonzero(flat).astype(np.int64)
    values = flat[indices]
    vt = numpy_helper.from_array(values, name)
    it = numpy_helper.from_array(indices, name + "__indices")
    return onnx.helper.make_sparse_tensor(vt, it, list(array.shape))


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    model = onnx.load(SRC)
    arrays = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}

    # Feed the transposed presence vector directly as ConvInteger weights.
    nodes = list(model.graph.node)
    add_index = next(i for i, n in enumerate(nodes) if n.op_type == "Add" and n.output == ["w1x1"])
    del nodes[add_index]
    final = next(n for n in nodes if n.op_type == "ConvInteger")
    final.op_type = "QLinearConv"
    final.input[:] = ["ray_u", "scale", "one_u8", "present_t", "scale", "wzp",
                      "scale", "zp_u8"]
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    dense_keep = []
    sparse_names: set[str] = set()
    for init in model.graph.initializer:
        if init.name == "base_w":
            continue
        if init.name not in sparse_names:
            dense_keep.append(init)
    del model.graph.initializer[:]
    model.graph.initializer.extend(dense_keep)
    del model.graph.sparse_initializer[:]
    wzp = np.zeros(10, dtype=np.uint8)
    wzp[0], wzp[2] = 2, 1
    model.graph.initializer.append(numpy_helper.from_array(wzp, "wzp"))
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.UINT8

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
