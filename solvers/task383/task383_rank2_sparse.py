#!/usr/bin/env python3
"""Exact task383 rewrite using rank-2 spatial bases.

The filename preserves the initial experiment name; the accepted build keeps
the bilinear kernel dense because ONNX sparse-Einsum inference is not scorable.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v254_exact_rolling" / "task383.onnx"
OUTPUT = Path(__file__).resolve().parent / "task383_rank2_sparse.onnx"


def set_equation(node: onnx.NodeProto, equation: str) -> None:
    for attr in node.attribute:
        if attr.name == "equation":
            attr.s = equation.encode()
            return
    raise KeyError(node.output[0])


def sparse_from_dense(tensor: onnx.TensorProto) -> onnx.SparseTensorProto:
    array = numpy_helper.to_array(tensor)
    indices = np.argwhere(array != 0).astype(np.int64)
    values = array[tuple(indices.T)]
    return helper.make_sparse_tensor(
        numpy_helper.from_array(values, name=tensor.name),
        numpy_helper.from_array(indices, name=tensor.name + "_indices"),
        list(array.shape),
    )


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    by_output = {out: node for node in graph.node for out in node.output}

    # The competition input has a fixed batch of one.  Keeping row/column
    # signals as [1,30] lets the two ReduceMax results feed the final spatial
    # basis directly, removing their otherwise redundant Unsqueeze tensors.
    set_equation(by_output["br_c"], "bkhw,bkt->bh")
    set_equation(by_output["bc_c"], "bkhw,bkt->bw")
    set_equation(by_output["Ich_c"], "bkhw,bh,bw,bkt->bkt")
    by_output["Ich_c"].input.append("notZ")
    set_equation(by_output["box_c"], "bkhw,bh,bw,bkt->bkt")
    by_output["box_c"].input.append("notZ")
    set_equation(by_output["cm"], "bkhw,bkt,bh->bw")
    set_equation(by_output["rm"], "bkhw,bkt,bw->bh")

    for tensor in graph.initializer:
        if tensor.name in {"zeros2_bool"}:
            array = numpy_helper.to_array(tensor)
            array = array.reshape(array.shape[:-1])
            tensor.CopyFrom(numpy_helper.from_array(array, tensor.name))

    # Every erosion slice remains on the coordinate axis (axis 1), but its
    # tensors are now rank 2.  Concatenating the four [1,30] signals on axis 0
    # creates [4,30] bases without materialising singleton feature axes.
    by_output["baseB"].input[:] = ["br", "ebr", "rm", "gr2"]
    by_output["baseB"].attribute[0].i = 0
    by_output["baseC"].input[:] = ["bc", "ebc", "cm", "gc2"]
    by_output["baseC"].attribute[0].i = 0
    # V retains [batch, color, selector], so it alone carries the batch axis.

    # The final contraction restores the fixed batch axis from a one-element
    # initializer.  This is algebraically identical to broadcasting the old
    # batch dimension through all three concatenations.
    final = by_output["output"]
    final.input[:] = ["V", "W", "baseB", "baseC"]
    set_equation(final, "bkj,jpq,pr,qc->bkrc")

    removed = {"gr", "gc"}
    kept = [node for node in graph.node if not any(x in removed for x in node.output)]
    del graph.node[:]
    graph.node.extend(kept)

    # Infer complete static metadata while W is dense.  ORT consumes sparse W
    # correctly, while standalone ONNX inference cannot always recover its
    # rank if metadata is absent.
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)

    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
