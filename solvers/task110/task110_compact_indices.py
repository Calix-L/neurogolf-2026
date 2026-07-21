"""Exact task110 compaction: scalar phase tests and UINT8 index arithmetic."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "tmp_v168_task148_concat_cast" / "task110.onnx"
OUT = HERE / "task110_compact_indices.onnx"


def main() -> None:
    model = onnx.load(SRC)

    # The selected periods, transposed phases, and both index-vector additions
    # are bounded by 31.  Keep that arithmetic in UINT8 and cast only the two
    # final tensors consumed as Gather indices.
    uint8_initializers = {
        "c29",
        "c30",
        "P5",
        "PT5",
        "P6",
        "PT6",
        "P7",
        "PT7",
        "P8",
        "P9",
    }
    rebuilt = []
    for init in model.graph.initializer:
        if init.name in uint8_initializers:
            value = numpy_helper.to_array(init).astype(np.uint8)
            rebuilt.append(numpy_helper.from_array(value, name=init.name))
        elif init.name != "n29":
            rebuilt.append(init)
    del model.graph.initializer[:]
    model.graph.initializer.extend(rebuilt)

    period = {str(p) for p in range(5, 9)}
    nodes = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""

        # any(span > 10) == max(span) > 10 because the threshold is scalar in
        # this compact graph.  This turns each 18-element boolean reduction
        # into a scalar comparison.
        if out.startswith("bad") and out[3:] in period:
            continue
        if out.startswith("mx") and out[2:] in period:
            p = out[2:]
            nodes.extend(
                [
                    helper.make_node(
                        "ReduceMax", [f"span{p}"], [f"max_span{p}"], keepdims=0
                    ),
                    helper.make_node("Greater", [f"max_span{p}", "ten"], [out]),
                ]
            )
            continue
        if out.startswith("cons") and out[4:] in period:
            continue

        # The four decision flags now mean "bad" instead of "consistent";
        # reversing Where's data inputs preserves the exact selected tensor.
        if node.op_type == "Where" and node.input and node.input[0].startswith("cons"):
            copy = onnx.NodeProto()
            copy.CopyFrom(node)
            copy.input[0] = "mx" + node.input[0][4:]
            copy.input[1], copy.input[2] = node.input[2], node.input[1]
            nodes.append(copy)
            continue

        # c30 + period is at most 11, so the old Min(..., 11) was an identity.
        if out == "csh":
            nodes.append(helper.make_node("Cast", ["csh0"], ["csh"], to=TensorProto.INT32))
            continue

        # Compute the 29 column indices in UINT8, then cast once for Gather and
        # for the final row-index Concat.
        if out == "ci":
            copy = onnx.NodeProto()
            copy.CopyFrom(node)
            copy.output[0] = "ci_u8"
            nodes.extend(
                [copy, helper.make_node("Cast", ["ci_u8"], ["ci"], to=TensorProto.INT32)]
            )
            continue

        nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(nodes)

    used = {name for node in nodes for name in node.input if name}
    kept = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]

    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
