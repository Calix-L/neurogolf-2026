#!/usr/bin/env python3
"""Narrow task054's Scatter/GatherND stencil indices from int64 to int32."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v215_pool" / "task054.onnx"
OUT = ROOT / "tmp_i32_fused_v215_task054" / "task054.onnx"


def main() -> None:
    model = onnx.load(SRC)

    # These tensors only participate in index arithmetic.  GatherND,
    # ScatterND, Gather, and ScatterElements all accept int32 indices in ORT.
    for index, init in enumerate(model.graph.initializer):
        if init.name not in {"safe_name_25", "vcs_stencil_offsets"}:
            continue
        narrowed = numpy_helper.to_array(init).astype(np.int32)
        model.graph.initializer[index].CopyFrom(
            numpy_helper.from_array(narrowed, name=init.name)
        )

    rewritten = []
    for node in model.graph.node:
        output = node.output[0] if node.output else ""
        if output == "safe_name_309":
            rewritten.append(
                helper.make_node(
                    "Cast", ["safe_name_308"], ["task054_rows_i32"],
                    to=TensorProto.INT32,
                )
            )
            node.input[0] = "task054_rows_i32"
        elif output == "direct_h_same_row":
            node.input[1] = "task054_rows_i32"
        elif output == "safe_name_323":
            rewritten.append(
                helper.make_node(
                    "Cast", ["safe_name_321"], ["task054_centers_rows_i32"],
                    to=TensorProto.INT32,
                )
            )
            node.input[0] = "task054_centers_rows_i32"
        elif output == "safe_name_324":
            node.input[0] = "safe_name_316"
        elif output == "direct_v_same_col":
            node.input[1] = "safe_name_316"
        rewritten.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten)

    # Old declarations pin these values to int64 and would also be charged by
    # the scorer after the rewrite.  Let shape inference recreate them.
    changed = {
        "safe_name_309", "safe_name_310", "direct_h_same_row",
        "safe_name_323", "safe_name_324", "vcs_centers", "vcs_centers_u",
        "safe_name_329", "direct_v_same_col",
    }
    kept = [item for item in model.graph.value_info if item.name not in changed]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)

    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
