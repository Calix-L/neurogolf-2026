#!/usr/bin/env python3
"""Commute task213's two FP16 casts after scalar ReduceMax operations."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper, shape_inference

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v215_pool" / "task213.onnx"
OUTDIR = ROOT / "tmp_fused_reduce_v215_task213"
OUTPUT = OUTDIR / "task213.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    assert old[2].op_type == old[3].op_type == "Cast"
    assert old[15].op_type == old[16].op_type == "ReduceMax"

    new = list(old[:2]) + list(old[4:15])
    new.extend(
        [
            helper.make_node("ReduceMax", ["row_cnt"], ["max_row_f32"],
                             axes=[1], keepdims=0),
            helper.make_node("Cast", ["max_row_f32"], ["max_row"],
                             to=TensorProto.FLOAT16),
            helper.make_node("ReduceMax", ["col_cnt"], ["max_col_f32"],
                             axes=[1], keepdims=0),
            helper.make_node("Cast", ["max_col_f32"], ["max_col"],
                             to=TensorProto.FLOAT16),
        ]
    )
    new.extend(old[17:])
    del model.graph.node[:]
    model.graph.node.extend(new)
    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)

    OUTDIR.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(f"{SOURCE}: {fast_cost(SOURCE.read_bytes())}")
    print(f"{OUTPUT}: {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
