#!/usr/bin/env python3
"""Add compact UINT8 motif summation to the validated task191 shape rewrite."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper, shape_inference

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_shape_chain_v215_task191" / "task191.onnx"
OUTDIR = ROOT / "tmp_fused_reduce_shape_v215_task191"
OUTPUT = OUTDIR / "task191.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    cast_i = next(i for i, n in enumerate(old) if list(n.output) == ["motif_f16_sum"])
    reduce_i = next(i for i, n in enumerate(old) if list(n.output) == ["total_motif_f16"])
    assert reduce_i == cast_i + 1
    replacement = [
        helper.make_node("ReduceSum", ["motif"], ["total_motif_u8"], keepdims=0),
        helper.make_node("Cast", ["total_motif_u8"], ["total_motif_f16"],
                         to=TensorProto.FLOAT16),
    ]
    new = old[:cast_i] + replacement + old[reduce_i + 1:]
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
