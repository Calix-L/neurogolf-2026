#!/usr/bin/env python3
"""Run task366's three TopK selections before widening values to FP16."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper, shape_inference

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v215_pool" / "task366.onnx"
OUTDIR = ROOT / "tmp_fused_topk_v215_task366"
OUTPUT = OUTDIR / "task366.onnx"


def topk(input_name: str, k_name: str, value_u8: str, index_name: str):
    return helper.make_node(
        "TopK", [input_name, k_name], [value_u8, index_name],
        axis=0, largest=1, sorted=1,
    )


def cast(input_name: str, output_name: str, dtype: int):
    return helper.make_node("Cast", [input_name], [output_name], to=dtype)


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    new = []
    i = 0
    while i < len(old):
        if i == 70:
            new.extend(
                [
                    cast("f_rs246", "f_ndu247", TensorProto.UINT8),
                    topk("f_ndu247", "f_i187", "f_ntopk248_u8", "f_ntopk249"),
                    cast("f_ntopk248_u8", "f_ntopk248", TensorProto.FLOAT16),
                ]
            )
            i = 72
        elif i == 97:
            new.extend(
                [
                    topk("f_rs152", "f_fi8", "f_ctopk154_u8", "f_ctopk155"),
                    cast("f_ctopk154_u8", "f_ctopk154", TensorProto.FLOAT16),
                ]
            )
            i = 99
        elif i == 129:
            new.extend(
                [
                    cast("f_rs201", "f_fdu202", TensorProto.UINT8),
                    topk("f_fdu202", "f_i187", "f_ftopk203_u8", "f_ftopk204"),
                    cast("f_ftopk203_u8", "f_ftopk203", TensorProto.FLOAT16),
                ]
            )
            i = 131
        else:
            new.append(old[i])
            i += 1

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
