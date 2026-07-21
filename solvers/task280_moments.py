#!/usr/bin/env python3
"""Recover task280's two red row/column coordinates from exact moments."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v295_safe280" / "task280.onnx"
OUTPUT = Path(__file__).resolve().parent / "task280_moments.onnx"


def moment_roots(axis: str) -> list[onnx.NodeProto]:
    spatial_label = "h" if axis == "r" else "w"
    # There are exactly two red pixels.  If their coordinates are a,b, then
    # d=sqrt(2(a^2+b^2)-(a+b)^2)=|a-b| and the roots are (s+-d)/2.
    return [
        helper.make_node(
            "Einsum", ["input", "red_sel", "spatial_select", "coords20_f"],
            [f"{axis}_sum"],
            equation=f"bchw,c,x{spatial_label},x->b",
        ),
        helper.make_node(
            "Einsum", ["input", "red_sel", "spatial_select", "coords20_f", "coords20_f"],
            [f"{axis}_sqsum"],
            equation=f"bchw,c,x{spatial_label},x,x->b",
        ),
        helper.make_node("Mul", [f"{axis}_sum", f"{axis}_sum"], [f"{axis}_sum_sq"]),
        helper.make_node("Add", [f"{axis}_sqsum", f"{axis}_sqsum"], [f"{axis}_twosq"]),
        helper.make_node("Sub", [f"{axis}_twosq", f"{axis}_sum_sq"], [f"{axis}_disc"]),
        helper.make_node("Sqrt", [f"{axis}_disc"], [f"{axis}_delta"]),
        helper.make_node("Sub", [f"{axis}_sum", f"{axis}_delta"], [f"{axis}_lo2"]),
        helper.make_node("Add", [f"{axis}_sum", f"{axis}_delta"], [f"{axis}_hi2_raw"]),
        # A repeated coordinate needs a dummy second candidate so the later
        # 2x2 pairing can still recover both red pixels on the other axis.
        helper.make_node("Equal", [f"{axis}_delta", "not_left1_zero"], [f"{axis}_same"]),
        helper.make_node("Add", [f"{axis}_sum", "two_f"], [f"{axis}_dummy2"]),
        helper.make_node("Where", [f"{axis}_same", f"{axis}_dummy2", f"{axis}_hi2_raw"], [f"{axis}_hi2"]),
        helper.make_node("Concat", [f"{axis}_lo2", f"{axis}_hi2"], [f"{axis}_roots2"], axis=0),
        helper.make_node("Cast", [f"{axis}_roots2"], [f"{axis}_roots2_i8"], to=TensorProto.INT8),
        helper.make_node("Div", [f"{axis}_roots2_i8", "two_i8"], [f"{axis}idx_i8"]),
    ]


def main() -> None:
    model = onnx.load(SOURCE)
    # Drop rowsum/colsum, both TopKs, and their coordinate casts (nodes 0..5).
    kept = list(model.graph.node)[6:]
    del model.graph.node[:]
    model.graph.node.extend(moment_roots("r") + moment_roots("c") + kept)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.arange(20, dtype=np.float32), "coords20_f"),
        numpy_helper.from_array(np.array(2.0, dtype=np.float32), "two_f"),
        numpy_helper.from_array(np.array(2, dtype=np.int8), "two_i8"),
    ])
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
