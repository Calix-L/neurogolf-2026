"""Infer task370 repetition period from occupied source rows."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "task370_slice_both.onnx"
OUTPUT = Path(__file__).resolve().parent / "task370_rowcount_period.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    rcast = next(n for n in nodes if n.output == ["rpres_u"])
    assert rcast.op_type == "Cast"
    for attr in rcast.attribute:
        if attr.name == "to":
            attr.i = TensorProto.FLOAT16

    first = next(i for i, n in enumerate(nodes) if n.output == ["rr4"])
    last = next(i for i, n in enumerate(nodes) if n.output == ["D"])
    nodes[first:last + 1] = [
        helper.make_node("ReduceSum", ["rpres_u"], ["period_f16"], keepdims=0),
        helper.make_node("Cast", ["period_f16"], ["period_rows"], to=TensorProto.INT32),
        helper.make_node("Cast", ["origin_r"], ["origin_r32"], to=TensorProto.INT32),
        helper.make_node("Sub", ["hr_i", "origin_r32"], ["period_down"]),
        helper.make_node("Squeeze", ["row_pos", "cch0"], ["row_pos0"]),
        helper.make_node("Squeeze", ["period_down", "cch0"], ["period_down0"]),
        helper.make_node("Where", ["row_pos0", "period_down0", "period_rows"], ["D"]),
    ]
    used = {name for n in nodes for name in n.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    stale = {"rr4", "cc4", "rrc1", "ccc1", "zc4", "idx4i", "idx4", "b4", "amx", "amx32"}
    kept_vi = [vi for vi in model.graph.value_info if vi.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    for vi in model.graph.value_info:
        if vi.name == "rpres_u":
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
