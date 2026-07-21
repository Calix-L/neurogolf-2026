#!/usr/bin/env python3
"""Build 256-bucket task233 LUT candidates by deleting each signature bit."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task233.onnx"
OUTDIR = Path(__file__).resolve().parent


def build(drop: int) -> Path:
    model = onnx.load(SOURCE)
    init = {x.name: x for x in model.graph.initializer}
    weights = numpy_helper.to_array(init["code_w"]).copy().reshape(-1)
    for bit in range(9):
        weights[bit] = 0 if bit == drop else 1 << (bit - (bit > drop))
    weights = weights.reshape(1, 1, 3, 3)
    replacements = {
        "code_w": numpy_helper.from_array(weights, "code_w"),
        "zero513": numpy_helper.from_array(np.zeros(256, np.uint8), "zero513"),
    }
    kept = [replacements.get(x.name, x) for x in model.graph.initializer]

    nodes = list(model.graph.node)
    rot_mod_index = next(i for i, n in enumerate(nodes) if n.output and n.output[0] == "rot_codes_i32")
    rot_mod = nodes[rot_mod_index]
    assert rot_mod.op_type == "Mod" and rot_mod.input[1] == "radix_i32"
    inserted = []
    if drop == 8:
        kept.append(numpy_helper.from_array(np.array(256, np.int32), "hash256_i32"))
        rot_mod.input[1] = "hash256_i32"
        hash_name = "rot_codes_i32"
    elif drop == 0:
        kept.append(numpy_helper.from_array(np.array(2, np.int32), "hash_two_i32"))
        hash_name = "rot_hash_i32_0"
        inserted.append(
            helper.make_node("Div", ["rot_codes_i32", "hash_two_i32"], [hash_name])
        )
    else:
        kept.extend([
            numpy_helper.from_array(np.array(1 << drop, np.uint16), f"hash_low_mod_{drop}"),
            numpy_helper.from_array(np.array(1 << (drop + 1), np.uint16), f"hash_high_div_{drop}"),
            numpy_helper.from_array(np.array(1 << drop, np.uint16), f"hash_high_mul_{drop}"),
        ])
        inserted.extend([
            helper.make_node("Cast", ["rot_codes_i32"], [f"hash_u16_{drop}"], to=TensorProto.UINT16),
            helper.make_node("Mod", [f"hash_u16_{drop}", f"hash_low_mod_{drop}"], [f"hash_low_{drop}"]),
            helper.make_node("Div", [f"hash_u16_{drop}", f"hash_high_div_{drop}"], [f"hash_high_{drop}"]),
            helper.make_node("Mul", [f"hash_high_{drop}", f"hash_high_mul_{drop}"], [f"hash_high_scaled_{drop}"]),
            helper.make_node("Add", [f"hash_low_{drop}", f"hash_high_scaled_{drop}"], [f"hash_compact_{drop}"]),
        ])
        compact_u16 = f"hash_compact_{drop}"
        hash_name = f"rot_hash_i32_{drop}"
        inserted.append(helper.make_node("Cast", [compact_u16], [hash_name], to=TensorProto.INT32))

    for node in nodes:
        if node.output and node.output[0] == "rot_indices":
            node.input[:] = [hash_name if x == "rot_codes_i32" else x for x in node.input]
    nodes[rot_mod_index + 1:rot_mod_index + 1] = inserted
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    for value in model.graph.value_info:
        if value.name in {"color_lut", "rank_lut"}:
            value.type.tensor_type.shape.dim[0].dim_value = 256
    onnx.checker.check_model(model, full_check=True)
    path = OUTDIR / f"task233_hash_drop{drop}.onnx"
    onnx.save(model, path)
    return path


def main() -> None:
    for drop in range(9):
        print(build(drop))


if __name__ == "__main__":
    main()
