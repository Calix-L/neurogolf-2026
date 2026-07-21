#!/usr/bin/env python3
"""Build task191's paint weights from the existing transform orbit.

The old graph rotated the full six-kernel Concat and then transposed its
6-channel dimension.  Four rotated kernels already exist in the D4 orbit;
only the horizontal and anti-diagonal reflections need new 5x5 views.
"""

from pathlib import Path

import onnx
from onnx import helper, shape_inference

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v215_pool" / "task191.onnx"
OUTDIR = ROOT / "tmp_shape_chain_v215_task191"
OUTPUT = OUTDIR / "task191.onnx"


def n(op: str, inputs: list[str], outputs: list[str], **attrs):
    return helper.make_node(op, inputs, outputs, **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    old_types = {vi.name: vi.type for vi in model.graph.value_info}
    assert old[43].op_type == "Slice" and old[44].op_type == "Transpose"

    new = list(old[:43])
    new.extend(
        [
            # R180(vertical reflection) = horizontal reflection.
            n(
                "Slice",
                ["valid_small", "step_neg1", "ends_neg6", "step_neg1", "step_neg1"],
                ["valid_hflip"],
            ),
            # R180(transpose) = anti-diagonal reflection.
            n(
                "Slice",
                ["v_T", "flip_steps", "flip_ends", "flip_axes", "flip_steps"],
                ["valid_anti_transpose"],
            ),
            # Preserve the original channel order after the implicit R180:
            # [I,R90,R180,R270,V,T] -> [R180,R270,I,R90,H,antiT].
            n(
                "Concat",
                ["_v_112", "v_Tb", "valid_small", "v_Ta", "valid_hflip", "valid_anti_transpose"],
                ["paint_kernel"],
                axis=1,
            ),
        ]
    )
    new.extend(old[45:])
    del model.graph.node[:]
    model.graph.node.extend(new)

    used = {name for nd in model.graph.node for name in nd.input if name}
    kept = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=False)
    produced = {name for nd in model.graph.node for name in nd.output if name}
    for vi in model.graph.value_info:
        if vi.name in produced and vi.name in old_types:
            vi.type.CopyFrom(old_types[vi.name])
    onnx.checker.check_model(model)

    OUTDIR.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(f"{SOURCE}: {fast_cost(SOURCE.read_bytes())}")
    print(f"{OUTPUT}: {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
