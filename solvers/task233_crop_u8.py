#!/usr/bin/env python3
"""Use a UINT8 dynamic black crop and ConvInteger in task233 bitdecode."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task233_post_v165" / "task233_bitdecode_blocku8.onnx"
OUTPUT = Path(__file__).with_name("task233_bitdecode_crop_u8.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = []
    for old in model.graph.node:
        out = old.output[0] if old.output else ""
        if out == "target_code_f":
            nodes.extend([
                helper.make_node(
                    "Cast", ["black_crop"], ["black_crop_u8"],
                    name="black_crop_u8", to=TensorProto.UINT8,
                ),
                helper.make_node(
                    "ConvInteger", ["black_crop_u8", "code_w_u8"],
                    ["target_code"], name="target_code",
                ),
            ])
        elif out == "target_code":
            continue
        elif out == "is_hole":
            nodes.append(helper.make_node(
                "Cast", ["black_crop_u8"], ["is_hole"],
                name="is_hole", to=TensorProto.BOOL,
            ))
        else:
            nodes.append(deepcopy(old))

    code = next(x for x in model.graph.initializer if x.name == "code_w")
    code_u8 = numpy_helper.from_array(
        onnx.numpy_helper.to_array(code).astype(np.uint8), "code_w_u8"
    )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend([code_u8])
    used = {name for node in nodes for name in node.input if name}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    del model.graph.value_info[:]
    model.graph.value_info.extend([
        helper.make_tensor_value_info(
            "black_crop", TensorProto.FLOAT, [1, 1, 3, 3]
        ),
        helper.make_tensor_value_info(
            "grid30", TensorProto.UINT8, [1, 1, 30, 30]
        ),
    ])
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
