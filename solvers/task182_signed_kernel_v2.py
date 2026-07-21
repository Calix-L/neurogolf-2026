"""Use task182's effective {-1,+1} QLinearConv kernel directly as INT8."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v179_pool" / "task182.onnx"
OUTPUT = HERE / "task182_signed_kernel.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)

    nodes = [deepcopy(node) for node in old[:16]]
    # Skip Cast(tmask_b -> uint8), retain the FP16 count branch, and directly
    # materialize the old 0/2 UINT8 kernel with one supported Where node.
    nodes.extend(deepcopy(node) for node in old[17:19])
    nodes.append(
        helper.make_node("Where", ["tmask_b", "two_u8", "z_u8"], ["kern"])
    )
    nodes.extend(deepcopy(node) for node in old[20:24])
    nodes.append(deepcopy(old[24]))
    nodes.extend(deepcopy(node) for node in old[25:])

    del model.graph.node[:]
    model.graph.node.extend(nodes)

    used = {name for node in nodes for name in node.input if name}
    retained_init = [deepcopy(item) for item in model.graph.initializer if item.name in used]
    retained_init.extend(
        [
            numpy_helper.from_array(np.array(2, dtype=np.uint8), name="two_u8"),
        ]
    )
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained_init)

    produced = {name for node in nodes for name in node.output if name}
    retained_vi = [
        deepcopy(item)
        for item in model.graph.value_info
        if item.name in produced and item.name != "kern"
    ]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained_vi)
    model.graph.value_info.append(
        helper.make_tensor_value_info("kern", onnx.TensorProto.UINT8, [1, 1, 5, 5])
    )

    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
