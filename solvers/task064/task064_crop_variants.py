"""Build task064 dynamic-pool variants with smaller spatial cores.

The public 8,356-cost graph uses a 24x24 color projection and produces a
23x23 paint mask before padding it back to the scorer's 30x30 canvas. This
script preserves the graph exactly while varying that core size.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v163_task017_modcompact" / "task064.onnx"
OUT = Path(__file__).resolve().parent


def set_ints(node, name, values):
    for attr in node.attribute:
        if attr.name == name:
            del attr.ints[:]
            attr.ints.extend(values)
            return
    raise KeyError((node.op_type, name))


def build(size: int) -> Path:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    crop = 30 - size
    set_ints(nodes[8], "pads", [0, 0, -crop, -crop])

    set_ints(nodes[10], "kernel_shape", [1, size])
    set_ints(nodes[10], "pads", [0, 0, -1, 0])
    set_ints(nodes[12], "kernel_shape", [size, 1])
    set_ints(nodes[12], "pads", [0, 0, 0, -1])

    set_ints(nodes[16], "kernel_shape", [1, size])
    set_ints(nodes[16], "pads", [0, size - 1, -1, -1])
    set_ints(nodes[17], "kernel_shape", [1, size])
    set_ints(nodes[17], "pads", [0, 0, -1, size - 2])
    set_ints(nodes[18], "kernel_shape", [size, 1])
    set_ints(nodes[18], "pads", [size - 1, 0, -1, -1])
    set_ints(nodes[19], "kernel_shape", [size, 1])
    set_ints(nodes[19], "pads", [0, 0, size - 2, -1])

    pad = numpy_helper.from_array(
        np.asarray([0, 0, 31 - size, 31 - size], dtype=np.int64),
        name="pads_hw",
    )
    for index, init in enumerate(model.graph.initializer):
        if init.name == "pads_hw":
            model.graph.initializer[index].CopyFrom(pad)
            break
    else:
        raise KeyError("pads_hw")

    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    path = OUT / f"task064_crop_core_{size}.onnx"
    onnx.save(model, path)
    return path


if __name__ == "__main__":
    for core_size in range(18, 24):
        print(build(core_size))
