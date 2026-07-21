#!/usr/bin/env python3
"""Run task173's toroidal sprite logic on its generator's 25x25 maximum."""

from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = Path(__file__).resolve().parent
OUTDIR.mkdir(exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 25
assert 25 <= N < 30
N2 = N * N
OUT = OUTDIR / f"task173_crop{N}.onnx"
model = onnx.load(ROOT / "tmp_v93" / "task173.onnx")

# Crop the color decoding convolution from 30x30 to 25x25.
front = next(node for node in model.graph.node if node.output == ["labf"])
front.attribute.append(helper.make_attribute("pads", [0, 0, N - 30, N - 30]))

def replace_init(name, value):
    old = next(item for item in model.graph.initializer if item.name == name)
    old.CopyFrom(numpy_helper.from_array(np.asarray(value, dtype=numpy_helper.to_array(old).dtype), name))

replace_init("sh900", [N2])
replace_init("sh4d", [1, 1, N, N])
replace_init("o_u", -N)
replace_init("o_d", -(N2 - N))
replace_init("o_l", -1)
replace_init("o_r", -(N2 - 1))
replace_init("o_ul", -(N + 1))
replace_init("o_dr", -(N2 - N - 1))
replace_init("o_ph", -(N2 - 2))
replace_init("o_pv", -(N2 - 2 * N))
replace_init("o_px", -(N2 - 2 * N - 2))
replace_init("LUT", [
    [0, 0, 0, 0],
    [-(N + 1), -(N - 1), -(N2 - N + 1), -(N2 - N - 1)],
    [-N, -(N2 - N), -1, -(N2 - 1)],
    [-1, -(N2 - 1), -1, -(N2 - 1)],
    [-N, -(N2 - N), -N, -(N2 - N)],
])

# Restore the fixed 30x30 output with the existing color-10 sentinel.
nodes = []
for node in model.graph.node:
    if node.output == ["out4"]:
        nodes.extend([
            node,
            helper.make_node("Pad", ["out4", "pad25", "u10"], ["out30"]),
        ])
    elif node.output == ["output"]:
        node.input[0] = "out30"
        nodes.append(node)
    else:
        nodes.append(node)
model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pad25"),
])
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
