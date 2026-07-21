#!/usr/bin/env python3
"""task017: encode the top/left borders directly with cropped 1x1 Conv."""
from pathlib import Path
import argparse
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v157_task018_task286_truth/task017.onnx"
ap = argparse.ArgumentParser()
ap.add_argument("--pairs", type=int, default=12, choices=range(6, 13))
args = ap.parse_args()
OUT = Path(__file__).resolve().parent / f"task017_border_conv_p{args.pairs}.onnx"

m = onnx.load(SRC)
old_nodes = list(m.graph.node)
nodes = [
    helper.make_node("Conv", ["input", "channel_ids_f"], ["top_f4"],
                     pads=[0, 0, -29, -9]),
    helper.make_node("Cast", ["top_f4"], ["top_u4"], to=TensorProto.UINT8),
    helper.make_node("Squeeze", ["top_u4", "squeeze_top"], ["top_flat"]),
    helper.make_node("Conv", ["input", "channel_ids_f"], ["left_f4"],
                     pads=[0, 0, -9, -29]),
    helper.make_node("Cast", ["left_f4"], ["left_u4"], to=TensorProto.UINT8),
    helper.make_node("Squeeze", ["left_u4", "squeeze_left"], ["left_flat"]),
] + old_nodes[6:]

for i, init in enumerate(m.graph.initializer):
    if init.name == "channel_ids_f":
        a = numpy_helper.to_array(init).reshape(1, 10, 1, 1)
        m.graph.initializer[i].CopyFrom(numpy_helper.from_array(a, "channel_ids_f"))
        break
# Pair columns are [12 top-border comparisons, 12 left-border comparisons].
if args.pairs < 12:
    for name in ("pair_left", "pair_right"):
        init = next(x for x in m.graph.initializer if x.name == name)
        a = numpy_helper.to_array(init)
        a = np.concatenate([a[:, :args.pairs], a[:, 12:12 + args.pairs]], axis=1)
        init.CopyFrom(numpy_helper.from_array(a, name))
m.graph.initializer.extend([
    numpy_helper.from_array(np.array([2], np.int64), "squeeze_top"),
    numpy_helper.from_array(np.array([3], np.int64), "squeeze_left"),
])
del m.graph.node[:]
m.graph.node.extend(nodes)
del m.graph.value_info[:]
# Prune constants made dead by replacing the original Slice/Einsum prefix.
used = {x for n in m.graph.node for x in n.input}
kept = [x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:]
m.graph.initializer.extend(kept)
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
