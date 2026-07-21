from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v252_exact_rolling" / "task364.onnx"
OUT = Path(__file__).resolve().parent / "task364_pack_probe.onnx"

m = onnx.load(SRC)
g = m.graph
init = {x.name: numpy_helper.to_array(x) for x in g.initializer}
tabp = (init["tabA"].astype(np.uint16) + 8 * init["tabB"].astype(np.uint16)).astype(np.uint8)

# Preserve nodes before the two lookup branches and after their product.
prefix = list(g.node[:4])
suffix = list(g.node[13:])
packed = [
    helper.make_node("Gather", ["tabP", "idx"], ["gP"], axis=0),
    helper.make_node("MaxPool", ["gP"], ["PP1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    helper.make_node("Where", ["Gb", "PP1", "zero"], ["SP1"]),
    helper.make_node("MaxPool", ["SP1"], ["PP2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    helper.make_node("Mod", ["PP2", "eight"], ["PA2p"], fmod=0),
    helper.make_node("Div", ["PP2", "eight"], ["PB2p"]),
    helper.make_node("Mul", ["PA2p", "PB2p"], ["p2"]),
]
del g.node[:]
g.node.extend(prefix + packed + suffix)

kept = [x for x in g.initializer if x.name not in {"tabA", "tabB"}]
del g.initializer[:]
g.initializer.extend(kept)
g.initializer.extend([
    numpy_helper.from_array(tabp, "tabP"),
    numpy_helper.from_array(np.array(8, dtype=np.uint8), "eight"),
])

onnx.checker.check_model(m)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(m, OUT)
print(OUT)

# Also test whether the only required quantity can be propagated directly.
m2 = onnx.load(SRC)
g = m2.graph
init = {x.name: numpy_helper.to_array(x) for x in g.initializer}
tab_product = (init["tabA"] * init["tabB"]).astype(np.uint8)
nodes = list(g.node[:4]) + [
    helper.make_node("Gather", ["tabProduct", "idx"], ["gProduct"], axis=0),
    helper.make_node("MaxPool", ["gProduct"], ["P1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    helper.make_node("Where", ["Gb", "P1", "zero"], ["S1"]),
    helper.make_node("MaxPool", ["S1"], ["p2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
] + list(g.node[13:])
del g.node[:]
g.node.extend(nodes)
kept = [x for x in g.initializer if x.name not in {"tabA", "tabB"}]
del g.initializer[:]
g.initializer.extend(kept)
g.initializer.append(numpy_helper.from_array(tab_product, "tabProduct"))
out2 = OUT.with_name("task364_product_probe.onnx")
onnx.checker.check_model(m2)
onnx.save(m2, out2)
print(out2)
