"""Probe whether task145 BSP leaf area ordering collapses to perimeter ordering."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v145_task025_final" / "task145.onnx"
OUT = Path(__file__).resolve().parent / "task145_perimeter_probe.onnx"

m = onnx.load(SRC)
nodes = list(m.graph.node)
a = next(i for i,n in enumerate(nodes) if "width_u8" in n.output)
b = next(i for i,n in enumerate(nodes) if "area" in n.output)
nodes[a:b+1] = [
    helper.make_node("Add", ["lr_sum_u8", "ud_sum_u8"], ["dimension_complement_sum"]),
    helper.make_node("Sub", ["forty_u8", "dimension_complement_sum"], ["area"]),
]
del m.graph.node[:]
m.graph.node.extend(nodes)
m.graph.initializer.append(numpy_helper.from_array(np.array(40,np.uint8), "forty_u8"))
used = {x for n in m.graph.node for x in n.input}
kept = [x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:]
m.graph.initializer.extend(kept)
del m.graph.value_info[:]
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
