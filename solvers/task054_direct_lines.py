#!/usr/bin/env python3
"""Paint task054's four horizontal/vertical lines directly into the final grid."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v185_pool" / "task054.onnx"
HERE = Path(__file__).resolve().parent
TARGET = HERE / "task054_direct_lines.onnx"

model = onnx.load(SOURCE)
graph = model.graph

# The line domains are subsets of the selected-color mask, while safe_name_92
# explicitly excludes that color.  Therefore a line-domain bit already implies
# the original full-grid `line_value > safe_name_92` condition.
for name in ("vs_h_enabled_u8", "vs_v_enabled_u8"):
    current = next(node for node in graph.node if name in node.output)
    graph.node.remove(current)
for output, domain, enabled in (
    ("vs_h_lines_u8", "vs_h_domain", "vs_h_enabled"),
    ("vs_v_lines_u8", "vs_v_domain", "vs_v_enabled"),
):
    current = next(node for node in graph.node if output in node.output)
    current.op_type = "And"
    del current.input[:]
    current.input.extend([domain, enabled])
    del current.attribute[:]

# Remove the old line-only grids, the 900-cell comparison, and the final
# 900-cell Where.  Prefix-index construction remains useful for direct paint.
remove_outputs = {
    "safe_name_307",  # flattened horizontal line values
    "safe_name_313",  # transposed vertical line values
    "safe_name_311",  # horizontal line-only scatter grid
    "safe_name_318",  # horizontal+vertical line-only scatter grid
    "safe_name_319",  # full-grid Greater mask
    "safe_name_338",  # full-grid final Where
    "output",
}
for current in list(graph.node):
    if any(name in remove_outputs for name in current.output):
        graph.node.remove(current)

# Append after safe_name_337, which is the fully reconstructed color grid.
graph.node.extend(
    [
        helper.make_node("Gather", ["safe_name_337", "safe_name_308"], ["direct_h_base"], axis=2),
        helper.make_node("Where", ["vs_h_lines_u8", "safe_name_167", "direct_h_base"], ["direct_h_paint"]),
        helper.make_node("Flatten", ["direct_h_paint"], ["safe_name_307"], axis=3),
        helper.make_node("ScatterND", ["safe_name_337", "safe_name_310", "safe_name_307"], ["safe_name_311"]),
        helper.make_node("Transpose", ["vs_v_lines_u8"], ["safe_name_313"], perm=[0, 1, 3, 2]),
        helper.make_node("Gather", ["safe_name_311", "vs_cols4"], ["direct_v_base"], axis=3),
        helper.make_node("Where", ["safe_name_313", "safe_name_167", "direct_v_base"], ["direct_v_paint"]),
        helper.make_node("ScatterElements", ["safe_name_311", "safe_name_317", "direct_v_paint"], ["safe_name_318"], axis=3),
        helper.make_node("Equal", ["safe_name_318", "safe_name_1"], ["output"]),
    ]
)

used = {name for node in graph.node for name in node.input if name}
kept = [item for item in graph.initializer if item.name in used]
del graph.initializer[:]
graph.initializer.extend(kept)
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, TARGET)
print(TARGET)
