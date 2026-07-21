"""Peel task023 coverage maps by zeroing covered residual cells."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v93" / "task023.onnx"
OUTPUT = Path(__file__).resolve().parent / "task023_zero_residual.onnx"

model = onnx.load(SOURCE)
nodes = list(model.graph.node)

def zero_covered(coverage, residual, cond, output):
    return [
        helper.make_node("Equal", [coverage, "safe_name_1"], [cond]),
        helper.make_node("Where", [cond, residual, "safe_name_1"], [output]),
    ]

replace = {
    12: zero_covered("safe_name_43", "safe_name_19", "z1", "safe_name_44"),
    22: zero_covered("r2x", "safe_name_44", "z2", "safe_name_74"),
    34: zero_covered("r3x", "safe_name_74", "z3", "safe_name_102"),
    44: zero_covered("r4x", "safe_name_102", "z4", "safe_name_125"),
    # The partial square sums have no consumers except the final union.  A
    # variadic Sum creates only the final tensor instead of two partials.
    47: [helper.make_node("Max", ["safe_name_35", "r2q", "r3q", "safe_name_125"],
                          ["safe_name_129"])],
}
drop = {21, 23, 24, 33, 35, 36, 45, 46}
new_nodes = []
for index, node in enumerate(nodes):
    if index in drop:
        continue
    new_nodes.extend(replace.get(index, [node]))
del model.graph.node[:]
model.graph.node.extend(new_nodes)

del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
