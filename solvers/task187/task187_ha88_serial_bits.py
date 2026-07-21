#!/usr/bin/env python3
"""Combine the safe ha(8,8) lift with narrow serial byte-to-bit unpacking."""

from pathlib import Path

import onnx
from onnx import helper

HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task187_ha_8_8.onnx")
nodes = list(model.graph.node)

# Locate and replace the three broadcast Shift+And unpack pairs.  Serial
# one-bit lanes cost 14*25 bytes per byte versus 2*200 bytes for the broadcast
# form; the seventh quotient is already the final bit.
start = next(i for i, node in enumerate(nodes) if node.output and node.output[0] == "ub_shift0")
end = next(i for i, node in enumerate(nodes) if node.output and node.output[0] == "safe_name_117")
concat = nodes[end]
parts = []
replacement = []
for byte_index, source in enumerate(("safe_name_104", "safe_name_105", "safe_name_106")):
    current = source
    for bit_index in range(7):
        bit = f"serial_bit_{byte_index}_{bit_index}"
        shifted = f"serial_q_{byte_index}_{bit_index + 1}"
        replacement.append(helper.make_node("BitwiseAnd", [current, "one_bit_u8"], [bit]))
        replacement.append(helper.make_node("BitShift", [current, "one_bit_u8"], [shifted], direction="RIGHT"))
        parts.append(bit)
        current = shifted
    parts.append(current)
parts.append("safe_name_107")
new_concat = helper.make_node("Concat", parts, ["safe_name_117"], axis=3)
nodes = nodes[:start] + replacement + [new_concat] + nodes[end + 1:]
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
used = {name for node in nodes for name in node.input}
kept = [item for item in model.graph.initializer if item.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)

target = HERE / "task187_ha88_serial_bits.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
