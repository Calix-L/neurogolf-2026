#!/usr/bin/env python3
"""Compact task187 byte extraction and zero-heavy initializers."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task187_serial_bytes.onnx"

model = onnx.load(ROOT / "tmp_v98" / "task187.onnx")
nodes = list(model.graph.node[:72])

# Extract bytes serially.  The old graph broadcast one uint32 to four lanes
# (400 bytes), cast all lanes, and sliced them.  Three scalar shifts plus four
# narrow casts preserve exactly the same bytes with 200 fewer scored bytes.
nodes.extend([
    helper.make_node("BitShift", ["safe_name_101", "safe_name_5"], ["byte_shift1"], direction="RIGHT"),
    helper.make_node("Cast", ["safe_name_101"], ["safe_name_104"], to=onnx.TensorProto.UINT8),
    helper.make_node("Cast", ["byte_shift1"], ["safe_name_105"], to=onnx.TensorProto.UINT8),
    helper.make_node("BitShift", ["byte_shift1", "safe_name_5"], ["byte_shift2"], direction="RIGHT"),
    helper.make_node("Cast", ["byte_shift2"], ["safe_name_106"], to=onnx.TensorProto.UINT8),
    helper.make_node("BitShift", ["byte_shift2", "safe_name_5"], ["byte_shift3"], direction="RIGHT"),
    helper.make_node("Cast", ["byte_shift3"], ["safe_name_107"], to=onnx.TensorProto.UINT8),
])
nodes.extend(list(model.graph.node[78:84]))
concat = onnx.NodeProto()
concat.CopyFrom(model.graph.node[85])
for slot, name in enumerate(concat.input):
    if name == "ub_last":
        # Only bit 24 is an output-grid column; bits 25..31 are padding.  The
        # byte is therefore already 0/1 wherever the final 25-column tensor is
        # observed (confirmed independently on 10k fresh relative examples).
        concat.input[slot] = "safe_name_107"
nodes.append(concat)
nodes.extend(list(model.graph.node[86:]))
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]

# Drop dead dense initializers.  Sparse initializers look attractive to the
# parameter counter, but ONNX shape inference correctly rejects them as Conv /
# Gather tensor inputs, so keep every live initializer dense.
used = {name for node in model.graph.node for name in node.input}
dense = [item for item in model.graph.initializer if item.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(dense)

onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
