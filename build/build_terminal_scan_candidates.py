#!/usr/bin/env python3
"""Build high-saving terminal dtype candidates found in the v256 scan."""
from pathlib import Path

import onnx
from onnx import TensorProto


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "solvers_agent_terminal_scan_v256"
OUT.mkdir(exist_ok=True)


# task285: test whether ORT 1.24.4 implements TopK directly for INT8.
m = onnx.load(ROOT / "tmp_v256_exact_rolling/task285.onnx")
nodes = list(m.graph.node)
nodes = [n for i, n in enumerate(nodes) if i not in (3, 6)]
topk = next(n for n in nodes if n.op_type == "TopK" and n.input[0] == "gf")
topk.input[0] = "g"
topk.output[0] = "c"
del m.graph.node[:]
m.graph.node.extend(nodes)
del m.graph.value_info[:]
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT / "task285_topk_i8.onnx")


# task280: the final Einsum consumes exact 0/1 factors; keep it in FP16 and
# expose FP16 directly as the graph output (output tensors are not charged).
m = onnx.load(ROOT / "tmp_v256_exact_rolling/task280.onnx")
for n in m.graph.node:
    if n.output and n.output[0] in ("row_terms", "col_terms"):
        assert n.op_type == "Cast"
        for a in n.attribute:
            if a.name == "to":
                a.i = TensorProto.FLOAT16
    if n.output and n.output[0] == "output":
        # All other Einsum operands are FP32, so they must also be narrowed for
        # type consistency; this candidate is retained only if full-check passes.
        pass
m.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT16
del m.graph.value_info[:]
try:
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, OUT / "task280_terminal_fp16.onnx")
except Exception as exc:
    (OUT / "task280_terminal_fp16.rejected.txt").write_text(str(exc) + "\n")

print(OUT)
