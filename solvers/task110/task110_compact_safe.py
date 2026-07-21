"""Further exact dtype/algebra compaction of task110_range_bool."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
SRC = HERE / "task110_range_bool.onnx"
OUT = HERE / "task110_compact_safe.onnx"


def replace(nodes, first, last, new):
    a=next(i for i,n in enumerate(nodes) if first in n.output)
    b=next(i for i,n in enumerate(nodes) if last in n.output)
    nodes[a:b+1]=new


def main():
    m=onnx.load(SRC); nodes=list(m.graph.node)
    replace(nodes,"nz","strip_inverse",[
        helper.make_node("Sub",["ten","strip"],["inverse_raw"]),
        helper.make_node("Mod",["inverse_raw","ten"],["strip_inverse"]),
    ])
    replace(nodes,"nzr","nonsq",[
        helper.make_node("Equal",["rstrip_prefix","shf"],["eqsq"]),
        helper.make_node("Mul",["rstrip_prefix","shf"],["sq_product"]),
        helper.make_node("Where",["eqsq","zero","sq_product"],["sq_mismatch"]),
        helper.make_node("ReduceMax",["sq_mismatch"],["max_sq_mismatch"],keepdims=0),
        helper.make_node("Greater",["max_sq_mismatch","zero"],["nonsq"]),
    ])

    # INT8 Mod is legal ONNX but lacks an ORT CPU kernel, so the final phase
    # indices intentionally remain INT32.

    del m.graph.node[:];m.graph.node.extend(nodes)
    used={x for n in nodes for x in n.input}; kept=[x for x in m.graph.initializer if x.name in used]
    del m.graph.initializer[:];m.graph.initializer.extend(kept)
    del m.graph.value_info[:]
    m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True)
    onnx.save(m,OUT);print(OUT)


if __name__=='__main__':main()
