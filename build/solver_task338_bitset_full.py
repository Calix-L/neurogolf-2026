#!/usr/bin/env python3
"""Full-output task338 solver using packed rectangle-side parity."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parent
PACKED = ROOT / "solvers" / "task338_row_bitset.onnx"
BASE = ROOT / "tmp_v89" / "task338.onnx"
OUTPUT = ROOT / "solvers_agent_task338_bitset_full" / "task338.onnx"


def clone(proto):
    return type(proto).FromString(proto.SerializeToString())


def main() -> None:
    packed = onnx.load(PACKED)
    base = onnx.load(BASE)
    old = list(packed.graph.node)

    # vertical_red0 already contains exactly the two rectangle-side events on
    # every row that can have an interior.  The six horizontal-boundary nodes
    # were redundant (height-2 boxes have no non-red interior to leak into).
    prefix = [clone(node) for node in old[:9]]
    vertical = clone(old[14])
    vertical.output[0] = "events"
    suffix = [clone(node) for node in old[16:43]]  # prefix XOR + unpack
    nodes = prefix + [vertical] + suffix
    nodes.append(helper.make_node("Cast", ["inside"], ["fill_u8"], to=TensorProto.UINT8))

    # Reuse v89's exact dynamic 10/15/20/25 domain reconstruction, but feed it
    # the packed interior code instead of the dense Conv/CumSum code.
    nodes.extend(clone(node) for node in base.graph.node[8:25])
    nodes.append(helper.make_node("Max", ["fill_u8", "row_oog", "col_oog"], ["rcode"]))
    nodes.append(helper.make_node("Equal", ["rcode", "iota10"], ["output"]))

    used = {name for node in nodes for name in node.input}
    inits = []
    seen = set()
    for source in (packed, base):
        for item in source.graph.initializer:
            if item.name in used and item.name not in seen:
                inits.append(clone(item))
                seen.add(item.name)

    graph = helper.make_graph(
        nodes,
        "task338_bitset_full",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
