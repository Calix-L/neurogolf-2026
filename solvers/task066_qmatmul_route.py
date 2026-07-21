"""Fuse task066's three route-segment outer products with QLinearMatMul."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v91" / "task066.onnx"
OUTPUT = Path(__file__).resolve().parent / "task066_qmatmul_route.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    remove = {"term0", "term1", "term2", "route_u8", "safe_name_244"}
    nodes = [n for n in nodes if not any(o in remove for o in n.output)]
    q2_i = next(i for i, n in enumerate(nodes) if n.output == ["q2"])
    model.graph.initializer.extend([
        numpy_helper.from_array(np.array(1, np.float32), "route_scale"),
        numpy_helper.from_array(np.array(0, np.uint8), "route_zero"),
    ])
    replacement = [
        helper.make_node("Concat", ["p0", "p1", "p2"], ["route_p2"], axis=1),
        helper.make_node("Unsqueeze", ["route_p2", "safe_name_14"], ["route_p"]),
        helper.make_node("Concat", ["q0", "q1", "q2"], ["route_q"], axis=1),
        helper.make_node(
            "QLinearMatMul",
            ["route_p", "route_scale", "route_zero",
             "route_q", "route_scale", "route_zero",
             "route_scale", "route_zero"],
            ["route_u8"],
        ),
        helper.make_node("Cast", ["route_u8"], ["safe_name_244"], to=TensorProto.BOOL),
    ]
    nodes[q2_i + 1:q2_i + 1] = replacement
    used = {name for n in nodes for name in n.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    stale = {"term0", "term1", "term2"}
    kept_vi = [vi for vi in model.graph.value_info if vi.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
