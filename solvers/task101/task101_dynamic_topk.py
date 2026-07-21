"""Use the exact red count as task101 TopK K instead of 21 padded slots."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v90" / "task101.onnx"
OUTPUT = Path(__file__).resolve().parent / "task101_dynamic_topk.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    top = next(i for i, node in enumerate(nodes) if node.output == ["bd", "be"])
    assert nodes[top].op_type == "TopK"
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([0], dtype=np.int64), "dynk_axis0")
    )
    count_nodes = [
        helper.make_node("Cast", ["3"], ["red_i32"], to=TensorProto.INT32),
        helper.make_node("ReduceSum", ["red_i32"], ["red_count_i32"], keepdims=0),
        helper.make_node("Cast", ["red_count_i32"], ["red_count64"], to=TensorProto.INT64),
        helper.make_node("Unsqueeze", ["red_count64", "dynk_axis0"], ["red_k"]),
    ]
    nodes[top].input[1] = "red_k"
    nodes = nodes[:top] + count_nodes + nodes[top:]
    used = {name for node in nodes for name in node.input}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
