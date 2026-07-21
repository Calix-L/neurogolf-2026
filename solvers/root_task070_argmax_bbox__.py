"""Replace four length-30 cumulative scans in task070 with scalar bbox moments."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v252_exact_rolling/task070.onnx"
OUTPUT = Path(__file__).with_name("task070.onnx")

base = onnx.load(SOURCE)
init = {tensor.name: numpy_helper.to_array(tensor) for tensor in base.graph.initializer}
bbox_source = onnx.load(ROOT / "tmp_v252_exact_rolling/task031.onnx")
bbox_init = {
    tensor.name: numpy_helper.to_array(tensor)
    for tensor in bbox_source.graph.initializer
}

initializers = [
    numpy_helper.from_array(init["sel8"].astype(np.float32), "sel8"),
    numpy_helper.from_array(init["F"].astype(np.float32), "F"),
    numpy_helper.from_array(np.ones((1, 30), np.float32), "ones"),
    numpy_helper.from_array(np.arange(30, dtype=np.int32).reshape(1, 30), "idx"),
    numpy_helper.from_array(bbox_init["h_inc"].astype(np.float32), "h_inc"),
    numpy_helper.from_array(bbox_init["h_dec"].astype(np.float32), "h_dec"),
    numpy_helper.from_array(np.asarray(bbox_init["L"], np.float32), "L"),
    numpy_helper.from_array(np.asarray(bbox_init["negL"], np.float32), "negL"),
]

nodes = []
for prefix, axis in (("r", "i"), ("c", "j")):
    nodes.extend([
        helper.make_node("Einsum", ["input", "sel8", "h_inc"], [f"{prefix}last_sum"],
                         equation=f"naij,a,{axis}->n"),
        helper.make_node("Log", [f"{prefix}last_sum"], [f"{prefix}last_log"]),
        helper.make_node("Div", [f"{prefix}last_log", "L"], [f"{prefix}last_f"]),
        helper.make_node("Cast", [f"{prefix}last_f"], [f"{prefix}last"], to=TensorProto.INT32),
        helper.make_node("Einsum", ["input", "sel8", "h_dec"], [f"{prefix}first_sum"],
                         equation=f"naij,a,{axis}->n"),
        helper.make_node("Log", [f"{prefix}first_sum"], [f"{prefix}first_log"]),
        helper.make_node("Div", [f"{prefix}first_log", "negL"], [f"{prefix}first_f"]),
        helper.make_node("Ceil", [f"{prefix}first_f"], [f"{prefix}first_c"]),
        helper.make_node("Cast", [f"{prefix}first_c"], [f"{prefix}first"], to=TensorProto.INT32),
        helper.make_node("GreaterOrEqual", ["idx", f"{prefix}first"], [f"{prefix}ge"]),
        helper.make_node("LessOrEqual", ["idx", f"{prefix}last"], [f"{prefix}le"]),
        helper.make_node("And", [f"{prefix}ge", f"{prefix}le"], [f"{prefix}mask_b"]),
        helper.make_node("Cast", [f"{prefix}mask_b"], [f"{prefix}mask"], to=TensorProto.FLOAT),
        helper.make_node(
            "Concat", ["ones", f"{prefix}mask"], ["P" if prefix == "r" else "Q"],
            axis=0,
        ),
    ])
nodes.append(
    helper.make_node(
        "Einsum", ["input", "F", "P", "Q"], ["output"],
        equation="naij,tak,ti,tj->nkij",
    )
)

graph = helper.make_graph(
    nodes,
    "task070_argmax_bbox",
    [onnx.ValueInfoProto().FromString(base.graph.input[0].SerializeToString())],
    [onnx.ValueInfoProto().FromString(base.graph.output[0].SerializeToString())],
    initializers,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = base.ir_version
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
