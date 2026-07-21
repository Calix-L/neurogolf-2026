"""Build row/column factors in bool, then cast each combined matrix once."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v175_fastbatch" / "task340.onnx"
OUT = HERE / "task340_bool_factor_concat.onnx"

m = onnx.load(SRC)

# These casts only feed the two factor Concat nodes.  The m_cinner/m_rinner
# casts are deliberately retained because ReduceSum does not accept bool.
remove_cast_outputs = {
    "m_cL", "m_cLm", "m_rL", "m_rLm", "m_cin", "m_rin",
    "top30", "bot30", "lef30", "rig30",
}
bool_source = {
    "m_cL": "m_cL_b", "m_cLm": "m_cLm_b",
    "m_rL": "m_rL_b", "m_rLm": "m_rLm_b",
    "m_cin": "cin_b", "m_rin": "rin_b",
    "top30": "top_b", "bot30": "bot_b",
    "lef30": "lef_b", "rig30": "rig_b",
    "m_cinner": "ci_b", "m_rinner": "ri_b",
}

nodes = []
for node in m.graph.node:
    out0 = node.output[0] if node.output else ""
    if out0 in {"LCp1", "LRp1"}:
        continue
    if out0 == "e1_e":
        nodes.append(helper.make_node("Add", ["e1_s", "c1"], ["e1_e"],
                                      name="compact_e1_end"))
        continue
    if out0 == "e2_e":
        nodes.append(helper.make_node("Add", ["e2_s", "c1"], ["e2_e"],
                                      name="compact_e2_end"))
        continue
    if out0 == "Wf16":
        node.input[:] = ["Wm1", "one_f16"]
    if out0 == "Hf16":
        node.input[:] = ["Hm1", "one_f16"]
    if node.op_type == "Cast" and out0 in remove_cast_outputs:
        continue
    if out0 in {"row_factors", "col_factors"}:
        inputs = [bool_source.get(x, x) for x in node.input]
        bname = out0 + "_bool"
        nodes.append(helper.make_node("Concat", inputs, [bname],
                                      name=bname, axis=0))
        nodes.append(helper.make_node("Cast", [bname], [out0],
                                      name=out0, to=TensorProto.FLOAT16))
        continue
    nodes.append(node)
m.graph.ClearField("node")
m.graph.node.extend(nodes)

# The two one-hot row constants now participate in bool Concat.
new_init = []
for init in m.graph.initializer:
    if init.name in {"c2", "two_f16"}:
        continue
    if init.name in {"m_0", "m_1"}:
        arr = numpy_helper.to_array(init).astype(bool)
        new_init.append(numpy_helper.from_array(arr, init.name))
    else:
        new_init.append(init)
m.graph.ClearField("initializer")
m.graph.initializer.extend(new_init)

m.graph.value_info.extend([
    helper.make_tensor_value_info("row_factors_bool", TensorProto.BOOL, [9, 30]),
    helper.make_tensor_value_info("col_factors_bool", TensorProto.BOOL, [9, 30]),
])
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
