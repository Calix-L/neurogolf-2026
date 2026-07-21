"""Repair task066 controlled solver by selecting the final valid turn."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task066.onnx"
OUTPUT = Path(__file__).resolve().parent / "task066_controlled_last_valid.onnx"


model = onnx.load(SOURCE)
turn_argmax = next(
    node for node in model.graph.node
    if node.op_type == "ArgMax" and node.output[0] == "m_99_i64_2d"
)
for attribute in turn_argmax.attribute:
    if attribute.name == "select_last_index":
        attribute.i = 0
        break
else:
    turn_argmax.attribute.extend([onnx.helper.make_attribute("select_last_index", 0)])

# The full v94 rule has three candidate classes.  The compact artifact merged
# them into one mask and therefore always chose the first valid coordinate.
# Reconstruct the two higher-priority classes from their endpoint inequalities:
# a turn strictly between c3+1 and c2, or strictly beyond both c3+1 and c2+2.
nodes = list(model.graph.node)
turn_index = next(index for index, node in enumerate(nodes)
                  if node.output and node.output[0] == "m_99_i64_2d")
priority_nodes = [
    onnx.helper.make_node("Add", ["c3_u", "one_u8"], ["c3p1_select"]),
    onnx.helper.make_node("Add", ["c2_u", "two_u8"], ["c2p2_select"]),
    onnx.helper.make_node("Greater", ["cols_i", "c3p1_select"], ["turn_gt_c3"]),
    onnx.helper.make_node("Less", ["cols_i", "c2_u"], ["turn_lt_c2"]),
    onnx.helper.make_node("Greater", ["cols_i", "c2p2_select"], ["turn_gt_c2p2"]),
    onnx.helper.make_node("Or", ["turn_lt_c2", "turn_gt_c2p2"], ["turn_outer"]),
    onnx.helper.make_node("And", ["valid_97", "turn_gt_c3"], ["turn_common"]),
    onnx.helper.make_node("And", ["turn_common", "turn_outer"], ["turn_priority"]),
    onnx.helper.make_node("Cast", ["turn_priority"], ["turn_priority_u8"],
                          to=onnx.TensorProto.UINT8),
    onnx.helper.make_node("ReduceMax", ["turn_priority_u8"], ["turn_priority_any_u8"]),
    onnx.helper.make_node("Equal", ["turn_priority_any_u8", "one_u8"],
                          ["turn_priority_any"]),
    onnx.helper.make_node("Where", ["turn_priority_any", "turn_priority_u8",
                                     "valid_u8_for_argmax"], ["turn_choice_u8"]),
]
nodes[turn_index].input[0] = "turn_choice_u8"
nodes[turn_index:turn_index] = priority_nodes
del model.graph.node[:]
model.graph.node.extend(nodes)

# The public graph also used the entire validity mask as the connecting route
# segment.  When a distractor creates two valid turns this paints both columns.
# Rasterize only the turn actually chosen above.
nodes = list(model.graph.node)
path_concat_index = next(
    index for index, node in enumerate(nodes)
    if node.output and node.output[0] == "path_cols_u"
)
selected_bool = onnx.helper.make_node("Equal", ["cols_i", "m_s"], ["selected_turn_b"])
selected_u8 = onnx.helper.make_node("Cast", ["selected_turn_b"], ["selected_turn_u8"],
                                    to=onnx.TensorProto.UINT8)
nodes[path_concat_index].input[2] = "selected_turn_u8"
nodes[path_concat_index:path_concat_index] = [selected_bool, selected_u8]
del model.graph.node[:]
model.graph.node.extend(nodes)

onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
