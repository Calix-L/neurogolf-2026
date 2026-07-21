"""Use v97-style exact row hashes with the controlled solver's compact output."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task105.onnx"
OUTPUT = Path(__file__).resolve().parent / "task105_controlled_exact_hash.onnx"


model = onnx.load(SOURCE)
old = list(model.graph.node)
tail = [deepcopy(node) for node in old if node.output and node.output[0] in
        {"term_updates", "terms", "output"}]

nodes = [
    helper.make_node("Slice", ["input", "slice_starts", "slice_ends"], ["one_crop"]),
    helper.make_node("ReduceMax", ["one_crop", "axis3"], ["row_visible"], keepdims=1),
    helper.make_node("ReduceMax", ["one_crop", "axis2"], ["col_visible"], keepdims=1),
    helper.make_node("ArgMax", ["row_visible"], ["top_i"], axis=2, keepdims=1),
    helper.make_node("ArgMax", ["row_visible"], ["bot_i"], axis=2, keepdims=1,
                     select_last_index=1),
    helper.make_node("ArgMax", ["col_visible"], ["right_i"], axis=3, keepdims=1,
                     select_last_index=1),
    helper.make_node("MatMul", ["one_crop", "hash_powers"], ["row_hash"]),
    helper.make_node("Gather", ["hash_powers", "right_i"], ["right_bit_g"], axis=0),
    helper.make_node("Squeeze", ["right_bit_g"], ["right_bit"]),
    helper.make_node("Add", ["right_bit", "one"], ["side_bits"]),
    helper.make_node("LessOrEqual", ["row_hash", "one"], ["border_left"]),
    helper.make_node("Equal", ["row_hash", "right_bit"], ["border_right"]),
    helper.make_node("Equal", ["row_hash", "side_bits"], ["border_sides"]),
    helper.make_node("Or", ["border_left", "border_right"], ["border_lr"]),
    helper.make_node("Or", ["border_lr", "border_sides"], ["border"]),
    helper.make_node("Not", ["border"], ["content0"]),
    helper.make_node("Greater", ["row_pos_col", "top_i"], ["after_top"]),
    helper.make_node("Less", ["row_pos_col", "bot_i"], ["before_bot"]),
    helper.make_node("And", ["after_top", "before_bot"], ["inner_rows"]),
    helper.make_node("And", ["content0", "inner_rows"], ["content"]),
    helper.make_node("Cast", ["content"], ["content_u8"], to=TensorProto.UINT8),
    helper.make_node("ReduceMax", ["content_u8"], ["content_any_u8"], keepdims=0),
    helper.make_node("Cast", ["content_any_u8"], ["content_any"], to=TensorProto.BOOL),
    helper.make_node("ArgMax", ["content_u8"], ["content_first"], axis=2, keepdims=1),
    helper.make_node("ArgMax", ["content_u8"], ["content_last"], axis=2, keepdims=1,
                     select_last_index=1),
    helper.make_node("Equal", ["content_first", "content_last"], ["horizontal"]),
    helper.make_node("Gather", ["row_hash", "content_first"], ["selected_hash_g"], axis=2),
    helper.make_node("Squeeze", ["selected_hash_g"], ["selected_hash"]),
    helper.make_node("Mod", ["selected_hash", "right_bit"], ["below_right"], fmod=1),
    helper.make_node("Mod", ["below_right", "two"], ["low_bits"], fmod=1),
    helper.make_node("Sub", ["below_right", "low_bits"], ["interior_bits"]),
    helper.make_node("Equal", ["interior_bits", "interior_powers"], ["vertical_match"]),
    helper.make_node("Cast", ["vertical_match"], ["vertical_match_u8"], to=TensorProto.UINT8),
    helper.make_node("ReduceMax", ["vertical_match_u8"], ["vertical_any_u8"], keepdims=0),
    helper.make_node("Cast", ["vertical_any_u8"], ["vertical_any"], to=TensorProto.BOOL),
    helper.make_node("ArgMax", ["vertical_match_u8"], ["vertical_offset"], axis=3,
                     keepdims=1),
    helper.make_node("Add", ["vertical_offset", "two_i64"], ["vertical_col"]),
    helper.make_node("Not", ["horizontal"], ["not_horizontal"]),
    helper.make_node("And", ["vertical_any", "not_horizontal"], ["draw_vertical0"]),
    helper.make_node("And", ["draw_vertical0", "content_any"], ["draw_vertical"]),
    # Row terms: border rows and an optional horizontal cut score +1, other
    # in-frame rows score 0, and rows outside the frame score -10.
    helper.make_node("GreaterOrEqual", ["row_pos", "top_i"], ["row_ge"]),
    helper.make_node("LessOrEqual", ["row_pos", "bot_i"], ["row_le"]),
    helper.make_node("And", ["row_ge", "row_le"], ["row_span_b"]),
    helper.make_node("Equal", ["row_pos", "top_i"], ["row_top_b"]),
    helper.make_node("Equal", ["row_pos", "bot_i"], ["row_bot_b"]),
    helper.make_node("Or", ["row_top_b", "row_bot_b"], ["row_border_b"]),
    helper.make_node("Equal", ["row_pos", "content_first"], ["row_cut0_b"]),
    helper.make_node("And", ["row_cut0_b", "horizontal"], ["row_cut_b"]),
    helper.make_node("Or", ["row_border_b", "row_cut_b"], ["row_line_b"]),
    helper.make_node("Where", ["row_line_b", "one", "zero"], ["row_inside_score"]),
    helper.make_node("Where", ["row_span_b", "row_inside_score", "neg10"], ["row_score"]),
    # Column terms use the same encoding with the left/right borders and an
    # optional vertical cut.
    helper.make_node("LessOrEqual", ["col_pos", "right_i"], ["col_span_b"]),
    helper.make_node("Equal", ["col_pos", "zero_i64"], ["col_left_b"]),
    helper.make_node("Equal", ["col_pos", "right_i"], ["col_right_b"]),
    helper.make_node("Or", ["col_left_b", "col_right_b"], ["col_border_b"]),
    helper.make_node("Equal", ["col_pos", "vertical_col"], ["col_cut0_b"]),
    helper.make_node("And", ["col_cut0_b", "draw_vertical"], ["col_cut_b"]),
    helper.make_node("Or", ["col_border_b", "col_cut_b"], ["col_line_b"]),
    helper.make_node("Where", ["col_line_b", "one", "neg05"], ["col_inside_score"]),
    helper.make_node("Where", ["col_span_b", "col_inside_score", "neg10"], ["col_score"]),
]
nodes.extend(tail)
del model.graph.node[:]
model.graph.node.extend(nodes)

existing = {item.name: item for item in model.graph.initializer}
keep_names = {name for node in nodes for name in node.input}
kept = [item for name, item in existing.items() if name in keep_names]
new_initializers = [
    numpy_helper.from_array((2.0 ** np.arange(9, dtype=np.float32)).reshape(9, 1),
                            name="hash_powers"),
    numpy_helper.from_array((2.0 ** np.arange(2, 7, dtype=np.float32)).reshape(1, 1, 1, 5),
                            name="interior_powers"),
    numpy_helper.from_array(np.arange(12, dtype=np.int64).reshape(1, 1, 12, 1),
                            name="row_pos_col"),
    numpy_helper.from_array(np.array([3], dtype=np.int64), name="axis3"),
    numpy_helper.from_array(np.array([2], dtype=np.int64), name="axis2"),
    numpy_helper.from_array(np.array(2.0, dtype=np.float32), name="two"),
    numpy_helper.from_array(np.array(2, dtype=np.int64), name="two_i64"),
    numpy_helper.from_array(np.array(0, dtype=np.int64), name="zero_i64"),
]
del model.graph.initializer[:]
model.graph.initializer.extend(kept + new_initializers)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
