"""Hand-crafted ONNX solvers for NeuroGolf tasks.

Each function returns an ONNX model that solves a specific task.
Used to override expensive solutions in the public bundles.

Usage:
    from hand_solvers import build_task179, build_task241
    m = build_task179()
    onnx.save(m, 'task179.onnx')
"""
import math
import onnx
from onnx import helper, TensorProto

_BATCH_SIZE, _CHANNELS, _HEIGHT, _WIDTH = 1, 10, 30, 30
_GRID_SHAPE = [_BATCH_SIZE, _CHANNELS, _HEIGHT, _WIDTH]
_DATA_TYPE = onnx.TensorProto.FLOAT
_IR_VERSION = 10
_OPSET_IMPORTS = [onnx.helper.make_opsetid("", 10)]


def _make_io():
    x = onnx.helper.make_tensor_value_info("input", _DATA_TYPE, _GRID_SHAPE)
    y = onnx.helper.make_tensor_value_info("output", _DATA_TYPE, _GRID_SHAPE)
    return x, y


def build_task179():
    """task179: Transpose the grid (swap H and W axes).
    ONNX: Transpose[perm=[0,1,3,2]] swaps last two dims.
    """
    x, y = _make_io()
    node = onnx.helper.make_node("Transpose", ["input"], ["output"], perm=[0, 1, 3, 2])
    graph = onnx.helper.make_graph([node], "g", [x], [y])
    return onnx.helper.make_model(graph, ir_version=_IR_VERSION, opset_imports=_OPSET_IMPORTS)


def build_task241():
    """task241: same as task179 — Transpose[0,1,3,2]."""
    return build_task179()


def build_task002():
    """task002: fill diagonal 3s with 4.
    For each cell (r,c): output = 4 if (input[r-1,c-1]==3 AND input[r+1,c+1]==3)
                                       OR (input[r-1,c+1]==3 AND input[r+1,c-1]==3).
    Otherwise output = input.

    Plan:
      - Slice input to get channel 3 (color 3): [1, 1, 30, 30]
      - Conv NW-SE kernel [[1,0,0],[0,0,0],[0,0,1]] pad=1: counts opposite NW-SE corners
      - Conv NE-SW kernel [[0,0,1],[0,0,0],[1,0,0]] pad=1: counts opposite NE-SW corners
      - Equal to 2 for each: bool [1,1,30,30]
      - Or them: bool [1,1,30,30]
      - Cast to float: [1,1,30,30] (this is the new color 4 channel)
      - Slice input into colors [0-3] and [5-9]
      - Concat [colors 0-3] + [new color 4] + [colors 5-9] along channel axis
    """
    x, y = _make_io()
    inits = []
    nodes = []

    # Slice input channel 3 -> shape [1, 1, 30, 30]
    # Use Split with axis=1, split=[3,1,6] -> [colors 0-2], [color 3], [colors 4-9]
    # Then Slice color 3 from the [3,1,6] split? Easier: just Split into [0-3, 4, 5-9] won't give us color 3 alone.
    # Use Split with axis=1, split=[3, 1, 1, 5] -> [0-2], [3], [4], [5-9]
    # Then we need color 3 (second split output) and want to keep [0-2] and [4] too.
    # Actually simpler: Split into [0-3, 4, 5-9] = [4, 1, 5]
    # Then Split [0-3] into [0-2, 3] = [3, 1]
    # Now we have colors [0-2], [3], [4], [5-9]

    # Actually simplest: just Split into [0-3, 4, 5-9] (3 outputs), then operate on the middle (color 4)
    # Wait, we need color 3 to compute new color 4. So:
    # Split axis=1, split=[3, 1, 1, 5] -> colors [0-2], [3], [4], [5-9] (4 outputs)
    # We use [3] to compute new_color_4, then concat [0-2] + [3] + [new_color_4] + [5-9]
    # Wait that's 3 + 1 + 1 + 5 = 10 channels but we want to REPLACE [4] with new_color_4.
    # So: concat [0-2] + [3] + [new_color_4] + [5-9] = [3+1+1+5] = 10. But the original [4] is dropped.
    # That works! Because output's color 4 = new_color_4, others = input.

    # Step 1: Split input
    split_node = onnx.helper.make_node(
        "Split",
        ["input"],
        ["colors_0_2", "color_3", "color_4_orig", "colors_5_9"],
        axis=1,
        split=[3, 1, 1, 5],
    )
    nodes.append(split_node)

    # Step 2: Conv on color_3 with H-pair kernel (W+E neighbors)
    # Kernel: [[0,0,0],[1,0,1],[0,0,0]] -> counts W and E neighbors of color 3
    h_w = [0, 0, 0, 1, 0, 1, 0, 0, 0]
    w1 = onnx.helper.make_tensor("w_h", _DATA_TYPE, [1, 1, 3, 3], h_w)
    inits.append(w1)
    conv1 = onnx.helper.make_node(
        "Conv", ["color_3", "w_h"], ["conv_h"],
        kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1],
    )
    nodes.append(conv1)

    # Step 3: Conv on color_3 with V-pair kernel (N+S neighbors)
    v_w = [0, 1, 0, 0, 0, 0, 0, 1, 0]
    w2 = onnx.helper.make_tensor("w_v", _DATA_TYPE, [1, 1, 3, 3], v_w)
    inits.append(w2)
    conv2 = onnx.helper.make_node(
        "Conv", ["color_3", "w_v"], ["conv_v"],
        kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1],
    )
    nodes.append(conv2)

    # Step 4: Greater than 1.5 (both corners present, conv output = 2)
    const_thresh = onnx.helper.make_tensor("const_thresh", _DATA_TYPE, [1], [1.5])
    inits.append(const_thresh)
    eq1 = onnx.helper.make_node("Greater", ["conv_h", "const_thresh"], ["eq_h"])
    nodes.append(eq1)
    eq2 = onnx.helper.make_node("Greater", ["conv_v", "const_thresh"], ["eq_v"])
    nodes.append(eq2)

    # Step 5: Or the conditions
    or_node = onnx.helper.make_node("Or", ["eq_h", "eq_v"], ["is_color_4"])
    nodes.append(or_node)

    # Step 6: Cast to float
    cast = onnx.helper.make_node("Cast", ["is_color_4"], ["new_color_4"], to=TensorProto.FLOAT)
    nodes.append(cast)

    # Step 7: Compute mask = 1 - new_color_4 (broadcasts to [1,1,30,30])
    const_one = onnx.helper.make_tensor("const_one", _DATA_TYPE, [1], [1.0])
    inits.append(const_one)
    sub_mask = onnx.helper.make_node("Sub", ["const_one", "new_color_4"], ["mask_not_4"])
    nodes.append(sub_mask)

    # Step 8: Mask other channels (clear where new_color_4 is set, to keep one-hot)
    # colors_0_2 * mask, color_3 * mask, colors_5_9 * mask
    mul1 = onnx.helper.make_node("Mul", ["colors_0_2", "mask_not_4"], ["colors_0_2_masked"])
    nodes.append(mul1)
    mul2 = onnx.helper.make_node("Mul", ["color_3", "mask_not_4"], ["color_3_masked"])
    nodes.append(mul2)
    mul3 = onnx.helper.make_node("Mul", ["colors_5_9", "mask_not_4"], ["colors_5_9_masked"])
    nodes.append(mul3)

    # Step 9: Concat [colors_0_2_masked, color_3_masked, new_color_4, colors_5_9_masked]
    concat = onnx.helper.make_node(
        "Concat",
        ["colors_0_2_masked", "color_3_masked", "new_color_4", "colors_5_9_masked"],
        ["output"],
        axis=1,
    )
    nodes.append(concat)

    graph = onnx.helper.make_graph(nodes, "task002", [x], [y], inits)
    return onnx.helper.make_model(graph, ir_version=_IR_VERSION, opset_imports=_OPSET_IMPORTS)


SOLVERS = {
    179: build_task179,
    241: build_task241,
    2: build_task002,
}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from score import score_task
    for tid, fn in SOLVERS.items():
        m = fn()
        raw = m.SerializeToString()
        r = score_task(tid, raw, verify_on_data=True)
        print(f"task{tid:03d}: {r}")
