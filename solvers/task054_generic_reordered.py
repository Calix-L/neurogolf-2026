#!/usr/bin/env python3
"""Exact task054 renderer with lines painted before the compact star stencil."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v141_generic/task054.onnx"
OUT = Path(__file__).resolve().parent / "task054_generic_reordered.onnx"


def n(op, inputs, out, **attrs):
    return helper.make_node(op, inputs, [out], name=out, **attrs)


def build():
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    # Everything through compact line-domain construction is retained.
    nodes = old[:174]
    # Keep the horizontal ScatterND index, column expansion, reference cleanup,
    # and compact 8-neighbour star coordinates.
    nodes += [old[174]]
    nodes += old[176:182]
    nodes += [old[184]]
    nodes += old[185:191]
    nodes += old[192:196]

    nodes += [
        # Do not paint marker centers as line pixels; retaining their original
        # color avoids a separate full-grid center-restoration scatter.
        n("ScatterElements", ["vs_h_lines", "vs_cols4d", "false4"],
          "h_lines_no_center", axis=3),
        n("ScatterElements", ["vs_v_lines", "vs_rows4d", "false4"],
          "v_lines_no_center", axis=3),
        n("Gather", ["safe_name_320", "safe_name_308"], "base_h_rows", axis=2),
        n("Where", ["h_lines_no_center", "safe_name_167", "base_h_rows"],
          "h_updates"),
        helper.make_node("Flatten", ["h_updates"], ["h_updates_2d"], axis=3),
        helper.make_node("ScatterND", ["safe_name_320", "safe_name_310", "h_updates_2d"],
                         ["with_hlines"], name="with_hlines"),
        # Match the raw scatter indices, including harmless invalid-slot
        # columns; `vs_cols4` replaces the fourth invalid slot with marker 1.
        n("Gather", ["with_hlines", "safe_name_316"], "h_v_cols", axis=3),
        n("Transpose", ["v_lines_no_center"], "v_lines_t", perm=[0, 1, 3, 2]),
        n("Where", ["v_lines_t", "safe_name_167", "h_v_cols"], "v_updates"),
        n("ScatterElements", ["with_hlines", "safe_name_317", "v_updates"],
          "with_lines", axis=3),
        # Fill only diagonal/disabled-axis neighbours.  Enabled cross arms
        # retain the line color already painted above.
        n("Reshape", ["vs_h_enabled4", "shape41b"], "h_enabled41"),
        n("Reshape", ["vs_v_enabled4", "shape41b"], "v_enabled41"),
        n("And", ["h_enabled41", "h_axis_pos"], "h_arm"),
        n("And", ["v_enabled41", "v_axis_pos"], "v_arm"),
        n("Or", ["h_arm", "v_arm"], "line_arm"),
        n("Not", ["line_arm"], "not_line_arm"),
        n("And", ["safe_name_335", "not_line_arm"], "fill_pos"),
        n("GatherND", ["with_lines", "safe_name_329"], "star_old"),
        n("Where", ["fill_pos", "safe_name_331", "star_old"], "star_values"),
        n("ScatterND", ["with_lines", "safe_name_329", "star_values"], "painted"),
        n("Equal", ["painted", "safe_name_1"], "output"),
    ]

    model.graph.initializer.extend([
        numpy_helper.from_array(np.zeros((1, 1, 4, 1), np.bool_), name="false4"),
        numpy_helper.from_array(np.array([4, 1], np.int64), name="shape41b"),
        numpy_helper.from_array(
            np.array([[False, False, False, True, True, False, False, False]]),
            name="h_axis_pos"),
        numpy_helper.from_array(
            np.array([[False, True, False, False, False, False, True, False]]),
            name="v_axis_pos"),
    ])
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {x for node in nodes for x in node.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUT)
    print(OUT)


if __name__ == "__main__":
    main()
