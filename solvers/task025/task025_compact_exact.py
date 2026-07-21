#!/usr/bin/env python3
"""Exact compact rewrite of the generic task025 line/pixel solver."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v143_onnxscript/task025.onnx"
OUT = Path(__file__).resolve().parent / "task025_compact_exact.onnx"


def n(op, inputs, out, **attrs):
    return helper.make_node(op, inputs, [out], name=out, **attrs)


def build():
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    nodes = []
    for node in old:
        outputs = set(node.output)
        if outputs & {"v_pos_f", "h_pos_f", "line_pos_f", "v_any", "h_any", "v_cond"}:
            if "v_pos_f" in outputs:
                nodes.extend([
                    n("Cast", ["v_pos_b"], "v_pos_u8", to=TensorProto.UINT8),
                    n("Cast", ["h_pos_b"], "h_pos_u8", to=TensorProto.UINT8),
                    n("Or", ["v_pos_b", "h_pos_b"], "line_pos_b"),
                    n("Cast", ["line_pos_b"], "line_pos_f", to=TensorProto.FLOAT16),
                    n("ReduceMax", ["v_pos_u8"], "v_any_u8", axes=[1], keepdims=1),
                    n("ReduceMax", ["h_pos_u8"], "h_any_u8", axes=[1], keepdims=1),
                    n("Cast", ["v_any_u8"], "v_any", to=TensorProto.FLOAT16),
                    n("Cast", ["h_any_u8"], "h_any", to=TensorProto.FLOAT16),
                    n("Greater", ["v_any_u8", "zero_u8"], "v_cond"),
                ])
            continue
        if outputs & {"top_f16", "top_f16_u", "side_delta_f16", "signed_mask"}:
            if "top_f16" in outputs:
                nodes.extend([
                    n("Cast", ["top_indices_3d"], "top_f32", to=TensorProto.FLOAT),
                    n("Unsqueeze", ["top_f32"], "top_f32_u", axes=[2]),
                    n("Sub", ["idx30_f32", "top_f32_u"], "signed_mask"),
                ])
            continue

        if outputs & {"idx_left", "idx_right", "adj_left", "adj_right", "signedadj"}:
            if "idx_left" in outputs:
                nodes.append(n("Conv", ["line16", "adj_kernel"], "signedadj",
                               kernel_shape=[3], pads=[1, 1], group=4))
            continue

        if outputs & {"line_color_counts", "line_color16", "bg_neg", "map_terms"}:
            if "line_color_counts" in outputs:
                nodes.extend([
                    n("Cast", ["v_line_color_counts"], "v_line_color16",
                      to=TensorProto.FLOAT16),
                    n("Cast", ["h_line_color_counts"], "h_line_color16",
                      to=TensorProto.FLOAT16),
                    n("Mul", ["top_values_3d", "map_bg_neg"], "bg_neg"),
                    helper.make_node("Sum", ["v_line_color16", "h_line_color16", "bg_neg"],
                                     ["map_terms"], name="map_terms"),
                ])
            continue
        nodes.append(node)

    model.graph.initializer.extend([
        numpy_helper.from_array(np.arange(30, dtype=np.float32).reshape(1, 1, 30),
                                name="idx30_f32"),
        numpy_helper.from_array(np.array(0, np.uint8), name="zero_u8"),
        numpy_helper.from_array(
            np.tile(np.array([1, 0, -1], np.float16), (4, 1)).reshape(4, 1, 3),
            name="adj_kernel"),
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
