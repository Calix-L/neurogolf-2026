"""Build low-cost and truth-clean task079 count lookup variants."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v220_pool" / "task079.onnx"
HERE = Path(__file__).resolve().parent
EXPANDED = HERE / "task079_lut28.onnx"
ROBUST = HERE / "task079_lut28_area_tiebreak.onnx"


LUT28 = np.zeros(28, dtype=np.int8)
for index in [4, 5, 6, 7, 9]:
    LUT28[index] = 1
for index in [8, 10, 14, 16]:
    LUT28[index] = 2
for index in [12, 15, 18, 21, 24, 27]:
    LUT28[index] = 3


def replace_initializer(graph: onnx.GraphProto, name: str, value: np.ndarray) -> None:
    old = next(item for item in graph.initializer if item.name == name)
    old.CopyFrom(numpy_helper.from_array(value, name))


def vi(name: str, dtype: int, shape: list[int] | None) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, dtype, shape)


def configure_counts(model: onnx.ModelProto) -> None:
    replace_initializer(model.graph, "lut", LUT28)
    chmask = np.ones(10, dtype=np.float32)
    chmask[0] = 0
    replace_initializer(model.graph, "chmask", chmask)


def build_expanded() -> Path:
    model = onnx.load(SOURCE)
    configure_counts(model)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, EXPANDED)
    return EXPANDED


def build_robust() -> Path:
    model = onnx.load(SOURCE)
    configure_counts(model)
    graph = model.graph
    robust_lut = LUT28.copy()
    # The hand-authored fixed set contains one four-copy sprite: 4 pixels x 4
    # copies = 16.  The area check below distinguishes it from generator-side
    # 8 pixels x 2 copies at the same total count.
    robust_lut[16] = 4
    replace_initializer(graph, "lut", robust_lut)
    old_nodes = [deepcopy(node) for node in graph.node]
    assert [node.op_type for node in old_nodes[:5]] == ["Einsum", "Cast", "Gather", "ArgMax", "OneHot"]

    # First classify by the maximum possible copy count for each pixel count.
    # First/last ArgMax expose both ends of a tied maximum without a mask,
    # float Cast, or TopK tensors.  Generator ambiguity creates at most one
    # runner-up tied with the true color.
    prefix = old_nodes[:3] + [
        helper.make_node("ArgMax", ["score"], ["pre_best_color"], axis=0, keepdims=1,
                         select_last_index=0, name="pre_best_color"),
        helper.make_node("ArgMax", ["score"], ["alt_best_color"], axis=0, keepdims=1,
                         select_last_index=1, name="alt_best_color"),
    ]

    # Reuse the compact dynamic Slice locator to recover the selected sprite's
    # true area.  Every sprite has a full 3x3 bounding box, so total/area is its
    # exact number of copies.
    extraction = old_nodes[4:21]
    area_extraction = old_nodes[4:15]
    mapping = {"best_color": "pre_best_color"}
    preliminary = []
    for original in area_extraction:
        node = deepcopy(original)
        for i, name in enumerate(node.input):
            if name in mapping:
                node.input[i] = mapping[name]
        for i, name in enumerate(node.output):
            mapped = "pre_" + name
            mapping[name] = mapped
            node.output[i] = mapped
        preliminary.append(node)
    preliminary.extend([
        helper.make_node("LpPool", ["pre_band"], ["pre_patch_sums"], kernel_shape=[3, 3],
                         strides=[1, 1], p=1, name="pre_patch_sums"),
        helper.make_node("GlobalMaxPool", ["pre_patch_sums"], ["pre_area_4d"],
                         name="pre_area_max"),
        helper.make_node("Reshape", ["pre_area_4d", "one"], ["pre_area_f"],
                         name="pre_area_vector"),
    ])

    # A false preliminary winner is possible only at an ambiguous product
    # (8, 12, or 18).  It then has actual_copies < LUT28[count], while the other
    # tied color is the true maximum-copy sprite.
    decide = [
        helper.make_node("Cast", ["pre_area_f"], ["pre_area"], to=TensorProto.INT32,
                         name="pre_area_int"),
        helper.make_node("Gather", ["cidx", "pre_best_color"], ["pre_count"], axis=0,
                         name="pre_total_pixels"),
        helper.make_node("Gather", ["score", "pre_best_color"], ["pre_possible_copies_i8"], axis=0,
                         name="pre_possible_copies"),
        helper.make_node("Cast", ["pre_possible_copies_i8"], ["pre_possible_copies"],
                         to=TensorProto.INT32, name="pre_possible_copies_int"),
        helper.make_node("Div", ["pre_count", "pre_area"], ["pre_actual_copies"],
                         name="pre_actual_copies"),
        helper.make_node("Equal", ["pre_actual_copies", "pre_possible_copies"],
                         ["pre_matches_possible"], name="pre_matches_possible"),
        helper.make_node("Equal", ["pre_best_color", "alt_best_color"], ["pre_unique_best"],
                         name="pre_unique_best"),
        helper.make_node("Or", ["pre_matches_possible", "pre_unique_best"], ["pre_is_target"],
                         name="pre_is_target"),
        helper.make_node("Where", ["pre_is_target", "pre_best_color", "alt_best_color"],
                         ["best_color"], name="area_tiebreak"),
    ]

    final_extract = [deepcopy(node) for node in extraction]
    render = old_nodes[21:]
    del graph.node[:]
    graph.node.extend(prefix + preliminary + decide + final_extract + render)

    # Keep the source's audited fixed shapes and clone them for the preliminary
    # branch.  This avoids symbolic Slice dimensions in strict scorer checks.
    old_vis = {item.name: deepcopy(item) for item in graph.value_info}
    new_vis = list(old_vis.values())
    pre_best_vi = deepcopy(old_vis["best_color"])
    pre_best_vi.name = "pre_best_color"
    new_vis.append(pre_best_vi)
    alt_best_vi = deepcopy(old_vis["best_color"])
    alt_best_vi.name = "alt_best_color"
    new_vis.append(alt_best_vi)
    for name in [node.output[0] for node in area_extraction]:
        item = deepcopy(old_vis[name])
        item.name = "pre_" + name
        new_vis.append(item)
    new_vis.extend([
        vi("pre_patch_sums", TensorProto.FLOAT, [1, 1, 1, 12]),
        vi("pre_area_4d", TensorProto.FLOAT, [1, 1, 1, 1]),
        vi("pre_area_f", TensorProto.FLOAT, [1]),
        vi("pre_area", TensorProto.INT32, [1]),
        vi("pre_count", TensorProto.INT32, [1]),
        vi("pre_possible_copies_i8", TensorProto.INT8, [1]),
        vi("pre_possible_copies", TensorProto.INT32, [1]),
        vi("pre_actual_copies", TensorProto.INT32, [1]),
        vi("pre_matches_possible", TensorProto.BOOL, [1]),
        vi("pre_unique_best", TensorProto.BOOL, [1]),
        vi("pre_is_target", TensorProto.BOOL, [1]),
    ])
    del graph.value_info[:]
    graph.value_info.extend(new_vis)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, ROBUST)
    return ROBUST


if __name__ == "__main__":
    print(build_expanded())
    print(build_robust())
