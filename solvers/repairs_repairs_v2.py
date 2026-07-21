#!/usr/bin/env python3
"""Build isolated repairs for fragile zealous9230 7300+ candidates.

This script deliberately writes only below solvers_agent_repairs/.  The models
keep the competition's fixed [1, 10, 30, 30] interface and use no custom ops.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+"


def init(name, value, dtype=None):
    arr = np.asarray(value, dtype=dtype)
    return numpy_helper.from_array(arr, name)


def value(name, dtype, shape):
    return helper.make_tensor_value_info(name, dtype, shape)


def node(op, inputs, outputs, **attrs):
    return helper.make_node(op, inputs, outputs, **attrs)


def save(nodes, inits, path, output_dtype, opset=13):
    graph = helper.make_graph(
        nodes,
        path.stem,
        [value("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [value("output", output_dtype, [1, 10, 30, 30])],
        initializer=inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def build_188():
    """Crop the duplicated half, with an exact test for vertical duplication."""
    ns = [
        node("Einsum", ["input", "edge0"], ["height"], equation="ncrs,s->n"),
        node("Einsum", ["input", "edge0"], ["width"], equation="ncrs,r->n"),
    ]
    ins = [
        init("edge0", [1.0] + [0.0] * 29, np.float32),
        init("row_index", np.arange(30).reshape(1, 1, 30, 1), np.float32),
        init("col_index", np.arange(30).reshape(1, 1, 1, 30), np.float32),
        init("two", [2.0], np.float32),
    ]
    vertical_flags = []
    for d in (2, 3, 4):
        names = (f"start0_{d}", f"start1_{d}", f"end0_{d}", f"end1_{d}")
        ins.extend([
            init(names[0], [0], np.int64), init(names[1], [d], np.int64),
            init(names[2], [d], np.int64), init(names[3], [2 * d], np.int64),
        ])
        ns.extend([
            node("Slice", ["input", names[0], names[2], "axis2"], [f"top_{d}"]),
            node("Slice", ["input", names[1], names[3], "axis2"], [f"bottom_{d}"]),
            node("Mul", [f"top_{d}", f"bottom_{d}"], [f"match_cells_{d}"]),
            node("ReduceSum", [f"match_cells_{d}"], [f"match_count_{d}"],
                 axes=[1, 2, 3], keepdims=0),
            node("Mul", ["width", f"df_{d}"], [f"expected_{d}"]),
            node("Equal", [f"match_count_{d}", f"expected_{d}"], [f"match_{d}"]),
            node("Equal", ["height", f"twodf_{d}"], [f"height_is_{d}"]),
            node("And", [f"match_{d}", f"height_is_{d}"], [f"vertical_{d}"]),
        ])
        ins.extend([
            init(f"df_{d}", [float(d)], np.float32),
            init(f"twodf_{d}", [float(2 * d)], np.float32),
        ])
        vertical_flags.append(f"vertical_{d}")
    ns.extend([
        node("Or", vertical_flags[:2], ["vertical23"]),
        node("Or", ["vertical23", vertical_flags[2]], ["vertical"]),
        node("Div", ["height", "two"], ["half_height"]),
        node("Div", ["width", "two"], ["half_width"]),
        node("Where", ["vertical", "half_height", "height"], ["out_height"]),
        node("Where", ["vertical", "width", "half_width"], ["out_width"]),
        node("Less", ["row_index", "out_height"], ["row_keep"]),
        node("Less", ["col_index", "out_width"], ["col_keep"]),
        node("Cast", ["row_keep"], ["row_keep_f"], to=TensorProto.FLOAT),
        node("Cast", ["col_keep"], ["col_keep_f"], to=TensorProto.FLOAT),
        node("Einsum", ["input", "row_keep_f", "col_keep_f"], ["output"],
             equation="ncrs,nars,nars->ncrs"),
    ])
    ins.append(init("axis2", [2], np.int64))
    save(ns, ins, OUT / "task188_exact_vertical.onnx", TensorProto.FLOAT, opset=12)


def build_161():
    """Find the laser color from opposite-boundary pairs, not color counts."""
    ns = [
        node("Einsum", ["input", "edge0"], ["height"], equation="ncrs,s->n"),
        node("Einsum", ["input", "edge0"], ["width"], equation="ncrs,r->n"),
        node("Sub", ["height", "one"], ["last_r"]),
        node("Sub", ["width", "one"], ["last_c"]),
        node("Equal", ["indices", "last_r"], ["last_r_b"]),
        node("Equal", ["indices", "last_c"], ["last_c_b"]),
        node("Cast", ["last_r_b"], ["last_r_f"], to=TensorProto.FLOAT),
        node("Cast", ["last_c_b"], ["last_c_f"], to=TensorProto.FLOAT),
        node("Einsum", ["input", "edge0"], ["left"], equation="ncrs,s->ncr"),
        node("Einsum", ["input", "last_c_f"], ["right"], equation="ncrs,ns->ncr"),
        node("Einsum", ["input", "edge0"], ["top"], equation="ncrs,r->ncs"),
        node("Einsum", ["input", "last_r_f"], ["bottom"], equation="ncrs,nr->ncs"),
        node("Mul", ["left", "right"], ["row_pairs"]),
        node("Mul", ["top", "bottom"], ["col_pairs"]),
        node("ReduceSum", ["row_pairs"], ["row_pair_count"], axes=[2], keepdims=0),
        node("ReduceSum", ["col_pairs"], ["col_pair_count"], axes=[2], keepdims=0),
        node("Add", ["row_pair_count", "col_pair_count"], ["pair_count"]),
        node("Mul", ["pair_count", "nonbackground10"], ["pair_count_nonbg"]),
        node("ArgMax", ["pair_count_nonbg"], ["best_color"], axis=1, keepdims=1),
        node("Equal", ["levels", "best_color"], ["color_oh"]),
        node("Cast", ["color_oh"], ["color_oh_f"], to=TensorProto.FLOAT),
        node("Einsum", ["input", "color_oh_f", "edge0"], ["row_flag_f"],
             equation="ncrs,nc,s->nr"),
        node("Einsum", ["input", "color_oh_f", "edge0"], ["col_flag_f"],
             equation="ncrs,nc,r->ns"),
        node("Greater", ["row_flag_f", "zero"], ["row_flag"]),
        node("Greater", ["col_flag_f", "zero"], ["col_flag"]),
        node("Unsqueeze", ["row_flag"], ["row4"], axes=[1, 3]),
        node("Unsqueeze", ["col_flag"], ["col4"], axes=[1, 2]),
        node("Or", ["row4", "col4"], ["line"]),
        node("ReduceSum", ["input"], ["grid_sum"], axes=[1], keepdims=1),
        node("Greater", ["grid_sum", "zero"], ["grid"]),
        node("And", ["line", "grid"], ["line_in"]),
        node("Unsqueeze", ["color_oh"], ["color_oh4"], axes=[2, 3]),
        node("And", ["line_in", "color_oh4"], ["colored_line"]),
        node("Not", ["line_in"], ["not_line"]),
        node("And", ["not_line", "grid"], ["background"]),
        node("And", ["background", "background_oh"], ["background_ch"]),
        node("Or", ["colored_line", "background_ch"], ["output"]),
    ]
    ins = [
        init("edge0", [1.0] + [0.0] * 29, np.float32),
        init("indices", np.arange(30).reshape(1, 30), np.float32),
        init("one", [1.0], np.float32), init("zero", [0.0], np.float32),
        init("levels", np.arange(10).reshape(1, 10), np.int64),
        init("nonbackground10", np.array([[0.0] + [1.0] * 9]), np.float32),
        init("background_oh", np.array([True] + [False] * 9).reshape(1, 10, 1, 1)),
    ]
    save(ns, ins, OUT / "task161_boundary_pairs.onnx", TensorProto.BOOL, opset=12)


def build_079():
    """Replace the ambiguous color-count LUT with exact 3x3 bbox counts."""
    model = onnx.load(SOURCE / "task079.onnx")
    old_nodes = list(model.graph.node)
    # Keep the proven extraction path from OneHot onward (old node index 4).
    prefix = [
        node("MaxPool", ["input"], ["hpool"], kernel_shape=[1, 3], strides=[1, 1]),
        node("MaxPool", ["input"], ["vpool"], kernel_shape=[3, 1], strides=[1, 1]),
        node("Slice", ["hpool", "s00", "s12", "axes23"], ["top_edge"]),
        node("Slice", ["hpool", "s20", "s14", "axes23"], ["bottom_edge"]),
        node("Slice", ["vpool", "s00", "s12", "axes23"], ["left_edge"]),
        node("Slice", ["vpool", "s02", "s1214", "axes23"], ["right_edge"]),
        node("Min", ["top_edge", "bottom_edge", "left_edge", "right_edge"],
             ["anchors"]),
        node("Mul", ["anchors", "nonbackground4"], ["anchors_nonbg"]),
        node("ReduceSum", ["anchors_nonbg", "axes23"], ["copy_count"], keepdims=0),
        node("ArgMax", ["copy_count"], ["best_color"], axis=1, keepdims=0),
    ]
    del model.graph.node[:]
    model.graph.node.extend(prefix + old_nodes[4:])
    # Drop initializers used only by the removed color-count/LUT route.
    remove = {"chmask", "lut"}
    kept = [x for x in model.graph.initializer if x.name not in remove]
    kept.extend([
        init("s00", [0, 0], np.int64), init("s12", [12, 12], np.int64),
        init("s20", [2, 0], np.int64), init("s14", [14, 12], np.int64),
        init("s02", [0, 2], np.int64), init("s1214", [12, 14], np.int64),
        init("axes23", [2, 3], np.int64),
        init("nonbackground4", np.array([0.0] + [1.0] * 9).reshape(1, 10, 1, 1), np.float32),
    ])
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    # The source stores stale inferred shapes for its removed LUT prefix.
    del model.graph.value_info[:]
    model.graph.name = "task079_exact_bbox_count"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / "task079_exact_bbox_count.onnx")


def build_161_compact():
    """Patch the 275-cost source using exact opposite-boundary pair scores."""
    model = onnx.load(SOURCE / "task161.onnx")
    old = list(model.graph.node)
    # The original nodes 0/1 create a fragile color mask by looking only at a
    # total count.  Preserve its very compact routing graph from Concat onward.
    prefix = [
        node("Einsum", ["input", "edge0c"], ["h"], equation="ncrs,s->n"),
        node("Einsum", ["input", "edge0c"], ["w_actual"], equation="ncrs,r->n"),
        node("Sub", ["h", "onec"], ["last_r"]),
        node("Sub", ["w_actual", "onec"], ["last_c"]),
        node("Equal", ["idx30", "last_r"], ["last_r_b"]),
        node("Equal", ["idx30", "last_c"], ["last_c_b"]),
        node("Cast", ["last_r_b"], ["last_r_f"], to=TensorProto.FLOAT),
        node("Cast", ["last_c_b"], ["last_c_f"], to=TensorProto.FLOAT),
        node("Einsum", ["input", "input", "edge0c", "last_c_f"], ["rp"],
             equation="ncrs,ncrz,s,nz->nc"),
        node("Einsum", ["input", "input", "edge0c", "last_r_f"], ["cp"],
             equation="ncrs,nczs,r,nz->nc"),
        node("Add", ["rp", "cp"], ["pair_score"]),
        node("Einsum", ["input"], ["color_total"], equation="ncrs->nc"),
        node("Equal", ["pair_score", "twoc"], ["has_two_pairs"]),
        node("Equal", ["color_total", "fourc"], ["has_four_cells"]),
        node("And", ["has_two_pairs", "has_four_cells"], ["is_laser"]),
        node("Cast", ["is_laser"], ["laser_score"], to=TensorProto.FLOAT),
        node("ArgMax", ["laser_score"], ["best"], axis=1, keepdims=1),
        node("Equal", ["levels10c", "best"], ["selC"]),
    ]
    del model.graph.node[:]
    model.graph.node.extend(prefix + old[2:])
    model.graph.initializer.extend([
        init("edge0c", [1.0] + [0.0] * 29, np.float32),
        init("idx30", np.arange(30).reshape(1, 30), np.float32),
        init("onec", [1.0], np.float32),
        init("twoc", [2.0], np.float32), init("fourc", [4.0], np.float32),
        init("levels10c", np.arange(10).reshape(1, 10), np.int64),
    ])
    # `w` belonged exclusively to the removed fragile count prefix.
    kept = [x for x in model.graph.initializer if x.name != "w"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model.graph.name = "task161_compact_boundary_pairs"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / "task161_compact_boundary_pairs.onnx")


def build_188_compact():
    """Patch only the square-orientation heuristic using two integer hashes."""
    model = onnx.load(SOURCE / "task188.onnx")
    old = list(model.graph.node)
    # Keep size recovery (0..4), discard the approximate vertical-match nodes
    # (5..7), and feed a collision-resistant exact-repeat hash to old node 8.
    rng = np.random.default_rng(188161)
    color_a = rng.integers(-31, 32, 10).astype(np.float32)
    col_a = rng.integers(-97, 98, 30).astype(np.float32)
    col_b = rng.integers(-97, 98, 30).astype(np.float32)
    patch = []
    flags = []
    for d in (2, 3, 4):
        patch.extend([
            node("Einsum", ["input", "hash_ca", f"rda_{d}", "hash_wa"],
                 [f"ha_{d}"], equation="ncrs,c,r,s->n"),
            node("Einsum", ["input", "hash_ca", f"rdb_{d}", "hash_wb"],
                 [f"hb_{d}"], equation="ncrs,c,r,s->n"),
            node("Abs", [f"ha_{d}"], [f"aha_{d}"]),
            node("Abs", [f"hb_{d}"], [f"ahb_{d}"]),
            node("Less", [f"aha_{d}", "hash_tol"], [f"za_{d}"]),
            node("Less", [f"ahb_{d}", "hash_tol"], [f"zb_{d}"]),
            node("And", [f"za_{d}", f"zb_{d}"], [f"zh_{d}"]),
        ])
        flags.append(f"zh_{d}")
    patch.extend([
        node("Or", flags[:2], ["vf23"]),
        node("Or", ["vf23", flags[2]], ["vertical_hash"]),
        node("Not", ["vertical_hash"], ["horizontal_hash"]),
        node("And", ["is_square", "horizontal_hash"], ["square_h"]),
    ])
    del model.graph.node[:]
    model.graph.node.extend(old[:5] + patch + old[8:])
    model.graph.initializer.extend([
        init("hash_ca", color_a),
        init("hash_wa", col_a), init("hash_wb", col_b),
        init("hash_tol", [0.25], np.float32),
    ])
    for d in (2, 3, 4):
        rda = np.zeros(30, np.float32)
        rdb = np.zeros(30, np.float32)
        wa = rng.integers(1, 32, d).astype(np.float32)
        wb = rng.integers(1, 32, d).astype(np.float32)
        rda[:d], rda[d:2 * d] = wa, -wa
        rdb[:d], rdb[d:2 * d] = wb, -wb
        model.graph.initializer.extend([init(f"rda_{d}", rda), init(f"rdb_{d}", rdb)])
    del model.graph.value_info[:]
    model.graph.name = "task188_compact_exact_hash"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / "task188_compact_exact_hash.onnx")


if __name__ == "__main__":
    build_188()
    build_161()
    build_079()
    build_161_compact()
    build_188_compact()
    print("built task079/task161/task188 repairs")
