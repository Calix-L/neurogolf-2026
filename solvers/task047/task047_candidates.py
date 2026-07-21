#!/usr/bin/env python3
"""Fast task047 coordinate/OneHot renderers."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent


def arr(name, x, dtype=None):
    return numpy_helper.from_array(np.asarray(x, dtype=dtype), name)


def relation_dense(dtype):
    # States: 0=ordinary in-grid row/column, 1=cyan, 2=orange.
    t = np.zeros((10, 3, 3), dtype=dtype)
    colors = np.array([[0, 8, 7], [8, 8, 2], [7, 2, 7]])
    for r in range(3):
        for c in range(3):
            t[colors[r, c], r, c] = 1
    return t


def build(name, state_dtype, factorized=False, unsigned_pattern=False):
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", state_dtype, [1, 10, 30, 30])
    np_state = onnx.helper.tensor_dtype_to_np_dtype(state_dtype)
    inits = [
        arr("channel_select", [[0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                               [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]], np.float32),
        arr("coord", np.arange(30), np.float32),
        arr("depth", np.array(30), np.int64),
        arr("hot_values", [0, 1], np_state),
        arr("active", np.array([1] * 9 + [0] * 21, np_state).reshape(1, 1, 30)),
    ]
    nodes = [
        helper.make_node("Einsum", ["input", "channel_select", "coord"], ["rows_f"],
                         equation="ncrs,kc,r->nk"),
        helper.make_node("Einsum", ["input", "channel_select", "coord"], ["cols_f"],
                         equation="ncrs,kc,s->nk"),
        helper.make_node("Cast", ["rows_f"], ["rows"], to=TensorProto.INT32),
        helper.make_node("Cast", ["cols_f"], ["cols"], to=TensorProto.INT32),
        helper.make_node("OneHot", ["rows", "depth", "hot_values"], ["row_hot"], axis=-1),
        helper.make_node("OneHot", ["cols", "depth", "hot_values"], ["col_hot"], axis=-1),
        helper.make_node("Concat", ["active", "row_hot"], ["row_state"], axis=1),
        helper.make_node("Concat", ["active", "col_hot"], ["col_state"], axis=1),
    ]
    if factorized:
        chsel = np.zeros((10, 4), dtype=np_state)
        chsel[8, 0] = chsel[7, 1] = chsel[2, 2] = chsel[0, 3] = 1
        pattern = np.array([
            [[0, 1, 0], [1, 0, -1], [0, -1, 0]],
            [[0, 0, 1], [0, 0, -1], [1, -1, 0]],
            [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
            [[1, -1, -1], [-1, 0, 1], [-1, 1, 0]],
        ], dtype=np.int16)
        if unsigned_pattern:
            pattern = np.mod(pattern, 256).astype(np.uint8)
        else:
            pattern = pattern.astype(np_state)
        inits.extend([arr("chsel", chsel), arr("pattern", pattern)])
        nodes.append(helper.make_node("Einsum", ["row_state", "col_state", "chsel", "pattern"],
                                      ["output"], equation="nkr,nlc,xe,ekl->nxrc"))
    else:
        inits.append(arr("relation", relation_dense(np_state)))
        nodes.append(helper.make_node("Einsum", ["row_state", "col_state", "relation"],
                                      ["output"], equation="nkr,nlc,xkl->nxrc"))
    g = helper.make_graph(nodes, name, [x], [y], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 10
    onnx.checker.check_model(m, full_check=True)
    path = HERE / f"{name}.onnx"
    onnx.save(m, path)
    print(path)


def build_scatter(name, state_dtype, unsigned_pattern=False):
    """Build the three row/column states directly with two ScatterND nodes."""
    np_state = onnx.helper.tensor_dtype_to_np_dtype(state_dtype)
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", state_dtype, [1, 10, 30, 30])
    base = np.zeros((1, 3, 30), np_state)
    base[0, 0, :9] = 1
    chsel = np.zeros((10, 4), np_state)
    chsel[8, 0] = chsel[7, 1] = chsel[2, 2] = chsel[0, 3] = 1
    pattern = np.array([
        [[0, 1, 0], [1, 0, -1], [0, -1, 0]],
        [[0, 0, 1], [0, 0, -1], [1, -1, 0]],
        [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
        [[1, -1, -1], [-1, 0, 1], [-1, 1, 0]],
    ], dtype=np.int16)
    if unsigned_pattern:
        pattern = np.mod(pattern, 256).astype(np.uint8)
    else:
        pattern = pattern.astype(np_state)
    inits = [
        arr("channel_select", [[0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                               [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]], np.float32),
        arr("coord", np.arange(30), np.float32),
        arr("unit", [1], np.float32),
        arr("base", base),
        arr("prefix", [[0, 1], [0, 2]], np.int64),
        arr("updates", [1, 1], np_state),
        arr("chsel", chsel),
        arr("pattern", pattern),
    ]
    nodes = [
        helper.make_node("Einsum", ["input", "channel_select", "coord", "unit"],
                         ["rows_f"], equation="ncrs,kc,r,z->kz"),
        helper.make_node("Einsum", ["input", "channel_select", "coord", "unit"],
                         ["cols_f"], equation="ncrs,kc,s,z->kz"),
        helper.make_node("Cast", ["rows_f"], ["rows"], to=TensorProto.INT64),
        helper.make_node("Cast", ["cols_f"], ["cols"], to=TensorProto.INT64),
        helper.make_node("Concat", ["prefix", "rows"], ["row_indices"], axis=1),
        helper.make_node("Concat", ["prefix", "cols"], ["col_indices"], axis=1),
        helper.make_node("ScatterND", ["base", "row_indices", "updates"], ["row_state"]),
        helper.make_node("ScatterND", ["base", "col_indices", "updates"], ["col_state"]),
        helper.make_node("Einsum", ["row_state", "col_state", "chsel", "pattern"],
                         ["output"], equation="nkr,nlc,xe,ekl->nxrc"),
    ]
    g = helper.make_graph(nodes, name, [x], [y], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 10
    onnx.checker.check_model(m, full_check=True)
    path = HERE / f"{name}.onnx"
    onnx.save(m, path)
    print(path)


def build_scatter_bitcode(name, sparse_bases=False):
    """Extract four coordinates, scatter proven row/column bit codes, render."""
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])
    row_base = np.zeros((1, 1, 30, 1), np.uint8)
    col_base = np.zeros((1, 1, 1, 30), np.uint8)
    row_base[:, :, :9, :] = 21
    col_base[:, :, :, :9] = 11
    inits = [
        arr("channel_select", [[0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                               [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]], np.float32),
        arr("coord", np.arange(30), np.float32),
        arr("unit", [1], np.float32),
        arr("row_updates", np.asarray([88, 38], np.uint8).reshape(1, 1, 2, 1)),
        arr("col_updates", np.asarray([56, 70], np.uint8).reshape(1, 1, 1, 2)),
        arr("channel_mask", np.asarray([1, 0, 96, 0, 0, 0, 0, 6, 24, 0],
                                        np.uint8).reshape(1, 10, 1, 1)),
    ]
    sparse_inits = []
    if sparse_bases:
        sparse_inits = [
            helper.make_sparse_tensor(
                arr("row_base", [21] * 9, np.uint8),
                arr("row_base_indices", np.arange(9), np.int64),
                [1, 1, 30, 1]),
            helper.make_sparse_tensor(
                arr("col_base", [11] * 9, np.uint8),
                arr("col_base_indices", np.arange(9), np.int64),
                [1, 1, 1, 30]),
        ]
    else:
        inits.extend([arr("row_base", row_base), arr("col_base", col_base)])
    nodes = [
        helper.make_node("Einsum", ["input", "channel_select", "coord", "unit", "unit"],
                         ["rows_f"], equation="ncrs,kc,r,q,z->nqkz"),
        helper.make_node("Einsum", ["input", "channel_select", "coord", "unit", "unit"],
                         ["cols_f"], equation="ncrs,kc,s,q,z->nqzk"),
        helper.make_node("Cast", ["rows_f"], ["rows"], to=TensorProto.INT64),
        helper.make_node("Cast", ["cols_f"], ["cols"], to=TensorProto.INT64),
        helper.make_node("ScatterElements", ["row_base", "rows", "row_updates"],
                         ["row_bits"], axis=2),
        helper.make_node("ScatterElements", ["col_base", "cols", "col_updates"],
                         ["col_codes"], axis=3),
        helper.make_node("BitwiseAnd", ["col_codes", "channel_mask"], ["col_bits"]),
        helper.make_node("BitwiseAnd", ["row_bits", "col_bits"], ["output"]),
    ]
    g = helper.make_graph(nodes, name, [x], [y], inits,
                          sparse_initializer=sparse_inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 10
    onnx.checker.check_model(m, full_check=True)
    path = HERE / f"{name}.onnx"
    onnx.save(m, path)
    print(path)


def main():
    HERE.mkdir(exist_ok=True)
    build("task047_coord_dense_u8", TensorProto.UINT8, factorized=False)
    build("task047_coord_factor_i8", TensorProto.INT8, factorized=True)
    build("task047_coord_factor_u8mod", TensorProto.UINT8, factorized=True,
          unsigned_pattern=True)
    build_scatter("task047_scatter_factor_i8", TensorProto.INT8)
    build_scatter("task047_scatter_factor_u8mod", TensorProto.UINT8,
                  unsigned_pattern=True)
    build_scatter_bitcode("task047_scatter_bitcode")
    # Sparse tensor initializers cannot feed ScatterElements under ONNX's
    # strict shape inference, so the dense-base candidate is the portable one.


if __name__ == "__main__":
    main()
