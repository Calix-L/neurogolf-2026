"""Replace Einsum with MatMul where it's structurally equivalent.

This module provides helpers to analyze and rewrite Einsum nodes.

Key insight: in neurogolf scoring, fast_cost is the size of all intermediate
tensors + initializer bytes. Einsum is *already* the most compact form of
Mul+ReduceSum (no explicit broadcasted intermediate). Replacing Einsum with
Reshape+MatMul+Reshape therefore usually *increases* fast_cost because the
explicit intermediate tensors are larger than Einsum's output.

However, the task asks us to attempt the substitution and report changes.
We also check for cases where the weight is ones (true ReduceSum equivalent).
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from opt_common import (
    load_and_infer, build_type_map, build_shape_map, find_node_by_output,
    find_consumers, topological_sort, fast_cost, reinfer, NB, DT
)
import onnx
from onnx import shape_inference, helper, TensorProto, numpy_helper
import numpy as np


def get_equation(node):
    for a in node.attribute:
        if a.name == 'equation':
            return a.s.decode() if isinstance(a.s, bytes) else a.s
    return ''


def parse_eq(eq):
    """Parse 'bcrw,c->bw' into (inputs_subscripts, output_subscript).
    Handles spaces and ellipsis-free equations."""
    eq = eq.replace(' ', '')
    lhs, rhs = eq.split('->')
    parts = lhs.split(',')
    return parts, rhs


def all_ones_init(m, name):
    """Return True if initializer `name` exists and is all ones."""
    for i in m.graph.initializer:
        if i.name == name:
            arr = numpy_helper.to_array(i)
            return arr.size > 0 and bool(np.all(arr == 1))
    return False


def make_initializer(name, arr, dtype=None):
    if dtype is not None:
        arr = arr.astype(dtype)
    return numpy_helper.from_array(arr, name)


def find_or_add_init(m, name, arr, dtype=None):
    """Add initializer `name` with value `arr`, replacing existing if present."""
    arr_np = arr.astype(dtype) if dtype is not None else arr
    # Remove existing
    m.graph.initializer[:] = [i for i in m.graph.initializer if i.name != name]
    m.graph.initializer.append(numpy_helper.from_array(arr_np, name))
    return name


def find_node_index(m, target_node):
    for i, n in enumerate(m.graph.node):
        if n is target_node:
            return i
    return -1


def replace_node_with_nodes(m, target, new_nodes, reinfer_after=True):
    """Replace `target` node in graph with list of `new_nodes` (in place)."""
    idx = find_node_index(m, target)
    if idx < 0:
        raise RuntimeError('target node not found')
    new_list = list(m.graph.node)
    new_list[idx:idx+1] = new_nodes
    del m.graph.node[:]
    m.graph.node.extend(new_list)
    if reinfer_after:
        m = reinfer(m)
    return m
