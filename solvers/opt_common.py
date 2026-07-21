"""Common utilities for task ONNX optimization."""
import onnx
from onnx import shape_inference, helper, TensorProto
import numpy as np
import math

DT = {0:'undef',1:'F32',2:'U8',3:'I8',4:'U16',5:'I16',6:'I32',7:'I64',9:'BOOL',10:'F16',11:'F64',12:'U32',13:'U64'}
NB = {1:4,2:1,3:1,4:2,5:2,6:4,7:8,9:1,10:2,11:8,12:4,13:8}


def load_and_infer(path):
    m = onnx.load(path)
    m = shape_inference.infer_shapes(m, strict_mode=False)
    return m


def build_type_map(m):
    types = {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        if vi.type.HasField('tensor_type'):
            types[vi.name] = vi.type.tensor_type.elem_type
    for init in m.graph.initializer:
        types[init.name] = init.data_type
    return types


def build_shape_map(m):
    shapes = {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        if vi.type.HasField('tensor_type'):
            shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    for init in m.graph.initializer:
        shapes[init.name] = list(init.dims)
    return shapes


def find_node_by_output(m, name):
    for n in m.graph.node:
        if name in list(n.output):
            return n
    return None


def find_consumers(m, name):
    return [n for n in m.graph.node if name in list(n.input)]


def topological_sort(m):
    produced = set()
    for i in m.graph.input:
        produced.add(i.name)
    for init in m.graph.initializer:
        produced.add(init.name)
    remaining = list(m.graph.node)
    sorted_nodes = []
    while remaining:
        progress = False
        for i, n in enumerate(remaining):
            inputs = list(n.input)
            if all(inp in produced or inp == '' for inp in inputs):
                sorted_nodes.append(n)
                for o in n.output:
                    if o:
                        produced.add(o)
                remaining.pop(i)
                progress = True
                break
        if not progress:
            sorted_nodes.extend(remaining)
            break
    del m.graph.node[:]
    m.graph.node.extend(sorted_nodes)
    return m


def fast_cost(raw_bytes):
    m = onnx.load_model_from_string(bytes(raw_bytes))
    w = sum(int(math.prod(i.dims)) if i.dims else 1 for i in m.graph.initializer)
    for nd in m.graph.node:
        if nd.op_type != 'Constant':
            continue
        for a in nd.attribute:
            if a.name == 'value':
                w += int(math.prod(a.t.dims)) if a.t.dims else 1
            elif a.name == 'value_floats':
                w += len(a.floats)
            elif a.name == 'value_ints':
                w += len(a.ints)
    mi = shape_inference.infer_shapes(m, strict_mode=False)
    skip = {'input', 'output'} | {i.name for i in mi.graph.initializer}
    b = 0
    for vi in mi.graph.value_info:
        if vi.name in skip or not vi.type.HasField('tensor_type'):
            continue
        tt = vi.type.tensor_type
        dims, ok = [], True
        for d in tt.shape.dim:
            if d.HasField('dim_value') and d.dim_value > 0:
                dims.append(d.dim_value)
            else:
                ok = False
                break
        if ok and dims:
            nb = NB.get(tt.elem_type, 0)
            b += int(math.prod(dims)) * nb
    return b + w


def reinfer(m):
    del m.graph.value_info[:]
    m = shape_inference.infer_shapes(m, strict_mode=False)
    return m
