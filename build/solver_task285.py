"""Optimize task285 ONNX cost while preserving ORT compatibility.

Optimizations:
1. Convert I32 indices/offsets to I16 where safe (saves bytes on large index tensors)
2. Apply conn chain Min optimization (replace Greater+And+Cast with Min)

The original kokinn solver uses F16 for TopK inputs which ORT supports.
We keep this structure and apply safe optimizations.
"""
import onnx
import numpy as np
import copy
import math
from onnx import shape_inference, helper, TensorProto, numpy_helper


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
    dtype_bytes = {1:4, 2:1, 3:1, 4:2, 5:2, 6:4, 7:8, 9:1, 10:2, 11:8, 12:4, 13:8}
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
            nb = dtype_bytes.get(tt.elem_type, 0)
            b += int(math.prod(dims)) * nb
    return b + w


def build_type_map(m):
    types = {}
    for vi in m.graph.value_info:
        if vi.type.HasField('tensor_type'):
            types[vi.name] = vi.type.tensor_type.elem_type
    for i in m.graph.input:
        if i.type.HasField('tensor_type'):
            types[i.name] = i.type.tensor_type.elem_type
    for o in m.graph.output:
        if o.type.HasField('tensor_type'):
            types[o.name] = o.type.tensor_type.elem_type
    for init in m.graph.initializer:
        types[init.name] = init.data_type
    return types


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


def apply_conn_chain_min(m):
    """Replace Greater(U8>0)+And(BOOL)+Cast(BOOL->U8) with Min(U8, U8) in conn chain.

    For each iter i=0..5:
      conn_u_i U8 -> MaxPool -> conn_nbr_sum_i U8 -> Greater(>0) -> conn_nbr_i BOOL
                   -> And(conn_nbr_i, pivot_src_grid BOOL) -> conn_b_(i+1) BOOL -> Cast -> conn_u_(i+1) U8

    Replace with:
      conn_u_i U8 -> MaxPool -> conn_nbr_sum_i U8 -> Min(conn_nbr_sum_i, pivot_src_grid_u8) -> conn_u_(i+1) U8
    """
    types = build_type_map(m)
    nodes = list(m.graph.node)

    pivot_src_grid_name = 'pivot_src_grid'
    pivot_src_grid_u8_name = 'pivot_src_grid_u8'

    # Add Cast(pivot_src_grid BOOL -> U8)
    has_pivot_u8 = any(n.op_type == 'Cast' and n.output[0] == pivot_src_grid_u8_name for n in nodes)
    if not has_pivot_u8:
        cast_pivot = helper.make_node(
            'Cast',
            inputs=[pivot_src_grid_name],
            outputs=[pivot_src_grid_u8_name],
            name='task285_cast_pivot_src_grid_u8',
            to=TensorProto.UINT8,
        )
        # Find producer of pivot_src_grid
        pivot_producer_idx = None
        for i, n in enumerate(nodes):
            if pivot_src_grid_name in list(n.output):
                pivot_producer_idx = i
                break
        if pivot_producer_idx is None:
            print('  Could not find pivot_src_grid producer')
            return m
        nodes = nodes[:pivot_producer_idx+1] + [cast_pivot] + nodes[pivot_producer_idx+1:]

    nodes_to_remove_outputs = set()

    for i in range(6):
        conn_nbr_sum_name = f'conn_nbr_sum_{i}'
        conn_nbr_name = f'conn_nbr_{i}'
        conn_b_next_name = f'conn_b_{i+1}'
        conn_u_next_name = f'conn_u_{i+1}'

        # Find Greater producing conn_nbr_name
        greater_idx = None
        for j, n in enumerate(nodes):
            if n.op_type == 'Greater' and n.output[0] == conn_nbr_name:
                if conn_nbr_sum_name in list(n.input):
                    greater_idx = j
                    break
        if greater_idx is None:
            continue

        # Find And producing conn_b_next_name
        and_idx = None
        for j, n in enumerate(nodes):
            if n.op_type == 'And' and n.output[0] == conn_b_next_name:
                if conn_nbr_name in list(n.input) and pivot_src_grid_name in list(n.input):
                    and_idx = j
                    break
        if and_idx is None:
            continue

        # Find Cast producing conn_u_next_name
        cast_idx = None
        for j, n in enumerate(nodes):
            if n.op_type == 'Cast' and n.output[0] == conn_u_next_name:
                if conn_b_next_name in list(n.input):
                    cast_idx = j
                    break
        if cast_idx is None:
            continue

        cast_node = nodes[cast_idx]
        # Replace Cast with Min(conn_nbr_sum, pivot_src_grid_u8)
        cast_node.op_type = 'Min'
        cast_node.ClearField('attribute')
        while len(cast_node.input) > 0:
            cast_node.input.pop()
        cast_node.input.extend([conn_nbr_sum_name, pivot_src_grid_u8_name])

        nodes_to_remove_outputs.add(conn_nbr_name)
        nodes_to_remove_outputs.add(conn_b_next_name)

    final_nodes = []
    for n in nodes:
        if n.output and n.output[0] in nodes_to_remove_outputs:
            continue
        final_nodes.append(n)

    del m.graph.node[:]
    m.graph.node.extend(final_nodes)

    # Remove unused initializers
    used_inits = set()
    for n in m.graph.node:
        for inp in n.input:
            used_inits.add(inp)
    new_inits = [init for init in m.graph.initializer if init.name in used_inits]
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)

    del m.graph.value_info[:]
    m = shape_inference.infer_shapes(m, strict_mode=False)
    return m


def convert_i32_inits_to_i16(m):
    """Convert I32 initializers to I16 where it doesn't break ops.

    Only convert initializers that don't feed Gather indices path.
    Most I32 inits feed Gather indices, so we only convert the simple ones.
    """
    # Convert specific safe I32 initializers to I16
    # Safe initializers are those that only feed ops supporting I16:
    # Add, Mul, Sub, Div, Mod
    # Initializers feeding Gather indices must stay I32.
    # Initializers feeding Reshape shape must stay I64.

    # Identify initializers that feed Gather (directly or via Add/Mul/etc.)
    # For now, just skip this optimization since most I32 inits feed Gather.
    return m, set()


def apply_final_grid_fusion(m):
    """No-op: fusion of Where+Equal creates large intermediate.
    Keeping original final_grid approach is cheaper.
    """
    return m


def apply_concat_to_pad(m):
    """Replace Concat(color_idx_flat, bottom_zero_row) with Pad.
    Saves: bottom_zero_row init (30B), but adds pads init (16B). Net: 14B.
    """
    concat_node = None
    for n in m.graph.node:
        if n.op_type == 'Concat' and 'color_pad_flat' in n.output:
            concat_node = n
            break
    if concat_node is None:
        return m

    # Check if 'bottom_zero_row' is in inputs
    has_bottom = 'bottom_zero_row' in list(concat_node.input)
    if not has_bottom:
        return m

    # Create pads init: [0, 30] for 1D pad at end
    pads_init = helper.make_tensor('pads_color_pad', TensorProto.INT64, [2], [0, 30])
    m.graph.initializer.append(pads_init)

    concat_node.op_type = 'Pad'
    concat_node.ClearField('attribute')
    while len(concat_node.input) > 0:
        concat_node.input.pop()
    concat_node.input.extend(['color_idx_flat', 'pads_color_pad'])

    # Remove bottom_zero_row init
    used_inits = set()
    for n in m.graph.node:
        for inp in n.input:
            used_inits.add(inp)
    new_inits = [init for init in m.graph.initializer if init.name in used_inits]
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)

    del m.graph.value_info[:]
    m = shape_inference.infer_shapes(m, strict_mode=False)
    return m


def main():
    in_path = '/tmp/kokinn_extract/task285.onnx'
    out_path = '/home/share/user/lzx/kaggle/neurogolf-2026/solvers/task285.onnx'

    m = onnx.load(in_path)
    m = shape_inference.infer_shapes(m, strict_mode=False)
    before = fast_cost(m.SerializeToString())
    print(f'Before: cost = {before}')

    # Apply conn chain Min optimization
    m = apply_conn_chain_min(m)
    after1 = fast_cost(m.SerializeToString())
    print(f'After conn chain Min: cost = {after1}')

    # Apply Concat -> Pad
    m = apply_concat_to_pad(m)
    after_pad = fast_cost(m.SerializeToString())
    print(f'After Concat->Pad: cost = {after_pad}')

    # Apply I32 -> I16 conversion for initializers
    m, converted = convert_i32_inits_to_i16(m)
    after2 = fast_cost(m.SerializeToString())
    print(f'After I32->I16: cost = {after2}, converted {len(converted)} inits')

    m = topological_sort(m)
    del m.graph.value_info[:]
    m = shape_inference.infer_shapes(m, strict_mode=False)

    onnx.checker.check_model(m)
    final = fast_cost(m.SerializeToString())
    print(f'Final: cost = {final}')
    print(f'Total saved: {before - final}')

    onnx.save(m, out_path)
    print(f'Saved to {out_path}')


if __name__ == '__main__':
    main()
