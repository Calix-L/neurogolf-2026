"""Analyze the structure of an ONNX to find optimization opportunities."""
import onnx
from onnx import shape_inference, TensorProto
import sys
import math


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
            types[o.name] = i.type.tensor_type.elem_type
    for init in m.graph.initializer:
        types[init.name] = init.data_type
    return types


def get_shape_map(m):
    import onnxruntime as ort
    m_tmp = onnx.load_model_from_string(m.SerializeToString())
    m_tmp = shape_inference.infer_shapes(m_tmp, strict_mode=False)
    types = {}
    for vi in m_tmp.graph.value_info:
        if vi.type.HasField('tensor_type'):
            types[vi.name] = vi.type.tensor_type.elem_type
    existing = {o.name for o in m_tmp.graph.output}
    for n in m_tmp.graph.node:
        for o in n.output:
            if o and o not in existing and o in types:
                from onnx import helper
                m_tmp.graph.output.extend([helper.make_tensor_value_info(o, types[o], None)])
                existing.add(o)
    try:
        sess = ort.InferenceSession(m_tmp.SerializeToString())
        return {o.name: list(o.shape) for o in sess.get_outputs()}
    except Exception as e:
        print(f"ORT session error: {e}")
        return {}


def analyze(path):
    m = onnx.load(path)
    m = shape_inference.infer_shapes(m, strict_mode=False)
    types = build_type_map(m)
    shape_map = get_shape_map(m)

    print(f"\n=== {path} ===")
    print(f"opset: {[(oi.domain, oi.version) for oi in m.opset_import]}")
    print(f"ir_version: {m.ir_version}")
    print(f"inputs: {[(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]}")
    print(f"outputs: {[(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]}")
    print(f"#nodes: {len(m.graph.node)}  #init: {len(m.graph.initializer)}")

    # Per-op counts
    op_count = {}
    for n in m.graph.node:
        op_count[n.op_type] = op_count.get(n.op_type, 0) + 1
    print(f"op counts: {sorted(op_count.items(), key=lambda x: -x[1])}")

    # Tensor sizes by dtype
    dtype_bytes = {1:4,2:1,3:1,4:2,5:2,6:4,7:8,9:1,10:2,11:8,12:4,13:8}
    dtype_name = {1:'F32',2:'U8',3:'I8',4:'U16',5:'F16',6:'I32',7:'I64',9:'BOOL',10:'F16?',11:'U64',12:'F64?',13:'U32'}
    skip = {'input', 'output'} | {i.name for i in m.graph.initializer}
    total_by_dtype = {}
    big_tensors = []
    for vi in m.graph.value_info:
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
            bytes_total = int(math.prod(dims)) * nb
            total_by_dtype[tt.elem_type] = total_by_dtype.get(tt.elem_type, 0) + bytes_total
            big_tensors.append((bytes_total, vi.name, dtype_name.get(tt.elem_type, tt.elem_type), dims))
    print(f"tensor bytes by dtype: {sorted([(dtype_name.get(k,k), v) for k,v in total_by_dtype.items()], key=lambda x: -x[1])}")
    print(f"top 15 tensors by size:")
    for b, name, dt, dims in sorted(big_tensors, reverse=True)[:15]:
        print(f"   {b:>8} {name:35s} {dt:5s} {dims}")

    # Look for patterns
    print(f"\nPatterns of interest:")

    # Cast(BOOL->F16) chains
    cast_bool_f16 = []
    for n in m.graph.node:
        if n.op_type != 'Cast':
            continue
        to_t = next((a.i for a in n.attribute if a.name == 'to'), None)
        if to_t == TensorProto.FLOAT16 and types.get(n.input[0]) == TensorProto.BOOL:
            cast_bool_f16.append(n.output[0])
    print(f"  Cast(BOOL->F16): {len(cast_bool_f16)}")

    # Cast->Reshape->Mul groups
    for n in m.graph.node:
        if n.op_type != 'Cast':
            continue
        to_t = next((a.i for a in n.attribute if a.name == 'to'), None)
        if to_t != TensorProto.FLOAT16 or types.get(n.input[0]) != TensorProto.BOOL:
            continue
        cas_out = n.output[0]
        # find single Reshape consumer
        reshape = None
        for n2 in m.graph.node:
            if n2.op_type == 'Reshape' and cas_out in list(n2.input):
                reshape = n2
                break
        if reshape is None:
            continue
        rs_out = reshape.output[0]
        rs_consumers = [n3 for n3 in m.graph.node if rs_out in list(n3.input)]
        if rs_consumers and all(c.op_type == 'Mul' for c in rs_consumers):
            print(f"  Cast(BOOL->F16)->Reshape->Mul: {n.output[0]} via {reshape.output[0]}")

    # Transpose -> MatMul
    for i, n in enumerate(m.graph.node):
        if n.op_type != 'MatMul':
            continue
        a_in, b_in = n.input[0], n.input[1]
        for n2 in m.graph.node:
            if n2.op_type == 'Transpose':
                if n2.output[0] == a_in:
                    consumers = [n3 for n3 in m.graph.node if a_in in list(n3.input)]
                    if len(consumers) == 1:
                        print(f"  Transpose+MatMul (transA): {n2.output[0]} -> {n.output[0]}")
                elif n2.output[0] == b_in:
                    consumers = [n3 for n3 in m.graph.node if b_in in list(n3.input)]
                    if len(consumers) == 1:
                        print(f"  Transpose+MatMul (transB): {n2.output[0]} -> {n.output[0]}")

    # Mul+ReduceSum (MatMul pattern)
    print("\n  (skipping Mul+ReduceSum scan for brevity)")

    # Cast(F32->F16)
    for n in m.graph.node:
        if n.op_type != 'Cast':
            continue
        to_t = next((a.i for a in n.attribute if a.name == 'to'), None)
        if to_t == TensorProto.FLOAT16 and types.get(n.input[0]) == TensorProto.FLOAT:
            print(f"  Cast(F32->F16): {n.input[0]} -> {n.output[0]}")

    # Reshape before Greater
    for i, n in enumerate(m.graph.node):
        if n.op_type != 'Reshape':
            continue
        rs_out = n.output[0]
        greater = None
        for n2 in m.graph.node:
            if n2.op_type == 'Greater' and n2.input[0] == rs_out:
                greater = n2
                break
        if greater:
            consumers = [n3 for n3 in m.graph.node if rs_out in list(n3.input)]
            print(f"  Reshape->Greater (consumers={len(consumers)}): {rs_out}")

    # Cast+Mul (Where candidate)
    for n in m.graph.node:
        if n.op_type != 'Cast':
            continue
        to_t = next((a.i for a in n.attribute if a.name == 'to'), None)
        if to_t != TensorProto.FLOAT16 or types.get(n.input[0]) != TensorProto.BOOL:
            continue
        cas_out = n.output[0]
        consumers = [n2 for n2 in m.graph.node if cas_out in list(n2.input)]
        if consumers and all(c.op_type == 'Mul' for c in consumers):
            print(f"  Cast(BOOL->F16)->Mul(Where candidate): {cas_out}")

    # Print all nodes in order with shapes
    print(f"\nAll nodes:")
    for n in m.graph.node:
        in_shapes = []
        for inp in n.input:
            in_shapes.append(f"{inp}[{shape_map.get(inp, '?')}#{dtype_name.get(types.get(inp,0), '?')}]")
        out_shapes = []
        for o in n.output:
            out_shapes.append(f"{o}[{shape_map.get(o, '?')}#{dtype_name.get(types.get(o,0), '?')}]")
        print(f"  {n.op_type:10s} {' '.join(in_shapes)} -> {' '.join(out_shapes)}")


if __name__ == '__main__':
    for p in sys.argv[1:]:
        analyze(p)
