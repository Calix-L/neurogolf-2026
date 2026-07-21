"""Graph surgery: remove Identity nodes, fuse Cast pairs, fold constants.
Server uses ORT_DISABLE_ALL so doesn't optimize — we do it manually.
"""
import onnx
from onnx import helper, TensorProto
import numpy as np
import os, sys, json

def get_consumers(graph):
    """Map tensor name -> list of nodes that consume it."""
    consumers = {}
    for node in graph.node:
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)
    for o in graph.output:
        consumers.setdefault(o.name, [])
    return consumers

def remove_identity_nodes(model):
    """Remove Identity nodes by rewiring. Skip if Identity produces graph output."""
    graph = model.graph
    graph_output_names = {o.name for o in graph.output}
    # Find identity nodes that are NOT directly producing graph outputs
    id_map = {}  # output_name -> input_name
    for node in graph.node:
        if node.op_type == "Identity" and node.output[0] not in graph_output_names:
            id_map[node.output[0]] = node.input[0]
    # Resolve chains
    def resolve(name):
        seen = set()
        while name in id_map and name not in seen:
            seen.add(name)
            name = id_map[name]
        return name
    changed = False
    for node in graph.node:
        for i, inp in enumerate(node.input):
            new_inp = resolve(inp)
            if new_inp != inp:
                node.input[i] = new_inp
                changed = True
    # Remove identity nodes that were bypassed
    new_nodes = [n for n in graph.node if not (n.op_type == "Identity" and n.output[0] in id_map)]
    if len(new_nodes) != len(graph.node):
        del graph.node[:]
        graph.node.extend(new_nodes)
        changed = True
    return changed

def fuse_cast_pairs(model):
    """Remove Cast(A→B)→Cast(B→A) pairs."""
    graph = model.graph
    changed = False
    # Find Cast nodes
    cast_map = {}  # output -> (input, to_dtype)
    for node in graph.node:
        if node.op_type == "Cast":
            to = dict(node.attribute).get("to")
            cast_map[node.output[0]] = (node.input[0], to)
    # Find pairs
    to_remove = set()
    for node in graph.node:
        if node.op_type == "Cast":
            inp = node.input[0]
            to = dict(node.attribute).get("to")
            if inp in cast_map:
                src_inp, src_to = cast_map[inp]
                if src_to is not None:
                    # src_to is the dtype that cast A->B, and this cast is B->?
                    # If this cast is B->A (back to original), remove both
                    # We need to know the original dtype of src_inp
                    pass
    return changed

def remove_dead_initializers(model):
    """Remove initializers not used by any node."""
    graph = model.graph
    used = set()
    for node in graph.node:
        for inp in node.input:
            used.add(inp)
    # graph outputs don't use initializers directly
    init_names = {i.name for i in graph.initializer}
    dead = init_names - used
    if dead:
        new_inits = [i for i in graph.initializer if i.name not in dead]
        del graph.initializer[:]
        graph.initializer.extend(new_inits)
    return len(dead) > 0

def remove_dead_nodes(model):
    """Remove nodes whose outputs are not consumed by anything."""
    graph = model.graph
    consumers = get_consumers(graph)
    live_outputs = set()
    for o in graph.output:
        live_outputs.add(o.name)
    # Propagate: a node is live if its output feeds a live node
    changed = True
    to_remove = set()
    while changed:
        changed = False
        for node in graph.node:
            if id(node) in to_remove: continue
            # Check if any output is consumed by a live node or is a graph output
            is_live = False
            for out in node.output:
                if out in live_outputs:
                    is_live = True
                    break
                cons = consumers.get(out, [])
                for c in cons:
                    if id(c) not in to_remove:
                        is_live = True
                        break
                if is_live: break
            if not is_live:
                to_remove.add(id(node))
                changed = True
    if to_remove:
        new_nodes = [n for n in graph.node if id(n) not in to_remove]
        del graph.node[:]
        graph.node.extend(new_nodes)
    return len(to_remove) > 0

def surgery(model_path, out_path):
    m = onnx.load(model_path)
    changed = False
    # Apply passes
    if remove_identity_nodes(m): changed = True
    if remove_dead_nodes(m): changed = True
    if remove_dead_initializers(m): changed = True
    if changed:
        onnx.save(m, out_path)
    return changed

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    from local_scorer import score_onnx
    import json as _json
    import numpy as _np

    os.makedirs('tmp_surgery', exist_ok=True)
    improvements = []
    for i in range(1, 401):
        src = f'tmp_audit/task{i:03d}.onnx'
        if not os.path.exists(src): continue
        # Load real input
        d = _json.load(open(f'input/task{i:03d}.json'))
        grid = d['train'][0]['input']
        x = _np.zeros((1,10,30,30), _np.float32)
        for r, row in enumerate(grid):
            for c, v in enumerate(row):
                if 0 <= v < 10: x[0, v, r, c] = 1.0
        r_orig = score_onnx(src, x)
        if r_orig['status'] != 'ok': continue
        out_path = f'tmp_surgery/task{i:03d}.onnx'
        changed = surgery(src, out_path)
        if changed and os.path.exists(out_path):
            r_new = score_onnx(out_path, x)
            if r_new['status'] == 'ok' and r_new['cost'] < r_orig['cost']:
                gain = r_new['points'] - r_orig['points']
                improvements.append((i, r_orig['cost'], r_new['cost'], gain))
                print(f"task{i:03d}: {r_orig['cost']} -> {r_new['cost']} (+{gain:.3f})")
        if i % 50 == 0:
            print(f"... processed {i}", flush=True)
    improvements.sort(key=lambda x: -x[3])
    total = sum(x[3] for x in improvements)
    print(f"\nTotal improvements: {len(improvements)}, gain: {total:.3f}")
    for t, oc, nc, g in improvements[:20]:
        print(f"  task{t:03d}: {oc} -> {nc} (+{g:.3f})")
