"""Local scorer mirroring neurogolf_utils.py + per-task blend pipeline.

Usage:
    python score.py --bundle path/to/submission.zip   # score one bundle
    python score.py --blend out_bundles/*.zip --out submission.zip  # blend cheapest per task
"""
import argparse
import json
import math
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto

NEUROGOLF_DIR = Path(__file__).parent / "input"

_BATCH_SIZE, _CHANNELS, _HEIGHT, _WIDTH = 1, 10, 30, 30
_GRID_SHAPE = [_BATCH_SIZE, _CHANNELS, _HEIGHT, _WIDTH]
_DATA_TYPE = onnx.TensorProto.FLOAT
_EXCLUDED_OP_TYPES = ["LOOP", "SCAN", "NONZERO", "UNIQUE", "SCRIPT", "FUNCTION", "COMPRESS"]
_FILESIZE_LIMIT_IN_BYTES = int(1.44 * 1024 * 1024)


def convert_to_numpy(example):
    benchmark = {}
    example_shape = (1, _CHANNELS, _HEIGHT, _WIDTH)
    for mode in ["input", "output"]:
        benchmark[mode] = np.zeros(example_shape, dtype=np.float32)
        grid = example[mode]
        if max(len(grid), len(grid[0])) > 30:
            return None
        for r, _ in enumerate(grid):
            for c, color in enumerate(grid[r]):
                if 0 <= color < _CHANNELS:
                    benchmark[mode][0][color][r][c] = 1.0
    return benchmark


def load_examples(task_num):
    with open(NEUROGOLF_DIR / f"task{task_num:03d}.json") as f:
        return json.load(f)


def run_network(session, benchmark_input):
    result = session.run(["output"], {"input": benchmark_input})
    return (result[0] > 0.0).astype(float)


def verify_subset(session, example_subset):
    right, wrong, expected = 0, 0, None
    for example in example_subset:
        benchmark = convert_to_numpy(example)
        if not benchmark:
            continue
        try:
            user_output = run_network(session, benchmark["input"])
            if np.array_equal(user_output, benchmark["output"]):
                right += 1
            else:
                expected = example
                wrong += 1
        except ort.ONNXRuntimeError:
            wrong += 1
    return right, wrong, expected


def calculate_params(model):
    params = 0
    for init in model.graph.initializer:
        if any(d <= 0 for d in init.dims):
            return None
        params += math.prod(init.dims)
    for sparse_init in model.graph.sparse_initializer:
        if any(d <= 0 for d in sparse_init.values.dims):
            return None
        params += math.prod(sparse_init.values.dims)
    for node in model.graph.node:
        if node.op_type != 'Constant':
            continue
        for attr in node.attribute:
            if attr.name == 'value':
                if any(d <= 0 for d in attr.t.dims):
                    return None
                params += math.prod(attr.t.dims)
            elif attr.name == 'sparse_value':
                if any(d <= 0 for d in attr.sparse_tensor.values.dims):
                    return None
                params += math.prod(attr.sparse_tensor.values.dims)
            elif attr.name == 'value_floats':
                params += len(attr.floats)
            elif attr.name == 'value_ints':
                params += len(attr.ints)
            elif attr.name == 'value_strings':
                params += len(attr.strings)
    return params


def sanitize_model(model):
    for node in model.graph.node:
        node.name = node.output[0]
        if "kernel_time" in node.output[0]:
            return None

    name_map, counter = {}, 0

    def get_safe_name(old_name):
        nonlocal counter
        if not old_name or old_name in ["input", "output"]:
            return old_name
        if old_name not in name_map:
            name_map[old_name] = f"safe_name_{counter}"
            counter += 1
        return name_map[old_name]

    for inp in model.graph.input:
        inp.name = get_safe_name(inp.name)
    for init in model.graph.initializer:
        init.name = get_safe_name(init.name)

    for node in model.graph.node:
        for i in range(len(node.input)):
            node.input[i] = get_safe_name(node.input[i])
        for i in range(len(node.output)):
            node.output[i] = get_safe_name(node.output[i])
        if len(node.output) > 0 and node.output[0]:
            node.name = node.output[0]

    for out in model.graph.output:
        out.name = get_safe_name(out.name)
    for vi in model.graph.value_info:
        vi.name = get_safe_name(vi.name)
    for node in model.graph.node:
        node.name = node.output[0]
    return model


def calculate_memory(model, trace_path):
    try:
        onnx.checker.check_model(model, full_check=True)
    except Exception:
        return None
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    if len(graph.input) > 1 or len(graph.output) > 1:
        return None
    init_names = {init.name for init in graph.initializer}
    init_names.update(init.name for init in graph.sparse_initializer)
    io_names = {t.name for t in list(graph.input) + list(graph.output)}
    if io_names.intersection(init_names):
        return None
    if model.functions:
        return None
    for opset in model.opset_import:
        if opset.domain not in {"", "ai.onnx"}:
            return None
    node_outputs = {}
    tensor_names = set()
    for node in graph.node:
        for attr in node.attribute:
            if attr.type in [onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS]:
                return None
        node_outputs[node.name] = list(node.output)
        for output_name in node.output:
            if output_name:
                tensor_names.add(output_name)
    tensor_memory = {}
    tensor_dtypes = {}
    tensor_map = {
        t.name: t for t in list(graph.input) + list(graph.value_info) + list(graph.output)
    }
    tensor_names.update(tensor_map.keys())
    for tensor_name in tensor_names:
        item = tensor_map.get(tensor_name)
        if not item:
            return None
        if item.type.HasField("sequence_type"):
            return None
        if not item.type.HasField("tensor_type"):
            continue
        tensor_type = item.type.tensor_type
        if not tensor_type.HasField("shape"):
            return None
        num_elements = 1
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_param"):
                return None
            if not dim.HasField("dim_value"):
                return None
            if dim.dim_value <= 0:
                return None
            num_elements *= dim.dim_value
        if tensor_name in ['input', 'output']:
            continue
        np_dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor_type.elem_type)
        tensor_memory[tensor_name] = num_elements * np.dtype(np_dtype).itemsize
        tensor_dtypes[tensor_name] = np_dtype

    seen = set()
    for item in list(graph.input) + list(graph.value_info) + list(graph.output):
        if item.name in seen:
            return None
        seen.add(item.name)
    for node in graph.node:
        for output_name in node.output:
            if output_name and output_name != "output":
                item = tensor_map.get(output_name)
                if item is None or not item.type.HasField("tensor_type"):
                    return None

    with open(trace_path, 'r') as f:
        trace_data = json.load(f)
    for event in trace_data:
        if event.get("cat") != "Node" or "args" not in event:
            continue
        if "output_type_shape" not in event["args"]:
            continue
        node_name = event.get("name").replace("_kernel_time", "")
        if node_name not in node_outputs:
            continue
        for i, shape_dict in enumerate(event["args"]["output_type_shape"]):
            if i >= len(node_outputs[node_name]):
                continue
            output_name = node_outputs[node_name][i]
            if output_name not in tensor_dtypes:
                continue
            itemsize = np.dtype(tensor_dtypes[output_name]).itemsize
            mem = itemsize * sum(math.prod(dims) for dims in shape_dict.values())
            tensor_memory[output_name] = max(tensor_memory[output_name], mem)
    return sum(tensor_memory.values())


def score_network(sanitized, trace_path):
    for node in sanitized.graph.node:
        if node.op_type.upper() in _EXCLUDED_OP_TYPES:
            return None, None
        if "Sequence" in node.op_type:
            return None, None
    return calculate_memory(sanitized, trace_path), calculate_params(sanitized)


def score_task(task_num, network_bytes_or_path, verify_on_data=True, tmp_dir="/tmp"):
    """Returns (points, memory, params) or None if failed."""
    if isinstance(network_bytes_or_path, (bytes, bytearray)):
        model = onnx.load_model_from_string(bytes(network_bytes_or_path))
        tmp_onnx = Path(tmp_dir) / f"task{task_num:03d}_score.onnx"
        onnx.save(model, str(tmp_onnx))
        path = str(tmp_onnx)
    else:
        path = str(network_bytes_or_path)
        model = onnx.load(path)

    file_size = Path(path).stat().st_size
    if file_size > _FILESIZE_LIMIT_IN_BYTES:
        return None

    try:
        sanitized = sanitize_model(onnx.load(path))
        if not sanitized:
            return None
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.profile_file_prefix = f"{tmp_dir}/{task_num:03d}"
        session = ort.InferenceSession(sanitized.SerializeToString(), options)
    except Exception:
        return None

    if verify_on_data:
        examples = load_examples(task_num)
        agi_r, agi_w, _ = verify_subset(session, examples["train"] + examples["test"])
        gen_r, gen_w, _ = verify_subset(session, examples["arc-gen"])
        if agi_w + gen_w > 0:
            return None

    memory, params = score_network(sanitized, session.end_profiling())
    if memory is None or params is None or memory < 0 or params < 0:
        return None
    points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return points, memory, params


def fast_cost(raw_bytes):
    """Faster cost-only estimate without profiling (no actual memory)."""
    try:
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
        mi = onnx.shape_inference.infer_shapes(m, strict_mode=False)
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
                nb_bytes = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)).itemsize
                b += int(math.prod(dims)) * nb_bytes
        return b + w
    except Exception:
        return 0


def load_bundle(path):
    """Load all task ONNX bytes from a submission.zip or directory."""
    tasks = {}
    if Path(path).is_file() and str(path).endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                fn = Path(n).name
                m = re.match(r'^task(\d{3})\.onnx$', fn)
                if m:
                    tasks[f"task{m.group(1)}"] = z.read(n)
    elif Path(path).is_dir():
        for f in Path(path).glob('task*.onnx'):
            m = re.match(r'^task(\d{3})\.onnx$', f.name)
            if m:
                tasks[f"task{m.group(1)}"] = f.read_bytes()
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', action='append', default=[], help='path to submission.zip or dir')
    ap.add_argument('--out', default='submission.zip', help='output blend zip path')
    ap.add_argument('--verify', action='store_true', help='verify on data (slow)')
    ap.add_argument('--score-only', action='store_true', help='just score input bundle(s)')
    args = ap.parse_args()

    if not args.bundle:
        ap.print_help()
        return

    bundles = []
    for b in args.bundle:
        t = load_bundle(b)
        print(f"{b}: {len(t)} tasks loaded")
        bundles.append((b, t))

    if args.score_only and len(bundles) == 1:
        name, tasks = bundles[0]
        total = 0.0
        for tid in range(1, 401):
            key = f"task{tid:03d}"
            if key not in tasks:
                continue
            r = score_task(tid, tasks[key], verify_on_data=args.verify)
            if r is None:
                print(f"  {key}: FAIL")
            else:
                pts, mem, par = r
                total += pts
                print(f"  {key}: pts={pts:.4f} mem={mem} params={par}")
        print(f"TOTAL: {total:.4f}")
        return

    # Blend: per-task cheapest
    final = {}
    wins = {b[0]: 0 for b in bundles}
    for tid in range(1, 401):
        key = f"task{tid:03d}"
        candidates = []
        for name, pool in bundles:
            if key in pool:
                cost = fast_cost(pool[key])
                if cost > 0:
                    candidates.append((cost, name, pool[key]))
        if not candidates:
            continue
        candidates.sort()
        cost, name, raw = candidates[0]
        final[key] = raw
        wins[name] += 1
    print(f"Source wins: {wins}")
    print(f"Total tasks in final: {len(final)}")

    # Save
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for tid in range(1, 401):
            key = f"task{tid:03d}"
            if key in final:
                z.writestr(f"task{tid:03d}.onnx", final[key])
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == '__main__':
    main()
