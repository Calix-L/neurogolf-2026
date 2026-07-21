"""Local scorer + per-task cost audit, mirrors server ORT 1.24.4."""
import math, os, json, glob, sys
import onnx, onnxruntime as ort, numpy as np
import onnx.helper as oh
from onnx import TensorProto

_EXCLUDED = {"LOOP","SCAN","NONZERO","UNIQUE","SCRIPT","FUNCTION","COMPRESS"}

def _sanitize(model):
    for node in model.graph.node:
        if "kernel_time" in (node.output[0] if node.output else ""):
            return None
    nm, ctr = {}, [0]
    def safe(old):
        if not old or old in ("input","output"): return old
        if old not in nm:
            nm[old] = f"t_{ctr[0]}"; ctr[0]+=1
        return nm[old]
    for inp in model.graph.input: inp.name = safe(inp.name)
    for init in model.graph.initializer: init.name = safe(init.name)
    for node in model.graph.node:
        node.input[:]  = [safe(x) for x in node.input]
        node.output[:] = [safe(x) for x in node.output]
        node.name = node.output[0] if node.output else node.name
    for o in model.graph.output: o.name = safe(o.name)
    for vi in model.graph.value_info: vi.name = safe(vi.name)
    return model

def calculate_params(model):
    p = 0
    for init in model.graph.initializer:
        if any(d <= 0 for d in init.dims): return None
        p += int(np.prod(init.dims))
    for sp in model.graph.sparse_initializer:
        if any(d <= 0 for d in sp.values.dims): return None
        p += int(np.prod(sp.values.dims))
    for node in model.graph.node:
        if node.op_type != "Constant": continue
        for a in node.attribute:
            if a.name == "value":
                if any(d <= 0 for d in a.t.dims): return None
                p += int(np.prod(a.t.dims))
            elif a.name == "sparse_value":
                if any(d <= 0 for d in a.sparse_tensor.values.dims): return None
                p += int(np.prod(a.sparse_tensor.values.dims))
            elif a.name == "value_floats": p += len(a.floats)
            elif a.name == "value_ints":   p += len(a.ints)
            elif a.name == "value_strings":p += len(a.strings)
    return p

def calculate_memory(model, trace_path):
    onnx.checker.check_model(model, full_check=True)
    g = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    if len(g.input) > 1 or len(g.output) > 1: return None
    init_names = {i.name for i in g.initializer} | {i.name for i in g.sparse_initializer}
    io = {t.name for t in list(g.input)+list(g.output)}
    if io & init_names: return None
    if model.functions: return None
    for op in model.opset_import:
        if op.domain not in {"", "ai.onnx"}: return None
    node_outputs, names = {}, set()
    for node in g.node:
        for a in node.attribute:
            if a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS): return None
        node_outputs[node.name] = list(node.output)
        names.update(o for o in node.output if o)
    tmem, tdt = {}, {}
    tmap = {t.name: t for t in list(g.input)+list(g.value_info)+list(g.output)}
    names.update(tmap)
    for tn in names:
        it = tmap.get(tn)
        if not it: return None
        if it.type.HasField("sequence_type"): return None
        if not it.type.HasField("tensor_type"): continue
        tt = it.type.tensor_type
        if not tt.HasField("shape"): return None
        n = 1
        for d in tt.shape.dim:
            if d.HasField("dim_param") or not d.HasField("dim_value") or d.dim_value <= 0:
                return None
            n *= d.dim_value
        if tn in ("input","output"): continue
        npd = onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)
        tmem[tn] = n * np.dtype(npd).itemsize
        tdt[tn]  = npd
    with open(trace_path) as f: trace = json.load(f)
    for ev in trace:
        if ev.get("cat") != "Node" or "args" not in ev: continue
        if "output_type_shape" not in ev["args"]: continue
        nm2 = ev.get("name","").replace("_kernel_time","")
        if nm2 not in node_outputs: continue
        for i, sd in enumerate(ev["args"]["output_type_shape"]):
            if i >= len(node_outputs[nm2]): continue
            on = node_outputs[nm2][i]
            if on not in tdt: continue
            isz = np.dtype(tdt[on]).itemsize
            mem = isz * sum(int(np.prod(list(d.values()))) for d in [sd])
            tmem[on] = max(tmem.get(on,0), mem)
    return sum(tmem.values())

def _encode(grid):
    h, w = len(grid), len(grid[0])
    t = np.zeros((1,10,30,30), np.float32)
    for r in range(min(h,30)):
        for c in range(min(w,30)):
            v = grid[r][c]
            if 0 <= v < 10: t[0, v, r, c] = 1.0
    return t

def real_grids_for(task_num, task_dir):
    p = os.path.join(task_dir, f"task{task_num:03d}.json")
    if not os.path.isfile(p): return None
    d = json.load(open(p))
    grids = []
    for ex in (d.get("train",[]) + d.get("test",[]))[:5]:
        g = ex["input"]
        if len(g) <= 30 and len(g[0]) <= 30: grids.append(_encode(g))
    return grids or None

def score_onnx(path, demo_input):
    res = {"params":None,"memory":None,"cost":None,"points":0.0,"status":"ok"}
    if os.path.getsize(path) > 1.44*1024*1024:
        res["status"]="FILESIZE_OVER_LIMIT"; return res
    try:
        m = onnx.load(path)
    except Exception as e:
        res["status"]=f"LOAD_ERROR:{type(e).__name__}"; return res
    for node in m.graph.node:
        if node.op_type.upper() in _EXCLUDED or "Sequence" in node.op_type:
            res["status"]=f"BANNED_OP:{node.op_type}"; return res
    san = _sanitize(onnx.load(path))
    if san is None: res["status"]="sanitize_failed"; return res
    opts = ort.SessionOptions(); opts.enable_profiling=True
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    # Candidate audits score many files with the same basename in parallel.
    # ORT otherwise makes every worker race on the same profile path, causing
    # false FileNotFoundError/JSONDecodeError results when one worker deletes a
    # profile another worker is still reading.
    opts.profile_file_prefix = f"score_{os.getpid()}_" + os.path.basename(path)
    try:
        sess = ort.InferenceSession(san.SerializeToString(), opts)
        sess.run(["output"], {"input": demo_input})
    except Exception as e:
        res["status"]=f"RUNTIME_ERROR:{type(e).__name__}"; return res
    trace = sess.end_profiling()
    try:
        mem, par = calculate_memory(san, trace), calculate_params(san)
    except Exception as e:
        res["status"]=f"SCORE_ERROR:{type(e).__name__}"; return res
    finally:
        try: os.remove(trace)
        except OSError: pass
    if mem is None or par is None:
        res["status"]="unscorable"; return res
    res.update(params=int(par), memory=int(mem), cost=int(par+mem),
               points=max(1.0, 25.0-math.log(max(1.0, par+mem))))
    return res

def audit_dir(onnx_dir, task_dir):
    probe = np.zeros((1,10,30,30), np.float32); probe[0,0,0,0]=1.0
    rows = []
    for p in sorted(glob.glob(os.path.join(onnx_dir,"task*.onnx"))):
        num = int("".join(ch for ch in os.path.basename(p) if ch.isdigit())[:3] or 0)
        rg = real_grids_for(num, task_dir) if task_dir else None
        use = (rg[0] if rg else probe)
        r = score_onnx(p, use)
        rows.append((num, r.get("status","?"), r.get("params"), r.get("memory"), r.get("cost"), r.get("points")))
    return rows

if __name__ == "__main__":
    onnx_dir = sys.argv[1] if len(sys.argv) > 1 else "tmp_audit"
    task_dir = sys.argv[2] if len(sys.argv) > 2 else "input"
    rows = audit_dir(onnx_dir, task_dir)
    # sort by cost desc
    rows.sort(key=lambda r: -(r[3] or 0))
    total = 0.0
    bad = 0
    print(f"{'task':>4} {'status':<24} {'params':>8} {'memory':>10} {'cost':>10} {'points':>7}")
    for n, st, p, m, c, pts in rows[:30]:
        if pts is not None: total += pts
        if st != "ok": bad += 1
        p_s = f"{p}" if p is not None else "-"
        m_s = f"{m}" if m is not None else "-"
        c_s = f"{c}" if c is not None else "-"
        pts_s = f"{pts:.3f}" if pts else "-"
        print(f"{n:>4} {st:<24} {p_s:>8} {m_s:>10} {c_s:>10} {pts_s:>7}")
    print(f"\n--- top 30 shown above. total rows = {len(rows)}, bad={bad}")
    # compute total
    all_total = sum(r[5] for r in rows if r[5])
    print(f"LOCAL TOTAL POINTS (top 30 visible + all others): {all_total:.2f}")
    # write full csv
    with open("audit_cost.csv","w") as f:
        f.write("task,status,params,memory,cost,points\n")
        for n, st, p, m, c, pts in sorted(rows, key=lambda r: r[0]):
            f.write(f"{n},{st},{p if p is not None else ''},{m if m is not None else ''},{c if c is not None else ''},{pts if pts else 0}\n")
    print("Full audit: audit_cost.csv")
