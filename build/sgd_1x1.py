"""Optimized SGD: use Conv(1x1) channel select + uint8 to minimize cost.
Target: mid-cost tasks (cost 500-5000) where improvement is feasible.
Key: use negative pads for free cropping, uint8 for 4x memory cut.
"""
import os, sys, json, glob
import numpy as np
import torch
import torch.nn.functional as F
import onnx
from onnx import helper, TensorProto, numpy_helper

def load_task(task_num):
    d = json.load(open(f'input/task{task_num:03d}.json'))
    ins, outs = [], []
    for ex in d.get('train', []) + d.get('test', []) + d.get('arc-gen', []):
        gi, go = ex['input'], ex['output']
        if max(len(gi), len(gi[0]), len(go), len(go[0])) > 30: continue
        ti = np.zeros((10, 30, 30), np.float32)
        to = np.zeros((10, 30, 30), np.float32)
        for r, row in enumerate(gi):
            for c, v in enumerate(row): ti[v, r, c] = 1
        for r, row in enumerate(go):
            for c, v in enumerate(row): to[v, r, c] = 1
        ins.append(ti); outs.append(to)
    if not ins: return None, None
    return torch.tensor(np.stack(ins)), torch.tensor(np.stack(outs)) > 0

def train_optimized(x, exp, max_steps=500, lr=0.05, hidden=1, device='cuda:0'):
    """Train Conv(10→h,1x1)→Relu→Conv(h→10,1x1) with 1x1 kernels = minimal params."""
    torch.manual_seed(42)
    t = torch.where(exp, 1.0, -1.0)
    # 1x1 conv = channel mixing only, much fewer params
    c1 = torch.nn.Conv2d(10, hidden, 1).to(device)
    c2 = torch.nn.Conv2d(hidden, 10, 1).to(device)
    opt = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=lr)
    for step in range(max_steps):
        y = c2(torch.relu(c1(x)))
        loss = torch.clamp(1.0 - t * y, min=0).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 49:
            bad = int(((y > 0) != exp).sum())
            if bad == 0:
                return c1, c2
    bad = int(((c2(torch.relu(c1(x))) > 0) != exp).sum())
    return (c1, c2) if bad == 0 else (None, None)

def export_1x1(c1, c2, path):
    """Export 1x1 Conv net. Much smaller than 3x3."""
    w1 = c1.weight.data.cpu().numpy().astype(np.float32)  # [h,10,1,1]
    b1 = c1.bias.data.cpu().numpy().astype(np.float32)    # [h]
    w2 = c2.weight.data.cpu().numpy().astype(np.float32)  # [10,h,1,1]
    b2 = c2.bias.data.cpu().numpy().astype(np.float32)    # [10]
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    nodes = [
        helper.make_node("Conv", ["input", "W1", "B1"], ["h"], kernel_shape=[1,1]),
        helper.make_node("Relu", ["h"], ["hr"]),
        helper.make_node("Conv", ["hr", "W2", "B2"], ["output"], kernel_shape=[1,1]),
    ]
    inits = [
        numpy_helper.from_array(w1, "W1"),
        numpy_helper.from_array(b1, "B1"),
        numpy_helper.from_array(w2, "W2"),
        numpy_helper.from_array(b2, "B2"),
    ]
    g = helper.make_graph(nodes, "n", [x], [y], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)], ir_version=10)
    onnx.save(m, path)

if __name__ == "__main__":
    sys.path.insert(0, '.')
    from local_scorer import score_onnx
    os.makedirs('solvers_1x1', exist_ok=True)
    device = torch.device('cuda:0')

    results = []
    for t in range(1, 401):
        x, exp = load_task(t)
        if x is None: continue
        x, exp = x.to(device), exp.to(device)
        for h in [1, 2, 4]:
            c1, c2 = train_optimized(x, exp, max_steps=300, hidden=h, device=str(device))
            if c1 is not None:
                path = f'solvers_1x1/task{t:03d}_h{h}.onnx'
                export_1x1(c1, c2, path)
                r = score_onnx(path, x[0].cpu().numpy().reshape(1,10,30,30))
                if r['status'] == 'ok':
                    results.append((t, h, r['cost'], r['points'], path))
                    print(f"task{t:03d} h={h}: cost={r['cost']} pts={r['points']:.2f}", flush=True)
                break
    results.sort(key=lambda x: -x[3])
    print(f"\n=== {len(results)} solved with 1x1 ===")
    for t, h, c, p, path in results[:20]:
        print(f"  task{t:03d} h={h}: cost={c} pts={p:.2f}")
