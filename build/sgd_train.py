"""SGD sign-pattern training for NeuroGolf tasks.
For each task, try to fit a tiny Conv→Relu→Conv net that exactly matches all examples.
If successful, export to ONNX with minimal cost.
"""
import os, sys, json, glob, io
import numpy as np
import torch
import torch.nn.functional as F
import onnx
from onnx import helper, TensorProto, numpy_helper

def load_task(task_num):
    """Load all examples for a task into one-hot tensors."""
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

def train_sign_pattern(x, exp, max_steps=2000, lr=0.02, hidden_channels=1):
    """Train Conv→Relu→Conv with hinge loss. Return weights if exact match."""
    torch.manual_seed(0)
    t = torch.where(exp, 1.0, -1.0)
    c1 = torch.nn.Conv2d(10, hidden_channels, 3, padding=1).to(x.device)
    c2 = torch.nn.Conv2d(hidden_channels, 10, 3, padding=1).to(x.device)
    opt = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=lr)
    for step in range(max_steps):
        y = c2(torch.relu(c1(x)))
        loss = torch.clamp(1.0 - t * y, min=0).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 400 == 399:
            bad = int(((y > 0) != exp).sum())
            if bad == 0:
                return c1, c2
    bad = int(((c2(torch.relu(c1(x))) > 0) != exp).sum())
    if bad == 0:
        return c1, c2
    return None, None

def export_onnx(c1, c2, path):
    """Export trained net to ONNX with minimal cost."""
    w1 = c1.weight.data.cpu().numpy().astype(np.float32)
    b1 = c1.bias.data.cpu().numpy().astype(np.float32)
    w2 = c2.weight.data.cpu().numpy().astype(np.float32)
    b2 = c2.bias.data.cpu().numpy().astype(np.float32)

    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])

    nodes = [
        helper.make_node("Conv", ["input", "W1", "B1"], ["hidden"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["hidden"], ["hidden_relu"]),
        helper.make_node("Conv", ["hidden_relu", "W2", "B2"], ["output"], pads=[1, 1, 1, 1]),
    ]
    inits = [
        numpy_helper.from_array(w1, "W1"),
        numpy_helper.from_array(b1, "B1"),
        numpy_helper.from_array(w2, "W2"),
        numpy_helper.from_array(b2, "B2"),
    ]
    g = helper.make_graph(nodes, "sgd_net", [x], [y], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)], ir_version=10)
    onnx.save(m, path)

if __name__ == "__main__":
    sys.path.insert(0, '.')
    from local_scorer import score_onnx

    os.makedirs('solvers_sgd', exist_ok=True)
    device = torch.device('cuda:0')

    # Try all tasks
    results = []
    for t in range(1, 401):
        x, exp = load_task(t)
        if x is None: continue
        x, exp = x.to(device), exp.to(device)

        # Try different hidden channel counts
        for h in [1, 2, 4, 8]:
            c1, c2 = train_sign_pattern(x, exp, max_steps=1000, hidden_channels=h)
            if c1 is not None:
                path = f'solvers_sgd/task{t:03d}_h{h}.onnx'
                export_onnx(c1, c2, path)
                # Score it
                r = score_onnx(path, x[0].cpu().numpy().reshape(1, 10, 30, 30))
                if r['status'] == 'ok':
                    results.append((t, h, r['cost'], r['points'], path))
                    print(f"task{t:03d} h={h}: EXACT! cost={r['cost']} points={r['points']:.2f}", flush=True)
                break
            else:
                pass  # try next h

    results.sort(key=lambda x: -x[3])
    print(f"\n=== {len(results)} tasks solved with SGD ===")
    for t, h, c, p, path in results[:20]:
        print(f"  task{t:03d} h={h}: cost={c} points={p:.2f}")
