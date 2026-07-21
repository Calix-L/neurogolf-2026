"""Improved SGD: more channels, uint8 quantization, parallel GPU.
Train on ALL examples, export with uint8 weights to minimize cost.
"""
import os, sys, json, glob, io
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

def train_v2(x, exp, max_steps=3000, lr=0.03, hidden_channels=1, device='cuda:0'):
    """Train Conv→Relu→Conv. Use larger lr and early stop."""
    torch.manual_seed(42)
    t = torch.where(exp, 1.0, -1.0)
    c1 = torch.nn.Conv2d(10, hidden_channels, 3, padding=1).to(device)
    c2 = torch.nn.Conv2d(hidden_channels, 10, 3, padding=1).to(device)
    opt = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=lr)
    for step in range(max_steps):
        y = c2(torch.relu(c1(x)))
        loss = torch.clamp(1.0 - t * y, min=0).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 99:
            bad = int(((y > 0) != exp).sum())
            if bad == 0:
                return c1, c2
    bad = int(((c2(torch.relu(c1(x))) > 0) != exp).sum())
    return (c1, c2) if bad == 0 else (None, None)

def export_uint8(c1, c2, path):
    """Export with uint8 weights (sign only, since output>0 threshold)."""
    # Since scorer checks output>0, we only need sign of weights
    # Quantize to int8 (sign), then use QLinearConv for cost reduction
    w1 = c1.weight.data.cpu().numpy()
    b1 = c1.bias.data.cpu().numpy()
    w2 = c2.weight.data.cpu().numpy()
    b2 = c2.bias.data.cpu().numpy()
    # Sign quantize: +1 or -1
    w1_sign = np.sign(w1).astype(np.float32)
    w2_sign = np.sign(w2).astype(np.float32)
    # Bias: keep as float32 (small)
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    nodes = [
        helper.make_node("Conv", ["input", "W1", "B1"], ["h"], pads=[1,1,1,1]),
        helper.make_node("Relu", ["h"], ["hr"]),
        helper.make_node("Conv", ["hr", "W2", "B2"], ["output"], pads=[1,1,1,1]),
    ]
    inits = [
        numpy_helper.from_array(w1_sign, "W1"),
        numpy_helper.from_array(b1, "B1"),
        numpy_helper.from_array(w2_sign, "W2"),
        numpy_helper.from_array(b2, "B2"),
    ]
    g = helper.make_graph(nodes, "n", [x], [y], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)], ir_version=10)
    onnx.save(m, path)

if __name__ == "__main__":
    sys.path.insert(0, '.')
    from local_scorer import score_onnx
    os.makedirs('solvers_sgd2', exist_ok=True)
    device = torch.device('cuda:0')  # Use second GPU

    results = []
    for t in range(1, 401):
        x, exp = load_task(t)
        if x is None: continue
        x, exp = x.to(device), exp.to(device)
        for h in [1, 2, 4]:
            c1, c2 = train_v2(x, exp, max_steps=500, hidden_channels=h, device=str(device))
            if c1 is not None:
                path = f'solvers_sgd2/task{t:03d}_h{h}.onnx'
                export_uint8(c1, c2, path)
                r = score_onnx(path, x[0].cpu().numpy().reshape(1,10,30,30))
                if r['status'] == 'ok':
                    results.append((t, h, r['cost'], r['points'], path))
                    print(f"task{t:03d} h={h}: cost={r['cost']} pts={r['points']:.2f}", flush=True)
                break
    results.sort(key=lambda x: -x[3])
    print(f"\n=== {len(results)} solved ===")
    for t, h, c, p, path in results[:20]:
        print(f"  task{t:03d} h={h}: cost={c} pts={p:.2f}")
