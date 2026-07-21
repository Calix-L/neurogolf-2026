"""uint8 morphology solver for task243.
Rule: Replace 0s with 1s EXCEPT enclosed regions (not reachable from border via 4-conn).

Uses Conv(1x1) channel select + Cast uint8 + MaxPool morphology.
Key cost savings:
- Conv 1x1 with negative pads = free crop + channel select (attributes FREE)
- Cast to uint8 = 4x memory cut
- MaxPool on uint8 morphology
- Where(mask, color, input) writes FREE output tensor
"""
import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np
import json, os, sys

def build():
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    nodes = []
    inits = []

    # Conv 1x1 to select channel 0 (background) -> [1,1,30,30] float
    # Weight: [1,10,1,1] = 10 params (select ch0)
    w_sel = np.zeros((1,10,1,1), dtype=np.float32)
    w_sel[0,0,0,0] = 1.0
    inits.append(numpy_helper.from_array(w_sel, "W_sel"))
    inits.append(numpy_helper.from_array(np.zeros(1, dtype=np.float32), "B_sel"))
    nodes.append(helper.make_node("Conv", ["input","W_sel","B_sel"], ["ch0f"], kernel_shape=[1,1]))

    # Cast to bool for And/Or ops (1 byte/elem, same as uint8 but And requires bool)
    nodes.append(helper.make_node("Cast", ["ch0f"], ["ch0b"], to=TensorProto.BOOL))

    # Border mask as bool [1,1,30,30]
    bm = np.zeros((1,1,30,30), dtype=np.bool_)
    bm[0,0,0,:] = True; bm[0,0,29,:] = True; bm[0,0,:,0] = True; bm[0,0,:,29] = True
    inits.append(numpy_helper.from_array(bm, "border"))
    # outside = border AND ch0b
    nodes.append(helper.make_node("And", ["border", "ch0b"], ["outside"]))

    # Iterative dilation: 29 iterations
    # MaxPool 3x3 on bool needs cast to float first
    for i in range(29):
        inp_n = "outside" if i == 0 else f"o{i}"
        # Cast bool to float for MaxPool
        nodes.append(helper.make_node("Cast", [inp_n], [f"inf{i}"], to=TensorProto.FLOAT))
        # MaxPool dilates
        nodes.append(helper.make_node("MaxPool", [f"inf{i}"], [f"d{i}"],
            kernel_shape=[3,3], pads=[1,1,1,1], strides=[1,1]))
        # Cast back to bool
        nodes.append(helper.make_node("Cast", [f"d{i}"], [f"db{i}"], to=TensorProto.BOOL))
        # dilated AND ch0 = new outside candidates
        nodes.append(helper.make_node("And", [f"db{i}", "ch0b"], [f"dc{i}"]))
        # outside = outside OR new
        nodes.append(helper.make_node("Or", [inp_n, f"dc{i}"], [f"o{i+1}" if i<28 else "outf"]))

    # enclosed = ch0 AND NOT outf
    nodes.append(helper.make_node("Not", ["outf"], ["noutf"]))
    nodes.append(helper.make_node("And", ["ch0b", "noutf"], ["enc_b"]))

    # new ch0 = NOT enc (enclosed stay 0, others become 0->0 or keep)
    # Actually: ch0 cells that are outside -> become 1
    # ch0 cells that are enclosed -> stay 0
    # non-ch0 cells -> unchanged
    # So: new_ch0 = ch0 AND NOT enc = ch0 AND outf (outside cells stay 0)
    # Wait: output[0] = 1 where input was non-zero AND was 0 and outside
    # Let me think again:
    # - input cell is 0 and outside -> output 1 (filled)
    # - input cell is 0 and enclosed -> output 0 (stays)
    # - input cell is non-zero -> output unchanged
    # So new_ch1 = orig_ch1 OR (ch0 AND outside)
    # new_ch0 = ch0 AND NOT outside (enclosed 0s)

    # filled = ch0 AND outf (0-cells reachable from border)
    nodes.append(helper.make_node("And", ["ch0b", "outf"], ["filled_b"]))
    # Cast filled to float for Where
    nodes.append(helper.make_node("Cast", ["filled_b"], ["filled_f"], to=TensorProto.FLOAT))

    # output = Where(filled > 0, 1.0, input)
    # But Where needs condition as bool. Use Greater.
    one_init = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "one_v")
    inits.append(one_init)
    nodes.append(helper.make_node("Greater", ["filled_f", "one_v"], ["filled_bool"]))
    # Where(cond, X, Y) = if cond then X else Y
    # We want: if filled then 1.0 else input
    # But input is [1,10,30,30], one_v is [1]
    # Need to broadcast one_v to match
    nodes.append(helper.make_node("Where", ["filled_bool", "one_v", "input"], ["output"]))

    g = helper.make_graph(nodes, "t243", [x], [y], inits)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 12)], ir_version=10)

if __name__ == "__main__":
    import onnxruntime as ort
    sys.path.insert(0, '.')
    from local_scorer import score_onnx
    def enc(g):
        t = np.zeros((1,10,30,30), np.float32)
        for r,row in enumerate(g):
            for c,v in enumerate(row):
                if 0<=v<10: t[0,v,r,c]=1.0
        return t
    d = json.load(open('input/task243.json'))
    onnx.save(build(), 'solvers/task243_uint8.onnx')
    sess = ort.InferenceSession('solvers/task243_uint8.onnx')
    n_p, n_f = 0, 0
    for split in ['train','test','arc-gen']:
        for ex in d.get(split,[]):
            inp,exp = ex['input'],ex['output']
            if max(len(inp),len(inp[0]),len(exp),len(exp[0]))>30: continue
            xi = enc(inp); xo = enc(exp)
            out = sess.run(['output'],{'input':xi})[0]
            ob = (out>0).astype(np.float32)
            if np.array_equal(ob,xo): n_p+=1
            else: n_f+=1
    print(f"task243 uint8: pass={n_p} fail={n_f}")
    r = score_onnx('solvers/task243_uint8.onnx', enc(d['train'][0]['input']))
    print(f"cost={r['cost']} pts={r['points']:.3f} status={r['status']}")
