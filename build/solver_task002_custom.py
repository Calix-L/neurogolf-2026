"""Custom ONNX solver for ARC task002.
Rule: Fill enclosed 0-cells (not reachable from border via 4-connectivity through 0-cells) with color 4.

Strategy: Iterative dilation from border 0-cells.
- outside = border 0-cells
- Repeat 29 times: outside = outside OR (is_0 AND neighbor_is_outside)
- enclosed = is_0 AND NOT outside
- output[4] = enclosed, output[0] = NOT enclosed AND is_0, others unchanged

Uses bool dtype throughout to minimize memory.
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

    # Get channel 0 (background) as bool [1,1,30,30]
    s0 = numpy_helper.from_array(np.array([0,0,0,0],dtype=np.int64),"s0")
    e0 = numpy_helper.from_array(np.array([1,1,30,30],dtype=np.int64),"e0")
    ax = numpy_helper.from_array(np.array([0,1,2,3],dtype=np.int64),"ax")
    inits += [s0,e0,ax]
    nodes.append(helper.make_node("Slice",["input","s0","e0","ax"],["ch0"]))
    nodes.append(helper.make_node("Cast",["ch0"],["ch0b"],to=TensorProto.BOOL))

    # Border mask [1,1,30,30]
    bm = np.zeros((1,1,30,30),dtype=np.bool_)
    bm[0,0,0,:]=True; bm[0,0,29,:]=True; bm[0,0,:,0]=True; bm[0,0,:,29]=True
    bmi = numpy_helper.from_array(bm,"bm")
    inits.append(bmi)
    nodes.append(helper.make_node("And",["bm","ch0b"],["out0"]))  # outside init

    # Iterative dilation: 29 iterations
    # outside = outside OR (ch0b AND MaxPool(outside))
    # MaxPool on bool needs cast to float
    for i in range(29):
        inp_name = "out0" if i==0 else f"o{i}"
        # Cast to float
        nodes.append(helper.make_node("Cast",[inp_name],[f"of{i}"],to=TensorProto.FLOAT))
        # MaxPool 3x3 pads 1
        nodes.append(helper.make_node("MaxPool",[f"of{i}"],[f"dl{i}"],
            kernel_shape=[3,3],pads=[1,1,1,1],strides=[1,1]))
        # Cast back to bool
        nodes.append(helper.make_node("Cast",[f"dl{i}"],[f"dlb{i}"],to=TensorProto.BOOL))
        # expanded = ch0b AND dlb
        nodes.append(helper.make_node("And",["ch0b",f"dlb{i}"],[f"ex{i}"]))
        # new outside = inp OR ex
        nodes.append(helper.make_node("Or",[inp_name,f"ex{i}"],[f"o{i+1}" if i<28 else "outf"]))

    # enclosed = ch0b AND NOT outf
    nodes.append(helper.make_node("Not",["outf"],["noutf"]))
    nodes.append(helper.make_node("And",["ch0b","noutf"],["enc"]))
    # new ch0 = ch0b AND NOT enc = NOT enc (since enc is subset of ch0b)
    nodes.append(helper.make_node("Not",["enc"],["newch0b"]))
    # new ch4 = orig ch4 OR enc
    s4 = numpy_helper.from_array(np.array([0,4,0,0],dtype=np.int64),"s4")
    e4 = numpy_helper.from_array(np.array([1,5,30,30],dtype=np.int64),"e4")
    inits += [s4,e4]
    nodes.append(helper.make_node("Slice",["input","s4","e4","ax"],["ch4"]))
    nodes.append(helper.make_node("Cast",["ch4"],["ch4b"],to=TensorProto.BOOL))
    nodes.append(helper.make_node("Or",["ch4b","enc"],["newch4b"]))

    # Build output: channels 0,1,2,3,4,5,6,7,8,9
    # ch0 new, ch1-3 orig, ch4 new, ch5-9 orig
    # Slice ch1-3
    s13 = numpy_helper.from_array(np.array([0,1,0,0],dtype=np.int64),"s13")
    e13 = numpy_helper.from_array(np.array([1,4,30,30],dtype=np.int64),"e13")
    inits += [s13,e13]
    nodes.append(helper.make_node("Slice",["input","s13","e13","ax"],["ch13"]))
    # Slice ch5-9
    s59 = numpy_helper.from_array(np.array([0,5,0,0],dtype=np.int64),"s59")
    e59 = numpy_helper.from_array(np.array([1,10,30,30],dtype=np.int64),"e59")
    inits += [s59,e59]
    nodes.append(helper.make_node("Slice",["input","s59","e59","ax"],["ch59"]))

    # Cast bools to float
    nodes.append(helper.make_node("Cast",["newch0b"],["newch0"],to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Cast",["newch4b"],["newch4"],to=TensorProto.FLOAT))

    # Concat all
    nodes.append(helper.make_node("Concat",["newch0","ch13","newch4","ch59"],["output"],axis=1))

    g = helper.make_graph(nodes,"t002",[x],[y],inits)
    return helper.make_model(g,opset_imports=[helper.make_opsetid("",11)],ir_version=10)

if __name__ == "__main__":
    import onnxruntime as ort
    sys.path.insert(0, '.')
    from local_scorer import score_onnx
    def enc(g):
        t=np.zeros((1,10,30,30),np.float32)
        for r,row in enumerate(g):
            for c,v in enumerate(row):
                if 0<=v<10: t[0,v,r,c]=1.0
        return t
    d=json.load(open('input/task002.json'))
    onnx.save(build(),'solvers/task002_custom.onnx')
    sess=ort.InferenceSession('solvers/task002_custom.onnx')
    n_p,n_f=0,0
    for split in ['train','test','arc-gen']:
        for ex in d.get(split,[]):
            inp,exp=ex['input'],ex['output']
            if max(len(inp),len(inp[0]))>30 or max(len(exp),len(exp[0]))>30: continue
            xi=enc(inp); xo=enc(exp)
            out=sess.run(['output'],{'input':xi})[0]
            ob=(out>0.0).astype(np.float32)
            if np.array_equal(ob,xo): n_p+=1
            else: n_f+=1
    print(f"task002 custom: pass={n_p} fail={n_f}")
    r=score_onnx('solvers/task002_custom.onnx',enc(d['train'][0]['input']))
    print(f"cost={r['cost']} points={r['points']:.3f} status={r['status']}")
