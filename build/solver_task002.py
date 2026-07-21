"""Task002 ONNX solver: 4-conn flood fill enclosed 0s with color 4.

Strategy (minimize memory+params):
- Crop to 20x20 (max grid size in task002 data)
- Use fp16 for reachability (cheaper than fp32)
- Use bool for masks (bg, c3, not_wall)
- 4-conn flood via Conv + Where (2 tensors per iteration)
- Pad nw with True to init boundary reachable (no AveragePool needed)
- 21 iterations (max flood distance in 22x22 padded grid)

Optimizations vs existing biohack solver:
- Skip AveragePool init (use Pad with True instead)
- Skip Less + boundary_bool
- Use bool throughout for masks
- Use fp16 only for reachability tensor (Conv needs fp input)
"""
import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np
import sys
sys.path.insert(0, '/home/share/user/lzx/kaggle/neurogolf-2026')
from score import fast_cost, score_task


def build(n_iter=21):
    x = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info('output', TensorProto.BOOL, [1, 10, 30, 30])
    inits = []
    nodes = []

    # Slice input to 20x20
    starts = numpy_helper.from_array(np.array([0,0,0,0], dtype=np.int64), name='starts')
    ends = numpy_helper.from_array(np.array([1,10,20,20], dtype=np.int64), name='ends')
    inits += [starts, ends]
    nodes.append(helper.make_node('Slice', ['input','starts','ends'], ['inp20']))

    # Slice bg (ch 0) and c3 (ch 3) channels
    c0s = numpy_helper.from_array(np.array([0,0,0,0], dtype=np.int64), name='c0s')
    c0e = numpy_helper.from_array(np.array([1,1,20,20], dtype=np.int64), name='c0e')
    c3s = numpy_helper.from_array(np.array([0,3,0,0], dtype=np.int64), name='c3s')
    c3e = numpy_helper.from_array(np.array([1,4,20,20], dtype=np.int64), name='c3e')
    inits += [c0s, c0e, c3s, c3e]
    nodes.append(helper.make_node('Slice', ['inp20','c0s','c0e'], ['bg_f32']))
    nodes.append(helper.make_node('Slice', ['inp20','c3s','c3e'], ['c3_f32']))

    # Cast to bool (smaller dtype)
    nodes.append(helper.make_node('Cast', ['bg_f32'], ['bg_bool'], to=TensorProto.BOOL))
    nodes.append(helper.make_node('Cast', ['c3_f32'], ['c3_bool'], to=TensorProto.BOOL))

    # not_wall = Not(c3)
    nodes.append(helper.make_node('Not', ['c3_bool'], ['nw_bool']))

    # Pad nw_bool with True (boundary reachable) - 1 layer each side
    pp = numpy_helper.from_array(np.array([0,0,1,1,0,0,1,1], dtype=np.int64), name='pp')
    pvt = numpy_helper.from_array(np.array(True, dtype=bool), name='pvt')
    inits += [pp, pvt]
    nodes.append(helper.make_node('Pad', ['nw_bool','pp','pvt'], ['nw_pad']))  # [1,1,22,22] bool

    # Initial reachable = nw_pad (cast to fp16 for Conv)
    nodes.append(helper.make_node('Cast', ['nw_pad'], ['r0'], to=TensorProto.FLOAT16))

    # Conv kernel 4-conn+self (cross)
    w = numpy_helper.from_array(np.array([[[[0.,1.,0.],[1.,1.,1.],[0.,1.,0.]]]], dtype=np.float16), name='w')
    inits.append(w)
    z = numpy_helper.from_array(np.array(0, dtype=np.float16), name='z')
    inits.append(z)

    # Iterate: grown = Conv(r, w); new_r = Where(nw_pad_bool, grown, 0_fp16)
    prev = 'r0'
    for i in range(n_iter):
        nodes.append(helper.make_node('Conv', [prev, 'w'], [f'g{i}'], kernel_shape=[3,3], pads=[1,1,1,1], strides=[1,1]))
        nodes.append(helper.make_node('Where', ['nw_pad', f'g{i}', 'z'], [f'r{i+1}']))
        prev = f'r{i+1}'

    # Crop back to 20x20: slice [0,0,1:21,1:21]
    cs = numpy_helper.from_array(np.array([0,0,1,1], dtype=np.int64), name='cs')
    ce = numpy_helper.from_array(np.array([1,1,21,21], dtype=np.int64), name='ce')
    inits += [cs, ce]
    nodes.append(helper.make_node('Slice', [prev, 'cs', 'ce'], ['reach20']))

    # interior = bg AND NOT reach
    nodes.append(helper.make_node('Cast', ['reach20'], ['reach_bool'], to=TensorProto.BOOL))
    nodes.append(helper.make_node('Not', ['reach_bool'], ['not_reach']))
    nodes.append(helper.make_node('And', ['bg_bool','not_reach'], ['interior_bool']))

    # ch0 = bg AND reach (exterior bg)
    nodes.append(helper.make_node('And', ['bg_bool','reach_bool'], ['ch0_bool']))

    # Concat 10 channels (ch0=exterior_bg, ch3=c3, ch4=interior, rest=False)
    fc = numpy_helper.from_array(np.zeros((1,1,20,20), dtype=bool), name='fc')
    inits.append(fc)
    nodes.append(helper.make_node('Concat',
        ['ch0_bool','fc','fc','c3_bool','interior_bool',
         'fc','fc','fc','fc','fc'],
        ['out20'], axis=1))

    # Pad to 30x30 with False
    p30 = numpy_helper.from_array(np.array([0,0,0,0,0,0,10,10], dtype=np.int64), name='p30')
    p30v = numpy_helper.from_array(np.array(False, dtype=bool), name='p30v')
    inits += [p30, p30v]
    nodes.append(helper.make_node('Pad', ['out20','p30','p30v'], ['output']))

    g = helper.make_graph(nodes, 'task002', [x], [y], inits)
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid('', 17)])
    return m


if __name__ == '__main__':
    m = build()
    onnx.save(m, '/tmp/task002_v5.onnx')
    with open('/tmp/task002_v5.onnx','rb') as f: b=f.read()
    print('Num nodes:', len(m.graph.node))
    print('fast_cost:', fast_cost(b))
    r = score_task(2, '/tmp/task002_v5.onnx', verify_on_data=True)
    print('Score:', r)
