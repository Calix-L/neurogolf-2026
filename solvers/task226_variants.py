#!/usr/bin/env python3
"""Build exact task226 structural variants without touching the rolling ledger."""

from pathlib import Path
import copy
import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "candidates"
BASE = ROOT / "tmp_v120" / "task226.onnx"


def share_col_products(nodes):
    """Use c23/c67 once for the overlapping three-cell column runs."""
    out = []
    for n in nodes:
        name = n.output[0] if n.output else ""
        if name in {"c12", "c34", "c56", "c78"}:
            continue
        if name == "c123":
            out.extend([helper.make_node("Mul", ["c2", "c3"], ["c23"]),
                        helper.make_node("Mul", ["c1", "c23"], ["c123"])])
        elif name == "c234":
            out.append(helper.make_node("Mul", ["c23", "c4"], ["c234"]))
        elif name == "c567":
            out.extend([helper.make_node("Mul", ["c6", "c7"], ["c67"]),
                        helper.make_node("Mul", ["c5", "c67"], ["c567"])])
        elif name == "c678":
            out.append(helper.make_node("Mul", ["c67", "c8"], ["c678"]))
        else:
            out.append(n)
    return out


def save(m, name):
    # Strip metadata; sanitizer will rename graph values during scoring.
    m.doc_string = ""
    m.graph.doc_string = ""
    m.metadata_props.clear()
    for n in m.graph.node:
        n.doc_string = ""
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, OUT / name)


def opset9():
    """Move Slice/Pad tensor constants into free pre-opset-10 attributes."""
    m = onnx.load(BASE)
    m.opset_import[0].version = 9
    vals = {x.name: onnx.numpy_helper.to_array(x).tolist() for x in m.graph.initializer}
    kept = []
    for n in m.graph.node:
        if n.op_type == "Slice":
            starts, ends = vals[n.input[1]], vals[n.input[2]]
            del n.input[1:]
            n.attribute.extend([
                helper.make_attribute("starts", starts),
                helper.make_attribute("ends", ends),
            ])
        elif n.op_type == "Pad":
            pads = vals[n.input[1]]
            del n.input[1:]
            n.attribute.extend([helper.make_attribute("pads", pads)])
    drop = {"slice_starts", "row_ends", "col_ends", "pads_6_to_10_30"}
    kept = [x for x in m.graph.initializer if x.name not in drop]
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    save(m, "task226_opset9.onnx")


def shared_products():
    """Also share the two overlapping three-wide column products."""
    m = onnx.load(OUT / "task226_opset9.onnx")
    nodes = []
    for n in m.graph.node:
        if n.output and n.output[0] in {"c12", "c34", "c56", "c78"}:
            continue
        if n.output and n.output[0] == "c123":
            nodes.append(helper.make_node("Mul", ["c2", "c3"], ["c23"]))
            nodes.append(helper.make_node("Mul", ["c1", "c23"], ["c123"]))
            continue
        if n.output and n.output[0] == "c234":
            nodes.append(helper.make_node("Mul", ["c23", "c4"], ["c234"]))
            continue
        if n.output and n.output[0] == "c567":
            nodes.append(helper.make_node("Mul", ["c6", "c7"], ["c67"]))
            nodes.append(helper.make_node("Mul", ["c5", "c67"], ["c567"]))
            continue
        if n.output and n.output[0] == "c678":
            nodes.append(helper.make_node("Mul", ["c67", "c8"], ["c678"]))
            continue
        nodes.append(copy.deepcopy(n))
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    save(m, "task226_opset9_shared.onnx")


def qlinearconv_output(sparse=False):
    """Fuse channel insertion and spatial padding into the final QLinearConv."""
    import numpy as np
    from onnx import numpy_helper, TensorProto

    m = onnx.load(BASE)
    # Drop the explicit zero channel, six-channel concat, Pad, and its pads tensor.
    nodes = [copy.deepcopy(n) for n in m.graph.node
             if not (n.output and n.output[0] in {"ch4", "out6", "output"})]
    nodes.append(helper.make_node("Concat", ["ch0", "ch1", "ch2", "ch3", "ch5"],
                                  ["out5"], axis=1))
    nodes.append(helper.make_node(
        "QLinearConv",
        ["out5", "qx_scale", "qx_zero", "qw", "qw_scale", "qw_zero",
         "qy_scale", "qy_zero"],
        ["output"],
        pads=[0, 0, 20, 20],
    ))
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    kept = [x for x in m.graph.initializer if x.name != "pads_6_to_10_30"]
    scalar_f = lambda name: numpy_helper.from_array(np.array(1.0, np.float32), name)
    scalar_u = lambda name: numpy_helper.from_array(np.array(0, np.uint8), name)
    kept.extend([scalar_f("qx_scale"), scalar_u("qx_zero"), scalar_f("qw_scale"),
                 scalar_u("qw_zero"), scalar_f("qy_scale"), scalar_u("qy_zero")])
    w = np.zeros((10, 5, 1, 1), np.uint8)
    for out_ch, in_ch in [(0, 0), (1, 1), (2, 2), (3, 3), (5, 4)]:
        w[out_ch, in_ch, 0, 0] = 1
    if not sparse:
        kept.append(numpy_helper.from_array(w, "qw"))
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    if sparse:
        coords = np.argwhere(w != 0).astype(np.int64)
        vals = numpy_helper.from_array(w[w != 0], "qw")
        inds = numpy_helper.from_array(coords)
        sp = helper.make_sparse_tensor(vals, inds, list(w.shape))
        m.graph.sparse_initializer.append(sp)
    save(m, "task226_qlinearconv_sparse.onnx" if sparse else "task226_qlinearconv.onnx")


def convinteger_output():
    """Same fusion with ConvInteger; its implicit zero points remove six scalars."""
    import numpy as np
    from onnx import numpy_helper

    m = onnx.load(BASE)
    nodes = [copy.deepcopy(n) for n in m.graph.node
             if not (n.output and n.output[0] in {"ch4", "out6", "output"})]
    nodes.append(helper.make_node("Concat", ["ch0", "ch1", "ch2", "ch3", "ch5"],
                                  ["out5"], axis=1))
    nodes.append(helper.make_node("ConvInteger", ["out5", "ciw"], ["output"],
                                  pads=[0, 0, 20, 20]))
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    kept = [x for x in m.graph.initializer if x.name != "pads_6_to_10_30"]
    w = np.zeros((10, 5, 1, 1), np.uint8)
    for out_ch, in_ch in [(0, 0), (1, 1), (2, 2), (3, 3), (5, 4)]:
        w[out_ch, in_ch, 0, 0] = 1
    kept.append(numpy_helper.from_array(w, "ciw"))
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    m.graph.output[0].type.tensor_type.elem_type = onnx.TensorProto.INT32
    save(m, "task226_convinteger.onnx")


def qlinearconv_bias_output():
    """Let QLinearConv synthesize background as 1-(ch1+ch2+ch3+ch5)."""
    import numpy as np
    from onnx import numpy_helper

    m = onnx.load(BASE)
    nodes = [copy.deepcopy(n) for n in m.graph.node
             if not (n.output and n.output[0] in {"union", "ch0", "ch4", "out6", "output"})]
    nodes.append(helper.make_node("Concat", ["ch1", "ch2", "ch3", "ch5"],
                                  ["out4"], axis=1))
    nodes.append(helper.make_node(
        "QLinearConv",
        ["out4", "bx_scale", "bx_zero", "bw", "bw_scale", "bw_zero",
         "by_scale", "by_zero", "bbias"],
        ["output"], pads=[0, 0, 20, 20]))
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    kept = [x for x in m.graph.initializer if x.name != "pads_6_to_10_30"]
    kept.extend([
        numpy_helper.from_array(np.array(1.0, np.float32), "bx_scale"),
        numpy_helper.from_array(np.array(0, np.uint8), "bx_zero"),
        numpy_helper.from_array(np.array(1.0, np.float32), "bw_scale"),
        numpy_helper.from_array(np.array(0, np.int8), "bw_zero"),
        numpy_helper.from_array(np.array(1.0, np.float32), "by_scale"),
        numpy_helper.from_array(np.array(0, np.uint8), "by_zero"),
    ])
    w = np.zeros((10, 4, 1, 1), np.int8)
    w[0, :, 0, 0] = -1
    for out_ch, in_ch in [(1, 0), (2, 1), (3, 2), (5, 3)]:
        w[out_ch, in_ch, 0, 0] = 1
    bias = np.zeros(10, np.int32)
    bias[0] = 1
    kept.extend([numpy_helper.from_array(w, "bw"), numpy_helper.from_array(bias, "bbias")])
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    save(m, "task226_qlinearconv_bias.onnx")


def convinteger_active_output():
    """Use a 10x10 active mask, then synthesize background in final ConvInteger."""
    import numpy as np
    from onnx import numpy_helper

    m = onnx.load(BASE)
    nodes = [
        copy.deepcopy(n) for n in m.graph.node
        if not (n.output and n.output[0] in {"union", "ch0", "ch4", "out6", "output"})
    ]
    nodes.append(helper.make_node("Expand", ["one", "active_shape"], ["active"]))
    nodes.append(helper.make_node("Concat", ["active", "ch1", "ch2", "ch3", "ch5"],
                                  ["active5"], axis=1))
    nodes.append(helper.make_node("ConvInteger", ["active5", "aiw"], ["output"],
                                  pads=[0, 0, 20, 20]))
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    kept = [x for x in m.graph.initializer if x.name != "pads_6_to_10_30"]
    kept.append(numpy_helper.from_array(np.array([1, 1, 10, 10], np.int64), "active_shape"))
    w = np.zeros((10, 5, 1, 1), np.int8)
    w[0, :, 0, 0] = np.array([1, -1, -1, -1, -1], np.int8)
    for out_ch, in_ch in [(1, 1), (2, 2), (3, 3), (5, 4)]:
        w[out_ch, in_ch, 0, 0] = 1
    kept.append(numpy_helper.from_array(w, "aiw"))
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    m.graph.output[0].type.tensor_type.elem_type = onnx.TensorProto.INT32
    save(m, "task226_convinteger_active.onnx")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # The opset-9 experiment is intentionally retained in source, but uint8
    # arithmetic requires opset 14 and therefore that variant is not emitted.
    qlinearconv_output(False)
    convinteger_output()
    qlinearconv_bias_output()
    convinteger_active_output()


if __name__ == "__main__":
    main()
