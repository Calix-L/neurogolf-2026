"""Compact exact-equivalent task209 candidates.

The transformations are deliberately emitted in stages so every structural
rewrite can be checked independently against the current v145 model.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v145_task025_final" / "task209.onnx"
OUT = Path(__file__).resolve().parent


def replace_nodes(model, first_output, last_output, replacements):
    nodes = list(model.graph.node)
    first = next(i for i, n in enumerate(nodes) if first_output in n.output)
    last = next(i for i, n in enumerate(nodes) if last_output in n.output)
    nodes[first:last + 1] = replacements
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def drop_initializers(model, names):
    kept = [x for x in model.graph.initializer if x.name not in names]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)


def sparse_initializer(model, name):
    dense = next(x for x in model.graph.initializer if x.name == name)
    arr = numpy_helper.to_array(dense)
    flat = arr.reshape(-1)
    indices = np.flatnonzero(flat).astype(np.int64)
    values = numpy_helper.from_array(flat[indices], name=name)
    index_tensor = numpy_helper.from_array(indices, name=f"{name}_indices")
    sparse = helper.make_sparse_tensor(values, index_tensor, list(arr.shape))
    drop_initializers(model, {name})
    model.graph.sparse_initializer.append(sparse)


def compact_grids(model):
    # GridSample uses normalized (x,y) coordinates with align_corners=True.
    base = np.zeros((1, 3, 5, 2), dtype=np.float32)
    for y in range(3):
        for x in range(5):
            base[0, y, x] = (2.0 * x / 29.0, 2.0 * y / 29.0)
    model.graph.initializer.append(numpy_helper.from_array(base, "grid_base"))
    drop_initializers(model, {"j3n", "i5n", "shexp"})

    replace_nodes(
        model,
        "ypj",
        "gridP",
        [
            helper.make_node("Mul", ["cc_f0", "c229"], ["ax1"]),
            helper.make_node("Sub", ["ax1", "c1f"], ["ax"]),
            helper.make_node("Concat", ["ax", "ay"], ["originP"], axis=0),
            helper.make_node("Mul", ["grid_base", "s"], ["gridP_scaled"]),
            helper.make_node("Add", ["gridP_scaled", "originP"], ["gridP"]),
        ],
    )
    replace_nodes(
        model,
        "ykn",
        "gridK",
        [
            helper.make_node("Mul", ["kc0_f", "c229"], ["axk1"]),
            helper.make_node("Sub", ["axk1", "c1f"], ["axk"]),
            helper.make_node("Concat", ["axk", "ayk"], ["originK"], axis=0),
            helper.make_node("Add", ["grid_base", "originK"], ["gridK"]),
        ],
    )


def compact_tail_simple(model):
    # Top and bottom border rows have the same scalar contents: yellow only at
    # the two edge columns.  Share row 1 for both and discard the duplicated
    # lower sprite tile entirely.  For two-row sprites the old lower tile's
    # sampled third row was zero; for three-row sprites the old mapping already
    # selected the border row, so this is equivalent on the generator domain.
    tbase = next(x for x in model.graph.initializer if x.name == "Tbase")
    arr = numpy_helper.to_array(tbase)[:, :, :7, :]
    drop_initializers(model, {"Tbase"})
    model.graph.initializer.append(numpy_helper.from_array(arr, "Tbase"))

    for init in model.graph.initializer:
        if init.name == "pad18_pads_157_27":
            init.CopyFrom(numpy_helper.from_array(np.array([3, 3, 1, 1], np.int64), init.name))
    drop_initializers(model, {"pad18_pads_158_29"})

    nodes = list(model.graph.node)
    nodes = [n for n in nodes if "TP2" not in n.output]
    tnode = next(n for n in nodes if "T" in n.output)
    tnode.input[:] = ["TP1", "Tbase"]
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    replace_nodes(
        model,
        "ltr",
        "w2r",
        [
            helper.make_node("Equal", ["arh", "lrh"], ["eqlr"]),
            helper.make_node("Where", ["eqlr", "h1", "clr"], ["w2r"]),
        ],
    )


def compact_tail_expanded(model):
    """Exact tail rewrite that retains both padded sprite copies."""
    tbase = next(x for x in model.graph.initializer if x.name == "Tbase")
    arr = numpy_helper.to_array(tbase)
    arr = np.concatenate(
        [arr, np.array([[[[255, 4, 0, 0, 0, 0, 0, 0, 0]]]], dtype=np.uint8)],
        axis=2,
    )
    drop_initializers(model, {"Tbase"})
    model.graph.initializer.append(numpy_helper.from_array(arr, "Tbase"))
    for init in model.graph.initializer:
        if init.name == "pad18_pads_157_27":
            init.CopyFrom(numpy_helper.from_array(np.array([3, 3, 5, 1], np.int64), init.name))
        elif init.name == "pad18_pads_158_29":
            init.CopyFrom(numpy_helper.from_array(np.array([7, 3, 1, 1], np.int64), init.name))
    replace_nodes(
        model,
        "ltr",
        "w2r",
        [
            helper.make_node("Equal", ["arh", "lrh"], ["eqlr"]),
            helper.make_node("Add", ["clr", "h4"], ["clrb4"]),
            helper.make_node("Where", ["eqlr", "clrb4", "clr"], ["w2r"]),
        ],
    )
    replace_nodes(
        model,
        "eqlc",
        "w4c",
        [
            helper.make_node("Equal", ["arh", "lch"], ["eqlc"]),
            helper.make_node("Or", ["eqlc", "eqfirst"], ["edgec"]),
            helper.make_node("Where", ["edgec", "h1", "clc"], ["w2c"]),
            helper.make_node("Greater", ["arh", "lch"], ["gtlc"]),
            helper.make_node("Where", ["gtlc", "h0", "w2c"], ["w4c"]),
        ],
    )
    replace_nodes(
        model,
        "eqlc",
        "w4c",
        [
            helper.make_node("Equal", ["arh", "lch"], ["eqlc"]),
            helper.make_node("Or", ["eqlc", "eqfirst"], ["edgec"]),
            helper.make_node("Where", ["edgec", "h1", "clc"], ["w2c"]),
            helper.make_node("Greater", ["arh", "lch"], ["gtlc"]),
            helper.make_node("Where", ["gtlc", "h0", "w2c"], ["w4c"]),
        ],
    )


def compact_match(model):
    # Negating the dynamic Conv kernel lets variadic Sum replace the original
    # double/add/sub/add chain.
    nodes = list(model.graph.node)
    corr2 = next(i for i, n in enumerate(nodes) if "corr2" in n.output)
    nodes.insert(corr2, helper.make_node("Neg", ["Pvm"], ["Pneg"]))
    corr2 += 1
    nodes[corr2].input[1] = "Pneg"
    first = next(i for i, n in enumerate(nodes) if "c2x" in n.output)
    last = next(i for i, n in enumerate(nodes) if "qf" in n.output)
    nodes[first:last + 1] = [helper.make_node("Sum", ["corr1", "corr2", "corr2", "sumP2"], ["qf"])]
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def compact_scale_search(model):
    # The first mismatch at/after the first colored cell is equivalently the
    # first minimum of: (same color) OR (position before the first cell).
    # This drops Not + GreaterOrEqual + And in each axis.
    replace_nodes(
        model,
        "eqvh",
        "fsth_i",
        [
            helper.make_node("Equal", ["rowc", "v_h"], ["eqvh"]),
            helper.make_node("Less", ["ar30", "ccr_f"], ["beforeh"]),
            helper.make_node("Or", ["eqvh", "beforeh"], ["sameh"]),
            helper.make_node("Cast", ["sameh"], ["sameh_u"], to=TensorProto.UINT8),
            helper.make_node("ArgMin", ["sameh_u"], ["fsth_i"], axis=0, keepdims=1),
        ],
    )
    replace_nodes(
        model,
        "eqvv",
        "fstv_i",
        [
            helper.make_node("Equal", ["colc", "v_v"], ["eqvv"]),
            helper.make_node("Less", ["ar30", "rcc_f"], ["beforev"]),
            helper.make_node("Or", ["eqvv", "beforev"], ["samev"]),
            helper.make_node("Cast", ["samev"], ["samev_u"], to=TensorProto.UINT8),
            helper.make_node("ArgMin", ["samev_u"], ["fstv_i"], axis=0, keepdims=1),
        ],
    )


def compact_match_argmin(model):
    replace_nodes(
        model,
        "match",
        "am",
        [
            helper.make_node("Reshape", ["qf", "sh15"], ["qflat"]),
            helper.make_node("ArgMin", ["qflat"], ["am"], axis=0, keepdims=1),
        ],
    )


def sparse_constants(model):
    # ONNX shape inference rejects sparse inputs for the consuming ops here.
    return


def clean_and_save(model, path):
    used = {x for n in model.graph.node for x in n.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    kept_sparse = [x for x in model.graph.sparse_initializer if x.values.name in used]
    del model.graph.sparse_initializer[:]
    model.graph.sparse_initializer.extend(kept_sparse)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
    print(path.name, fast_cost(path.read_bytes()))


def main():
    OUT.mkdir(exist_ok=True)
    model = onnx.load(SOURCE)
    sparse_constants(model)
    clean_and_save(model, OUT / "task209_sparse.onnx")

    model = onnx.load(OUT / "task209_sparse.onnx")
    compact_grids(model)
    clean_and_save(model, OUT / "task209_sparse_grid.onnx")

    model = onnx.load(OUT / "task209_sparse_grid.onnx")
    compact_tail_expanded(model)
    clean_and_save(model, OUT / "task209_safe_tail_expanded.onnx")

    model = onnx.load(OUT / "task209_safe_tail_expanded.onnx")
    compact_match(model)
    clean_and_save(model, OUT / "task209_safe_match.onnx")

    model = onnx.load(OUT / "task209_safe_match.onnx")
    compact_scale_search(model)
    clean_and_save(model, OUT / "task209_safe_scale.onnx")

    model = onnx.load(OUT / "task209_safe_scale.onnx")
    compact_match_argmin(model)
    clean_and_save(model, OUT / "task209_safe_7219.onnx")

    # Keep the aggressive generator-domain experiment under a clearly unsafe
    # name; it does not cover the hand-written fourth fixed example.
    model = onnx.load(OUT / "task209_sparse_grid.onnx")
    compact_tail_simple(model)
    compact_match(model)
    compact_scale_search(model)
    compact_match_argmin(model)
    clean_and_save(model, OUT / "task209_unsafe_generator_only_6947.onnx")


if __name__ == "__main__":
    main()
