"""Remove two redundant singleton-axis reductions from v177 task216."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v177_pool" / "task216.onnx"
OUTPUT = HERE / "task216_keep_singletons.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    nodes = [deepcopy(node) for node in old[:19]]

    # row_cands is [1,1,4,20]. Keep its two singleton axes instead of
    # materializing ReduceMax(..., axes=[0,1]) as a second 4x20 tensor.
    nodes.extend(
        [
            deepcopy(old[20]),  # cols_col [4,1], also reused later.
            helper.make_node("Unsqueeze", ["cols_col"], ["cols_4d"], axes=[0, 1]),
            helper.make_node("Less", ["coords_row", "cols_4d"], ["before_w_b"]),
            deepcopy(old[22]),
            helper.make_node("Max", ["row_cands", "before_w"], ["maskw"]),
            helper.make_node("ArgMin", ["maskw"], ["wend64"], axis=3, keepdims=0),
            deepcopy(old[25]),
            helper.make_node("ReduceMin", ["maskw"], ["wmin"], axes=[3], keepdims=0),
            deepcopy(old[27]),
            helper.make_node("Where", ["whas", "wend", "twentyv"], ["colend_4d"]),
            helper.make_node("Squeeze", ["colend_4d"], ["colend"], axes=[0, 1]),
            deepcopy(old[29]),
        ]
    )

    # col_cands is [1,1,20,4]. Apply the same exact transformation on the
    # vertical search and squeeze only the final four boundary values.
    nodes.extend(
        [
            helper.make_node("Unsqueeze", ["rows"], ["rows_4d"], axes=[0, 1, 2]),
            helper.make_node("Less", ["coords_col", "rows_4d"], ["before_h_b"]),
            deepcopy(old[33]),
            helper.make_node("Max", ["col_cands", "before_h"], ["maskh"]),
            helper.make_node("ArgMin", ["maskh"], ["hend64"], axis=2, keepdims=0),
            deepcopy(old[36]),
            helper.make_node("ReduceMin", ["maskh"], ["hmin"], axes=[2], keepdims=0),
            deepcopy(old[38]),
            helper.make_node("Where", ["hhas", "hend", "twentyv"], ["rowend_4d"]),
            helper.make_node("Squeeze", ["rowend_4d"], ["rowend"], axes=[0, 1]),
        ]
    )
    nodes.extend(deepcopy(node) for node in old[40:])

    del model.graph.node[:]
    model.graph.node.extend(nodes)

    used = {name for node in nodes for name in node.input if name}
    retained_init = [deepcopy(item) for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained_init)

    produced = {name for node in nodes for name in node.output if name}
    retained_vi = [deepcopy(item) for item in model.graph.value_info if item.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained_vi)

    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
