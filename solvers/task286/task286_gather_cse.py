"""Deduplicate task286's second identical row-Gather bank."""

from copy import deepcopy
from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v178_pool" / "task286.onnx"
OUTPUT = HERE / "task286_gather_cse.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)

    aliases = {
        old[43 + row].output[0]: old[18 + row].output[0]
        for row in range(25)
    }
    nodes = []
    for index, node in enumerate(old):
        if 43 <= index < 68:
            continue
        item = deepcopy(node)
        for position, name in enumerate(item.input):
            if name in aliases:
                item.input[position] = aliases[name]
        nodes.append(item)

    del model.graph.node[:]
    model.graph.node.extend(nodes)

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
