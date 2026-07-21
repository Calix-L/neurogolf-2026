#!/usr/bin/env python3
"""Build one-bit rotation-priority variants from the packed10 task233 graph."""

from pathlib import Path
import subprocess
import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
DIR = Path(__file__).resolve().parent
BASE = DIR / "task233_exact_packed10.onnx"


def main() -> None:
    subprocess.run([str(ROOT / ".venv-ort124/bin/python"), str(DIR / "build_exact_packed10.py")], check=True)
    groups = {
        "top1": [1, 0, 0, 0],
        "top2": [1, 1, 0, 0],
        "top3": [1, 1, 1, 0],
    }
    for name, priority in groups.items():
        model = onnx.load(BASE)
        for node in model.graph.node:
            if node.output and node.output[0] == "rank_pop0":
                node.input[1] = "one_u8"
            elif node.output and node.output[0] == "rank_pop4":
                node.input[1] = "two_u8"
            elif node.output and node.output[0] == "rank_compact":
                node.input[1] = "priority_group_u8"
            elif node.output and node.output[0] == "rank_times10":
                node.input[1] = "sixteen_u8"
            elif node.output and node.output[0] == "clean_hit_colors":
                node.input[1] = "sixteen_u8"
        kept = [x for x in model.graph.initializer if x.name not in {"ten_u8", "rot_priority_u8"}]
        kept.extend([
            numpy_helper.from_array(np.array(1, np.uint8), "one_u8"),
            numpy_helper.from_array(np.array(2, np.uint8), "two_u8"),
            numpy_helper.from_array(np.array(priority, np.uint8), "priority_group_u8"),
        ])
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept)
        used = {value for node in model.graph.node for value in node.input}
        live_initializers = [x for x in model.graph.initializer if x.name in used]
        del model.graph.initializer[:]
        model.graph.initializer.extend(live_initializers)
        onnx.checker.check_model(model, full_check=True)
        path = DIR / f"task233_packed_priority1_{name}.onnx"
        onnx.save(model, path)
        print(path)


if __name__ == "__main__":
    main()
