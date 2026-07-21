"""Search the smallest fixed red-coordinate TopK capacity task101 requires."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v90" / "task101.onnx"
OUT = Path(__file__).resolve().parent / "topk_family"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for k in range(6, 21):
        model = onnx.load(SOURCE)
        init = next(x for x in model.graph.initializer if x.name == "y")
        init.CopyFrom(numpy_helper.from_array(np.array([k], np.int64), "y"))
        del model.graph.value_info[:]
        model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
        onnx.checker.check_model(model, full_check=True)
        path = OUT / f"task101_k{k}.onnx"
        onnx.save(model, path)
        print(k, fast_cost(path.read_bytes()))


if __name__ == "__main__":
    main()
