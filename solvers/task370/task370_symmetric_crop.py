"""Remove redundant crop flips for task370's mirror-symmetrized sprite."""

from pathlib import Path

import onnx
import numpy as np
from onnx import TensorProto, helper, numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v90" / "task370.onnx"
OUTPUT = Path(__file__).resolve().parent / "task370_symmetric_crop.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    remove_outputs = {"ridx5", "cidx5", "crop_r", "crop_c"}
    nodes = [n for n in nodes if not any(out in remove_outputs for out in n.output)]
    pad = next(n for n in nodes if n.output == ["Bc"])
    assert pad.input[0] == "crop_c"
    pad_i = nodes.index(pad)
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([1, 1, 5, 5], np.int64), "crop_shape")
    )
    nodes.insert(pad_i, helper.make_node("Reshape", ["crop5u", "crop_shape"], ["crop_static"]))
    pad.input[0] = "crop_static"
    used = {name for n in nodes for name in n.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    kept_vi = [vi for vi in model.graph.value_info if vi.name not in remove_outputs]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model.graph.value_info.append(
        helper.make_tensor_value_info("crop_static", TensorProto.UINT8, [1, 1, 5, 5])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
