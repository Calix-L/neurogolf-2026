"""Use UINT8 rather than FP16 for task018's four-position color TopK."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v150_task110/task018.onnx"
OUT = Path(__file__).resolve().parent / "task018_topk_u8.onnx"


def main():
    model = onnx.load(SRC)
    target = next(node for node in model.graph.node if "sparse_c1_flat" in node.output)
    assert target.op_type == "Cast"
    attribute = next(item for item in target.attribute if item.name == "to")
    attribute.i = TensorProto.UINT8

    topk_index = next(
        index
        for index, node in enumerate(model.graph.node)
        if node.op_type == "TopK" and "sparse_c1_values" in node.output
    )
    topk = model.graph.node[topk_index]
    topk.output[0] = "sparse_c1_values_u8"
    model.graph.node.insert(
        topk_index + 1,
        helper.make_node(
            "Cast",
            ["sparse_c1_values_u8"],
            ["sparse_c1_values"],
            name="sparse_c1_values_to_fp16",
            to=TensorProto.FLOAT16,
        ),
    )

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
