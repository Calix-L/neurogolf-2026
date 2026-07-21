"""Cheaper task018 projection-repair gate variants."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v150_task110/task018.onnx"
OUT = Path(__file__).resolve().parent
TARGETS = ("ana_safe_name_123", "ana_safe_name_467")


def clean_and_save(model, path):
    used = {name for node in model.graph.node for name in node.input}
    produced = {name for node in model.graph.node for name in node.output}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    kept_info = [item for item in model.graph.value_info if item.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_info)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
    print(path)


def uint8_count():
    model = onnx.load(SRC)
    remove = {target + "_compact_f16" for target in TARGETS}
    kept = []
    for node in model.graph.node:
        if any(output in remove for output in node.output):
            assert node.op_type == "Cast"
            continue
        for target in TARGETS:
            if target + "_compact_count" in node.output:
                assert node.op_type == "ReduceSum"
                node.input[0] = target + "_compact"
            if target + "_needs_repair" in node.output:
                assert node.op_type == "Equal"
                node.input[1] = "repair_count3_u8"
        kept.append(node)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    model.graph.initializer.append(numpy_helper.from_array(np.asarray(3, np.uint8), "repair_count3_u8"))
    clean_and_save(model, OUT / "task018_repair_u8count.onnx")


def qlinear_count():
    model = onnx.load(SRC)
    remove = {target + "_compact_f16" for target in TARGETS}
    kept = []
    for node in model.graph.node:
        if any(output in remove for output in node.output):
            assert node.op_type == "Cast"
            continue
        replaced = False
        for target in TARGETS:
            if target + "_compact_count" in node.output:
                assert node.op_type == "ReduceSum"
                node.op_type = "QLinearConv"
                del node.input[:]
                node.input.extend(
                    [
                        target + "_compact",
                        "las_qscale",
                        "safe_name_30",
                        "repair_ones11",
                        "las_qscale",
                        "safe_name_30",
                        "las_qscale",
                        "safe_name_30",
                    ]
                )
                del node.attribute[:]
                replaced = True
            if target + "_needs_repair" in node.output:
                assert node.op_type == "Equal"
                node.input[1] = "repair_count3_u8"
        kept.append(node)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.ones((1, 1, 11), np.uint8), "repair_ones11"),
            numpy_helper.from_array(np.asarray(3, np.uint8), "repair_count3_u8"),
        ]
    )
    invalid_info = {
        target + suffix
        for target in TARGETS
        for suffix in ("_compact_f16", "_compact_count", "_needs_repair")
    }
    kept_info = [item for item in model.graph.value_info if item.name not in invalid_info]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_info)
    clean_and_save(model, OUT / "task018_repair_qlinear_count.onnx")


def unconditional(selected=TARGETS):
    model = onnx.load(SRC)
    remove_outputs = set()
    for target in selected:
        remove_outputs.update(
            {
                target + "_compact_f16",
                target + "_compact_count",
                target + "_needs_repair",
                target,
            }
        )
    for node in model.graph.node:
        for index, input_name in enumerate(node.input):
            for target in selected:
                if input_name == target:
                    node.input[index] = target + "_repaired"
    kept = []
    for node in model.graph.node:
        if any(output in remove_outputs for output in node.output):
            continue
        kept.append(node)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    suffix = "_".join(target.rsplit("_", 1)[-1] for target in selected)
    clean_and_save(model, OUT / f"task018_repair_unconditional_{suffix}.onnx")


if __name__ == "__main__":
    uint8_count()
    unconditional()
