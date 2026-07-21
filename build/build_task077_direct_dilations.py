"""Build compact task077 candidates from the generator's rectangle bounds."""

from pathlib import Path
from copy import deepcopy

import onnx
from onnx import helper
from onnx import numpy_helper
import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v116/task077.onnx"
OUTDIR = ROOT / "solvers_agent_task077_direct"


def build(horizontal_kernel: int, vertical_kernel: int, name: str) -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    original = {node.output[0]: node for node in graph.node}
    nodes = [original["xf"], original["R"]]
    nodes.extend(
        [
            helper.make_node(
                "MaxPool",
                ["R"],
                ["H"],
                kernel_shape=[1, horizontal_kernel],
                pads=[0, horizontal_kernel // 2, 0, horizontal_kernel // 2],
            ),
            helper.make_node(
                "MaxPool",
                ["R"],
                ["V"],
                kernel_shape=[vertical_kernel, 1],
                pads=[vertical_kernel // 2, 0, vertical_kernel // 2, 0],
            ),
            helper.make_node("Min", ["H", "V"], ["box"]),
            helper.make_node("Greater", ["box", "R"], ["fill"]),
            original["fillfull"],
            original["output"],
        ]
    )
    del graph.node[:]
    graph.node.extend(nodes)
    used = {item for node in nodes for item in node.input if item}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTDIR / name)


def build_reconstruction(horizontal_kernel: int, name: str) -> None:
    """Collapse three radius-2 reconstruction rounds into one radius-6 pass."""
    model = onnx.load(SOURCE)
    graph = model.graph
    original = {node.output[0]: node for node in graph.node}
    nodes = [original["xf"], original["R"], original["V"], original["V2"]]
    nodes.extend(
        [
            helper.make_node(
                "MaxPool",
                ["R"],
                ["H"],
                kernel_shape=[1, horizontal_kernel],
                pads=[0, horizontal_kernel // 2, 0, horizontal_kernel // 2],
            ),
            helper.make_node("Min", ["H", "V2"], ["F3"]),
            original["S"],
            original["T"],
            original["fill"],
            original["fillfull"],
            original["output"],
        ]
    )
    del graph.node[:]
    graph.node.extend(nodes)
    used = {item for node in nodes for item in node.input if item}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTDIR / name)


def build_rounds(rounds: int, name: str) -> None:
    """Retain only the requested number of radius-2 reconstruction rounds."""
    model = onnx.load(SOURCE)
    graph = model.graph
    original = {node.output[0]: node for node in graph.node}
    nodes = [original[key] for key in ("xf", "R", "V", "V2")]
    for index in range(1, rounds + 1):
        nodes.extend([original[f"P{index}"], original[f"F{index}"]])
    final = deepcopy(original["S"])
    final.input[0] = f"F{rounds}"
    nodes.extend(
        [
            final,
            original["T"],
            original["fill"],
            original["fillfull"],
            original["output"],
        ]
    )
    del graph.node[:]
    graph.node.extend(nodes)
    used = {item for node in nodes for item in node.input if item}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTDIR / name)


def build_two_kernels(first: int, second: int, name: str) -> None:
    """Test two masked reconstruction rounds with wider receptive fields."""
    model = onnx.load(SOURCE)
    graph = model.graph
    original = {node.output[0]: node for node in graph.node}
    nodes = [original[key] for key in ("xf", "R", "V", "V2")]
    for index, kernel in enumerate((first, second), 1):
        nodes.append(
            helper.make_node(
                "MaxPool",
                ["R" if index == 1 else "F1"],
                [f"P{index}"],
                kernel_shape=[1, kernel],
                pads=[0, kernel // 2, 0, kernel // 2],
            )
        )
        nodes.append(helper.make_node("Min", [f"P{index}", "V2"], [f"F{index}"]))
    final = deepcopy(original["S"])
    final.input[0] = "F2"
    nodes.extend(
        [final, original["T"], original["fill"], original["fillfull"], original["output"]]
    )
    del graph.node[:]
    graph.node.extend(nodes)
    used = {item for node in nodes for item in node.input if item}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTDIR / name)


def build_vertical_mask_binary_final(name: str) -> None:
    """Use V directly as reconstruction mask and quantize final support to 0/1."""
    model = onnx.load(SOURCE)
    graph = model.graph
    original = {node.output[0]: node for node in graph.node}
    nodes = [original[key] for key in ("xf", "R", "V")]
    for index in range(1, 4):
        pool = original[f"P{index}"]
        merge = deepcopy(original[f"F{index}"])
        merge.input[1] = "V"
        nodes.extend([pool, merge])
    final = original["S"]
    compare = deepcopy(original["fill"])
    compare.input[:] = ["S", "R"]
    nodes.extend([final, compare, original["fillfull"], original["output"]])
    del graph.node[:]
    graph.node.extend(nodes)
    initializers = {item.name: item for item in graph.initializer}
    initializers["q3"].CopyFrom(numpy_helper.from_array(np.array(3.9, np.float32), "q3"))
    used = {item for node in nodes for item in node.input if item}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTDIR / name)


def build_seed_from_mask(name: str) -> None:
    """Start reconstruction from V2, removing the redundant first seed round."""
    model = onnx.load(SOURCE)
    graph = model.graph
    original = {node.output[0]: node for node in graph.node}
    nodes = [original[key] for key in ("xf", "R", "V", "V2")]
    previous = "V2"
    for index in (2, 3):
        pool = deepcopy(original[f"P{index}"])
        pool.input[0] = previous
        merge = original[f"F{index}"]
        nodes.extend([pool, merge])
        previous = f"F{index}"
    nodes.extend(
        [original["S"], original["T"], original["fill"], original["fillfull"], original["output"]]
    )
    del graph.node[:]
    graph.node.extend(nodes)
    used = {item for node in nodes for item in node.input if item}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTDIR / name)


def build_drop_merge(drop_index: int, name: str) -> None:
    """Drop one reconstruction clamp and use a binary final support code."""
    model = onnx.load(SOURCE)
    graph = model.graph
    original = {node.output[0]: node for node in graph.node}
    nodes = [original[key] for key in ("xf", "R", "V", "V2")]
    previous = "R"
    for index in range(1, 4):
        pool = deepcopy(original[f"P{index}"])
        pool.input[0] = previous
        nodes.append(pool)
        if index == drop_index:
            previous = f"P{index}"
        else:
            merge = deepcopy(original[f"F{index}"])
            merge.input[0] = f"P{index}"
            nodes.append(merge)
            previous = f"F{index}"
    final = deepcopy(original["S"])
    final.input[0] = previous
    final.input[6] = "qfinal"
    compare = deepcopy(original["fill"])
    compare.input[:] = ["S", "R"]
    nodes.extend([final, compare, original["fillfull"], original["output"]])
    del graph.node[:]
    graph.node.extend(nodes)
    graph.initializer.extend(
        [numpy_helper.from_array(np.array(3.9, np.float32), "qfinal")]
    )
    used = {item for node in nodes for item in node.input if item}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTDIR / name)


build(13, 5, "task077.onnx")
build_reconstruction(13, "task077_reconstruction.onnx")
build_rounds(2, "task077_round2.onnx")
build_rounds(1, "task077_round1.onnx")
for first, second in ((7, 7), (9, 5), (5, 9), (11, 3), (3, 11)):
    build_two_kernels(first, second, f"task077_k{first}_k{second}.onnx")
build_vertical_mask_binary_final("task077_vertical_mask.onnx")
build_seed_from_mask("task077_seed_mask.onnx")
for index in (0, 1, 2, 3):
    build_drop_merge(index, f"task077_drop_f{index}.onnx")

# Publish only the fully verified local rewrite under a canonical task filename;
# the other outputs above are deliberately named as experiments.
FINAL_DIR = ROOT / "solvers_agent_task077_binary"
FINAL_DIR.mkdir(parents=True, exist_ok=True)
onnx.save(onnx.load(OUTDIR / "task077_drop_f0.onnx"), FINAL_DIR / "task077.onnx")
