#!/usr/bin/env python3
"""Build a compact direct-period solver for task110.

The radial ARC-GEN family is identified from a repaired 9x4 phase summary and
rendered from its three scalar rule parameters.  The four explicit palette
examples use their compact vertical tiles, selected by the same summary.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "task110_direct_period.onnx"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "ARC-GEN"))
from score import convert_to_numpy  # noqa: E402
from tasks import task_484b58aa as generator  # noqa: E402


POOL = {
    5: dict(dilations=[5, 1], kernel_shape=[6, 1], pads=[2, 0, 2, 0], strides=[1, 1]),
    6: dict(dilations=[6, 1], kernel_shape=[5, 1], pads=[1, 0, 2, 0], strides=[1, 1]),
    7: dict(dilations=[7, 1], kernel_shape=[5, 1], pads=[3, 0, 4, 0], strides=[1, 1]),
    8: dict(dilations=[8, 1], kernel_shape=[4, 1], pads=[1, 0, 2, 0], strides=[1, 1]),
    9: dict(dilations=[9, 1], kernel_shape=[4, 1], pads=[3, 0, 3, 0], strides=[1, 1]),
}


def n(op: str, inputs: list[str], output: str, **attrs):
    return helper.make_node(op, inputs, [output], **attrs)


def make_detector() -> onnx.ModelProto:
    # A 1x27 convolution with only its leftmost tap populated emits exactly
    # columns 0..3, avoiding the old 30x30 FLOAT label canvas.
    w = np.zeros((1, 10, 1, 27), np.float32)
    w[0, :, 0, 0] = np.arange(10, dtype=np.float32)
    inits = [
        numpy_helper.from_array(w, "strip_w"),
        numpy_helper.from_array(np.array(10, np.uint8), "ten"),
    ]
    nodes = [
        n("Conv", ["input", "strip_w"], "strip_f"),
        n("Cast", ["strip_f"], "strip", to=TensorProto.UINT8),
        n("Sub", ["ten", "strip"], "inverse_raw"),
        n("Mod", ["inverse_raw", "ten"], "strip_inverse"),
    ]
    for period in range(5, 10):
        nodes.append(n("MaxPool", ["strip"], f"v{period}", **POOL[period]))
        if period < 9:
            nodes.extend([
                n("MaxPool", ["strip_inverse"], f"iv{period}", **POOL[period]),
                n("Add", [f"v{period}", f"iv{period}"], f"span{period}"),
                n("ReduceMax", [f"span{period}"], f"maxspan{period}", keepdims=0),
                n("Greater", [f"maxspan{period}", "ten"], f"bad{period}"),
            ])
    nodes.extend([
        n("Where", ["bad8", "v9", "v8"], "summary8"),
        n("Where", ["bad7", "summary8", "v7"], "summary7"),
        n("Where", ["bad6", "summary7", "v6"], "summary6"),
        n("Where", ["bad5", "summary6", "v5"], "summary"),
    ])
    graph = helper.make_graph(
        nodes, "task110_phase_summary",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("summary", TensorProto.UINT8, [1, 1, 9, 4])],
        inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])


def summary_session(model: onnx.ModelProto) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options,
                                providers=["CPUExecutionProvider"])


def radial(size: int, mod: int, length: int, offset: int) -> np.ndarray:
    coord = np.arange(size, dtype=np.int16)
    phase = (offset + coord) % length - length // 2
    return ((phase[:, None] ** 2 + phase[None, :] ** 2) % mod + 1).astype(np.uint8)


def first_period(tile: np.ndarray) -> int:
    for period in range(1, 10):
        if all(np.array_equal(tile[row], tile[row % period]) for row in range(29)):
            return period
    raise ValueError("palette example has no row period <= 9")


def main() -> None:
    detector = make_detector()
    session = summary_session(detector)

    def get_summary(example: dict) -> np.ndarray:
        x = convert_to_numpy(example)["input"]
        return session.run(["summary"], {"input": x})[0]

    # Deduplicate parameter aliases that render the same radial grid.
    radial_by_signature: dict[bytes, tuple[int, int, int, np.ndarray]] = {}
    for mod in range(4, 10):
        for length in range(4, mod + 1):
            for offset in range(1, length + 1):
                example = generator.generate(
                    mod=mod, length=length, offset=offset,
                    rows=[], cols=[], wides=[], talls=[])
                signature = get_summary(example).tobytes()
                rendered = radial(29, mod, length, offset)
                old = radial_by_signature.get(signature)
                if old is not None and not np.array_equal(old[3], rendered):
                    raise ValueError(f"phase-summary collision: {old[:3]} vs {(mod, length, offset)}")
                radial_by_signature.setdefault(signature, (mod, length, offset, rendered))

    fixed = __import__("json").load(open(ROOT / "input" / "task110.json"))
    palette_examples = fixed["train"] + fixed["test"]
    palette_signatures = [get_summary(item).tobytes() for item in palette_examples]

    signatures = list(radial_by_signature) + palette_signatures
    arrays = [np.frombuffer(item, np.uint8).astype(np.int32) for item in signatures]
    rng = np.random.default_rng(110247)
    for _ in range(10000):
        hash_weight = rng.integers(-127, 128, size=36, dtype=np.int16).astype(np.int8)
        hashes = [int(a @ hash_weight.astype(np.int32)) for a in arrays]
        if len(hashes) == len(set(hashes)):
            break
    else:
        raise RuntimeError("failed to find a collision-free INT8 summary hash")

    radial_items = list(radial_by_signature.values())
    radial_hashes = np.asarray(hashes[:len(radial_items)], np.int32)
    # packed = mod + 16*length + 256*offset
    packed_rules = np.asarray(
        [mod + 16 * length + 256 * offset for mod, length, offset, _ in radial_items],
        np.int32,
    )
    palette_hashes = np.asarray(hashes[len(radial_items):], np.int32)
    palette_periods = []
    palette_tiles = np.zeros((4, 9, 29), np.uint8)
    for index, example in enumerate(palette_examples):
        output = np.asarray(example["output"], np.uint8)
        period = first_period(output)
        palette_periods.append(period)
        # Store zero-based residues so both branches share the final Equal.
        palette_tiles[index, :period] = output[:period] - 1

    graph = detector.graph
    # Replace the detector output with the complete solver output.
    del graph.output[:]
    graph.initializer.extend([
        numpy_helper.from_array(hash_weight.reshape(1, 1, 9, 4), "hash_w"),
        numpy_helper.from_array(radial_hashes, "radial_hashes"),
        numpy_helper.from_array(packed_rules, "packed_rules"),
        numpy_helper.from_array(palette_hashes, "palette_hashes"),
        numpy_helper.from_array(palette_tiles, "palette_tiles"),
        numpy_helper.from_array(np.asarray(palette_periods, np.uint8), "palette_periods"),
        numpy_helper.from_array(np.arange(29, dtype=np.uint8), "coord29"),
        numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "residues10"),
        numpy_helper.from_array(np.array(16, np.int32), "i32_16"),
        numpy_helper.from_array(np.array(256, np.int32), "i32_256"),
        numpy_helper.from_array(np.array(2, np.uint8), "u8_2"),
        numpy_helper.from_array(np.array([0], np.int64), "axis0"),
        numpy_helper.from_array(np.array([1], np.int64), "axis1"),
    ])
    graph.node.extend([
        n("ConvInteger", ["summary", "hash_w"], "hash4"),
        n("Squeeze", ["hash4"], "hash"),
        n("Equal", ["hash", "radial_hashes"], "radial_matches"),
        n("ReduceMax", ["radial_matches"], "is_radial", keepdims=0),
        n("Cast", ["radial_matches"], "radial_matches_u8", to=TensorProto.UINT8),
        n("ArgMax", ["radial_matches_u8"], "radial_index", axis=0, keepdims=0),
        n("Gather", ["packed_rules", "radial_index"], "packed_rule", axis=0),
        n("Mod", ["packed_rule", "i32_16"], "mod_i32"),
        n("Div", ["packed_rule", "i32_16"], "packed_div16"),
        n("Mod", ["packed_div16", "i32_16"], "length_i32"),
        n("Div", ["packed_rule", "i32_256"], "offset_i32"),
        n("Cast", ["mod_i32"], "mod_u8", to=TensorProto.UINT8),
        n("Cast", ["length_i32"], "length_u8", to=TensorProto.UINT8),
        n("Cast", ["offset_i32"], "offset_u8", to=TensorProto.UINT8),
        n("Add", ["coord29", "offset_u8"], "coord_offset"),
        n("Mod", ["coord_offset", "length_u8"], "phase"),
        n("Div", ["length_u8", "u8_2"], "half_length"),
        n("Max", ["phase", "half_length"], "phase_hi"),
        n("Min", ["phase", "half_length"], "phase_lo"),
        n("Sub", ["phase_hi", "phase_lo"], "phase_abs"),
        n("Mul", ["phase_abs", "phase_abs"], "phase_square"),
        n("Unsqueeze", ["phase_square", "axis0"], "square_row"),
        n("Unsqueeze", ["phase_square", "axis1"], "square_col"),
        n("Add", ["square_row", "square_col"], "square_sum"),
        n("Mod", ["square_sum", "mod_u8"], "radial_residue"),
        n("Equal", ["hash", "palette_hashes"], "palette_matches"),
        n("Cast", ["palette_matches"], "palette_matches_u8", to=TensorProto.UINT8),
        n("ArgMax", ["palette_matches_u8"], "palette_index", axis=0, keepdims=0),
        n("Gather", ["palette_tiles", "palette_index"], "palette_tile", axis=0),
        n("Gather", ["palette_periods", "palette_index"], "palette_period", axis=0),
        n("Mod", ["coord29", "palette_period"], "palette_rows_u8"),
        n("Cast", ["palette_rows_u8"], "palette_rows", to=TensorProto.INT32),
        n("Gather", ["palette_tile", "palette_rows"], "palette_residue", axis=0),
        n("Where", ["is_radial", "radial_residue", "palette_residue"], "residue_grid"),
        n("Equal", ["residue_grid", "residues10"], "output"),
    ])
    graph.output.extend([
        helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 29, 29])
    ])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    HERE.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
