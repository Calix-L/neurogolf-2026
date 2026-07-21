#!/usr/bin/env python3
"""Build the exact task101 tie-ranked and compact-coordinate candidate."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v185_pool" / "task101.onnx"
OUTPUT = HERE / "task101_tie_rank_compact.onnx"


def cast(source: str, target: str, dtype: int) -> onnx.NodeProto:
    return helper.make_node("Cast", [source], [target], to=dtype)


def qsum(source: str, target: str) -> onnx.NodeProto:
    return helper.make_node(
        "QLinearMatMul",
        [
            source,
            "qone",
            "qzero",
            "qones9",
            "qone",
            "qzero",
            "qone",
            "qzero",
        ],
        [target],
    )


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt: list[onnx.NodeProto] = []

    qsum_casts = {"bE", "bH", "cm", "cp", "c7", "da"}
    qsum_outputs = {"bF", "bI", "cn", "cq", "c8", "db"}

    for node in model.graph.node:
        output = node.output[0] if node.output else ""

        # The old score vectors used -flat_index for selected Booleans.  ORT
        # 1.24 sorted TopK breaks equal values by increasing index, so direct
        # 0/1 FP16 scores preserve the selected index sequence exactly.
        if output == "aX":
            rebuilt.append(cast("aT", "aX", TensorProto.FLOAT16))
            continue
        if output == "a0":
            rebuilt.append(cast("aY", "a0", TensorProto.BOOL))
            continue
        if output == "a4":
            rebuilt.append(cast("aW", "a4", TensorProto.FLOAT16))
            continue
        if output == "bc":
            rebuilt.append(cast("3", "bc", TensorProto.FLOAT16))
            continue
        if output == "bf":
            rebuilt.append(cast("bd", "bf", TensorProto.BOOL))
            continue

        # Build Slice index vectors in INT32 and widen once, instead of widening
        # four scalar coordinates independently before both Concats.
        if output in {"src_r0_64", "src_c0_64", "src_r1_64", "src_c1_64"}:
            continue
        if output == "src_starts":
            rebuilt.extend(
                [
                    helper.make_node(
                        "Concat", ["d", "aF", "aG"], ["src_starts32"], axis=0
                    ),
                    cast("src_starts32", "src_starts", TensorProto.INT64),
                ]
            )
            continue
        if output == "src_ends":
            rebuilt.extend(
                [
                    helper.make_node(
                        "Concat", ["e", "src_r1", "src_c1"], ["src_ends32"], axis=0
                    ),
                    cast("src_ends32", "src_ends", TensorProto.INT64),
                ]
            )
            continue

        # Scalar clipping Wheres are exact Min/Max operations.  Deleting their
        # predicate tensors is particularly valuable on the expanded grids.
        if output in {"aJ", "dQ", "d0", "ej"}:
            continue
        if output == "aL":
            rebuilt.append(helper.make_node("Min", ["aH", "h"], ["aL"]))
            continue
        if output == "dR":
            rebuilt.append(helper.make_node("Max", ["dO", "i"], ["dR"]))
            continue
        if output == "d1":
            rebuilt.append(helper.make_node("Max", ["dY", "i"], ["d1"]))
            continue
        if output == "ek":
            rebuilt.append(helper.make_node("Max", ["eh", "i"], ["ek"]))
            continue

        # The six nine-bit population counts fit UINT8.  Shared quantized dot
        # products halve their Cast/count tensors while remaining exact 0..9.
        if output in qsum_casts:
            rebuilt.append(cast(node.input[0], output, TensorProto.UINT8))
            continue
        if output in qsum_outputs:
            rebuilt.append(qsum(node.input[0], output))
            continue

        # Keep the last 3x3 coordinate expansion in UINT8 until flattening.
        # All source coordinates are nonnegative and bounded by 18 here.
        if output == "cW32":
            rebuilt.append(cast("cW", "cW8", TensorProto.UINT8))
            continue
        if output == "cY":
            rebuilt.append(helper.make_node("Add", ["cW8", "z"], ["cY"]))
            continue
        if output == "cX32":
            rebuilt.append(cast("cX", "cX8", TensorProto.UINT8))
            continue
        if output == "cZ":
            rebuilt.append(helper.make_node("Add", ["cX8", "A"], ["cZ"]))
            continue
        if output == "c0":
            continue
        if output == "c1":
            rebuilt.append(helper.make_node("Min", ["cY", "h8"], ["c1"]))
            continue
        if output == "c3":
            rebuilt.extend(
                [
                    cast("c1", "c1_16", TensorProto.INT16),
                    helper.make_node("Mul", ["c1_16", "g16"], ["c3"]),
                ]
            )
            continue
        if output == "c4":
            rebuilt.extend(
                [
                    cast("cZ", "cZ16", TensorProto.INT16),
                    helper.make_node("Add", ["c3", "cZ16"], ["c4_16"]),
                    cast("c4_16", "c4", TensorProto.INT32),
                ]
            )
            continue

        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    # Replace the two phase-count constants and coordinate offsets with their
    # bounded UINT8 representations, then add one shared quantized sum vector.
    replacements = {"a", "b", "z", "A"}
    kept = []
    for item in model.graph.initializer:
        if item.name in replacements:
            kept.append(
                numpy_helper.from_array(
                    numpy_helper.to_array(item).astype(np.uint8), item.name
                )
            )
        else:
            kept.append(item)
    kept.extend(
        [
            numpy_helper.from_array(np.array(16, dtype=np.uint8), "h8"),
            numpy_helper.from_array(np.ones((9, 1), dtype=np.uint8), "qones9"),
            numpy_helper.from_array(np.array(1, dtype=np.float32), "qone"),
            numpy_helper.from_array(np.array(0, dtype=np.uint8), "qzero"),
        ]
    )

    used = {name for node in rebuilt for name in node.input if name}
    kept = [item for item in kept if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    # Full inference on the source graph is intentionally impossible because
    # two legacy broadcast annotations conflict.  Retain its trusted VIs and
    # update only the rewritten names/types.
    stale = {
        "aJ", "dQ", "d0", "ej", "src_r0_64", "src_c0_64",
        "src_r1_64", "src_c1_64", "cW32", "cX32", "c0",
    }
    type_updates = {
        **{name: (TensorProto.UINT8, [9]) for name in qsum_casts},
        **{name: (TensorProto.UINT8, [1]) for name in qsum_outputs},
        "cY": (TensorProto.UINT8, [9]), "cZ": (TensorProto.UINT8, [9]),
        "c1": (TensorProto.UINT8, [9]), "c3": (TensorProto.INT16, [9]),
    }
    values = []
    for item in model.graph.value_info:
        if item.name in stale:
            continue
        if item.name in type_updates:
            dtype, shape = type_updates[item.name]
            values.append(helper.make_tensor_value_info(item.name, dtype, shape))
        else:
            values.append(item)
    del model.graph.value_info[:]
    model.graph.value_info.extend(values)
    model.graph.value_info.extend(
        [
            helper.make_tensor_value_info("src_starts32", TensorProto.INT32, [3]),
            helper.make_tensor_value_info("src_ends32", TensorProto.INT32, [3]),
            helper.make_tensor_value_info("cW8", TensorProto.UINT8, [1]),
            helper.make_tensor_value_info("cX8", TensorProto.UINT8, [1]),
            helper.make_tensor_value_info("c1_16", TensorProto.INT16, [9]),
            helper.make_tensor_value_info("cZ16", TensorProto.INT16, [9]),
            helper.make_tensor_value_info("c4_16", TensorProto.INT16, [9]),
        ]
    )

    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
