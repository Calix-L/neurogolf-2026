#!/usr/bin/env python3
"""Run semantics-preserving ONNX optimizer passes over the current baseline."""

import argparse
from pathlib import Path

import onnx
import onnxoptimizer

from opt_common import fast_cost


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "tmp_v56"
OUTPUT_DIR = ROOT / "solvers_onnxoptimizer_v56"

PREFERRED = {
    "eliminate_deadend",
    "eliminate_common_subexpression",
    "eliminate_consecutive_idempotent_ops",
    "eliminate_duplicate_initializer",
    "eliminate_identity",
    "eliminate_nop_cast",
    "eliminate_nop_concat",
    "eliminate_nop_dropout",
    "eliminate_nop_expand",
    "eliminate_nop_flatten",
    "eliminate_nop_monotone_argmax",
    "eliminate_nop_pad",
    "eliminate_nop_reshape",
    "eliminate_nop_split",
    "eliminate_nop_transpose",
    "eliminate_nop_with_unit",
    "eliminate_shape_gather",
    "eliminate_shape_op",
    "eliminate_unused_initializer",
    "fuse_consecutive_concats",
    "fuse_consecutive_log_softmax",
    "fuse_consecutive_reduce_unsqueeze",
    "fuse_consecutive_squeezes",
    "fuse_consecutive_slices",
    "fuse_consecutive_transposes",
    "fuse_consecutive_unsqueezes",
    "fuse_add_bias_into_conv",
    "fuse_bn_into_conv",
    "fuse_concat_into_reshape",
    "fuse_matmul_add_bias_into_gemm",
    "fuse_pad_into_conv",
    "fuse_pad_into_pool",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, nargs="?", default=SOURCE_DIR)
    parser.add_argument("output", type=Path, nargs="?", default=OUTPUT_DIR)
    args = parser.parse_args()
    available = set(onnxoptimizer.get_available_passes())
    passes = sorted(PREFERRED & available)
    args.output.mkdir(parents=True, exist_ok=True)
    improvements = []
    errors = []
    for source in sorted(args.source.glob("task*.onnx")):
        try:
            before = fast_cost(source.read_bytes())
            model = onnxoptimizer.optimize(onnx.load(source), passes)
            onnx.checker.check_model(model, full_check=True)
            raw = model.SerializeToString()
            after = fast_cost(raw)
            if after < before:
                output = args.output / source.name
                output.write_bytes(raw)
                improvements.append((source.stem, before, after, before - after))
        except Exception as exc:  # One exotic graph must not stop the scan.
            errors.append((source.stem, type(exc).__name__, str(exc)[:120]))
    improvements.sort(key=lambda row: -row[3])
    print("passes", passes)
    print("improvements", len(improvements), "errors", len(errors))
    for row in improvements:
        print(*row)
    if errors:
        print("errors_sample", errors[:20])


if __name__ == "__main__":
    main()
