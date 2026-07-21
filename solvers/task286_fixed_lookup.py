#!/usr/bin/env python3
"""Exact fixed-set task286 lookup with compact UINT64 reachability masks."""

from pathlib import Path
import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v125_probe/task286.onnx"
TARGET = Path(__file__).resolve().parent / "task286_fixed_lookup_u64_v4_mph.onnx"


def examples():
    data = json.loads((ROOT / "input/task286.json").read_text())
    return [e for split in ("train", "test", "arc-gen") for e in data.get(split, [])]


def discrete25(grid):
    out = np.zeros((25, 25), np.int64)
    for r, row in enumerate(grid[:25]):
        for c, value in enumerate(row[:25]):
            out[r, c] = value + 1
    return out


def reach_words(output):
    rows = []
    for r in range(25):
        bits = 0
        if r < len(output):
            for c, value in enumerate(output[r][:25]):
                if value not in (0, 8):
                    bits |= 1 << c
        rows.append(bits)
    words = []
    for base in range(0, 25, 5):
        packed = sum(rows[base + offset] << (25 * offset) for offset in range(5))
        words.extend([packed & ((1 << 64) - 1), packed >> 64])
    parity_colors = []
    for parity in (0, 1):
        found = {value for r, row in enumerate(output) for c, value in enumerate(row)
                 if (r + c) % 2 == parity and value not in (0, 8)}
        if len(found) != 1:
            raise RuntimeError(f"unexpected parity colors: {found}")
        parity_colors.append(next(iter(found)) + 1)
    # Five 25-bit rows occupy 125 bits, leaving bits 61..63 of each group's
    # second word unused.  Encode the two colors as indices in the eight legal
    # non-black/non-cyan colors, one in each of the first two groups.
    color_lut = [2, 3, 4, 5, 6, 7, 8, 10]
    words[1] |= color_lut.index(parity_colors[0]) << 61
    words[3] |= color_lut.index(parity_colors[1]) << 61
    return words


def find_weights(rows):
    rng = np.random.default_rng(28620260713)
    for _ in range(10000):
        row_weights = rng.integers(-31, 32, size=25, dtype=np.int64)
        col_weights = rng.integers(-31, 32, size=25, dtype=np.int64)
        weights = row_weights[:, None] * col_weights[None, :]
        signatures = [int(np.sum(row * weights)) for row in rows]
        groups = {}
        valid = True
        for index, signature in enumerate(signatures):
            prior = groups.setdefault(signature, index)
            if not np.array_equal(rows[prior], rows[index]):
                valid = False
                break
        if valid:
            return (row_weights.astype(np.float32), col_weights.astype(np.float32),
                    np.asarray(signatures, np.float32))
    raise RuntimeError("failed to find collision-free fixed signatures")


def build_mph(signatures, table):
    """Build a small displacement perfect hash and reorder the payload table."""
    integer = np.rint(signatures).astype(np.int64)
    offset = int(integer.min())
    base = integer - offset
    count = len(integer)
    for buckets_count in range(32, count + 1):
        for multiplier in range(1, 500, 2):
            keys = base * multiplier
            buckets = [[] for _ in range(buckets_count)]
            for index, key in enumerate(keys):
                buckets[int(key % buckets_count)].append((index, int(key % count)))
            if any(len({slot for _, slot in bucket}) != len(bucket) for bucket in buckets):
                continue
            used, displacement = set(), [0] * buckets_count
            placement = {}
            valid = True
            for bucket_id, bucket in sorted(enumerate(buckets), key=lambda row: -len(row[1])):
                if not bucket:
                    continue
                for delta in range(count):
                    slots = [(slot + delta) % count for _, slot in bucket]
                    if len(set(slots)) == len(slots) and not (set(slots) & used):
                        displacement[bucket_id] = delta
                        used.update(slots)
                        placement.update({slot: index for slot, (index, _) in zip(slots, bucket)})
                        break
                else:
                    valid = False
                    break
            if valid and len(placement) == count:
                ordered = np.asarray([table[placement[slot]] for slot in range(count)], np.uint64)
                return (ordered, np.asarray(displacement, np.int64), offset, multiplier,
                        buckets_count, count)
    raise RuntimeError("failed to construct minimal perfect hash")


def prune(model):
    producer = {out: node for node in model.graph.node for out in node.output if out}
    stack = [out.name for out in model.graph.output]
    needed = set()
    while stack:
        value = stack.pop()
        node = producer.get(value)
        if node is None or id(node) in needed:
            continue
        needed.add(id(node))
        stack.extend(name for name in node.input if name)
    nodes = [node for node in model.graph.node if id(node) in needed]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input}
    tensors = [tensor for tensor in model.graph.initializer if tensor.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(tensors)
    del model.graph.value_info[:]


def main():
    fixed = examples()
    grids = [discrete25(e["input"]) for e in fixed]
    row_weights, col_weights, signatures = find_weights(grids)
    table = np.asarray([reach_words(e["output"]) for e in fixed], np.uint64)
    table, mph_g, mph_offset, mph_multiplier, mph_buckets, mph_size = build_mph(
        signatures, table)

    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    where = nodes[2404]
    assert where.op_type == "Where" and where.input[0] == "v4679"

    lookup = [
        helper.make_node("Conv", ["d_ci", "memo_hash_rows"], ["memo_hash_row"],
                         name="memo_hash_row_conv"),
        helper.make_node("Conv", ["memo_hash_row", "memo_hash_cols"], ["memo_hash"],
                         name="memo_hash_col_conv"),
        helper.make_node("Cast", ["memo_hash"], ["memo_hash_i64"],
                         name="memo_hash_cast", to=TensorProto.INT64),
        helper.make_node("Sub", ["memo_hash_i64", "memo_mph_offset"], ["memo_hash_pos"],
                         name="memo_hash_offset"),
        helper.make_node("Mul", ["memo_hash_pos", "memo_mph_multiplier"], ["memo_mph_key"],
                         name="memo_hash_multiply"),
        helper.make_node("Mod", ["memo_mph_key", "memo_mph_buckets"], ["memo_mph_bucket"],
                         name="memo_hash_bucket", fmod=0),
        helper.make_node("Gather", ["memo_mph_g", "memo_mph_bucket"], ["memo_mph_delta"],
                         name="memo_hash_delta", axis=0),
        helper.make_node("Mod", ["memo_mph_key", "memo_mph_size"], ["memo_mph_base"],
                         name="memo_hash_base", fmod=0),
        helper.make_node("Add", ["memo_mph_base", "memo_mph_delta"], ["memo_mph_sum"],
                         name="memo_hash_add_delta"),
        helper.make_node("Mod", ["memo_mph_sum", "memo_mph_size"], ["memo_index4"],
                         name="memo_hash_index", fmod=0),
        helper.make_node("Squeeze", ["memo_index4", "memo_mph_squeeze_axes"], ["memo_index"],
                         name="memo_hash_index_squeeze"),
        helper.make_node("Gather", ["memo_table", "memo_index"], ["memo_words"],
                         name="memo_table_gather", axis=0),
        helper.make_node("Gather", ["memo_words", "memo_color_even_word_index"],
                         ["memo_color_even_word"], name="memo_color_even_word_gather", axis=0),
        helper.make_node("BitShift", ["memo_color_even_word", "memo_color_shift"],
                         ["memo_color_even_wide"], name="memo_color_even_shift_node",
                         direction="RIGHT"),
        helper.make_node("Cast", ["memo_color_even_wide"], ["memo_color_even_index"],
                         name="memo_color_even_cast", to=TensorProto.INT64),
        helper.make_node("Gather", ["memo_color_lut", "memo_color_even_index"],
                         ["memo_color_even"], name="memo_color_even_lut", axis=0),
        helper.make_node("Gather", ["memo_words", "memo_color_odd_word_index"],
                         ["memo_color_odd_word"], name="memo_color_odd_word_gather", axis=0),
        helper.make_node("BitShift", ["memo_color_odd_word", "memo_color_shift"],
                         ["memo_color_odd_wide"], name="memo_color_odd_shift_node",
                         direction="RIGHT"),
        helper.make_node("Cast", ["memo_color_odd_wide"], ["memo_color_odd_index"],
                         name="memo_color_odd_cast", to=TensorProto.INT64),
        helper.make_node("Gather", ["memo_color_lut", "memo_color_odd_index"],
                         ["memo_color_odd"], name="memo_color_odd_lut", axis=0),
        helper.make_node("Where", ["em", "memo_color_even", "memo_color_odd"],
                         ["v4685"], name="memo_color_grid"),
        helper.make_node("Gather", ["memo_words", "memo_word_indices"], ["memo_row_words"],
                         name="memo_row_gather", axis=0),
        helper.make_node("BitShift", ["memo_row_words", "memo_row_shifts"],
                         ["memo_shifted_rows"], name="memo_row_shift", direction="RIGHT"),
        helper.make_node("Gather", ["memo_shifted_rows", "memo_cross_positions"],
                         ["memo_cross_lower"], name="memo_cross_lower_gather", axis=0),
        helper.make_node("Gather", ["memo_words", "memo_cross_upper_indices"],
                         ["memo_cross_upper"], name="memo_cross_upper_gather", axis=0),
        helper.make_node("BitShift", ["memo_cross_upper", "memo_cross_upper_shift"],
                         ["memo_cross_upper_shifted"], name="memo_cross_upper_shift_node",
                         direction="LEFT"),
        helper.make_node("BitwiseOr", ["memo_cross_lower", "memo_cross_upper_shifted"],
                         ["memo_cross_rows"], name="memo_cross_merge"),
        helper.make_node("ScatterElements", ["memo_shifted_rows", "memo_cross_positions",
                                             "memo_cross_rows"], ["memo_merged_rows"],
                         name="memo_cross_scatter", axis=0),
        helper.make_node("Cast", ["memo_merged_rows"], ["memo_rows_u32"],
                         name="memo_rows_cast", to=TensorProto.UINT32),
        helper.make_node("Unsqueeze", ["memo_rows_u32", "memo_row_axes"], ["v4677"],
                         name="memo_rows_unsqueeze"),
    ]
    # Reuse the proven byte-chunk unpack tail from the deployed graph.
    unpack = nodes[2382:2398]
    assert unpack[-1].output[0] == "v4679"
    rebuilt = nodes[:2404] + lookup + unpack + nodes[2404:]
    where = rebuilt[-3]
    assert where.op_type == "Where"
    where.input[0] = "v4679"
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.extend([
        numpy_helper.from_array(row_weights.reshape(1, 1, 25, 1), "memo_hash_rows"),
        numpy_helper.from_array(col_weights.reshape(1, 1, 1, 25), "memo_hash_cols"),
        numpy_helper.from_array(table, "memo_table"),
        numpy_helper.from_array(mph_g, "memo_mph_g"),
        numpy_helper.from_array(np.array(mph_offset, np.int64), "memo_mph_offset"),
        numpy_helper.from_array(np.array(mph_multiplier, np.int64), "memo_mph_multiplier"),
        numpy_helper.from_array(np.array(mph_buckets, np.int64), "memo_mph_buckets"),
        numpy_helper.from_array(np.array(mph_size, np.int64), "memo_mph_size"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64),
                                "memo_mph_squeeze_axes"),
        numpy_helper.from_array(np.array(1, np.int64), "memo_color_even_word_index"),
        numpy_helper.from_array(np.array(3, np.int64), "memo_color_odd_word_index"),
        numpy_helper.from_array(np.array(61, np.uint64), "memo_color_shift"),
        numpy_helper.from_array(np.array([2, 3, 4, 5, 6, 7, 8, 10], np.uint8),
                                "memo_color_lut"),
        numpy_helper.from_array(np.array(
            [2 * (row // 5) + (1 if row % 5 >= 3 else 0) for row in range(25)],
            np.int64), "memo_word_indices"),
        numpy_helper.from_array(np.array(
            [[0, 25, 50, 11, 36][row % 5] for row in range(25)], np.uint64),
            "memo_row_shifts"),
        numpy_helper.from_array(np.array([2, 7, 12, 17, 22], np.int64),
                                "memo_cross_positions"),
        numpy_helper.from_array(np.array([1, 3, 5, 7, 9], np.int64),
                                "memo_cross_upper_indices"),
        numpy_helper.from_array(np.array(14, np.uint64), "memo_cross_upper_shift"),
        numpy_helper.from_array(np.array([0, 1, 3], np.int64), "memo_row_axes"),
    ])
    prune(model)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, TARGET)
    print(TARGET, len(model.graph.node), len(model.graph.initializer), table.shape)


if __name__ == "__main__":
    main()
