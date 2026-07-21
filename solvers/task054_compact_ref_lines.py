#!/usr/bin/env python3
"""Compact task054's reference cleanup and line-mask renderer."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v179_pool" / "task054.onnx"
OUTPUT = Path(__file__).resolve().parent / "task054_compact_ref_lines.onnx"


def node(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], name=output, **attrs)


def build():
    model = onnx.load(SOURCE)
    old = list(model.graph.node)

    # The original safe_name_91 is the whole 7x7/8x8 search corner.  Once the
    # reference center is known, a 5x5 square is enough to cover the optional
    # 3x3 fill and the length-two axial arms.  ARC-GEN guarantees a radius-3
    # box exclusion around this standalone reference star.
    remove = {
        *(f"safe_name_{i}" for i in range(79, 94)),
        "vs_h_lines", "vs_v_lines", "vs_h_lines_u8", "vs_v_lines_u8",
        "safe_name_160", "safe_name_164",
        "safe_name_169", "safe_name_202", "safe_name_238", "safe_name_271",
        "safe_name_173_concat_cast", "safe_name_208_concat_cast",
        "safe_name_242_concat_cast", "safe_name_277_concat_cast",
        "safe_name_316",
    }

    out = []
    for original in old:
        if any(name in remove for name in original.output):
            continue
        n = onnx.NodeProto()
        n.CopyFrom(original)
        name = n.output[0] if n.output else ""

        if name == "safe_name_145":
            out.append(n)
            out.extend([
                node("Sub", ["safe_name_144", "safe_name_13"], "ref_r0"),
                node("Add", ["safe_name_144", "three_i64"], "ref_r1"),
                node("Sub", ["safe_name_145", "safe_name_13"], "ref_c0"),
                node("Add", ["safe_name_145", "three_i64"], "ref_c1"),
                node("GreaterOrEqual", ["safe_name_30", "ref_r0"], "ref_rows_ge"),
                node("Less", ["safe_name_30", "ref_r1"], "ref_rows_lt"),
                node("And", ["ref_rows_ge", "ref_rows_lt"], "ref_rows"),
                node("GreaterOrEqual", ["safe_name_31", "ref_c0"], "ref_cols_ge"),
                node("Less", ["safe_name_31", "ref_c1"], "ref_cols_lt"),
                node("And", ["ref_cols_ge", "ref_cols_lt"], "ref_cols"),
                node("And", ["ref_rows", "ref_cols"], "safe_name_91"),
                node("Where", ["safe_name_91", "safe_name_2", "safe_name_59"],
                     "safe_name_92"),
            ])
            continue

        # Carry the reference-mask probes as uint8 rows, then convert only the
        # final scalar flags to bool.  This avoids rematerializing safe_name_93.
        if name == "safe_name_154":
            n.input[0] = "safe_name_59"
            n.output[0] = "ref_probe_hrow_u8"
            n.name = n.output[0]
        elif name == "safe_name_155":
            n.input[0] = "ref_probe_hrow_u8"
            n.output[0] = "ref_probe_hscalar_u8"
            n.name = n.output[0]
        elif name == "safe_name_159":
            n.input[0] = "safe_name_59"
            n.output[0] = "ref_probe_hrow2_u8"
            n.name = n.output[0]
        elif name == "safe_name_162":
            n.input[0] = "safe_name_59"
            n.output[0] = "ref_probe_vrow_u8"
            n.name = n.output[0]
        elif name == "safe_name_163":
            n.input[0] = "ref_probe_vrow_u8"
            n.output[0] = "ref_probe_vscalar_u8"
            n.name = n.output[0]
        elif name == "safe_name_166":
            n.input[0] = "ref_probe_hrow2_u8"
            n.input[1] = "ref_c0"
            n.output[0] = "ref_probe_hflag_u8"
            n.name = n.output[0]
        elif name == "safe_name_161":
            n.input[0] = "ref_r0"
        elif name == "safe_name_320":
            n.input[0] = "safe_name_91"
        elif name == "safe_name_168" or name == "safe_name_237":
            for attr in n.attribute:
                if attr.name == "axes":
                    del attr.ints[:]
                    attr.ints.extend([1, 3])
                elif attr.name == "keepdims":
                    attr.i = 0
        elif name in {"safe_name_170", "safe_name_203", "safe_name_239", "safe_name_272"}:
            # The preceding row projection is [1,30], so ArgMax can emit the
            # final [1] Gather index directly without an extra scalar Reshape.
            source_for = {
                "safe_name_170": "safe_name_168",
                "safe_name_203": "safe_name_168",
                "safe_name_239": "safe_name_237",
                "safe_name_272": "safe_name_237",
            }
            select_last = name in {"safe_name_203", "safe_name_272"}
            n = node("ArgMax", [source_for[name]], name, axis=1, keepdims=0,
                     select_last_index=int(select_last))

        out.append(n)

        if name == "safe_name_155":
            out.append(node("Greater", ["ref_probe_hscalar_u8", "safe_name_2"],
                            "safe_name_155"))
        elif name == "safe_name_163":
            out.append(node("Greater", ["ref_probe_vscalar_u8", "safe_name_2"],
                            "safe_name_163"))
        elif name == "safe_name_166":
            out.append(node("Greater", ["ref_probe_hflag_u8", "safe_name_2"],
                            "safe_name_166"))
        elif name == "vs_v_enabled":
            # Fuse each full 4x30 boolean enable mask and its uint8 Cast.
            out.extend([
                node("Cast", ["vs_h_enabled"], "vs_h_enabled_u8", to=TensorProto.UINT8),
                node("Cast", ["vs_v_enabled"], "vs_v_enabled_u8", to=TensorProto.UINT8),
                node("Where", ["vs_h_domain", "vs_h_enabled_u8", "safe_name_2"],
                     "vs_h_lines_u8"),
                node("Where", ["vs_v_domain", "vs_v_enabled_u8", "safe_name_2"],
                     "vs_v_lines_u8"),
            ])
        elif name == "safe_name_311":
            # vs_cols4 differs from the old fourth raw column only when the
            # fourth marker slot is disabled; its update mask is then zero.
            out.append(node("Cast", ["vs_cols4"], "safe_name_316",
                            to=TensorProto.INT32))

    del model.graph.node[:]
    model.graph.node.extend(out)

    model.graph.initializer.append(
        numpy_helper.from_array(np.array([3], dtype=np.int64), name="three_i64"))

    used = {name for n in out for name in n.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
