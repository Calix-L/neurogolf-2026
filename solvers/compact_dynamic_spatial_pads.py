"""Compact dynamic rank-4 spatial Pad vectors to opset-18 axes=[2,3]."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from opt_common import fast_cost


ROOT = Path(__file__).resolve().parents[1]


def build(source: Path) -> tuple[onnx.ModelProto, int]:
    original = onnx.load(source)
    model = onnx.version_converter.convert_version(original, 18)
    producers = {out: node for node in model.graph.node for out in node.output}
    initializers = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    axes_name = "compact_spatial_pad_axes"
    model.graph.initializer.append(
        numpy_helper.from_array(np.asarray([2, 3], np.int64), axes_name)
    )
    compact_names: set[str] = set()
    changed = 0
    for pad in model.graph.node:
        if pad.op_type != "Pad" or len(pad.input) < 2 or len(pad.input) >= 4:
            continue
        producer = producers.get(pad.input[1])
        cast = producer if producer and producer.op_type == "Cast" else None
        concat = producers.get(cast.input[0]) if cast else producer
        if concat is None or concat.op_type != "Concat":
            continue
        kept = []
        removed_values = 0
        for name in concat.input:
            value = initializers.get(name)
            if value is not None and np.all(value == 0):
                removed_values += int(value.size)
            else:
                kept.append(name)
        # The targeted form is a full rank-4 vector.  Some graphs store six
        # leading zeros followed by bottom/right; retain two spatial begin
        # zeros and remove only the four N/C entries.
        if removed_values == 6 and len(kept) == 2:
            zero_name = "compact_spatial_begin_zeros"
            if zero_name not in initializers:
                zero_item = numpy_helper.from_array(np.zeros(2, np.int64), zero_name)
                model.graph.initializer.append(zero_item)
                initializers[zero_name] = np.zeros(2, np.int64)
            kept.insert(0, zero_name)
            removed_values = 4
        if removed_values != 4 or len(kept) not in (2, 3, 4):
            continue
        concat.input[:] = kept
        while len(pad.input) < 3:
            pad.input.append("")
        pad.input.append(axes_name)
        compact_names.add(concat.output[0])
        if cast:
            compact_names.add(cast.output[0])
        changed += 1

    if not changed:
        raise RuntimeError("no eligible dynamic spatial Pad was found")
    for value_info in model.graph.value_info:
        if value_info.name in compact_names:
            shape = value_info.type.tensor_type.shape
            del shape.dim[:]
            shape.dim.add().dim_value = 4
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model, changed


if __name__ == "__main__":
    out_dir = ROOT / "solvers_compact_dynamic_spatial_pads"
    out_dir.mkdir(exist_ok=True)
    for task in (14, 91, 117, 250, 310, 370):
        source = ROOT / "tmp_v56" / f"task{task:03d}.onnx"
        output = out_dir / source.name
        model, count = build(source)
        onnx.save(model, output)
        print(source.stem, count, fast_cost(source.read_bytes()), fast_cost(output.read_bytes()))
