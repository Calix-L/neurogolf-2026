"""Build compact exterior-connectivity repairs for public task251."""
from pathlib import Path
import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "external/neurogolf7300/submission7300+" / "task251.onnx"

for depth in (1, 2, 3):
    model = onnx.load(SOURCE)
    graph = model.graph
    pad_index = next(i for i, node in enumerate(graph.node) if "fill30" in node.output)
    nodes = [
        helper.make_node("Sub", ["one_u8", "c2"], ["passable"]),
        helper.make_node("Cast", ["fill"], ["fill_u8"], to=TensorProto.UINT8),
        helper.make_node("Sub", ["passable", "fill_u8"], ["ext0"]),
    ]
    previous = "ext0"
    for step in range(1, depth + 1):
        pooled, clipped = f"extp{step}", f"ext{step}"
        nodes.extend([
            helper.make_node("MaxPool", [previous], [pooled], kernel_shape=[3, 3],
                             pads=[1, 1, 1, 1], strides=[1, 1]),
            helper.make_node("Min", [pooled, "passable"], [clipped]),
        ])
        previous = clipped
    nodes.extend([
        helper.make_node("Cast", [previous], ["exterior_bool"], to=TensorProto.BOOL),
        helper.make_node("Not", ["exterior_bool"], ["not_exterior"]),
        helper.make_node("And", ["fill", "not_exterior"], ["fill_repaired"]),
    ])
    for offset, node in enumerate(nodes):
        graph.node.insert(pad_index + offset, node)
    next(node for node in graph.node if "fill30" in node.output).input[0] = "fill_repaired"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, HERE / f"task251_repair_d{depth}.onnx")

# One wide pool is much cheaper than repeated barrier-clipped propagation.
# These are empirical probes: a wide window may jump a one-cell red wall, so
# both fixed and fresh truth gates must reject any unsafe radius.
for kernel in (5, 7):
    model = onnx.load(SOURCE)
    graph = model.graph
    pad_index = next(i for i, node in enumerate(graph.node) if "fill30" in node.output)
    radius = kernel // 2
    nodes = [
        helper.make_node("Sub", ["one_u8", "c2"], ["passable"]),
        helper.make_node("Cast", ["fill"], ["fill_u8"], to=TensorProto.UINT8),
        helper.make_node("Sub", ["passable", "fill_u8"], ["ext0"]),
        helper.make_node("MaxPool", ["ext0"], ["extp"], kernel_shape=[kernel, kernel],
                         pads=[radius, radius, radius, radius], strides=[1, 1]),
        helper.make_node("Min", ["extp", "passable"], ["ext"]),
        helper.make_node("Cast", ["ext"], ["exterior_bool"], to=TensorProto.BOOL),
        helper.make_node("Not", ["exterior_bool"], ["not_exterior"]),
        helper.make_node("And", ["fill", "not_exterior"], ["fill_repaired"]),
    ]
    for offset, node in enumerate(nodes):
        graph.node.insert(pad_index + offset, node)
    next(node for node in graph.node if "fill30" in node.output).input[0] = "fill_repaired"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, HERE / f"task251_repair_k{kernel}.onnx")

# Exact two-step repair with a cheaper exterior seed.  Wherever ``fill`` is
# true, c2 is necessarily zero, hence Where(fill, c2, passable) equals
# passable-Cast(fill) without materializing the 144-byte Cast output.
model = onnx.load(SOURCE)
graph = model.graph
pad_index = next(i for i, node in enumerate(graph.node) if "fill30" in node.output)
nodes = [
    helper.make_node("Sub", ["one_u8", "c2"], ["passable"]),
    helper.make_node("Where", ["fill", "c2", "passable"], ["ext0"]),
]
previous = "ext0"
for step in (1, 2):
    pooled, clipped = f"extp{step}", f"ext{step}"
    nodes.extend([
        helper.make_node("MaxPool", [previous], [pooled], kernel_shape=[3, 3],
                         pads=[1, 1, 1, 1], strides=[1, 1]),
        helper.make_node("Min", [pooled, "passable"], [clipped]),
    ])
    previous = clipped
nodes.extend([
    helper.make_node("Cast", [previous], ["exterior_bool"], to=TensorProto.BOOL),
    helper.make_node("Not", ["exterior_bool"], ["not_exterior"]),
    helper.make_node("And", ["fill", "not_exterior"], ["fill_repaired"]),
])
for offset, node in enumerate(nodes):
    graph.node.insert(pad_index + offset, node)
next(node for node in graph.node if "fill30" in node.output).input[0] = "fill_repaired"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, HERE / "task251_repair_d2_compact.onnx")

# Three propagation steps at the same cost as the compact two-step graph.
# The last clipped tensor is unnecessary: the result is consumed only where
# fill is true, and fill implies c2==0 (a passable destination).  Comparing the
# last pooled reach directly with c2 supplies the not-reached predicate there.
model = onnx.load(SOURCE)
graph = model.graph
pad_index = next(i for i, node in enumerate(graph.node) if "fill30" in node.output)
nodes = [
    helper.make_node("Sub", ["one_u8", "c2"], ["passable"]),
    helper.make_node("Where", ["fill", "c2", "passable"], ["ext0"]),
]
previous = "ext0"
for step in (1, 2):
    pooled, clipped = f"extp{step}", f"ext{step}"
    nodes.extend([
        helper.make_node("MaxPool", [previous], [pooled], kernel_shape=[3, 3],
                         pads=[1, 1, 1, 1], strides=[1, 1]),
        helper.make_node("Min", [pooled, "passable"], [clipped]),
    ])
    previous = clipped
nodes.extend([
    helper.make_node("MaxPool", [previous], ["extp3"], kernel_shape=[3, 3],
                     pads=[1, 1, 1, 1], strides=[1, 1]),
    helper.make_node("Equal", ["extp3", "c2"], ["not_reached_at_fill"]),
    helper.make_node("And", ["fill", "not_reached_at_fill"], ["fill_repaired"]),
])
for offset, node in enumerate(nodes):
    graph.node.insert(pad_index + offset, node)
next(node for node in graph.node if "fill30" in node.output).input[0] = "fill_repaired"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, HERE / "task251_repair_d3_compact.onnx")
