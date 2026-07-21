#!/usr/bin/env python3
"""Search two-stage replacements for task187's three horizontal lifts."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "solvers_agent_task187_fast" / "task187_serial_bytes.onnx"
OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

# (shift initializer, matching open-run mask)
DIST = {
    1: ("safe_name_2", "safe_name_37"),
    2: ("safe_name_3", "safe_name_40"),
    4: ("safe_name_4", "safe_name_42"),
    8: ("safe_name_5", "safe_name_44"),
}


def clean(model):
    del model.graph.value_info[:]
    used = {name for node in model.graph.node for name in node.input}
    keep = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep)


for prefix, indices in (("ha", (28, 31, 34)), ("hb", (62, 65, 68))):
    for a in DIST:
        for b in DIST:
            model = onnx.load(BASE)
            nodes = list(model.graph.node)
            # Remove the third lift, and retarget the first two lift/mask pairs.
            drop = set(range(indices[2], indices[2] + 3))
            old_final = nodes[indices[2] + 2].output[0]
            replacement = nodes[indices[1] + 2].output[0]
            for idx, dist in zip(indices[:2], (a, b)):
                shift, mask = DIST[dist]
                nodes[idx].input[1] = shift
                nodes[idx + 1].input[0] = mask
            kept = []
            for idx, node in enumerate(nodes):
                if idx in drop:
                    continue
                for slot, name in enumerate(node.input):
                    if name == old_final:
                        node.input[slot] = replacement
                kept.append(node)
            del model.graph.node[:]
            model.graph.node.extend(kept)
            clean(model)
            target = OUT / f"task187_{prefix}_{a}_{b}.onnx"
            onnx.checker.check_model(model, full_check=True)
            onnx.save(model, target)
