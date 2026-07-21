#!/usr/bin/env python3
"""Build v6 from v5 with the audited UINT8 label/mask rewrites."""

import hashlib, json, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent; SUB = ROOT / "submissions"
SRC = SUB / "submission_candidate_20260711_v5.zip"
SRC_MAN = SUB / "submission_candidate_20260711_v5_manifest.json"
OUT = SUB / "submission_candidate_20260711_v6.zip"
MAN = SUB / "submission_candidate_20260711_v6_manifest.json"
SPECS = {
    85: (ROOT / "solvers_task085_u8/task085.onnx", ROOT / "audit_task085_u8_ort124.json"),
    219: (ROOT / "solvers_task219_u8/task219.onnx", ROOT / "audit_task219_u8_ort124.json"),
    379: (ROOT / "solvers_task379_u8/task379.onnx", ROOT / "audit_task379_u8_ort124.json"),
}

def sha(b): return hashlib.sha256(b).hexdigest()

def main():
    previous = json.loads(SRC_MAN.read_text()); replacements = {}; rows = {}
    for task, (path, report) in SPECS.items():
        row = json.loads(report.read_text())["improvements"][0]; raw = path.read_bytes()
        assert row["task"] == task and sha(raw) == row["sha256"]
        replacements[f"task{task:03d}.onnx"] = raw; rows[task] = row
    with zipfile.ZipFile(SRC) as zin, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zout:
        assert zin.namelist() == [f"task{i:03d}.onnx" for i in range(1, 401)]
        for name in zin.namelist():
            info = zipfile.ZipInfo(name, (2026, 7, 11, 0, 0, 0)); info.compress_type = zipfile.ZIP_DEFLATED; info.external_attr = 0o644 << 16
            zout.writestr(info, replacements.get(name, zin.read(name)), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(OUT) as z:
        assert len(z.infolist()) == 400 and z.testzip() is None
        for name, raw in replacements.items(): assert z.read(name) == raw
    old = {x["task"]: x for x in previous["overrides"]}
    old_gain_219 = old[219]["gain"]
    for task, row in rows.items():
        old[task] = {"task": task, "cost": row["cost"], "gain": row["gain"], "sha256": row["sha256"]}
    delta = rows[85]["gain"] + rows[379]["gain"] + rows[219]["gain"] - old_gain_219
    changed = sorted(old)
    manifest = dict(previous)
    manifest.update({
        "archive": OUT.name, "archive_sha256": sha(OUT.read_bytes()),
        "candidate_local_points": previous["candidate_local_points"] + delta,
        "expected_local_gain": previous["expected_local_gain"] + delta,
        "unchanged_tasks": 400 - len(changed), "overrides": [old[k] for k in changed],
        "risk": {**previous["risk"], "tasks085_219_379": "low: exact integer/boolean UINT8 lowering; all public examples pass"},
        "validation": {**previous["validation"], "changed_models": changed,
                       "override_audits": previous["validation"]["override_audits"] +
                       ["audit_task085_u8_ort124.json", "audit_task219_u8_ort124.json", "audit_task379_u8_ort124.json"]},
        "submitted": False,
    })
    MAN.write_text(json.dumps(manifest, indent=2) + "\n")
    print(OUT, manifest["archive_sha256"])
    print("local_points", manifest["candidate_local_points"], "gain", manifest["expected_local_gain"])

if __name__ == "__main__": main()
