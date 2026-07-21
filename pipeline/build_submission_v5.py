#!/usr/bin/env python3
"""Build the v5 candidate by adding the audited task090 rewrite to v4."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SUB = ROOT / "submissions"
SOURCE = SUB / "submission_candidate_20260711_v4.zip"
SOURCE_MANIFEST = SUB / "submission_candidate_20260711_v4_manifest.json"
OUTPUT = SUB / "submission_candidate_20260711_v5.zip"
MANIFEST = SUB / "submission_candidate_20260711_v5_manifest.json"
TASK090 = ROOT / "solvers" / "task090_v2_optimized.onnx"
AUDIT = ROOT / "legacy_solvers_audit_ort124.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    audit = json.loads(AUDIT.read_text())
    row = next(x for x in audit["improvements"] if x["task"] == 90)
    replacement = TASK090.read_bytes()
    assert sha256(replacement) == row["sha256"]

    with zipfile.ZipFile(SOURCE) as zin, zipfile.ZipFile(
        OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zout:
        names = zin.namelist()
        assert names == [f"task{i:03d}.onnx" for i in range(1, 401)]
        for name in names:
            data = replacement if name == "task090.onnx" else zin.read(name)
            info = zipfile.ZipInfo(name, date_time=(2026, 7, 11, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zout.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

    with zipfile.ZipFile(OUTPUT) as zf:
        assert zf.testzip() is None
        assert len(zf.infolist()) == 400
        assert sha256(zf.read("task090.onnx")) == row["sha256"]

    previous = json.loads(SOURCE_MANIFEST.read_text())
    archive_hash = sha256(OUTPUT.read_bytes())
    overrides = list(previous["overrides"])
    overrides.append({
        "task": 90,
        "cost": row["cost"],
        "gain": row["gain"],
        "sha256": row["sha256"],
    })
    changed = sorted(x["task"] for x in overrides)
    manifest = dict(previous)
    manifest.update({
        "archive": OUTPUT.name,
        "archive_sha256": archive_hash,
        "candidate_local_points": previous["candidate_local_points"] + row["gain"],
        "expected_local_gain": previous["expected_local_gain"] + row["gain"],
        "unchanged_tasks": 400 - len(changed),
        "overrides": overrides,
        "risk": {
            **previous["risk"],
            "task018": "moderate-low: 266 public examples pass and 3,200 fresh ARC-GEN samples were bit-identical to the Kaggle-verified baseline; rewrite still relies on a bounded-cardinality shortcut",
            "task090": "low: exact row-wise Slice/Cast/Split decomposition; all 267 public examples pass",
        },
        "validation": {
            **previous["validation"],
            "changed_models": changed,
            "override_audits": previous["validation"]["override_audits"]
            + ["legacy_solvers_audit_ort124.json", "stress_compare_arcgen.py: task018 3,200 samples, 0 differences"],
            "archive_entries": 400,
            "archive_test": "passed",
        },
        "submitted": False,
    })
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{OUTPUT} sha256={archive_hash}")
    print(f"local_points={manifest['candidate_local_points']:.12f} gain={manifest['expected_local_gain']:.12f}")


if __name__ == "__main__":
    main()
