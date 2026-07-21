#!/usr/bin/env python3
"""Build a deterministic 400-model archive from a verified rolling ledger."""

import argparse
import datetime as dt
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUBMISSIONS = ROOT / "submissions"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-version", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--full-audit", required=True)
    parser.add_argument("--exclude-task", action="append", default=[], type=int)
    args = parser.parse_args()

    source_matches = sorted(SUBMISSIONS.glob(
        f"submission_candidate_*_{args.source_version}_manifest.json"
    ))
    if len(source_matches) != 1:
        raise SystemExit(
            f"expected exactly one manifest for {args.source_version}, found {source_matches}"
        )
    source_manifest_path = source_matches[0]
    source_manifest = json.loads(source_manifest_path.read_text())
    ledger = json.loads(args.ledger.read_text())
    excluded = {f"task{task:03d}" for task in args.exclude_task}
    accepted = {task: row for task, row in ledger["accepted"].items() if task not in excluded}
    expected_names = [f"task{task:03d}.onnx" for task in range(1, 401)]
    paths = [args.models / name for name in expected_names]
    assert all(path.is_file() for path in paths)
    assert len(list(args.models.glob("task*.onnx"))) == 400

    for task, row in accepted.items():
        raw = (args.models / f"{task}.onnx").read_bytes()
        assert sha256(raw) == row["sha256"]

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    output = SUBMISSIONS / f"submission_candidate_{stamp}_{args.version}.zip"
    manifest_path = SUBMISSIONS / f"submission_candidate_{stamp}_{args.version}_manifest.json"
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, path in zip(expected_names, paths):
            info = zipfile.ZipInfo(name, (2026, 7, 12, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(output) as archive:
        assert archive.namelist() == expected_names
        assert archive.testzip() is None
        for name, path in zip(expected_names, paths):
            assert sha256(archive.read(name)) == sha256(path.read_bytes())

    overrides = {row["task"]: dict(row) for row in source_manifest["overrides"]}
    for task_name, row in accepted.items():
        task = int(task_name.removeprefix("task"))
        prior_gain = overrides.get(task, {}).get("gain", 0.0)
        overrides[task] = {
            "task": task,
            "cost": row["candidate_cost"],
            "gain": prior_gain + row["gain"],
            "sha256": row["sha256"],
        }
    cumulative = sum(float(row["gain"]) for row in accepted.values())
    changed = sorted(overrides)
    manifest = dict(source_manifest)
    manifest.update({
        "archive": output.name,
        "archive_sha256": sha256(output.read_bytes()),
        "candidate_local_points": source_manifest["candidate_local_points"] + cumulative,
        "expected_local_gain": source_manifest["expected_local_gain"] + cumulative,
        "unchanged_tasks": 400 - len(changed),
        "overrides": [overrides[task] for task in changed],
        "risk": {**source_manifest["risk"], args.version: "rolling gate: fixed examples plus task-specific stress checks"},
        "validation": {
            **source_manifest["validation"],
            "changed_models": changed,
            "archive_entries": 400,
            "archive_test": "passed",
            "rolling_ledger": str(args.ledger),
            "full_audit": args.full_audit,
        },
        "submitted": False,
        "submission_ref": None,
        "submission_status": None,
        "public_score": None,
        "submitted_utc": None,
    })
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(output)
    print(manifest["archive_sha256"])
    print(f"local_points={manifest['candidate_local_points']:.12f}")


if __name__ == "__main__":
    main()
