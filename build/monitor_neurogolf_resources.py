#!/usr/bin/env python3
"""Incremental Kaggle NeuroGolf resource monitor.

The token is accepted only through KAGGLE_API_TOKEN.  The state file contains
public metadata and content hashes, never credentials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import httpx


ROOT = Path(__file__).resolve().parent
SKILL = Path("/home/jovyan/.codex/skills/nvidia-kaggle-skill")
sys.path.insert(0, str(SKILL / "scripts"))

from discussions.discussion_client import DiscussionClient  # noqa: E402
from kernels.kaggle_client import KaggleKernelClient  # noqa: E402


API = "https://www.kaggle.com/api/v1"
TRACKED = ("haonanzhengh/neurogolf-v9-models",)
WATCH_USERS = ("zealous9230", "loinkka")
WATCH_TERMS = ("neurogolf", "7957", "8100", "8200")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def iso(value) -> str | None:
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def dataset_list(client: httpx.Client, **params) -> list[dict]:
    response = client.get(f"{API}/datasets/list", params=params)
    response.raise_for_status()
    body = response.json()
    return body if isinstance(body, list) else body.get("datasets", [])


def download_dataset(client: httpx.Client, ref: str, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with client.stream("GET", f"{API}/datasets/download/{ref}") as response:
        response.raise_for_status()
        with destination.open("wb") as stream:
            for chunk in response.iter_bytes():
                h.update(chunk)
                stream.write(chunk)
    return h.hexdigest()


def inspect_zip(path: Path) -> dict:
    model_hash = hashlib.sha256()
    unsafe = []
    onnx = []
    total_uncompressed = 0
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        for info in infos:
            name = PurePosixPath(info.filename)
            mode = (info.external_attr >> 16) & 0o170000
            total_uncompressed += info.file_size
            if name.is_absolute() or ".." in name.parts or mode == 0o120000:
                unsafe.append(info.filename)
            if info.filename.lower().endswith(".onnx"):
                onnx.append(info.filename)
        if not unsafe:
            for name in sorted(onnx):
                model_hash.update(name.encode() + b"\0")
                model_hash.update(hashlib.sha256(archive.read(name)).digest())
    return {
        "entries": len(infos),
        "onnx": len(onnx),
        "unsafe": unsafe[:20],
        "uncompressed_bytes": total_uncompressed,
        "modelset_sha256": model_hash.hexdigest() if not unsafe else None,
    }


def archive_new_bundle(client: httpx.Client, ref: str, updated: str) -> dict:
    tag = slug(updated.replace("+00:00", "Z"))
    destination = ROOT / "external" / "kaggle_monitor" / slug(ref) / tag
    source = destination / "source.zip"
    if not source.exists():
        zip_sha = download_dataset(client, ref, source)
    else:
        zip_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    info = inspect_zip(source)
    info.update({"zip_sha256": zip_sha, "path": str(destination.relative_to(ROOT))})
    if info["unsafe"] or info["uncompressed_bytes"] > 1_000_000_000:
        info["status"] = "rejected"
        return info
    extracted = destination / "extracted"
    if not extracted.exists():
        extracted.mkdir(parents=True)
        with zipfile.ZipFile(source) as archive:
            archive.extractall(extracted)
    info["status"] = "extracted"
    if info["onnx"] >= 400:
        baseline = ROOT / "tmp_v222_pool"
        if not baseline.exists():
            baseline = ROOT / "tmp_v221_pool"
        prefix = ROOT / f"audit_monitor_{slug(ref)}_{tag}_vs_current"
        command = [
            str(ROOT / ".venv-ort124" / "bin" / "python"),
            str(ROOT / "audit_candidates.py"),
            "--baseline", str(baseline),
            "--scan-root", str(extracted),
            "--workers", "16",
            "--static-ratio", "1.10",
            "--changed-baseline-only",
            "--output-prefix", str(prefix),
        ]
        run = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        info["audit_exit_code"] = run.returncode
        info["audit"] = str(prefix.relative_to(ROOT)) + ".json"
        info["audit_tail"] = (run.stdout + run.stderr).splitlines()[-8:]
    return info


def snapshot(state: dict) -> tuple[dict, list[dict]]:
    token = os.environ.get("KAGGLE_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    events = []
    with httpx.Client(headers=headers, follow_redirects=True, timeout=45.0) as client:
        rows = []
        for term in WATCH_TERMS:
            rows.extend(dataset_list(client, search=term, sortBy="updated", page=1, pageSize=100))
        for user in WATCH_USERS:
            rows.extend(dataset_list(client, user=user, sortBy="updated", page=1, pageSize=100))
        by_ref = {row.get("ref", ""): row for row in rows}
        datasets = {
            ref: {
                "title": row.get("title"),
                "lastUpdated": row.get("lastUpdated"),
                "totalBytes": row.get("totalBytes"),
            }
            for ref, row in sorted(by_ref.items()) if ref
        }

        # Content-hash the two leading model resources each round. They are
        # small, and this catches silent content changes under stable metadata.
        hashes = {}
        with tempfile.TemporaryDirectory(prefix="neurogolf-monitor-") as temp:
            for ref in TRACKED:
                path = Path(temp) / f"{slug(ref)}.zip"
                try:
                    hashes[ref] = {
                        "zip_sha256": download_dataset(client, ref, path),
                        **inspect_zip(path),
                    }
                except Exception as exc:
                    hashes[ref] = {"error": type(exc).__name__}

        old_datasets = state.get("datasets", {})
        old_hashes = state.get("hashes", {})
        for ref, row in datasets.items():
            old = old_datasets.get(ref)
            if old is None and state:
                events.append({"kind": "new_dataset", "ref": ref, "metadata": row})
            elif old and old != row:
                events.append({"kind": "dataset_updated", "ref": ref, "before": old, "after": row})
        for ref, row in hashes.items():
            old = old_hashes.get(ref)
            if old and old.get("zip_sha256") != row.get("zip_sha256"):
                events.append({"kind": "dataset_sha_changed", "ref": ref, "before": old, "after": row})

        changed_refs = {event["ref"] for event in events if event["kind"].startswith("dataset_")}
        for ref in sorted(changed_refs):
            row = datasets.get(ref, {})
            title = str(row.get("title", "")).lower()
            release_text = (ref + " " + title).lower()
            # Numeric searches are alert-only because bare scores match many
            # unrelated large datasets.  Auto-download only competition-named
            # resources or anything published by the announced release user.
            if "neurogolf" in release_text or ref.startswith("loinkka/"):
                try:
                    bundle = archive_new_bundle(client, ref, row.get("lastUpdated") or utcnow())
                    events.append({"kind": "bundle_archived", "ref": ref, "bundle": bundle})
                except Exception as exc:
                    events.append({"kind": "bundle_archive_error", "ref": ref, "error": repr(exc)})

    # A transient failure in one Kaggle endpoint must not suppress successful
    # dataset/discussion checks from the same round.  Preserve the previous
    # snapshot for a failed source so it also cannot emit false deletion/new
    # events when that source recovers.
    kernels = list(state.get("kernels", []))
    discussions = list(state.get("discussions", []))
    if token:
        try:
            kernel_client = KaggleKernelClient(max_retries=1, retry_delay=1)
            kernels = [
                {
                    "ref": row.ref,
                    "title": row.title,
                    "last_run_time": iso(row.last_run_time),
                    "votes": row.total_votes,
                }
                for row in kernel_client.list_kernels(
                    competition="neurogolf-2026", sort_by="dateRun", page_size=100, max_pages=1
                )
            ]
            kernels.sort(key=lambda row: row.get("last_run_time") or "", reverse=True)
        except Exception as exc:
            events.append({"kind": "monitor_source_error", "source": "kernels", "error": repr(exc)})

        try:
            with DiscussionClient(max_retries=1, retry_delay=1) as discussion_client:
                discussion_rows = discussion_client.list_discussions(
                    "neurogolf-2026", sort_by="updated", page_size=100, max_pages=1
                )
            discussions = [
                {
                    "id": row.discussion_id,
                    "title": row.title,
                    "author": row.author_username,
                    "updated_at": iso(row.updated_at),
                    "votes": row.votes,
                }
                for row in discussion_rows
            ]
            discussions.sort(key=lambda row: row.get("updated_at") or "", reverse=True)
        except Exception as exc:
            events.append({"kind": "monitor_source_error", "source": "discussions", "error": repr(exc)})

    old_kernel = {row["ref"]: row for row in state.get("kernels", [])}
    old_discussion = {row["id"]: row for row in state.get("discussions", [])}
    if state:
        for row in kernels:
            old = old_kernel.get(row["ref"])
            if old is None or old.get("last_run_time") != row.get("last_run_time"):
                events.append({"kind": "kernel_new_or_rerun", "kernel": row})
        for row in discussions:
            old = old_discussion.get(row["id"])
            if old is None or old.get("updated_at") != row.get("updated_at"):
                events.append({"kind": "discussion_new_or_updated", "discussion": row})

    return {
        "checked_at": utcnow(),
        "datasets": datasets,
        "hashes": hashes,
        "kernels": kernels,
        "discussions": discussions,
    }, events


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, default=ROOT / "external" / "kaggle_monitor" / "state.json")
    parser.add_argument("--event-log", type=Path,
                        default=ROOT / "external" / "kaggle_monitor" / "events.jsonl")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval", type=int, default=240)
    args = parser.parse_args()
    args.state.parent.mkdir(parents=True, exist_ok=True)
    while True:
        old = json.loads(args.state.read_text()) if args.state.exists() else {}
        try:
            new, events = snapshot(old)
            args.state.write_text(json.dumps(new, indent=2, ensure_ascii=False) + "\n")
            if not old:
                print(json.dumps({"kind": "monitor_initialized", "checked_at": new["checked_at"]}))
            if events:
                args.event_log.parent.mkdir(parents=True, exist_ok=True)
                with args.event_log.open("a", encoding="utf-8") as log:
                    for event in events:
                        line = json.dumps({"observed_at": new["checked_at"], **event}, ensure_ascii=False)
                        log.write(line + "\n")
                        print(line, flush=True)
        except Exception as exc:
            print(json.dumps({"kind": "monitor_error", "checked_at": utcnow(), "error": repr(exc)}), flush=True)
        if not args.loop:
            break
        # Avoid a single long blocking sleep so the supervising agent can poll.
        remaining = max(30, min(args.interval, 300))
        while remaining:
            pause = min(55, remaining)
            time.sleep(pause)
            remaining -= pause


if __name__ == "__main__":
    main()
