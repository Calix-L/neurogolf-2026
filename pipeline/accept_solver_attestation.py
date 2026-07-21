#!/usr/bin/env python3
"""Accept a solver-agent candidate without repeating its expensive stress run."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from local_scorer import score_onnx
import high_gain_gate as gate


ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("attestation", type=Path)
    args = parser.parse_args()
    row = json.loads(args.attestation.read_text())
    task = int(row["task"])
    candidate = (ROOT / row["path"]).resolve()
    baseline = gate.BASELINE_DIR / f"task{task:03d}.onnx"
    if digest(candidate) != row["sha256"]:
        raise SystemExit("candidate hash mismatch")
    if row.get("baseline_sha256") and digest(baseline) != row["baseline_sha256"]:
        raise SystemExit("baseline hash mismatch")
    if not (
        int(row["fixed_passed"]) == int(row["fixed_total"]) > 0
        and int(row["stress_examples"]) >= 1000
        and int(row["wrong"]) == 0
        and int(row["errors"]) == 0
    ):
        raise SystemExit("attestation is not a complete passing gate")
    examples = gate.fixed_examples(task)
    probe = next(value for item in examples if (value := gate.encode(item["input"])) is not None)
    base_score = score_onnx(str(baseline), probe)
    candidate_score = score_onnx(str(candidate), probe)
    if base_score["status"] != "ok" or candidate_score["status"] != "ok":
        raise SystemExit({"baseline": base_score, "candidate": candidate_score})
    if base_score["cost"] != int(row["baseline_cost"]):
        raise SystemExit("baseline cost mismatch")
    if candidate_score["cost"] != int(row["candidate_cost"]):
        raise SystemExit("candidate cost mismatch")
    gain = __import__("math").log(base_score["cost"] / candidate_score["cost"])
    if gain <= 0:
        raise SystemExit("candidate does not improve cost")
    with gate.LEDGER_LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = gate.load_ledger()
        ledger["accepted"][f"task{task:03d}"] = {
            "path": str(candidate.relative_to(ROOT)),
            "sha256": row["sha256"],
            "baseline_cost": base_score["cost"],
            "candidate_cost": candidate_score["cost"],
            "gain": gain,
            "fixed_examples": int(row["fixed_total"]),
            "arcgen_task": row["arcgen_task"],
            "stress_examples": int(row["stress_examples"]),
            "stress_seed": row["stress_seed"],
            "stress_mode": row.get("stress_mode", "truth"),
            "stress_attestation": str(args.attestation.resolve().relative_to(ROOT)),
        }
        ledger["cumulative_gain"] = gate.ledger_gain(ledger)
        ledger["projected_local_points"] = gate.BASELINE_LOCAL_POINTS + ledger["cumulative_gain"]
        ledger["ready_to_submit"] = ledger["cumulative_gain"] >= 2.0
        temporary = gate.LEDGER.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(ledger, indent=2) + "\n")
        temporary.replace(gate.LEDGER)
        fcntl.flock(lock, fcntl.LOCK_UN)
    print(f"accepted=task{task:03d} gain={gain:.12f}")
    print(f"cumulative_gain={ledger['cumulative_gain']:.12f}")
    print(f"remaining_to_submit={max(0.0, 2.0-ledger['cumulative_gain']):.12f}")


if __name__ == "__main__":
    main()
