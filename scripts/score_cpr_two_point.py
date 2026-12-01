"""Summarize CPR two-point offline VLM cuts (scripts/run_vlm_grid.py --cpr-two-point)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from coin_tasks import PREPARED_DIR  # noqa: E402
from perform_cpr import SPEC as CPR  # noqa: E402
from run_vlm_grid import cpr_two_point_cases, output_path  # noqa: E402


def step_id(index: int) -> str:
    return f"s{index:03d}"


def prediction_steps(report: dict) -> list[dict] | None:
    result = report.get("result") or {}
    prediction = result.get("prediction")
    if not isinstance(prediction, dict):
        return None
    steps = prediction.get("steps")
    return steps if isinstance(steps, list) else None


def flagged_steps(steps: list[dict]) -> set[str]:
    return {
        row["reference_step_id"]
        for row in steps
        if isinstance(row, dict) and row.get("deviation") == "yes"
    }


def catch_ids(case: dict) -> set[str]:
    """Steps that count as catching the annotated mistake."""
    if case["outcome"] != "incorrect":
        return set()
    dev = int(case["deviation_step"])
    ids = {step_id(dev)}
    # Same rule as report/final: stomach press can flag pulse or chest.
    if case["file"] == "cpr-incorrect3.mp4":
        ids.add(step_id(4))
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemini")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument(
        "--root", type=Path, default=PREPARED_DIR / "vlm_cpr_two_point",
    )
    parser.add_argument(
        "--files", nargs="+",
        help="Restrict to these recording filenames.",
    )
    args = parser.parse_args()
    cases = cpr_two_point_cases(files=tuple(args.files) if args.files else None)
    annotations = {
        video["file"]: video
        for video in json.loads(CPR.annotations_path().read_text())["videos"]
    }

    rows = []
    missing = 0
    for case in cases:
        path = output_path(args.model, args.fps, case, args.root)
        if not path.exists():
            missing += 1
            rows.append({**case, "status": "missing", "flags": [], "caught": False, "fp": False})
            continue
        report = json.loads(path.read_text())
        status = report.get("status")
        steps = prediction_steps(report)
        if status != "ok" or steps is None:
            rows.append({
                **case, "status": status or "bad", "flags": [], "caught": False, "fp": False,
                "summary": (report.get("result") or {}).get("prediction", {}).get("summary")
                if isinstance(report.get("result"), dict) else None,
            })
            continue
        flags = sorted(flagged_steps(steps))
        catch = catch_ids(case)
        caught = bool(catch & set(flags))
        # False positive: any flag on a correct recording, or flag off the mistake steps.
        if case["outcome"] == "correct":
            fp = bool(flags)
        else:
            fp = bool(set(flags) - catch)
        pred = report["result"]["prediction"]
        rows.append({
            **case,
            "status": "ok",
            "flags": flags,
            "caught": caught,
            "fp": fp,
            "current_step_id": pred.get("current_step_id"),
            "summary": pred.get("summary"),
            "latency_s": report.get("result", {}).get("latency_s"),
        })

    print(f"model={args.model} fps={args.fps:g} reports={len(rows) - missing}/{len(rows)} missing={missing}")
    print()
    print(f"{'file':22} {'out':9} {'s':>2} {'p':>2} {'t':>7} {'flags':20} {'catch':5} {'fp':3} status")
    for row in rows:
        flags = ",".join(row["flags"]) if row["flags"] else "-"
        print(
            f"{row['file']:22} {row['outcome']:9} {row['test_step']:2d} {row['point']:2d} "
            f"{row['execution_end_s']:7.3f} {flags:20} "
            f"{'Y' if row['caught'] else '-':5} {'Y' if row['fp'] else '-':3} {row['status']}"
        )

    ok = [row for row in rows if row["status"] == "ok"]
    correct = [row for row in ok if row["outcome"] == "correct"]
    incorrect = [row for row in ok if row["outcome"] == "incorrect"]
    # Per-recording catch if any query on that recording catches.
    by_file = {}
    for row in rows:
        by_file.setdefault(row["file"], []).append(row)

    print()
    print("Per-recording (any of the 8 cuts):")
    for file, group in by_file.items():
        video = annotations[file]
        usable = [row for row in group if row["status"] == "ok"]
        if video["outcome"] == "correct":
            fps = sum(1 for row in usable if row["fp"])
            print(f"  {file}: false-positive cuts {fps}/{len(usable)}")
        else:
            caught = any(row["caught"] for row in usable)
            print(
                f"  {file}: caught={'yes' if caught else 'no'} "
                f"(mistake={video.get('mistake')})"
            )

    if correct:
        print(f"\nCorrect cuts with any deviation flag: "
              f"{sum(1 for row in correct if row['fp'])}/{len(correct)}")
    if incorrect:
        # Query-level: only cuts whose test_step is a catch target.
        targets = [
            row for row in incorrect
            if step_id(row["test_step"]) in catch_ids(row)
        ]
        print(
            f"Incorrect target-step cuts that catch: "
            f"{sum(1 for row in targets if row['caught'])}/{len(targets)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
