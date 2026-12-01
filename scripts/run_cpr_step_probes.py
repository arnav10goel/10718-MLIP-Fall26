"""Two equally spaced step-coach probes per CPR step (UI-scoped inputs).

Each call matches the live step coach: REFERENCE frames for only the current
checklist step, EXECUTION frames from the recent window ending at the probe
time (after the previous execution step). Uses the CMU AI Gateway model.

Example:

    .venv/bin/python scripts/run_cpr_step_probes.py \\
      --files cpr-correct2.mp4 cpr-incorrect1.mp4 --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from dotenv import dotenv_values

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from perform_cpr import SPEC as CPR  # noqa: E402
from run_vlm_grid import equally_spaced_cuts  # noqa: E402
from src.guideme.offline_vlm import video_duration_s  # noqa: E402
from src.guideme.step_coach import check_step  # noqa: E402
from src.guideme.step_frames import load_reference_steps, sample_window_jpegs  # noqa: E402

DEFAULT_OUT = REPO / "data" / "prepared" / "cpr_step_probes"


def _api_key() -> str:
    key = os.environ.get("VLM_API_KEY")
    if not key:
        key = dotenv_values(REPO / ".env", interpolate=False).get("VLM_API_KEY")
    if not isinstance(key, str) or not key.strip():
        raise SystemExit("Set VLM_API_KEY in the environment or .env")
    return key.strip()


def execution_cursor(video: dict, step_index: int) -> float:
    """Execution time when the previous labeled step ended (0 if first)."""
    prev_end = 0.0
    for step in sorted(video["steps"], key=lambda row: int(row["index"])):
        if int(step["index"]) >= step_index:
            break
        if step["end"] is not None:
            prev_end = float(step["end"])
    return prev_end


def build_jobs(files: tuple[str, ...], points: int) -> list[dict]:
    payload = json.loads(CPR.annotations_path().read_text())
    by_file = {video["file"]: video for video in payload["videos"]}
    missing = [name for name in files if name not in by_file]
    if missing:
        raise SystemExit(f"Unknown CPR recordings: {missing}")
    jobs = []
    for name in files:
        video = by_file[name]
        for step in sorted(video["steps"], key=lambda row: int(row["index"])):
            index = int(step["index"])
            cursor = execution_cursor(video, index)
            for point_i, end_s in enumerate(equally_spaced_cuts(video, index, points), start=1):
                jobs.append({
                    "file": name,
                    "outcome": video["outcome"],
                    "mistake": video.get("mistake"),
                    "deviation_step": video.get("deviation_step"),
                    "test_step": index,
                    "point": point_i,
                    "points": points,
                    "execution_end_s": end_s,
                    "execution_cursor_s": cursor,
                })
    return jobs


def output_path(root: Path, job: dict) -> Path:
    stem = Path(job["file"]).stem
    return root / f"{stem}_s{job['test_step']}_p{job['point']}.json"


def run_job(
    client: httpx.Client,
    *,
    job: dict,
    reference_steps: list[dict],
    reference_cache: dict[int, list[dict]],
    execution_path: Path,
    out: Path,
    model: str,
    reasoning_effort: str,
    fps: float,
    recent_window_s: float,
    max_side: int,
    max_frames: int,
    dry_run: bool,
) -> tuple[str, str]:
    step = next(row for row in reference_steps if row["index"] == job["test_step"])
    check_source = float(job["execution_end_s"])
    cursor = float(job["execution_cursor_s"])
    window_start = max(cursor, check_source - recent_window_s)
    ref_frames = reference_cache[step["index"]]
    exe_frames = sample_window_jpegs(
        execution_path,
        window_start,
        check_source,
        fps=fps,
        max_side=max_side,
        max_frames=max_frames,
    )
    report = {
        "schema_version": 1,
        "kind": "step_coach_probe",
        "file": job["file"],
        "outcome": job["outcome"],
        "mistake": job["mistake"],
        "deviation_step": job["deviation_step"],
        "test_step": job["test_step"],
        "point": job["point"],
        "execution_end_s": check_source,
        "execution_window": [window_start, check_source],
        "reference_step": {
            "index": step["index"],
            "label": step["label"],
            "start_s": step["start_s"],
            "end_s": step["end_s"],
        },
        "reference_frames": len(ref_frames),
        "execution_frames": len(exe_frames),
        "model": model,
        "reasoning_effort": reasoning_effort,
        "fps": fps,
        "recent_window_s": recent_window_s,
    }
    if not ref_frames or not exe_frames:
        report["status"] = "empty_frames"
        out.write_text(json.dumps(report, indent=2) + "\n")
        return out.name, "empty_frames"
    if dry_run:
        report["status"] = "dry_run"
        out.write_text(json.dumps(report, indent=2) + "\n")
        return out.name, "dry_run"

    result = check_step(
        client,
        model=model,
        step=step,
        reference_frames=ref_frames,
        execution_frames=exe_frames,
        reasoning_effort=reasoning_effort,
    )
    report["status"] = "ok" if result["prediction"] is not None else "invalid_output"
    report["result"] = {
        "prediction": result["prediction"],
        "validation_error": result["validation_error"],
        "request_duration_s": result["request_duration_s"],
        "usage": result["usage"],
        "http_status": result["http_status"],
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    return out.name, report["status"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--files", nargs="+", default=["cpr-correct2.mp4", "cpr-incorrect1.mp4"],
        help="CPR recordings to probe (default: correct2 + incorrect1)",
    )
    parser.add_argument(
        "--points", type=int, default=1,
        help="Equally spaced interior probes per step (1 = midpoint).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--recent-window", type=float, default=12.0)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--model", default="gemini/gemini-4-argon")
    parser.add_argument("--base-url", default="https://ai-gateway.andrew.cmu.edu/v1/")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--max-frames", type=int, default=48)
    args = parser.parse_args(argv)

    reference = CPR.recording_dir().parent / "reference.mp4"
    annotations = REPO / "data/annotations/reference/PerformCPR/reference.csv"
    ref_steps = load_reference_steps(annotations, video_duration_s=video_duration_s(reference))
    reference_cache = {
        step["index"]: sample_window_jpegs(
            reference, step["start_s"], step["end_s"],
            fps=args.fps, max_side=args.max_side, max_frames=args.max_frames,
        )
        for step in ref_steps
    }
    jobs = build_jobs(tuple(args.files), args.points)
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    done = skipped = failed = 0
    for job in jobs:
        path = output_path(out_dir, job)
        if path.exists():
            skipped += 1
            print(f"exists {path.name}", flush=True)
            continue
        pending.append((job, path))

    print(
        f"{len(jobs)} probes, {len(pending)} to run, workers={args.workers}, "
        f"model={args.model}",
        flush=True,
    )

    def worker(item):
        job, path = item
        execution = CPR.recording_dir() / job["file"]
        with httpx.Client(
            base_url=args.base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {_api_key()}"},
            timeout=180.0,
        ) as client:
            return run_job(
                client,
                job=job,
                reference_steps=ref_steps,
                reference_cache=reference_cache,
                execution_path=execution,
                out=path,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                fps=args.fps,
                recent_window_s=args.recent_window,
                max_side=args.max_side,
                max_frames=args.max_frames,
                dry_run=args.dry_run,
            )

    if args.workers == 1:
        results = [worker(item) for item in pending]
    else:
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(worker, item) for item in pending]
            for future in as_completed(futures):
                results.append(future.result())

    for name, status in results:
        if status == "ok":
            done += 1
            print(f"ok {name}", flush=True)
        else:
            failed += 1
            print(f"{status} {name}", flush=True)

    print(
        f"finished ok={done} skipped={skipped} failed={failed} dir={out_dir}",
        flush=True,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
