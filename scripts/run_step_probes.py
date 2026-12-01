"""Midpoint (or N-point) step-coach probes for recorded tasks.

UI-scoped inputs: REFERENCE frames for only the current checklist step,
EXECUTION frames from the recent window ending at the probe time.

    .venv/bin/python scripts/run_step_probes.py --task toilet --workers 4
    .venv/bin/python scripts/run_step_probes.py --task sim,battery,cpr --points 1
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

from clean_toilet import SPEC as TOILET  # noqa: E402
from make_strawberry_smoothie import SPEC as SMOOTHIE  # noqa: E402
from perform_cpr import SPEC as CPR  # noqa: E402
from replace_battery import SPEC as BATTERY  # noqa: E402
from replace_simcard import SPEC as SIM  # noqa: E402
from run_vlm_grid import equally_spaced_cuts  # noqa: E402
from src.guideme.offline_vlm import video_duration_s  # noqa: E402
from src.guideme.step_coach import check_step  # noqa: E402
from src.guideme.step_frames import load_reference_steps, sample_window_jpegs  # noqa: E402

COIN_JSON = REPO / "data" / "raw" / "COIN.json"

TASKS = {
    "cpr": {
        "spec": CPR,
        "reference": CPR.recording_dir().parent / "reference.mp4",
        "reference_csv": REPO / "data/annotations/reference/PerformCPR/reference.csv",
        "coin_id": None,
        "out_stem": "cpr_step_probes",
    },
    "toilet": {
        "spec": TOILET,
        "reference": REPO / "data/videos/CleanToilet/used/d2gMl6jwEEc.mp4",
        "reference_csv": None,
        "coin_id": "d2gMl6jwEEc",
        "out_stem": "toilet_step_probes",
    },
    "sim": {
        "spec": SIM,
        "reference": REPO / "data/videos/ReplaceSIMCard/used/0b6joFdBwUw.mp4",
        "reference_csv": None,
        "coin_id": "0b6joFdBwUw",
        "out_stem": "sim_step_probes",
    },
    "battery": {
        "spec": BATTERY,
        "reference": REPO / "data/videos/ReplaceBatteryOnTVControl/used/ROGBQhc9tCs.mp4",
        "reference_csv": None,
        "coin_id": "ROGBQhc9tCs",
        "out_stem": "battery_step_probes",
    },
    "smoothie": {
        "spec": SMOOTHIE,
        "reference": REPO / "data/videos/MakeStrawberrySmoothie/reference.mp4",
        "reference_csv": REPO / "data/annotations/reference/MakeStrawberrySmoothie/reference.csv",
        "coin_id": None,
        "out_stem": "smoothie_step_probes",
    },
}


def output_dir_name(
    stem: str,
    temperature: float | None,
    reasoning_effort: str = "low",
    suffix: str = "",
) -> str:
    name = stem
    if reasoning_effort != "low":
        name = f"{name}_{reasoning_effort}"
    if temperature is not None:
        text = f"{temperature:g}".replace(".", "p")
        name = f"{name}_t{text}"
    if suffix:
        name = f"{name}_{suffix}"
    return name


def _api_key() -> str:
    key = os.environ.get("VLM_API_KEY")
    if not key:
        key = dotenv_values(REPO / ".env", interpolate=False).get("VLM_API_KEY")
    if not isinstance(key, str) or not key.strip():
        raise SystemExit("Set VLM_API_KEY in the environment or .env")
    return key.strip()


def load_coin_reference_steps(coin_id: str) -> list[dict]:
    database = json.loads(COIN_JSON.read_text())["database"]
    info = database[coin_id]
    rows = []
    for index, step in enumerate(info["annotation"], start=1):
        start_s, end_s = (float(value) for value in step["segment"])
        rows.append({
            "index": index,
            "label": str(step["label"]).strip(),
            "start_s": start_s,
            "end_s": end_s,
            "step_id": f"s{index:03d}",
        })
    return rows


def execution_cursor(video: dict, step_index: int) -> float:
    prev_end = 0.0
    for step in sorted(video["steps"], key=lambda row: int(row["index"])):
        if int(step["index"]) >= step_index:
            break
        if step["end"] is not None:
            prev_end = float(step["end"])
    return prev_end


def build_jobs(annotations_path: Path, files: tuple[str, ...] | None, points: int) -> list[dict]:
    payload = json.loads(annotations_path.read_text())
    by_file = {video["file"]: video for video in payload["videos"]}
    names = list(files) if files else [video["file"] for video in payload["videos"]]
    missing = [name for name in names if name not in by_file]
    if missing:
        raise SystemExit(f"Unknown recordings in {annotations_path.name}: {missing}")
    jobs = []
    for name in names:
        video = by_file[name]
        for step in sorted(video["steps"], key=lambda row: int(row["index"])):
            index = int(step["index"])
            cursor = execution_cursor(video, index)
            try:
                cuts = equally_spaced_cuts(video, index, points)
            except ValueError:
                continue
            for point_i, end_s in enumerate(cuts, start=1):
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


def _execution_path(spec, filename: str, args: argparse.Namespace) -> Path:
    if args.execution_dir is not None:
        return Path(args.execution_dir) / spec.task / spec.recording_dirname / filename
    return spec.recording_dir() / filename


def output_path(root: Path, job: dict) -> Path:
    stem = Path(job["file"]).stem.replace(" ", "_")
    return root / f"{stem}_s{job['test_step']}_p{job['point']}.json"


def run_job(
    client: httpx.Client,
    *,
    job: dict,
    task: str,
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
    temperature: float | None,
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
        "task": task,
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
        "temperature": temperature,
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
        temperature=temperature,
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


def run_task(task: str, args: argparse.Namespace) -> tuple[int, int, int]:
    cfg = TASKS[task]
    spec = cfg["spec"]
    reference = Path(cfg["reference"]).resolve(strict=True)
    if cfg["reference_csv"] is not None:
        ref_steps = load_reference_steps(
            cfg["reference_csv"], video_duration_s=video_duration_s(reference),
        )
    else:
        ref_steps = load_coin_reference_steps(cfg["coin_id"])

    print(f"[{task}] prefetching {len(ref_steps)} reference steps…", flush=True)
    reference_cache = {
        step["index"]: sample_window_jpegs(
            reference, step["start_s"], step["end_s"],
            fps=args.fps, max_side=args.max_side, max_frames=args.max_frames,
        )
        for step in ref_steps
    }
    payload = json.loads(spec.annotations_path().read_text())
    available = [
        video["file"]
        for video in payload["videos"]
        if _execution_path(spec, video["file"], args).exists()
    ]
    if args.files:
        wanted = set(args.files)
        available = [name for name in available if name in wanted]
        missing = sorted(wanted - set(available))
        if missing:
            raise SystemExit(f"[{task}] missing executions: {missing}")
    files = tuple(available) if available else None
    jobs = build_jobs(spec.annotations_path(), files, args.points)
    out_dir = (
        args.output_root
        / output_dir_name(
            cfg["out_stem"],
            args.temperature,
            args.reasoning_effort,
            args.output_suffix,
        )
    ).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    done = skipped = failed = 0
    for job in jobs:
        path = output_path(out_dir, job)
        if path.exists():
            skipped += 1
            print(f"[{task}] exists {path.name}", flush=True)
            continue
        pending.append((job, path))

    print(
        f"[{task}] {len(jobs)} probes, {len(pending)} to run, workers={args.workers}",
        flush=True,
    )

    def worker(item):
        job, path = item
        try:
            with httpx.Client(
                base_url=args.base_url.rstrip("/") + "/",
                headers={"Authorization": f"Bearer {_api_key()}"},
                timeout=httpx.Timeout(30.0, read=600.0),
            ) as client:
                return run_job(
                    client,
                    job=job,
                    task=task,
                    reference_steps=ref_steps,
                    reference_cache=reference_cache,
                    execution_path=_execution_path(spec, job["file"], args),
                    out=path,
                    model=args.model,
                    reasoning_effort=args.reasoning_effort,
                    fps=args.fps,
                    recent_window_s=args.recent_window,
                    max_side=args.max_side,
                    max_frames=args.max_frames,
                    dry_run=args.dry_run,
                    temperature=args.temperature,
                )
        except Exception as error:
            report = {
                "schema_version": 1,
                "kind": "step_coach_probe",
                "task": task,
                "file": job["file"],
                "outcome": job["outcome"],
                "test_step": job["test_step"],
                "point": job["point"],
                "temperature": args.temperature,
                "status": "error",
                "error": {"type": type(error).__name__, "message": str(error)[:500]},
            }
            path.write_text(json.dumps(report, indent=2) + "\n")
            return path.name, "error"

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
            print(f"[{task}] ok {name}", flush=True)
        else:
            failed += 1
            print(f"[{task}] {status} {name}", flush=True)
    print(
        f"[{task}] finished ok={done} skipped={skipped} failed={failed} dir={out_dir}",
        flush=True,
    )
    return done, skipped, failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", required=True,
        help="Comma-separated: cpr,toilet,sim,battery,smoothie",
    )
    parser.add_argument("--files", nargs="+", help="Restrict to these recording filenames")
    parser.add_argument("--points", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--recent-window", type=float, default=12.0)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="Sampling temperature 0–2. Omit for the model default (prior runs).",
    )
    parser.add_argument("--model", default="gemini/gemini-4-argon")
    parser.add_argument("--base-url", default="https://ai-gateway.andrew.cmu.edu/v1/")
    parser.add_argument(
        "--output-root", type=Path, default=REPO / "data" / "prepared",
    )
    parser.add_argument(
        "--execution-dir",
        type=Path,
        default=None,
        help="Root whose {task}/recorded/{file} replaces the original executions.",
    )
    parser.add_argument(
        "--output-suffix",
        default="",
        help="Appended to the probe directory name (e.g. lowqual, dark).",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--max-frames", type=int, default=48)
    args = parser.parse_args(argv)

    tasks = [name.strip() for name in args.task.split(",") if name.strip()]
    unknown = [name for name in tasks if name not in TASKS]
    if unknown:
        parser.error(f"unknown task(s): {unknown}; choose from {sorted(TASKS)}")
    if type(args.workers) is not int or args.workers < 1:
        parser.error("--workers must be a positive integer")
    if type(args.points) is not int or args.points < 1:
        parser.error("--points must be a positive integer")
    if args.temperature is not None and not (0 <= args.temperature <= 2):
        parser.error("--temperature must be between 0 and 2")

    total_failed = 0
    for task in tasks:
        _, _, failed = run_task(task, args)
        total_failed += failed
    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
