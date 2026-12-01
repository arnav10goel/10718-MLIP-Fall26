"""Step-scoped GuideMe coach: one annotated reference step vs live execution window.

Only the current reference step frames and execution frames after the previous
step finished are sent to gemini/gemini-4-argon on the CMU AI Gateway.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.guideme.monitor_server import MonitorServer
from src.guideme.step_coach import REASONING_EFFORTS
from src.guideme.step_frames import load_reference_steps
from src.guideme.step_session import StepCoachSession


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="Correct reference MP4")
    parser.add_argument("--execution", required=True, help="Attempt / livestream MP4")
    parser.add_argument(
        "--annotations",
        default=str(REPO / "data/prepared/recorded_annotations.json"),
        help="Reference checklist CSV or recorded_annotations.json",
    )
    parser.add_argument(
        "--reference-file",
        help="Filename key inside JSON annotations (default: basename of --reference)",
    )
    parser.add_argument("--check-interval", type=float, default=5.0,
                        help="Seconds of media (actual video timeline) between launching checks. "
                             "Independent of wall-clock slowdown from --playback-rate.")
    parser.add_argument("--fps", type=float, default=5.0, help="Frame sample rate (default: 5)")
    parser.add_argument("--recent-window", type=float, default=12.0,
                        help="Max execution seconds sent per check within the current step")
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default="low",
                        help="Gateway reasoning_effort for latency/recall tradeoff")
    parser.add_argument("--model", default="gemini/gemini-4-argon")
    parser.add_argument("--base-url", default="https://ai-gateway.andrew.cmu.edu/v1/")
    parser.add_argument("--stop-at", type=float, help="Optional execution end time")
    parser.add_argument("--playback-rate", type=float, default=1.0,
                        help="Execution playback speed (0.1 = 10x slower wall clock)")
    parser.add_argument("--max-in-flight", type=int, default=3,
                        help="Parallel gateway checks (default: 3, like the original monitor)")
    parser.add_argument("--heartbeat-timeout", type=float, default=300.0,
                        help="Seconds without browser playback reports before failing (default: 300)")
    parser.add_argument("--port", type=int, default=0, help="0 chooses a free port")
    parser.add_argument("--dry-run", action="store_true", help="No provider calls")
    parser.add_argument("--data-root", help="Unused compatibility flag; paths may be absolute")
    args = parser.parse_args(argv)

    for name, value in (("check_interval", args.check_interval), ("fps", args.fps),
                        ("recent_window", args.recent_window),
                        ("playback_rate", args.playback_rate)):
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.stop_at is not None and (not math.isfinite(args.stop_at) or args.stop_at <= 0):
        parser.error("--stop-at must be positive")
    if type(args.max_in_flight) is not int or args.max_in_flight < 1:
        parser.error("--max-in-flight must be a positive integer")
    if not math.isfinite(args.heartbeat_timeout) or args.heartbeat_timeout <= 0:
        parser.error("--heartbeat-timeout must be positive")
    if not 0 <= args.port <= 65535:
        parser.error("--port out of range")

    try:
        reference = Path(args.reference).expanduser().resolve(strict=True)
        execution = Path(args.execution).expanduser().resolve(strict=True)
        annotations = Path(args.annotations).expanduser().resolve(strict=True)
        reference_file = args.reference_file or reference.name
        from src.guideme.offline_vlm import video_duration_s
        duration = video_duration_s(reference)
        steps = load_reference_steps(
            annotations,
            reference_file,
            video_duration_s=duration,
        )
        session = StepCoachSession(
            steps=steps,
            reference_path=reference,
            execution_path=execution,
            check_interval_s=args.check_interval,
            fps=args.fps,
            recent_window_s=args.recent_window,
            reasoning_effort=args.reasoning_effort,
            model=args.model,
            base_url=args.base_url,
            stop_at_s=args.stop_at,
            playback_rate=args.playback_rate,
            max_in_flight=args.max_in_flight,
            heartbeat_timeout_s=args.heartbeat_timeout,
            dry_run=args.dry_run,
        )
        viewer = REPO / "src/guideme/step_coach_viewer.html"
        server = MonitorServer(
            ("127.0.0.1", args.port),
            session=session,
            reference_path=reference,
            execution_path=execution,
            viewer_path=viewer,
            backend="native-video" if not args.dry_run else "mock",
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot start step coach: {exc}")

    print("Prefetching reference step frames…", flush=True)
    session.start_worker()
    host, port = server.server_address
    print(f"GuideMe Step Coach: http://{host}:{port}/", flush=True)
    print(
        f"Steps={len(steps)} interval={args.check_interval}s fps={args.fps} "
        f"reasoning={args.reasoning_effort} model={args.model} "
        f"in_flight<={args.max_in_flight} rate={args.playback_rate}"
        + (" dry-run" if args.dry_run else ""),
        flush=True,
    )
    print("Press Play to start paid checks (unless --dry-run).", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
