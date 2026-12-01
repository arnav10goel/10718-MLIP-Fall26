"""Sample JPEG frames from a bounded source-time window for step coaching."""

from __future__ import annotations

import base64
import math
from pathlib import Path

import cv2


def sample_window_jpegs(
    path: str | Path,
    start_s: float,
    end_s: float,
    *,
    fps: float = 5.0,
    max_side: int = 512,
    jpeg_quality: int = 85,
    max_frames: int = 64,
) -> list[dict]:
    """Return timestamped JPEG frames in [start_s, end_s] at about ``fps``.

    Times are seconds in the source file. Empty windows return []. Frames are
    downscaled so the long side is at most ``max_side``.
    """
    for name, value in (("start_s", start_s), ("end_s", end_s), ("fps", fps)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    if start_s < 0 or end_s < start_s:
        raise ValueError("require 0 <= start_s <= end_s")
    if fps <= 0 or max_side < 32 or not (1 <= jpeg_quality <= 100) or max_frames < 1:
        raise ValueError("invalid sampling limits")
    if end_s - start_s < 1e-3:
        return []

    capture = cv2.VideoCapture(str(Path(path).expanduser().resolve()))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    try:
        native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not math.isfinite(native_fps) or native_fps <= 0 or frame_count <= 0:
            raise ValueError(f"Cannot read timing for {path}")
        duration = frame_count / native_fps
        end = min(end_s, duration)
        start = min(start_s, end)
        if end - start < 1e-3:
            return []

        interval = 1.0 / fps
        targets = []
        t = start
        while t <= end + 1e-9 and len(targets) < max_frames:
            targets.append(min(t, end))
            t += interval
        if not targets or targets[-1] < end - 1e-3:
            if len(targets) < max_frames:
                targets.append(end)

        frames = []
        for target in targets:
            capture.set(cv2.CAP_PROP_POS_MSEC, target * 1000.0)
            ok, bgr = capture.read()
            if not ok or bgr is None:
                continue
            height, width = bgr.shape[:2]
            scale = min(1.0, max_side / max(height, width))
            if scale < 1.0:
                bgr = cv2.resize(
                    bgr,
                    (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, encoded = cv2.imencode(
                ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
            )
            if not ok:
                continue
            payload = encoded.tobytes()
            frames.append({
                "elapsed_s": float(target),
                "mime_type": "image/jpeg",
                "width": int(bgr.shape[1]),
                "height": int(bgr.shape[0]),
                "jpeg_b64": base64.b64encode(payload).decode("ascii"),
                "sha256": __import__("hashlib").sha256(payload).hexdigest(),
            })
        return frames
    finally:
        capture.release()


def load_reference_steps(
    annotations_path: str | Path,
    reference_file: str | None = None,
    *,
    video_duration_s: float | None = None,
) -> list[dict]:
    """Load step intervals from a checklist CSV or recorded_annotations.json."""
    import json

    path = Path(annotations_path).expanduser().resolve(strict=True)
    if path.suffix.lower() == ".csv":
        from .annotations import load_reference_annotations

        if video_duration_s is None:
            raise ValueError("CSV annotations require video_duration_s")
        loaded = load_reference_annotations(path, video_duration_s)
        rows = []
        for i, step in enumerate(loaded, start=1):
            rows.append({
                "index": i,
                "label": step["action"].strip(),
                "start_s": float(step["start_s"]),
                "end_s": float(step["end_s"]),
                "step_id": step["step_id"],
            })
        return rows

    payload = json.loads(path.read_text(encoding="utf-8"))
    videos = payload.get("videos")
    if not isinstance(videos, list):
        raise ValueError("annotations must contain a videos list")
    if not reference_file:
        raise ValueError("JSON annotations require reference_file")
    match = next((row for row in videos if row.get("file") == reference_file), None)
    if match is None:
        raise ValueError(f"No annotation entry for {reference_file}")
    steps = match.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("reference has no steps")
    rows = []
    for step in steps:
        rows.append({
            "index": int(step["index"]),
            "label": str(step["label"]).strip(),
            "start_s": float(step["start"]),
            "end_s": float(step["end"]),
        })
        if not rows[-1]["label"] or not (0 <= rows[-1]["start_s"] < rows[-1]["end_s"]):
            raise ValueError(f"Invalid step: {step}")
    rows.sort(key=lambda row: row["index"])
    return rows
