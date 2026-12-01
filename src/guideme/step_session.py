"""Browser session + worker for step-scoped coaching."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import math
import os
from pathlib import Path
from threading import Condition, Thread
from time import monotonic
from uuid import uuid4

import httpx
from dotenv import dotenv_values

from .step_coach import REASONING_EFFORTS, check_step
from .step_frames import sample_window_jpegs


class StepCoachSession:
    """Playback session compatible with MonitorServer handlers."""

    def __init__(
        self,
        *,
        steps: list[dict],
        reference_path: Path,
        execution_path: Path,
        check_interval_s: float = 5.0,
        fps: float = 5.0,
        recent_window_s: float = 12.0,
        reasoning_effort: str = "low",
        model: str = "gemini/gemini-4-argon",
        base_url: str = "https://ai-gateway.andrew.cmu.edu/v1/",
        max_side: int = 512,
        jpeg_quality: int = 85,
        max_frames: int = 48,
        stop_at_s: float | None = None,
        heartbeat_timeout_s: float = 120.0,
        playback_rate: float = 1.0,
        max_in_flight: int = 3,
        dry_run: bool = False,
    ):
        if not steps:
            raise ValueError("steps required")
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS}")
        for name, value in (
            ("check_interval_s", check_interval_s),
            ("fps", fps),
            ("recent_window_s", recent_window_s),
            ("heartbeat_timeout_s", heartbeat_timeout_s),
            ("playback_rate", playback_rate),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive")
        if playback_rate > 4:
            raise ValueError("playback_rate must be <= 4")
        if type(max_in_flight) is not int or max_in_flight < 1:
            raise ValueError("max_in_flight must be a positive int")
        self.session_id = str(uuid4())
        self._condition = Condition()
        self._steps = list(steps)
        self._reference_path = Path(reference_path)
        self._execution_path = Path(execution_path)
        self._check_interval_s = float(check_interval_s)
        self._fps = float(fps)
        self._recent_window_s = float(recent_window_s)
        self._reasoning_effort = reasoning_effort
        self._model = model
        self._base_url = base_url
        self._max_side = max_side
        self._jpeg_quality = jpeg_quality
        self._max_frames = max_frames
        self._stop_at_s = stop_at_s
        self._heartbeat_timeout_s = float(heartbeat_timeout_s)
        self._playback_rate = float(playback_rate)
        self._max_in_flight = max_in_flight
        self._dry_run = dry_run
        self._step_index = 0
        self._execution_cursor_s = 0.0
        self._source_time_s = 0.0
        self._sequence = -1
        self._playing = False
        self._ended = False
        self._ready = False
        self._active = True
        self._status = "preparing"
        self._error_code = None
        self._last_heartbeat = None
        self._notification = None
        self._last_verdict = None
        self._history = []
        self._last_check_at = None  # media playhead when the last check launched
        self._in_flight = 0
        self._reference_cache = {}
        self._worker = None
        self._started = monotonic()

    def bind_viewer_bytes(self, _html: bytes) -> None:
        return None

    def ready(self) -> None:
        with self._condition:
            self._ready = True
            self._status = "monitoring" if self._playing else "ready"
            self._condition.notify_all()

    def start_worker(self) -> None:
        self._prefetch_reference()
        self.ready()
        self._worker = Thread(target=self._run, daemon=True)
        self._worker.start()

    def _prefetch_reference(self) -> None:
        for step in self._steps:
            self._reference_cache[step["index"]] = sample_window_jpegs(
                self._reference_path,
                step["start_s"],
                step["end_s"],
                fps=self._fps,
                max_side=self._max_side,
                jpeg_quality=self._jpeg_quality,
                max_frames=self._max_frames,
            )

    def _api_key(self) -> str:
        key = os.environ.get("VLM_API_KEY")
        if not key:
            env_path = Path(__file__).resolve().parents[2] / ".env"
            key = dotenv_values(env_path, interpolate=False).get("VLM_API_KEY")
        if not isinstance(key, str) or not key.strip():
            raise RuntimeError("VLM_API_KEY unavailable")
        return key.strip()

    def _current_step(self) -> dict | None:
        if 0 <= self._step_index < len(self._steps):
            return self._steps[self._step_index]
        return None

    def snapshot(self) -> dict:
        with self._condition:
            self._expire()
            step = self._current_step()
            return {
                "session_id": self.session_id,
                "status": self._status,
                "active": self._active,
                "ready": self._ready,
                "playing": self._playing,
                "ended": self._ended,
                "source_time_s": self._source_time_s,
                "sequence": self._sequence,
                "stop_at_s": self._stop_at_s,
                "error_code": self._error_code,
                "notification": None if self._notification is None else dict(self._notification),
                "tracked_issues": [],
                "assessment_contract_version": 1,
                "replay_clock_mode": "browser",
                "step_coach": {
                    "enabled": True,
                    "current_index": self._step_index,
                    "total_steps": len(self._steps),
                    "current_step": None if step is None else dict(step),
                    "execution_cursor_s": self._execution_cursor_s,
                    "check_interval_s": self._check_interval_s,
                    "check_interval_basis": "media_time",
                    "fps": self._fps,
                    "recent_window_s": self._recent_window_s,
                    "reasoning_effort": self._reasoning_effort,
                    "model": self._model,
                    "playback_rate": self._playback_rate,
                    "max_in_flight": self._max_in_flight,
                    "in_flight": self._in_flight,
                    "last_verdict": None if self._last_verdict is None else dict(self._last_verdict),
                    "history": list(self._history[-12:]),
                    "dry_run": self._dry_run,
                },
            }

    def _expire(self) -> None:
        now = monotonic()
        if (
            self._active
            and self._playing
            and self._last_heartbeat is not None
            and now - self._last_heartbeat > self._heartbeat_timeout_s
        ):
            self._active = self._playing = False
            self._status = "failed"
            self._error_code = "playback_disconnected"
            self._condition.notify_all()

    def playback(self, body: dict) -> dict:
        required = {"session_id", "sequence", "source_time_s", "state"}
        if set(body) != required:
            raise ValueError("Missing or unsupported session fields")
        if body["session_id"] != self.session_id:
            raise ValueError("Playback belongs to another session")
        sequence = body["sequence"]
        source = body["source_time_s"]
        state = body["state"]
        if type(sequence) is not int or sequence < 0:
            raise ValueError("Playback sequence must be a nonnegative integer")
        if isinstance(source, bool) or not isinstance(source, (int, float)) or not math.isfinite(source) or source < 0:
            raise ValueError("Invalid source time")
        if state not in ("playing", "paused", "ended", "stopped"):
            raise ValueError("Unsupported playback state")
        with self._condition:
            self._expire()
            if not self._active and state != "stopped":
                raise ValueError("Session has stopped")
            if sequence <= self._sequence or source < self._source_time_s:
                raise ValueError("Playback sequence and source time cannot move backward")
            if self._stop_at_s is not None and source > self._stop_at_s:
                raise ValueError("Playback exceeds the configured horizon")
            if self._ended and state == "playing":
                raise ValueError("Ended playback cannot restart this session")
            if state == "playing" and not self._ready:
                raise ValueError("Reference preparation is not ready")
            self._sequence = sequence
            self._source_time_s = float(source)
            self._last_heartbeat = monotonic()
            if state == "stopped":
                self._active = self._playing = False
                self._status = "stopped"
            else:
                self._ended = self._ended or state == "ended" or (
                    self._stop_at_s is not None and source == self._stop_at_s
                )
                self._playing = state == "playing" and not self._ended
                if self._ended:
                    self._status = "ended"
                elif self._ready:
                    self._status = "monitoring" if self._playing else "paused"
            self._condition.notify_all()
            return self.snapshot()

    def acknowledge(self, body: dict) -> dict:
        # Step coach auto-acks notifications; accept browser acks without state change.
        with self._condition:
            return self.snapshot()

    def dismiss(self, body: dict) -> dict:
        with self._condition:
            note = self._notification
            if note is not None and body.get("notification_id") == note.get("notification_id"):
                self._notification = None
            return self.snapshot()

    def stop(self) -> dict:
        with self._condition:
            self._active = self._playing = False
            self._status = "stopped"
            self._condition.notify_all()
            return self.snapshot()

    def finish(self, _payload=None) -> None:
        with self._condition:
            self._active = self._playing = False
            if self._status not in ("stopped", "failed", "ended"):
                self._status = "failed"
                self._error_code = "monitoring_worker_failed"
            self._condition.notify_all()

    def _set_idle_status(self) -> None:
        if not self._active or self._ended:
            return
        if self._in_flight > 0:
            self._status = "processing"
        elif self._playing:
            self._status = "monitoring"
        elif self._sequence < 0:
            self._status = "ready"
        else:
            self._status = "paused"

    def _apply_result(self, meta: dict, result: dict) -> None:
        with self._condition:
            self._in_flight = max(0, self._in_flight - 1)
            stale = (not self._active) or self._step_index != meta["step_index"]
            prediction = result.get("prediction")
            verdict = {
                "step_index": meta["step_index"],
                "step_label": meta["step_label"],
                "source_time_s": meta["check_source"],
                "execution_window": meta["execution_window"],
                "prediction": prediction,
                "validation_error": result.get("validation_error"),
                "request_duration_s": result.get("request_duration_s"),
                "usage": result.get("usage"),
                "reference_frames": meta["reference_frames"],
                "execution_frames": meta["execution_frames"],
                "stale": stale,
            }
            self._history.append(verdict)
            if stale:
                self._set_idle_status()
                self._condition.notify_all()
                return

            self._last_verdict = verdict
            if prediction:
                if prediction.get("deviation") == "yes":
                    kind = "mistake"
                    text = prediction.get("message") or "Deviation detected."
                elif prediction.get("progress") == "done":
                    kind = "done"
                    text = prediction.get("message") or "Good job. Step complete."
                else:
                    kind = "ok"
                    text = prediction.get("message") or "Looking good — keep going."
                note_id = str(uuid4())
                self._notification = {
                    "session_id": self.session_id,
                    "notification_id": note_id,
                    "attempt_id": note_id,
                    "text": text,
                    "reserved_at_s": meta["check_source"],
                    "max_evidence_age_s": max(30.0, self._check_interval_s * 4),
                    "execution_evidence_s": [meta["check_source"]],
                    "kind": kind,
                    "progress": prediction.get("progress"),
                    "deviation": prediction.get("deviation"),
                    "confidence": prediction.get("confidence"),
                    "evidence": prediction.get("evidence"),
                    "latency_s": result.get("request_duration_s"),
                }
                if kind == "done":
                    self._execution_cursor_s = meta["check_source"]
                    self._step_index += 1
                    self._last_check_at = None
                    if self._step_index >= len(self._steps):
                        self._status = "ended"
                        self._ended = True
                        self._playing = False
                        self._condition.notify_all()
                        return
            elif result.get("validation_error"):
                note_id = str(uuid4())
                self._notification = {
                    "session_id": self.session_id,
                    "notification_id": note_id,
                    "attempt_id": note_id,
                    "text": f"Model reply unused: {result['validation_error']}",
                    "reserved_at_s": meta["check_source"],
                    "max_evidence_age_s": max(30.0, self._check_interval_s * 4),
                    "execution_evidence_s": [meta["check_source"]],
                    "kind": "error",
                }
            self._set_idle_status()
            self._condition.notify_all()

    def _run(self) -> None:
        client = None
        executor = ThreadPoolExecutor(max_workers=self._max_in_flight)
        futures: dict = {}
        try:
            if not self._dry_run:
                client = httpx.Client(
                    base_url=self._base_url,
                    timeout=180.0,
                    headers={"Authorization": "Bearer " + self._api_key()},
                    follow_redirects=False,
                    trust_env=False,
                )

            def run_check(step, ref_frames, exe_frames):
                if self._dry_run:
                    return {
                        "prediction": {
                            "progress": "in_progress",
                            "deviation": "no",
                            "message": "Dry run: still watching this step.",
                            "evidence": "No model call.",
                            "confidence": 0.0,
                        },
                        "validation_error": None,
                        "request_duration_s": 0.0,
                        "usage": None,
                        "http_status": 200,
                    }
                return check_step(
                    client,
                    model=self._model,
                    step=step,
                    reference_frames=ref_frames,
                    execution_frames=exe_frames,
                    reasoning_effort=self._reasoning_effort,
                )

            while True:
                finished = [fut for fut in list(futures) if fut.done()]
                for fut in finished:
                    meta = futures.pop(fut)
                    try:
                        result = fut.result()
                    except Exception as error:
                        result = {
                            "prediction": None,
                            "validation_error": str(error),
                            "request_duration_s": None,
                            "usage": None,
                        }
                    self._apply_result(meta, result)

                launch = None
                wait_for_futures = False
                with self._condition:
                    self._expire()
                    if not self._active and not futures:
                        return
                    if self._ended and not futures:
                        return
                    playing = self._active and self._playing and self._ready and not self._ended
                    source = self._source_time_s
                    step_index = self._step_index
                    cursor = self._execution_cursor_s
                    last_check = self._last_check_at
                    # Interval uses media playhead (actual video timeline). At 0.2x
                    # playback, 2s of content still means ~10s wall clock between launches.
                    due = playing and (
                        last_check is None or source - last_check >= self._check_interval_s - 1e-6
                    )
                    step = self._current_step() if due and len(futures) < self._max_in_flight else None
                    if due and step is None and self._step_index >= len(self._steps):
                        self._status = "ended"
                        self._ended = True
                        self._playing = False
                        self._condition.notify_all()
                        if not futures:
                            return
                    if step is not None:
                        self._last_check_at = source
                        self._in_flight += 1
                        self._status = "processing"
                        launch = {
                            "step": dict(step),
                            "step_index": step_index,
                            "step_label": step["label"],
                            "check_source": source,
                            "cursor": cursor,
                        }
                        self._condition.notify_all()
                    else:
                        self._set_idle_status()
                        wait_for_futures = bool(futures)
                        if not wait_for_futures:
                            self._condition.wait(timeout=0.2)
                            continue

                if launch is None:
                    if wait_for_futures and futures:
                        wait(list(futures), timeout=0.2, return_when=FIRST_COMPLETED)
                    continue

                window_start = max(launch["cursor"], launch["check_source"] - self._recent_window_s)
                ref_frames = self._reference_cache[launch["step"]["index"]]
                exe_frames = sample_window_jpegs(
                    self._execution_path,
                    window_start,
                    launch["check_source"],
                    fps=self._fps,
                    max_side=self._max_side,
                    jpeg_quality=self._jpeg_quality,
                    max_frames=self._max_frames,
                )
                if not ref_frames or not exe_frames:
                    with self._condition:
                        self._in_flight = max(0, self._in_flight - 1)
                        self._set_idle_status()
                        self._condition.notify_all()
                    continue

                meta = {
                    "step_index": launch["step_index"],
                    "step_label": launch["step_label"],
                    "check_source": launch["check_source"],
                    "execution_window": [window_start, launch["check_source"]],
                    "reference_frames": len(ref_frames),
                    "execution_frames": len(exe_frames),
                }
                fut = executor.submit(run_check, launch["step"], ref_frames, exe_frames)
                futures[fut] = meta
        except Exception:
            self.finish()
        finally:
            for fut in list(futures):
                if fut.done():
                    meta = futures.pop(fut)
                    try:
                        result = fut.result()
                    except Exception as error:
                        result = {
                            "prediction": None,
                            "validation_error": str(error),
                            "request_duration_s": None,
                            "usage": None,
                        }
                    self._apply_result(meta, result)
            executor.shutdown(wait=True, cancel_futures=False)
            if client is not None:
                client.close()
