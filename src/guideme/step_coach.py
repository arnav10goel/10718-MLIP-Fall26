"""Step-scoped live coach calls against the CMU AI Gateway."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from time import perf_counter

import httpx
from jsonschema import Draft202012Validator, ValidationError


PROGRESS = ["not_started", "in_progress", "done"]
DEVIATION = ["yes", "no"]
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")

STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "progress": {"type": "string", "enum": PROGRESS},
        "deviation": {"type": "string", "enum": DEVIATION},
        "message": {"type": "string"},
        "evidence": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["progress", "deviation", "message", "evidence", "confidence"],
    "additionalProperties": False,
}

_VALIDATOR = Draft202012Validator(STEP_SCHEMA)

_INSTRUCTION = (
    "You are a live coach for ONE step of a procedure.\n"
    "REFERENCE images show only the correct demonstration of the current step.\n"
    "EXECUTION images show the user's recent attempt for this step only "
    "(after any previous steps finished).\n"
    "STEP describes what the user should be doing now.\n\n"
    "Decide:\n"
    '- progress: "not_started", "in_progress", or "done"\n'
    '- deviation: "yes" if this step is clearly wrong; otherwise "no"\n'
    "- message: short coach line. If done with no deviation, congratulate "
    '(for example "Good job. Step complete."). If deviation, say what looks wrong.\n'
    "- evidence: one concrete visual reason\n"
    "- confidence: 0 to 1\n\n"
    "Prefer in_progress over done when finish is unclear. "
    "A deviation cannot be marked done. Judge only this step."
)


def validate_prediction(candidate: dict) -> None:
    _VALIDATOR.validate(candidate)
    if not candidate["message"].strip():
        raise ValueError("message must be nonempty")
    if candidate["deviation"] == "yes" and not candidate["evidence"].strip():
        raise ValueError("a deviation needs evidence")
    if candidate["deviation"] == "yes" and candidate["progress"] == "done":
        raise ValueError("a deviant step cannot be marked done")


def build_step_request(
    *,
    model: str,
    step: dict,
    reference_frames: list[dict],
    execution_frames: list[dict],
    reasoning_effort: str,
    max_tokens: int = 1024,
    temperature: float | None = None,
) -> dict:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be nonempty")
    if reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS}")
    if not reference_frames or not execution_frames:
        raise ValueError("both reference and execution frames are required")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive int")
    if temperature is not None and (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise ValueError("temperature must be between 0 and 2")

    parts = [{"type": "text", "text": "REFERENCE"}]
    for frame in reference_frames:
        parts.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{frame['mime_type']};base64,{frame['jpeg_b64']}",
            },
        })
        parts.append({"type": "text", "text": f"reference_t={frame['elapsed_s']:.3f}s"})
    parts.append({"type": "text", "text": "EXECUTION"})
    for frame in execution_frames:
        parts.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{frame['mime_type']};base64,{frame['jpeg_b64']}",
            },
        })
        parts.append({"type": "text", "text": f"execution_t={frame['elapsed_s']:.3f}s"})
    step_payload = {
        "index": step["index"],
        "label": step["label"],
        "reference_start_s": step["start_s"],
        "reference_end_s": step["end_s"],
    }
    parts.append({"type": "text", "text": f"STEP\n{json.dumps(step_payload, indent=2)}"})

    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": _INSTRUCTION},
            {"role": "user", "content": parts},
        ],
        "max_tokens": max_tokens,
        "n": 1,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "step_coach", "schema": deepcopy(STEP_SCHEMA)},
        },
    }
    # Gemini 4 always thinks; "none" is still sent for gateway mapping experiments.
    request["reasoning_effort"] = reasoning_effort
    if temperature is not None:
        request["temperature"] = float(temperature)
    return request


def check_step(
    client: httpx.Client,
    *,
    model: str,
    step: dict,
    reference_frames: list[dict],
    execution_frames: list[dict],
    reasoning_effort: str,
    max_tokens: int = 1024,
    timeout_s: float = 120.0,
    temperature: float | None = None,
) -> dict:
    """POST one step check. Returns prediction or validation_error plus timing."""
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    request = build_step_request(
        model=model,
        step=step,
        reference_frames=reference_frames,
        execution_frames=execution_frames,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    started = perf_counter()
    response = client.post("/chat/completions", json=request, timeout=timeout_s)
    latency = perf_counter() - started
    raw = response.json()
    prediction = None
    validation_error = None
    try:
        if response.status_code >= 400:
            raise ValueError(f"provider HTTP {response.status_code}: {raw}")
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("provider response has no choices")
        message = choices[0].get("message") or {}
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("provider response has no content")
        candidate = json.loads(text)
        validate_prediction(candidate)
        prediction = candidate
    except (ValueError, ValidationError, TypeError, json.JSONDecodeError) as error:
        validation_error = getattr(error, "message", None) or str(error)

    usage = raw.get("usage") if isinstance(raw, dict) else None
    return {
        "prediction": prediction,
        "validation_error": validation_error,
        "request_duration_s": latency,
        "usage": usage,
        "http_status": response.status_code,
    }
