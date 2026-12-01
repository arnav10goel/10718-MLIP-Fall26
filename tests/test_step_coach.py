"""Unit checks for step-scoped coach request building."""

import unittest

from src.guideme.step_coach import build_step_request, validate_prediction


class StepCoachTests(unittest.TestCase):
    def test_validate_rejects_done_with_deviation(self):
        with self.assertRaises(ValueError):
            validate_prediction({
                "progress": "done",
                "deviation": "yes",
                "message": "bad",
                "evidence": "card backwards",
                "confidence": 0.8,
            })

    def test_request_includes_reasoning_effort(self):
        frame = {
            "elapsed_s": 1.0,
            "mime_type": "image/jpeg",
            "jpeg_b64": "abc",
            "width": 8,
            "height": 8,
            "sha256": "0" * 64,
        }
        request = build_step_request(
            model="gemini/gemini-4-argon",
            step={"index": 1, "label": "open slot", "start_s": 0, "end_s": 2},
            reference_frames=[frame],
            execution_frames=[frame],
            reasoning_effort="medium",
        )
        self.assertEqual(request["reasoning_effort"], "medium")
        self.assertEqual(request["model"], "gemini/gemini-4-argon")
        self.assertNotIn("temperature", request)

    def test_request_includes_temperature_when_set(self):
        frame = {
            "elapsed_s": 1.0,
            "mime_type": "image/jpeg",
            "jpeg_b64": "abc",
            "width": 8,
            "height": 8,
            "sha256": "0" * 64,
        }
        request = build_step_request(
            model="gemini/gemini-4-argon",
            step={"index": 1, "label": "open slot", "start_s": 0, "end_s": 2},
            reference_frames=[frame],
            execution_frames=[frame],
            reasoning_effort="low",
            temperature=0.0,
        )
        self.assertEqual(request["temperature"], 0.0)


if __name__ == "__main__":
    unittest.main()
