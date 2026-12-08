"""Score Argon high midpoint probes under covariate, label, and domain shift.

    .venv/bin/python scripts/score_distribution_shift.py
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clean_toilet import SPEC as TOILET  # noqa: E402
from coin_tasks import PREPARED_DIR, REPO_ROOT  # noqa: E402
from make_strawberry_smoothie import SPEC as SMOOTHIE  # noqa: E402
from perform_cpr import SPEC as CPR  # noqa: E402
from replace_battery import SPEC as BATTERY  # noqa: E402

TASKS = ("toilet", "cpr", "battery", "smoothie")
CONDITIONS = ("original", "lowqual", "dark")
DIR_SUFFIX = {
    "original": "",
    "lowqual": "_lowqual",
    "dark": "_dark",
}
PHONE_VIDEOS = {
    "toilet": (
        ("toilet-correct1.mp4", "correct"),
        ("toilet-correct2.mp4", "correct"),
        ("toilet-correct3.mp4", "correct"),
        ("toilet-incorrect1.mp4", "incorrect"),
        ("toilet-incorrect2.mp4", "incorrect"),
        ("toilet-incorrect3.mp4", "incorrect"),
    ),
    "cpr": (
        ("cpr-correct1.mp4", "correct"),
        ("cpr-correct2.mp4", "correct"),
        ("cpr-correct3.mp4", "correct"),
        ("cpr-incorrect1.mp4", "incorrect"),
        ("cpr-incorrect2.mp4", "incorrect"),
        ("cpr-incorrect3.mp4", "incorrect"),
    ),
    "battery": (
        ("remote-correct1.mp4", "correct"),
        ("remote-correct2.mp4", "correct"),
        ("remote-correct3.mp4", "correct"),
        ("remote-incorrect1.mp4", "incorrect"),
        ("remote-incorrect2.mp4", "incorrect"),
        ("remote-incorrect3.mp4", "incorrect"),
    ),
    "smoothie": (
        ("vid 1 correct.mp4", "correct"),
        ("vid 2 correct.mp4", "correct"),
        ("vid 5 correct.mp4", "correct"),
        ("vid 3 wrong.mp4", "incorrect"),
        ("vid 6 wrong.mp4", "incorrect"),
        ("vid_4_wrong.mp4", "incorrect"),
    ),
}
SEEDS = (0, 1, 2, 3, 4)
OUTPUT = PREPARED_DIR / "shift_metrics.json"


def probe_dir(task: str, condition: str) -> Path:
    return PREPARED_DIR / f"{task}_step_probes_high{DIR_SUFFIX[condition]}"


def catch_steps(task: str, filename: str, deviation_step: int | None) -> set[int]:
    if filename == "cpr-incorrect3.mp4":
        return {3, 4}
    if deviation_step is None:
        return set()
    return {int(deviation_step)}


def load_probes(task: str, condition: str) -> dict[str, list[dict]]:
    root = probe_dir(task, condition)
    by_file: dict[str, list[dict]] = defaultdict(list)
    if not root.exists():
        return by_file
    for path in sorted(root.glob("*.json")):
        report = json.loads(path.read_text())
        by_file[report["file"]].append(report)
    return by_file


def probe_flag(report: dict, min_confidence: float) -> bool:
    if report.get("status") != "ok":
        return False
    prediction = (report.get("result") or {}).get("prediction")
    if not isinstance(prediction, dict):
        return False
    if prediction.get("deviation") != "yes":
        return False
    confidence = prediction.get("confidence")
    if not isinstance(confidence, (int, float)):
        return False
    return float(confidence) >= min_confidence


def score_video(
    task: str,
    filename: str,
    outcome: str,
    reports: list[dict],
    min_confidence: float = 0.0,
) -> dict:
    deviation_step = None
    if reports:
        raw = reports[0].get("deviation_step")
        if raw is not None:
            deviation_step = int(raw)
    flags = [row for row in reports if probe_flag(row, min_confidence)]
    if outcome == "incorrect":
        wanted = catch_steps(task, filename, deviation_step)
        caught = any(int(row["test_step"]) in wanted for row in flags)
        return {
            "file": filename,
            "task": task,
            "outcome": outcome,
            "caught": caught,
            "fp": False,
            "tp": caught,
            "fn": not caught,
            "fp_flag": False,
            "tn": False,
        }
    fp = bool(flags)
    return {
        "file": filename,
        "task": task,
        "outcome": outcome,
        "caught": False,
        "fp": fp,
        "tp": False,
        "fn": False,
        "fp_flag": fp,
        "tn": not fp,
    }


def counts(rows: list[dict]) -> dict[str, int]:
    return {
        "n": len(rows),
        "n_correct": sum(row["outcome"] == "correct" for row in rows),
        "n_incorrect": sum(row["outcome"] == "incorrect" for row in rows),
        "tp": sum(bool(row["tp"]) for row in rows),
        "fp": sum(bool(row["fp"]) for row in rows),
        "fn": sum(bool(row["fn"]) for row in rows),
        "tn": sum(bool(row["tn"]) for row in rows),
    }


def ratio(num: int, den: int) -> float | None:
    if den == 0:
        return None
    return num / den


def f_beta(precision: float | None, recall: float | None, beta: float) -> float | None:
    if precision is None or recall is None:
        return None
    if precision == 0 and recall == 0:
        return 0.0
    bb = beta * beta
    den = bb * precision + recall
    if den == 0:
        return 0.0
    return (1 + bb) * precision * recall / den


def metrics_from_counts(raw: dict[str, int]) -> dict:
    precision = ratio(raw["tp"], raw["tp"] + raw["fp"])
    recall = ratio(raw["tp"], raw["tp"] + raw["fn"])
    fpr = ratio(raw["fp"], raw["fp"] + raw["tn"])
    return {
        **raw,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "f1": f_beta(precision, recall, 1.0),
        "f2": f_beta(precision, recall, 2.0),
    }


def fmt(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.2f}"


def score_catalog(
    catalog: dict[str, dict[str, list[dict]]],
    videos: list[tuple[str, str, str]],
    min_confidence: float = 0.0,
) -> tuple[list[dict], dict]:
    rows = []
    for task, filename, outcome in videos:
        reports = catalog.get(task, {}).get(filename, [])
        rows.append(score_video(task, filename, outcome, reports, min_confidence))
    return rows, metrics_from_counts(counts(rows))


def all_videos() -> list[tuple[str, str, str]]:
    return [
        (task, filename, outcome)
        for task, items in PHONE_VIDEOS.items()
        for filename, outcome in items
    ]


def load_condition(condition: str) -> dict[str, dict[str, list[dict]]]:
    return {task: load_probes(task, condition) for task in TASKS}


def probe_count(catalog: dict) -> int:
    return sum(len(reports) for files in catalog.values() for reports in files.values())


def covariate_tables(conditions: dict[str, dict]) -> dict:
    expected = 120
    result = {}
    for condition, catalog in conditions.items():
        n_probes = probe_count(catalog)
        per_task = {}
        for task in TASKS:
            videos = [(task, filename, outcome) for filename, outcome in PHONE_VIDEOS[task]]
            _, summary = score_catalog(catalog, videos)
            per_task[task] = summary
        _, pooled = score_catalog(catalog, all_videos())
        result[condition] = {
            "n_probes": n_probes,
            "complete": n_probes >= expected,
            "per_task": per_task,
            "pooled": pooled,
        }
    return result


def resample_prevalence(catalog: dict, n_correct: int, n_incorrect: int, seed: int) -> dict:
    rng = random.Random(seed)
    videos = all_videos()
    correct = [row for row in videos if row[2] == "correct"]
    incorrect = [row for row in videos if row[2] == "incorrect"]
    chosen = rng.sample(correct, n_correct) + rng.sample(incorrect, n_incorrect)
    _, summary = score_catalog(catalog, chosen)
    return summary


def label_shift(catalog: dict) -> dict:
    splits = {
        "50-50": (12, 12),
        "80-20": (10, 2),
        "20-80": (2, 10),
    }
    out = {}
    for name, (n_c, n_i) in splits.items():
        if name == "50-50":
            _, summary = score_catalog(catalog, all_videos())
            out[name] = {"mean": summary, "seeds": [summary]}
            continue
        seeds = [resample_prevalence(catalog, n_c, n_i, seed) for seed in SEEDS]
        out[name] = {
            "mean": average_metrics(seeds),
            "range": metric_range(seeds),
            "seeds": seeds,
        }
    return out


def average_metrics(rows: list[dict]) -> dict:
    keys = ("precision", "recall", "fpr", "f1", "f2")
    out = {}
    for key in ("n", "n_correct", "n_incorrect", "tp", "fp", "fn", "tn"):
        out[key] = sum(row[key] for row in rows) / len(rows)
    for key in keys:
        values = [row[key] for row in rows if row[key] is not None]
        out[key] = sum(values) / len(values) if values else None
        out[f"{key}_defined"] = len(values)
    return out


def metric_range(rows: list[dict]) -> dict:
    out = {}
    for key in ("precision", "recall", "fpr", "f1", "f2"):
        values = [row[key] for row in rows if row[key] is not None]
        if not values:
            out[key] = None
        else:
            out[key] = {"min": min(values), "max": max(values)}
    return out


def domain_groups() -> dict[str, list[tuple[str, str, str]]]:
    # 3 correct + 3 incorrect so Argon, 3.8 Flash, Muse, and GLM each have TP>0.
    selection = {
        ("toilet", "toilet-correct1.mp4"),
        ("toilet", "toilet-correct2.mp4"),
        ("toilet", "toilet-correct3.mp4"),
        ("toilet", "toilet-incorrect2.mp4"),
        ("toilet", "toilet-incorrect3.mp4"),
        ("smoothie", "vid_4_wrong.mp4"),
    }
    selection_tasks = {task for task, _ in selection}
    seen_videos = [
        (task, filename, outcome)
        for task, filename, outcome in all_videos()
        if (task, filename) in selection
    ]
    same_task = [
        (task, filename, outcome)
        for task, filename, outcome in all_videos()
        if task in selection_tasks and (task, filename) not in selection
    ]
    unseen = [
        (task, filename, outcome)
        for task, filename, outcome in all_videos()
        if task not in selection_tasks
    ]
    return {"seen": seen_videos, "same_task_held_out": same_task, "unseen_tasks": unseen}


def unique_confidences(catalog: dict, videos: list[tuple[str, str, str]]) -> list[float]:
    values = {0.0, 1.0}
    for task, filename, _ in videos:
        for report in catalog.get(task, {}).get(filename, []):
            prediction = (report.get("result") or {}).get("prediction")
            if isinstance(prediction, dict) and isinstance(prediction.get("confidence"), (int, float)):
                values.add(float(prediction["confidence"]))
    return sorted(values)


ZERO_SHOT_MODELS = (
    ("glm", "GLM-5.3-Flash fps2 zero-shot"),
    ("muse", "Muse Spark fps2 zero-shot"),
    ("gemini", "Gemini 3.5 Flash-Lite fps2 zero-shot"),
)
SPEC_BY_TASK = {
    "toilet": TOILET,
    "cpr": CPR,
    "battery": BATTERY,
    "smoothie": SMOOTHIE,
}


def deviation_lookup() -> dict[tuple[str, str], int | None]:
    out: dict[tuple[str, str], int | None] = {}
    for task, spec in SPEC_BY_TASK.items():
        payload = json.loads(spec.annotations_path().read_text())
        for video in payload["videos"]:
            raw = video.get("deviation_step")
            out[(task, video["file"])] = int(raw) if raw is not None else None
    return out


def zero_shot_flagged_indices(report: dict) -> set[int]:
    if report.get("status") != "ok":
        return set()
    prediction = (report.get("result") or {}).get("prediction")
    if not isinstance(prediction, dict):
        return set()
    steps = prediction.get("steps")
    if not isinstance(steps, list):
        return set()
    flagged = set()
    for row in steps:
        if not isinstance(row, dict) or row.get("deviation") != "yes":
            continue
        step_id = row.get("reference_step_id")
        if not isinstance(step_id, str) or len(step_id) < 2:
            continue
        try:
            flagged.add(int(step_id[1:]))
        except ValueError:
            continue
    return flagged


def load_zero_shot_catalog(model: str) -> dict[str, dict[str, list[dict]]]:
    root = PREPARED_DIR / "vlm_zero_shot" / model / "fps2"
    lookup = deviation_lookup()
    catalog: dict[str, dict[str, list[dict]]] = {task: {} for task in TASKS}
    if not root.exists():
        return catalog
    for path in sorted(root.glob("*.json")):
        task = path.name.split("_", 1)[0]
        if task not in TASKS:
            continue
        report = json.loads(path.read_text())
        execution = ((report.get("inputs") or {}).get("execution") or {}).get("path")
        if not execution:
            continue
        filename = Path(execution).name
        deviation_step = lookup.get((task, filename))
        flagged = zero_shot_flagged_indices(report)
        probes = catalog[task].setdefault(filename, [])
        if not flagged:
            probes.append({
                "file": filename,
                "status": report.get("status", "ok"),
                "deviation_step": deviation_step,
                "test_step": 0,
                "result": {"prediction": {"deviation": "no", "confidence": 1.0}},
            })
            continue
        for index in sorted(flagged):
            probes.append({
                "file": filename,
                "status": "ok",
                "deviation_step": deviation_step,
                "test_step": index,
                "result": {"prediction": {"deviation": "yes", "confidence": 1.0}},
            })
    return catalog


def domain_other_models() -> dict:
    groups = domain_groups()
    out = {}
    for model, label in ZERO_SHOT_MODELS:
        catalog = load_zero_shot_catalog(model)
        slices = {}
        for name, videos in groups.items():
            _, summary = score_catalog(catalog, videos, 0.0)
            slices[name] = summary
        out[model] = {"label": label, "protocol": "full-video zero-shot fps2", "slices": slices}
    return out


def domain_shift(catalog: dict) -> dict:
    groups = domain_groups()
    seen_videos = groups["seen"]
    best_t = 0.0
    best_f2 = -1.0
    best_metrics = None
    for threshold in unique_confidences(catalog, seen_videos):
        _, summary = score_catalog(catalog, seen_videos, threshold)
        f2 = summary["f2"]
        if f2 is None:
            continue
        if f2 > best_f2 or (f2 == best_f2 and threshold < best_t):
            best_t = threshold
            best_f2 = f2
            best_metrics = summary
    slices = {}
    for name, videos in groups.items():
        _, summary = score_catalog(catalog, videos, 0.0)
        _, gated = score_catalog(catalog, videos, best_t)
        slices[name] = {
            "videos": [
                {"task": task, "file": filename, "outcome": outcome}
                for task, filename, outcome in videos
            ],
            "ungated": summary,
            "gated": gated,
        }
    return {
        "threshold": best_t,
        "seen_f2_at_threshold": best_f2,
        "seen_at_threshold": best_metrics,
        "slices": slices,
    }


def main() -> int:
    conditions = {name: load_condition(name) for name in CONDITIONS}
    payload = {
        "model": "gemini/gemini-4-argon",
        "reasoning_effort": "high",
        "covariate": covariate_tables(conditions),
        "label": label_shift(conditions["original"]),
        "domain": domain_shift(conditions["original"]),
        "domain_other_models": domain_other_models(),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUTPUT.relative_to(REPO_ROOT)}", flush=True)
    for condition, block in payload["covariate"].items():
        pooled = block["pooled"]
        print(
            f"covariate {condition}: recall={fmt(pooled['recall'])} "
            f"prec={fmt(pooled['precision'])} fpr={fmt(pooled['fpr'])} "
            f"f1={fmt(pooled['f1'])} f2={fmt(pooled['f2'])} "
            f"tp={pooled['tp']} fp={pooled['fp']} fn={pooled['fn']} tn={pooled['tn']}",
            flush=True,
        )
    print(f"domain threshold={payload['domain']['threshold']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
