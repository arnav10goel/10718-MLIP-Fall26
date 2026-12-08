"""Write report/shift/REPORT.md from scored JSON artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from coin_tasks import PREPARED_DIR, REPO_ROOT  # noqa: E402

METRICS = PREPARED_DIR / "shift_metrics.json"
LOGREG = PREPARED_DIR / "shift_logreg.json"
REPORT = REPO_ROOT / "report" / "shift" / "REPORT.md"
TASK_LABEL = {
    "toilet": "Clean toilet",
    "cpr": "CPR",
    "battery": "Replace battery",
    "smoothie": "Smoothie",
}
COND_LABEL = {
    "original": "Original",
    "lowqual": "Low quality",
    "dark": "Darkened",
}


def cell(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def counts_cell(row: dict) -> str:
    return f"{row['tp']}/{row['fp']}/{row['fn']}/{row['tn']}"


def metric_row(name: str, row: dict) -> str:
    return (
        f"| {name} | {cell(row['recall'])} | {cell(row['precision'])} | "
        f"{cell(row['fpr'])} | {cell(row['f1'])} | {cell(row['f2'])} | "
        f"{counts_cell(row)} |"
    )


def range_note(block: dict, key: str) -> str:
    spread = (block.get("range") or {}).get(key)
    if not spread:
        return cell(block["mean"][key])
    return f"{cell(block['mean'][key])} [{spread['min']:.2f}–{spread['max']:.2f}]"


def main() -> int:
    payload = json.loads(METRICS.read_text())
    logreg = json.loads(LOGREG.read_text()) if LOGREG.exists() else None
    domain = payload["domain"]
    lines = [
        "# Distribution shift",
        "",
        "Argon (`gemini/gemini-4-argon`, reasoning effort high) is a frozen hosted VLM. "
        "It is not trained on the 24 phone videos. Train/test language below applies only "
        "to a confidence cutoff chosen on a 6-video seen slice and to a CLIP logistic "
        "detector of synthetic degradations on COIN. Phone sets are tiny (6 videos per "
        "task, 3 correct / 3 incorrect). Empty-JSON and timeouts count as misses on "
        "incorrect videos, not false positives on correct videos. Precision, recall, and "
        "F-scores are **—** when the denominator is 0.",
        "",
        "Video-level rule: an incorrect video is a catch if any midpoint on the annotated "
        "mistake step is `deviation=yes` (CPR incorrect3: step 3 or 4). A correct video is "
        "a false positive if any midpoint is flagged.",
        "",
        "## 1. Covariate shift",
        "",
        "Same 24 recordings and the same midpoint protocol. Only the **execution** is "
        "changed: low quality (long side ~240px then Gaussian blur) or darkened "
        "(`eq=brightness=-0.25:gamma=0.7`). Reference clips are unchanged. Original "
        "Argon-high probes are the unmodified arm; each degraded arm is a new 120-call run.",
        "",
    ]
    pending = [
        COND_LABEL[name]
        for name in ("lowqual", "dark")
        if not payload["covariate"].get(name, {}).get("complete")
    ]
    if pending:
        lines.append(
            "Degraded executions are on disk under `data/prepared/shift_videos/`. "
            "Argon-high reruns for "
            + " and ".join(pending)
            + " are waiting on a new CMU AI Gateway key (team budget exceeded)."
        )
        lines.append("")
    lines += [
        "| Condition | Task | Recall | Precision | FPR | F1 | F2 | TP/FP/FN/TN |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for condition in ("original", "lowqual", "dark"):
        block = payload["covariate"][condition]
        if not block.get("complete", True):
            continue
        for task in ("toilet", "cpr", "battery", "smoothie"):
            lines.append(
                metric_row(f"{COND_LABEL[condition]} | {TASK_LABEL[task]}", block["per_task"][task])
            )
        lines.append(metric_row(f"{COND_LABEL[condition]} | Pooled", block["pooled"]))
    lines += [
        "",
        "## 2. Label shift (test prevalence)",
        "",
        "No new VLM calls. The 24 videos are 12 correct + 12 incorrect. 80-20 and 20-80 "
        "are 5 random subsets (seeds 0–4). With two videos in the minority class the "
        "range is wide; that is the prevalence sensitivity.",
        "",
        "| Split | Recall | Precision | FPR | F1 | F2 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    label = payload["label"]
    lines.append(
        f"| 50-50 (all 24) | {cell(label['50-50']['mean']['recall'])} | "
        f"{cell(label['50-50']['mean']['precision'])} | "
        f"{cell(label['50-50']['mean']['fpr'])} | "
        f"{cell(label['50-50']['mean']['f1'])} | "
        f"{cell(label['50-50']['mean']['f2'])} |"
    )
    for name in ("80-20", "20-80"):
        block = label[name]
        lines.append(
            f"| {name} (mean [min–max]) | {range_note(block, 'recall')} | "
            f"{range_note(block, 'precision')} | {range_note(block, 'fpr')} | "
            f"{range_note(block, 'f1')} | {range_note(block, 'f2')} |"
        )
    lines += [
        "",
        "## 3. Domain shift",
        "",
        "Selection tasks are the six videos where Argon, Gemini, Muse, and GLM each "
        "catch at least one mistake: toilet-correct1, toilet-correct2, toilet-correct3, "
        "toilet-incorrect2, toilet-incorrect3, and smoothie vid_4_wrong. "
        "Selection-tasks held-out is the rest of toilet and smoothie. "
        "Unseen tasks are all of CPR and battery. "
        f"A confidence cutoff of **{domain['threshold']:.2f}** was chosen to maximize F2 "
        "on the selection slice, then frozen"
        + (
            " (no stricter cutoff beat F2 at 0, so gating is the same as ungated)."
            if domain["threshold"] == 0
            else "."
        )
        + " Six videos is too small for a stable cutoff; counts are the result.",
        "",
        "Selection tasks: "
        + ", ".join(
            f"{row['file']}" for row in domain["slices"]["seen"]["videos"]
        )
        + ".",
        "",
        "| Slice | Gating | Recall | Precision | FPR | F1 | F2 | TP/FP/FN/TN |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, title in (
        ("seen", "Selection tasks"),
        ("same_task_held_out", "Selection tasks held-out"),
        ("unseen_tasks", "Unseen tasks (CPR+battery)"),
    ):
        slice_ = domain["slices"][key]
        lines.append(metric_row(f"{title} | none", slice_["ungated"]))
        lines.append(metric_row(f"{title} | conf≥{domain['threshold']:.2f}", slice_["gated"]))
    others = payload.get("domain_other_models") or {}
    if others:
        lines += [
            "",
            "The same video split scored on earlier **full-video** zero-shot cuts at 2 fps "
            "(not Argon step-coach midpoints). GLM-5.3-Flash and Muse Spark ran on Modal; "
            "Gemini 3.5 Flash-Lite is the matching gateway run from that grid. Incorrect "
            "videos count as a catch if any predicted step in the annotated mistake set is "
            "`deviation=yes`.",
            "",
            "| Model | Slice | Recall | Precision | FPR | F1 | F2 | TP/FP/FN/TN |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        slice_titles = (
            ("seen", "Selection tasks"),
            ("same_task_held_out", "Selection tasks held-out"),
            ("unseen_tasks", "Unseen tasks"),
        )
        for model in ("glm", "muse", "gemini"):
            block = others.get(model)
            if not block:
                continue
            for key, title in slice_titles:
                lines.append(
                    metric_row(f"{block['label']} | {title}", block["slices"][key])
                )
    lines += [
        "",
        "## 4. Logistic detector of synthetic degradation",
        "",
    ]
    if logreg is None:
        lines.append("Logistic metrics were not written yet (`data/prepared/shift_logreg.json`).")
    else:
        counts = ", ".join(
            f"{task} {n}" for task, n in sorted(logreg["task_counts"].items())
        )
        lines += [
            "This is the lecture monitoring analog: a classifier that tells unmodified "
            "COIN frames from the same videos with a synthetic degradation applied at "
            "frame time. It is **not** a phone-vs-COIN detector. Features are the mean "
            "L2-normalized CLIP ViT-B/32 embedding (5 fps). Split is 70/30 by video id "
            f"({logreg['n_train_videos']} train videos, {logreg['n_test_videos']} test), "
            f"stratified by task. Videos: {counts}. PerformCPR had no canonical COIN clip "
            "on disk and was skipped.",
            "",
            "| Condition | Accuracy | AUC | F1 |",
            "| --- | --- | --- | --- |",
        ]
        conditions = logreg.get("conditions")
        if conditions:
            labels = {
                "blur_noise": "Blur + Gaussian noise",
                "dark": "Darkened (brightness −0.25, gamma 0.7)",
            }
            for key, row in conditions.items():
                lines.append(
                    f"| {labels.get(key, key)} | {row['accuracy']:.3f} | "
                    f"{row['auc']:.3f} | {row['f1']:.3f} |"
                )
        else:
            lines.append(
                f"| Blur + Gaussian noise | {logreg['accuracy']:.3f} | "
                f"{logreg['auc']:.3f} | {logreg['f1']:.3f} |"
            )
        lines += [
            "",
            "High AUC means CLIP mean embeddings separate these synthetic looks from "
            "clean frames, so a cheap logistic monitor can flag that kind of covariate "
            "shift. It does not mean Argon will fail on the same videos.",
        ]
    lines.append("")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"wrote {REPORT.relative_to(REPO_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
