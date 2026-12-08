"""CLIP mean-embedding logistic detector of synthetic COIN degradations.

Clean videos vs the same frames with blur+noise, and vs darkened frames.
Split is by video id.

    .venv/bin/python scripts/train_shift_logreg.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clean_toilet import SPEC as TOILET  # noqa: E402
from coin_tasks import PREPARED_DIR, REPO_ROOT  # noqa: E402
from make_strawberry_smoothie import SPEC as SMOOTHIE  # noqa: E402
from ml_pairwise_dtw import embed_frames, load_clip, sample_frames  # noqa: E402
from perform_cpr import SPEC as CPR  # noqa: E402
from replace_battery import SPEC as BATTERY  # noqa: E402
from replace_simcard import SPEC as SIM  # noqa: E402
from task_spec import load_manifest_rows, matching_rows  # noqa: E402

OUTPUT = PREPARED_DIR / "shift_logreg.json"
CACHE = PREPARED_DIR / "shift_logreg_embeddings.npz"
SPECS = (SIM, SMOOTHIE, BATTERY, TOILET, CPR)


def stable_seed(youtube_id: str) -> int:
    digest = hashlib.sha256(youtube_id.encode()).hexdigest()
    return int(digest[:8], 16)


def mean_embedding(frames: np.ndarray, model, device: str) -> np.ndarray:
    features = embed_frames(model, device, frames)
    mean = features.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm < 1e-12:
        raise RuntimeError("zero CLIP mean embedding")
    return (mean / norm).astype(np.float32)


def blur_noise_frames(frames: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    blurred = np.empty_like(frames)
    for index, frame in enumerate(frames):
        blurred[index] = cv2.GaussianBlur(frame, (9, 9), 2.0)
    noise = rng.normal(0.0, 18.0, blurred.shape)
    return np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def darken_frames(frames: np.ndarray) -> np.ndarray:
    """Approximate ffmpeg eq=brightness=-0.25:gamma=0.7 on 8-bit frames."""
    scaled = np.clip(frames.astype(np.float32) / 255.0 - 0.25, 0.0, 1.0)
    darkened = np.clip(np.power(scaled, 1.0 / 0.7), 0.0, 1.0)
    return (darkened * 255.0).astype(np.uint8)


def load_rows() -> list[dict]:
    manifest = load_manifest_rows()
    rows = []
    for spec in SPECS:
        try:
            matched = matching_rows(manifest, spec)
        except RuntimeError as error:
            print(f"skip {spec.task}: {error}", flush=True)
            continue
        for row in matched:
            path = REPO_ROOT / row["video_path"]
            if not path.exists():
                print(f"skip missing {row['video_path']}", flush=True)
                continue
            rows.append(row)
    return rows


def fit_binary(clean: np.ndarray, modified: np.ndarray, train_idx, test_idx) -> dict:
    def pack(index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.concatenate([clean[index], modified[index]], axis=0)
        y = np.concatenate(
            [np.zeros(len(index), dtype=np.int32), np.ones(len(index), dtype=np.int32)]
        )
        return x, y

    x_train, y_train = pack(train_idx)
    x_test, y_test = pack(test_idx)
    clf = LogisticRegression(max_iter=1000, random_state=0)
    clf.fit(x_train, y_train)
    proba = clf.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(np.int32)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "auc": float(roc_auc_score(y_test, proba)),
        "f1": float(f1_score(y_test, pred)),
    }


def main() -> int:
    rows = load_rows()
    if len(rows) < 8:
        raise SystemExit(f"need more COIN videos, found {len(rows)}")
    ids_wanted = [row["youtube_id"] for row in rows]
    tasks_wanted = [row["task"] for row in rows]

    if CACHE.exists():
        cached = np.load(CACHE, allow_pickle=True)
        if list(cached["ids"]) == ids_wanted and "dark" in cached.files:
            print(f"loaded cached embeddings {CACHE.relative_to(REPO_ROOT)}", flush=True)
            clean = cached["clean"]
            blur = cached["blur"]
            dark = cached["dark"]
            tasks = np.array(cached["tasks"])
            ids = np.array(cached["ids"])
        else:
            cached = None
    else:
        cached = None

    if cached is None:
        model, device = load_clip()
        print(f"CLIP ViT-B/32 on {device}; {len(rows)} videos", flush=True)
        clean_list = []
        blur_list = []
        dark_list = []
        for index, row in enumerate(rows, start=1):
            frames, _ = sample_frames(row)
            seed = stable_seed(row["youtube_id"])
            clean_list.append(mean_embedding(frames, model, device))
            blur_list.append(mean_embedding(blur_noise_frames(frames, seed), model, device))
            dark_list.append(mean_embedding(darken_frames(frames), model, device))
            print(f"[{index}/{len(rows)}] {row['task']} {row['youtube_id']}", flush=True)
        clean = np.stack(clean_list)
        blur = np.stack(blur_list)
        dark = np.stack(dark_list)
        tasks = np.array(tasks_wanted)
        ids = np.array(ids_wanted)
        np.savez_compressed(
            CACHE,
            ids=ids,
            tasks=tasks,
            clean=clean,
            blur=blur,
            dark=dark,
        )
        print(f"wrote {CACHE.relative_to(REPO_ROOT)}", flush=True)

    train_idx, test_idx = train_test_split(
        np.arange(len(ids)),
        test_size=0.3,
        random_state=0,
        stratify=tasks,
    )
    blur_metrics = fit_binary(clean, blur, train_idx, test_idx)
    dark_metrics = fit_binary(clean, dark, train_idx, test_idx)
    payload = {
        "n_videos": int(len(ids)),
        "n_train_videos": int(len(train_idx)),
        "n_test_videos": int(len(test_idx)),
        "tasks": sorted({str(task) for task in tasks}),
        "task_counts": {str(task): int((tasks == task).sum()) for task in sorted(set(tasks))},
        "train_ids": ids[train_idx].tolist(),
        "test_ids": ids[test_idx].tolist(),
        "model": "CLIP ViT-B/32 mean embedding + logistic regression",
        "conditions": {
            "blur_noise": {
                "positive_class": "gaussian blur + noise",
                **blur_metrics,
            },
            "dark": {
                "positive_class": "brightness=-0.25, gamma=0.7",
                **dark_metrics,
            },
        },
        "accuracy": blur_metrics["accuracy"],
        "auc": blur_metrics["auc"],
        "f1": blur_metrics["f1"],
        "positive_class": "blur+gaussian-noise frames",
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")
    for name, block in payload["conditions"].items():
        print(
            f"{name}: acc={block['accuracy']:.3f} auc={block['auc']:.3f} "
            f"f1={block['f1']:.3f}",
            flush=True,
        )
    print(f"wrote {OUTPUT.relative_to(REPO_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
