# 10718-MLIP-Fall26

Repository for the 10718 course project.

## GuideMe video monitor

The monitor compares a reference demonstration with an execution video and shows warnings for detected mistakes. It tracks open issues and model-reported corrections across checks. This is a prototype: model errors and delayed notifications are possible.

### Set up on a new laptop

From the repository checkout, use [uv](https://docs.astral.sh/uv/) to install the locked dependencies for Python 3.12.

```bash
uv sync --locked --python 3.12
```

Set `VLM_API_KEY` to your own CMU AI Gateway key in a local `.env` file or your shell environment. The default demo configuration requires gateway access to `gemini/gemini-4-argon` and available credits. `.env` is ignored by Git. The legacy SDK-backed VLM paths use the optional dependencies from `uv sync --locked --python 3.12 --extra vlm`.

### Try your own videos

Use a correct reference and an execution of the same task. Start with a short clip containing a clearly visible mistake and, if possible, a visible correction. Use absolute paths to MP4 files and quote paths that contain spaces. No dataset download or annotations are required.

```bash
uv run --locked python scripts/demo_videos.py custom \
  --reference "$HOME/Videos/reference.mp4" \
  --execution "$HOME/Videos/execution.mp4" \
  --stop-at 30 --budget 5
```

Replace both paths with your own. Set `--stop-at` to an execution timestamp shorter than the clip, or omit it to run through the end. To focus on an action late in a longer recording, make a short execution clip that includes the lead-in and aftermath. The model receives sampled frames from the supplied reference and the execution footage available at each check. Use only videos you can share with the configured gateway.

Open the printed localhost URL. The execution starts paused. Press **Play** to begin paid monitoring, and **Pause** or **Stop** to halt playback. The prerecorded demo continues when the browser is hidden. `--budget 5` configures a $5 per-run guard based on assumed model limits and rates. The gateway bills actual usage separately. The launcher prints the local run directory, where you can inspect the trace and summary.

The `blocks`, `circuit`, and `ion` presets use the corresponding files under `data/raw/egooops/videos-processed-720p/` (or `$GUIDEME_DATA_ROOT/raw/egooops/videos-processed-720p/`). See the paths in `scripts/demo_videos.py`; pass `--reference` and `--execution` to override them. Videos and run artifacts are local and ignored by Git. The monitor settings are in `configs/demo_monitor.example.json`.

### Step coach (annotated reference steps)

For recorded tasks with step timestamps (for example Replace SIM card), only the **current reference step** and the **execution window after the previous step finished** are sent to `gemini/gemini-4-argon`. Checks run every `--check-interval` seconds at `--fps` (default 5). `--reasoning-effort` controls the latency/recall tradeoff (`none` / `minimal` / `low` / `medium` / `high`).

```bash
uv run --locked python scripts/run_step_coach.py \
  --reference "$PWD/data/videos/ReplaceSIMCard/recorded/correct-1.mp4" \
  --execution "$PWD/data/videos/ReplaceSIMCard/recorded/incorrect-1.mp4" \
  --annotations "$PWD/data/prepared/recorded_annotations.json" \
  --check-interval 5 --fps 5 --reasoning-effort low
```

Add `--dry-run` to exercise the UI without gateway calls. Open the printed localhost URL and press **Play**.

## Existing baseline

## Goal

A test pair is one full video of a task done correctly and one video of someone doing it. If that match is much worse than matches between correct videos, that step was done wrong.

`scripts/replace_simcard.py` is the ReplaceSIMCard run of the shared runner in `scripts/task_runner.py`. Another task is a copy of that file with its own step labels and video count.

## How similarity is measured

1. Download the task videos and the COIN annotations.
2. Keep only videos that share one step sequence: the same steps, once each, in the same order.
3. Sample each annotated region at 5 fps. A frame becomes either a histogram descriptor or a CLIP embedding. Both are L2-normalized.
4. DTW aligns the two sequences. It can match one frame to several frames, so a slower or longer clip still lines up. The local cost of pairing frame \(i\) with frame \(j\) is the cosine distance \(c(i,j) = 1 - f_i \cdot g_j\).
5. The reported distance is the average of \(c(i,j)\) along the alignment path, inside each step. The raw DTW sum is not used, because it grows just because the path is longer.

| Module | Features |
| --- | --- |
| `scripts/classical_pairwise_dtw.py` | 16-bin hue histogram, 8-bin saturation histogram, and a 4×4 grid of 9-bin gradient-orientation histograms, from a 64×64 frame. Each of the three parts is normalized on its own before they are joined, so colour and edges count equally |
| `scripts/ml_pairwise_dtw.py` | 512-D CLIP ViT-B/32 embedding (OpenAI weights), from a 224×224 frame |

## What the values mean

- **0** means the aligned frames point the same direction.
- **2** means they point in opposite directions. Histogram features are never negative, so their cost stays between 0 and 1.
- The **mean** is the typical cost across the correct pairs.
- The **standard deviation** is how much that cost varies among correct pairs.
- The **cutoff** is mean + 2 standard deviations. A step whose cost is above that is a deviation.

Correct videos are not at 0. The phone, the hands, and the camera differ. CLIP puts correct videos closer together than the histograms do.

## Run

Set the task name in `TASKS` inside `scripts/coin_tasks.py`. The name must match the `class` field in COIN. From the repo root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_coin.py
.venv/bin/python scripts/prepare_coin.py
```

`download_coin.py` saves videos to `data/videos/<task>/<youtube_id>.mp4`. `prepare_coin.py` writes `data/prepared/manifest.jsonl` with the official `training` and `testing` split.

### Label recorded videos

Put the recordings in `data/videos/ReplaceSIMCard/recorded/`, then open the local annotation viewer:

```bash
.venv/bin/python scripts/annotate_recordings.py
```

For each video, pause at the first and last visible frame of each of the three actions and mark its start and end. The viewer infers the correct/incorrect outcome from the filename, presets step 2 as the deviation in incorrect videos, and lets you change either value. It saves automatically to `data/prepared/recorded_annotations.json`.

The cutoff is every pair among the 48 canonical videos. Score the recordings against that cutoff after they are annotated:

```bash
.venv/bin/python scripts/replace_simcard.py cutoff
.venv/bin/python scripts/replace_simcard.py score
.venv/bin/python scripts/replace_simcard.py score --no-recording-annotations
```

`cutoff --encoder classical` or `cutoff --encoder clip` runs one feature type. A feature cache is reused when the video list is unchanged. Histogram features saved before the per-part normalization are computed again.

The detailed pair scores and per-recording averages are written to `data/prepared/recorded_similarity.json`. Correct/incorrect labels are copied into that output for evaluation but are not used to compute the alignments. The cutoff table, both labeling conditions, and the timestamp comparison are in `REPORT.md`.

### Ask a VLM (Gemini, or an open model on Modal)

`scripts/run_offline_vlm.py` gives a model the reference video, its checklist and an execution, and writes the model's per-step verdict to a JSON report. With `GEMINI_API_KEY` in `.env`:

```bash
.venv/bin/python -m scripts.run_offline_vlm --reference ref.mp4 --checklist ref.csv \
    --execution my_attempt.mp4 --output runs/attempt_gemini.json
```

For an open model on Modal, such as GLM-5.3-Flash, see the Modal setup in `experiments/offline_vlm/README.md`, then add `--backend openai --video --model zai-org/GLM-5.3-Flash --max-tokens 32768 --base-url <endpoint URL>/v1`.

## Example: ReplaceSIMCard

The original 48-video run is ReplaceSIMCard, task id 141. The scripts keep the 48 downloaded videos whose annotation is exactly these three steps, once each, in this order:

1. use the needle to open the SIM card slot
2. put the SIM card into the SIM card slot
3. press the SIM card slot back

Those clips are listed in `replace_simcard_videos.json` and stored in `data/videos/ReplaceSIMCard/used/`. There are 48 choose 2 = 1128 pairs. The summaries are `data/prepared/sim_classical_dtw_summary.json` and `data/prepared/sim_clip_dtw_summary.json`.

| Step | Histograms | CLIP | Histogram cutoff | CLIP cutoff |
| --- | --- | --- | --- | --- |
| Open the slot | 0.431 ± 0.114 | 0.196 ± 0.044 | 0.66 | 0.28 |
| Put the SIM in | 0.401 ± 0.114 | 0.197 ± 0.050 | 0.63 | 0.30 |
| Press the tray back | 0.417 ± 0.113 | 0.202 ± 0.047 | 0.64 | 0.30 |
| Whole video | 0.413 ± 0.103 | 0.200 ± 0.039 | 0.62 | 0.28 |

A cropped insert that costs more than about 0.30 in CLIP, or 0.63 with the histograms, is outside the normal range for "put the SIM in." A backwards card should push that step over the cutoff. A tray left halfway out should push "press the SIM card slot back" over 0.30 in CLIP, or 0.64 with the histograms.

The histogram column uses the per-part normalization above. Before that fix, edge values held about 99% of the feature and the same run gave 0.537 ± 0.101, 0.486 ± 0.088, 0.526 ± 0.097 and 0.504 ± 0.077 (see `experiments/histogram_fix/`).
