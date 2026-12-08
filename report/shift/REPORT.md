# Distribution shift

Argon (`gemini/gemini-4-argon`, reasoning effort high) is a frozen hosted VLM. It is not trained on the 24 phone videos. Train/test language below applies only to a confidence cutoff chosen on a 6-video seen slice and to a CLIP logistic detector of synthetic degradations on COIN. Phone sets are tiny (6 videos per task, 3 correct / 3 incorrect). Empty-JSON and timeouts count as misses on incorrect videos, not false positives on correct videos. Precision, recall, and F-scores are **—** when the denominator is 0.

Video-level rule: an incorrect video is a catch if any midpoint on the annotated mistake step is `deviation=yes` (CPR incorrect3: step 3 or 4). A correct video is a false positive if any midpoint is flagged.

## 1. Covariate shift

Same 24 recordings and the same midpoint protocol. Only the **execution** is changed: low quality (long side ~240px then Gaussian blur) or darkened (`eq=brightness=-0.25:gamma=0.7`). Reference clips are unchanged. Original Argon-high probes are the unmodified arm; each degraded arm is a new 120-call run.

| Condition | Task | Recall | Precision | FPR | F1 | F2 | TP/FP/FN/TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original | Clean toilet | 0.33 | 1.00 | 0.00 | 0.50 | 0.38 | 1/0/2/3 |
| Original | CPR | 0.67 | 0.67 | 0.33 | 0.67 | 0.67 | 2/1/1/2 |
| Original | Replace battery | 0.00 | 0.00 | 0.33 | 0.00 | 0.00 | 0/1/3/2 |
| Original | Smoothie | 1.00 | 0.75 | 0.33 | 0.86 | 0.94 | 3/1/0/2 |
| Original | Pooled | 0.50 | 0.67 | 0.25 | 0.57 | 0.53 | 6/3/6/9 |
| Low quality | Clean toilet | 0.33 | 1.00 | 0.00 | 0.50 | 0.38 | 1/0/2/3 |
| Low quality | CPR | 0.33 | 1.00 | 0.00 | 0.50 | 0.38 | 1/0/2/3 |
| Low quality | Replace battery | 0.33 | 0.50 | 0.33 | 0.40 | 0.36 | 1/1/2/2 |
| Low quality | Smoothie | 0.67 | 0.67 | 0.33 | 0.67 | 0.67 | 2/1/1/2 |
| Low quality | Pooled | 0.42 | 0.71 | 0.17 | 0.53 | 0.45 | 5/2/7/10 |
| Darkened | Clean toilet | 0.33 | 1.00 | 0.00 | 0.50 | 0.38 | 1/0/2/3 |
| Darkened | CPR | 0.67 | 0.50 | 0.67 | 0.57 | 0.62 | 2/2/1/1 |
| Darkened | Replace battery | 0.00 | 0.00 | 0.33 | 0.00 | 0.00 | 0/1/3/2 |
| Darkened | Smoothie | 0.33 | 0.33 | 0.67 | 0.33 | 0.33 | 1/2/2/1 |
| Darkened | Pooled | 0.33 | 0.44 | 0.42 | 0.38 | 0.35 | 4/5/8/7 |

## 2. Label shift (test prevalence)

No new VLM calls. The 24 videos are 12 correct + 12 incorrect. 80-20 and 20-80 are 5 random subsets (seeds 0–4). With two videos in the minority class the range is wide; that is the prevalence sensitivity.

| Split | Recall | Precision | FPR | F1 | F2 |
| --- | --- | --- | --- | --- | --- |
| 50-50 (all 24) | 0.50 | 0.67 | 0.25 | 0.57 | 0.53 |
| 80-20 (mean [min–max]) | 0.50 [0.00–1.00] | 0.28 [0.00–0.50] | 0.24 [0.20–0.30] | 0.36 [0.00–0.67] | 0.43 [0.00–0.83] |
| 20-80 (mean [min–max]) | 0.42 [0.40–0.50] | 0.85 [0.67–1.00] | 0.40 [0.00–1.00] | 0.56 [0.50–0.67] | 0.47 [0.43–0.56] |

## 3. Domain shift

Selection tasks are the six videos where Argon, Gemini, Muse, and GLM each catch at least one mistake: toilet-correct1, toilet-correct2, toilet-correct3, toilet-incorrect2, toilet-incorrect3, and smoothie vid_4_wrong. Selection-tasks held-out is the rest of toilet and smoothie. Unseen tasks are all of CPR and battery. A confidence cutoff of **0.00** was chosen to maximize F2 on the selection slice, then frozen (no stricter cutoff beat F2 at 0, so gating is the same as ungated). Six videos is too small for a stable cutoff; counts are the result.

Selection tasks: toilet-correct1.mp4, toilet-correct2.mp4, toilet-correct3.mp4, toilet-incorrect2.mp4, toilet-incorrect3.mp4, vid_4_wrong.mp4.

| Slice | Gating | Recall | Precision | FPR | F1 | F2 | TP/FP/FN/TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Selection tasks | none | 0.67 | 1.00 | 0.00 | 0.80 | 0.71 | 2/0/1/3 |
| Selection tasks | conf≥0.00 | 0.67 | 1.00 | 0.00 | 0.80 | 0.71 | 2/0/1/3 |
| Selection tasks held-out | none | 0.67 | 0.67 | 0.33 | 0.67 | 0.67 | 2/1/1/2 |
| Selection tasks held-out | conf≥0.00 | 0.67 | 0.67 | 0.33 | 0.67 | 0.67 | 2/1/1/2 |
| Unseen tasks (CPR+battery) | none | 0.33 | 0.50 | 0.33 | 0.40 | 0.36 | 2/2/4/4 |
| Unseen tasks (CPR+battery) | conf≥0.00 | 0.33 | 0.50 | 0.33 | 0.40 | 0.36 | 2/2/4/4 |

The same video split scored on earlier **full-video** zero-shot cuts at 2 fps (not Argon step-coach midpoints). GLM-5.3-Flash and Muse Spark ran on Modal; Gemini 3.5 Flash-Lite is the matching gateway run from that grid. Incorrect videos count as a catch if any predicted step in the annotated mistake set is `deviation=yes`.

| Model | Slice | Recall | Precision | FPR | F1 | F2 | TP/FP/FN/TN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GLM-5.3-Flash fps2 zero-shot | Selection tasks | 0.33 | 1.00 | 0.00 | 0.50 | 0.38 | 1/0/2/3 |
| GLM-5.3-Flash fps2 zero-shot | Selection tasks held-out | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0/3/3/0 |
| GLM-5.3-Flash fps2 zero-shot | Unseen tasks | 0.00 | — | 0.00 | — | — | 0/0/6/6 |
| Muse Spark fps2 zero-shot | Selection tasks | 0.67 | 1.00 | 0.00 | 0.80 | 0.71 | 2/0/1/3 |
| Muse Spark fps2 zero-shot | Selection tasks held-out | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0/3/3/0 |
| Muse Spark fps2 zero-shot | Unseen tasks | 0.17 | 0.50 | 0.17 | 0.25 | 0.19 | 1/1/5/5 |
| Gemini 3.5 Flash-Lite fps2 zero-shot | Selection tasks | 0.33 | 1.00 | 0.00 | 0.50 | 0.38 | 1/0/2/3 |
| Gemini 3.5 Flash-Lite fps2 zero-shot | Selection tasks held-out | 0.67 | 0.40 | 1.00 | 0.50 | 0.59 | 2/3/1/0 |
| Gemini 3.5 Flash-Lite fps2 zero-shot | Unseen tasks | 0.00 | 0.00 | 0.17 | 0.00 | 0.00 | 0/1/6/5 |

## 4. Logistic detector of synthetic degradation

This is the lecture monitoring analog: a classifier that tells unmodified COIN frames from the same videos with a synthetic degradation applied at frame time. It is **not** a phone-vs-COIN detector. Features are the mean L2-normalized CLIP ViT-B/32 embedding (5 fps). Split is 70/30 by video id (56 train videos, 25 test), stratified by task. Videos: CleanToilet 3, MakeStrawberrySmoothie 17, ReplaceBatteryOnTVControl 13, ReplaceSIMCard 48. PerformCPR had no canonical COIN clip on disk and was skipped.

| Condition | Accuracy | AUC | F1 |
| --- | --- | --- | --- |
| Blur + Gaussian noise | 1.000 | 1.000 | 1.000 |
| Darkened (brightness −0.25, gamma 0.7) | 0.940 | 0.981 | 0.939 |

High AUC means CLIP mean embeddings separate these synthetic looks from clean frames, so a cheap logistic monitor can flag that kind of covariate shift. It does not mean Argon will fail on the same videos.

