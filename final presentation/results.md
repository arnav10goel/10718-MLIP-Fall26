## Model selection criterion

|  | Gemini 3.5 Flash-Lite | GLM 5.3 Flash | Muse Spark | Gemini 4 Argon |
| --- | --- | --- | --- | --- |
| Average F2 | 0.27 | 0.10 | 0.27 | 0.53 |
| Inference latency | 42.3 s | 30.0 s | 10.6 s | 16.1 s |

## Covariate shift

| Condition | F2 |
| --- | --- |
| Original | 0.53 |
| Low res | 0.45 |
| Darkened | 0.35 |

![Covariate shift](figures/covariate.png)

## Label shift

|  | 50-50 | 80-20 | 20-80 |
| --- | --- | --- | --- |
| Precision | 0.67 | 0.28 | 0.85 |
| Recall | 0.50 | 0.50 | 0.42 |
| F2 | 0.53 | 0.43 | 0.47 |

![Label shift](figures/label.png)

## Domain shift

|  | Gemini 4 Argon | Gemini 3.8 Flash | Muse Spark | GLM 5.3 Flash |
| --- | --- | --- | --- | --- |
| Selection tasks | 0.71 | 0.38 | 0.71 | 0.38 |
| Selection tasks held-out | 0.67 | 0.59 | 0.00 | 0.00 |
| Unseen tasks | 0.36 | 0.00 | 0.19 | — |

![Domain shift](figures/domain_grouped.png)

## Logistic classifier

| Modification | Detection F1 |
| --- | --- |
| Blur vs original | 1.00 |
| Darkened vs original | 0.94 |
