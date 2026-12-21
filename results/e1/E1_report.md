# E1: confidence and correctness

6,366 eval answers. An answer is confident when its mean token log-probability is above -1.025, the calibrate median.

## 90% recall target

Stage 1 certifies **267 confident hallucinations** as safe: 10.1% of all confident hallucinations and 67.3% of everything it certifies.

| Quadrant | Answers | Certified by stage 1 | Accepted by the cascade | Accepted by B8 alone |
|---|--:|--:|--:|--:|
| confident correct | 560 | 120 (21.4%) | 167 (29.8%) | 194 (34.6%) |
| confident hallucination | 2,656 | 267 (10.1%) | 398 (15.0%) | 475 (17.9%) |
| unsure correct | 293 | 1 (0.3%) | 21 (7.2%) | 4 (1.4%) |
| unsure hallucination | 2,857 | 9 (0.3%) | 111 (3.9%) | 28 (1.0%) |

## 95% recall target

Stage 1 certifies **124 confident hallucinations** as safe: 4.7% of all confident hallucinations and 63.3% of everything it certifies.

| Quadrant | Answers | Certified by stage 1 | Accepted by the cascade | Accepted by B8 alone |
|---|--:|--:|--:|--:|
| confident correct | 560 | 71 (12.7%) | 99 (17.7%) | 118 (21.1%) |
| confident hallucination | 2,656 | 124 (4.7%) | 193 (7.3%) | 249 (9.4%) |
| unsure correct | 293 | 0 (0.0%) | 10 (3.4%) | 1 (0.3%) |
| unsure hallucination | 2,857 | 1 (0.0%) | 46 (1.6%) | 9 (0.3%) |

Every certified confident hallucination is listed with its text in `e1_confident_hallucinations_certified.csv`.

Labels are provisional NLI labels, so some of these cases may be labelling errors.
