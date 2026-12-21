# E2: where the two detectors disagree

669 of 6,366 eval answers (10.5%), at the cascade's 90%-target thresholds: B8 0.2928, SelfCheck-NLI 0.2455.

| Disagreement | Answers | Labelled hallucinated |
|---|--:|--:|
| b8_flags_selfcheck_safe | 300 | 233 (77.7%) |
| b8_safe_selfcheck_flags | 369 | 258 (69.9%) |

The hallucination rate over all eval answers is 86.6%. Counts per subset are in `e2_summary.csv`.

**Manual review: 0 of 669 read.** The cases are in `e2_disagreements_for_review.csv`.

Labels are provisional NLI labels, so a disagreement can also be a labelling error.
