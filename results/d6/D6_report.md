# D6: calibration of the cascade score

Isotonic maps fitted on 6,367 calibrate rows, measured on 6,366 eval rows.

| Score | ECE | Brier |
|---|--:|--:|
| Cascade | 0.0042 | 0.1115 |
| B8 | 0.0058 | 0.1101 |
| SelfCheck-NLI | 0.0009 | 0.1144 |
| B8, unmapped | 0.2921 | 0.2066 |
| Constant 0.866 | 0.0000 | 0.1160 |

The last row predicts the average hallucination rate for every answer. A score is only informative if its Brier score is clearly below that row, however small its ECE is.

Labels are provisional NLI labels, so this is calibration against those labels.
