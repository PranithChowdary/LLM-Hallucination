"""
D1 - two-stage router with one conformal guarantee on the whole cascade.

    stage 1 (cheap)      score < tau1  -> certified safe, accepted
                         otherwise     -> escalated to stage 2
    stage 2 (expensive)  score >= tau2 -> flagged as a hallucination
                         otherwise     -> accepted

A hallucination is missed if stage 1 certifies it or stage 2 accepts it.
Calibrating the two thresholds separately would only give a loose guarantee,
because the two miss rates add up. Instead both thresholds move together:

1. Each score is mapped to the share of reference hallucinations that score
   no higher (an empirical CDF, between 0 and 1). The reference set must be
   separate from the calibration and evaluation rows.
2. The cascade score is min(F1 / share, F2 / (1 - share)). Flagging when it is
   >= lam is the same as escalating when F1 >= share * lam and then flagging
   when F2 >= (1 - share) * lam, so one number describes the whole router.
3. C1 sets lam on the calibration hallucinations.

The map is fixed before calibration, so C1's guarantee holds for the final
decision: expected recall of the cascade >= 1 - alpha.

``stage1_share`` is how the allowed misses are divided: 0 is stage 2 alone,
1 is stage 1 alone, 0.5 gives both the same budget. Choose it before looking
at the evaluation rows. Convention, as in C1: higher score = more likely
hallucination.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.calibration.conformal import calibrate_recall_threshold


def _reference(scores, labels) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    positives = np.sort(scores[np.asarray(labels) == 1])
    if len(positives) == 0:
        raise ValueError("no hallucinated (label == 1) reference examples")
    if np.isnan(positives).any():
        raise ValueError("reference scores contain NaN")
    return positives


def _ecdf(reference: np.ndarray, scores) -> np.ndarray:
    rank = np.searchsorted(reference, np.asarray(scores, dtype=float), side="right")
    return rank / (len(reference) + 1)


def _raw_threshold(reference: np.ndarray, level: float) -> float:
    """Smallest score whose empirical CDF reaches ``level``."""
    # The tolerance removes rounding noise: level is a rank / (n + 1).
    rank = int(np.ceil(level * (len(reference) + 1) - 1e-6))
    if rank <= 0:
        return -np.inf
    if rank > len(reference):
        return np.inf
    return float(reference[rank - 1])


@dataclass(frozen=True)
class Route:
    certified: np.ndarray      # accepted by stage 1, stage 2 never runs
    stage2_called: np.ndarray  # escalated, so the extra samples are generated
    flagged: np.ndarray        # final decision


@dataclass(frozen=True)
class CascadeRouter:
    stage1_reference: np.ndarray
    stage2_reference: np.ndarray
    stage1_share: float

    @classmethod
    def fit(cls, stage1_scores, stage2_scores, labels, stage1_share: float = 0.5):
        """Fix the score maps on reference rows (not calibration, not evaluation)."""
        if not 0.0 <= stage1_share <= 1.0:
            raise ValueError("stage1_share must be between 0 and 1")
        return cls(_reference(stage1_scores, labels), _reference(stage2_scores, labels),
                   float(stage1_share))

    def _components(self, stage1_scores, stage2_scores) -> tuple[np.ndarray, np.ndarray]:
        first = _ecdf(self.stage1_reference, stage1_scores)
        second = _ecdf(self.stage2_reference, stage2_scores)
        share = self.stage1_share
        first = first / share if share > 0 else np.full_like(first, np.inf)
        second = second / (1 - share) if share < 1 else np.full_like(second, np.inf)
        # Equal ranks must compare equal after the division, whatever the share.
        return np.round(first, 12), np.round(second, 12)

    def score(self, stage1_scores, stage2_scores) -> np.ndarray:
        """Cascade score: the router flags an answer exactly when this is >= lam."""
        return np.minimum(*self._components(stage1_scores, stage2_scores))

    def calibrate(self, stage1_scores, stage2_scores, labels, alpha: float) -> float:
        """lam for a target recall of 1 - alpha (C1 on the cascade score)."""
        return calibrate_recall_threshold(
            self.score(stage1_scores, stage2_scores), labels, alpha
        )

    def thresholds(self, lam: float) -> tuple[float, float]:
        """lam as thresholds on the raw stage-1 and stage-2 scores."""
        if np.isneginf(lam):
            return -np.inf, -np.inf
        return (_raw_threshold(self.stage1_reference, self.stage1_share * lam),
                _raw_threshold(self.stage2_reference, (1 - self.stage1_share) * lam))

    def route(self, stage1_scores, stage2_scores, lam: float) -> Route:
        first, second = self._components(stage1_scores, stage2_scores)
        certified = first < lam
        # Stage 2 is skipped when it could never change the decision.
        useful = self.stage1_share < 1 and not np.isneginf(lam)
        called = ~certified if useful else np.zeros(len(certified), dtype=bool)
        return Route(certified, called, ~certified & (second >= lam))
