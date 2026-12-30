"""
Tests for the D1 router and D2 costs, on synthetic scores where the right
answer is known.
"""

import numpy as np
import pytest

from src.cascade.costs import SAMPLES_PER_CALL, STAGE1_SECONDS, routing_cost, stage2_seconds
from src.cascade.router import CascadeRouter


def make_data(rng, n, pos_rate=0.8):
    labels = (rng.random(n) < pos_rate).astype(int)
    stage1 = labels * 0.8 + rng.normal(0, 1, n)
    stage2 = labels * 1.2 + 0.3 * stage1 + rng.normal(0, 1, n)  # correlated stages
    return stage1, stage2, labels


@pytest.mark.parametrize("share", [0.25, 0.5, 0.75])
def test_router_decision_is_a_threshold_on_the_cascade_score(share):
    rng = np.random.default_rng(0)
    router = CascadeRouter.fit(*make_data(rng, 2000), stage1_share=share)
    cal = make_data(rng, 2000)
    lam = router.calibrate(*cal, alpha=0.1)
    s1, s2, _ = make_data(rng, 3000)
    route = router.route(s1, s2, lam)
    np.testing.assert_array_equal(route.flagged, router.score(s1, s2) >= lam)


@pytest.mark.parametrize("share", [0.25, 0.5, 0.75])
def test_raw_thresholds_give_the_same_decisions(share):
    rng = np.random.default_rng(1)
    router = CascadeRouter.fit(*make_data(rng, 2000), stage1_share=share)
    cal = make_data(rng, 2000)
    lam = router.calibrate(*cal, alpha=0.1)
    tau1, tau2 = router.thresholds(lam)
    # The calibration rows include the one that set lam, where rounding would show.
    for s1, s2, _ in (cal, make_data(rng, 3000)):
        route = router.route(s1, s2, lam)
        np.testing.assert_array_equal(route.certified, s1 < tau1)
        np.testing.assert_array_equal(route.flagged, (s1 >= tau1) & (s2 >= tau2))


@pytest.mark.parametrize("alpha", [0.05, 0.10])
@pytest.mark.parametrize("share", [0.0, 0.25, 0.5, 1.0])
def test_mean_cascade_recall_reaches_the_target(alpha, share):
    rng = np.random.default_rng(2)
    router = CascadeRouter.fit(*make_data(rng, 3000), stage1_share=share)
    recalls = []
    for _ in range(600):
        lam = router.calibrate(*make_data(rng, 500), alpha=alpha)
        s1, s2, labels = make_data(rng, 2000)
        recalls.append(router.route(s1, s2, lam).flagged[labels == 1].mean())
    assert np.mean(recalls) >= 1 - alpha - 0.004
    assert np.mean(recalls) <= 1 - alpha + 0.01  # exact, not just a loose bound


def test_certified_answers_are_accepted_and_never_reach_stage_2():
    rng = np.random.default_rng(3)
    data = make_data(rng, 2000)
    router = CascadeRouter.fit(*data, stage1_share=0.5)
    route = router.route(data[0], data[1], router.calibrate(*data, alpha=0.1))
    assert route.certified.any() and route.flagged.any()
    assert not (route.certified & route.flagged).any()
    np.testing.assert_array_equal(route.stage2_called, ~route.certified)


def test_share_extremes_are_the_single_detectors():
    rng = np.random.default_rng(4)
    data = make_data(rng, 2000)
    stage1_only = CascadeRouter.fit(*data, stage1_share=1.0)
    route = stage1_only.route(data[0], data[1], stage1_only.calibrate(*data, alpha=0.1))
    assert not route.stage2_called.any()
    np.testing.assert_array_equal(route.flagged, ~route.certified)

    stage2_only = CascadeRouter.fit(*data, stage1_share=0.0)
    route = stage2_only.route(data[0], data[1], stage2_only.calibrate(*data, alpha=0.1))
    assert route.stage2_called.all()
    assert not route.certified.any()


def test_too_few_calibration_positives_flags_everything_for_free():
    rng = np.random.default_rng(5)
    s1, s2, labels = make_data(rng, 500)
    router = CascadeRouter.fit(s1, s2, labels)
    lam = router.calibrate([0.1, 0.2], [0.1, 0.2], [1, 1], alpha=0.05)
    route = router.route(s1, s2, lam)
    assert route.flagged.all()
    assert not route.stage2_called.any()
    assert router.thresholds(lam) == (-np.inf, -np.inf)


def test_router_rejects_bad_input():
    with pytest.raises(ValueError):
        CascadeRouter.fit([0.1, 0.2], [0.1, 0.2], [0, 0])
    with pytest.raises(ValueError):
        CascadeRouter.fit([0.1, 0.2], [0.1, 0.2], [1, 1], stage1_share=1.5)


def test_routing_cost_counts_only_escalated_answers():
    seconds = stage2_seconds(["qa", "qa", "summarization"])
    cost = routing_cost([True, False, True], [100, 200, 300], [STAGE1_SECONDS] * 3, seconds,
                        uses_stage1=True)
    assert cost["stage2_calls"] == 2
    assert cost["extra_llm_generations"] == 2 * SAMPLES_PER_CALL
    assert cost["extra_tokens"] == 400
    assert seconds[2] > seconds[0]
    assert cost["gpu_seconds"] == pytest.approx(seconds[0] + seconds[2] + 3 * STAGE1_SECONDS)
    assert cost["generation_reduction_vs_always_on"] == pytest.approx(1 / 3)


def test_always_on_stage_2_saves_nothing():
    cost = routing_cost([True, True], [1, 1], [0.1, 0.1], [2.0, 3.0], uses_stage1=False)
    assert cost["generation_reduction_vs_always_on"] == 0.0
    assert cost["gpu_seconds_reduction_vs_always_on"] == pytest.approx(0.0)
