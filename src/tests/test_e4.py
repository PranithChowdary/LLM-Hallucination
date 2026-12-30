"""Tests for the E4 pipeline pieces that need no model."""

import numpy as np
import pandas as pd
import pytest

from scripts.e4_second_model import FRAME_COLUMNS, answer_lengths, build_frame
from src.signals.single_pass import text_features, token_features


def test_token_features_match_the_b1_definitions():
    log_probs = np.log([0.9, 0.4, 0.8, 0.1])
    out = token_features(log_probs, [0.1, 0.2, 0.3, 0.4])
    assert out["b1_mean_token_log_probability"] == pytest.approx(log_probs.mean())
    assert out["b1_min_token_log_probability"] == pytest.approx(np.log(0.1))
    assert out["b1_variance_token_log_probability"] == pytest.approx(pd.Series(log_probs).var())
    assert out["b1_average_token_entropy"] == pytest.approx(0.25)
    assert out["b1_low_confidence_token_fraction"] == pytest.approx(0.5)
    assert out["b1_output_token_length"] == 4


def test_a_one_token_answer_has_zero_variance():
    assert token_features([-0.5], [0.1])["b1_variance_token_log_probability"] == 0.0


def test_text_features_use_the_feature_table_names():
    out = text_features("Perhaps Paris is in France. Paris is old.")
    assert out["ling_word_count"] == 8
    assert out["ling_hedge_count"] == 1
    assert out["ling_repeated_word_count"] == 2


def test_answer_lengths_stop_at_the_first_end_token():
    tokens = np.array([[5, 6, 2, 2], [5, 6, 7, 8], [2, 2, 2, 2], [5, 9, 2, 2]])
    lengths, stopped = answer_lengths(tokens, eos_ids=[2, 9])
    assert lengths.tolist() == [2, 4, 0, 1]
    assert stopped.tolist() == [True, False, True, True]


def make_scores(uids):
    return pd.DataFrame({"uid": uids, "b1_x": 1.0, "ling_y": 2.0,
                         **{column: 0.5 for column in FRAME_COLUMNS}})


def make_labels():
    return pd.DataFrame({"uid": ["a", "b"], "subset": ["qa", "qa"], "refusal": [False, True],
                         "hallucinated": [1.0, np.nan], "label_method": "llm-judge-v1"})


def test_frame_keeps_answers_without_a_verdict():
    frame = build_frame(make_labels(), make_scores(["b", "a"]))
    assert frame["uid"].tolist() == ["a", "b"]
    assert frame["hallucinated"].isna().tolist() == [False, True]
    assert {"b1_x", "ling_y", *FRAME_COLUMNS} <= set(frame.columns)


def test_frame_refuses_missing_scores():
    with pytest.raises(ValueError, match="Scores missing"):
        build_frame(make_labels(), make_scores(["a"]))
