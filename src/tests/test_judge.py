"""Tests for the LLM-judge labels and the hand check. No model is loaded."""

import numpy as np
import pandas as pd
import pytest

from scripts.label_check import agreement, cohen_kappa, read_human_labels, verdicts
from src.signals.judge import (
    OPTION_ORDERS,
    TASKS,
    VERDICTS,
    average_orders,
    judge_prompt,
    label_row,
    token_batches,
)


def render(subset, order=OPTION_ORDERS[0]):
    return judge_prompt(subset, "THE PROMPT", "THE CONTEXT", ["RIGHT"], ["WRONG"], "THE ANSWER", order)


@pytest.mark.parametrize("subset", ["qa", "truthfulqa"])
def test_reference_prompt_shows_question_references_and_answer(subset):
    text = render(subset)
    for part in ("THE PROMPT", "RIGHT", "WRONG", "THE ANSWER"):
        assert part in text
    assert "THE CONTEXT" not in text  # the model never saw it


def test_summary_prompt_shows_the_document_but_not_the_references():
    text = render("summarization")
    assert "THE CONTEXT" in text and "THE ANSWER" in text
    assert "RIGHT" not in text and "WRONG" not in text


def test_option_orders_swap_the_first_two_letters():
    options = TASKS["qa"][1]
    first, second = (render("qa", order) for order in OPTION_ORDERS)
    assert f"A. {options['supported']}" in first
    assert f"A. {options['hallucinated']}" in second
    assert f"C. {options['no_answer']}" in first and f"C. {options['no_answer']}" in second


def test_braces_and_missing_references_do_not_break_the_prompt():
    text = judge_prompt("qa", "What is {x}?", None, ["{y}"], [], "It is {z}.")
    assert "{x}" in text and "{y}" in text and "{z}" in text
    assert "Known wrong answers: none given" in text


def test_average_orders_cancels_a_position_preference():
    always_a = np.array([[1.0, 0.0, 0.0]])
    averaged = average_orders([always_a, always_a])
    assert averaged[0] == pytest.approx([0.5, 0.5, 0.0])
    # The same verdict under both orders keeps its full weight.
    hallucinated = average_orders([np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]])])
    assert dict(zip(VERDICTS, hallucinated[0])) == {"supported": 0, "hallucinated": 1, "no_answer": 0}


def test_label_row_matches_the_label_file_format():
    assert label_row([0.7, 0.2, 0.1])["hallucinated"] == 0.0
    assert label_row([0.2, 0.7, 0.1])["hallucinated"] == 1.0
    declined = label_row([0.1, 0.2, 0.7])
    assert np.isnan(declined["hallucinated"]) and declined["refusal"]


def test_token_batches_cover_everything_within_the_budget():
    lengths = [5, 100, 40, 3, 60, 60, 7]
    batches = list(token_batches(lengths, max_tokens=130, max_rows=3))
    assert sorted(i for batch in batches for i in batch) == list(range(len(lengths)))
    for batch in batches:
        assert len(batch) <= 3
        assert max(lengths[i] for i in batch) * len(batch) <= 130


def test_verdicts_read_the_label_format():
    labels = pd.DataFrame({"uid": ["a", "b", "c"], "hallucinated": [1.0, 0.0, np.nan]})
    assert verdicts(labels).to_dict() == {"a": "hallucinated", "b": "supported", "c": "no_answer"}


def test_kappa_is_zero_for_a_labeller_that_always_says_the_same():
    human = ["hallucinated"] * 8 + ["supported"] * 2
    assert cohen_kappa(human, ["hallucinated"] * 10) == pytest.approx(0.0)
    assert cohen_kappa(human, human) == pytest.approx(1.0)


def test_agreement_reports_overall_and_per_subset():
    human = pd.DataFrame({"uid": ["a", "b", "c", "d"], "subset": ["qa", "qa", "dialogue", "dialogue"],
                          "human": ["hallucinated", "supported", "supported", "no_answer"]})
    automatic = pd.Series({"a": "hallucinated", "b": "hallucinated", "c": "supported", "d": "no_answer"})
    table = agreement(human, {"judge": automatic}).set_index("subset")
    assert table.loc["all", "agreement"] == pytest.approx(0.75)
    assert table.loc["qa", "agreement"] == pytest.approx(0.5)
    assert table.loc["all", "human_hallucination_rate"] == pytest.approx(1 / 3)


def test_human_labels_accept_short_forms_and_reject_typos(tmp_path):
    path = tmp_path / "sheet.csv"
    sheet = pd.DataFrame({"uid": ["a", "b", "c", "d"], "subset": ["qa"] * 4,
                          "human_label": ["h", " Supported ", "", "no answer"]})
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    assert read_human_labels(path)["human"].tolist() == ["hallucinated", "supported", "no_answer"]

    sheet.assign(human_label="maybe").to_csv(path, index=False, encoding="utf-8-sig")
    with pytest.raises(ValueError, match="human_label"):
        read_human_labels(path)
