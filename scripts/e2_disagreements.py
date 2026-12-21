"""
E2: every answer where the cheap filter and the expensive detector disagree.

Both are compared at the cascade's 90%-target thresholds:

    b8_safe_selfcheck_flags   stage 1 certifies it, SelfCheck-NLI would flag it.
                              The cascade never finds out.
    b8_flags_selfcheck_safe   stage 1 escalates it, SelfCheck-NLI accepts it.

The CSV holds the question, answer and reference so the cases can be read by
hand. Fill in manual_category, reviewer_notes and adjudicated_label there: a
rerun keeps what was filled in.

Needs results/cascade/ from scripts/run_cascade_d1_d3.py.
Outputs: results/e2/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.signals.common import (  # noqa: E402
    CALIBRATION_PATH,
    MAIN_ANSWERS_PATH,
    label_note,
    question_text,
)


CASCADE = ROOT / "results" / "cascade"
OUT = ROOT / "results" / "e2"
REVIEW = OUT / "e2_disagreements_for_review.csv"
TARGET = 0.90
MANUAL_COLUMNS = ["manual_category", "reviewer_notes", "adjudicated_label"]


def answer_text() -> pd.DataFrame:
    """uid, question, answer, reference. Summarization documents are left out."""
    main = pd.read_parquet(MAIN_ANSWERS_PATH, columns=["uid", "subset", "prompt", "generated_answer"])
    references = pd.read_parquet(CALIBRATION_PATH, columns=["uid", "reference_correct"])
    main["question"] = [question_text(p, s) for p, s in zip(main["prompt"], main["subset"])]
    references["reference"] = references["reference_correct"].map(
        lambda values: " | ".join(str(v) for v in values))
    text = main[["uid", "question", "generated_answer"]].rename(columns={"generated_answer": "answer"})
    return text.merge(references[["uid", "reference"]], on="uid", how="left")


def keep_manual_review(cases: pd.DataFrame) -> pd.DataFrame:
    """Carry over what reviewers already filled in, and refuse to drop any of it."""
    if not REVIEW.exists():
        return cases.assign(**{column: "" for column in MANUAL_COLUMNS})
    old = pd.read_csv(REVIEW, dtype=str, keep_default_na=False)
    old = old[["uid"] + MANUAL_COLUMNS]
    lost = old[(old[MANUAL_COLUMNS] != "").any(axis=1) & ~old["uid"].isin(cases["uid"])]
    if len(lost):
        raise ValueError(f"{len(lost)} reviewed answers are no longer disagreements. "
                         f"Move {REVIEW} aside before rerunning.")
    return cases.merge(old, on="uid", how="left").fillna({c: "" for c in MANUAL_COLUMNS})


def main():
    frame = pd.read_parquet(CASCADE / "per_answer.parquet")
    report = json.loads((CASCADE / "report.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)

    target = next(t for t in report["targets"] if np.isclose(t["target_recall"], TARGET))
    tau1 = target["cascade_thresholds"]["b8"]
    tau2 = target["cascade_thresholds"]["selfcheck_nli"]
    b8_flags = frame["b8_gradient_boosting"] >= tau1
    selfcheck_flags = frame["selfcheck_nli"] >= tau2
    frame["disagreement"] = np.select(
        [~b8_flags & selfcheck_flags, b8_flags & ~selfcheck_flags],
        ["b8_safe_selfcheck_flags", "b8_flags_selfcheck_safe"], default="",
    )
    cases = frame[frame["disagreement"] != ""]

    table = cases.groupby(["disagreement", "subset"]).agg(
        answers=("uid", "size"), hallucinated=("hallucinated", "sum"),
        frac_hallucinated=("hallucinated", "mean"),
    ).reset_index()
    totals = cases.groupby("disagreement").agg(
        answers=("uid", "size"), hallucinated=("hallucinated", "sum"),
        frac_hallucinated=("hallucinated", "mean"),
    ).reset_index()
    table.to_csv(OUT / "e2_summary.csv", index=False)

    columns = ["uid", "subset", "disagreement", "hallucinated", "b8_gradient_boosting",
               "selfcheck_nli"]
    review = cases[columns].merge(answer_text(), on="uid", how="left")
    review = keep_manual_review(review.sort_values(["disagreement", "subset", "uid"]))
    review.to_csv(REVIEW, index=False)
    reviewed = int((review["manual_category"] != "").sum())

    lines = ["| Disagreement | Answers | Labelled hallucinated |", "|---|--:|--:|"]
    lines += [f"| {r.disagreement} | {r.answers:,} | {r.hallucinated:,} ({r.frac_hallucinated:.1%}) |"
              for r in totals.itertuples()]
    (OUT / "E2_report.md").write_text("\n\n".join([
        "# E2: where the two detectors disagree",
        f"{len(cases):,} of {len(frame):,} eval answers ({len(cases) / len(frame):.1%}), at the "
        f"cascade's {TARGET:.0%}-target thresholds: B8 {tau1:.4f}, SelfCheck-NLI {tau2:.4f}.",
        "\n".join(lines),
        f"The hallucination rate over all eval answers is {frame['hallucinated'].mean():.1%}. "
        "Counts per subset are in `e2_summary.csv`.",
        f"**Manual review: {reviewed:,} of {len(cases):,} read.** The cases are in "
        f"`{REVIEW.name}`.",
        f"{label_note()} A disagreement can also be a labelling error.",
    ]) + "\n", encoding="utf-8")

    print(totals.round(3).to_string(index=False))
    print(f"[SUCCESS] E2 written to {OUT}")


if __name__ == "__main__":
    main()
