"""
E1: confidence x correctness, and what the cheap filter does with each case.

The dangerous case is a confident hallucination that B8 certifies as safe:
the model sounds sure, it is wrong, and SelfCheck-NLI never sees the answer.

Confidence is the answering model's own: an answer is confident when its mean
token log-probability is above the median of the calibrate rows. Correctness
is the automatic label. Certified means stage 1 of the cascade accepts the
answer; "accepted by B8 alone" uses B8's own threshold for the same recall.

Needs results/cascade/ from scripts/run_cascade_d1_d3.py.
Outputs: results/e1/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.e2_disagreements import answer_text  # noqa: E402
from src.eval import plots  # noqa: E402
from src.signals.common import label_note  # noqa: E402


CASCADE = ROOT / "results" / "cascade"
OUT = ROOT / "results" / "e1"
DANGEROUS = "confident hallucination"
QUADRANTS = ("confident correct", DANGEROUS, "unsure correct", "unsure hallucination")
DECISIONS = {
    "certified_by_stage1": "Certified by stage 1",
    "accepted_by_cascade": "Accepted by the cascade",
    "accepted_by_b8_alone": "Accepted by B8 alone",
}


def quadrant(confident: pd.Series, hallucinated: pd.Series) -> pd.Series:
    return (confident.map({True: "confident ", False: "unsure "})
            + hallucinated.map({1: "hallucination", 0: "correct"}))


def decisions(frame: pd.DataFrame, target: dict) -> pd.DataFrame:
    cascade, alone = target["cascade_thresholds"], target["baseline_thresholds"]
    return frame.assign(
        certified_by_stage1=frame["b8_gradient_boosting"] < cascade["b8"],
        accepted_by_cascade=frame["cascade_score"] < cascade["lam"],
        accepted_by_b8_alone=frame["b8_gradient_boosting"] < alone["b8"],
    )


def quadrant_table(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("quadrant")
    table = pd.DataFrame({"answers": grouped.size()})
    for column in DECISIONS:
        table[column] = grouped[column].sum()
        table[f"{column}_rate"] = grouped[column].mean()
    return table.reindex(QUADRANTS).rename_axis("quadrant").reset_index()


def figure(tables: dict[float, pd.DataFrame], path: Path):
    plt = plots.setup(headless=True)
    fig, axes = plt.subplots(1, len(tables), figsize=(6 * len(tables), 3.6), sharey=True,
                             squeeze=False)
    for ax, (target, table) in zip(axes[0], tables.items()):
        for i, (column, label) in enumerate(DECISIONS.items()):
            y = [row + (i - 1) * 0.26 for row in range(len(table))]
            ax.barh(y, table[f"{column}_rate"], height=0.24, color=plots.PALETTE[i], label=label)
        ax.set_yticks(range(len(table)), table["quadrant"])
        ax.set(xlabel="Share of the quadrant", title=f"{target:.0%} recall target")
        ax.grid(axis="y", visible=False)
    axes[0][0].invert_yaxis()
    axes[0][-1].legend(loc="best")
    fig.suptitle("E1: which answers are let through", fontweight="bold")
    fig.tight_layout()
    plots.save(fig, path)
    plt.close(fig)


def main():
    frame = pd.read_parquet(CASCADE / "per_answer.parquet")
    calibrate = pd.read_parquet(CASCADE / "calibration_scores.parquet")
    report = json.loads((CASCADE / "report.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)

    cutoff = float(calibrate["logprob_neg_mean"].median())
    frame["quadrant"] = quadrant(frame["logprob_neg_mean"] <= cutoff, frame["hallucinated"])

    tables, sections, dangerous = {}, [], []
    for target in report["targets"]:
        recall = float(target["target_recall"])
        decided = decisions(frame, target)
        table = tables[recall] = quadrant_table(decided)

        cases = decided[(decided["quadrant"] == DANGEROUS) & decided["certified_by_stage1"]]
        dangerous.append(cases.assign(target_recall=recall))
        n_quadrant = int((decided["quadrant"] == DANGEROUS).sum())
        n_certified = int(decided["certified_by_stage1"].sum())

        lines = ["| Quadrant | Answers | " + " | ".join(DECISIONS.values()) + " |",
                 "|---|--:|" + "--:|" * len(DECISIONS)]
        lines += [
            f"| {row['quadrant']} | {row['answers']:,} | " + " | ".join(
                f"{int(row[c]):,} ({row[f'{c}_rate']:.1%})" for c in DECISIONS) + " |"
            for row in table.to_dict("records")
        ]
        sections += [
            f"## {recall:.0%} recall target",
            f"Stage 1 certifies **{len(cases):,} confident hallucinations** as safe: "
            f"{len(cases) / max(n_quadrant, 1):.1%} of all confident hallucinations and "
            f"{len(cases) / max(n_certified, 1):.1%} of everything it certifies.",
            "\n".join(lines),
        ]

    pd.concat([t.assign(target_recall=r) for r, t in tables.items()]).to_csv(
        OUT / "e1_quadrants.csv", index=False)
    columns = ["target_recall", "uid", "subset", "logprob_neg_mean", "b8_gradient_boosting",
               "selfcheck_nli"]
    pd.concat(dangerous)[columns].merge(answer_text(), on="uid", how="left").to_csv(
        OUT / "e1_confident_hallucinations_certified.csv", index=False)
    figure(tables, OUT / "e1_quadrants.png")

    (OUT / "E1_report.md").write_text("\n\n".join([
        "# E1: confidence and correctness",
        f"{len(frame):,} eval answers. An answer is confident when its mean token log-probability "
        f"is above {-cutoff:.3f}, the calibrate median.",
        *sections,
        "Every certified confident hallucination is listed with its text in "
        "`e1_confident_hallucinations_certified.csv`.",
        f"{label_note()} Some of these cases may be labelling errors.",
    ]) + "\n", encoding="utf-8")
    print("\n\n".join(sections))
    print(f"[SUCCESS] E1 written to {OUT}")


if __name__ == "__main__":
    main()
