"""
D6: are the detector scores usable as probabilities?

A detector score is not a probability, so each score gets an isotonic map
from score to hallucination probability. The map is fitted on the calibrate
part and measured on the eval part, for the cascade and for each detector.
B8's own output is shown unmapped as well: it was trained with balanced
class weights, so it is expected to be off.

ECE alone can mislead: predicting the average hallucination rate for every
answer has an ECE near 0 and is useless. The Brier score is reported next to
that constant prediction for this reason.

Needs results/cascade/ from scripts/run_cascade_d1_d3.py.
Outputs: results/d6/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval import plots  # noqa: E402
from src.eval.metrics import expected_calibration_error  # noqa: E402
from src.signals.common import label_method, label_note  # noqa: E402


CASCADE = ROOT / "results" / "cascade"
OUT = ROOT / "results" / "d6"
N_BINS = 10

SCORES = {
    "Cascade": "cascade_score",
    "B8": "b8_gradient_boosting",
    "SelfCheck-NLI": "selfcheck_nli",
}
RAW = "B8, unmapped"


def probabilities(calibrate: pd.DataFrame, evaluate: pd.DataFrame) -> dict[str, np.ndarray]:
    from sklearn.isotonic import IsotonicRegression

    out = {}
    for name, column in SCORES.items():
        mapping = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        mapping.fit(calibrate[column], calibrate["hallucinated"])
        out[name] = mapping.predict(evaluate[column])
    out[RAW] = evaluate["b8_gradient_boosting"].to_numpy(dtype=float)
    return out


def figure(bins: pd.DataFrame, path: Path):
    plt = plots.setup(headless=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=plots.NEUTRAL, label="perfect")
    for color, (name, rows) in zip(plots.PALETTE, bins.groupby("score", sort=False)):
        ax.plot(rows["mean_predicted"], rows["observed"], marker="o", color=color, label=name)
    ax.set(xlabel="Predicted hallucination probability", ylabel="Observed hallucination rate",
           title="D6: reliability on eval", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="best")
    fig.tight_layout()
    plots.save(fig, path)
    plt.close(fig)


def main():
    calibrate = pd.read_parquet(CASCADE / "calibration_scores.parquet")
    evaluate = pd.read_parquet(CASCADE / "per_answer.parquet")
    if set(calibrate["uid"]) & set(evaluate["uid"]):
        raise ValueError("Calibrate and eval rows overlap.")
    OUT.mkdir(parents=True, exist_ok=True)

    y = evaluate["hallucinated"].to_numpy(dtype=int)
    constant = float(calibrate["hallucinated"].mean())
    rows, bins = [], []
    for name, p in probabilities(calibrate, evaluate).items():
        ece, table = expected_calibration_error(y, p, N_BINS)
        rows.append({"score": name, "ece": ece, "brier": float(np.mean((p - y) ** 2))})
        bins.append(table.assign(score=name))
    rows.append({"score": f"Constant {constant:.3f}",
                 "ece": abs(constant - float(y.mean())),
                 "brier": float(np.mean((constant - y) ** 2))})
    metrics, bins = pd.DataFrame(rows), pd.concat(bins, ignore_index=True)

    metrics.to_csv(OUT / "d6_metrics.csv", index=False)
    bins.to_csv(OUT / "d6_reliability_bins.csv", index=False)
    figure(bins, OUT / "d6_reliability.png")
    (OUT / "d6_config.json").write_text(json.dumps({
        "n_calibrate": len(calibrate), "n_eval": len(evaluate), "bins": N_BINS,
        "map": "isotonic, fitted on calibrate", "labels": label_method(),
    }, indent=2), encoding="utf-8")

    lines = ["| Score | ECE | Brier |", "|---|--:|--:|"]
    lines += [f"| {r.score} | {r.ece:.4f} | {r.brier:.4f} |" for r in metrics.itertuples()]
    (OUT / "D6_report.md").write_text("\n\n".join([
        "# D6: calibration of the cascade score",
        f"Isotonic maps fitted on {len(calibrate):,} calibrate rows, measured on "
        f"{len(evaluate):,} eval rows.",
        "\n".join(lines),
        "The last row predicts the average hallucination rate for every answer. A score is only "
        "informative if its Brier score is clearly below that row, however small its ECE is.",
        f"{label_note()} This is calibration against those labels.",
    ]) + "\n", encoding="utf-8")

    print(metrics.round(4).to_string(index=False))
    print(f"[SUCCESS] D6 written to {OUT}")


if __name__ == "__main__":
    main()
