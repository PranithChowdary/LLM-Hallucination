"""D4 Pareto frontier and D5 risk-coverage analysis using saved D1-D3 outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval import plots  # noqa: E402
from src.eval.metrics import pareto_frontier, risk_coverage_curve  # noqa: E402


INPUT_DIR = ROOT / "results" / "cascade"
SUMMARY_PATH = INPUT_DIR / "summary.csv"
REPORT_PATH = INPUT_DIR / "report.json"
PER_ANSWER_PATH = INPUT_DIR / "per_answer.parquet"
OUTPUT_DIR = INPUT_DIR

TARGET_RECALLS = (0.90, 0.95)
DISPLAY_NAMES = {
    "B8_only": "B8 Gradient Boosting",
    "SelfCheck_NLI_only": "SelfCheck-NLI",
    "cascade_B8_then_SelfCheck": "B8 + SelfCheck-NLI Cascade",
}
B8_METHOD = "B8 Gradient Boosting"
SELFCHECK_METHOD = "SelfCheck-NLI"
CASCADE_METHOD = "B8 + SelfCheck-NLI Cascade"
METHODS = (B8_METHOD, SELFCHECK_METHOD, CASCADE_METHOD)
COLORS = {
    B8_METHOD: "#2a78d6",
    SELFCHECK_METHOD: "#eb6834",
    CASCADE_METHOD: "#1baf7a",
}
EXTRA_SAMPLES_PER_CALL = 15
PRIMARY_D5_TARGET = 0.90
MIN_KEPT_FOR_PLOT = 300   # D5: hide the tail with fewer accepted answers (pure noise)
RISK_TABLE_KS = (0.10, 0.25, 0.50, 0.75)


# ----------------------------------------------------------------------------
# Loading / validation
# ----------------------------------------------------------------------------

def _require_columns(frame: pd.DataFrame, columns: set[str], path: Path) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")


def load_pareto_data(summary_path: Path = SUMMARY_PATH) -> pd.DataFrame:
    """Validate and annotate D1-D3's measured operating points."""
    if not summary_path.exists():
        raise FileNotFoundError(f"D1-D3 summary not found: {summary_path}")

    frame = pd.read_csv(summary_path)
    required = {
        "target_recall",
        "system",
        "n",
        "recall",
        "stage2_calls",
        "extra_llm_generations",
    }
    _require_columns(frame, required, summary_path)
    frame = frame[frame["target_recall"].isin(TARGET_RECALLS)].copy()

    expected_systems = set(DISPLAY_NAMES)
    for target in TARGET_RECALLS:
        rows = frame[frame["target_recall"] == target]
        if set(rows["system"]) != expected_systems or len(rows) != len(expected_systems):
            raise ValueError(
                f"D1-D3 summary must contain exactly one row per method "
                f"for target recall {target:.0%}"
            )
        if rows["n"].nunique() != 1:
            raise ValueError(
                f"Methods at target recall {target:.0%} use different cohort sizes"
            )

    frame["recall"] = pd.to_numeric(frame["recall"], errors="coerce")
    frame["extra_llm_generations"] = pd.to_numeric(
        frame["extra_llm_generations"], errors="coerce"
    )
    frame["n"] = pd.to_numeric(frame["n"], errors="coerce")
    if (
        not np.isfinite(frame["recall"]).all()
        or not frame["recall"].between(0, 1).all()
        or not np.isfinite(frame["extra_llm_generations"]).all()
        or (frame["extra_llm_generations"] < 0).any()
        or not np.isfinite(frame["n"]).all()
        or (frame["n"] <= 0).any()
    ):
        raise ValueError("D1-D3 summary has invalid recall, cohort, or cost values")

    frame["method"] = frame["system"].map(DISPLAY_NAMES)
    frame["generations_per_answer"] = frame["extra_llm_generations"] / frame["n"]
    frame["pareto_frontier"] = pareto_frontier(
        frame["extra_llm_generations"].to_numpy(dtype=float),
        frame["recall"].to_numpy(dtype=float),
    )

    # If the summary also stores precision, give it its own frontier so
    # the figure can show a second quality axis (recall alone is fixed by the
    # 90%/95% targets and so says little).
    if "precision" in frame.columns:
        frame["precision"] = pd.to_numeric(frame["precision"], errors="coerce")
        if frame["precision"].notna().all() and frame["precision"].between(0, 1).all():
            frame["pareto_frontier_precision"] = pareto_frontier(
                frame["extra_llm_generations"].to_numpy(dtype=float),
                frame["precision"].to_numpy(dtype=float),
            )
        else:
            frame = frame.drop(columns=["precision"])

    return frame.sort_values(
        ["target_recall", "method"], kind="stable"
    ).reset_index(drop=True)


def _load_primary_cascade(
    per_answer_path: Path = PER_ANSWER_PATH,
    report_path: Path = REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Load D1's 90%-target routed evaluation scores and verify its decisions."""
    for path in (per_answer_path, report_path):
        if not path.exists():
            raise FileNotFoundError(f"Required D1-D3 artifact not found: {path}")

    frame = pd.read_parquet(per_answer_path)
    _require_columns(
        frame,
        {
            "uid",
            "hallucinated",
            "b8_gradient_boosting",
            "selfcheck_nli",
            "cascade_score",
            "stage2_called",
            "cascade_flagged",
        },
        per_answer_path,
    )
    if frame["uid"].isna().any() or frame["uid"].duplicated().any():
        raise ValueError(f"{per_answer_path} must have unique, non-null UIDs")
    if not frame["hallucinated"].isin([0, 1]).all():
        raise ValueError("D1-D3 evaluation labels must be binary")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    targets = [
        item for item in report.get("targets", [])
        if np.isclose(item.get("target_recall", np.nan), PRIMARY_D5_TARGET)
    ]
    if len(targets) != 1:
        raise ValueError("D1-D3 report must have exactly one 90% target result")
    thresholds = targets[0].get("cascade_thresholds", {})
    if not {"lam", "b8", "selfcheck_nli"}.issubset(thresholds):
        raise ValueError(
            "D1-D3 report has no conformal cascade thresholds; "
            "rerun scripts/run_cascade_d1_d3.py"
        )

    score = frame["cascade_score"].to_numpy(dtype=float)
    if not np.isfinite(score).all():
        raise ValueError("D1-D3 cascade scores must be finite")

    # One number describes the router, so it must reproduce the saved flags;
    # the raw stage-1 threshold must reproduce the saved escalations.
    flagged = frame["cascade_flagged"].astype(bool).to_numpy()
    if not np.array_equal(score >= float(thresholds["lam"]), flagged):
        raise ValueError("Saved D1 cascade decisions do not match report thresholds")
    escalated = frame["b8_gradient_boosting"].to_numpy(dtype=float) >= float(thresholds["b8"])
    if not np.array_equal(escalated, frame["stage2_called"].astype(bool).to_numpy()):
        raise ValueError("Saved D1 routing decisions do not match report thresholds")

    reported_eval = targets[0].get("evaluation", {}).get(
        "cascade_B8_then_SelfCheck", {}
    )
    observed_recall = float(
        np.mean(flagged[frame["hallucinated"].to_numpy(dtype=int) == 1])
    )
    if (
        len(frame) != reported_eval.get("n")
        or int(escalated.sum()) != reported_eval.get("stage2_calls")
        or not np.isclose(observed_recall, reported_eval.get("recall", np.nan))
    ):
        raise ValueError(
            "Saved D1 evaluation scores do not match the D1-D3 report summary"
        )

    return frame, {
        "b8_threshold": float(thresholds["b8"]),
        "selfcheck_nli_threshold": float(thresholds["selfcheck_nli"]),
    }


# ----------------------------------------------------------------------------
# D5 calculations
# ----------------------------------------------------------------------------

def calculate_risk_coverage(frame: pd.DataFrame) -> pd.DataFrame:
    """Build D5 curves; higher scores are rejected first, lower-risk answers retained."""
    labels = frame["hallucinated"].to_numpy(dtype=int)
    curves = {
        B8_METHOD: frame["b8_gradient_boosting"].to_numpy(dtype=float),
        SELFCHECK_METHOD: frame["selfcheck_nli"].to_numpy(dtype=float),
        CASCADE_METHOD: frame["cascade_score"].to_numpy(dtype=float),
    }

    rows = []
    for method, scores in curves.items():
        coverage, risk = risk_coverage_curve(scores, labels)
        n_kept = np.rint(coverage * len(frame)).astype(int)
        rows.extend({
            "method": method,
            "coverage": float(c),
            "rejected_fraction": float(1.0 - c),
            "remaining_hallucination_rate": float(r),
            "n_kept": int(k),
            "n_total": int(len(frame)),
        } for c, r, k in zip(coverage, risk, n_kept))

    return pd.DataFrame(rows)


def oracle_curve(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Perfect ranking: every correct answer is accepted before any hallucination.
    This is the best any detector could do at each coverage level."""
    n = len(labels)
    y_sorted = np.sort(labels)
    kept = np.arange(1, n + 1)
    return kept / n, np.cumsum(y_sorted) / kept


def cascade_operating_point(frame: pd.DataFrame) -> dict[str, float]:
    """The cascade's real 90%-recall decision: abstain on exactly the flagged answers."""
    flagged = frame["cascade_flagged"].astype(bool).to_numpy()
    y = frame["hallucinated"].to_numpy(dtype=int)
    kept = ~flagged
    return {
        "K": float(flagged.mean()),
        "risk": float(y[kept].mean()) if kept.any() else float("nan"),
        "n_kept": int(kept.sum()),
        "precision_of_flags": float(y[flagged].mean()) if flagged.any() else float("nan"),
    }


def build_risk_table(
    curves: pd.DataFrame, labels: np.ndarray, ks: tuple[float, ...] = RISK_TABLE_KS
) -> pd.DataFrame:
    """Remaining hallucination rate at fixed K, plus what a perfect ranking would give
    and how much of that achievable gain each method captures."""
    prevalence = float(labels.mean())
    o_cov, o_risk = oracle_curve(labels)
    rows = []
    for k in ks:
        cov = 1.0 - k
        row = {
            "K_abstained": k,
            "coverage": cov,
            "no_abstention": prevalence,
            "oracle": float(np.interp(cov, o_cov, o_risk)),
        }
        for method in METHODS:
            g = curves[curves["method"] == method].sort_values("coverage")
            row[method] = float(
                np.interp(cov, g["coverage"], g["remaining_hallucination_rate"])
            )
        rows.append(row)
    table = pd.DataFrame(rows)
    for method in METHODS:
        gap = prevalence - table["oracle"]
        table[f"{method} | share of oracle gain"] = np.where(
            gap > 0, (prevalence - table[method]) / gap, np.nan
        )
    return table


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

SHORT_NAMES = {
    B8_METHOD: "B8",
    SELFCHECK_METHOD: "SelfCheck-NLI",
    CASCADE_METHOD: "Cascade",
}


def _wilson_interval(successes: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Approximate 95% interval for a proportion (precision = TP / flagged)."""
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def build_matched_recall_table(frame: pd.DataFrame, prevalence: float) -> pd.DataFrame:
    """One row per (recall target, method) with precision, an approximate CI,
    cost, and whether the point is on the Pareto frontier *within its own target*.

    Why within-target: recall is fixed (about 90% or 95%) for every method, so the
    fair question is 'at the same recall, who is cheaper / more precise?'.
    Mixing both targets in one frontier just rewards the 95% points.
    """
    if "precision" not in frame.columns:
        raise ValueError("summary.csv needs a 'precision' column for the D4 figure")

    rows = []
    for r in frame.itertuples(index=False):
        n = int(r.n)
        true_pos = r.recall * prevalence * n
        flagged = true_pos / r.precision
        lo, hi = _wilson_interval(true_pos, flagged)
        rows.append({
            "target_recall": r.target_recall,
            "method": r.method,
            "recall": r.recall,
            "precision": r.precision,
            "precision_ci_low": lo,
            "precision_ci_high": hi,
            "flag_rate": flagged / n,
            "extra_llm_generations": r.extra_llm_generations,
            "generations_per_answer": r.generations_per_answer,
        })
    table = pd.DataFrame(rows)
    table["on_frontier"] = False
    for _, grp in table.groupby("target_recall"):
        flags = pareto_frontier(
            grp["generations_per_answer"].to_numpy(dtype=float),
            grp["precision"].to_numpy(dtype=float),
        )
        table.loc[grp.index, "on_frontier"] = flags
    return table


def plot_pareto(table: pd.DataFrame, prevalence: float, output_path: Path) -> None:
    """D4: cost vs precision at matched recall, one panel per recall target."""
    plt = plots.setup(headless=True)
    from matplotlib.lines import Line2D

    targets = sorted(table["target_recall"].unique())
    fig, axes = plt.subplots(
        1, len(targets), figsize=(6.6 * len(targets), 5.4), sharey=True, squeeze=False
    )
    axes = axes[0]
    offsets = {B8_METHOD: (12, 14), CASCADE_METHOD: (12, -52), SELFCHECK_METHOD: (-95, 16)}

    y_lo = min(float(table["precision_ci_low"].min()), prevalence) - 0.012
    y_hi = float(table["precision_ci_high"].max()) + 0.03

    for ax, target in zip(axes, targets):
        sub = table[table["target_recall"] == target]
        for r in sub.itertuples(index=False):
            x = r.generations_per_answer
            ax.errorbar(
                x, r.precision,
                yerr=[[r.precision - r.precision_ci_low],
                      [r.precision_ci_high - r.precision]],
                fmt="none", ecolor=COLORS[r.method], elinewidth=1.6, capsize=4, zorder=2,
            )
            ax.scatter(
                x, r.precision, s=140, color=COLORS[r.method],
                edgecolors="black" if r.on_frontier else "none",
                linewidths=2.4, zorder=3, clip_on=False,
            )
            ax.annotate(
                f"{SHORT_NAMES[r.method]}\n"
                f"precision {r.precision:.3f}\n"
                f"recall {r.recall:.3f}\n"
                f"{r.generations_per_answer:.2f} extra gen / answer",
                (x, r.precision), textcoords="offset points",
                xytext=offsets[r.method], fontsize=7.5,
            )
        ax.axhline(prevalence, color="#555555", linestyle=":", linewidth=1.2)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-0.05, 40)
        ticks = [0, 1, 2, 5, 10, 15]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel("Additional LLM generations per answer (0 → 1 linear, then log scale)")
        ax.set_title(f"Matched recall ≈ {target:.0%}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Precision of flagged answers (higher = better)")

    handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor="#bbbbbb",
               markeredgecolor="black", markeredgewidth=2.4, markersize=9,
               label="On Pareto frontier (nobody is cheaper AND more precise)"),
        Line2D([0], [0], color="#555555", linestyle=":",
               label=f"Flag everything: precision {prevalence:.1%}, cost 0"),
    ]
    axes[-1].legend(handles=handles, loc="lower right", fontsize=7.5)
    fig.suptitle("D4: Which method gives the best quality for its cost?", fontweight="bold")
    fig.text(
        0.5, 0.005,
        "Every method is tuned to the same recall, so recall cannot separate them; "
        "the fair comparison is cost vs precision. Bars = approximate 95% intervals. "
        "Cost counts extra LLM generations only (not B8's own compute).",
        ha="center", fontsize=7.5, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    plots.save(fig, output_path)
    plt.close(fig)


def plot_risk_coverage(
    curves: pd.DataFrame,
    labels: np.ndarray,
    op_point: dict[str, float],
    output_path: Path,
) -> None:
    plt = plots.setup(headless=True)
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    prevalence = float(labels.mean())

    # B8 drawn thick and underneath so it stays visible where cascade overlaps it.
    style = {
        B8_METHOD: dict(linewidth=3.6, alpha=0.9, zorder=2),
        SELFCHECK_METHOD: dict(linewidth=1.8, zorder=3),
        CASCADE_METHOD: dict(linewidth=1.6, zorder=4),
    }
    for method in METHODS:
        group = curves[
            (curves["method"] == method) & (curves["n_kept"] >= MIN_KEPT_FOR_PLOT)
        ].sort_values("rejected_fraction")
        ax.plot(group["rejected_fraction"], group["remaining_hallucination_rate"],
                color=COLORS[method], label=method, **style[method])

    o_cov, o_risk = oracle_curve(labels)
    keep = np.rint(o_cov * len(labels)) >= MIN_KEPT_FOR_PLOT
    ax.plot(1 - o_cov[keep], o_risk[keep], color="black", linestyle=":",
            linewidth=1.4, label="Oracle (perfect ranking)", zorder=1)

    ax.axhline(prevalence, color=plots.NEUTRAL, linestyle="--", linewidth=1,
               label=f"No abstention ({prevalence:.1%} risk)")

    if op_point["n_kept"] >= MIN_KEPT_FOR_PLOT:
        ax.scatter(op_point["K"], op_point["risk"], marker="*", s=170,
                   color=COLORS[CASCADE_METHOD], edgecolors="black", zorder=5,
                   label="Cascade operating point (90% recall)")
        ax.annotate(
            f"flags {op_point['K']:.1%}\nremaining risk {op_point['risk']:.1%}",
            (op_point["K"], op_point["risk"]), textcoords="offset points",
            xytext=(-8, -38), ha="right", fontsize=7)

    ax.set(
        xlabel="K: fraction of highest-risk answers abstained on (coverage = 1 − K)",
        ylabel="Remaining hallucination rate among accepted answers",
        title="D5: Risk–coverage on the D1 evaluation cohort",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    coverage_axis = ax.secondary_xaxis(
        "top",
        functions=(lambda rejected: 1 - rejected, lambda coverage: 1 - coverage),
    )
    coverage_axis.set_xlabel("Coverage (fraction of answers accepted)")
    coverage_axis.set_xticks(np.linspace(0, 1, 6))
    coverage_axis.set_xticklabels([f"{v:.0%}" for v in np.linspace(0, 1, 6)])
    ax.legend(loc="lower left", fontsize=8)
    fig.text(0.5, 0.005,
             f"Curves hidden where fewer than {MIN_KEPT_FOR_PLOT} answers remain "
             "(noise). Each point on the cascade curve is the router at another threshold; "
             "the star is its 90%-recall decision.",
             ha="center", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    plots.save(fig, output_path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate D4/D5 figures and tables from results/cascade D1-D3 outputs."
    )
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--per-answer", type=Path, default=PER_ANSWER_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    pareto = load_pareto_data(args.summary)
    cascade_frame, thresholds = _load_primary_cascade(args.per_answer, args.report)
    d4_cohort_sizes = pareto.loc[
        pareto["target_recall"] == PRIMARY_D5_TARGET, "n"
    ].unique()
    if len(d4_cohort_sizes) != 1 or d4_cohort_sizes[0] != len(cascade_frame):
        raise ValueError("D4 and D5 inputs do not describe the same evaluation cohort")

    labels = cascade_frame["hallucinated"].to_numpy(dtype=int)
    prevalence = float(labels.mean())
    risk_coverage = calculate_risk_coverage(cascade_frame)
    op_point = cascade_operating_point(cascade_frame)
    risk_table = build_risk_table(risk_coverage, labels)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pareto.to_csv(args.output_dir / "d4_pareto.csv", index=False)
    risk_coverage.to_csv(args.output_dir / "d5_risk_coverage.csv", index=False)
    risk_table.to_csv(args.output_dir / "d5_risk_table.csv", index=False)
    matched = build_matched_recall_table(pareto, prevalence)
    matched.to_csv(args.output_dir / "d4_matched_recall.csv", index=False)
    plot_pareto(matched, prevalence, args.output_dir / "d4_pareto.png")
    plot_risk_coverage(risk_coverage, labels, op_point,
                       args.output_dir / "d5_risk_coverage.png")

    print(f"D4 operating points: {len(pareto)}")
    print(f"D5 evaluation answers: {len(cascade_frame)}  (hallucination prevalence {prevalence:.1%})")
    print(
        "D5 cascade thresholds (90% target): "
        f"B8={thresholds['b8_threshold']:.8f}, "
        f"SelfCheck-NLI={thresholds['selfcheck_nli_threshold']:.8f}"
    )
    print(
        f"Cascade @90%: flags {op_point['K']:.1%} of answers, "
        f"precision of flags {op_point['precision_of_flags']:.3f} "
        f"(flag-everything baseline = {prevalence:.3f}), "
        f"remaining risk {op_point['risk']:.3f}"
    )
    print(f"Outputs saved to: {args.output_dir}")
    print("\nD4 matched-recall table:")
    print(matched.round(4).to_string(index=False))
    print(pareto[[
        "target_recall", "method", "recall", "extra_llm_generations", "pareto_frontier",
    ]].to_string(index=False))
    print("\nRemaining hallucination rate at K (share of oracle gain in last columns):")
    print(risk_table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()