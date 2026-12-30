"""
D1-D3: the two-stage cascade, its cost, and the cost saved at a fixed recall.

    D1  B8 certifies low-risk answers as safe and escalates the rest to
        SelfCheck-NLI, which makes the final call (src/cascade/router.py).
        One conformal threshold covers the whole cascade.
    D2  extra LLM generations, their tokens, and GPU seconds
        (src/cascade/costs.py)
    D3  cost at the same recall for B8 alone, SelfCheck-NLI alone and the
        cascade, on one split and repeated over many

Splits are the C3 fit / calibrate / eval ones, as in run_calibration.py. B8
trains on fit. The router's score maps also come from fit, using out-of-fold
B8 scores so they are not optimistic. Thresholds are set on calibrate and
everything is measured on eval.

The stage-1 share is fixed at 0.5 in advance. Other shares are reported to
show the trade-off; picking the best one from that table would be tuning on
the evaluation rows.

Outputs in results/cascade/:
    summary.csv             the seed-42 split, one row per target and system
    trials_summary.csv      mean and spread over the repeated splits
    share_sweep.csv         the same for other stage-1 shares
    per_subset.csv          the same per subset, thresholds set on all subsets
    per_answer.parquet      seed-42 eval rows with scores and 90%-target decisions
    calibration_scores.parquet   seed-42 calibrate rows (D6 needs them)
    report.json, D1_D3_report.md

Results depend on the current labels (src/signals/labels.py or judge.py).

Run from the repository root:
    python scripts/run_cascade_d1_d3.py
    python scripts/run_cascade_d1_d3.py --trials 4   # quick check
    python scripts/run_cascade_d1_d3.py --frame data/e4/<name>/frame.parquet \
        --output-dir results/e4/<name>               # another answering model (E4)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_calibration import (  # noqa: E402
    FRACTIONS,
    SEED,
    SUBSETS,
    TARGETS,
    fit_single_pass,
    load_frame,
)
from src.calibration.conformal import calibrate_recall_threshold  # noqa: E402
from src.calibration.splits import make_splits  # noqa: E402
from src.cascade.costs import (  # noqa: E402
    SAMPLES_PER_CALL,
    STAGE1_SECONDS,
    routing_cost,
    stage2_seconds,
)
from src.cascade.router import CascadeRouter, Route  # noqa: E402
from src.eval.coverage import summarize_trials  # noqa: E402
from src.signals.common import (  # noqa: E402
    CALIBRATION_PATH,
    DATA_DIR,
    git_commit_sha,
    label_method,
    label_note,
)


STAGE1, STAGE2 = "b8_gradient_boosting", "selfcheck_nli"
B8_ONLY = "B8_only"
SELFCHECK_ONLY = "SelfCheck_NLI_only"
CASCADE = "cascade_B8_then_SelfCheck"

STAGE1_SHARE = 0.5
SHARES = (0.1, 0.25, 0.5, 0.75, 0.9)
PRIMARY_TARGET = 0.90
OOF_FOLDS = 3

COST_COLUMNS = ["stage1_certified_rate", "certified_hallucination_rate", "stage2_call_rate",
                "generations_per_answer", "tokens_per_answer", "gpu_seconds_per_answer",
                "generation_reduction_vs_always_on", "gpu_seconds_reduction_vs_always_on"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200, help="Repeated splits for D3")
    parser.add_argument("--jobs", type=int, default=1, help="Splits to run in parallel")
    parser.add_argument("--frame", type=Path, default=None,
                        help="Scores and labels from e4_second_model.py (default: Qwen's own)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "cascade")
    return parser.parse_args()


# -------------------------------------------------------------------
# Data
# -------------------------------------------------------------------

def sample_tokens() -> pd.DataFrame:
    """Tokens in the 15 extra samples of each prompt, counted by B4."""
    b4 = pd.read_parquet(DATA_DIR / "b4" / "scores.parquet", columns=["uid", "loglik_tokens"])
    b4["sample_tokens"] = b4["loglik_tokens"].map(lambda tokens: int(np.sum(tokens)))
    return b4[["uid", "sample_tokens"]]


def load_qwen_frame() -> tuple[pd.DataFrame, list[str], str]:
    frame, features = load_frame()
    if STAGE2 not in frame:
        raise FileNotFoundError("SelfCheck-NLI scores are missing: run slurm/b3.sh first.")
    frame = frame.merge(sample_tokens(), on="uid", how="left", validate="one_to_one")
    if frame["sample_tokens"].isna().any():
        raise ValueError("Some labelled answers have no sample token counts in data/b4.")
    frame["stage1_seconds"] = STAGE1_SECONDS
    frame["stage2_seconds"] = stage2_seconds(frame["subset"])
    return frame, features, label_method()


def load_e4_frame(path: Path) -> tuple[pd.DataFrame, list[str], str]:
    frame = pd.read_parquet(path)
    labels = ", ".join(sorted(frame["label_method"].unique()))
    frame = frame[frame["hallucinated"].notna()].copy()
    frame["hallucinated"] = frame["hallucinated"].astype(int)
    keys = pd.read_parquet(CALIBRATION_PATH, columns=["uid", "norm_key"])
    features = [c for c in frame.columns if c.startswith(("b1_", "ling_"))]
    return frame.merge(keys, on="uid", validate="one_to_one"), features, labels


def load_groups(path: Path | None) -> tuple[pd.DataFrame, list[str], dict, str]:
    frame, features, labels = load_qwen_frame() if path is None else load_e4_frame(path)

    # The near-duplicate search runs once; every split reuses its groups.
    grouped, info = make_splits(frame, FRACTIONS, seed=SEED)
    keep = ["uid", "subset", "hallucinated", "group_id", STAGE2, "logprob_neg_mean",
            "sample_tokens", "stage1_seconds", "stage2_seconds"]
    return grouped[keep + features], features, info, labels


def out_of_fold_scores(train: pd.DataFrame, features: list[str]) -> np.ndarray:
    """B8 scores for its own training rows, each from a model that never saw the row."""
    from sklearn.model_selection import GroupKFold

    scores = np.empty(len(train))
    for fit_idx, held_idx in GroupKFold(OOF_FOLDS).split(train, groups=train["group_id"]):
        model = fit_single_pass(train.iloc[fit_idx], features)[STAGE1]
        scores[held_idx] = model.predict_proba(train[features].to_numpy()[held_idx])[:, 1]
    return scores


def score_split(grouped: pd.DataFrame, seed: int, features: list[str]) -> dict[str, pd.DataFrame]:
    split, _ = make_splits(grouped, FRACTIONS, seed=seed, near_dup=False, group_col="group_id")
    parts = {name: split[split["split"] == name].copy() for name in ("fit", "calibrate", "eval")}
    model = fit_single_pass(parts["fit"], features)[STAGE1]
    parts["fit"][STAGE1] = out_of_fold_scores(parts["fit"], features)
    for name in ("calibrate", "eval"):
        parts[name][STAGE1] = model.predict_proba(parts[name][features].to_numpy())[:, 1]
    return parts


# -------------------------------------------------------------------
# Systems
# -------------------------------------------------------------------

def fit_router(parts: dict, share: float) -> CascadeRouter:
    fit = parts["fit"]
    return CascadeRouter.fit(fit[STAGE1], fit[STAGE2], fit["hallucinated"], share)


def run_cascade(parts: dict, target: float, share: float) -> tuple[Route, dict]:
    cal, ev = parts["calibrate"], parts["eval"]
    router = fit_router(parts, share)
    lam = router.calibrate(cal[STAGE1], cal[STAGE2], cal["hallucinated"], 1 - target)
    tau1, tau2 = router.thresholds(lam)
    return router.route(ev[STAGE1], ev[STAGE2], lam), {"lam": lam, "b8": tau1, "selfcheck_nli": tau2}


def run_single(parts: dict, target: float, system: str) -> tuple[Route, dict]:
    """One detector on its own, with its C1 threshold: the same runs as C4 and C5."""
    cal, ev = parts["calibrate"], parts["eval"]
    column = STAGE1 if system == B8_ONLY else STAGE2
    tau = calibrate_recall_threshold(cal[column], cal["hallucinated"], 1 - target)
    flagged = ev[column].to_numpy() >= tau
    nothing = np.zeros(len(ev), dtype=bool)
    if system == B8_ONLY:
        return Route(~flagged, nothing, flagged), {"b8": tau}
    return Route(nothing, ~nothing, flagged), {"selfcheck_nli": tau}


def measure(ev: pd.DataFrame, route: Route, uses_stage1: bool) -> dict:
    y = ev["hallucinated"].to_numpy() == 1
    accepted = ~route.flagged
    n, n_pos = len(y), int(y.sum())
    out = {
        "n": n,
        "n_hallucinated": n_pos,
        "n_flagged": int(route.flagged.sum()),
        "n_accepted": int(accepted.sum()),
        "true_positives": int((route.flagged & y).sum()),
        "recall": float(route.flagged[y].mean()) if n_pos else float("nan"),
        "flag_rate": float(route.flagged.mean()),
        "precision": float(y[route.flagged].mean()) if route.flagged.any() else float("nan"),
        "accepted_hallucination_rate": float(y[accepted].mean()) if accepted.any() else float("nan"),
        "stage1_certified_rate": float(route.certified.mean()),
        "certified_hallucination_rate": (
            float(y[route.certified].mean()) if route.certified.any() else float("nan")
        ),
        "missed_by_stage1": int((route.certified & y).sum()),
        "missed_by_stage2": int((accepted & ~route.certified & y).sum()),
    }
    cost = routing_cost(route.stage2_called, ev["sample_tokens"], ev["stage1_seconds"],
                        ev["stage2_seconds"], uses_stage1)
    out.update(cost)
    out["generations_per_answer"] = cost["extra_llm_generations"] / n
    out["tokens_per_answer"] = cost["extra_tokens"] / n
    out["gpu_seconds_per_answer"] = cost["gpu_seconds"] / n
    return out


def subset_route(route: Route, mask: np.ndarray) -> Route:
    return Route(route.certified[mask], route.stage2_called[mask], route.flagged[mask])


def evaluate_split(parts: dict, seed: int) -> tuple[list[dict], dict]:
    """Every system at every target on one split, overall and per subset."""
    ev = parts["eval"]
    n_cal_pos = int(parts["calibrate"]["hallucinated"].sum())
    rows, details = [], {}
    for target in TARGETS:
        runs = [(B8_ONLY, None, *run_single(parts, target, B8_ONLY)),
                (SELFCHECK_ONLY, None, *run_single(parts, target, SELFCHECK_ONLY))]
        runs += [(CASCADE, share, *run_cascade(parts, target, share)) for share in SHARES]
        for system, share, route, thresholds in runs:
            details[(target, system, share)] = (route, thresholds)
            for subset in ("all", *SUBSETS):
                mask = (np.ones(len(ev), dtype=bool) if subset == "all"
                        else (ev["subset"] == subset).to_numpy())
                rows.append({
                    "seed": seed, "target_recall": target, "system": system,
                    "stage1_share": np.nan if share is None else share,
                    "subset": subset, "n_cal_pos": n_cal_pos,
                    **measure(ev[mask], subset_route(route, mask), system != SELFCHECK_ONLY),
                })
    return rows, details


def run_trial(grouped: pd.DataFrame, features: list[str], seed: int) -> list[dict]:
    return evaluate_split(score_split(grouped, seed, features), seed)[0]


# -------------------------------------------------------------------
# Tables
# -------------------------------------------------------------------

def is_main(frame: pd.DataFrame) -> pd.Series:
    """The two single detectors and the cascade at the pre-set share."""
    return frame["stage1_share"].isna() | (frame["stage1_share"] == STAGE1_SHARE)


def trial_table(trials: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    recall = summarize_trials(trials, by).drop(columns="mean_n_cal_pos")
    cost = trials.groupby(by, sort=False)[COST_COLUMNS].mean().reset_index()
    return recall.merge(cost, on=by)


def markdown(frame: pd.DataFrame, columns: dict[str, tuple[str, str]]) -> str:
    """columns: name -> (header, format spec)."""
    lines = ["| " + " | ".join(header for header, _ in columns.values()) + " |",
             "|" + "---|" * len(columns)]
    for row in frame[list(columns)].itertuples(index=False):
        cells = ["" if isinstance(v, float) and np.isnan(v) else format(v, spec)
                 for v, (_, spec) in zip(row, columns.values())]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path: Path, table: pd.DataFrame, sweep: pd.DataFrame, subsets: pd.DataFrame,
                 trials: int, labels: str):
    main_columns = {
        "target_recall": ("Target", ".0%"), "system": ("System", ""),
        "mean_recall": ("Recall", ".3f"), "sd_recall": ("SD", ".3f"),
        "mean_flag_rate": ("Flag rate", ".1%"),
        "mean_accepted_hallucination_rate": ("Hallucinated among accepted", ".1%"),
        "generations_per_answer": ("Extra generations per answer", ".2f"),
        "tokens_per_answer": ("Extra tokens per answer", ",.0f"),
        "gpu_seconds_per_answer": ("GPU s per answer", ".3f"),
        "generation_reduction_vs_always_on": ("Generations saved vs SelfCheck on every answer", ".1%"),
    }
    sweep_columns = {
        "target_recall": ("Target", ".0%"), "stage1_share": ("Stage-1 share", ".2f"),
        "mean_recall": ("Recall", ".3f"), "mean_flag_rate": ("Flag rate", ".1%"),
        "stage1_certified_rate": ("Certified by stage 1", ".1%"),
        "certified_hallucination_rate": ("Hallucinated among certified", ".1%"),
        "generation_reduction_vs_always_on": ("Generations saved", ".1%"),
    }
    subset_columns = {
        "target_recall": ("Target", ".0%"), "subset": ("Subset", ""), "system": ("System", ""),
        "mean_recall": ("Recall", ".3f"), "mean_flag_rate": ("Flag rate", ".1%"),
        "generation_reduction_vs_always_on": ("Generations saved", ".1%"),
    }
    path.write_text("\n\n".join([
        "# D1-D3: two-stage cascade at a fixed recall",
        "Generated by `scripts/run_cascade_d1_d3.py`. Do not edit by hand.",
        f"## Results over {trials} splits",
        "B8 certifies low-risk answers as safe; the rest are escalated to SelfCheck-NLI, which "
        "makes the final call. B8 alone needs no extra generations, so the cascade is only worth "
        "its cost if it beats that row on flag rate or on the hallucinations left among accepted "
        "answers.",
        markdown(table, main_columns),
        "## Dividing the allowed misses between the stages",
        f"The share was fixed at {STAGE1_SHARE} in advance. The other rows show the trade-off and "
        "should not be used to pick a winner.",
        markdown(sweep, sweep_columns),
        "## Per subset",
        "Thresholds are set on all subsets together, so recall is only guaranteed overall.",
        markdown(subsets, subset_columns),
        "## Method and limits",
        "- The guarantee covers the final decision of the cascade: mean recall over calibration "
        "draws is at least the target. It is not a guarantee for each split or each subset.\n"
        "- Generations are the main cost unit. GPU seconds are batch times shared over the "
        "answers in a batch, and do not include the main answer.\n"
        f"- {label_note(labels)}\n"
        "- Everything is on the calibration split. The test split has no generated answers yet.",
    ]) + "\n", encoding="utf-8")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    args = parse_args()
    started = time.time()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    grouped, features, split_info, labels = load_groups(args.frame)
    print(f"[INFO] Labelled answers: {len(grouped):,}")

    # The seed-42 split: single-run numbers and the per-answer files.
    parts = score_split(grouped, SEED, features)
    rows, details = evaluate_split(parts, SEED)
    first = pd.DataFrame(rows)
    summary = first[(first["subset"] == "all") & is_main(first)].drop(columns=["seed", "subset"])
    summary["meets_target_on_eval"] = summary["recall"] >= summary["target_recall"]
    summary.to_csv(out / "summary.csv", index=False)

    router = fit_router(parts, STAGE1_SHARE)
    columns = ["uid", "subset", "hallucinated", "logprob_neg_mean", STAGE1, STAGE2]
    saved = {}
    for name in ("calibrate", "eval"):
        saved[name] = parts[name][columns].copy()
        saved[name]["cascade_score"] = router.score(parts[name][STAGE1], parts[name][STAGE2])
    route, _ = details[(PRIMARY_TARGET, CASCADE, STAGE1_SHARE)]
    saved["eval"]["stage1_decision"] = np.where(route.certified, "certify_safe",
                                                "escalate_to_selfcheck_nli")
    saved["eval"]["stage2_called"] = route.stage2_called
    saved["eval"]["cascade_flagged"] = route.flagged
    saved["eval"].to_parquet(out / "per_answer.parquet", index=False)
    saved["calibrate"].to_parquet(out / "calibration_scores.parquet", index=False)

    (out / "report.json").write_text(json.dumps({
        "experiment": "D1-D3 conformal cascade",
        "seed": SEED,
        "trials": args.trials,
        "stage1_share": STAGE1_SHARE,
        "samples_per_stage2_call": SAMPLES_PER_CALL,
        "git_commit_sha": git_commit_sha(),
        "labels": labels,
        "split": split_info,
        "targets": [{
            "target_recall": target,
            "baseline_thresholds": {
                **details[(target, B8_ONLY, None)][1],
                **details[(target, SELFCHECK_ONLY, None)][1],
            },
            "cascade_thresholds": details[(target, CASCADE, STAGE1_SHARE)][1],
            "evaluation": {
                row["system"]: row
                for row in summary[summary["target_recall"] == target].to_dict("records")
            },
        } for target in TARGETS],
    }, indent=2, default=str), encoding="utf-8")

    # Repeated splits. Seed 42 is already done.
    from joblib import Parallel, delayed

    seeds = [SEED + i for i in range(1, args.trials)]
    print(f"[INFO] {len(seeds)} more splits on {args.jobs} worker(s)")
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_trial)(grouped, features, seed) for seed in seeds
    )
    trials = pd.DataFrame(rows + [row for result in results for row in result])

    overall = trials[trials["subset"] == "all"]
    table = trial_table(overall[is_main(overall)], ["target_recall", "system"])
    sweep = trial_table(overall[overall["system"] == CASCADE], ["target_recall", "stage1_share"])
    per_subset = trials[(trials["subset"] != "all") & is_main(trials)]
    subsets = trial_table(per_subset, ["target_recall", "subset", "system"])
    table.to_csv(out / "trials_summary.csv", index=False)
    sweep.to_csv(out / "share_sweep.csv", index=False)
    subsets.to_csv(out / "per_subset.csv", index=False)
    write_report(out / "D1_D3_report.md", table, sweep, subsets, args.trials, labels)

    print(table[["target_recall", "system", "mean_recall", "sd_recall", "mean_flag_rate",
                 "mean_accepted_hallucination_rate", "generations_per_answer",
                 "generation_reduction_vs_always_on"]].round(3).to_string(index=False))
    print(f"[SUCCESS] D1-D3 written to {out} in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
