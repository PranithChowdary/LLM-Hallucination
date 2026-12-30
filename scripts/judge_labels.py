"""
Label the A2 main answers with an LLM judge (src/signals/judge.py).

The result is a candidate. It does not replace the current labels until
scripts/label_check.py has compared it with a hand-labelled sample and
installed it.

Run from the repository root, on a GPU:
    python scripts/judge_labels.py
    python scripts/judge_labels.py --limit 200    # quick check, saved separately
    python scripts/judge_labels.py --answers data/e4/<name>/answers.parquet   # E4

Output: data/processed/judge_labels.parquet, or judge_labels.parquet next to
the file given with --answers.
Resumable: finished answers are kept in judge_shards/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.signals.common import (  # noqa: E402
    DATA_DIR,
    MAIN_ANSWERS_PATH,
    MODELS_DIR,
    PROCESSED_DIR,
    ShardWriter,
    load_prompts,
    take_limit,
)
from src.signals.judge import (  # noqa: E402
    LABEL_METHOD,
    OPTION_ORDERS,
    Judge,
    average_orders,
    judge_prompt,
    label_row,
)


DEFAULT_JUDGE = MODELS_DIR / "phi-4"
OUTPUT = PROCESSED_DIR / "judge_labels.parquet"
ANSWERS_PER_SHARD = 1024


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge-model", type=Path, default=DEFAULT_JUDGE)
    parser.add_argument("--answers", type=Path, default=None,
                        help="Another model's answers (default: the A2 main answers)")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def judge_chunk(judge: Judge, chunk: pd.DataFrame, prompts: pd.DataFrame) -> list[dict]:
    per_order, masses = [], []
    for order in OPTION_ORDERS:
        texts = []
        for row in chunk.itertuples(index=False):
            ref = prompts.loc[row.uid]
            texts.append(judge_prompt(row.subset, ref["prompt"], ref["context"],
                                      ref["reference_correct"], ref["reference_incorrect"],
                                      row.generated_answer, order))
        probs, mass = judge.letter_probabilities(texts)
        per_order.append(probs)
        masses.append(mass)

    rows = []
    averaged = average_orders(per_order)
    for i, row in enumerate(chunk.itertuples(index=False)):
        rows.append({
            "uid": row.uid, "subset": row.subset, **label_row(averaged[i]),
            "option_mass": float(min(m[i] for m in masses)),
            "label_method": LABEL_METHOD, "judge_model": judge.name,
        })
    return rows


def main():
    args = parse_args()
    if not (args.judge_model / "config.json").exists():
        raise FileNotFoundError(
            f"{args.judge_model} not found. On the login node: python scripts/download_signal_models.py")

    source = args.answers or MAIN_ANSWERS_PATH
    output = args.answers.with_name(OUTPUT.name) if args.answers else OUTPUT
    if args.limit is not None:
        output = output.with_name("judge_labels_test.parquet")
    shards = (args.answers.parent if args.answers else DATA_DIR) / "judge_shards"

    answers = pd.read_parquet(source, columns=["uid", "subset", "generated_answer"])
    answers["uid"] = answers["uid"].astype(str)
    answers = take_limit(answers.sort_values("uid", kind="stable"), args.limit)
    prompts = load_prompts()

    # One folder per judge and label version, so a change never mixes results.
    writer = ShardWriter(shards / f"{args.judge_model.name}_{LABEL_METHOD}")
    todo = answers[~answers["uid"].isin(writer.done_uids())]
    print(f"[INFO] Answers: {len(answers):,}   still to judge: {len(todo):,}")
    if len(todo):
        judge = Judge(str(args.judge_model))
        for start in range(0, len(todo), ANSWERS_PER_SHARD):
            writer.write(judge_chunk(judge, todo.iloc[start:start + ANSWERS_PER_SHARD], prompts))
            print(f"[CHECKPOINT] {min(start + ANSWERS_PER_SHARD, len(todo)):,}/{len(todo):,}")

    labels = writer.read_all()
    labels = labels[labels["uid"].isin(set(answers["uid"]))].sort_values("uid", kind="stable")
    output.parent.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(output, index=False)

    summary = labels.groupby("subset").agg(
        n=("uid", "size"), no_answer=("refusal", "mean"), hallucinated=("hallucinated", "mean"),
        labelled=("hallucinated", "count"), min_option_mass=("option_mass", "min"),
        low_option_mass=("option_mass", lambda m: (m < 0.5).mean()),
    )
    print(summary.round(3).to_string())
    print(f"[INFO] Hallucinated among labelled: {labels['hallucinated'].mean():.1%}")
    print(f"[SUCCESS] Judge labels -> {output}")


if __name__ == "__main__":
    main()
