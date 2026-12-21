"""
Check automatic labels against a hand-labelled sample, then switch to the judge.

    python scripts/label_check.py sheet     # 1. write the sheet to fill in by hand
    python scripts/label_check.py score     # 2. compare NLI and judge labels with it
    python scripts/label_check.py install   # 3. make the judge labels the project's labels

The sheet has 50 random answers per subset in shuffled order and does not show
any automatic label. Fill in human_label with supported, hallucinated or
no_answer (s, h or n is enough), using the definitions in src/signals/judge.py.

Outputs in results/labels/: human_check.csv, label_check.csv, label_check.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.signals.common import (  # noqa: E402
    LABELS_PATH,
    MAIN_ANSWERS_PATH,
    PROCESSED_DIR,
    load_prompts,
    question_text,
)
from src.signals.judge import VERDICTS  # noqa: E402


OUT = ROOT / "results" / "labels"
SHEET = OUT / "human_check.csv"
JUDGE_LABELS = PROCESSED_DIR / "judge_labels.parquet"
NLI_BACKUP = PROCESSED_DIR / "generation_labels_nli_v2.parquet"
PER_SUBSET = 50
SEED = 42


# -------------------------------------------------------------------
# Sheet
# -------------------------------------------------------------------

def make_sheet():
    if SHEET.exists():
        raise FileExistsError(f"{SHEET} already exists. Move it aside to draw a new sample.")
    answers = pd.read_parquet(MAIN_ANSWERS_PATH, columns=["uid", "subset", "prompt", "generated_answer"])
    sample = answers.groupby("subset").sample(PER_SUBSET, random_state=SEED)
    sample = sample.sample(frac=1, random_state=SEED)

    references = load_prompts().loc[sample["uid"]]
    sheet = pd.DataFrame({
        "uid": sample["uid"].to_numpy(),
        "subset": sample["subset"].to_numpy(),
        "human_label": "",
        "notes": "",
        "question": [question_text(p, s) for p, s in zip(sample["prompt"], sample["subset"])],
        "answer": sample["generated_answer"].to_numpy(),
        "correct_reference": [" | ".join(map(str, v)) for v in references["reference_correct"]],
        "wrong_reference": [" | ".join(map(str, v)) for v in references["reference_incorrect"]],
        "facts_or_document": references["context"].fillna("").to_numpy(),
    })
    OUT.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(SHEET, index=False, encoding="utf-8-sig")  # so Excel reads it as UTF-8
    print(f"[SUCCESS] {len(sheet)} answers to label by hand -> {SHEET}")


def read_human_labels(path: Path = SHEET) -> pd.DataFrame:
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    written = sheet["human_label"].str.strip().str.lower()
    names = {**{v: v for v in VERDICTS}, **{v[0]: v for v in VERDICTS}, "no answer": "no_answer"}
    unknown = sorted(set(written) - set(names) - {""})
    if unknown:
        raise ValueError(f"human_label must be one of {VERDICTS}; found {unknown}")
    sheet["human"] = written.map(names)
    return sheet[["uid", "subset", "human"]].dropna(subset=["human"])


# -------------------------------------------------------------------
# Agreement
# -------------------------------------------------------------------

def verdicts(labels: pd.DataFrame) -> pd.Series:
    """uid -> verdict, from any file in the generation_labels.parquet format."""
    values = np.select([labels["hallucinated"] == 1, labels["hallucinated"] == 0],
                       ["hallucinated", "supported"], default="no_answer")
    return pd.Series(values, index=labels["uid"].astype(str))


def cohen_kappa(a, b) -> float:
    """Agreement beyond chance: 0 is chance level, 1 is perfect."""
    a, b = np.asarray(a), np.asarray(b)
    observed = float((a == b).mean())
    expected = float(sum((a == v).mean() * (b == v).mean() for v in VERDICTS))
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)


def hallucination_rate(values) -> float:
    """Among answers that made a claim, as every detector metric uses it."""
    values = np.asarray(values)
    claims = values != "no_answer"
    return float((values[claims] == "hallucinated").mean()) if claims.any() else float("nan")


def agreement(human: pd.DataFrame, labels: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for name, automatic in labels.items():
        frame = human.assign(automatic=human["uid"].map(automatic)).dropna(subset=["automatic"])
        for subset, part in [("all", frame), *frame.groupby("subset")]:
            rows.append({
                "labels": name, "subset": subset, "n": len(part),
                "agreement": float((part["human"] == part["automatic"]).mean()),
                "kappa": cohen_kappa(part["human"], part["automatic"]),
                "human_hallucination_rate": hallucination_rate(part["human"]),
                "automatic_hallucination_rate": hallucination_rate(part["automatic"]),
            })
    return pd.DataFrame(rows)


def score() -> pd.DataFrame:
    human = read_human_labels()
    if human.empty:
        raise ValueError(f"No human_label is filled in yet in {SHEET}")
    nli = NLI_BACKUP if NLI_BACKUP.exists() else LABELS_PATH
    table = agreement(human, {
        "NLI": verdicts(pd.read_parquet(nli)),
        "LLM judge": verdicts(pd.read_parquet(JUDGE_LABELS)),
    })
    table.to_csv(OUT / "label_check.csv", index=False)

    lines = ["| Labels | Subset | n | Agreement with humans | Kappa | Hallucinated: human | Hallucinated: automatic |",
             "|---|---|--:|--:|--:|--:|--:|"]
    lines += [f"| {r.labels} | {r.subset} | {r.n} | {r.agreement:.1%} | {r.kappa:.2f} | "
              f"{r.human_hallucination_rate:.1%} | {r.automatic_hallucination_rate:.1%} |"
              for r in table.itertuples()]
    (OUT / "label_check.md").write_text("\n\n".join([
        "# Automatic labels against hand labels",
        "Generated by `scripts/label_check.py score`.",
        "\n".join(lines),
        "Each subset has the same number of answers in the sample, so the `all` rows are not "
        "weighted by subset size. With 50 answers, a subset's agreement is only accurate to "
        "about 14 points either way. Kappa is agreement beyond chance.",
    ]) + "\n", encoding="utf-8")
    print(table.round(3).to_string(index=False))
    print(f"[SUCCESS] Label check -> {OUT / 'label_check.md'}")
    return table


# -------------------------------------------------------------------
# Install
# -------------------------------------------------------------------

def install(unchecked: bool):
    judge = pd.read_parquet(JUDGE_LABELS)
    current = pd.read_parquet(LABELS_PATH)
    if set(judge["uid"]) != set(current["uid"]):
        raise ValueError("Judge labels do not cover the same answers as the current labels.")
    if not unchecked:
        table = score()
        overall = table[table["subset"] == "all"].set_index("labels")
        n_expected = PER_SUBSET * current["subset"].nunique()
        if overall.loc["LLM judge", "n"] < n_expected:
            raise ValueError(f"Only {overall.loc['LLM judge', 'n']} of {n_expected} answers are "
                             "labelled by hand. Finish the sheet, or pass --unchecked.")
        if overall.loc["LLM judge", "kappa"] <= overall.loc["NLI", "kappa"]:
            raise ValueError("The judge does not agree with humans better than the NLI labels.")

    if not NLI_BACKUP.exists():
        current.to_parquet(NLI_BACKUP, index=False)
    # The demo still reads the NLI scores, so they are carried along.
    nli = pd.read_parquet(NLI_BACKUP)
    scores = nli[["uid", "correct_score", "incorrect_score", "unsupported_fraction"]]
    judge.merge(scores, on="uid", how="left").to_parquet(LABELS_PATH, index=False)
    print(f"[SUCCESS] {LABELS_PATH} now holds the judge labels. The NLI labels are in {NLI_BACKUP}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["sheet", "score", "install"])
    parser.add_argument("--unchecked", action="store_true",
                        help="Install without a finished hand-labelled sheet.")
    args = parser.parse_args()
    if args.command == "sheet":
        make_sheet()
    elif args.command == "score":
        score()
    else:
        install(args.unchecked)


if __name__ == "__main__":
    main()
