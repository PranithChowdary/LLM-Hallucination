"""
Check automatic labels against a hand-labelled sample, then switch to the judge.

    python scripts/label_check.py sheet      # 1. write the sheet to fill in by hand
    python scripts/label_check.py disputed   # 2. a second sheet, once the judge has run
    python scripts/label_check.py score      # 3. compare NLI and judge labels with them
    python scripts/label_check.py install    # 4. make the judge labels the project's labels

The first sheet has 50 random answers per subset. Most of them are
hallucinated, so it says little about the correct answers, which are the ones
B8 has to certify. The second sheet covers those: 100 answers that exactly one
labeller calls supported, half from each side. It is not a random sample, so it
is scored on its own and never counts towards the overall agreement.

Both sheets are shuffled and show no automatic label. Fill in human_label with
supported, hallucinated or no_answer (s, h or n is enough), using the
definitions in src/signals/judge.py.

Outputs in results/labels/: human_check.csv, human_check_disputed.csv,
label_check.csv, label_check_disputed.csv, label_check.md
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
DISPUTED_SHEET = OUT / "human_check_disputed.csv"
JUDGE_LABELS = PROCESSED_DIR / "judge_labels.parquet"
NLI_BACKUP = PROCESSED_DIR / "generation_labels_nli_v2.parquet"
PER_SUBSET = 50
DISPUTED_PER_SIDE = 50
NLI, JUDGE = "NLI", "LLM judge"
SEED = 42


# -------------------------------------------------------------------
# Sheet
# -------------------------------------------------------------------

def write_sheet(uids, path: Path):
    """A blind, shuffled sheet with everything needed to judge each answer."""
    if path.exists():
        raise FileExistsError(f"{path} already exists. Move it aside to draw a new sample.")
    answers = pd.read_parquet(MAIN_ANSWERS_PATH, columns=["uid", "subset", "prompt", "generated_answer"])
    sample = answers[answers["uid"].isin(set(uids))].sample(frac=1, random_state=SEED)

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
    sheet.to_csv(path, index=False, encoding="utf-8-sig")  # so Excel reads it as UTF-8
    print(f"[SUCCESS] {len(sheet)} answers to label by hand -> {path}")


def make_sheet():
    answers = pd.read_parquet(MAIN_ANSWERS_PATH, columns=["uid", "subset"])
    write_sheet(answers.groupby("subset").sample(PER_SUBSET, random_state=SEED)["uid"], SHEET)


def disputed_answers(nli: pd.Series, judge: pd.Series) -> pd.DataFrame:
    """uid, supported_by: the answers that exactly one labeller calls supported."""
    both = pd.DataFrame({NLI: nli, JUDGE: judge}).dropna()
    says_supported = both == "supported"
    one = says_supported[says_supported.sum(axis=1) == 1]
    return pd.DataFrame({"uid": one.index, "supported_by": np.where(one[NLI], NLI, JUDGE)})


def sample_disputed(disputed: pd.DataFrame, subsets: pd.Series, exclude: set[str],
                    per_side: int = DISPUTED_PER_SIDE) -> list[str]:
    """The same number from each side, spread as evenly over the subsets as they allow."""
    pool = disputed[~disputed["uid"].isin(exclude)].sort_values("uid")
    pool = pool.assign(subset=pool["uid"].map(subsets)).sample(frac=1, random_state=SEED)
    # Taking everyone's first answer, then everyone's second, balances the subsets.
    pool["turn"] = pool.groupby(["supported_by", "subset"]).cumcount()
    return (pool.sort_values("turn", kind="stable")
            .groupby("supported_by").head(per_side)["uid"].tolist())


def make_disputed_sheet():
    if not SHEET.exists():
        raise FileNotFoundError(f"{SHEET} not found. Write the first sheet before this one.")
    judge = pd.read_parquet(JUDGE_LABELS)
    first = pd.read_csv(SHEET, dtype=str, encoding="utf-8-sig")
    disputed = disputed_answers(verdicts(nli_labels()), verdicts(judge))
    subsets = pd.Series(judge["subset"].to_numpy(), index=judge["uid"].astype(str))
    uids = sample_disputed(disputed, subsets, exclude=set(first["uid"]))
    print(f"[INFO] {len(disputed):,} of {len(judge):,} answers are disputed")
    write_sheet(uids, DISPUTED_SHEET)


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

def nli_labels() -> pd.DataFrame:
    """The NLI labels, also after the judge labels have replaced them."""
    return pd.read_parquet(NLI_BACKUP if NLI_BACKUP.exists() else LABELS_PATH)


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


def disputed_outcome(human: pd.DataFrame, disputed: pd.DataFrame) -> pd.DataFrame:
    """For each labeller: how often humans agree when it alone says supported."""
    frame = human.merge(disputed, on="uid")
    rows = []
    for name in (NLI, JUDGE):
        for subset, part in [("all", frame), *frame.groupby("subset")]:
            verdict = part.loc[part["supported_by"] == name, "human"]
            if len(verdict):
                rows.append({"only_supported_by": name, "subset": subset, "n": len(verdict),
                             **{f"human_{v}": int((verdict == v).sum()) for v in VERDICTS},
                             "confirmed": float((verdict == "supported").mean())})
    return pd.DataFrame(rows)


def disputed_section(judge: pd.DataFrame) -> str:
    human = read_human_labels(DISPUTED_SHEET) if DISPUTED_SHEET.exists() else pd.DataFrame()
    if human.empty:
        return "The disputed answers have not been labelled by hand yet."
    table = disputed_outcome(human, disputed_answers(verdicts(nli_labels()), verdicts(judge)))
    table.to_csv(OUT / "label_check_disputed.csv", index=False)
    print(table.round(3).to_string(index=False))
    lines = ["| Only this labeller says supported | Subset | n | Humans: supported | "
             "Humans: hallucinated | Humans: no answer | Confirmed |",
             "|---|---|--:|--:|--:|--:|--:|"]
    lines += [f"| {r.only_supported_by} | {r.subset} | {r.n} | {r.human_supported} | "
              f"{r.human_hallucinated} | {r.human_no_answer} | {r.confirmed:.1%} |"
              for r in table.itertuples()]
    return ("These answers were picked because the labellers disagree, so the numbers only say who "
            "to believe in a dispute, not how good either labeller is overall.\n\n" + "\n".join(lines))


def score() -> pd.DataFrame:
    human = read_human_labels()
    if human.empty:
        raise ValueError(f"No human_label is filled in yet in {SHEET}")
    judge = pd.read_parquet(JUDGE_LABELS)
    table = agreement(human, {NLI: verdicts(nli_labels()), JUDGE: verdicts(judge)})
    table.to_csv(OUT / "label_check.csv", index=False)
    print(table.round(3).to_string(index=False))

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
        "## Disputed answers",
        disputed_section(judge),
    ]) + "\n", encoding="utf-8")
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
        if overall.loc[JUDGE, "n"] < n_expected:
            raise ValueError(f"Only {overall.loc[JUDGE, 'n']} of {n_expected} answers are "
                             "labelled by hand. Finish the sheet, or pass --unchecked.")
        if overall.loc[JUDGE, "kappa"] <= overall.loc[NLI, "kappa"]:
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
    parser.add_argument("command", choices=["sheet", "disputed", "score", "install"])
    parser.add_argument("--unchecked", action="store_true",
                        help="Install without a finished hand-labelled sheet.")
    args = parser.parse_args()
    if args.command == "sheet":
        make_sheet()
    elif args.command == "disputed":
        make_disputed_sheet()
    elif args.command == "score":
        score()
    else:
        install(args.unchecked)


if __name__ == "__main__":
    main()
