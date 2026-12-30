"""
E4: answers and detector scores for a second answering model.

Only what the cascade needs: B8's features, SelfCheck-NLI and labels. Prompts,
sampling settings and score definitions are the same as for Qwen, and nothing
outside data/e4/<name>/ is written, so Qwen's data is never touched.

    generate    the main answer and 15 samples per prompt   answers.parquet, samples.parquet
    features    B1 and B2 features of the main answer        features.parquet
    selfcheck   SelfCheck-NLI against the samples            selfcheck.parquet
    frame       joins the scores with the judge labels       frame.parquet

frame.parquet is the input of scripts/run_cascade_d1_d3.py --frame. The same
frame can be built for Qwen from its saved scores, so both models are compared
with the same labeller:

    python scripts/e4_second_model.py frame --baseline

Judge the answers between selfcheck and frame (scripts/judge_labels.py). The
judge must not come from the family of the answering model. slurm/e4.sh runs
every step in order and can be resubmitted: finished work is kept.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cascade.costs import STAGE1_SECONDS, stage2_seconds  # noqa: E402
from src.signals.common import (  # noqa: E402
    DATA_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    NLIModel,
    ShardWriter,
    load_prompts,
    model_prompt,
    split_sentences,
    take_limit,
)


E4_DIR = DATA_DIR / "e4"
DEFAULT_MODEL = MODELS_DIR / "Mistral-7B-Instruct-v0.3"
SELFCHECK_NLI = MODELS_DIR / "deberta-v3-large-mnli"
BASELINE = "Qwen2.5-0.5B-Instruct"

N_RESPONSES = 16  # response 1 is the main answer, 2 to 16 are the samples
BATCHES_PER_SHARD = 20
SELFCHECK_PROMPTS = 16
FRAME_COLUMNS = ["selfcheck_nli", "logprob_neg_mean", "sample_tokens", "stage1_seconds",
                 "stage2_seconds"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["generate", "features", "selfcheck", "frame"])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--name", default=None, help="Folder in data/e4/ (default: the model's)")
    parser.add_argument("--limit", type=int, default=None, help="Prompts to run, for a quick check")
    parser.add_argument("--max-batch-tokens", type=int, default=300_000)
    parser.add_argument("--max-batch-rows", type=int, default=512)
    parser.add_argument("--baseline", action="store_true", help="frame: use Qwen's saved scores")
    return parser.parse_args()


def load_llm(path: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not (path / "config.json").exists():
        raise FileNotFoundError(
            f"{path} not found. On the login node: python scripts/download_signal_models.py")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device)
    return model.eval(), tokenizer


def answering_prompts(limit: int | None) -> pd.DataFrame:
    """The calibration prompts exactly as the answering model sees them."""
    prompts = load_prompts().reset_index(drop=True)
    prompts["prompt"] = [model_prompt(p, c, s) for p, c, s in
                         zip(prompts["prompt"], prompts["context"], prompts["subset"])]
    return take_limit(prompts[["uid", "dataset", "subset", "prompt"]], limit)


# -------------------------------------------------------------------
# generate
# -------------------------------------------------------------------

def answer_lengths(tokens: np.ndarray, eos_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Tokens before the end token, and whether the answer ended by itself."""
    ended = np.isin(tokens, eos_ids)
    stopped = ended.any(axis=1)
    return np.where(stopped, ended.argmax(axis=1), tokens.shape[1]), stopped


def generate(args, out: Path):
    from src.generation.generate_extra_batched import (
        MAX_NEW_TOKENS,
        TEMPERATURE,
        TOP_P,
        batch_seed,
        set_seed,
    )
    from src.signals.judge import token_batches
    from src.signals.single_pass import prompt_ids

    prompts = answering_prompts(args.limit)
    writer = ShardWriter(out / "shards")
    saved = writer.read_all()
    done = set(zip(saved["uid"], saved["response_index"])) if len(saved) else set()
    tasks = [(uid, index) for uid in prompts["uid"] for index in range(1, N_RESPONSES + 1)
             if (uid, index) not in done]
    print(f"[INFO] {args.model.name}: {len(prompts):,} prompts, {len(tasks):,} answers to generate")

    if tasks:
        import torch

        model, tokenizer = load_llm(args.model)
        eos = model.generation_config.eos_token_id
        eos_ids = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        ids = {row.uid: prompt_ids(tokenizer, row.prompt) for row in prompts.itertuples(index=False)}

        # Longest first: a batch that does not fit fails at once, not after hours.
        batches = list(token_batches([len(ids[uid]) + MAX_NEW_TOKENS for uid, _ in tasks],
                                     args.max_batch_tokens, args.max_batch_rows))
        rows, finished, started = [], 0, time.time()
        for number, batch in enumerate(batches, start=1):
            batch_started = time.time()
            members = [tasks[i] for i in batch]
            seed = batch_seed(*members[0])
            set_seed(seed)
            width = max(len(ids[uid]) for uid, _ in members)
            input_ids = torch.full((len(members), width), eos_ids[0], dtype=torch.long)
            attention = torch.zeros((len(members), width), dtype=torch.long)
            for row, (uid, _) in enumerate(members):
                input_ids[row, width - len(ids[uid]):] = torch.tensor(ids[uid])
                attention[row, width - len(ids[uid]):] = 1
            with torch.inference_mode():
                output = model.generate(
                    input_ids=input_ids.to(model.device), attention_mask=attention.to(model.device),
                    max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE,
                    top_p=TOP_P, pad_token_id=eos_ids[0],
                )[:, width:].cpu()
            texts = tokenizer.batch_decode(output, skip_special_tokens=True)
            lengths, stopped = answer_lengths(output.numpy(), eos_ids)
            seconds = (time.time() - batch_started) / len(members)
            rows += [{
                "uid": uid, "response_index": index, "generated_answer": text, "seed": seed,
                "n_tokens": int(n), "stopped": bool(s), "seconds": seconds,
            } for (uid, index), text, n, s in zip(members, texts, lengths, stopped)]
            finished += len(members)

            if number % BATCHES_PER_SHARD == 0 or number == len(batches):
                writer.write(rows)
                rows = []
                minutes = (time.time() - started) / 60
                print(f"[CHECKPOINT] {finished:,}/{len(tasks):,}  {minutes:.1f} min  "
                      f"ETA {minutes / finished * (len(tasks) - finished):.1f} min")

    saved = writer.read_all().drop_duplicates(["uid", "response_index"])
    saved = saved[saved["uid"].isin(set(prompts["uid"]))]
    if len(saved) != len(prompts) * N_RESPONSES:
        raise RuntimeError(f"Expected {len(prompts) * N_RESPONSES:,} answers, have {len(saved):,}.")
    saved = saved.sort_values(["uid", "response_index"])
    is_main = saved["response_index"] == 1
    main = prompts[["uid", "dataset", "subset"]].merge(
        saved[is_main].drop(columns="response_index"), on="uid", validate="one_to_one")
    main.assign(model=args.model.name).to_parquet(out / "answers.parquet", index=False)
    saved[~is_main].to_parquet(out / "samples.parquet", index=False)

    print(main.groupby("subset").agg(
        answers=("uid", "size"), mean_tokens=("n_tokens", "mean"),
        cut_off=("stopped", lambda s: 1 - s.mean())).round(3).to_string())
    print(f"[SUCCESS] Answers -> {out}")


# -------------------------------------------------------------------
# features, selfcheck
# -------------------------------------------------------------------

def features(args, out: Path):
    from src.signals.single_pass import score_answers

    answers = pd.read_parquet(out / "answers.parquet", columns=["uid", "generated_answer"])
    prompts = answering_prompts(args.limit).set_index("uid")["prompt"]
    model, tokenizer = load_llm(args.model)
    rows = score_answers(model, tokenizer, prompts.loc[answers["uid"]].tolist(),
                         answers["generated_answer"].tolist())
    table = pd.DataFrame(rows)
    table.insert(0, "uid", answers["uid"].to_numpy())
    table["logprob_neg_mean"] = -table["b1_mean_token_log_probability"]
    table.to_parquet(out / "features.parquet", index=False)
    print(f"[SUCCESS] {len(table):,} feature rows -> {out / 'features.parquet'}")


def selfcheck(out: Path):
    from src.signals.selfcheck import selfcheck_nli_batch

    answers = pd.read_parquet(out / "answers.parquet", columns=["uid", "generated_answer"])
    samples = pd.read_parquet(out / "samples.parquet")
    texts = samples.sort_values(["uid", "response_index"]).groupby("uid")["generated_answer"].agg(list)
    cost = samples.groupby("uid").agg(sample_tokens=("n_tokens", "sum"), sampling=("seconds", "sum"))

    nli = NLIModel(str(SELFCHECK_NLI))
    rows, started = [], time.time()
    for start in range(0, len(answers), SELFCHECK_PROMPTS):
        batch = answers.iloc[start:start + SELFCHECK_PROMPTS]
        # An answer with no text at all has nothing to contradict.
        items = [(split_sentences(answer) or [""], texts[uid]) for uid, answer in
                 zip(batch["uid"], batch["generated_answer"])]
        batch_started = time.time()
        scores = selfcheck_nli_batch(nli, items)
        seconds = (time.time() - batch_started) / len(batch)
        rows += [{"uid": uid, "selfcheck_nli": float(matrix.mean()), "nli": seconds}
                 for uid, matrix in zip(batch["uid"], scores)]
        if (start // SELFCHECK_PROMPTS) % 200 == 0:
            print(f"[INFO] {len(rows):,}/{len(answers):,}  {(time.time() - started) / 60:.1f} min")
    table = pd.DataFrame(rows).merge(cost, left_on="uid", right_index=True, validate="one_to_one")
    table["stage2_seconds"] = table["sampling"] + table["nli"]
    table[["uid", "selfcheck_nli", "sample_tokens", "stage2_seconds"]].to_parquet(
        out / "selfcheck.parquet", index=False)
    print(f"[SUCCESS] {len(table):,} SelfCheck-NLI scores -> {out / 'selfcheck.parquet'}")


# -------------------------------------------------------------------
# frame
# -------------------------------------------------------------------

def baseline_scores() -> pd.DataFrame:
    """Qwen's saved scores in the same columns."""
    table = pd.read_parquet(DATA_DIR / "b7" / "feature_table.parquet")
    b3 = pd.read_parquet(DATA_DIR / "b3" / "selfcheck_scores.parquet", columns=["uid", "SelfCheck-NLI"])
    b4 = pd.read_parquet(DATA_DIR / "b4" / "scores.parquet", columns=["uid", "subset", "loglik_tokens"])
    b6 = pd.read_parquet(DATA_DIR / "b6" / "scores.parquet", columns=["uid", "logprob_neg_mean"])
    b4["sample_tokens"] = b4["loglik_tokens"].map(lambda tokens: int(np.sum(tokens)))
    b4["stage2_seconds"] = stage2_seconds(b4["subset"])
    for part in (b3.rename(columns={"SelfCheck-NLI": "selfcheck_nli"}),
                 b4[["uid", "sample_tokens", "stage2_seconds"]], b6):
        table = table.merge(part, on="uid", validate="one_to_one")
    return table.assign(stage1_seconds=STAGE1_SECONDS)


def build_frame(labels: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """One row per judged answer. Answers without a verdict keep an empty label."""
    features = [c for c in scores.columns if c.startswith(("b1_", "ling_"))]
    frame = labels[["uid", "subset", "refusal", "hallucinated", "label_method"]].merge(
        scores[["uid"] + FRAME_COLUMNS + features], on="uid", how="left", validate="one_to_one")
    missing = frame[FRAME_COLUMNS + features].isna().any()
    if missing.any():
        raise ValueError(f"Scores missing for some answers: {list(missing[missing].index)}")
    return frame


def frame(args, out: Path):
    if args.baseline:
        labels, scores = PROCESSED_DIR / "judge_labels.parquet", baseline_scores()
    else:
        labels = out / "judge_labels.parquet"
        scores = pd.read_parquet(out / "features.parquet").merge(
            pd.read_parquet(out / "selfcheck.parquet"), on="uid", validate="one_to_one")
    table = build_frame(pd.read_parquet(labels), scores)
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "frame.parquet", index=False)
    print(table.groupby("subset").agg(
        answers=("uid", "size"), no_answer=("refusal", "mean"), labelled=("hallucinated", "count"),
        hallucinated=("hallucinated", "mean")).round(3).to_string())
    print(f"[SUCCESS] {len(table):,} answers -> {out / 'frame.parquet'}")


def main():
    args = parse_args()
    out = E4_DIR / (args.name or (BASELINE if args.baseline else args.model.name))
    if args.stage == "generate":
        generate(args, out)
    elif args.stage == "frame":
        frame(args, out)
    elif (out / f"{args.stage}.parquet").exists():
        print(f"[SKIP] {out / args.stage}.parquet already exists")
    elif args.stage == "features":
        features(args, out)
    else:
        selfcheck(out)


if __name__ == "__main__":
    main()
