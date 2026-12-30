"""
B1 and B2 features for the answers of any model, without storing tokens.

Same definitions as scripts/b1_features.py and extract_linguistic_features.py,
and the same column names as data/b7/feature_table.parquet. Qwen's features
went through data/a3/token_features/; a second model does not need that step.
"""

from __future__ import annotations

import time

import numpy as np

from src.extract_features.extract_linguistic_features import extract_features
from src.signals.common import chat_messages
from src.signals.judge import token_batches


LOW_CONFIDENCE = 0.5


def token_features(log_probs, entropies) -> dict:
    """B1 features from the per-token log-probabilities and entropies (nats)."""
    log_probs = np.asarray(log_probs, dtype=float)
    return {
        "b1_mean_token_log_probability": float(log_probs.mean()),
        "b1_min_token_log_probability": float(log_probs.min()),
        # Sample variance, and 0 for a one-token answer, as in B1.
        "b1_variance_token_log_probability": float(log_probs.var(ddof=1)) if len(log_probs) > 1 else 0.0,
        "b1_average_token_entropy": float(np.mean(entropies)),
        "b1_low_confidence_token_fraction": float((np.exp(log_probs) < LOW_CONFIDENCE).mean()),
        "b1_output_token_length": int(len(log_probs)),
    }


def text_features(answer: str) -> dict:
    """B2 features."""
    return {f"ling_{name}": value for name, value in extract_features(answer).items()}


def prompt_ids(tokenizer, prompt: str) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        chat_messages(prompt), add_generation_prompt=True, tokenize=False
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def score_answers(model, tokenizer, prompts: list[str], answers: list[str],
                  max_batch_tokens: int = 60_000, max_batch_rows: int = 64) -> list[dict]:
    """
    B1 and B2 features per answer, from one teacher-forced pass over the saved
    text (as in A3). ``stage1_seconds`` is the pass time shared over its batch.
    """
    import torch

    device = model.device
    encoded = []
    for prompt, answer in zip(prompts, answers):
        answer_ids = tokenizer.encode(answer, add_special_tokens=False) or [tokenizer.eos_token_id]
        encoded.append((prompt_ids(tokenizer, prompt), answer_ids))

    rows: list[dict] = [{} for _ in answers]
    lengths = [len(p) + len(a) for p, a in encoded]
    for batch in token_batches(lengths, max_batch_tokens, max_batch_rows):
        started = time.time()
        width = max(lengths[i] for i in batch)
        input_ids = torch.zeros((len(batch), width), dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        for row, i in enumerate(batch):
            sequence = encoded[i][0] + encoded[i][1]
            input_ids[row, :len(sequence)] = torch.tensor(sequence)
            attention[row, :len(sequence)] = 1

        with torch.inference_mode():
            # The backbone runs once; the vocabulary-sized output is only
            # computed for the answer tokens.
            hidden = model.model(input_ids=input_ids.to(device), attention_mask=attention.to(device),
                                 use_cache=False).last_hidden_state
            for row, i in enumerate(batch):
                n_prompt, answer_ids = len(encoded[i][0]), encoded[i][1]
                # The state at position t predicts token t + 1.
                states = hidden[row, n_prompt - 1 : n_prompt - 1 + len(answer_ids)]
                log_probs = torch.log_softmax(model.lm_head(states).float(), dim=-1)
                entropy = -(log_probs.exp() * log_probs).sum(-1)
                target = torch.tensor(answer_ids, device=log_probs.device)
                chosen = log_probs.gather(1, target[:, None])[:, 0]
                rows[i] = {**token_features(chosen.cpu().numpy(), entropy.cpu().numpy()),
                           **text_features(answers[i])}
        seconds = (time.time() - started) / len(batch)
        for i in batch:
            rows[i]["stage1_seconds"] = seconds
    return rows
