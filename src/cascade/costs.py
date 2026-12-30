"""
D2 - what each answer costs under a routing decision.

The main unit is extra LLM generations: 15 samples for every answer that
reaches SelfCheck-NLI. Tokens and GPU seconds are reported next to it.

Tokens are counted from the saved samples. GPU seconds are batch times shared
over the answers in a batch, on one RTX PRO 6000, so read them as relative
costs, not as latency. E4 measures them per batch; for Qwen they were not
recorded, so the averages of its own runs are used (sources below).
"""

from __future__ import annotations

import numpy as np

SAMPLES_PER_CALL = 15

# Samples per second. Summarization prompts carry a document, so they are slower.
# logs/regen_summ_64607.out and logs/extra15_batched_62821.out
SAMPLES_PER_SECOND = {"summarization": 25.2}
SAMPLES_PER_SECOND_DEFAULT = 113.1

# SelfCheck-NLI, 15 samples: results/tables/b3_compute_cost.csv (94.4 ms per prompt)
SELFCHECK_NLI_SECONDS = 0.0944

# B8 needs one forward pass over the finished answer:
# data/a3/a3_manifest.json, 330.6 s for 24,652 answers
STAGE1_SECONDS = 330.6 / 24652


def stage2_seconds(subsets) -> np.ndarray:
    """GPU seconds to sample 15 answers and compare them, per answer."""
    speed = np.array([SAMPLES_PER_SECOND.get(s, SAMPLES_PER_SECOND_DEFAULT) for s in subsets])
    return SAMPLES_PER_CALL / speed + SELFCHECK_NLI_SECONDS


def routing_cost(stage2_called, sample_tokens, stage1_seconds, stage2_seconds,
                 uses_stage1: bool) -> dict:
    """Total cost over a set of answers. Tokens and seconds are per answer, all 15 samples."""
    called = np.asarray(stage2_called, dtype=bool)
    seconds = np.asarray(stage2_seconds, dtype=float)
    always_on = float(seconds.sum())
    used = float(seconds[called].sum()) + (float(np.sum(stage1_seconds)) if uses_stage1 else 0.0)
    calls = int(called.sum())
    return {
        "stage2_calls": calls,
        "stage2_call_rate": calls / len(called),
        "extra_llm_generations": calls * SAMPLES_PER_CALL,
        "extra_tokens": int(np.asarray(sample_tokens)[called].sum()),
        "gpu_seconds": used,
        "generation_reduction_vs_always_on": 1.0 - calls / len(called),
        "gpu_seconds_reduction_vs_always_on": 1.0 - used / always_on,
    }
