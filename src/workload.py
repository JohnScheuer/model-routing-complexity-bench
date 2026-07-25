import numpy as np
import pandas as pd

from src.config import WORKLOADS, LENGTH_SIGNAL_SCALE, OUTPUT_SIGNAL_SCALE


def _sample_difficulty(rng, complexity, blend):
    if complexity == "easy":
        base = rng.beta(2.0, 8.0)
    elif complexity == "medium":
        base = rng.beta(4.0, 4.0)
    elif complexity == "hard":
        base = rng.beta(8.0, 2.0)
    else:
        raise ValueError(complexity)

    if blend > 0.0:
        middle = rng.beta(4.0, 4.0)
        base = (1.0 - blend) * base + blend * middle

    return float(np.clip(base, 0.0, 1.0))


def _sample_len(rng, mean, sd, lo, hi):
    x = rng.normal(mean, sd)
    return int(np.clip(round(x), lo, hi))


def build_workload(workload_name, seed):
    cfg = WORKLOADS[workload_name]
    rng = np.random.default_rng(seed)

    n = cfg["request_count"]
    classes = np.array(["easy", "medium", "hard"])
    probs = np.array([cfg["class_probs"][c] for c in classes], dtype=float)
    probs = probs / probs.sum()

    complexities = rng.choice(classes, size=n, p=probs)

    rows = []
    for req_id, comp in enumerate(complexities):
        difficulty = _sample_difficulty(rng, comp, cfg["difficulty_blend"])

        prompt_len = _sample_len(
            rng,
            cfg["prompt_means"][comp],
            cfg["prompt_sds"][comp],
            12,
            512,
        )
        output_len = _sample_len(
            rng,
            cfg["output_means"][comp],
            cfg["output_sds"][comp],
            16,
            512,
        )

        length_signal = float(np.clip(prompt_len / LENGTH_SIGNAL_SCALE, 0.0, 1.0))
        perplexity_signal = float(np.clip(
            difficulty + rng.normal(0.0, cfg["perplexity_noise"]),
            0.0, 1.0
        ))
        confidence_signal = float(np.clip(
            1.0 - difficulty + rng.normal(0.0, cfg["confidence_noise"]),
            0.0, 1.0
        ))

        output_length_signal = float(np.clip(
            (output_len / OUTPUT_SIGNAL_SCALE) + rng.normal(0.0, 0.08),
            0.0, 1.0
        ))

        rows.append({
            "request_id": req_id,
            "workload": workload_name,
            "complexity": comp,
            "difficulty_score": difficulty,
            "prompt_len": prompt_len,
            "expected_output_len": output_len,
            "length_signal": length_signal,
            "perplexity_signal": perplexity_signal,
            "confidence_signal": confidence_signal,
            "output_length_signal": output_length_signal,
        })

    return pd.DataFrame(rows)
