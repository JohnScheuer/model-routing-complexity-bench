import numpy as np

from src.config import MODEL_PAIR_NAME, SMALL_MODEL, LARGE_MODEL


def attach_model_metrics(df):
    out = df.copy()

    d = out["difficulty_score"].to_numpy(dtype=float)
    prompt_len = out["prompt_len"].to_numpy(dtype=float)
    output_len = out["expected_output_len"].to_numpy(dtype=float)

    out["small_cost"] = (
        prompt_len * SMALL_MODEL["prompt_cost_per_tok"] +
        output_len * SMALL_MODEL["decode_cost_per_tok"]
    )
    out["large_cost"] = (
        prompt_len * LARGE_MODEL["prompt_cost_per_tok"] +
        output_len * LARGE_MODEL["decode_cost_per_tok"]
    )

    out["small_latency_ms"] = (
        prompt_len * SMALL_MODEL["prompt_ms_per_tok"] +
        output_len * SMALL_MODEL["decode_ms_per_tok"]
    )
    out["large_latency_ms"] = (
        prompt_len * LARGE_MODEL["prompt_ms_per_tok"] +
        output_len * LARGE_MODEL["decode_ms_per_tok"]
    )

    small_quality = (
        0.985
        - 0.18 * d
        - 0.35 * np.power(d, 2.2)
        - 0.025 * np.clip((output_len - 220.0) / 220.0, 0.0, 1.0) * d
    )
    large_quality = (
        0.995
        - 0.04 * d
        - 0.08 * np.power(d, 2.0)
        - 0.010 * np.clip((output_len - 260.0) / 260.0, 0.0, 1.0) * d
    )

    out["small_quality"] = np.clip(small_quality, 0.40, 0.985)
    out["large_quality"] = np.clip(large_quality, 0.82, 0.995)

    out["large_decode_cost_share"] = (
        output_len * LARGE_MODEL["decode_cost_per_tok"]
    ) / np.maximum(out["large_cost"].to_numpy(dtype=float), 1e-9)

    out["small_decode_cost_share"] = (
        output_len * SMALL_MODEL["decode_cost_per_tok"]
    ) / np.maximum(out["small_cost"].to_numpy(dtype=float), 1e-9)

    out["model_pair"] = MODEL_PAIR_NAME
    return out
