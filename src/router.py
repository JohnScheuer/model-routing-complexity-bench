import numpy as np


def route_requests(df, policy_name, threshold, seed=None):
    n = len(df)

    if policy_name == "always_large":
        return np.zeros(n, dtype=bool)

    if policy_name == "always_small":
        return np.ones(n, dtype=bool)

    if policy_name == "random_router":
        rng = np.random.default_rng(seed if seed is not None else 999)
        return rng.random(n) <= float(threshold)

    if policy_name == "length_based_router":
        return df["length_signal"].to_numpy(dtype=float) <= float(threshold)

    if policy_name == "perplexity_based_router":
        return df["perplexity_signal"].to_numpy(dtype=float) <= float(threshold)

    if policy_name == "perplexity_length_router":
        score = (
            df["perplexity_signal"].to_numpy(dtype=float)
            - 0.30 * df["output_length_signal"].to_numpy(dtype=float)
        )
        return score <= float(threshold)

    if policy_name == "confidence_based_router":
        return df["confidence_signal"].to_numpy(dtype=float) >= float(threshold)

    if policy_name == "oracle_router":
        return df["difficulty_score"].to_numpy(dtype=float) <= float(threshold)

    raise ValueError(policy_name)


def router_overhead(df, policy_name):
    n = len(df)
    prompt_len = df["prompt_len"].to_numpy(dtype=float)

    if policy_name in {"always_large", "always_small", "oracle_router", "random_router"}:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)

    if policy_name == "length_based_router":
        cost = np.full(n, 0.0025, dtype=float)
        lat  = np.full(n, 0.15, dtype=float)
        return cost, lat

    if policy_name == "perplexity_based_router":
        cost = prompt_len * 0.00018
        lat  = prompt_len * 0.028
        return cost, lat

    if policy_name == "perplexity_length_router":
        cost = prompt_len * 0.00018 + 0.0006
        lat  = prompt_len * 0.028 + 0.35
        return cost, lat

    if policy_name == "confidence_based_router":
        cost = prompt_len * 0.00022 + 0.0040
        lat  = prompt_len * 0.032 + 0.80
        return cost, lat

    raise ValueError(policy_name)
