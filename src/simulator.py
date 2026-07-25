import numpy as np

from src.config import MODEL_PAIR_NAME, SMALL_GOOD_QUALITY_THRESHOLD
from src.router import route_requests, router_overhead


def evaluate_policy(df, workload_name, seed, policy_name, threshold):
    route_small = route_requests(df, policy_name, threshold, seed=seed)
    route_large = ~route_small

    router_cost, router_latency = router_overhead(df, policy_name)

    small_cost = df["small_cost"].to_numpy(dtype=float)
    large_cost = df["large_cost"].to_numpy(dtype=float)

    small_latency = df["small_latency_ms"].to_numpy(dtype=float)
    large_latency = df["large_latency_ms"].to_numpy(dtype=float)

    small_quality = df["small_quality"].to_numpy(dtype=float)
    large_quality = df["large_quality"].to_numpy(dtype=float)

    prompt_len = df["prompt_len"].to_numpy(dtype=float)
    output_len = df["expected_output_len"].to_numpy(dtype=float)
    decode_share_large = df["large_decode_cost_share"].to_numpy(dtype=float)

    chosen_cost = np.where(route_small, small_cost, large_cost)
    chosen_latency = np.where(route_small, small_latency, large_latency)
    chosen_quality = np.where(route_small, small_quality, large_quality)

    total_cost = chosen_cost + router_cost
    total_latency = chosen_latency + router_latency

    baseline_large_cost = float(np.mean(large_cost))
    baseline_large_latency = float(np.mean(large_latency))
    baseline_large_quality = float(np.mean(large_quality))

    avg_cost = float(np.mean(total_cost))
    avg_latency = float(np.mean(total_latency))
    p95_latency = float(np.percentile(total_latency, 95))
    avg_quality = float(np.mean(chosen_quality))

    cost_reduction = 1.0 - (avg_cost / max(baseline_large_cost, 1e-9))
    latency_reduction = 1.0 - (avg_latency / max(baseline_large_latency, 1e-9))
    quality_drop = float(np.mean(large_quality - chosen_quality))

    complexity = df["complexity"].to_numpy()
    easy_mask = complexity == "easy"
    hard_mask = complexity == "hard"

    small_eligible = small_quality >= SMALL_GOOD_QUALITY_THRESHOLD

    routed_small_frac = float(np.mean(route_small))
    routed_large_frac = 1.0 - routed_small_frac

    hard_to_small = float(np.mean(route_small[hard_mask])) if np.any(hard_mask) else np.nan
    easy_to_large = float(np.mean(route_large[easy_mask])) if np.any(easy_mask) else np.nan

    if np.any(route_small):
        precision_small = float(np.mean(small_eligible[route_small]))
        avg_output_small = float(np.mean(output_len[route_small]))
    else:
        precision_small = np.nan
        avg_output_small = np.nan

    if np.any(small_eligible):
        recall_small = float(np.mean(route_small[small_eligible]))
    else:
        recall_small = np.nan

    if np.any(route_large):
        avg_output_large = float(np.mean(output_len[route_large]))
    else:
        avg_output_large = np.nan

    hard_failure_proxy = float(np.mean(1.0 - chosen_quality[hard_mask])) if np.any(hard_mask) else np.nan
    easy_success_rate = float(np.mean(chosen_quality[easy_mask])) if np.any(easy_mask) else np.nan

    avg_router_cost = float(np.mean(router_cost))
    avg_router_latency = float(np.mean(router_latency))

    quality_per_cost = avg_quality / max(avg_cost, 1e-9)

    net_gain_score = (
        100.0 * cost_reduction
        - 400.0 * quality_drop
        - 0.05 * avg_router_latency
    )

    return {
        "model_pair": MODEL_PAIR_NAME,
        "workload": workload_name,
        "seed": seed,
        "policy": policy_name,
        "threshold": np.nan if threshold is None else float(threshold),
        "threshold_label": "none" if threshold is None else f"{float(threshold):.2f}",

        "avg_prompt_len": float(np.mean(prompt_len)),
        "avg_output_len": float(np.mean(output_len)),
        "avg_output_len_routed_small": avg_output_small,
        "avg_output_len_routed_large": avg_output_large,
        "baseline_large_decode_share": float(np.mean(decode_share_large)),

        "avg_cost_per_request": avg_cost,
        "baseline_large_cost_per_request": baseline_large_cost,
        "cost_reduction_vs_always_large": cost_reduction,
        "router_overhead_cost": avg_router_cost,

        "avg_quality": avg_quality,
        "baseline_large_quality": baseline_large_quality,
        "quality_drop_vs_always_large": quality_drop,
        "hard_request_failure_rate": hard_failure_proxy,
        "easy_request_success_rate": easy_success_rate,
        "quality_per_cost": quality_per_cost,

        "avg_latency_ms": avg_latency,
        "p95_latency_ms": p95_latency,
        "baseline_large_latency_ms": baseline_large_latency,
        "latency_reduction_vs_always_large": latency_reduction,
        "router_overhead_ms": avg_router_latency,

        "small_model_route_frac": routed_small_frac,
        "large_model_route_frac": routed_large_frac,
        "hard_to_small_misroute_rate": hard_to_small,
        "easy_to_large_misroute_rate": easy_to_large,
        "router_precision_for_small": precision_small,
        "router_recall_for_easy": recall_small,

        "net_gain_score": net_gain_score,
    }
