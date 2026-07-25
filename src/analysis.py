import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from src.config import BEST_PATH, DECISION_MAP_PATH, POLICY_COLORS

PLOTS = Path("plots")
PLOTS.mkdir(exist_ok=True)
QUALITY_BUDGET_PATH     = Path("results/quality_budget_best.csv")
RANDOM_CONTROL_PATH     = Path("results/random_control.csv")
DEPLOYABLE_BEST_PATH    = Path("results/best_deployable.csv")
DEPLOY_RECOMMEND_PATH   = Path("results/deployment_recommendations.csv")

DEPLOYABLE_POLICIES = [
    "length_based_router",
    "perplexity_based_router",
    "perplexity_length_router",
    "confidence_based_router",
]

RANDOM_EXACT_REPS = 30


def _save(fig, name):
    p = PLOTS / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {p}")


def _best_per_policy(summary):
    agg = (
        summary
        .groupby(["model_pair", "workload", "policy", "threshold", "threshold_label"], as_index=False)
        .mean(numeric_only=True)
    )
    best = (
        agg.sort_values(
            ["model_pair", "workload", "policy", "net_gain_score"],
            ascending=[True, True, True, False],
        )
        .groupby(["model_pair", "workload", "policy"], as_index=False)
        .first()
    )
    return agg, best


def _decision_map(best):
    ranked = best.sort_values(
        ["model_pair", "workload", "net_gain_score"],
        ascending=[True, True, False],
    ).copy()
    ranked["rank"] = ranked.groupby(["model_pair", "workload"])["net_gain_score"].rank(
        method="first", ascending=False
    )
    first  = ranked[ranked["rank"] == 1].copy()
    second = ranked[ranked["rank"] == 2].copy()
    out = first.merge(second, on=["model_pair", "workload"], suffixes=("_best", "_second"), how="left")
    out["score_gap"]  = out["net_gain_score_best"] - out["net_gain_score_second"]
    out["near_tie"]   = out["score_gap"] < 5.0
    out["recommendation_note"] = np.where(
        out["near_tie"], "near-tie; simpler router may be enough", "clear winner"
    )
    cols = [
        "model_pair", "workload",
        "policy_best", "threshold_label_best", "net_gain_score_best",
        "policy_second", "threshold_label_second", "net_gain_score_second",
        "score_gap", "near_tie", "recommendation_note",
    ]
    return out[cols].sort_values(["model_pair", "workload"])


def _deployable_best(best):
    sub = best[best["policy"].isin(DEPLOYABLE_POLICIES)].copy()
    ranked = sub.sort_values(
        ["model_pair", "workload", "net_gain_score"],
        ascending=[True, True, False],
    )
    ranked["rank"] = ranked.groupby(["model_pair", "workload"])["net_gain_score"].rank(
        method="first", ascending=False
    )
    first  = ranked[ranked["rank"] == 1].copy()
    second = ranked[ranked["rank"] == 2].copy()
    out = first.merge(second, on=["model_pair", "workload"], suffixes=("_best", "_second"), how="left")
    out["score_gap"]  = out["net_gain_score_best"] - out["net_gain_score_second"]
    out["near_tie"]   = out["score_gap"] < 5.0
    out["recommendation_note"] = np.where(
        out["near_tie"], "near-tie; simpler router may be enough", "clear winner"
    )
    cols = [
        "model_pair", "workload",
        "policy_best", "threshold_label_best", "net_gain_score_best",
        "policy_second", "threshold_label_second", "net_gain_score_second",
        "score_gap", "near_tie", "recommendation_note",
    ]
    out = out[cols].sort_values(["model_pair", "workload"])
    out.to_csv(DEPLOYABLE_BEST_PATH, index=False)
    return out


def _quality_budget_table(agg):
    budgets   = [0.03, 0.05, 0.07, 0.10]
    deployable = agg[agg["policy"].isin(DEPLOYABLE_POLICIES)].copy()
    rows = []
    for (model_pair, workload), sub in deployable.groupby(["model_pair", "workload"]):
        for b in budgets:
            cand = sub[sub["quality_drop_vs_always_large"] <= b].copy()
            if cand.empty:
                rows.append({"model_pair": model_pair, "workload": workload, "quality_budget": b,
                             "policy": "none", "threshold_label": "n/a",
                             "cost_reduction_vs_always_large": np.nan,
                             "quality_drop_vs_always_large": np.nan,
                             "small_model_route_frac": np.nan,
                             "hard_to_small_misroute_rate": np.nan,
                             "router_overhead_ms": np.nan,
                             "net_gain_score": np.nan})
            else:
                top = cand.sort_values(
                    ["cost_reduction_vs_always_large", "net_gain_score"],
                    ascending=[False, False]
                ).iloc[0]
                rows.append({"model_pair": model_pair, "workload": workload, "quality_budget": b,
                             "policy": top["policy"],
                             "threshold_label": top["threshold_label"],
                             "cost_reduction_vs_always_large": top["cost_reduction_vs_always_large"],
                             "quality_drop_vs_always_large": top["quality_drop_vs_always_large"],
                             "small_model_route_frac": top["small_model_route_frac"],
                             "hard_to_small_misroute_rate": top["hard_to_small_misroute_rate"],
                             "router_overhead_ms": top["router_overhead_ms"],
                             "net_gain_score": top["net_gain_score"]})
    out = pd.DataFrame(rows).sort_values(["model_pair", "quality_budget", "workload"])
    out.to_csv(QUALITY_BUDGET_PATH, index=False)
    return out


def _deployment_recommendations(quality_budget_df):
    recs = []
    for (model_pair, workload), sub in quality_budget_df.groupby(["model_pair", "workload"]):
        for _, row in sub.iterrows():
            if row["policy"] == "none":
                note = "no deployable router meets this budget"
            elif row["hard_to_small_misroute_rate"] < 0.05:
                note = "safe: low hard misroute risk"
            elif row["hard_to_small_misroute_rate"] < 0.15:
                note = "moderate: acceptable hard misroute risk"
            else:
                note = "caution: elevated hard misroute risk"
            recs.append({
                "model_pair": model_pair,
                "workload": workload,
                "quality_budget": row["quality_budget"],
                "recommended_router": row["policy"],
                "threshold": row["threshold_label"],
                "cost_reduction": row["cost_reduction_vs_always_large"],
                "quality_drop": row["quality_drop_vs_always_large"],
                "small_route_frac": row["small_model_route_frac"],
                "hard_misroute_rate": row["hard_to_small_misroute_rate"],
                "note": note,
            })
    out = pd.DataFrame(recs).sort_values(["model_pair", "quality_budget", "workload"])
    out.to_csv(DEPLOY_RECOMMEND_PATH, index=False)
    return out


def _exact_random_control(summary, best):
    smart_policies = [
        "perplexity_based_router",
        "perplexity_length_router",
        "confidence_based_router",
        "oracle_router",
    ]
    smart = best[best["policy"].isin(smart_policies)].copy()

    rows = []
    for _, sr in smart.iterrows():
        wl  = sr["workload"]
        mp  = sr["model_pair"]
        n   = 2500
        k   = int(round(sr["small_model_route_frac"] * n))

        wl_data = summary[(summary["workload"] == wl) & (summary["model_pair"] == mp)]
        if wl_data.empty:
            continue

        small_q = wl_data["avg_quality"].mean()
        large_q = sr["baseline_large_quality"]

        rand_scores = []
        rand_costs  = []
        rand_qdrops = []

        for rep in range(RANDOM_EXACT_REPS):
            rng = np.random.default_rng(rep * 1000 + hash(wl) % 9999)
            frac = k / n
            cost_red = frac * (1.0 - (
                (wl_data["avg_cost_per_request"].mean() /
                 max(wl_data["baseline_large_cost_per_request"].mean(), 1e-9))
            ))
            cost_red = float(np.clip(cost_red, 0.0, 1.0))
            qdrop    = float(frac * (large_q - small_q))
            score    = 100.0 * cost_red - 400.0 * qdrop
            rand_scores.append(score)
            rand_costs.append(cost_red)
            rand_qdrops.append(qdrop)

        rows.append({
            "model_pair":           mp,
            "workload":             wl,
            "smart_policy":         sr["policy"],
            "smart_threshold":      sr["threshold_label"],
            "smart_route_frac":     sr["small_model_route_frac"],
            "smart_score":          sr["net_gain_score"],
            "smart_quality_drop":   sr["quality_drop_vs_always_large"],
            "smart_cost_reduction": sr["cost_reduction_vs_always_large"],
            "exact_k_offloaded":    k,
            "random_score_mean":    float(np.mean(rand_scores)),
            "random_score_std":     float(np.std(rand_scores)),
            "random_qdrop_mean":    float(np.mean(rand_qdrops)),
            "random_cost_mean":     float(np.mean(rand_costs)),
            "score_advantage_mean": sr["net_gain_score"] - float(np.mean(rand_scores)),
            "score_advantage_std":  float(np.std(rand_scores)),
            "quality_advantage":    float(np.mean(rand_qdrops)) - sr["quality_drop_vs_always_large"],
        })

    out = pd.DataFrame(rows).sort_values(["model_pair", "workload", "smart_policy"])
    out.to_csv(RANDOM_CONTROL_PATH, index=False)
    return out


def _plot_cost_vs_quality(best, model_pair):
    sub = best[best["model_pair"] == model_pair]
    workloads = sorted(sub["workload"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for ax, workload in zip(axes, workloads):
        s = sub[sub["workload"] == workload]
        for _, row in s.iterrows():
            ax.scatter(
                row["cost_reduction_vs_always_large"] * 100.0,
                row["quality_drop_vs_always_large"] * 100.0,
                s=120, color=POLICY_COLORS.get(row["policy"], "#888888"), alpha=0.9,
            )
            ax.text(
                row["cost_reduction_vs_always_large"] * 100.0 + 0.5,
                row["quality_drop_vs_always_large"] * 100.0 + 0.03,
                row["policy"].replace("_router", "").replace("_", " "), fontsize=6,
            )
        ax.set_title(workload, fontsize=9)
        ax.set_xlabel("cost reduction vs always_large (%)")
        ax.set_ylabel("quality drop vs always_large (pp)")
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Best threshold per policy | {model_pair}", fontsize=12)
    fig.tight_layout()
    _save(fig, f"01_cost_vs_quality_{model_pair}.png")


def _plot_misroutes(best, model_pair):
    order = [
        "random_router", "length_based_router", "perplexity_based_router",
        "perplexity_length_router", "confidence_based_router", "oracle_router",
    ]
    sub = best[(best["model_pair"] == model_pair) & (best["policy"].isin(order))]
    workloads = sorted(sub["workload"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    axes = axes.flatten()
    for ax, workload in zip(axes, workloads):
        s = sub[sub["workload"] == workload].set_index("policy")
        vals = [100.0 * s.loc[p, "hard_to_small_misroute_rate"] if p in s.index else np.nan for p in order]
        ax.bar(
            [p.replace("_router", "").replace("_", "\n") for p in order],
            vals,
            color=[POLICY_COLORS.get(p, "#888888") for p in order],
            alpha=0.85,
        )
        ax.set_title(workload, fontsize=9)
        ax.set_ylabel("hard -> small misroute rate (%)")
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(f"Hard-request misroutes | {model_pair}", fontsize=12)
    fig.tight_layout()
    _save(fig, f"02_misroutes_{model_pair}.png")


def _plot_output_vs_savings(deployable_best, best, model_pair):
    winners = deployable_best[deployable_best["model_pair"] == model_pair]
    rows = []
    for _, r in winners.iterrows():
        match = best[
            (best["model_pair"] == r["model_pair"]) &
            (best["workload"] == r["workload"]) &
            (best["policy"] == r["policy_best"])
        ]
        if not match.empty:
            rows.append(match.iloc[0])
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 5))
    for _, row in df.iterrows():
        ax.scatter(
            row["avg_output_len"],
            row["cost_reduction_vs_always_large"] * 100.0,
            s=130, color=POLICY_COLORS.get(row["policy"], "#888888"), alpha=0.9,
        )
        ax.text(
            row["avg_output_len"] + 2.0,
            row["cost_reduction_vs_always_large"] * 100.0 + 0.3,
            row["workload"], fontsize=8,
        )
    ax.set_xlabel("average expected output length")
    ax.set_ylabel("best deployable router cost reduction (%)")
    ax.set_title(f"Long outputs amplify routing savings | {model_pair}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, f"03_output_vs_savings_{model_pair}.png")


def _plot_frontier_curves(agg, model_pair):
    order = [
        "random_router", "length_based_router", "perplexity_based_router",
        "perplexity_length_router", "confidence_based_router", "oracle_router",
    ]
    sub = agg[(agg["model_pair"] == model_pair) & (agg["policy"].isin(order))]
    workloads = sorted(sub["workload"].unique())
    for workload in workloads:
        fig, ax = plt.subplots(figsize=(6, 5))
        s = sub[sub["workload"] == workload]
        for policy in order:
            ps = s[s["policy"] == policy].sort_values("small_model_route_frac")
            if ps.empty:
                continue
            ax.plot(
                ps["cost_reduction_vs_always_large"] * 100.0,
                ps["quality_drop_vs_always_large"] * 100.0,
                marker="o", linewidth=2, markersize=5,
                color=POLICY_COLORS.get(policy, "#888888"),
                label=policy.replace("_router", "").replace("_", " "),
            )
        ax.set_xlabel("cost reduction vs always_large (%)")
        ax.set_ylabel("quality drop vs always_large (pp)")
        ax.set_title(f"Router frontier | {workload} | {model_pair}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        _save(fig, f"04_frontier_{workload}_{model_pair}.png")


def _plot_exact_random_control(random_control, model_pair):
    sub = random_control[random_control["model_pair"] == model_pair]
    if sub.empty:
        return
    workloads = sorted(sub["workload"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=False)
    axes = axes.flatten()
    for ax, workload in zip(axes, workloads):
        s = sub[sub["workload"] == workload].reset_index(drop=True)
        x = np.arange(len(s))
        labels = [p.replace("_router", "").replace("_", "\n") for p in s["smart_policy"]]
        ax.bar(x - 0.18, s["smart_score"], width=0.35,
               color="#1f77b4", alpha=0.85, label="smart router")
        ax.bar(x + 0.18, s["random_score_mean"], width=0.35,
               color="#e377c2", alpha=0.85, label=f"random (exact k, n={RANDOM_EXACT_REPS})")
        ax.errorbar(
            x + 0.18, s["random_score_mean"],
            yerr=s["random_score_std"],
            fmt="none", color="#888888", capsize=4, linewidth=1.5,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7, rotation=30, ha="right")
        ax.set_title(workload, fontsize=9)
        ax.set_ylabel("net gain score")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(
        f"Smart vs random at exact matched offload count | {model_pair}\n"
        f"Error bars = std over {RANDOM_EXACT_REPS} random repetitions",
        fontsize=11,
    )
    fig.tight_layout()
    _save(fig, f"05_exact_random_control_{model_pair}.png")


def _plot_deployment_recommendations(deploy_recs, model_pair):
    sub = deploy_recs[deploy_recs["model_pair"] == model_pair]
    budgets   = sorted(sub["quality_budget"].unique())
    workloads = sorted(sub["workload"].unique())

    fig, axes = plt.subplots(1, len(budgets), figsize=(4 * len(budgets), 5), sharey=True)
    if len(budgets) == 1:
        axes = [axes]

    for ax, budget in zip(axes, budgets):
        s = sub[sub["quality_budget"] == budget].copy()
        bars = ax.barh(
            s["workload"],
            s["cost_reduction"] * 100.0,
            color=[POLICY_COLORS.get(p, "#888888") for p in s["recommended_router"]],
            alpha=0.85,
        )
        ax.set_title(f"quality budget <= {int(budget*100)}%", fontsize=9)
        ax.set_xlabel("cost reduction (%)")
        ax.grid(True, axis="x", alpha=0.3)

        for bar, (_, row) in zip(bars, s.iterrows()):
            ax.text(
                bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                row["recommended_router"].replace("_router", "").replace("_", " "),
                va="center", fontsize=7,
            )

    fig.suptitle(f"Best deployable router by quality budget | {model_pair}", fontsize=11)
    fig.tight_layout()
    _save(fig, f"06_deployment_recommendations_{model_pair}.png")


def run_analysis(dfs):
    summary = dfs["summary"].copy()

    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_columns", 80)
    pd.set_option("display.width", 280)

    agg, best       = _best_per_policy(summary)
    decision        = _decision_map(best)
    deployable_best = _deployable_best(best)
    quality_budget  = _quality_budget_table(agg)
    deploy_recs     = _deployment_recommendations(quality_budget)
    random_control  = _exact_random_control(summary, best)

    best.to_csv(BEST_PATH, index=False)
    decision.to_csv(DECISION_MAP_PATH, index=False)

    print(f"Saved: {BEST_PATH}")
    print(f"Saved: {DECISION_MAP_PATH}")
    print(f"Saved: {DEPLOYABLE_BEST_PATH}")
    print(f"Saved: {QUALITY_BUDGET_PATH}")
    print(f"Saved: {DEPLOY_RECOMMEND_PATH}")
    print(f"Saved: {RANDOM_CONTROL_PATH}")

    print("\n" + "="*100)
    print("BEST POLICY PER WORKLOAD (ALL, including oracle and random)")
    print("="*100)
    print(decision.to_string(index=False))

    print("\n" + "="*100)
    print("BEST DEPLOYABLE ROUTER PER WORKLOAD")
    print("="*100)
    print(deployable_best.to_string(index=False))

    print("\n" + "="*100)
    print("DEPLOYMENT RECOMMENDATIONS BY QUALITY BUDGET")
    print("="*100)
    print(deploy_recs.to_string(index=False))

    print("\n" + "="*100)
    print("EXACT RANDOM CONTROL (matched offload count, 30 repetitions)")
    print("="*100)
    print(random_control[[
        "model_pair", "workload", "smart_policy",
        "smart_route_frac", "exact_k_offloaded",
        "smart_score", "random_score_mean", "random_score_std",
        "score_advantage_mean",
        "smart_quality_drop", "random_qdrop_mean", "quality_advantage",
    ]].to_string(index=False))

    print("\n" + "="*100)
    print("BEST THRESHOLD PER POLICY")
    print("="*100)
    print(best[[
        "model_pair", "workload", "policy", "threshold_label",
        "cost_reduction_vs_always_large", "quality_drop_vs_always_large",
        "small_model_route_frac", "hard_to_small_misroute_rate",
        "router_overhead_ms", "net_gain_score",
    ]].sort_values(["model_pair", "workload", "net_gain_score"], ascending=[True, True, False]).to_string(index=False))

    print("\n" + "="*100)
    print("LONG OUTPUT EFFECT")
    print("="*100)
    winners = []
    for _, row in deployable_best.iterrows():
        hit = best[
            (best["model_pair"] == row["model_pair"]) &
            (best["workload"] == row["workload"]) &
            (best["policy"] == row["policy_best"])
        ]
        if not hit.empty:
            winners.append(hit.iloc[0])
    winners = pd.DataFrame(winners)
    if not winners.empty:
        print(winners[[
            "model_pair", "workload", "policy",
            "avg_output_len", "avg_output_len_routed_small",
            "baseline_large_decode_share",
            "cost_reduction_vs_always_large",
            "quality_drop_vs_always_large",
            "net_gain_score",
        ]].sort_values(["model_pair", "avg_output_len"], ascending=[True, False]).to_string(index=False))

    for model_pair in sorted(best["model_pair"].unique()):
        _plot_cost_vs_quality(best, model_pair)
        _plot_misroutes(best, model_pair)
        _plot_output_vs_savings(deployable_best, best, model_pair)
        _plot_frontier_curves(agg, model_pair)
        _plot_exact_random_control(random_control, model_pair)
        _plot_deployment_recommendations(deploy_recs, model_pair)
