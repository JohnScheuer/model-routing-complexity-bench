from pathlib import Path
import pandas as pd

from src.config import RANDOM_SEEDS, WORKLOADS, POLICIES, SUMMARY_PATH
from src.workload import build_workload
from src.models import attach_model_metrics
from src.simulator import evaluate_policy


def run_bench():
    Path(SUMMARY_PATH).parent.mkdir(parents=True, exist_ok=True)

    rows = []
    total = sum(len(p["thresholds"]) for p in POLICIES) * len(WORKLOADS) * len(RANDOM_SEEDS)
    done = 0

    for workload_name in WORKLOADS:
        print(f"\n{'='*80}")
        print(f"workload={workload_name}")

        for seed in RANDOM_SEEDS:
            requests = build_workload(workload_name, seed)
            requests = attach_model_metrics(requests)

            for policy in POLICIES:
                for threshold in policy["thresholds"]:
                    res = evaluate_policy(
                        requests,
                        workload_name=workload_name,
                        seed=seed,
                        policy_name=policy["name"],
                        threshold=threshold,
                    )
                    rows.append(res)
                    done += 1

                    print(
                        f"  seed={seed:<2d} "
                        f"policy={policy['name']:24s} "
                        f"thr={res['threshold_label']:>4s} "
                        f"save={res['cost_reduction_vs_always_large']*100:6.2f}% "
                        f"qdrop={res['quality_drop_vs_always_large']:.4f} "
                        f"small={res['small_model_route_frac']*100:6.2f}% "
                        f"mis_h2s={res['hard_to_small_misroute_rate']*100:6.2f}% "
                        f"score={res['net_gain_score']:7.2f} "
                        f"[{done}/{total}]"
                    )

    df = pd.DataFrame(rows)
    df.to_csv(SUMMARY_PATH, index=False)
    print(f"\nSaved: {SUMMARY_PATH}")
    return {"summary": df}
