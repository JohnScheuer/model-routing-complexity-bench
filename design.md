# model-routing-complexity-bench - Design

**Author:** Joao Felipe De Souza
**Year:** 2026

## 1. Goal

This project benchmarks real-time routing policies that decide, for each incoming
LLM request, whether to send it to a small model or a large model before inference.

The central question is:

> Which routing signal gives the best trade-off between cost savings, quality
> preservation, and hard-request protection?

This is a systems-level benchmark, not a model accuracy benchmark.

---

## 2. Motivation

Three prior benchmarks in this portfolio studied related phenomena in isolation:

- inference-time-scaling-bench: harder tasks need more compute
- draft-model-selection-bench: real cost difference between small and large models
- serving-cost-model-v2: decode dominates total serving cost, not model size alone

This project connects them into a deployable decision problem:

> Given a request arriving now, which model should serve it?

The key insight from serving-cost-model-v2 is that decode dominates cost (82-91%
of total serving cost). This means the biggest routing savings come not just from
easy requests, but from easy requests with long expected outputs.

---

## 3. Design Philosophy

The benchmark is a calibrated simulation rather than an end-to-end serving system.

Why:
1. The dominant questions are about signal quality and policy ordering.
2. Comparing many workloads and policies cheaply requires a cost model.
3. Calibrated parameters from prior benchmarks can be reused directly.

This keeps implementation cost low while capturing the main trade-offs.

---

## 4. Request Model

Each request in the simulation has:

- complexity class: easy, medium, or hard
- difficulty_score: continuous latent difficulty in [0, 1]
- prompt_len: sampled from workload-specific distributions
- expected_output_len: sampled from workload-specific distributions
- length_signal: normalized prompt length
- perplexity_signal: noisy difficulty proxy
- confidence_signal: noisy inverse difficulty proxy
- output_length_signal: noisy expected output length proxy

These observable signals are what routers use to make decisions.
The underlying difficulty_score is hidden from all routers except oracle.

---

## 5. Router Policies

### always_large
Routes every request to the large model.
Baseline. Highest quality, highest cost.

### always_small
Routes every request to the small model.
Lowest cost, unacceptable quality on hard requests.

### random_router
Routes a fixed fraction of requests to the small model randomly.
Control. Used to test whether signal quality matters beyond offload volume.

### length_based_router
Routes to small model if prompt length is below a threshold.
Cheapest to deploy. Weakest signal.

### perplexity_based_router
Routes to small model if draft-model perplexity is below a threshold.
Uses a draft forward pass. Stronger signal than length.

### perplexity_length_router
Combines perplexity with expected output length.
Score = perplexity_signal - 0.30 * output_length_signal.
Routes to small model if score is below threshold.
Targets easy requests that are also expensive in decode.

### confidence_based_router
Routes to small model if draft-model token confidence is above a threshold.
Similar cost to perplexity. Less stable on ambiguous inputs.

### oracle_router
Routes to small model if true difficulty_score is below a threshold.
Theoretical upper bound. Not deployable.

---

## 6. Cost Model

Cost per request:

  cost = prompt_len * prompt_cost_per_tok + output_len * decode_cost_per_tok

Decode dominates because decode_cost_per_tok is 4-6x prompt_cost_per_tok.

This is the key mechanism that makes output-length-aware routing valuable:
the same easy request is much more expensive when its output is long.

---

## 7. Quality Model

Small model quality degrades with difficulty:

  small_quality = 0.985 - 0.18*d - 0.35*d^2.2 - output_penalty * d

Large model quality degrades slowly:

  large_quality = 0.995 - 0.04*d - 0.08*d^2 - output_penalty * d

Where d is the difficulty_score in [0, 1].

---

## 8. Workloads

Six workload regimes cover the main deployment scenarios:

easy_heavy:       60% easy, short prompts, moderate outputs
balanced_mix:     35/35/30 easy/medium/hard, mixed lengths
hard_heavy:       60% hard, long prompts, long outputs
short_hard:       all prompts short, 50% hard tasks
long_easy:        70% easy, all prompts and outputs long
ambiguous_middle: 60% medium difficulty, high signal noise

---

## 9. Key Metrics

Cost:
- avg_cost_per_request
- cost_reduction_vs_always_large
- router_overhead_cost

Quality:
- avg_quality
- quality_drop_vs_always_large
- hard_request_failure_rate
- easy_request_success_rate

Routing:
- small_model_route_frac
- hard_to_small_misroute_rate
- easy_to_large_misroute_rate
- router_precision_for_small
- router_recall_for_easy

Composite:
- net_gain_score = 100 * cost_reduction - 400 * quality_drop - 0.05 * router_latency

---

## 10. Experimental Controls

### Random router (exact matched offload)
For each smart policy, we compute the exact number k of requests it offloads.
We then sample exactly k random requests to offload, repeated 30 times.

This answers: does signal quality matter, or just offload volume?

Results show smart routers deliver 10-18 score points above random at matched
offload count, confirming that selection quality matters as much as volume.

---

## 11. Output Artifacts

### CSVs
- summary.csv: one row per (workload, seed, policy, threshold)
- best_configs.csv: best threshold per (workload, policy)
- best_deployable.csv: best among deployable-only routers per workload
- decision_map.csv: best and second-best overall per workload
- quality_budget_best.csv: best router under each quality drop budget
- deployment_recommendations.csv: practical recommendations with risk labels
- random_control.csv: smart vs exact-random comparison

### Plots
- 01_cost_vs_quality: Pareto scatter per workload
- 02_misroutes: hard misroute rates per policy
- 03_output_vs_savings: output length vs cost reduction
- 04_frontier: threshold sweep frontier curves
- 05_exact_random_control: smart vs random with error bars
- 06_deployment_recommendations: savings by quality budget

---

## 12. Limitations

This project is a calibrated simulation. It does not run real LLM inference.

Limitations:
- synthetic request distributions
- proxy quality model rather than measured task accuracy
- estimated router overhead rather than measured latency
- single model pair (1.5B vs 7B)
- no batching or serving queue effects modeled

These are acceptable because the benchmark targets relative comparison of routing
signal quality, not absolute production performance prediction.

---

## 13. Connection to Portfolio

This project directly connects:

- inference-time-scaling-bench: harder tasks need larger models
- draft-model-selection-bench: real cost differences between model sizes
- serving-cost-model-v2: decode dominates cost, output length matters
- output-length-predictor-bench: predicting output length at admission time

Together these four benchmarks form a complete pipeline:
predict output length -> classify difficulty -> route to right model -> serve.

---

## 14. Summary

This benchmark answers:

  Not which model is cheaper, but which requests should go to which model,
  and how good does the router need to be to make routing worthwhile?

The answer is that perplexity combined with output-length awareness dominates
all other deployable routing strategies, and smart routing delivers 30-50%
higher net gain than random offload at the same volume.

Author: Joao Felipe De Souza
Year: 2026
