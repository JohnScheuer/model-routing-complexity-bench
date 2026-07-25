RANDOM_SEEDS = [11, 22, 33]

MODEL_PAIR_NAME = "small_1p5b_vs_large_7b"

SMALL_MODEL = {
    "name": "small_1p5b",
    "prompt_cost_per_tok": 0.0007,
    "decode_cost_per_tok": 0.0028,
    "prompt_ms_per_tok":   0.030,
    "decode_ms_per_tok":   0.550,
}

LARGE_MODEL = {
    "name": "large_7b",
    "prompt_cost_per_tok": 0.0045,
    "decode_cost_per_tok": 0.0180,
    "prompt_ms_per_tok":   0.120,
    "decode_ms_per_tok":   2.200,
}

SMALL_GOOD_QUALITY_THRESHOLD = 0.90
LENGTH_SIGNAL_SCALE = 320.0
OUTPUT_SIGNAL_SCALE = 320.0

WORKLOADS = {
    "easy_heavy": {
        "request_count": 2500,
        "class_probs": {"easy": 0.60, "medium": 0.25, "hard": 0.15},
        "prompt_means": {"easy": 70, "medium": 120, "hard": 150},
        "prompt_sds":   {"easy": 22, "medium": 30,  "hard": 34},
        "output_means": {"easy": 140, "medium": 180, "hard": 210},
        "output_sds":   {"easy": 35,  "medium": 45,  "hard": 55},
        "perplexity_noise": 0.075,
        "confidence_noise": 0.100,
        "difficulty_blend": 0.00,
    },
    "balanced_mix": {
        "request_count": 2500,
        "class_probs": {"easy": 0.35, "medium": 0.35, "hard": 0.30},
        "prompt_means": {"easy": 80, "medium": 125, "hard": 165},
        "prompt_sds":   {"easy": 24, "medium": 34,  "hard": 40},
        "output_means": {"easy": 145, "medium": 185, "hard": 220},
        "output_sds":   {"easy": 38,  "medium": 48,  "hard": 60},
        "perplexity_noise": 0.085,
        "confidence_noise": 0.110,
        "difficulty_blend": 0.05,
    },
    "hard_heavy": {
        "request_count": 2500,
        "class_probs": {"easy": 0.15, "medium": 0.25, "hard": 0.60},
        "prompt_means": {"easy": 75, "medium": 130, "hard": 175},
        "prompt_sds":   {"easy": 22, "medium": 34,  "hard": 42},
        "output_means": {"easy": 140, "medium": 195, "hard": 235},
        "output_sds":   {"easy": 35,  "medium": 50,  "hard": 62},
        "perplexity_noise": 0.075,
        "confidence_noise": 0.105,
        "difficulty_blend": 0.03,
    },
    "short_hard": {
        "request_count": 2500,
        "class_probs": {"easy": 0.25, "medium": 0.25, "hard": 0.50},
        "prompt_means": {"easy": 55, "medium": 65, "hard": 60},
        "prompt_sds":   {"easy": 14, "medium": 16, "hard": 15},
        "output_means": {"easy": 110, "medium": 150, "hard": 210},
        "output_sds":   {"easy": 28,  "medium": 40,  "hard": 55},
        "perplexity_noise": 0.085,
        "confidence_noise": 0.115,
        "difficulty_blend": 0.04,
    },
    "long_easy": {
        "request_count": 2500,
        "class_probs": {"easy": 0.70, "medium": 0.20, "hard": 0.10},
        "prompt_means": {"easy": 235, "medium": 190, "hard": 145},
        "prompt_sds":   {"easy": 42,  "medium": 36,  "hard": 30},
        "output_means": {"easy": 275, "medium": 225, "hard": 185},
        "output_sds":   {"easy": 55,  "medium": 50,  "hard": 45},
        "perplexity_noise": 0.080,
        "confidence_noise": 0.110,
        "difficulty_blend": 0.02,
    },
    "ambiguous_middle": {
        "request_count": 2500,
        "class_probs": {"easy": 0.20, "medium": 0.60, "hard": 0.20},
        "prompt_means": {"easy": 110, "medium": 125, "hard": 140},
        "prompt_sds":   {"easy": 28,  "medium": 30,  "hard": 32},
        "output_means": {"easy": 155, "medium": 180, "hard": 205},
        "output_sds":   {"easy": 40,  "medium": 44,  "hard": 48},
        "perplexity_noise": 0.140,
        "confidence_noise": 0.165,
        "difficulty_blend": 0.20,
    },
}

POLICIES = [
    {"name": "always_large",              "kind": "baseline", "thresholds": [None]},
    {"name": "always_small",              "kind": "baseline", "thresholds": [None]},
    {"name": "random_router",             "kind": "control",  "thresholds": [0.30, 0.45, 0.55, 0.65, 0.80, 0.90]},
    {"name": "length_based_router",       "kind": "router",   "thresholds": [0.20, 0.35, 0.50, 0.65, 0.80]},
    {"name": "perplexity_based_router",   "kind": "router",   "thresholds": [0.20, 0.35, 0.50, 0.65, 0.80]},
    {"name": "perplexity_length_router",  "kind": "router",   "thresholds": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65]},
    {"name": "confidence_based_router",   "kind": "router",   "thresholds": [0.30, 0.45, 0.60, 0.75]},
    {"name": "oracle_router",             "kind": "oracle",   "thresholds": [0.30, 0.40, 0.50, 0.60]},
]

POLICY_COLORS = {
    "always_large":              "#111111",
    "always_small":              "#7f7f7f",
    "random_router":             "#e377c2",
    "length_based_router":       "#ff7f0e",
    "perplexity_based_router":   "#1f77b4",
    "perplexity_length_router":  "#9467bd",
    "confidence_based_router":   "#2ca02c",
    "oracle_router":             "#d62728",
}

SUMMARY_PATH = "results/summary.csv"
BEST_PATH = "results/best_configs.csv"
DECISION_MAP_PATH = "results/decision_map.csv"
