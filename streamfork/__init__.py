"""streamfork-lab: exact model of parallel streaming video reasoning."""

from .core import (
    ENCODE, MONITOR, FORK, RESPONDER,
    cost_per_update, speedup, speedup_limit, responder_call_reduction,
    break_even_k, cusum_dp, episode_metrics, episode_cost, best_threshold,
    attention_output, fork_vs_separate, contaminated_output, l1,
    union_encodes, cache_miss_reencodes, total_branch_cost,
)

__version__ = "0.1.0"
