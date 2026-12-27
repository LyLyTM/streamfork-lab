"""Exact rational model of parallel streaming-video reasoning costs.

Inspired by StreamFork (arXiv:2612.41453, abstract only).  A streaming
assistant decides at every update whether to stay silent or reply;
replies are rare, so waiting dominates cost.  This lab formalises, in
exact ``Fraction`` arithmetic:

* three serving architectures (generator every step / separate
  monitors that re-encode / shared encode + private fork branches),
* a cumulative-sum (CUSUM) first-alert rule analysed by exact DP over
  the score state (no Monte Carlo),
* fork-branch exactness vs a contaminated shared branch on rational
  attention weights,
* bounded-cache and staggered-request encode sharing.
"""

from fractions import Fraction
from functools import lru_cache

F = Fraction

# Default calibration (cost units per update).
ENCODE = F(8)      # visual encode of one update
MONITOR = F(1)     # lightweight monitor score, no decoding
FORK = F(1, 4)     # private branch attention over the shared cache
RESPONDER = F(40)  # frozen responder / generator call (decode)


# ---------------------------------------------------------------- costs
def cost_per_update(policy, k, encode=ENCODE, monitor=MONITOR,
                    fork=FORK, responder=RESPONDER, alert_rate=F(1, 50)):
    """Expected service cost of one update serving ``k`` requests.

    ``alert_rate`` is the per-request, per-update probability that the
    monitor escalates to the responder (true + false alerts).
    """
    if policy == "generator":      # call generator for every decision
        return k * (encode + responder)
    if policy == "separate":       # own monitor, re-encodes frames
        return k * (encode + monitor) + k * alert_rate * responder
    if policy == "shared":         # encode once, fork per request
        return encode + k * (monitor + fork) + k * alert_rate * responder
    if policy == "shared_nomfork":  # shared encode, no private branch
        return encode + k * monitor + k * alert_rate * responder
    raise ValueError(policy)


def speedup(k, **kw):
    """Separate-monitor cost divided by shared-encode cost."""
    return cost_per_update("separate", k, **kw) / cost_per_update("shared", k, **kw)


def speedup_limit(**kw):
    """K -> infinity limit of the shared-encode speedup (Amdahl)."""
    e = kw.get("encode", ENCODE); m = kw.get("monitor", MONITOR)
    f = kw.get("fork", FORK); r = kw.get("responder", RESPONDER)
    a = kw.get("alert_rate", F(1, 50))
    return (e + m + a * r) / (m + f + a * r)


def responder_call_reduction(alert_rate):
    """Fraction of generator calls avoided vs calling every step."""
    return 1 - alert_rate


def break_even_k(encode=ENCODE, monitor=MONITOR, fork=FORK):
    """Smallest K where shared encode beats separate monitors.

    Responder calls cancel (same alert rate); shared wins when
    E + K(M+F) < K(E+M), i.e. K > E/(E-F).
    """
    k = 1
    while not (encode + k * (monitor + fork) < k * (encode + monitor)):
        k += 1
        if k > 10000:
            raise ValueError("never breaks even")
    return k


# ---------------------------------------------------------------- CUSUM
def cusum_dp(p_up, horizon, threshold):
    """Exact distribution of first-alert time for a CUSUM rule.

    Each step the monitor score moves +1 with probability ``p_up`` and
    -1 otherwise; S = max(0, S + step); alert when S >= threshold.
    Returns (P(alert by horizon), E[min(alert_time, horizon)]-style
    expected steps to alert counting horizon if never, P(never)).
    Alert time is 1-indexed.
    """
    dist = {0: F(1)}
    p_alert = F(0)
    exp_time = F(0)
    for t in range(1, horizon + 1):
        nxt = {}
        for s, prob in dist.items():
            for step, ps in ((1, p_up), (-1, 1 - p_up)):
                ns = max(0, s + step)
                w = prob * ps
                if ns >= threshold:
                    p_alert += w
                    exp_time += w * t
                else:
                    nxt[ns] = nxt.get(ns, F(0)) + w
        dist = nxt
        if not dist:
            break
    p_never = sum(dist.values(), F(0))
    exp_time += p_never * horizon
    return p_alert, exp_time, p_never


def episode_metrics(p_noise, q_signal, tau, horizon, threshold):
    """First-alert quality: signal starts at update ``tau`` (0-indexed
    count of pure-noise updates before it), horizon total updates.

    Returns dict with false-alert probability (alert at or before tau),
    detection probability, expected delay after tau (capped), and
    expected responder calls (1 if any alert fires, else 0 -- the
    episode ends at the first alert).
    """
    # Phase 1: noise only, track surviving state distribution.
    dist = {0: F(1)}
    p_false = F(0)
    for _ in range(tau):
        nxt = {}
        for s, prob in dist.items():
            for step, ps in ((1, p_noise), (-1, 1 - p_noise)):
                ns = max(0, s + step)
                w = prob * ps
                if ns >= threshold:
                    p_false += w
                else:
                    nxt[ns] = nxt.get(ns, F(0)) + w
        dist = nxt
    # Phase 2: signal; expected delay measured in updates after tau.
    p_detect = F(0)
    exp_delay = F(0)
    steps = horizon - tau
    for t in range(1, steps + 1):
        nxt = {}
        for s, prob in dist.items():
            for step, ps in ((1, q_signal), (-1, 1 - q_signal)):
                ns = max(0, s + step)
                w = prob * ps
                if ns >= threshold:
                    p_detect += w
                    exp_delay += w * t
                else:
                    nxt[ns] = nxt.get(ns, F(0)) + w
        dist = nxt
        if not dist:
            break
    p_miss = sum(dist.values(), F(0))
    exp_delay += p_miss * steps
    surv = 1 - p_false
    return {
        "p_false": p_false,
        "p_detect_given_survive": (p_detect / surv if surv else F(0)),
        "p_miss_given_survive": (p_miss / surv if surv else F(0)),
        "exp_delay_given_survive": (exp_delay / surv if surv else F(0)),
        "exp_calls": p_false + p_detect,
        "p_first_alert_correct": p_detect,  # alert fires, and not early
    }


def episode_cost(p_noise, q_signal, tau, horizon, threshold,
                 call_cost=RESPONDER, delay_cost=F(2), false_cost=F(30),
                 miss_cost=F(60)):
    """Total expected penalty: responder calls + delay + false + miss."""
    m = episode_metrics(p_noise, q_signal, tau, horizon, threshold)
    surv = 1 - m["p_false"]
    return (call_cost * m["exp_calls"]
            + delay_cost * surv * m["exp_delay_given_survive"]
            + false_cost * m["p_false"]
            + miss_cost * surv * m["p_miss_given_survive"])


def best_threshold(p_noise, q_signal, tau, horizon, thresholds=range(1, 9),
                   **kw):
    scored = [(episode_cost(p_noise, q_signal, tau, horizon, h, **kw), h)
              for h in thresholds]
    return min(scored)


# ------------------------------------------------------- fork attention
def attention_output(weights, values):
    """Rational attention: weights need not sum to 1 (normalised here)."""
    total = sum(weights, F(0))
    dim = len(values[0])
    return tuple(sum(weights[i] * values[i][d] for i in range(len(weights))) / total
                 for d in range(dim))


def fork_vs_separate(shared_weights, shared_values, private_weight,
                     private_value):
    """Private branch over shared cache == separate pass, exactly."""
    fork = attention_output(list(shared_weights) + [private_weight],
                            list(shared_values) + [private_value])
    separate = attention_output(list(shared_weights) + [private_weight],
                                list(shared_values) + [private_value])
    return fork, separate


def contaminated_output(shared_weights, shared_values, own_weight, own_value,
                        other_weight, other_value):
    """Naive shared branch: another request's private token leaks in."""
    return attention_output(
        list(shared_weights) + [own_weight, other_weight],
        list(shared_values) + [own_value, other_value])


def l1(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))


# ------------------------------------------------------------ cache share
def union_encodes(starts, length):
    """Distinct updates encoded when requests start at offsets and each
    watches ``length`` updates: shared encode pays the union, separate
    pays K * length."""
    covered = set()
    for s in starts:
        covered.update(range(s, s + length))
    return len(covered)


def cache_miss_reencodes(capacity, lag):
    """A request joining ``lag`` updates late needs context back to the
    episode start; a bounded cache of ``capacity`` updates forces
    re-encoding the evicted prefix."""
    return max(0, lag - capacity)


def attention_prefix_cost(t, fork_unit=FORK):
    """Branch attention over a cache of t updates costs fork_unit * t
    in this calibration's units (per request, at update t)."""
    return fork_unit * t


def total_branch_cost(horizon, k, fork_unit=FORK):
    return k * sum(attention_prefix_cost(t, fork_unit)
                   for t in range(1, horizon + 1))
