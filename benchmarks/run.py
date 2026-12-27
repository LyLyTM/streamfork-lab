"""Ten exact tables for streamfork-lab. Run: python3 -m benchmarks.run"""

from fractions import Fraction as F

from streamfork.core import (
    cost_per_update, speedup, speedup_limit, break_even_k,
    responder_call_reduction, episode_metrics, episode_cost,
    best_threshold, fork_vs_separate, contaminated_output, l1,
    union_encodes, cache_miss_reencodes, total_branch_cost,
)


def show(title, rows):
    print(f"\n== {title} ==")
    for r in rows:
        print("  " + "  ".join(str(x) for x in r))


def main():
    show("1. Cost per update by concurrency K (alert rate 1/50)",
         [("K", "generator", "separate", "shared", "speedup")] +
         [(k, float(cost_per_update("generator", k)),
           float(cost_per_update("separate", k)),
           float(cost_per_update("shared", k)),
           round(float(speedup(k)), 4)) for k in (1, 2, 4, 8, 16, 32, 64)])

    show("2. Amdahl limit of shared encode",
         [("E", "M", "F", "speedup@16", "limit", "break-even K")] +
         [(e, m, str(f), round(float(speedup(16, encode=F(e), monitor=F(m), fork=f)), 4),
           round(float(speedup_limit(encode=F(e), monitor=F(m), fork=f)), 4),
           break_even_k(F(e), F(m), f))
          for e, m, f in [(8, 1, F(1, 4)), (2, 1, F(1, 4)), (8, 4, F(1, 4)),
                          (8, 1, F(2)), (20, 1, F(1, 4))]])

    show("3. Alert rarity: responder dominance (K=16)",
         [("alert_rate", "calls avoided", "shared", "gen/shared", "speedup")] +
         [(str(a), float(responder_call_reduction(a)),
           float(cost_per_update("shared", 16, alert_rate=a)),
           round(float(cost_per_update("generator", 16)
                       / cost_per_update("shared", 16, alert_rate=a)), 3),
           round(float(speedup(16, alert_rate=a)), 4))
          for a in (F(1, 200), F(1, 50), F(1, 10), F(1, 4), F(1, 2))])

    show("4. CUSUM threshold sweep (p=1/4 noise, q=3/4 signal, tau=20, H=60)",
         [("h", "P(false)", "P(detect|surv)", "E[delay|surv]", "cost")] +
         [(h, round(float(m["p_false"]), 4),
           round(float(m["p_detect_given_survive"]), 6),
           round(float(m["exp_delay_given_survive"]), 4),
           round(float(episode_cost(F(1, 4), F(3, 4), 20, 60, h)), 4))
          for h in range(1, 9)
          for m in [episode_metrics(F(1, 4), F(3, 4), 20, 60, h)]])

    rows = [("p\\q", "3/5", "2/3", "3/4", "4/5", "9/10")]
    for p in (F(1, 10), F(1, 5), F(1, 4), F(1, 3), F(2, 5)):
        rows.append((str(p),) + tuple(
            best_threshold(p, q, 20, 60)[1]
            for q in (F(3, 5), F(2, 3), F(3, 4), F(4, 5), F(9, 10))))
    show("5. Census 25 cells: optimal CUSUM threshold h*(p, q)", rows)

    show("6. Episode tuning under distribution shift (deploy p=2/5)",
         [("tuned on p", "h", "P(false) deployed", "cost deployed")] +
         [(str(pt), h,
           round(float(episode_metrics(F(2, 5), F(3, 4), 20, 60, h)["p_false"]), 4),
           round(float(episode_cost(F(2, 5), F(3, 4), 20, 60, h)), 4))
          for pt in (F(1, 10), F(1, 5), F(1, 4), F(2, 5))
          for _, h in [best_threshold(pt, F(3, 4), 20, 60)]])

    show("7. Optimal h vs delay / false-alert prices",
         [("delay_cost", "h*")] +
         [(str(dc), best_threshold(F(1, 4), F(3, 4), 20, 60, delay_cost=dc)[1])
          for dc in (F(0), F(1, 2), F(2), F(8), F(20))] +
         [("false_cost", "h*")] +
         [(str(fc), best_threshold(F(1, 4), F(3, 4), 20, 60, false_cost=fc)[1])
          for fc in (F(0), F(10), F(30), F(100), F(300))])

    sw, sv = [F(2), F(1)], [(F(1), F(0)), (F(0), F(1))]
    fork, sep = fork_vs_separate(sw, sv, F(3), (F(1), F(1)))
    show("8. Fork exactness vs contaminated shared branch",
         [("fork", fork), ("separate", sep), ("leak weight", "L1 deviation")] +
         [(str(w), float(l1(contaminated_output(sw, sv, F(3), (F(1), F(1)),
                                                w, (F(0), F(0))), fork)))
          for w in (F(1, 4), F(1), F(3), F(9))])

    show("9. Staggered requests: union encodes (length 60 each)",
         [("starts", "K", "union", "separate", "sharing ratio")] +
         [(label, len(s), union_encodes(s, 60), 60 * len(s),
           round(60 * len(s) / union_encodes(s, 60), 3))
          for label, s in [("all at 0", [0] * 16),
                           ("stagger 1", list(range(16))),
                           ("stagger 5", [i * 5 for i in range(16)]),
                           ("stagger 10, K=4", [0, 10, 20, 30])]])

    show("10. Bounded cache + branch prefix cost",
         [("capacity", "re-encodes at lag 0/10/20/40/80")] +
         [(cap, [cache_miss_reencodes(cap, lag)
                 for lag in (0, 10, 20, 40, 80)])
          for cap in (10, 20, 30, 60)] +
         [("branch total H=60 K=16 unit=1/64",
           float(total_branch_cost(60, 16, F(1, 64)))),
          ("encode saving same span", float(15 * 8 * 60))])


if __name__ == "__main__":
    main()
