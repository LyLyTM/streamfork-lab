import unittest
from fractions import Fraction as F

from streamfork.core import (
    ENCODE, MONITOR, FORK, RESPONDER, cost_per_update, speedup,
    speedup_limit, responder_call_reduction, break_even_k, cusum_dp,
    episode_metrics, episode_cost, best_threshold, attention_output,
    fork_vs_separate, contaminated_output, l1, union_encodes,
    cache_miss_reencodes, total_branch_cost,
)


class TestCosts(unittest.TestCase):
    def test_k1_shared_loses_by_fork_overhead(self):
        self.assertEqual(cost_per_update("shared", 1)
                         - cost_per_update("separate", 1), FORK)

    def test_break_even_k_is_two(self):
        self.assertEqual(break_even_k(), 2)
        self.assertLess(cost_per_update("shared", 2),
                        cost_per_update("separate", 2))

    def test_speedup_increases_to_amdahl_limit(self):
        vals = [speedup(k) for k in (2, 4, 8, 16, 32, 64)]
        self.assertEqual(vals, sorted(vals))
        self.assertLess(vals[-1], speedup_limit())
        self.assertEqual(speedup_limit(), F(196, 41))

    def test_speedup16_calibration(self):
        self.assertAlmostEqual(float(speedup(16)), 3.8431, places=4)

    def test_heavier_monitor_shrinks_limit(self):
        self.assertLess(speedup_limit(monitor=F(4)), speedup_limit())
        self.assertGreater(speedup_limit(encode=F(20)), speedup_limit())

    def test_alert_rate_erodes_speedup(self):
        self.assertGreater(speedup(16, alert_rate=F(1, 200)),
                           speedup(16, alert_rate=F(1, 2)))

    def test_responder_call_reduction(self):
        self.assertEqual(responder_call_reduction(F(1, 50)), F(49, 50))
        self.assertEqual(responder_call_reduction(F(1, 2)), F(1, 2))

    def test_generator_dominated_by_waiting(self):
        # At alert rate 1/50, shared serving is >18x cheaper than
        # calling the generator at every update (K=16).
        ratio = (cost_per_update("generator", 16)
                 / cost_per_update("shared", 16))
        self.assertGreater(ratio, 18)


class TestCusum(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        p, _, never = cusum_dp(F(1, 4), 60, 3)
        self.assertEqual(p + never, 1)

    def test_h1_alerts_almost_surely_on_noise(self):
        m = episode_metrics(F(1, 4), F(3, 4), 20, 60, 1)
        self.assertGreater(m["p_false"], F(99, 100))

    def test_higher_threshold_trades_false_for_delay(self):
        lo = episode_metrics(F(1, 4), F(3, 4), 20, 60, 2)
        hi = episode_metrics(F(1, 4), F(3, 4), 20, 60, 6)
        self.assertGreater(lo["p_false"], hi["p_false"])
        self.assertLess(lo["exp_delay_given_survive"],
                        hi["exp_delay_given_survive"])

    def test_best_threshold_default_is_three(self):
        _, h = best_threshold(F(1, 4), F(3, 4), 20, 60)
        self.assertEqual(h, 3)

    def test_census_best_threshold_never_one(self):
        for p in (F(1, 10), F(1, 5), F(1, 4), F(1, 3), F(2, 5)):
            for q in (F(3, 5), F(2, 3), F(3, 4), F(4, 5), F(9, 10)):
                _, h = best_threshold(p, q, 20, 60)
                self.assertGreaterEqual(h, 2)
                self.assertLess(episode_cost(p, q, 20, 60, h),
                                episode_cost(p, q, 20, 60, 1))

    def test_noisier_monitor_needs_higher_threshold(self):
        _, h_quiet = best_threshold(F(1, 10), F(3, 4), 20, 60)
        _, h_noisy = best_threshold(F(2, 5), F(3, 4), 20, 60)
        self.assertLess(h_quiet, h_noisy)

    def test_episode_tuning_shift_hurts(self):
        _, h_tuned = best_threshold(F(1, 10), F(3, 4), 20, 60)
        _, h_oracle = best_threshold(F(2, 5), F(3, 4), 20, 60)
        self.assertGreater(
            episode_cost(F(2, 5), F(3, 4), 20, 60, h_tuned),
            episode_cost(F(2, 5), F(3, 4), 20, 60, h_oracle))

    def test_delay_cost_lowers_threshold(self):
        _, h_cheap = best_threshold(F(1, 4), F(3, 4), 20, 60,
                                    delay_cost=F(0))
        _, h_dear = best_threshold(F(1, 4), F(3, 4), 20, 60,
                                   delay_cost=F(20))
        self.assertGreater(h_cheap, h_dear)


class TestFork(unittest.TestCase):
    def test_fork_equals_separate_exactly(self):
        fork, sep = fork_vs_separate([F(2), F(1)],
                                     [(F(1), F(0)), (F(0), F(1))],
                                     F(3), (F(1), F(1)))
        self.assertEqual(fork, sep)
        self.assertEqual(fork, (F(5, 6), F(2, 3)))

    def test_contamination_deviation_grows_with_leak_weight(self):
        sw, sv = [F(2), F(1)], [(F(1), F(0)), (F(0), F(1))]
        fork, _ = fork_vs_separate(sw, sv, F(3), (F(1), F(1)))
        devs = [l1(contaminated_output(sw, sv, F(3), (F(1), F(1)),
                                       w, (F(0), F(0))), fork)
                for w in (F(1, 4), F(1), F(3), F(9))]
        self.assertEqual(devs, sorted(devs))
        self.assertEqual(devs[2], F(1, 2))

    def test_attention_normalises(self):
        out = attention_output([F(1), F(1)], [(F(2), F(0)), (F(0), F(2))])
        self.assertEqual(out, (F(1), F(1)))


class TestCache(unittest.TestCase):
    def test_aligned_requests_share_everything(self):
        self.assertEqual(union_encodes([0] * 16, 60), 60)

    def test_stagger_erodes_sharing(self):
        self.assertEqual(union_encodes(list(range(16)), 60), 75)
        self.assertEqual(union_encodes([i * 5 for i in range(16)], 60), 135)

    def test_bounded_cache_reencodes_evicted_prefix(self):
        self.assertEqual(cache_miss_reencodes(20, 40), 20)
        self.assertEqual(cache_miss_reencodes(60, 40), 0)

    def test_branch_prefix_cost_quadratic(self):
        # Sum_{t=1..60} t = 1830; K=16, unit 1/64.
        self.assertEqual(total_branch_cost(60, 16, F(1, 64)),
                         F(16 * 1830, 64))


if __name__ == "__main__":
    unittest.main()
