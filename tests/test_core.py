import math
import random
import unittest

from spancompiler_lab.core import (
    Call, Program, exact_schedule, exact_sequence, gen_agent_loop,
    gen_branching, gen_chatbot, gen_shared_program, greedy_order,
    live_peak, pareto_peak_prefill, random_order, run_no_cache,
    run_prefix_cache, run_span_cache, split_spans, symbolic_bounds,
    topo_orders,
)

BIG = 10 ** 9


class TestBasics(unittest.TestCase):
    def test_no_cache_prefills_everything(self):
        prog = gen_shared_program(random.Random(0), n_calls=6)
        order = greedy_order(prog)
        self.assertEqual(run_no_cache(prog, order).prefill,
                         prog.total_ctx_tokens())

    def test_span_cache_unbounded_hits_unique_bound(self):
        prog = gen_shared_program(random.Random(0), n_calls=8)
        order = greedy_order(prog)
        r = run_span_cache(prog, order, BIG, "lru")
        self.assertEqual(r.prefill, prog.unique_span_tokens())
        self.assertEqual(r.prefill + r.reused, prog.total_ctx_tokens())

    def test_prefix_cache_chatbot_is_optimal(self):
        prog = gen_chatbot(random.Random(0), turns=10)
        order = tuple(range(len(prog.calls)))
        r = run_prefix_cache(prog, order, BIG)
        self.assertEqual(r.prefill, prog.unique_span_tokens())

    def test_prefix_cache_misses_nonprefix_sharing(self):
        # shared span after a private span: prefix cache cannot reuse it
        lengths = {0: 400, 1: 100, 2: 100}
        prog = Program(lengths, [Call(ctx=(1, 0)), Call(ctx=(2, 0))])
        order = (0, 1)
        self.assertEqual(run_prefix_cache(prog, order, BIG).prefill, 1000)
        self.assertEqual(run_span_cache(prog, order, BIG).prefill, 600)

    def test_prefix_cache_reuses_shared_prefix(self):
        lengths = {0: 400, 1: 100, 2: 100}
        prog = Program(lengths, [Call(ctx=(0, 1)), Call(ctx=(0, 2))])
        self.assertEqual(run_prefix_cache(prog, (0, 1), BIG).prefill, 600)

    def test_capacity_never_exceeded_after_call(self):
        prog = gen_shared_program(random.Random(3), n_calls=10)
        order = greedy_order(prog)
        for policy in ("lru", "belady", "largest", "density", "fifo"):
            r = run_span_cache(prog, order, 1200, policy)
            self.assertGreaterEqual(r.prefill, prog.unique_span_tokens())
            self.assertLessEqual(r.prefill, prog.total_ctx_tokens())


class TestExactOracles(unittest.TestCase):
    def test_exact_sequence_beats_or_matches_policies(self):
        prog = gen_shared_program(random.Random(4), n_calls=8, n_shared=3)
        order = greedy_order(prog)
        exact = exact_sequence(prog, order, 1500).prefill
        for policy in ("lru", "belady", "largest", "density", "fifo"):
            self.assertLessEqual(
                exact, run_span_cache(prog, order, 1500, policy).prefill)

    def test_exact_sequence_unbounded_is_unique_bound(self):
        prog = gen_shared_program(random.Random(4), n_calls=7, n_shared=3)
        order = greedy_order(prog)
        self.assertEqual(exact_sequence(prog, order, BIG).prefill,
                         prog.unique_span_tokens())

    def test_exact_schedule_beats_greedy_and_random(self):
        prog = gen_shared_program(random.Random(5), n_calls=7, n_shared=3)
        exact = exact_schedule(prog, 1500).prefill
        greedy = run_span_cache(prog, greedy_order(prog), 1500, "belady").prefill
        self.assertLessEqual(exact, greedy)
        rng = random.Random(9)
        for _ in range(10):
            r = run_span_cache(prog, random_order(prog, rng), 1500, "belady")
            self.assertLessEqual(exact, r.prefill)

    def test_exact_schedule_order_is_topological(self):
        prog = gen_shared_program(random.Random(5), n_calls=7, n_shared=3)
        order = exact_schedule(prog, 1500).order
        pos = {c: i for i, c in enumerate(order)}
        for i, call in enumerate(prog.calls):
            for d in call.deps:
                self.assertLess(pos[d], pos[i])

    def test_topo_orders_respect_deps(self):
        prog = gen_shared_program(random.Random(6), n_calls=6, width=2)
        orders = list(topo_orders(prog))
        self.assertTrue(orders)
        for order in orders:
            pos = {c: i for i, c in enumerate(order)}
            for i, call in enumerate(prog.calls):
                for d in call.deps:
                    self.assertLess(pos[d], pos[i])

    def test_pareto_monotone_and_infeasible_below_max_ctx(self):
        prog = gen_shared_program(random.Random(7), n_calls=7, n_shared=3)
        caps = [400, 900, 1400, 2200, 4000]
        pts = pareto_peak_prefill(prog, BIG, caps)
        costs = [c for _, c in pts]
        finite = [c for c in costs if math.isfinite(c)]
        self.assertEqual(finite, sorted(finite, reverse=True))
        if prog.max_ctx_tokens() > 400:
            self.assertTrue(math.isinf(costs[0]))


class TestGeneratorsAndBounds(unittest.TestCase):
    def test_agent_loop_prefix_breaks(self):
        prog = gen_agent_loop(random.Random(1), steps=12)
        order = tuple(range(len(prog.calls)))
        span = run_span_cache(prog, order, BIG).prefill
        prefix = run_prefix_cache(prog, order, BIG).prefill
        self.assertEqual(span, prog.unique_span_tokens())
        self.assertGreater(prefix, span)

    def test_symbolic_bounds_sound(self):
        prog = gen_shared_program(random.Random(8), n_calls=8)
        lo, hi = symbolic_bounds(prog)
        r = run_span_cache(prog, greedy_order(prog), BIG)
        self.assertLessEqual(lo, r.prefill)
        self.assertLessEqual(r.peak, hi + sum(
            prog.lengths[c.out] for c in prog.calls if c.out is not None))

    def test_live_peak_at_least_max_ctx(self):
        prog = gen_shared_program(random.Random(8), n_calls=8)
        self.assertGreaterEqual(live_peak(prog, greedy_order(prog)),
                                prog.max_ctx_tokens())

    def test_branching_union_covers_branches(self):
        union, a, b = gen_branching(random.Random(2))
        self.assertEqual(len(union.calls), len(a.calls) + len(b.calls))
        self.assertGreaterEqual(union.unique_span_tokens(),
                                a.unique_span_tokens())

    def test_split_spans_preserves_tokens(self):
        prog = gen_shared_program(random.Random(3), n_calls=6)
        split = split_spans(prog, 100)
        self.assertEqual(split.total_ctx_tokens(), prog.total_ctx_tokens())
        order = greedy_order(split)
        r = run_span_cache(split, order, BIG)
        self.assertEqual(r.prefill, split.unique_span_tokens())


class TestQualityAndQuad(unittest.TestCase):
    def test_mismatch_error_only_on_reuse_with_new_neighbours(self):
        lengths = {0: 400, 1: 100, 2: 100}
        prog = Program(lengths, [Call(ctx=(1, 0)), Call(ctx=(2, 0))])
        r = run_span_cache(prog, (0, 1), BIG, mismatch_err=1.0)
        self.assertGreater(r.quality_err, 0)
        same = Program(lengths, [Call(ctx=(1, 0)), Call(ctx=(1, 0))])
        r2 = run_span_cache(same, (0, 1), BIG, mismatch_err=1.0)
        self.assertEqual(r2.quality_err, 0)

    def test_recompute_threshold_trades_prefill_for_quality(self):
        lengths = {0: 400, 1: 100, 2: 100}
        prog = Program(lengths, [Call(ctx=(1, 0)), Call(ctx=(2, 0))])
        reuse = run_span_cache(prog, (0, 1), BIG, mismatch_err=1.0)
        recomp = run_span_cache(prog, (0, 1), BIG, mismatch_err=1.0,
                                recompute_mismatch_above=0.0)
        self.assertGreater(recomp.prefill, reuse.prefill)
        self.assertLess(recomp.quality_err, reuse.quality_err)

    def test_quad_cost_penalises_late_spans(self):
        lengths = {0: 400, 1: 400}
        prog = Program(lengths, [Call(ctx=(0, 1))])
        linear = run_span_cache(prog, (0,), BIG, quad=0.0).prefill
        quad = run_span_cache(prog, (0,), BIG, quad=1.0).prefill
        self.assertGreater(quad, linear)


if __name__ == "__main__":
    unittest.main()
