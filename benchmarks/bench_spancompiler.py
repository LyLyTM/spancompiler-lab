"""Benchmarks for spancompiler-lab.  Run: python3 benchmarks/bench_spancompiler.py"""

import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spancompiler_lab.core import (  # noqa: E402
    Call, Program, exact_schedule, exact_sequence, gen_agent_loop,
    gen_branching, gen_chatbot, gen_shared_program, greedy_order, live_peak,
    mean, pareto_peak_prefill, random_order, run_no_cache, run_prefix_cache,
    run_span_cache, symbolic_bounds,
)

BIG = 10 ** 9


def avg(fn, seeds=range(12)):
    return mean(fn(random.Random(s)) for s in seeds)


def table1_patterns():
    print("== 1. Workload pattern: prefill tokens (mean of 12 seeds) ==")
    print(f"{'pattern':<10} {'ctx':>8} {'unique':>8} {'nocache':>8} "
          f"{'prefix-inf':>11} {'span-inf':>9} {'prefix-2k':>10} {'span-2k':>8}")
    gens = [("chatbot", lambda r: gen_chatbot(r, turns=16)),
            ("agent", lambda r: gen_agent_loop(r, steps=16)),
            ("shared", lambda r: gen_shared_program(r, n_calls=16))]
    for name, gen in gens:
        def stats(r, gen=gen):
            p = gen(r)
            o = greedy_order(p) if name == "shared" else tuple(range(len(p.calls)))
            return (p.total_ctx_tokens(), p.unique_span_tokens(),
                    run_no_cache(p, o).prefill,
                    run_prefix_cache(p, o, BIG).prefill,
                    run_span_cache(p, o, BIG).prefill,
                    run_prefix_cache(p, o, 2000).prefill,
                    run_span_cache(p, o, 2000, "belady").prefill)
        rows = [stats(random.Random(s)) for s in range(12)]
        m = [mean(c) for c in zip(*rows)]
        print(f"{name:<10} " + " ".join(f"{v:>{w}.0f}" for v, w in
              zip(m, [8, 8, 8, 11, 9, 10, 8])))


def table2_nonprefix():
    print("\n== 2. Non-prefix sharing fraction (shared program, 16 calls) ==")
    print(f"{'nonprefix':>9} {'prefix-inf':>11} {'span-inf':>9} "
          f"{'prefix-2k':>10} {'span-2k':>8} {'unique':>8}")
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        def stats(r, frac=frac):
            p = gen_shared_program(r, n_calls=16, nonprefix_share=frac)
            o = greedy_order(p)
            return (run_prefix_cache(p, o, BIG).prefill,
                    run_span_cache(p, o, BIG).prefill,
                    run_prefix_cache(p, o, 2000).prefill,
                    run_span_cache(p, o, 2000, "belady").prefill,
                    p.unique_span_tokens())
        rows = [stats(random.Random(s)) for s in range(12)]
        m = [mean(c) for c in zip(*rows)]
        print(f"{frac:>9.2f} " + " ".join(f"{v:>{w}.0f}" for v, w in
              zip(m, [11, 9, 10, 8, 8])))


def table3_capacity():
    print("\n== 3. Capacity sweep, fixed greedy order (shared, 12 calls) ==")
    print(f"{'cap':>6} {'prefix':>8} {'lru':>8} {'fifo':>8} {'largest':>8} "
          f"{'density':>8} {'belady':>8} {'exact':>8}")
    for cap in (1200, 1800, 2400, 3200, 4500, BIG):
        def stats(r, cap=cap):
            p = gen_shared_program(r, n_calls=12, n_shared=6, shared_len=500)
            o = greedy_order(p)
            return (run_prefix_cache(p, o, cap).prefill,
                    run_span_cache(p, o, cap, "lru").prefill,
                    run_span_cache(p, o, cap, "fifo").prefill,
                    run_span_cache(p, o, cap, "largest").prefill,
                    run_span_cache(p, o, cap, "density").prefill,
                    run_span_cache(p, o, cap, "belady").prefill,
                    exact_sequence(p, o, cap).prefill)
        rows = [stats(random.Random(s)) for s in range(10)]
        m = [mean(c) for c in zip(*rows)]
        label = "inf" if cap == BIG else str(cap)
        print(f"{label:>6} " + " ".join(f"{v:>8.0f}" for v in m))


def table4_scheduling():
    print("\n== 4. Scheduling independent calls (cap 1500, span cache) ==")
    print(f"{'width':>6} {'index':>8} {'greedy':>8} {'random':>8} "
          f"{'exact':>8} {'peak-idx':>9} {'peak-grd':>9} {'peak-ex':>8}")
    for width in (1, 2, 3, 5, 8):
        def stats(r, width=width):
            p = gen_shared_program(r, n_calls=8, n_shared=5, shared_len=300,
                                   private_len=150, width=width)
            idx = tuple(range(len(p.calls)))
            grd = greedy_order(p)
            rnd = mean(run_span_cache(p, random_order(p, random.Random(100 + k)),
                                      1500, "belady").prefill for k in range(8))
            ex = exact_schedule(p, 1500)
            return (run_span_cache(p, idx, 1500, "belady").prefill,
                    run_span_cache(p, grd, 1500, "belady").prefill,
                    rnd, ex.prefill,
                    run_span_cache(p, idx, 1500, "belady").peak,
                    run_span_cache(p, grd, 1500, "belady").peak,
                    ex.peak)
        rows = [stats(random.Random(s)) for s in range(10)]
        m = [mean(c) for c in zip(*rows)]
        print(f"{width:>6} " + " ".join(f"{v:>{w}.0f}" for v, w in
              zip(m, [8, 8, 8, 8, 9, 9, 8])))


def table5_pareto():
    print("\n== 5. Exact peak/prefill Pareto (chained calls, 2 of 8 shared spans) ==")
    fracs = [1.0, 1.15, 1.3, 1.5, 1.8, 2.2, 3.0]
    per_frac = {f: [] for f in fracs}
    cut_costs, gain_at_125, unreachable = [], [], 0
    for s in range(14):
        r = random.Random(s)
        lengths = {i: 500 for i in range(8)}
        calls, nid = [], 8
        for i in range(12):
            chosen = r.sample(range(8), 2)
            priv = nid; nid += 1
            lengths[priv] = 150
            calls.append(Call(ctx=(priv, *chosen),
                              deps=(i - 1,) if i > 0 else ()))
        p = Program(lengths, calls)
        max_ctx = p.max_ctx_tokens()
        caps = [int(f * max_ctx) for f in fracs]
        pts = pareto_peak_prefill(p, BIG, caps)
        for f, (_, cost) in zip(fracs, pts):
            if math.isfinite(cost):
                per_frac[f].append(cost / p.unique_span_tokens())
        finite = [(c, cost) for c, cost in pts if math.isfinite(cost)]
        if not finite:
            continue
        base_cost = finite[-1][1]
        peak_at_base = min(c for c, cost in finite if cost == base_cost)
        ok = [(c, cost) for c, cost in finite if c <= 0.73 * peak_at_base]
        if ok:
            cut_costs.append(min(cost for _, cost in ok) / base_cost)
        else:
            unreachable += 1
        within = [(c, cost) for c, cost in finite if cost <= 1.25 * base_cost]
        if within:
            gain_at_125.append(1 - min(c for c, _ in within) / peak_at_base)
    print("peak/max_ctx  mean prefill/unique  feasible/14")
    for f in fracs:
        v = per_frac[f]
        print(f"{f:>12.2f}  {mean(v) if v else float('nan'):>19.3f}  {len(v)}/14")
    print(f"cut peak 27% from latency-optimal peak: reachable in "
          f"{len(cut_costs)}/14 programs"
          + (f", prefill multiplier mean {mean(cut_costs):.3f}" if cut_costs else "")
          + f"; unreachable in {unreachable}/14 (peak already near max context)")
    if gain_at_125:
        print(f"peak cut within 1.25x prefill: mean {100 * mean(gain_at_125):.1f}%")


def table6_branching():
    print("\n== 6. Branching: symbolic bound vs JIT (branch_calls=4) ==")
    ratios, static_cost, jit_cost, bound_peak, live = [], [], [], [], []
    for s in range(14):
        union, a, b = gen_branching(random.Random(s))
        lo, hi = symbolic_bounds(union)
        bound_peak.append(hi)
        for branch in (a, b):
            order = greedy_order(branch)
            live.append(live_peak(branch, order))
            ratios.append(hi / live_peak(branch, order))
            jit_cost.append(exact_schedule(branch, 1600).prefill)
            static_cost.append(run_span_cache(branch, order, 1600, "lru").prefill)
    print(f"symbolic peak bound (union) mean {mean(bound_peak):.0f}; "
          f"actual live peak mean {mean(live):.0f}; bound/actual {mean(ratios):.2f}x")
    print(f"prefill cap1600: static order+LRU {mean(static_cost):.0f} vs "
          f"JIT exact schedule+evict {mean(jit_cost):.0f}")


def table7_granularity():
    print("\n== 7. Span splitting: calls use an unaligned 400-token window "
          "of a 1600-token doc ==")
    print(f"{'block':>6} {'prefill':>9} {'peak+meta':>10}  (meta 8 tok/block)")
    for block in (0, 400, 200, 100, 50, 25):
        def stats(r, block=block):
            lengths, calls = {}, []
            nblocks = 1600 // block if block else 0
            for bb in range(nblocks):
                lengths[bb] = block
            nid = nblocks
            for i in range(14):
                start = r.randrange(0, 1201)
                if block == 0:
                    lengths[nid] = 400
                    ctx = (nid,); nid += 1
                else:
                    lo = start // block
                    hi = (start + 399) // block
                    ctx = tuple(range(lo, hi + 1))
                priv = nid; nid += 1
                lengths[priv] = 150
                calls.append(Call(ctx=(priv, *ctx)))
            p = Program(lengths, calls)
            res = run_span_cache(p, tuple(range(len(calls))), BIG)
            return res.prefill, res.peak + 8 * nblocks
        rows = [stats(random.Random(s)) for s in range(12)]
        m = [mean(c) for c in zip(*rows)]
        label = "whole" if block == 0 else str(block)
        print(f"{label:>6} {m[0]:>9.0f} {m[1]:>10.0f}")


def table8_mismatch():
    print("\n== 8. Position-mismatch quality vs recompute threshold ==")
    print(f"{'thresh':>7} {'prefill':>9} {'quality_err':>12}")
    for thresh in (None, 0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35):
        def stats(r, thresh=thresh):
            p = gen_shared_program(r, n_calls=16)
            res = run_span_cache(p, greedy_order(p), BIG, mismatch_err=1.0,
                                 recompute_mismatch_above=thresh)
            return res.prefill, res.quality_err
        rows = [stats(random.Random(s)) for s in range(12)]
        m = [mean(c) for c in zip(*rows)]
        label = "never" if thresh is None else f"{thresh:.2f}"
        print(f"{label:>7} {m[0]:>9.0f} {m[1]:>12.0f}")


def table9_quad():
    print("\n== 9. Quadratic attention prefill cost (agent loop, cap 3000) ==")
    print(f"{'quad':>6} {'prefix':>10} {'span':>10} {'ratio':>7}")
    for quad in (0.0, 0.5, 1.0, 2.0, 4.0):
        def stats(r, quad=quad):
            p = gen_agent_loop(r, steps=16)
            o = tuple(range(len(p.calls)))
            return (run_prefix_cache(p, o, 3000, quad=quad).prefill,
                    run_span_cache(p, o, 3000, "belady", quad=quad).prefill)
        rows = [stats(random.Random(s)) for s in range(10)]
        pref, span = [mean(c) for c in zip(*rows)]
        print(f"{quad:>6.1f} {pref:>10.0f} {span:>10.0f} {pref / span:>7.2f}")


def table10_heavytail():
    print("\n== 10. Heavy-tail span lengths, eviction policies (cap 2000) ==")
    print(f"{'spread':>7} {'lru':>8} {'largest':>8} {'density':>8} "
          f"{'belady':>8} {'exact':>8}")
    for spread in (0.0, 0.5, 1.0, 1.5):
        def stats(r, spread=spread):
            lengths = {s: max(40, int(400 * math.exp(r.gauss(0, spread) - spread ** 2 / 2)))
                       for s in range(5)}
            calls, nid = [], 5
            for i in range(12):
                chosen = r.sample(range(5), r.randint(1, 4))
                priv = nid; nid += 1
                lengths[priv] = 150
                calls.append(Call(ctx=(priv, *chosen)))
            p = Program(lengths, calls)
            o = tuple(range(len(calls)))
            return (run_span_cache(p, o, 2000, "lru").prefill,
                    run_span_cache(p, o, 2000, "largest").prefill,
                    run_span_cache(p, o, 2000, "density").prefill,
                    run_span_cache(p, o, 2000, "belady").prefill,
                    exact_sequence(p, o, 2000).prefill)
        rows = [stats(random.Random(s)) for s in range(10)]
        m = [mean(c) for c in zip(*rows)]
        print(f"{spread:>7.1f} " + " ".join(f"{v:>8.0f}" for v in m))


def table11_agent_scale():
    print("\n== 11. Agent loop scaling (cap 3000) ==")
    print(f"{'steps':>6} {'ctx':>8} {'unique':>8} {'prefix':>8} {'span':>8}")
    for steps in (4, 8, 16, 32, 64):
        def stats(r, steps=steps):
            p = gen_agent_loop(r, steps=steps)
            o = tuple(range(len(p.calls)))
            return (p.total_ctx_tokens(), p.unique_span_tokens(),
                    run_prefix_cache(p, o, 3000).prefill,
                    run_span_cache(p, o, 3000, "belady").prefill)
        rows = [stats(random.Random(s)) for s in range(8)]
        m = [mean(c) for c in zip(*rows)]
        print(f"{steps:>6} " + " ".join(f"{v:>8.0f}" for v in m))


def table12_offload():
    print("\n== 12. Evict-to-CPU reload vs recompute (shared 16 calls, cap 1600) ==")
    print("recomputed tokens beyond unique, if instead reloaded at r x cost")
    recomp = avg(lambda r: run_span_cache(
        (p := gen_shared_program(r, n_calls=16)), greedy_order(p), 1600,
        "belady").prefill - p.unique_span_tokens())
    uniq = avg(lambda r: gen_shared_program(r, n_calls=16).unique_span_tokens())
    print(f"unique {uniq:.0f}, recomputed {recomp:.0f}")
    for ratio in (0.05, 0.1, 0.25, 0.5, 1.0):
        print(f"reload ratio {ratio:.2f}: effective prefill "
              f"{uniq + ratio * recomp:.0f} "
              f"({(uniq + ratio * recomp) / (uniq + recomp):.3f}x recompute)")


def table13_heuristic_gap():
    print("\n== 13. Heuristic regret vs exact joint optimum (40 random DAGs) ==")
    gaps_greedy, gaps_index = [], []
    for s in range(40):
        p = gen_shared_program(random.Random(1000 + s), n_calls=8, n_shared=5,
                               shared_len=400, private_len=150,
                               width=random.Random(s).choice([2, 3, 5]))
        exact = exact_schedule(p, 1100).prefill
        g = run_span_cache(p, greedy_order(p), 1100, "belady").prefill
        i = run_span_cache(p, tuple(range(8)), 1100, "lru").prefill
        gaps_greedy.append(g / exact - 1)
        gaps_index.append(i / exact - 1)
    for name, gaps in (("greedy+belady", gaps_greedy), ("index+lru", gaps_index)):
        gaps_sorted = sorted(gaps)
        print(f"{name:<14} mean regret {100 * mean(gaps):.1f}%  "
              f"p90 {100 * gaps_sorted[int(0.9 * len(gaps)) - 1]:.1f}%  "
              f"max {100 * max(gaps):.1f}%  optimal {sum(1 for g in gaps if g == 0)}/40")


def table14_inversion():
    print("\n== 14. Inversion vs the paper's headline numbers ==")
    # latency-optimal reorder gain: index order vs exact schedule, span cache
    ratios = []
    for s in range(30):
        p = gen_shared_program(random.Random(2000 + s), n_calls=8, n_shared=3,
                               width=3)
        base = run_span_cache(p, tuple(range(8)), 1100, "belady").prefill
        exact = exact_schedule(p, 1100).prefill
        ratios.append(exact / base)
    print(f"exact schedule / as-written order prefill: mean {mean(ratios):.3f} "
          f"(paper latency mode: 0.96x); <=0.96 in "
          f"{sum(1 for x in ratios if x <= 0.96)}/30 programs")
    # non-prefix share needed for span cache to beat prefix by >=27%
    for frac in (0.0, 0.1, 0.2, 0.3, 0.5):
        def stats(r, frac=frac):
            p = gen_shared_program(r, n_calls=16, nonprefix_share=frac)
            o = greedy_order(p)
            return (run_span_cache(p, o, BIG).prefill
                    / run_prefix_cache(p, o, BIG).prefill)
        print(f"nonprefix {frac:.1f}: span/prefix prefill {avg(stats):.3f}")


if __name__ == "__main__":
    t0 = time.time()
    for fn in (table1_patterns, table2_nonprefix, table3_capacity,
               table4_scheduling, table5_pareto, table6_branching,
               table7_granularity, table8_mismatch, table9_quad,
               table10_heavytail, table11_agent_scale, table12_offload,
               table13_heuristic_gap, table14_inversion):
        fn()
    print(f"\n(total {time.time() - t0:.1f}s)")
