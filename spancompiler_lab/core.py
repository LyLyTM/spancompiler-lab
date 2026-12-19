"""Toy model of position-independent KV-cache reuse and span compilation.

A program is a DAG of language-model calls.  Each call reads a context made
of *spans* (system prompt, retrieved documents, tool outputs, earlier model
outputs); every span has a token length.  Executing a call needs the KV of
every context span resident on device:

* **Prefix cache** (the conventional substrate): KV is reusable only for the
  longest token prefix shared with an earlier context, in the same order and
  at the same positions.  Modelled as an LRU radix tree over span sequences
  with a token capacity.
* **Position-independent cache**: a span's KV is reusable wherever the span
  appears in a later context.  Modelled as a token-capacity cache of whole
  spans with a pluggable eviction policy.

A "compiler" may reorder independent calls (any topological order), choose
evictions (including evict-and-recompute, i.e. rematerialisation), split
spans into smaller reusable blocks, and -- in the JIT setting -- decide after
seeing which branch a program took and how long its spans turned out to be.

Costs: prefill tokens (linear, or quadratic-in-position attention cost),
peak resident tokens, and a quality penalty when a reused span's neighbours
differ from the neighbours it was computed with (real substrates only
approximate position independence).

Exact oracles: DP over resident-set states for a fixed call sequence, and DP
over (done-set, resident-set) for joint scheduling + eviction on small DAGs.
Lower bounds: every distinct span must be prefilled at least once; peak is at
least the largest single context.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# Program model
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Call:
    """One LM call: context span ids in order, output span id, dependencies."""
    ctx: tuple[int, ...]
    out: int | None = None
    deps: tuple[int, ...] = ()


@dataclass
class Program:
    lengths: dict[int, int]          # span id -> token length
    calls: list[Call]

    def ctx_len(self, call: Call) -> int:
        return sum(self.lengths[s] for s in call.ctx)

    def unique_span_tokens(self) -> int:
        # spans produced as a call output are generated, never prefilled
        produced = {c.out for c in self.calls if c.out is not None}
        used = {s for c in self.calls for s in c.ctx} - produced
        return sum(self.lengths[s] for s in used)

    def total_ctx_tokens(self) -> int:
        return sum(self.ctx_len(c) for c in self.calls)

    def max_ctx_tokens(self) -> int:
        return max((self.ctx_len(c) for c in self.calls), default=0)


@dataclass
class Result:
    prefill: float = 0.0        # tokens prefilled (or attention cost units)
    peak: int = 0               # peak resident tokens
    reused: float = 0.0         # context tokens served from cache
    quality_err: float = 0.0    # accumulated neighbour-mismatch error
    order: tuple[int, ...] = ()


def topo_orders(prog: Program):
    """Yield every topological order (small DAGs only)."""
    n = len(prog.calls)
    deps = [set(c.deps) for c in prog.calls]
    done: list[int] = []
    used = [False] * n

    def rec():
        if len(done) == n:
            yield tuple(done)
            return
        for i in range(n):
            if not used[i] and deps[i] <= set(done):
                used[i] = True
                done.append(i)
                yield from rec()
                done.pop()
                used[i] = False

    yield from rec()


def greedy_order(prog: Program, key: str = "shared_first") -> tuple[int, ...]:
    """List-schedule ready calls by a priority rule."""
    n = len(prog.calls)
    deps = [set(c.deps) for c in prog.calls]
    # how many later calls use each span (static sharing score)
    uses: dict[int, int] = {}
    for c in prog.calls:
        for s in set(c.ctx):
            uses[s] = uses.get(s, 0) + 1
    done: list[int] = []
    resident: set[int] = set()
    while len(done) < n:
        ready = [i for i in range(n)
                 if i not in done and deps[i] <= set(done)]
        if key == "shared_first":
            # prefer calls whose context is already mostly resident, then
            # calls that introduce widely-shared spans early
            def score(i):
                c = prog.calls[i]
                hit = sum(prog.lengths[s] for s in c.ctx if s in resident)
                share = sum(uses.get(s, 0) for s in set(c.ctx))
                return (hit, share)
            pick = max(ready, key=score)
        elif key == "small_ctx":
            pick = min(ready, key=lambda i: prog.ctx_len(prog.calls[i]))
        elif key == "index":
            pick = min(ready)
        else:
            raise ValueError(key)
        done.append(pick)
        resident.update(prog.calls[pick].ctx)
        if prog.calls[pick].out is not None:
            resident.add(prog.calls[pick].out)
    return tuple(done)


def random_order(prog: Program, rng: random.Random) -> tuple[int, ...]:
    n = len(prog.calls)
    deps = [set(c.deps) for c in prog.calls]
    done: list[int] = []
    while len(done) < n:
        ready = [i for i in range(n)
                 if i not in done and deps[i] <= set(done)]
        done.append(rng.choice(ready))
    return tuple(done)


# --------------------------------------------------------------------------
# Span cache execution (fixed order, pluggable eviction)
# --------------------------------------------------------------------------

def _next_uses(prog: Program, order: tuple[int, ...]) -> list[dict[int, int]]:
    """next_use[t][span] = first step >= t whose context contains span."""
    out: list[dict[int, int]] = [dict() for _ in range(len(order) + 1)]
    nxt: dict[int, int] = {}
    for t in range(len(order) - 1, -1, -1):
        for s in prog.calls[order[t]].ctx:
            nxt[s] = t
        out[t] = dict(nxt)
    return out


def run_span_cache(prog: Program, order: tuple[int, ...], capacity: int,
                   policy: str = "lru", quad: float = 0.0,
                   mismatch_err: float = 0.0,
                   recompute_mismatch_above: float | None = None) -> Result:
    """Execute calls in `order` with a whole-span cache of `capacity` tokens.

    policy: 'lru' | 'belady' (farthest next use) | 'largest' | 'density'
    (evict lowest len / distance-to-next-use, GreedyDual-Size flavour) |
    'fifo'.  Spans in the current context are pinned during the call.
    quad: attention cost weight; prefill of a span starting at position p
    with length L costs L * (1 + quad * (p + L/2) / 1000).
    mismatch_err: quality error per reused token whose neighbour set differs
    from the neighbour set it was computed under, scaled by the differing
    fraction.  recompute_mismatch_above: compiler threshold -- recompute a
    resident span instead of reusing it when its mismatch fraction exceeds
    this value.
    """
    lengths = prog.lengths
    resident: dict[int, int] = {}        # span -> last-use step (for LRU)
    computed_under: dict[int, frozenset] = {}
    resident_tokens = 0
    res = Result(order=order)
    next_uses = _next_uses(prog, order)
    insert_step: dict[int, int] = {}

    def evict_to(limit_tokens, pinned, t):
        nonlocal resident_tokens
        while resident_tokens > limit_tokens:
            cands = [s for s in resident if s not in pinned]
            if not cands:
                break
            if policy == "lru":
                victim = min(cands, key=lambda s: resident[s])
            elif policy == "fifo":
                victim = min(cands, key=lambda s: insert_step[s])
            elif policy == "belady":
                nu = next_uses[t] if t < len(order) else {}
                victim = max(cands, key=lambda s: nu.get(s, 10 ** 9))
            elif policy == "largest":
                victim = max(cands, key=lambda s: lengths[s])
            elif policy == "density":
                nu = next_uses[t] if t < len(order) else {}
                victim = min(cands,
                             key=lambda s: lengths[s] / max(1, nu.get(s, 10 ** 9) - t))
            else:
                raise ValueError(policy)
            resident_tokens -= lengths[victim]
            del resident[victim]

    for t, ci in enumerate(order):
        call = prog.calls[ci]
        ctx_set = set(call.ctx)
        # pre-evict non-context spans so the call itself fits the capacity
        missing_tokens = sum(lengths[s] for s in ctx_set if s not in resident)
        evict_to(capacity - missing_tokens, ctx_set, t)
        # decide reuse vs (re)compute per span
        pos = 0
        for s in call.ctx:
            L = lengths[s]
            neighbours = frozenset(ctx_set - {s})
            if s in resident:
                prev = computed_under.get(s, neighbours)
                union = prev | neighbours
                mismatch = (len(prev ^ neighbours) / len(union)) if union else 0.0
                if (recompute_mismatch_above is not None
                        and mismatch > recompute_mismatch_above):
                    res.prefill += L * (1.0 + quad * (pos + L / 2) / 1000.0)
                    computed_under[s] = neighbours
                else:
                    res.reused += L
                    res.quality_err += mismatch_err * L * mismatch
            else:
                res.prefill += L * (1.0 + quad * (pos + L / 2) / 1000.0)
                resident[s] = t
                insert_step[s] = t
                resident_tokens += L
                computed_under[s] = neighbours
            resident[s] = t
            pos += L
        if call.out is not None and call.out not in resident:
            resident[call.out] = t
            insert_step[call.out] = t
            resident_tokens += lengths[call.out]
            computed_under[call.out] = frozenset(ctx_set)
        res.peak = max(res.peak, resident_tokens)
        pinned = ctx_set | ({call.out} if call.out is not None else set())
        evict_to(capacity, pinned, t + 1)
    return res


def run_no_cache(prog: Program, order: tuple[int, ...]) -> Result:
    res = Result(order=order)
    for ci in order:
        res.prefill += prog.ctx_len(prog.calls[ci])
        res.peak = max(res.peak, prog.ctx_len(prog.calls[ci]))
    return res


# --------------------------------------------------------------------------
# Prefix (radix) cache execution
# --------------------------------------------------------------------------

class _RadixNode:
    __slots__ = ("children", "last_use", "tokens")

    def __init__(self):
        self.children: dict[int, _RadixNode] = {}
        self.last_use = -1
        self.tokens = 0        # tokens of the span on the edge into this node


def run_prefix_cache(prog: Program, order: tuple[int, ...],
                     capacity: int, quad: float = 0.0) -> Result:
    """LRU radix tree over context span sequences; reuse = shared prefix."""
    root = _RadixNode()
    total_tokens = 0
    res = Result(order=order)
    step = 0

    def evict():
        nonlocal total_tokens
        while total_tokens > capacity:
            # find LRU leaf
            best = [None, None, None]  # parent, span, node

            def walk(node):
                for s, ch in node.children.items():
                    if not ch.children and ch.last_use < step:
                        if best[2] is None or ch.last_use < best[2].last_use:
                            best[0], best[1], best[2] = node, s, ch
                    else:
                        walk(ch)
            walk(root)
            if best[2] is None:
                break
            total_tokens -= best[2].tokens
            del best[0].children[best[1]]

    for ci in order:
        call = prog.calls[ci]
        node = root
        matched = 0
        for s in call.ctx:
            if s in node.children:
                node = node.children[s]
                node.last_use = step
                matched += prog.lengths[s]
            else:
                break
        ctx_tokens = prog.ctx_len(call)
        res.reused += matched
        missed = ctx_tokens - matched
        res.prefill += missed * (1.0 + quad * (matched + missed / 2) / 1000.0)
        # insert the full sequence including the generated output span
        seq = call.ctx + ((call.out,) if call.out is not None else ())
        node = root
        for s in seq:
            if s not in node.children:
                ch = _RadixNode()
                ch.tokens = prog.lengths[s]
                node.children[s] = ch
                total_tokens += prog.lengths[s]
            node = node.children[s]
            node.last_use = step
        res.peak = max(res.peak, total_tokens)
        evict()
        step += 1
    return res


# --------------------------------------------------------------------------
# Exact oracles (DP)
# --------------------------------------------------------------------------

def exact_sequence(prog: Program, order: tuple[int, ...],
                   capacity: int) -> Result:
    """Minimum prefill for a fixed order under a token capacity.

    DP over resident sets; a state dominates another if its resident set is
    a superset and its cost is no larger.  Exact for the toy sizes used.
    """
    lengths = prog.lengths
    next_uses = _next_uses(prog, order)
    # state: frozenset resident -> (cost, peak)
    states: dict[frozenset, tuple[float, int]] = {frozenset(): (0.0, 0)}
    for t, ci in enumerate(order):
        call = prog.calls[ci]
        need = frozenset(call.ctx)
        need_tokens = sum(lengths[s] for s in need)
        new_states: dict[frozenset, tuple[float, int]] = {}
        for resident, (cost, peak) in states.items():
            missing = need - resident
            add = sum(lengths[s] for s in missing)
            base = resident | need
            if call.out is not None:
                base = base | {call.out}
            # choose any subset of non-pinned spans to keep within capacity;
            # spans not kept are evicted before the call, so peak is the
            # tokens retained through it
            pinned = need | ({call.out} if call.out is not None else set())
            future = set(next_uses[t + 1]) if t + 1 < len(order) else set()
            optional = [s for s in base if s not in pinned and s in future]
            for r in range(len(optional) + 1):
                for keep in itertools.combinations(optional, r):
                    kept = pinned | set(keep)
                    if sum(lengths[s] for s in kept) > capacity and len(keep) > 0:
                        continue
                    if sum(lengths[s] for s in kept) > capacity:
                        kept = pinned  # context itself may exceed capacity
                    key = frozenset(kept)
                    val = (cost + add,
                           max(peak, sum(lengths[s] for s in kept)))
                    if key not in new_states or val[0] < new_states[key][0]:
                        new_states[key] = val
        # prune dominated states
        items = list(new_states.items())
        states = {}
        for i, (s1, v1) in enumerate(items):
            dominated = False
            for j, (s2, v2) in enumerate(items):
                if i != j and s1 <= s2 and v2[0] <= v1[0] and (s1 < s2 or v2[0] < v1[0]):
                    dominated = True
                    break
            if not dominated:
                states[s1] = v1
        if len(states) > 4000:   # safety valve; keep cheapest states
            states = dict(sorted(states.items(), key=lambda kv: kv[1][0])[:4000])
    best_cost, best_peak = min(states.values(), key=lambda v: v[0])
    return Result(prefill=best_cost, peak=best_peak, order=order)


def exact_schedule(prog: Program, capacity: int,
                   peak_cap: int | None = None) -> Result:
    """Joint exact optimum over topological order + evictions (small DAGs).

    Minimises prefill subject to resident <= capacity after each call and,
    if given, peak (including during a call) <= peak_cap.
    """
    lengths = prog.lengths
    n = len(prog.calls)
    deps = [set(c.deps) for c in prog.calls]
    # state: (done frozenset, resident frozenset) -> (cost, peak, order)
    states: dict[tuple, tuple[float, int, tuple]] = {
        (frozenset(), frozenset()): (0.0, 0, ())}
    for _ in range(n):
        new_states: dict[tuple, tuple[float, int, tuple]] = {}
        for (done, resident), (cost, peak, order) in states.items():
            for i in range(n):
                if i in done or not deps[i] <= done:
                    continue
                call = prog.calls[i]
                need = frozenset(call.ctx)
                add = sum(lengths[s] for s in need - resident)
                base = resident | need
                if call.out is not None:
                    base = base | {call.out}
                pinned = need | ({call.out} if call.out is not None else set())
                future = {s for j in range(n) if j not in done and j != i
                          for s in prog.calls[j].ctx}
                optional = [s for s in base if s not in pinned and s in future]
                for r in range(len(optional) + 1):
                    for keep in itertools.combinations(optional, r):
                        kept = pinned | set(keep)
                        kept_tokens = sum(lengths[s] for s in kept)
                        if kept_tokens > capacity and keep:
                            continue
                        new_peak = max(peak, kept_tokens)
                        if peak_cap is not None and new_peak > peak_cap:
                            continue
                        key = (done | {i}, frozenset(kept))
                        val = (cost + add, new_peak, order + (i,))
                        if key not in new_states or val[0] < new_states[key][0]:
                            new_states[key] = val
        # prune: same done-set, superset resident & lower cost dominates
        by_done: dict[frozenset, list] = {}
        for (done, resident), val in new_states.items():
            by_done.setdefault(done, []).append((resident, val))
        states = {}
        for done, lst in by_done.items():
            for i, (s1, v1) in enumerate(lst):
                if any(j != i and s1 <= s2 and v2[0] <= v1[0]
                       and (s1 < s2 or v2[0] < v1[0])
                       for j, (s2, v2) in enumerate(lst)):
                    continue
                states[(done, s1)] = v1
        if len(states) > 6000:
            states = dict(sorted(states.items(), key=lambda kv: kv[1][0])[:6000])
    if not states:
        return Result(prefill=math.inf, peak=peak_cap or 0)
    cost, peak, order = min(states.values(), key=lambda v: v[0])
    return Result(prefill=cost, peak=peak, order=order)


def pareto_peak_prefill(prog: Program, capacity: int,
                        peak_caps: list[int]) -> list[tuple[int, float]]:
    """Exact min prefill for each peak cap (inf where infeasible)."""
    out = []
    for cap in peak_caps:
        r = exact_schedule(prog, capacity, peak_cap=cap)
        out.append((cap, r.prefill))
    return out


# --------------------------------------------------------------------------
# Program generators
# --------------------------------------------------------------------------

def gen_shared_program(rng: random.Random, n_calls: int = 10,
                       n_shared: int = 4, shared_len: int = 400,
                       private_len: int = 200, width: int = 3,
                       nonprefix_share: float = 0.5,
                       out_len: int = 100) -> Program:
    """Calls share a pool of spans; a fraction of the sharing is non-prefix
    (shared spans appear after private spans, so a prefix cache misses)."""
    lengths: dict[int, int] = {}
    shared = list(range(n_shared))
    for s in shared:
        lengths[s] = shared_len
    next_id = n_shared
    calls: list[Call] = []
    for i in range(n_calls):
        k = rng.randint(1, n_shared)
        chosen = rng.sample(shared, k)
        private = next_id; next_id += 1
        lengths[private] = private_len
        if rng.random() < nonprefix_share:
            ctx = (private, *chosen)          # shared after private: no prefix hit
        else:
            ctx = (*chosen, private)
        out = next_id; next_id += 1
        lengths[out] = out_len
        deps = ()
        if width > 0 and i >= width and rng.random() < 0.7:
            deps = (i - width,)
        calls.append(Call(ctx=tuple(ctx), out=out, deps=deps))
    return Program(lengths=lengths, calls=calls)


def gen_agent_loop(rng: random.Random, steps: int = 16, doc_pool: int = 6,
                   docs_per_step: int = 2, sys_len: int = 300,
                   doc_len: int = 500, hist_growth: int = 120) -> Program:
    """Agent pattern: system span + rotating tool docs + growing history.

    History is one span per step appended at the end; docs rotate in the
    middle, so the shared prefix breaks at the first differing doc.
    """
    lengths: dict[int, int] = {0: sys_len}
    docs = list(range(1, doc_pool + 1))
    for d in docs:
        lengths[d] = doc_len
    next_id = doc_pool + 1
    calls: list[Call] = []
    history: list[int] = []
    for t in range(steps):
        chosen = rng.sample(docs, docs_per_step)
        ctx = (0, *chosen, *history)
        out = next_id; next_id += 1
        lengths[out] = hist_growth
        deps = (t - 1,) if t > 0 else ()
        calls.append(Call(ctx=tuple(ctx), out=out, deps=deps))
        history.append(out)
    return Program(lengths=lengths, calls=calls)


def gen_chatbot(rng: random.Random, turns: int = 16, sys_len: int = 300,
                turn_len: int = 120) -> Program:
    """Chatbot pattern: context is a strictly growing prefix."""
    lengths: dict[int, int] = {0: sys_len}
    calls: list[Call] = []
    history: list[int] = []
    next_id = 1
    for t in range(turns):
        user = next_id; next_id += 1
        lengths[user] = turn_len
        ctx = (0, *history, user)
        out = next_id; next_id += 1
        lengths[out] = turn_len
        deps = (t - 1,) if t > 0 else ()
        calls.append(Call(ctx=tuple(ctx), out=out, deps=deps))
        history.extend([user, out])
    return Program(lengths=lengths, calls=calls)


def gen_branching(rng: random.Random, n_shared: int = 3,
                  branch_calls: int = 4, shared_len: int = 400,
                  private_len: int = 250) -> tuple[Program, Program, Program]:
    """Return (static-union program, branch A, branch B).

    The union program contains both branches' calls (what a static symbolic
    bound must cover); a JIT compiler sees only the taken branch.
    """
    def build(branch: int, offset: int) -> Program:
        lengths = {s: shared_len for s in range(n_shared)}
        calls = []
        nid = offset
        for i in range(branch_calls):
            priv = nid; nid += 1
            lengths[priv] = private_len
            chosen = rng.sample(range(n_shared), rng.randint(1, n_shared))
            out = nid; nid += 1
            lengths[out] = 100
            deps = (i - 1,) if i > 0 else ()
            calls.append(Call(ctx=(priv, *chosen), out=out, deps=deps))
        return Program(lengths=lengths, calls=calls)

    a = build(0, 100)
    b = build(1, 200)
    lengths = dict(a.lengths)
    lengths.update(b.lengths)
    union_calls = list(a.calls) + [
        Call(ctx=c.ctx, out=c.out,
             deps=tuple(d + len(a.calls) for d in c.deps)) for c in b.calls]
    union = Program(lengths=lengths, calls=union_calls)
    return union, a, b


def split_spans(prog: Program, block: int) -> Program:
    """Split every span into blocks of at most `block` tokens.

    Finer blocks let a span cache reuse part of a span when contexts share
    only a sub-span -- here modelled by splitting shared spans identically,
    so partial overlap appears when callers reference prefix blocks.  The
    plain split keeps semantics identical; see benchmarks for partial use.
    """
    lengths: dict[int, int] = {}
    mapping: dict[int, list[int]] = {}
    nid = 0
    for s, L in prog.lengths.items():
        parts = []
        left = L
        while left > 0:
            take = min(block, left)
            lengths[nid] = take
            parts.append(nid)
            nid += 1
            left -= take
        mapping[s] = parts
    calls = []
    for c in prog.calls:
        ctx: list[int] = []
        for s in c.ctx:
            ctx.extend(mapping[s])
        out = mapping[c.out][-1] if c.out is not None else None
        calls.append(Call(ctx=tuple(ctx), out=out, deps=c.deps))
    return Program(lengths=lengths, calls=calls)


def symbolic_bounds(prog: Program) -> tuple[int, int]:
    """(prefill lower bound, peak upper bound) from symbolic reasoning.

    Prefill >= tokens of distinct spans used.  Peak <= tokens of all spans
    that are ever live simultaneously under the worst order = all distinct
    context spans (a sound but possibly loose bound); the tight live-set
    bound for a given order is `live_peak`.
    """
    return prog.unique_span_tokens(), prog.unique_span_tokens()


def live_peak(prog: Program, order: tuple[int, ...]) -> int:
    """Peak tokens of spans with a future use, under a given order.

    This is the tightest peak a compiler can promise while never
    rematerialising: keep exactly the live spans.
    """
    next_uses = _next_uses(prog, order)
    peak = 0
    resident: set[int] = set()
    for t, ci in enumerate(order):
        resident.update(prog.calls[ci].ctx)
        if prog.calls[ci].out is not None:
            resident.add(prog.calls[ci].out)
        peak = max(peak, sum(prog.lengths[s] for s in resident))
        future = set(next_uses[t + 1]) if t + 1 < len(order) else set()
        resident &= future | ({prog.calls[ci].out}
                              if prog.calls[ci].out is not None else set())
    return peak


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")
