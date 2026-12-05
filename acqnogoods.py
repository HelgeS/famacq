#!/usr/bin/env python3
"""AcqNogoods (Mechqrane, Bessiere, Elabbassi, IJCAI 2024; JAIR 85:11, 2026), our implementation.

Written from Algorithms 1 and 2 of the papers.  It needs no bias and no language: each
negative example gives one nogood, and the run converges when ``sol(L)`` holds only
solutions that the oracle has confirmed.  The papers leave the choice of the example open:
``--gen random`` draws it with a random order and random values, ``--gen first`` takes the
model of the SAT solver.  OneNogood splits the variables in a fresh random order
(``--order random``) or in the declared order (``--order declared``).  The LLM part
(LLMAcq) is not here.

The learner is ``acquire``: it gets the vocabulary and ``ask`` only.  The queries to the
final network (``to_T``) come from a replay after the run, by binary search (``L`` only grows).

``queries`` counts each query of the published algorithm.  ``queries_deduced`` leaves out
each query that the earlier answers determine (``famacq.AnswerLog``), the rule of FamAcq;
the trace is the same, since a deduced answer is the oracle's answer.

    uv run python3 acqnogoods.py run groups --scale 3 --order-seed 0 --out r.json
    uv run python3 acqnogoods.py run mixed --seed 7 --order-seed 0 --limit 20000 --out r.json
    uv run python3 acqnogoods.py check
"""
import argparse
import hashlib
import itertools
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import cpmpy as cp  # noqa: E402
from pysat.solvers import Cadical153  # noqa: E402

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FUZZ = ("mixed", "cross", "guarded")


class Limit(Exception):
    pass


def one_nogood(e, R, Y, ask_query, ask):
    """Algorithm 2: a minimal subset S of Y such that ``e[R + S]`` gets *no*."""
    if ask_query and not ask({v: e[v] for v in R}):
        return []
    if len(Y) == 1:
        return list(Y)
    h = (len(Y) + 1) // 2
    Y1, Y2 = Y[:h], Y[h:]
    S1 = one_nogood(e, R + Y1, Y2, True, ask)
    S2 = one_nogood(e, R + S1, Y1, bool(S1), ask)
    return S1 + S2


def acquire(domains, ask, seed, gen="random", on_main=lambda a: None, on_learn=lambda m: None,
            order="random"):
    """Algorithm 1 over ``domains`` (name -> list of values).  Returns L at convergence.

    ``order``: the variable order of OneNogood, a fresh random one for each negative
    example (``random``) or the declared order (``declared``).
    """
    split_order = order
    rnd = random.Random(seed)
    names = list(domains)
    lit, n = {}, 0
    solver = Cadical153()
    for v, dom in domains.items():
        for a in dom:
            n += 1
            lit[v, a] = n
        ls = [lit[v, a] for a in dom]
        solver.add_clause(ls)
        for x, y in itertools.combinations(ls, 2):
            solver.add_clause([-x, -y])
    L = []
    while solver.solve():
        if gen == "random":
            order = [(v, rnd.choice(domains[v])) for v in names]
            rnd.shuffle(order)
            keep = []
            for p in order:
                if solver.solve(assumptions=keep + [lit[p]]):
                    keep.append(lit[p])
            solver.solve(assumptions=keep)
        model = set(solver.get_model())
        e = {v: next(a for a in dom if lit[v, a] in model) for v, dom in domains.items()}
        answer = ask(e)
        on_main(answer)
        if answer:  # ``solutions``: kept apart from L
            solver.add_clause([-lit[v, e[v]] for v in names])
        else:
            order = list(names)
            if split_order == "random":
                rnd.shuffle(order)
            S = one_nogood(e, [], order, False, ask)
            nogood = {v: e[v] for v in S}
            L.append(nogood)
            solver.add_clause([-lit[p] for p in nogood.items()])
            on_learn(nogood)
    return L


def load_target(name, scale, seed):
    if name in FUZZ:
        import fuzz as Z
        Z.SHAPE = name
        xs, T = Z.target(seed)
        return list(xs), list(T)
    import pickle
    with open(ROOT / "targets" / f"{name}__{scale}.pkl", "rb") as fh:
        _, xs, T, _ = pickle.load(fh)
    return list(xs), list(T)


def make_oracle(xs, T):
    """``ASK(e[Y])`` with the rule of pycona's ``ConstraintOracle`` (``check`` compares them)."""
    from cpmpy.transformations.get_variables import get_variables
    var = {x.name: x for x in xs}
    scoped = [(frozenset(v.name for v in get_variables(c)), c) for c in T]

    def answer(e):
        for v, a in e.items():
            var[v]._value = bool(a) if var[v].is_bool() else a
        return all(bool(c.value()) for s, c in scoped if s <= e.keys())

    return answer


def equivalent(xs, T, nogoods):
    """sol(L) = sol(T).  L is implied by T (``sound`` tests it), so one direction is enough."""
    var = {x.name: x for x in xs}
    m = cp.Model([clause(var, g) for g in nogoods] + [~cp.all(T)])
    return not m.solve() and m.status().exitstatus.name == "UNSATISFIABLE"


def clause(var, g):
    return cp.any([(var[v] if a == 0 else ~var[v]) if var[v].is_bool() else var[v] != a
                   for v, a in g.items()])


def run(name, scale, seed, order_seed, gen, limit, timeout, order="random"):
    from famacq import AnswerLog
    xs, T = load_target(name, scale, seed)
    domains = {x.name: list(range(int(x.lb), int(x.ub) + 1)) for x in xs}
    oracle = make_oracle(xs, T)
    log, st = AnswerLog(), dict(q=0, d=0, main_yes=0, main_no=0, run=0)
    L, at, cut, t0 = [], [], {}, time.monotonic()

    def ask(e):
        if st["q"] >= limit:
            raise Limit("queries")
        if time.monotonic() - t0 > timeout:
            raise Limit("time")
        st["q"] += 1
        a = oracle(e)
        known = log.deduce(e)
        assert known is None or known == a
        if known is None:
            st["d"] += 1
            log.add(dict(e), a)
        return a

    def on_main(a):
        st["main_yes" if a else "main_no"] += 1
        st["run"] = st["run"] + 1 if a else 0
        for k in (10, 100):
            if st["run"] == k and k not in cut:
                cut[k] = (st["q"], st["d"], len(L))

    def on_learn(g):
        L.append(g)
        at.append((st["q"], st["d"]))

    try:
        acquire(domains, ask, order_seed, gen, on_main, on_learn, order)
        state = "converged"
    except Limit as ex:
        state = f"limit: {ex}"
    elapsed = time.monotonic() - t0
    # Evaluation only, after the run.
    var = {x.name: x for x in xs}
    sound = all(not cp.Model(T + [~cp.any([clause(var, g)])]).solve() for g in L[:400])
    final = equivalent(xs, T, L)
    to_T = None
    if final:
        lo, hi = 0, len(L)
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if equivalent(xs, T, L[:mid]) else (mid + 1, hi)
        to_T = at[lo - 1] if lo else (0, 0)
    return {"learner": "AcqNogoods", "gen": gen, "target": name, "scale": scale, "seed": seed,
            "order_seed": order_seed, "order": order, "variables": len(xs), "state": state, "queries": st["q"],
            "queries_deduced": st["d"], "main_yes": st["main_yes"], "main_no": st["main_no"],
            "nogoods": len(L), "max_arity": max(map(len, L), default=0), "equivalent": final,
            "sound": sound, "to_T": to_T,
            "cutoff": {k: {"queries": v[0], "queries_deduced": v[1],
                           "equivalent": equivalent(xs, T, L[:v[2]])} for k, v in cut.items()},
            "time": round(elapsed, 2), "limit": limit, "script_sha256": SCRIPT_SHA256}


def check():
    from pycona.answering_queries import ConstraintOracle
    # 1. OneNogood on hand examples.  The only rejection is x2=x3=1 of four variables.
    seen = []

    def ask(e):
        seen.append(tuple(sorted(e)))
        return not ("b" in e and "c" in e)

    assert sorted(one_nogood(dict.fromkeys("abcd", 1), [], list("abcd"), False, ask)) == ["b", "c"]
    # 2. The oracle against pycona, on random partial queries.
    n = 0
    for name in ("features", "packing-count", "nvalue", "pc-count"):
        xs, T = load_target(name, 3, 0)
        mine, theirs = make_oracle(xs, T), ConstraintOracle(list(T))
        rnd = random.Random(1)
        for _ in range(1500):
            Y = rnd.sample(xs, rnd.randint(1, len(xs)))
            e = {v.name: rnd.randint(int(v.lb), int(v.ub)) for v in Y}
            for v in xs:
                v._value = None
            a = mine(e)
            assert a == bool(theirs.answer_membership_query(Y)), (name, e)
            n += 1
    # 3. |yes| = |sol(T)|, and every converged run is equivalent and sound.
    for name in ("features", "groups", "packing-count", "pc-count"):
        xs, T = load_target(name, 3, 0)
        count = cp.Model(T).solveAll(solver="ortools")
        for s in range(3):
            r = run(name, 3, 0, s, "random", 10**6, 600)
            assert r["state"] == "converged" and r["equivalent"] and r["sound"], r
            assert r["main_yes"] == count, (name, r["main_yes"], count)
    # 4. The exclusions T_0 of prop:certcost: 3^m solutions.
    for m in (3, 4):
        x = cp.boolvar(shape=2 * m, name="z")
        T = [x[2 * i].implies(~x[2 * i + 1]) for i in range(m)]
        oracle, yes = make_oracle(list(x), T), []
        acquire({v.name: [0, 1] for v in x}, oracle, 0, on_main=lambda a: yes.append(a))
        assert sum(yes) == 3 ** m
    print(f"all checks pass ({n} oracle comparisons)")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("target")
    r.add_argument("--scale", type=int, default=3)
    r.add_argument("--seed", type=int, default=0, help="seed of a fuzz target")
    r.add_argument("--order-seed", type=int, default=0, help="seed of the learner")
    r.add_argument("--gen", choices=("random", "first"), default="random")
    r.add_argument("--order", choices=("random", "declared"), default="random",
                   help="variable order of OneNogood")
    r.add_argument("--limit", type=int, default=100_000, help="query limit")
    r.add_argument("--timeout", type=float, default=7200, help="time limit in s")
    r.add_argument("--out")
    sub.add_parser("check")
    a = p.parse_args()
    if a.cmd == "check":
        return check()
    res = run(a.target, a.scale, a.seed, a.order_seed, a.gen, a.limit, a.timeout, a.order)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "script_sha256"})


if __name__ == "__main__":
    main()
