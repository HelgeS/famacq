#!/usr/bin/env python3
"""The fuzz of Paper B (sec:fuzz): random targets with aggregates on nested scopes.

The targets put aggregate constraints on a scope and on a strict sub-scope of it
(``sum(S') <= k'`` inside ``sum(S) >= k``, ``NValue`` over nested integer scopes), in three
shapes: ``mixed`` (Boolean sums, integer NValue bounds and indicator sums), ``cross`` (one
indicator, ``sum_S >= k`` and ``sum_S' <= 1``) and ``guarded`` (integer families with a
Boolean guard).  The seed fixes the target.  Each target runs with two arms of
``famacq.py``, both with ``check=True`` (evaluation only, no counted query):

  default  the default stop
  sweep    the stop-time sweep (app:sweep)

    uv run python3 scripts/fuzz.py --shape mixed --seeds 0-49 --jobs 4 --out mixed_0-49.json

The guard closure of ``famacq.py`` (on by default) adds no item on a ``mixed`` or
``cross`` target and 12 items on each ``guarded`` target.  The runs of the paper
were made without the built-in closure; on ``guarded`` they declared the same
items through the scope argument, so the default reruns each shape.

The script prints, for each arm: runs, false constraints, incomplete runs, misses inside
the items H, certified runs and queries.
"""

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import random
import signal
import sys
import time
from pathlib import Path

import cpmpy as cp

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"default": {"check": True}, "sweep": {"check": True, "sweep": True}}


def bool_target(rng, n=8):
    x = cp.boolvar(shape=n, name="x")
    xs = list(x)
    cons = []
    for _ in range(rng.randint(1, 2)):
        big = rng.sample(range(n), rng.randint(4, 6))
        small = rng.sample(big, rng.randint(3, len(big) - 1))
        S, Sp = [xs[i] for i in big], [xs[i] for i in small]
        cons.append(cp.sum(S) >= rng.randint(1, 2))
        cons.append(cp.sum(Sp) <= rng.randint(1, len(Sp) - 1))
    if rng.random() < 0.5:
        g, *rest = rng.sample(range(n), 4)
        cons.append(xs[g].implies(cp.sum([xs[i] for i in rest]) >= 1))
    for _ in range(rng.randint(0, 2)):
        a, b = rng.sample(range(n), 2)
        cons.append(rng.choice([xs[a].implies(xs[b]), xs[a].implies(~xs[b])]))
    return xs, cons


def int_target(rng, n=7, dom=4):
    x = cp.intvar(1, dom, shape=n, name="v")
    xs = list(x)
    cons = []
    big = rng.sample(range(n), rng.randint(4, 6))
    small = rng.sample(big, rng.randint(3, len(big) - 1))
    S, Sp = [xs[i] for i in big], [xs[i] for i in small]
    if rng.random() < 0.5:
        cons.append(cp.NValue(S) <= rng.randint(2, 3))
        cons.append(cp.NValue(Sp) >= 2)
    else:
        b = rng.randint(1, dom)
        cons.append(cp.sum([v == b for v in S]) >= 1)
        cons.append(cp.sum([v == b for v in Sp]) <= 1)
    for _ in range(rng.randint(0, 2)):
        a, c = rng.sample(range(n), 2)
        cons.append(rng.choice([xs[a] != xs[c], xs[a] < xs[c]]))
    return xs, cons


def cross_target(rng, n=7, dom=4):
    """One indicator, a lower bound on a scope and a capacity on a strict
    sub-scope of it."""
    x = cp.intvar(1, dom, shape=n, name="v")
    xs = list(x)
    big = rng.sample(range(n), rng.randint(5, 6))
    small = rng.sample(big, rng.randint(3, len(big) - 1))
    b = rng.randint(1, dom)
    cons = [cp.sum([xs[i] == b for i in big]) >= rng.randint(1, 2),
            cp.sum([xs[i] == b for i in small]) <= 1]
    for _ in range(rng.randint(0, 2)):
        a, c = rng.sample(range(n), 2)
        cons.append(xs[a] != xs[c])
    return xs, cons


def guarded_target(rng):
    """Boolean-guarded integer families and NValue over two domains: the sweep
    jobs that the other shapes do not reach."""
    g = list(cp.boolvar(shape=3, name="g"))
    a = list(cp.intvar(1, 4, shape=4, name="a"))
    b = list(cp.intvar(1, 5, shape=3, name="b"))
    ints = a + b
    cons = []
    for _ in range(rng.randint(1, 2)):
        gi = rng.choice(g)
        sub = rng.sample(a, rng.randint(3, 4))
        if rng.random() < 0.5:
            val = rng.randint(1, 4)
            cons.append(gi.implies(cp.sum([x == val for x in sub]) <= 1))
        else:
            cons.append(gi.implies(cp.NValue(sub) <= rng.randint(2, 3)))
    if rng.random() < 0.7:
        sub = rng.sample(a, 2) + rng.sample(b, 2)
        cons.append(cp.NValue(sub) <= 3)
    for _ in range(rng.randint(0, 2)):
        u, v = rng.sample(ints, 2)
        cons.append(u != v)
    if rng.random() < 0.5:
        cons.append(g[0].implies(g[1]))
    return g + ints, cons


SHAPE = "mixed"


def target(seed):
    rng = random.Random(seed)
    for _ in range(50):
        if SHAPE == "cross":
            xs, cons = cross_target(rng)
        elif SHAPE == "guarded":
            xs, cons = guarded_target(rng)
        else:
            xs, cons = (bool_target if rng.random() < 0.5 else int_target)(rng)
        if cp.Model(cons).solve():
            return xs, cons
    raise RuntimeError("no satisfiable target")


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


def one(args):
    arm, seed, timeout, shape = args
    global SHAPE
    SHAPE = shape
    sys.path.insert(0, str(ROOT))
    import famacq

    xs, cons = target(seed)
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout)
    t0 = time.monotonic()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = famacq.learn(f"fuzz{seed}", xs, cons, verbose=0, max_queries=4000,
                             scope_sources="nodetect", scopes="auto", **ARMS[arm])
    except Timeout:
        return {"arm": arm, "seed": seed, "status": "timeout"}
    except Exception as e:  # report, do not hide
        return {"arm": arm, "seed": seed, "status": f"error {type(e).__name__}: {e}"}
    finally:
        signal.alarm(0)
    return {"arm": arm, "seed": seed, "status": "ok",
            "spurious": r["spurious"], "missing": r["missing"],
            "consistent": r["consistent"], "pending": r["pending"],
            "collapses": r["collapses"], "queries": r["queries"],
            "script_sha256": r.get("script_sha256"), "stopped": r.get("stopped"),
            "guard_closure": r.get("guard_closure"),
            "time": round(time.monotonic() - t0, 1),
            "sweep_queries": r.get("sweep_queries", 0),
            "sweep_time": r.get("sweep_time", 0),
            "sweep_reopened": r.get("sweep_reopened", 0),
            "sweep_outside": r.get("sweep_outside", []),
            "certified": r.get("certified", False),
            "certified_arity": r.get("certified_arity", 0),
            "certified_full": r.get("certified_full", False),
            "claim_violations": r.get("claim_violations", []),
            "target_max_arity": r.get("target_max_arity", 0),
            "missing_nojob": r.get("missing_nojob", []),
            "uncovered": r.get("nary_uncovered", []),
            # A missing target constraint whose scope the items H cover contradicts
            # thm:complete if the stop was clean.
            "missing_in_H": [m for m in r["missing"] if m not in r.get("nary_uncovered", [])]}


def seeds_of(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shape", choices=["mixed", "cross", "guarded"], default="mixed")
    ap.add_argument("--seeds", default="0-49")
    ap.add_argument("--arms", default="default,sweep")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=300, help="seconds for each run")
    ap.add_argument("--out", help="write all records as JSON")
    a = ap.parse_args()
    arms = a.arms.split(",")
    tasks = [(arm, s, a.timeout, a.shape) for s in seeds_of(a.seeds) for arm in arms]
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        recs = pool.map(one, tasks, chunksize=1)
    for arm in arms:
        rs = [r for r in recs if r["arm"] == arm]
        ok = [r for r in rs if r["status"] == "ok"]
        print(f"{a.shape} {arm}: {len(ok)}/{len(rs)} ok, "
              f"{sum(bool(r['spurious']) or not r['consistent'] for r in ok)} with false constraints "
              f"or inconsistent L, {sum(bool(r['missing']) for r in ok)} incomplete, "
              f"{sum(bool(r['missing_in_H']) for r in ok)} incomplete inside H, "
              f"{sum(r['certified_full'] for r in ok)} certified for Gamma, "
              f"{sum(r['queries'] for r in ok)} queries")
        for r in rs:
            if r["status"] != "ok":
                print(f"   seed {r['seed']}: {r['status']}")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(recs, fh, indent=1)


if __name__ == "__main__":
    # CPMpy collects the variables of a model into a set, so a run is reproducible
    # only under a fixed hash seed.  The spawned children inherit it.
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
