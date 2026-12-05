#!/usr/bin/env python3
"""Table tab:results, Table tab:scales and the numbers of Section sec:results.

Reads ``results/targets`` (8 targets x 30 hash seeds, ``run.py ... ded``),
``results/acqrerun`` (its ``raw`` runs: FamAcq with no deduced answer) and
``results/scales`` (``groups`` and ``anchored`` at larger sizes, 3 hash seeds).
The target columns (|X|, |T|, n-ary, arity, |B|) come from ``targets/``.

    uv run python3 scripts/report_targets.py
"""

import glob
import json
import pickle
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import famacq as F  # noqa: E402

TARGETS = "features groups anchored nvalue nvalue-merged pc-count packing-count synthetic-nodistance".split()
NAME = {"synthetic-nodistance": "synthetic"}
SCALES = [("groups", 6), ("groups", 10), ("anchored", 4), ("anchored", 5), ("anchored", 6), ("anchored", 7)]


def n(x):
    """A number as the paper prints it: 1{,}064."""
    return f"{round(x):,}".replace(",", "{,}")


def rng(xs, nd=None):
    f = (lambda x: f"{x:.{nd}f}") if nd is not None else n
    if nd is not None and min(xs) >= 1000:
        f = n
    return f"{f(min(xs))}--{f(max(xs))}"


def target_columns(t, scale):
    """|X|, |T|, n-ary constraints (arity >= 3), largest arity, |B| (the pair layer)."""
    with open(ROOT / "targets" / f"{t}__{scale}.pkl", "rb") as fh:
        _, xs, T, _ = pickle.load(fh)
    arity = [len(F.get_variables(c)) for c in T]
    return len(xs), len(T), sum(a >= 3 for a in arity), max(arity), len(F.build_pairwise_bias(list(xs)))


def declared_cover(t, scale):
    """The n-ary target constraints whose item the first three sources give
    (the vocabulary classes, X and the guard splits), and all n-ary ones."""
    with open(ROOT / "targets" / f"{t}__{scale}.pkl", "rb") as fh:
        _, xs, T, _ = pickle.load(fh)
    declared = {(g, frozenset(ns)) for g, ns in F._as_scope_family("auto", list(xs)).items()}
    items = [F._target_item(c) for c in T]
    nary = [it for it in items if len(it[1]) + (it[0] is not None) >= 3]
    return sum((g, frozenset(ns)) in declared for g, ns in nary), len(nary)


def missing(r):
    m = r["missing"]
    return m if isinstance(m, int) else len(m)


def sound(r):
    spurious = r["spurious"] if isinstance(r["spurious"], int) else len(r["spurious"])
    return not spurious and r["consistent"] and not r["pending"] and not r["collapses"] and not r["stopped"]


def main():
    runs = defaultdict(list)
    for f in glob.glob(str(ROOT / "results" / "targets" / "*.json")):
        r = json.load(open(f))
        runs[r["t"]].append(r)
    raw = defaultdict(list)
    for f in glob.glob(str(ROOT / "results" / "acqrerun" / "*__3__*__raw.json")):
        r = json.load(open(f))
        raw[r["t"]].append(r)
    allr = [r for t in TARGETS for r in runs[t]]
    print(f"% Table tab:results: {len(allr)} runs; famacq.py {sorted({r['script_sha256'][:12] for r in allr})}")
    for t in TARGETS:
        rs = runs[t]
        assert len(rs) == 30, t
        x, size, nary, arity, b = target_columns(t, 3)
        q = [r["queries"] for r in rs]
        ent = {r["target"] - missing(r) for r in rs}
        assert ent == {size}, (t, ent)
        print(rf"    \demo{{{NAME.get(t, t)}}} & {x} & {size} & {nary} & {arity} & {n(b)} & "
              rf"{n(st.mean(q))} ({rng(q)}) & {size}/{size} & {rng([r['time'] for r in rs], 1)} \\")
    print()
    print("Text of sec:results")
    bad = [(r["t"], r["seed"]) for r in allr if not sound(r) or missing(r)]
    print(f"- runs that are not sound and complete: {len(bad)} of {len(allr)} {bad}")
    cover = {t: declared_cover(t, 3) for t in TARGETS if t != "packing-count"}
    print(f"- n-ary target constraints that the first three sources give, without packing-count: "
          f"{sum(c for c, _ in cover.values())} of {sum(m for _, m in cover.values())} "
          f"({ {t: c for t, (c, _) in cover.items() if c} })")
    share = lambda r, *ks: sum(r["phase_queries"].get(k, 0) for k in ks) / r["queries"]  # noqa: E731
    fs = [share(r, "findscope") for r in allr]
    fc = [share(r, "findc", "minimal") for r in allr]
    print(f"- FindScope: {100 * min(fs):.0f}% to {100 * max(fs):.0f}% of the queries of a run; "
          f"FindC (with the tests for a minimal rejection): at most {100 * max(fc):.0f}%")
    for t in TARGETS:
        if raw[t]:
            q = [r["queries"] for r in raw[t]]
            assert len(q) == 30 and all(not r["missing"] and not r["spurious"] for r in raw[t])
    q = [r["queries"] for t in TARGETS for r in raw[t]]
    print(f"- no deduced answers (results/acqrerun, raw): {rng(q)} queries on the seven targets")

    scale = defaultdict(list)
    for f in glob.glob(str(ROOT / "results" / "scales" / "*.json")):
        r = json.load(open(f))
        scale[r["demo"], r["scale"]].append(r)
    print()
    print("% Table tab:scales")
    for t, s in SCALES:
        rs = scale[t, s]
        assert len(rs) == 3, (t, s)
        x, size, nary, arity, b = target_columns(t, s)
        assert {r["target"] - missing(r) for r in rs} == {size} and all(map(sound, rs)), (t, s)
        cols = [x, size, nary, arity, n(b), rng([r["queries"] for r in rs]),
                rng([r["queries_to_equiv"] for r in rs]), f"{size}/{size}",
                rng([r["time"] for r in rs], 1), rng([r["time_to_equiv"] for r in rs], 1)]
        print(rf"    \demo{{{t}}} & {s} & " + " & ".join(map(str, cols)) + r" \\")
    sc = [r for rs in scale.values() for r in rs]
    print()
    print("Text of sec:results (scale)")
    print(f"- {len(sc)} runs at larger sizes, all sound and complete; up to {max(r['target'] for r in sc)} "
          "target constraints")
    for t in ("groups", "anchored"):
        per = [r["queries"] / r["target"] for r in runs[t]] + \
              [r["queries"] / r["target"] for (u, _), rs in scale.items() if u == t for r in rs]
        top = max(r["time"] for (u, _), rs in scale.items() if u == t for r in rs)
        print(f"- {t}: {min(per):.0f} to {max(per):.0f} queries per target constraint; time up to {top:,.1f} s")
    every = allr + sc
    x = [r["queries_to_equiv"] / r["queries"] for r in every]
    y = [1 - r["time_to_equiv"] / r["time"] for r in every]
    print(f"- in the {len(every)} runs, sol(L) = sol(T) after {100 * min(x):.0f}% to {100 * max(x):.0f}% of the "
          f"queries; the rest takes {100 * min(y):.0f}% to {100 * max(y):.0f}% of the time")
    a7 = scale["anchored", 7]
    print(f"- anchored at s = 7: sol(L) = sol(T) after {rng([r['time_to_equiv'] for r in a7], 0)} s "
          f"of {rng([r['time'] for r in a7], 0)} s")


if __name__ == "__main__":
    main()
