#!/usr/bin/env python3
"""Table tab:acqnogoods, Table tab:acqscales and the numbers of app:acqnogoods.

AcqNogoods: ``results/acqnogoods/runs/acq_{target}_{s}_{seed}_{order}.json``
(``acqnogoods.py run``; order ``shuf`` = ``--order random``, ``decl`` =
``--order declared``).  FamAcq: ``results/targets`` (s = 3, the runs of
Table tab:results) and ``results/acqrerun`` (``groups`` at s = 4, 6, 10).  The
sweep: ``results/acqnogoods/runs/fam_groups_{s}_{seed}_sweep.json``; the runs
that did not end in 30 minutes are in ``results/acqnogoods/sweep_timeouts.log``.
The fuzz paragraph: ``results/acqnogoods/fuzz_acqnogoods`` and
``fuzz_famacq`` (60 targets for each shape, deduced answers for both).

    uv run python3 scripts/report_acqnogoods.py
"""

import glob
import json
import re
import statistics as st
from collections import defaultdict
from math import exp, log
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ORDERS = ("shuf", "decl")  # random order, declared order


def n(x):
    return f"{round(x):,}".replace(",", "{,}")


def rng(v):
    return f"{n(st.mean(v))} ({n(min(v))}--{n(max(v))})"


def total(rs):
    q = [r["queries_deduced"] for r in rs if r["state"] == "converged"]
    assert len(q) in (0, len(rs))
    return n(st.mean(q)) if q else "--"


def acq_key(r):
    """(target, s, order) of a record of the paper or of ``acqnogoods.py run --out``."""
    if "t" in r:
        return r["t"], r["scale"], r["arm"]
    return r["target"], r["scale"], {"random": "shuf", "declared": "decl"}[r["order"]]


def load():
    A, F = defaultdict(list), defaultdict(list)
    for f in glob.glob(str(RES / "acqnogoods" / "runs" / "acq_*.json")):
        r = json.load(open(f))
        A[acq_key(r)].append(r)
    for f in glob.glob(str(RES / "targets" / "*__ded.json")):
        r = json.load(open(f))
        F[r["t"], 3].append(r)
    for f in glob.glob(str(RES / "acqrerun" / "*__ded.json")):
        r = json.load(open(f))
        if r["scale"] != 3:
            F[r["t"], r["scale"]].append(r)
    return A, F


def tables(A, F):
    print("% Table tab:acqnogoods")
    for t in "features groups pc-count packing-count anchored nvalue nvalue-merged".split():
        f, row = F[t, 3], [rf"\demo{{{t}}}"]
        ng = [r["nogoods"] for a in ORDERS for r in A[t, 3, a]]
        row.append(n(min(ng)) if min(ng) == max(ng) else f"{n(min(ng))}--{n(max(ng))}")
        for a in ORDERS:
            rs = A[t, 3, a]
            assert len(rs) == 30 and all(r["equivalent"] and r["sound"] for r in rs)
            row += [rng([r["to_T"][1] for r in rs]), total(rs)]
        assert len(f) == 30
        row += [rng([r["queries_to_equiv"] for r in f]), n(st.mean(r["queries"] for r in f))]
        print("   ", " & ".join(row), r"\\")
    print()
    print("% Table tab:acqscales")
    for s in (3, 4, 6, 10):
        f, row = F["groups", s], [str(s), str(4 * s + 1)]
        for a in ORDERS:
            rs = A["groups", s, a]
            assert all(r["equivalent"] and r["sound"] for r in rs)
            c = [r["cutoff"]["100"] for r in rs if "100" in r["cutoff"]]
            cell = "--" if not c else (n(st.mean(x["queries_deduced"] for x in c))
                                       + f"; {sum(x['equivalent'] for x in c)}/{len(rs)}")
            row += [n(st.mean(r["to_T"][1] for r in rs)), total(rs), cell]
        row += [n(st.mean(r["queries_to_equiv"] for r in f)), n(st.mean(r["queries"] for r in f))]
        print("   ", " & ".join(row), r"\\")


def text(A, F):
    print()
    print("Text of app:acqnogoods")
    for t in "features groups pc-count packing-count anchored nvalue nvalue-merged".split():
        m = st.mean(r["queries_to_equiv"] for r in F[t, 3])
        ratio = {a: round(st.mean(r["to_T"][1] for r in A[t, 3, a]) / m, 2) for a in ORDERS}
        stops = [r["cutoff"]["100"] for a in ORDERS for r in A[t, 3, a] if "100" in r["cutoff"]]
        print(f"- {t}: to T, AcqNogoods / FamAcq {ratio}; converged "
              f"{sum(r['state'] == 'converged' for a in ORDERS for r in A[t, 3, a])}/60; "
              f"cutoff 100: {len(stops)} of 60 runs stop, {sum(x['equivalent'] for x in stops)} of them have learned T")
    for s in (4, 6, 10):
        stops = [r["cutoff"]["100"] for a in ORDERS for r in A["groups", s, a] if "100" in r["cutoff"]]
        print(f"- groups, s = {s}: cutoff 100: {len(stops)} of {sum(len(A['groups', s, a]) for a in ORDERS)} runs "
              f"stop, {sum(x['equivalent'] for x in stops)} of them have learned T")
    sweep = defaultdict(list)
    for f in glob.glob(str(RES / "acqnogoods" / "runs" / "fam_groups_*_sweep.json")):
        r = json.load(open(f))
        sweep[r["scale"]].append(r)
    late = defaultdict(int)
    for line in (RES / "acqnogoods" / "sweep_timeouts.log").read_text().splitlines():
        m = re.match(r"timeout fam groups (\d+) \d+ sweep", line)
        if m:
            late[int(m.group(1))] += 1
    for s in (3, 4, 6, 10):
        rs = sweep[s]
        assert len(rs) + late[s] == 10
        print(f"- groups, s = {s}, sweep: {len(rs)} of 10 runs end in 30 minutes, "
              f"{sum(r['certified_full'] for r in rs)} with the certificate for Gamma")


def fuzz():
    print()
    print("Fuzz paragraph of app:acqnogoods (limit 20,000 queries, deduced answers for both)")
    pairs = defaultdict(list)
    for f in sorted(glob.glob(str(RES / "acqnogoods" / "fuzz_acqnogoods" / "*.json"))):
        a = json.load(open(f))
        b = json.load(open(RES / "acqnogoods" / "fuzz_famacq" / Path(f).name))
        pairs[a["target"]].append((a, b))
    conv_all = fam_fewer = fam_complete = 0
    for shape in ("mixed", "cross", "guarded"):
        P = pairs[shape]
        assert len(P) == 60 and all(a["sound"] for a, _ in P)
        conv = [(a, b) for a, b in P if a["state"] == "converged"]
        conv_all += len(conv)
        fam_fewer += sum(b["queries"] < a["queries_deduced"] for a, b in conv)
        fam_complete += sum(not b["missing"] for _, b in conv)
        both = [(a["to_T"][1], b["queries_to_equiv"]) for a, b in P if a["to_T"] and b["queries_to_equiv"]]
        only_acq = sum(bool(a["to_T"]) and bool(b["missing"]) for a, b in P)
        print(f"- {shape}: AcqNogoods converges on {len(conv)}, learns T on {sum(bool(a['to_T']) for a, _ in P)}; "
              f"FamAcq without the sweep learns T on {sum(not b['missing'] for _, b in P)}; "
              f"AcqNogoods learns T where FamAcq does not: {only_acq}; "
              f"to T where both learn T: {exp(st.mean(log(x / y) for x, y in both)):.1f} times (geometric mean)")
        if shape == "mixed":
            # The Boolean targets of mixed: not 7 variables (the integer targets have 7).
            bb = [(a["to_T"][1], b["queries_to_equiv"]) for a, b in P
                  if a["variables"] != 7 and a["to_T"] and b["queries_to_equiv"]]
            print(f"  Boolean targets of mixed: {exp(st.mean(log(x / y) for x, y in bb)):.1f} times")
    print(f"- of the {conv_all} targets where AcqNogoods converges: FamAcq asks fewer queries on {fam_fewer}, "
          f"learns T on {fam_complete}")


def main():
    A, F = load()
    tables(A, F)
    text(A, F)
    fuzz()


if __name__ == "__main__":
    main()
