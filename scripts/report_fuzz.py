#!/usr/bin/env python3
"""The numbers of Section sec:fuzz: the nested-scope fuzz, with and without the sweep.

Reads ``results/fuzz/{mixed,cross,guarded}.json`` (one record for each seed and
arm; ``scripts/fuzz.py`` writes the same fields).  ``default`` is FamAcq with the
default stop, ``sweep`` adds the stop-time sweep (app:sweep).  Both ran with
``check=True`` (evaluation only).  ``missing_in_H``: the missed target constraints
whose item is in H; thm:complete says that it is empty.

    uv run python3 scripts/report_fuzz.py [--records DIR]
"""

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHAPES = ("mixed", "cross", "guarded")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", type=Path, default=ROOT / "results" / "fuzz")
    a = ap.parse_args()
    print("Text of sec:fuzz")
    for shape in SHAPES:
        # results/fuzz/{shape}.json, or the files of the job list (one for 50 seeds)
        recs = [r for f in sorted(a.records.glob(f"{shape}*.json")) for r in json.load(open(f))]
        arm = {k: {r["seed"]: r for r in recs if r["arm"] == k} for k in ("default", "sweep")}
        d, s = arm["default"], arm["sweep"]
        assert d.keys() == s.keys() and all(r["status"] == "ok" for r in recs)
        false = sum(bool(r["spurious"]) or not r["consistent"] for r in recs)
        pending = sum(bool(r["pending"]) or bool(r["collapses"]) for r in recs)
        in_h = sum(bool(r["missing_in_H"]) for r in recs)
        inc = [k for k, r in d.items() if r["missing"]]
        outside = all(set(r["missing"]) <= set(r["uncovered"]) for r in d.values())
        print(f"- {shape}: {len(d)} seeds x 2 arms; runs with a false constraint or an inconsistent L: {false}; "
              f"with pending examples or a collapse: {pending}; that miss a constraint of H: {in_h}")
        print(f"  default: {len(inc)} runs miss a constraint, each outside H: {outside}")
        print(f"  sweep: {sum(bool(r['missing']) for r in s.values())} runs miss a constraint; "
              f"{sum(r['certified_full'] for r in s.values())} of {len(s)} return the certificate for Gamma, "
              f"{sum(s[k]['certified_full'] for k in inc)} of the {len(inc)} incomplete seeds")
        print(f"  median queries: sweep {st.median(r['queries'] for r in s.values()):g}, "
              f"default {st.median(r['queries'] for r in d.values()):g}; "
              f"the sweep itself {st.median(r['sweep_queries'] for r in s.values()):g}")


if __name__ == "__main__":
    main()
