#!/usr/bin/env python3
"""Table tab:materialised and the numbers of Section sec:materialised.

Reads ``results/materialised`` (QuAcq on a materialised bias, 3 runs for each
cell, ``materialised.py one``) and the ``raw`` runs of ``results/acqrerun``
(FamAcq with no deduced answer, 30 hash seeds).

* ``findc/{exact,needed}``, ``findc2/{exact,needed}``: the first runs.  FindC ran
  with no time limit; FindC2 with a limit of 2,400 s.
* ``findc/needed_7200``, ``findc2/needed_7200``: the cells with no result,
  again with a limit of 7,200 s.
* ``features``, ``groups`` and ``pc-count`` (the targets with Boolean pairs) ran
  again with the five Boolean pair relations of ``famacq.py``, each cell with a
  limit of 7,200 s; on ``pc-count`` with ``needed`` these records are in
  ``*/needed_7200``.  A run that a limit stopped has the record
  ``"error": "killed before finishing"``.
* The FindC runs of ``nvalue-merged`` with ``needed``: 1 record; the 2 other runs
  were stopped by hand after 2 h and left no record.
* ``diag/{stock,fastjoin}/packing-count__{exact,needed}/seed{0,1,2}``: the
  diagnostic runs of FindC2 on ``packing-count`` (limit 2,400 s, a stack dump each
  600 s).  ``fastjoin`` ran with a faster test for redundant members of the join
  (a module of the development repository that is not in this package); its log
  has one line for each join: ``n1`` = |Delta|, ``n2`` = the members of the other
  side, ``product`` = n1 x n2, ``kept`` = the members after the test.
  ``diag/check``: the same test in a mode that also runs the join of PyConA and
  stops on a difference (``compared: True``); a join with a product above 20,000
  skips PyConA (``compared: False``).

Each cell: the query range; the false constraints (sum over the runs).

    uv run python3 scripts/report_materialised.py
"""

import ast
import glob
import json
import pickle
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "materialised"
sys.path.insert(0, str(ROOT))

import materialised as M  # noqa: E402

TARGETS = "features groups anchored nvalue nvalue-merged pc-count packing-count".split()
LARGEST = ("nvalue", "nvalue-merged", "pc-count")  # the three largest needed biases
RUNS = 3

# The rows of the tex of the paper: a row that differs gets a note.
TEX = {
    "features": r"145--191 & 304 & 103--106; 0 & 99--131; 0 & 6{,}457 & 140--143; 0 & 139--152; 0",
    "groups": r"231--269 & 425 & 153--171; 0 & 165--171; 0 & 10{,}712 & 205--219; 0 & 191--214; 0",
    "anchored": r"154--200 & 288 & 100--111; 2 & 100--108; 0 & 19{,}074 & 286--308; 0 & 547--577; 0",
    "nvalue": r"289--365 & 474 & 160--170; 1 & 153--160; 0 & 174{,}594 & 389--755; 3 & n.r.",
    "nvalue-merged": r"286--394 & 474 & 170--179; 1 & 161--165; 0 & 174{,}594 & 527; 1$^{\ast}$ & n.r.",
    "pc-count": r"421--551 & 941 & 268--298; 0 & 262--274; 0 & 989{,}957 & n.r. & n.r.",
    "packing-count": r"172--208 & 160 & 73--83; 3 & n.r.$^{\dagger}$ & 164 & 64--76; 3 & n.r.$^{\dagger}$",
}


def n(x):
    return f"{round(x):,}".replace(",", "{,}")


def rng(xs):
    return n(min(xs)) if min(xs) == max(xs) else f"{n(min(xs))}--{n(max(xs))}"


def records(findc, mode, t):
    """The records of a cell: the 7,200 s reruns replace the first runs."""
    rerun = sorted(glob.glob(str(RES / findc / f"{mode}_7200" / f"{t}__s3__r*.json")))
    first = sorted(glob.glob(str(RES / findc / mode / f"{t}__s3__r*.json")))
    return [json.load(open(f)) for f in (rerun or first)], ("7200" if rerun else "first")


def finished(rs):
    return [r for r in rs if r.get("queries") is not None]


def cell(findc, mode, t):
    rs, _ = records(findc, mode, t)
    ok = finished(rs)
    if not ok:
        return r"n.r.$^{\dagger}$" if t == "packing-count" and findc == "findc2" else "n.r."
    text = f"{rng([r['queries'] for r in ok])}; {sum(len(r['spurious']) for r in ok)}"
    return text + (r"$^{\ast}$" if len(ok) < RUNS else "")


def main():
    raw = {t: [json.load(open(f)) for f in glob.glob(str(ROOT / "results" / "acqrerun" / f"{t}__3__*__raw.json"))]
           for t in TARGETS}
    ded = {t: [json.load(open(f)) for f in glob.glob(str(ROOT / "results" / "targets" / f"{t}__3__*__ded.json"))]
           for t in TARGETS}
    print("% Table tab:materialised")
    same = 0
    for t in TARGETS:
        assert len(raw[t]) == 30 and not any(r["missing"] or r["spurious"] for r in raw[t])
        with open(ROOT / "targets" / f"{t}__3.pkl", "rb") as fh:
            _, xs, T, _ = pickle.load(fh)
        variables = {v.name: v for v in xs}
        needed, exact = M.needed_sizes_and_exact(list(T))
        size = {m: M.projected_size(variables, m, needed, exact, False, max_bias=float("inf"))
                for m in ("exact", "needed", "full")}
        for findc in ("findc", "findc2"):
            for mode in ("exact", "needed"):
                for r in finished(records(findc, mode, t)[0]):
                    assert r["bias_size"] == size[mode], (t, findc, mode)
        row = " & ".join([rng([r["queries"] for r in raw[t]]), n(size["exact"]),
                          cell("findc", "exact", t), cell("findc2", "exact", t),
                          n(size["needed"]), cell("findc", "needed", t), cell("findc2", "needed", t)])
        same += row == TEX[t]
        print(rf"    \demo{{{t}}} & {row} \\" + ("" if row == TEX[t] else "   % differs from the tex"))
    print(f"  ({same} of {len(TARGETS)} rows equal the tex)")

    print()
    print("Text of sec:materialised")
    full = {}
    for t in TARGETS:
        with open(ROOT / "targets" / f"{t}__3.pkl", "rb") as fh:
            _, xs, T, _ = pickle.load(fh)
        needed, exact = M.needed_sizes_and_exact(list(T))
        full[t] = M.projected_size({v.name: v for v in xs}, "full", needed, exact, False, max_bias=float("inf"))
    print(f"- full bias on pc-count: {full['pc-count']:.3g} candidates")
    for findc in ("findc", "findc2"):
        # A run with no record (stopped by hand after 2 h) counts as a time out.
        stopped = sum(RUNS - len(finished(records(findc, "needed", t)[0])) for t in LARGEST)
        print(f"- {findc}, needed, {', '.join(LARGEST)}: {stopped} of {RUNS * len(LARGEST)} runs give no result")
    times = [r["time"] for t in LARGEST for r in ded[t]]
    print(f"- FamAcq on these targets: {min(times):.1f}--{max(times):.1f} s")
    clean = [r for t in TARGETS for mode in ("exact", "needed") for r in finished(records("findc2", mode, t)[0])]
    print(f"- FindC2: {sum(len(r['spurious']) for r in clean)} false constraints in {len(clean)} runs")
    q = [r["queries"] for t in TARGETS for r in raw[t]]
    print(f"- FamAcq, no deduced answers: {rng(q)} queries on the seven targets")
    for findc in ("findc", "findc2"):
        q = [r["queries"] for t in TARGETS for r in finished(records(findc, "exact", t)[0])]
        print(f"- exact, {findc}: {rng(q)} queries where it finishes")
    print(f"- packing-count, FindC2: {len(records('findc2', 'exact', 'packing-count')[0])} runs with the exact bias "
          f"(|B| = 160) and no result in 2,400 s")
    print(f"- mean of the raw FamAcq runs: { {t: round(st.mean(r['queries'] for r in raw[t])) for t in TARGETS} }")

    diag()


def joins_of(path):
    """The statistics of each join in a log of the faster test."""
    return [ast.literal_eval(m) for m in re.findall(r"^\[fast_join \d+\] (\{.*\})$", path.read_text(), re.M)]


def diag():
    """The diagnostic runs of FindC2 on packing-count (the last paragraph of sec:materialised)."""
    print()
    print("Diagnostic runs of FindC2 on packing-count (results/materialised/diag)")
    for arm in ("stock", "fastjoin"):
        for mode in ("exact", "needed"):
            for seed in range(3):
                base = RES / "diag" / arm / f"packing-count__{mode}" / f"seed{seed}"
                log, rec = base.with_suffix(".log").read_text(), json.load(open(base.with_suffix(".json")))
                joins = [ast.literal_eval(m) for m in re.findall(r"^\[fast_join \d+\] (\{.*\})$", log, re.M)]
                big = [j for j in joins if j["n1"] >= 24]
                if "MemoryError" in log:
                    stop = "MemoryError"
                elif rec["wall_s"] < 2390:  # killed with no message: the log ends inside a stack dump
                    stop = "killed before the limit, the log is cut off"
                else:
                    stop = "the limit"
                if "join_con_net" in re.findall(r"line \d+ in (\w+)", log):
                    stop += "; a stack dump inside join_con_net"
                text = "; ".join(f"|Delta| {j['n1']}, product {j['product']:,}, kept {j['kept']:,}" for j in big)
                print(f"- {arm}, {mode}, seed {seed}: stopped at {rec['wall_s']:.0f} s, {stop}" + (f"; {text}" if text else ""))
    largest = [max((j["product"] for j in joins_of(RES / "diag" / "fastjoin" / f"packing-count__{mode}" / f"seed{seed}.log")),
                   default=0) for mode in ("exact", "needed") for seed in range(3)]
    print(f"- fastjoin: the largest join of each of the {len(largest)} runs forms {min(largest):,} to {max(largest):,} "
          f"conjunctions (at least 400,000: {min(largest) >= 400_000})")
    for mode in ("exact", "needed"):
        log = (RES / "diag" / "check" / f"packing-count__{mode}.log").read_text()
        joins = [ast.literal_eval(m) for m in re.findall(r"^\[fast_join \d+\] (\{.*\})$", log, re.M)]
        same = [j for j in joins if j["compared"]]
        big = max(same, key=lambda j: j["product"])
        print(f"- check, {mode}: {len(same)} joins equal to the join of PyConA, the largest with |Delta| {big['n1']}, "
              f"kept {big['kept']:,}; not compared (above 20,000 pairs): {len(joins) - len(same)}")


if __name__ == "__main__":
    main()
