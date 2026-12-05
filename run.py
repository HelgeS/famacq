#!/usr/bin/env python3
"""One FamAcq run on a frozen target: the record of one line of ``jobs/targets.txt``.

    PYTHONHASHSEED=S uv run python3 run.py TARGET SCALE SEED ded|raw|sweep OUT.json

ded: deduced answers (the default of FamAcq); raw: each query goes to the oracle;
sweep: ded with the stop-time sweep (app:sweep).  The record counts the solves that a
wall time limit cut (``cut``): only these can change with the load of the machine.
"""
import importlib.metadata as md
import json
import os
import pickle
import platform
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
t, scale, seed, arm, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], Path(sys.argv[5])
assert arm in ("ded", "raw", "sweep")
assert os.environ.get("PYTHONHASHSEED") == str(seed)
WANT = {"pycona": "0.4.1", "cpmpy": "0.10.0", "ortools": "9.14.6206", "numpy": "2.4.2"}
have = {p: md.version(p) for p in WANT}
assert have == WANT, f"not the versions of the paper: {have}"

sys.path.insert(0, str(HERE))
import famacq as F  # noqa: E402
from cpmpy.solvers.ortools import CPM_ortools  # noqa: E402

F.pin_ortools()
pinned, n = CPM_ortools.solve, {"solves": 0, "cut": 0}


def solve(self, time_limit=None, **kw):
    res = pinned(self, time_limit=time_limit, **kw)
    n["solves"] += 1
    n["cut"] += bool(time_limit is not None and self.has_objective()
                     and self.cpm_status.exitstatus.name in ("FEASIBLE", "UNKNOWN"))
    return res


CPM_ortools.solve = solve
load0 = os.getloadavg()
with open(HERE / "targets" / f"{t}__{scale}.pkl", "rb") as fh:
    _, xs, T, _ = pickle.load(fh)
# verbose=1 only for the sweep: its log shows each closed level if the run hits the wall limit.
r = F.learn(t, list(xs), list(T), verbose=int(arm == "sweep"), deduce=arm != "raw", sweep=arm == "sweep")
keep = ("queries queries_to_equiv queries_positive queries_negative phase_queries deduced missing spurious "
        "pending collapses stopped certified certified_full certified_arity sweep_queries sweep_time "
        "sweep_level_times sweep_out_of_time n_learned consistent target time time_to_equiv guard_closure script_sha256").split()
rec = dict(kind="fam", t=t, scale=scale, seed=seed, arm=arm, **{k: r[k] for k in keep}, **n,
           load_before=load0, load_after=os.getloadavg(), host=socket.gethostname(),
           cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(), python=platform.python_version(), versions=have)
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_suffix(".tmp")
tmp.write_text(json.dumps(rec, indent=1))
tmp.rename(out)
