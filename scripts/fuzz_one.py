#!/usr/bin/env python3
"""One FamAcq run on a fuzz target, for the comparison with AcqNogoods (app:acqnogoods).

The default stop, deduced answers, a limit of 4,000 queries.  The record holds the
fields that ``scripts/report_acqnogoods.py`` reads.

    PYTHONHASHSEED=0 uv run python3 scripts/fuzz_one.py mixed 7 out.json
"""

import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import famacq as F  # noqa: E402
import fuzz as Z  # noqa: E402

shape, seed, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
F.pin_ortools()
Z.SHAPE = shape
xs, T = Z.target(seed)
with contextlib.redirect_stdout(io.StringIO()):
    r = F.learn("t", xs, list(T), verbose=0, max_queries=4000)
out.parent.mkdir(parents=True, exist_ok=True)
keys = ("queries", "queries_to_equiv", "missing", "spurious", "pending", "collapses", "time", "script_sha256")
json.dump({k: r[k] for k in keys} | dict(shape=shape, seed=seed), open(out, "w"))
