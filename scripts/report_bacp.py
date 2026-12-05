#!/usr/bin/env python3
"""The numbers of app:bacp: FamAcq with ``--ascent auto`` on BACP, and the sweep on bacp8.

Reads ``results/bacp``: ``bacp{8,10}-count__seed0.json`` (the record of
``famacq.py bacp8-count --ascent auto --max-queries 0 --check``) and
``bacp8-count__seed0__sweep.log`` (the log of the same run with ``--sweep``,
stopped after six days).

    uv run python3 scripts/report_bacp.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "bacp"


def main():
    print("Text of app:bacp")
    for p in (8, 10):
        r = json.load(open(RES / f"bacp{p}-count__seed0.json"))
        assert r["ascent"] == "auto"
        print(f"- {p} periods: {r['variables']} variables, {r['queries']:,} queries, "
              f"{r['target'] - len(r['missing'])} of {r['target']} target constraints, "
              f"{len(r['spurious'])} false constraints, consistent {r['consistent']}, {r['time'] / 3600:.1f} h")
    log = (RES / "bacp8-count__seed0__sweep.log").read_text()
    levels = re.findall(r"sweep: level (\d+) of (\d+) closed at ([\d.]+)s", log)
    print(f"- 8 periods with the sweep: last closed level {levels[-1][0]} (at {float(levels[-1][2]) / 86400:.1f} days); "
          "the run was stopped after six days with no further level")


if __name__ == "__main__":
    main()
