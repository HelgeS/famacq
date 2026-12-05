#!/usr/bin/env python3
"""Apply (or revert) the cached ``Expression.__hash__`` patch in this venv's CPMpy 0.10.0.

The runs of the paper used this patch.  It changes no result, only the time:
``__hash__`` serialises the whole expression on each call, and the patch caches it.
``uv sync`` reinstalls cpmpy and reverts the edit, so the script is idempotent.  The
original file stays beside it as ``core.py.orig``.

    uv run python3 scripts/patch_cpmpy.py            # apply
    uv run python3 scripts/patch_cpmpy.py --revert   # restore the original
    uv run python3 scripts/patch_cpmpy.py --check    # exit 0 if patched, 1 if not
"""
import argparse
import sys
from pathlib import Path

SENTINEL = "PATCHED (see scripts/patch_cpmpy.py)"

OLD_UPDATE = '''        self._args = args
        # Reset cached "_has_subexpr"
        if hasattr(self, "_has_subexpr"):
            del self._has_subexpr
'''
NEW_UPDATE = OLD_UPDATE + '''        # Reset cached "_hash"
        if hasattr(self, "_hash"):
            del self._hash
'''
OLD_HASH = '''    def __hash__(self):
        return hash(self.__repr__())
'''
NEW_HASH = '''    def __hash__(self):
        # ''' + SENTINEL + ''': __repr__ serialises the whole
        # subtree, and because __eq__ returns a Comparison rather than a bool
        # this hash is what set/dict membership decides on -- so it is looked
        # up far more often than it changes. Invalidated by update_args(),
        # like _has_subexpr.
        h = getattr(self, "_hash", None)
        if h is None:
            h = self._hash = hash(self.__repr__())
        return h
'''


def core_py():
    hits = sorted(Path(".venv").glob("lib/python*/site-packages/cpmpy/expressions/core.py"))
    if not hits:
        sys.exit("could not find cpmpy/expressions/core.py under .venv")
    return hits[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    p = core_py()
    bak = p.with_suffix(".py.orig")
    src = p.read_text()
    patched = SENTINEL in src

    if args.check:
        print(f"{'patched' if patched else 'NOT patched'}: {p}")
        sys.exit(0 if patched else 1)

    if args.revert:
        if not bak.exists():
            sys.exit(f"no backup at {bak}; reinstall with: uv sync --reinstall-package cpmpy")
        p.write_text(bak.read_text())
        print(f"reverted {p}")
        return

    if patched:
        print(f"already patched: {p}")
        return

    if not bak.exists():
        bak.write_text(src)
    for old, new in ((OLD_UPDATE, NEW_UPDATE), (OLD_HASH, NEW_HASH)):
        if src.count(old) != 1:
            sys.exit(f"cpmpy source does not match the expected 0.10 shape; "
                     f"expected exactly one occurrence of:\n{old}")
        src = src.replace(old, new)
    p.write_text(src)
    print(f"patched {p}\nbackup  {bak}")


if __name__ == "__main__":
    main()
