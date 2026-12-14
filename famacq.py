#!/usr/bin/env python3
"""FamAcq: constraint acquisition with families of aggregate constraints.

This file imports only Python, numpy, pycona and CPMpy with OR-Tools.
It changes no module global of pycona.
``build_env`` gives stock QuAcq four explicit components:

* ``FamilyBias``: a materialised binary list and lazy Aggregate/NValue families.
  Each binary candidate is open, learned, or set aside. Only a *yes* removes it.
* ``FamilyQGen``: PQGen with ``obj_max_viol``, proposal refresh, and clauses
  from ``excluded`` and ``pending``. An exact solve confirms each stop.
* ``FindScope``: the stock bisection. It asks each required partial query.
* ``FamilyFindC``: FindC with family members in Delta, a weakest explanation,
  no arbitrary tie choice, a minimal-rejection test, and ResolveAmbiguous.

``FamilyEnv`` records E+ and the answer log. It asks no query whose answer
the log determines: a *yes* closes downward and a *no* closes upward
(Definition def:oracle). ResolvePending learns a least element under L[S] and
runs to a fixpoint. Stage 1 offers only binary candidates to PQGen. Stage 2
adds family proposals. The final loop repeats ResolvePending and the stop test
until L and the view stay fixed. Items come only from the vocabulary, X and its
Boolean guard splits, FindC promotion, and the >= floor rule. There is no
anchor cap.

Premises and claims (labels of the paper):

* (O): T is satisfiable and has no constraint with an empty scope.
  The frozen targets are verified. Python callers must ensure (O).
* (A1): T is representable in the stated language, up to local redundancy, or
  has an expressible core (sec:premises). Distance and raw integer sums are outside this language.
* FindScope returns a minimal rejection (lem:findscope).
* E+ and interval updates preserve true members (lem:elimination).
  A minimal rejection has a consequence of T in its pool (lem:pool).
* A new negative pool needs the minimal-rejection test.
  A tie stays pending. The least-element rule gives soundness (thm:sound).
* (E): each deciding solve reads its status. A solver stop raises
  ``SolverStopped``; it is not evidence of infeasibility.
* (Q): a second PQGen solve adds a bound tautology per variable.
  It removes PyCONA's artificial sum floor from the stop test.
* The <= cap, >= floor set, and sigma_min + 1 fallback give a violable
  offer (lem:offer). Empty pending and no collapse remove live exclusions
  (lem:live). Termination is thm:term. Completeness is relative to the
  final items, not all sub-scopes of Gamma (thm:complete).
* ``--sweep`` (off by default) adds the stop-time sweep (app:sweep): an
  exact solve over scope selectors for each job. Its stop certifies Gamma
  (thm:sweep), or Gamma up to the closed arity with a fixed bound or a
  budget (thm:level). The default has no budget. Only the push solve after
  a hit has a time limit, and it only chooses the example.
* The guard closure (on by default, ``--guard-closure none`` removes it)
  adds guarded items from (X, D) only: ``(g, I \\ {g})`` for each Boolean g
  of a declared class I, and ``(g, I)`` for each Boolean g of X and each
  declared class I that holds only integers. It enlarges H, so thm:complete
  covers more of Gamma.
* ``--ascent auto`` only selects examples (app:bacp). The stock stop test
  stays exact. The default leaves ascent off.

The oracle is pycona's ``ConstraintOracle`` on the stated constraints T.
The learner reads only ASK(e[Y]). Only the final audit reads T by default.
``--check`` also reads T during acquisition. It is evaluation only and adds
no counted query. It tests each FindScope result and each learned constraint.

The query log is always on. Each record is
``[phase, stage, answer, |Y|, episode, source, cid]``.
The record also holds episodes, families, and this file's SHA-256.
One worker and a fixed solver seed are pinned at import. Set PYTHONHASHSEED
in the harness: CPMpy's variable sets still depend on that seed.

Usage::

    PYTHONHASHSEED=0 python3 famacq.py features --json-out features.json
    PYTHONHASHSEED=0 python3 famacq.py bacp8-count --ascent auto --check

Pickles can execute code. Read only trusted frozen targets.
"""

import argparse
import hashlib
import itertools
import json
import pickle
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import cpmpy as cp
from cpmpy.expressions.core import Expression
from cpmpy.expressions.variables import NegBoolView, _BoolVarImpl, _NumVarImpl
from cpmpy.solvers.solver_interface import ExitStatus
from cpmpy.transformations.get_variables import get_variables
from pycona import ActiveCAEnv, ConstraintOracle, Metrics, ProblemInstance, QuAcq
from pycona.find_constraint import FindC
from pycona.find_scope import FindScope
from pycona.query_generation import PQGen
from pycona.query_generation.qgen_obj import obj_max_viol
from pycona.utils import (
    check_value,
    get_con_subset,
    get_kappa,
    get_scope,
    restore_scope_values,
)

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
# The SHA-256 of the earlier implementation whose traces this file reproduces
# (not part of this package); each result records it.
REFERENCE_SHA256 = "3f281a913cf75898e510d8158650061714307e5598e1d729ed59a1c42a46c225"
OPEN, LEARNED, SET_ASIDE = "open", "learned", "set_aside"
SOLVER_WORKERS = 1
SOLVER_SEED = 0
AUTO_PRIOR = "sibling"
BOOL_KEYS = {
    "->": "implies",
    "->!": "implies_not",
    "!->!": "not_implies_not",
    "!->": "not_implies",
    "==": "equals",
}
ORD_KEYS = {"==", "!=", "<", "<="}
ORD_FLIP = {">": "<", ">=": "<="}
_ENTAILS_CACHE = {}


class Collapse(Exception):
    """No candidate in B explains the negative example."""


class Ambiguous(Exception):
    """Incomparable explanations remain. Keep the example in pending."""


class BudgetExhausted(Exception):
    """The query budget ends the run. L remains sound under A1."""


class SolverStopped(RuntimeError):
    """A deciding solve has no solution and no infeasibility proof (E)."""


def is_var(a):
    return isinstance(a, _NumVarImpl)


def is_bool(v):
    return isinstance(v, _BoolVarImpl) and (not isinstance(v, NegBoolView))


def pin_ortools():
    """Pin all CPMpy OR-Tools solves, including those inside pycona."""
    from cpmpy.solvers.ortools import CPM_ortools

    if getattr(CPM_ortools, "_famacq_pinned", False):
        return
    original = CPM_ortools.solve

    def solve(self, time_limit=None, assumptions=None, solution_callback=None, **kw):
        kw.pop("num_search_workers", None)
        kw["num_workers"] = SOLVER_WORKERS
        kw["random_seed"] = SOLVER_SEED
        return original(
            self,
            time_limit=time_limit,
            assumptions=assumptions,
            solution_callback=solution_callback,
            **kw,
        )

    CPM_ortools.solve = solve
    CPM_ortools._famacq_pinned = True


pin_ortools()


def _solve(model, **kw):
    return model.solve(
        solver="ortools", **{**kw, "num_workers": SOLVER_WORKERS, "random_seed": SOLVER_SEED}
    )


def solve_exact(model, **kw):
    """Read a solver stop as an error, never as infeasibility (premise E).

    A feasible result suffices for a witness. The anchor solve also requires
    an optimal result because its statistic defines the offer.
    """
    found = _solve(model, **kw)
    status = model.status().exitstatus
    if found:
        return True
    if status != ExitStatus.UNSATISFIABLE:
        raise SolverStopped(f"no solution and no proof of it ({status.name})")
    return False


def entails(c, d):
    """Test c entails d by an exact solve. The cache is local to one run."""
    key = (str(c), str(d))
    hit = _ENTAILS_CACHE.get(key)
    if hit is None:
        hit = _ENTAILS_CACHE[key] = not solve_exact(cp.Model([c, ~cp.all([d])]))
    return hit


def strictly_weaker(c, ref):
    return entails(ref, c) and (not entails(c, ref))


def consequences_of(ref, pool):
    """Filter with one model of ref, then test each strict consequence."""
    if not solve_exact(cp.Model([ref])):
        return []
    maybe = [c for c in pool if check_value(c) is not False]
    return [c for c in maybe if strictly_weaker(c, ref)]


def relation_of(c):
    args = getattr(c, "args", None)
    if args is None or len(args) != 2:
        return None
    a0, a1 = args
    name = c.name
    if all(isinstance(a, (_BoolVarImpl, NegBoolView)) for a in (a0, a1)):
        if isinstance(a0, NegBoolView):
            name, a0 = ("!" + name, a0._bv)
        if isinstance(a1, NegBoolView):
            name, a1 = (name + "!", a1._bv)
        key = BOOL_KEYS.get(name)
    elif is_var(a0) and is_var(a1):
        key = ORD_FLIP.get(name, name)
        if key != name:
            a0, a1 = (a1, a0)
        if key not in ORD_KEYS:
            key = None
    else:
        return None
    if key is None:
        return None
    if key in ("equals", "==", "!=") and a0.name > a1.name:
        a0, a1 = (a1, a0)
    return (a0, a1, key)


def bool_pair(u, v):
    """The five Boolean pair candidates.

    ``v -> ~u`` is not a candidate: it is the clause ``~u | ~v`` of ``u -> ~v``.
    """
    return [u.implies(v), v.implies(u), u.implies(~v), (~u).implies(v), u == v]


def ord_pair(u, v):
    """The four integer pair candidates, in a fixed order."""
    return [u == v, u != v, u < v, v < u]


def build_pairwise_bias(variables, distance=False):
    """Materialise the pair language and the two Boolean unary candidates."""
    if distance:
        raise ValueError("distance constraints are outside this learner's language")
    bias = []
    for u, v in itertools.combinations(variables, 2):
        if is_bool(u) and is_bool(v):
            bias += bool_pair(u, v)
        elif not is_bool(u) and not is_bool(v):
            bias += ord_pair(u, v)
    for v in variables:
        if is_bool(v):
            bias += [(~v).implies(v), v.implies(~v)]
    return bias


# 1. The family schema and its two instances (Table 1 operations and hooks).


class MonotoneCountFamily:
    """The interval of alive bounds for [g ->] sigma(S) op k.

    Subclasses supply the statistic, its extremes, its expression, and the
    floor set. Applicability and the indicator axis complete the six hooks.
    """

    kind = None

    @classmethod
    def applies_to(cls, vars_, guarded=False):
        return True

    @classmethod
    def conds(cls, bias, vars_):
        return [None]

    @classmethod
    def min_scope(cls, guarded):
        return 2

    def __init__(self, bias, guard, names, cond, op):
        self.guard, self.names, self.cond, self.op = (guard, names, cond, op)
        self.gvar = bias.var(guard) if guard is not None else None
        self.vars = [bias.var(n) for n in names]
        floor, ceiling = self.extremes()
        self.floor = floor
        self.lo, self.hi = (floor + 1, ceiling) if op == ">=" else (floor, ceiling - 1)
        self.learned = False
        self._exprs = {}
        self.registered = set()

    def extremes(self):
        raise NotImplementedError

    def statistic(self, vals):
        raise NotImplementedError

    def total(self):
        raise NotImplementedError

    def floor_names(self):
        raise NotImplementedError

    def _shape(self):
        raise NotImplementedError

    def body(self, k):
        t = self.total()
        return t >= k if self.op == ">=" else t <= k

    @property
    def cid(self):
        return (self.kind, self.guard, self.names, self.cond, self.op)

    @property
    def dead(self):
        return self.lo > self.hi

    def count(self, vals):
        """Return sigma(e[S]), or None if e does not cover an active guard."""
        if self.guard is not None and (not vals.get(self.guard)):
            return None
        if any(n not in vals for n in self.names):
            return None
        return self.statistic(vals)

    def observe(self, vals):
        """Refute each bound violated by a positive e[Y] (lem:elimination)."""
        m = self.count(vals)
        if m is None:
            return
        if self.op == ">=":
            self.hi = min(self.hi, m)
        else:
            self.lo = max(self.lo, m)

    def refute(self, k):
        """A *yes* refuted F(k). Remove k and each stronger bound."""
        if self.op == ">=":
            self.hi = min(self.hi, k - 1)
        else:
            self.lo = max(self.lo, k + 1)

    def learn(self, k):
        """F(k) entered L. Keep only strictly stronger bounds open."""
        self.learned = True
        if self.op == ">=":
            self.lo = max(self.lo, k + 1)
        else:
            self.hi = min(self.hi, k - 1)

    def weakest(self):
        """Return the weakest alive bound for the query view."""
        return None if self.dead else self.lo if self.op == ">=" else self.hi

    def weakest_violated(self, vals):
        """Return the alive bound with the smallest violation margin."""
        m = self.count(vals)
        if m is None:
            return None
        k = m + 1 if self.op == ">=" else m - 1
        return k if self.lo <= k <= self.hi else None

    def expr(self, k):
        e = self._exprs.get(k)
        if e is None:
            body = self.body(k)
            e = self._exprs[k] = body if self.gvar is None else self.gvar.implies(body)
        return e

    def __str__(self):
        g = "" if self.guard is None else f"{self.guard} -> "
        return f"{g}{self._shape()} over {list(self.names)} {self.op} k in [{self.lo},{self.hi}]"


class AggregateFamily(MonotoneCountFamily):
    """Boolean sums, or sums of [x = c] over one small integer domain."""

    kind = "sum"

    @classmethod
    def conds(cls, bias, vars_):
        if all(is_bool(v) for v in vars_):
            return [None]
        conds = []
        lbs, ubs = ({int(v.lb) for v in vars_}, {int(v.ub) for v in vars_})
        if len(lbs) == 1 and len(ubs) == 1 and (max(ubs) - min(lbs) < bias.max_cond):
            conds += list(range(min(lbs), max(ubs) + 1))
        return conds

    def _ind(self, v):
        return v if self.cond is None else v == self.cond

    def _ind_lb(self, v):
        return int(v.lb) if self.cond is None else 0

    def _ind_ub(self, v):
        return int(v.ub) if self.cond is None else 1

    def extremes(self):
        return (
            sum(self._ind_lb(v) for v in self.vars),
            sum(self._ind_ub(v) for v in self.vars),
        )

    def statistic(self, vals):
        if self.cond is None:
            return sum(int(vals[n]) for n in self.names)
        return sum(1 for n in self.names if vals[n] == self.cond)

    def total(self):
        return cp.sum([self._ind(v) for v in self.vars])

    def floor_names(self):
        return tuple(
            (n for n, v in zip(self.names, self.vars) if self._ind(v).value() == self._ind_lb(v))
        )

    def _shape(self):
        return f"sum {('x' if self.cond is None else f'[x=={self.cond}]')}"


class NValueFamily(MonotoneCountFamily):
    """Distinct-value counts. Decline Boolean and unguarded mixed scopes."""

    kind = "nvalue"

    @classmethod
    def applies_to(cls, vars_, guarded=False):
        if not guarded and any(is_bool(v) for v in vars_):
            return False
        return any(int(v.ub) - int(v.lb) > 1 for v in vars_)

    @classmethod
    def min_scope(cls, guarded):
        return 2 if guarded else 3

    def extremes(self):
        span = max(int(v.ub) for v in self.vars) - min(int(v.lb) for v in self.vars) + 1
        return (1, min(len(self.vars), span))

    def statistic(self, vals):
        return len({vals[n] for n in self.names})

    def total(self):
        return cp.NValue(self.vars)

    def floor_names(self):
        if any(v.value() is None for v in self.vars):
            return ()
        classes = defaultdict(list)
        for n, v in zip(self.names, self.vars):
            classes[int(v.value())].append(n)
        # A largest value class has the floor statistic 1. Break ties by value.
        return tuple(max(sorted(classes.items()), key=lambda kv: len(kv[1]))[1])

    def _shape(self):
        return "nvalue"


FAMILY_KINDS = (AggregateFamily, NValueFamily)


class ScopeFamily:
    """The declared vocabulary classes. No rule reads a target constraint."""

    def __init__(self, groups=(), scopes=()):
        self._items = []
        for guard, names in list(groups) + [(None, n) for n in scopes]:
            names = tuple(sorted(set(names) - {guard}))
            if len(names) >= 2 and (guard, names) not in self._items:
                self._items.append((guard, names))

    @classmethod
    def from_vocab(cls, variables, groups=(), scopes=()):
        """Declare Booleans, each integer domain class, all integers, and X."""
        names = [v.name for v in variables]
        bools = [
            v.name
            for v in variables
            if isinstance(v, _BoolVarImpl) and (not isinstance(v, NegBoolView))
        ]
        ints = [n for n in names if n not in set(bools)]
        classes = defaultdict(list)
        for v in variables:
            if v.name in set(bools):
                continue
            classes[int(v.lb), int(v.ub)].append(v.name)
        derived = []
        if len(bools) >= 3:
            derived.append(tuple(bools))
        for key in sorted(classes):
            if len(classes[key]) >= 3:
                derived.append(tuple(classes[key]))
        if len(ints) >= 3 and len(classes) > 1:
            derived.append(tuple(ints))
        if len(names) >= 3:
            derived.append(tuple(names))
        return cls(groups=groups, scopes=list(scopes) + derived)

    def add_guard_closure(self, variables):
        """Append the guarded splits of the declared classes; return them.

        It reads only (X, D) (the cross rule):
        first ``(g, I \\ {g})`` for each Boolean g of an unguarded class I,
        then ``(g, I)`` for each Boolean g of X and each unguarded class I
        that holds only integers. A class with Booleans and integers (X)
        gets no cross split. Existing items keep their order.
        """
        by_name = {v.name: v for v in variables}
        names = tuple(sorted(by_name))
        booleans = sorted(n for n, v in by_name.items() if is_bool(v))
        base = list(self._items)
        known = set(base)
        # The learner already supplies (g, X \ {g}) for each Boolean g.
        known.update((g, tuple(n for n in names if n != g)) for g in booleans if len(names) >= 3)
        added = []

        def add(key):
            if len(key[1]) >= 2 and key not in known:
                known.add(key)
                added.append(key)

        unguarded = [scope for guard, scope in base if guard is None]
        for scope in unguarded:
            for g in scope:
                if g in booleans:
                    add((g, tuple(n for n in scope if n != g)))
        for scope in unguarded:
            if any(is_bool(by_name[n]) for n in scope):
                continue
            for g in booleans:
                add((g, tuple(scope)))
        self._items = base + added
        return added

    def items(self):
        return list(self._items)

    def __len__(self):
        return len(self._items)

    def report(self):
        return {"declared": len(self), "dropped_by_max_size": 0, "max_size": 0}


# 2. The materialised binary list and lazy family view.


class SweepState:
    """State of the stop-time sweep (app:sweep).

    ``closed`` maps a job to the largest arity bound at which its solve
    returned ⊥. ``level`` is the current bound of the deepening. The
    ``deadline`` is read only between two solves, so each deciding solve
    still has no time limit (E). ``n_known`` counts encoding hits that the
    family refutes; each one voids the certificate.
    """

    def __init__(self):
        self.on = False
        self.deepen = True
        self.arity = 0  # fixed bound; 0 = none
        self.level = 0
        self.deadline = None
        self.out_of_time = False
        self.t0 = time.monotonic()
        self.level_times = []
        self.closed = {}
        self.cursor = 0
        self.n_known = 0
        self.n_item_hits = 0
        self.n_push = 0
        self.n_push_optimal = 0
        self.push_time = 0.0


class FamilyBias:
    """B as fixed candidates, intervals, and E+."""

    def __init__(self, bias, variables, verbose=0, max_cond=12, scope_family=None):
        self._variables = list(variables)
        self._vars = {v.name: v for v in variables}
        self.verbose = verbose
        self.max_cond = max_cond
        self.scope_family = scope_family
        self._declared = scope_family.items() if scope_family else []
        self.kinds = list(FAMILY_KINDS)
        self.stage = 1
        self._offered = []
        self.families = {}
        self.positives = []
        self.proposals = []
        self._anchors, self._anchor_mark = [], None
        self._promoted, self._promoted_set = [], set()
        self._mined = []  # Items from the >= floor rule only.
        self.n_shrunk_items = 0
        self._items_dirty = False
        self.n_ge_fallback = 0
        self._scope_cache, self._reg = {}, {}
        # One state object, shared by the stage copies of B (``copy``).
        self.sweep = SweepState()
        # Preserve the full-view order of the earlier implementation without an adjacency
        # structure: source order, first occurrence of a destination, relation.
        rank = {n: i for i, n in enumerate(self._vars)}
        first = {}
        self.binary = []
        for c in bias:
            u, v, key = relation_of(c)
            pair = (u.name, v.name)
            first.setdefault(pair, len(first))
            self.binary.append(
                {
                    "expr": c,
                    "status": OPEN,
                    "scope": frozenset(pair),
                    "key": (u.name, v.name, key),
                    "order": (rank[u.name], first[pair]),
                }
            )
        self.binary.sort(key=lambda entry: entry["order"])
        self.initial_size = len(self)

    def var(self, name):
        return self._vars[name]

    def __iter__(self):
        yield from (entry["expr"] for entry in self.binary if entry["status"] == OPEN)
        yield from self.proposals
        for extra in self._offered:
            yield from extra

    def __len__(self):
        return sum(1 for _ in self)

    def pairwise_in(self, Y, include_implicit=False):
        """The open fixed candidates on Y, with set-aside members on request."""
        names = frozenset(v.name for v in Y)
        alive = {OPEN, SET_ASIDE} if include_implicit else {OPEN}
        entries = [
            entry for entry in self.binary if entry["scope"] <= names and entry["status"] in alive
        ]
        # The earlier implementation's small-scope view iterates a set of names. Keep that
        # order with a flat list, so FindC receives the same Delta under a
        # fixed PYTHONHASHSEED. The full view keeps the vocabulary order.
        selected = set(n for n in names if n in self._vars)  # noqa: C401 (order of the earlier implementation)
        rank = {n: i for i, n in enumerate(selected)}
        source_rank = (
            rank
            if 2 * len(selected) < len(self._vars)
            else {n: i for i, n in enumerate(self._vars)}
        )
        # The earlier implementation applies the same short-view rule to destinations.
        # Count distinct destinations from the list; store no adjacency.
        counts, previous = defaultdict(int), None
        for entry in self.binary:
            pair = entry["key"][:2]
            if pair != previous:
                counts[pair[0]] += 1
                previous = pair
        entries.sort(
            key=lambda entry: (
                source_rank[entry["key"][0]],
                rank[entry["key"][1]]
                if 2 * len(selected) < counts[entry["key"][0]]
                else entry["order"][1],
            )
        )
        return [entry["expr"] for entry in entries]

    def status_counts(self):
        counts = defaultdict(int)
        for entry in self.binary:
            counts[entry["status"]] += 1
        counts["families"] = len(self.families)
        counts["families_open"] = sum(not f.dead for f in self.families.values())
        for kind in self.kinds:
            fs = [f for f in self.families.values() if f.kind == kind.kind]
            if fs:
                counts[f"open_{kind.kind}"] = sum(not f.dead for f in fs)
        return dict(counts)

    @contextmanager
    def offering(self, extra):
        self._offered.append(list(extra))
        try:
            yield
        finally:
            self._offered.pop()

    def family(self, kind, guard, names, cond, op):
        """Initialise a late family from E+ (membership proposition)."""
        cid = (kind.kind, guard, tuple(names), cond, op)
        fam = self.families.get(cid)
        if fam is None:
            fam = self.families[cid] = kind(self, guard, tuple(names), cond, op)
            for vals in self.positives:
                fam.observe(vals)
        return fam

    def _kinds_for(self, guard, names):
        vars_ = [self.var(n) for n in names]
        live = [
            kind
            for kind in self.kinds
            if len(names) >= kind.min_scope(guard is not None)
            and kind.applies_to(vars_, guarded=guard is not None)
        ]
        conds = {kind: kind.conds(self, vars_) for kind in live}
        for kind in live:
            if None in conds[kind]:
                yield (kind, None)
        for kind in live:
            for cond in conds[kind]:
                if cond is not None:
                    yield (kind, cond)

    def _families_for(self, names):
        key = tuple(sorted(names))
        cached = self._scope_cache.get(key)
        if cached is None:
            cached = [self.family(*spec) for spec in self._family_specs(key)]
            self._scope_cache[key] = cached
        return cached

    def _family_specs(self, names):
        """All family splits over exactly S, in the order of the earlier implementation.

        The plain guarded <= sum is outside Gamma. Its unguarded counterpart
        otherwise creates incomparable explanations for the same negative.
        """
        key = tuple(sorted(names))
        splits = [(None, key)]
        splits += [(g, tuple(n for n in key if n != g)) for g in key if is_bool(self.var(g))]
        for guard, rest in splits:
            for kind, cond in self._kinds_for(guard, rest):
                for op in (">=", "<="):
                    if (
                        guard is not None
                        and op == "<="
                        and (kind.kind == AggregateFamily.kind)
                        and (cond is None)
                    ):
                        continue
                    yield (kind, guard, rest, cond, op)

    def _alive(self, fam):
        return not fam.dead

    def families_in(self, Y, include_implicit=False):
        """Offer weakest violated members on Y and promote their scope."""
        if len(Y) < 3:
            return []
        vals = {v.name: v.value() for v in Y}
        if any(v is None for v in vals.values()):
            return []
        out = []
        for fam in self._families_for([v.name for v in Y]):
            if not self._alive(fam):
                continue
            k = fam.weakest_violated(vals)
            if k is not None:
                out.append(self.materialize(fam, k))
        if out:
            key = frozenset(v.name for v in Y)
            if key not in self._promoted_set:
                self._promoted_set.add(key)
                self._promoted.append(tuple(sorted(v.name for v in Y)))
        return out

    def materialize(self, fam, k):
        e = fam.expr(k)
        if k not in fam.registered:
            fam.registered.add(k)
            self._reg[str(e)] = (fam, k)
        return e

    def lookup(self, c):
        return self._reg.get(str(c))

    def _reduce_anchors(self, cl):
        """Refresh anchors by the three rules of lem:offer.

        Take one (kind, indicator) tuple per item per pass. A <= offer stays
        on its scope. A >= offer uses the floor set, or sigma_min + 1.
        Merge duplicate families with the stronger cap. There is no anchor cap.
        """
        jobs = []
        for guard, names in self._declared:
            items = [(guard, names, kind, cond) for kind, cond in self._kinds_for(guard, names)]
            if items:
                jobs.append(items)
        for _, guard, names in self._guarded_patterns():
            items = [(guard, names, kind, cond) for kind, cond in self._kinds_for(guard, names)]
            if items:
                jobs.append(items)
        for names in self._promoted:
            items = [(None, names, kind, cond) for kind, cond in self._kinds_for(None, names)]
            if items:
                jobs.append(items)
        for guard, names in self._mined:
            items = [(guard, names, kind, cond) for kind, cond in self._kinds_for(guard, names)]
            if items:
                jobs.append(items)
        anchors = {}

        def accept(fam, cap):
            hit = anchors.get(fam.cid)
            if hit is None:
                anchors[fam.cid] = [fam, cap]
            elif cap is not None:
                old = hit[1]
                hit[1] = cap if old is None else min(old, cap) if fam.op == "<=" else max(old, cap)

        for row in itertools.zip_longest(*jobs):
            for job in row:
                if job is None:
                    continue
                guard, names, kind, cond = job
                base = list(cl) + ([self.var(guard)] if guard is not None else [])
                for op in (">=", "<="):
                    probe = self.family(kind, guard, names, cond, op)
                    total = probe.total()
                    if not self._anchor_optimum(probe, total, base):
                        continue
                    if op == "<=":
                        fam, cap = (probe, int(total.value()) - 1)
                        if cap < fam.lo:
                            continue
                    else:
                        smin = int(total.value())
                        free = probe.floor_names()
                        fam = None
                        if len(free) >= max(2, kind.min_scope(guard is not None)):
                            shrunk = self.family(kind, guard, free, cond, op)
                            if self._alive(shrunk):
                                fam, cap = (shrunk, None)
                                # Keep the earlier implementation's limit on new floor items.
                                # This is not a cap on anchors or current items.
                                if free != tuple(names) and len(self._mined) < 200:
                                    key = (guard, tuple(free))
                                    known = set(self._items())
                                    if key not in known:
                                        self._mined.append(key)
                                        self.n_shrunk_items += 1
                                        self._items_dirty = True
                        if fam is None:
                            fam, cap = (probe, smin + 1)
                            if cap > fam.hi:
                                continue
                            self.n_ge_fallback += 1
                    if self._alive(fam):
                        accept(fam, cap)
        return [tuple(a) for a in anchors.values()]

    def _items(self):
        out = [(g, tuple(sorted(n))) for g, n in self._declared]
        out += [(g, tuple(sorted(n))) for _, g, n in self._guarded_patterns()]
        out += [(None, tuple(n)) for n in self._promoted]
        out += list(self._mined)
        return list(dict.fromkeys(out))

    def candidates_in(self, Y, include_implicit=False):
        return self.pairwise_in(Y, include_implicit) + self.families_in(Y, include_implicit)

    def still_possible(self, c):
        hit = self.lookup(c)
        if hit is not None:
            fam, k = hit
            return fam.lo <= k <= fam.hi
        key = self._binary_key(c)
        return key is None or any(entry["key"] == key for entry in self.binary)

    @staticmethod
    def _binary_key(c):
        rel = relation_of(c)
        if rel is None:
            return None
        u, v, key = rel
        return u.name, v.name, key

    def _anchor_optimum(self, probe, total, base):
        """The earlier implementation's fresh exact anchor solve, with no memo."""
        m = cp.Model(base)
        m.maximize(total) if probe.op == "<=" else m.minimize(total)
        found = solve_exact(m)
        if found and m.status().exitstatus != ExitStatus.OPTIMAL:
            raise SolverStopped("the anchor solve did not prove its optimum")
        return found

    def _guarded_patterns(self):
        """X and its Boolean guard splits. The legacy label is internal."""
        names = list(self._vars)
        out = [("global", None, names)]
        for g in names:
            if is_bool(self.var(g)):
                rest = tuple(n for n in names if n != g)
                if len(rest) >= 2:
                    out.append(("global+guard", g, rest))
        return out

    def refresh(self, cl, time_limit=None):
        """RefreshProposals with the <= cap and the >= floor/fallback."""
        self.proposals = []
        if self.stage < 2:
            return
        mark = (len(cl), len(self._promoted), len(self._mined))
        if self._anchor_mark != mark:
            self._anchor_mark = mark
            self._anchors = self._reduce_anchors(cl)
        for fam, cap in self._anchors:
            if not self._alive(fam):
                continue
            k = fam.weakest()
            if k is None:
                continue
            if cap is not None:
                k = min(k, cap) if fam.op == "<=" else max(k, cap)
            if fam.lo <= k <= fam.hi:
                self.proposals.append(self.materialize(fam, k))

    def record_positive(self, Y):
        """Append e[Y] to E+ and apply observe to each family."""
        vals = {v.name: v.value() for v in Y}
        if any(v is None for v in vals.values()):
            return
        self.positives.append(vals)
        for fam in self.families.values():
            fam.observe(vals)

    def remove_from_bias(self, C):
        """Remove only candidates refuted by a *yes*."""
        if isinstance(C, Expression):
            C = [C]
        for c in C:
            hit = self.lookup(c)
            if hit is not None:
                hit[0].refute(hit[1])
            else:
                key = self._binary_key(c)
                self.binary = [entry for entry in self.binary if entry["key"] != key]

    def mark_as_implicit(self, C):
        """Keep binary candidates open, as in the earlier implementation with deferral.

        A negative answer does not refute a satisfied candidate. The default
        earlier implementation disables set-aside when deferred attribution is active.
        """
        return

    def mark_as_learned(self, C):
        if isinstance(C, Expression):
            C = [C]
        for c in C:
            hit = self.lookup(c)
            if hit is not None:
                hit[0].learn(hit[1])
            else:
                key = self._binary_key(c)
                for entry in self.binary:
                    if entry["key"] == key:
                        entry["status"] = LEARNED

    # The stop-time sweep (app:sweep; off unless learn(sweep=True)).

    def sweep_job_scopes(self):
        """``(guard, frozenset(names))`` of each sweep job, for evaluation."""
        return {(g, frozenset(n)) for g, n, *_ in self._global_jobs()}

    def _global_jobs(self):
        """The jobs of app:sweep: one universe for each guard, kind and indicator.

        * plain sums: all Booleans ``B``; ``(g, B minus g)`` for ``>=``;
        * indicator sums: for each shared domain ``D`` with fewer than
          ``max_cond`` values, the integers ``I_D`` (with ``B`` if ``D = {0, 1}``),
          unguarded and under each Boolean guard, both ops;
        * NValue: all integers, unguarded; ``(g, X minus g)`` for each guard.

        Each family member of the language has its scope inside one job with
        the same guard, kind and indicator. ``_member_cons`` restricts the
        selected scope to the language.
        """
        names = sorted(self._vars)
        bools = [n for n in names if is_bool(self.var(n))]
        ints = [n for n in names if not is_bool(self.var(n))]
        classes = defaultdict(list)
        for n in ints:
            v = self.var(n)
            classes[int(v.lb), int(v.ub)].append(n)
        jobs = []
        if AggregateFamily in self.kinds:
            if bools:
                jobs += [(None, tuple(bools), AggregateFamily, None, op) for op in (">=", "<=")]
                jobs += [
                    (g, tuple(b for b in bools if b != g), AggregateFamily, None, ">=")
                    for g in bools
                ]
            for (lb, ub), cls in sorted(classes.items()):
                if ub - lb >= self.max_cond:
                    continue
                if (lb, ub) == (0, 1):
                    cls = sorted(cls + bools)  # 0/1 integers share the indicator axis
                for cond in range(lb, ub + 1):
                    for guard in [None] + bools:
                        rest = tuple(n for n in cls if n != guard)
                        jobs += [(guard, rest, AggregateFamily, cond, op) for op in (">=", "<=")]
        if NValueFamily in self.kinds:
            if ints:
                jobs += [(None, tuple(ints), NValueFamily, None, op) for op in (">=", "<=")]
            if any(int(self.var(n).ub) - int(self.var(n).lb) > 1 for n in ints):
                for g in bools:
                    rest = tuple(n for n in names if n != g)
                    jobs += [(g, rest, NValueFamily, None, op) for op in (">=", "<=")]
        return [
            j
            for j in jobs
            if len(j[1]) >= max(j[2].min_scope(j[0] is not None), 2 if j[0] is not None else 3)
        ]

    @staticmethod
    def _job_arity(job):
        return len(job[1]) + (job[0] is not None)

    def sweep_top_arity(self):
        """The largest job arity: a bound at or above it is vacuous."""
        return max((self._job_arity(j) for j in self._global_jobs()), default=0)

    def _member_cons(self, kind, guard, cond, op, names, xs, z, bound):
        """The four conditions of app:sweep and the arity bound on ``(z, k)`` and ``e``.

        The constraints exclude ``e in sol(L)`` and the guard. Returns
        ``(constraints, k)``, or None if the job has no scope of the language.
        """
        need = max(kind.min_scope(guard is not None), 2 if guard is not None else 3)
        cons = [cp.sum(z) >= need]
        if bound:
            cons.append(cp.sum(z) + (guard is not None) <= bound)  # the guard counts
        if kind is NValueFamily:
            # The ceiling min(|z|, span of the domains of z) is encoded for z.
            lo_all = min(int(x.lb) for x in xs)
            hi_all = max(int(x.ub) for x in xs)
            values = list(range(lo_all, hi_all + 1))
            sig = cp.sum([cp.any([zi & (x == b) for zi, x in zip(z, xs)]) for b in values])
            top = cp.max([zi * int(x.ub) + (1 - zi) * lo_all for zi, x in zip(z, xs)])
            bot = cp.min([zi * int(x.lb) + (1 - zi) * hi_all for zi, x in zip(z, xs)])
            floor, ceil = 1, cp.min([cp.sum(z), top - bot + 1])
            wide = [zi for zi, x in zip(z, xs) if int(x.ub) - int(x.lb) > 1]
            if not wide:
                return None
            cons.append(cp.sum(wide) >= 1)
        else:
            if cond is not None and any(is_bool(x) for x in xs):
                # All-Boolean scopes have no indicator axis: z needs an integer.
                cons.append(cp.sum([zi for zi, x in zip(z, xs) if not is_bool(x)]) >= 1)
            ind = (lambda x: x) if cond is None else (lambda x: x == cond)
            lbi = (lambda x: int(x.lb)) if cond is None else (lambda x: 0)
            ubi = (lambda x: int(x.ub)) if cond is None else (lambda x: 1)
            sig = cp.sum([zi * ind(x) for zi, x in zip(z, xs)])
            floor = cp.sum([zi * lbi(x) for zi, x in zip(z, xs)])
            ceil = cp.sum([zi * ubi(x) for zi, x in zip(z, xs)])
        big = sum(int(x.ub) - int(x.lb) + 1 for x in xs) + len(xs) + 2
        k = cp.intvar(-big, big, name="_k")
        if op == ">=":
            cons += [sig <= k - 1, k >= floor + 1, k <= ceil]
        else:
            cons += [sig >= k + 1, k >= floor, k <= ceil - 1]
        # Alive: each positive that covers z (with the guard true) satisfies F_z(k).
        for p in self.positives:
            if guard is not None and not p.get(guard):
                continue
            if kind is NValueFamily:
                sp = cp.sum(
                    [
                        cp.any([zi for zi, n in zip(z, names) if p.get(n) == b] or [False])
                        for b in values
                    ]
                )
            else:
                sp = cp.sum(
                    [
                        zi * (int(p[n]) if cond is None else int(p[n] == cond))
                        for zi, n in zip(z, names)
                        if n in p
                    ]
                    or [0]
                )
            ok = (sp >= k) if op == ">=" else (sp <= k)
            out = [zi for zi, n in zip(z, names) if n not in p]
            cons.append(ok if not out else (cp.sum(out) == 0).implies(ok))
        return cons, k

    def _sweep_one(self, job, base, exclude, push, bound):
        """One exact solve over scope selectors ``z`` in the job's universe.

        A solution is a sub-scope ``z``, a bound ``k`` and an example ``s`` of
        ``base`` such that ``s`` violates an alive ``F_z(k)``. Returns
        ``(names of z, k, {name: value} of s)``, or None for ⊥ (premise E).
        """
        guard, names, kind, cond, op = job
        xs = [self.var(n) for n in names]
        z = [cp.boolvar(name=f"_z{i}") for i in range(len(xs))]
        built = self._member_cons(kind, guard, cond, op, names, xs, z, bound)
        if built is None:
            return None
        member, k = built
        cons = list(base) + member + ([self.var(guard)] if guard is not None else [])
        for scope in exclude:
            cons.append(cp.any([zi != (n in scope) for zi, n in zip(z, names)]))
        model = cp.Model(cons)
        if not solve_exact(model):
            return None

        def read():
            scope = tuple(sorted(n for zi, n in zip(z, names) if zi.value()))
            values = {v.name: v.value() for v in get_variables(list(base) + xs)}
            return scope, int(k.value()), values

        hit = read()
        if push:
            # Push the example to the extreme of the universe's statistic: a
            # *yes* then refutes the members over many sub-scopes at once. The
            # first solve decided ⊥, so this one only chooses among solutions,
            # and a time limit is safe here.
            if kind is NValueFamily:
                lo_all = min(int(x.lb) for x in xs)
                hi_all = max(int(x.ub) for x in xs)
                whole = cp.sum([cp.any([x == b for x in xs]) for b in range(lo_all, hi_all + 1)])
            elif cond is None:
                whole = cp.sum(xs)
            else:
                whole = cp.sum([x == cond for x in xs])
            model.maximize(whole) if op == "<=" else model.minimize(whole)
            t = time.monotonic()
            found = _solve(model, time_limit=push)
            self.sweep.push_time += time.monotonic() - t
            self.sweep.n_push += 1
            self.sweep.n_push_optimal += model.status().exitstatus == ExitStatus.OPTIMAL
            if found:
                hit = read()
        return hit

    def sweep_witness(self, base, push=2):
        """The first sweep solution, or None when each job is closed.

        Returns ``(family, k, values)``: an alive member ``F_z(k)`` and an
        example of ``base`` that violates it. A job is closed at a bound when
        its solve returned ⊥ there. A ⊥ stays ⊥ (app:sweep), so a None holds
        for the current state (thm:sweep). With deepening, a ⊥ pass at level
        ``r`` closes ``r``, and the pass repeats at ``r + 1`` up to the largest
        job arity. Past the deadline (only between solves) the call returns
        None and the current level stays open.
        """
        jobs = self._global_jobs()
        st = self.sweep
        if not jobs:
            return None
        if not st.deepen:
            return self._sweep_pass(jobs, base, push, st.arity)
        top = max(self._job_arity(j) for j in jobs)
        st.level = max(st.level, 3)
        while True:
            hit = self._sweep_pass(jobs, base, push, st.level)
            if hit is not None or st.out_of_time:
                return hit
            if not st.level_times or st.level_times[-1][0] != st.level:
                # The first close of a level. Later stops pass over it with no
                # solve: its jobs stay closed (app:sweep).
                st.level_times.append((st.level, round(time.monotonic() - st.t0, 2)))
                if self.verbose:
                    # The anytime certificate in the log: a run that a wall
                    # limit kills still shows its closed level (thm:level).
                    print(
                        f"  sweep: level {st.level} of {top} closed at"
                        f" {st.level_times[-1][1]:.1f}s",
                        flush=True,
                    )
            if st.level >= top:
                return None
            st.level += 1
            st.cursor = 0

    def _sweep_pass(self, jobs, base, push, bound):
        """One cycle over the open jobs from the cursor; the first hit, or
        None when each job is closed at ``bound`` (0 = no bound)."""
        st = self.sweep
        start = st.cursor % len(jobs)
        for i in range(len(jobs)):
            idx = (start + i) % len(jobs)
            job = jobs[idx]
            need = min(bound, self._job_arity(job)) if bound else self._job_arity(job)
            if st.closed.get(job, 0) >= need:
                continue
            if st.deadline is not None and time.monotonic() > st.deadline:
                st.out_of_time = True
                return None
            guard, names, kind, cond, op = job
            exclude = []
            while len(exclude) <= 5:
                hit = self._sweep_one(job, base, exclude, push, bound)
                if hit is None:
                    if not exclude:
                        st.closed[job] = need  # ⊥ on the current state
                    break
                scope, k, values = hit
                fam = self.family(kind, guard, scope, cond, op)
                if fam.dead or not fam.lo <= k <= fam.hi:
                    # The family disagrees with the encoding: exclude the
                    # scope. ``n_known > 0`` voids the certificate.
                    st.n_known += 1
                    exclude.append(set(scope))
                    continue
                if (guard, scope) in self._items():
                    st.n_item_hits += 1  # asked anyway
                st.cursor = idx
                return fam, k, values
        return None

    def sweep_closed_arity(self):
        """The largest ``r`` such that each job is closed at ``min(r, a_J)``.

        The premise of Theorems 4 and 5, read from the closed jobs: a sweep
        that never ran certifies nothing. 0 if level 3 is open.
        """
        jobs = self._global_jobs()
        r = 0
        for cand in range(3, self.sweep_top_arity() + 1):
            if any(self.sweep.closed.get(j, 0) < min(cand, self._job_arity(j)) for j in jobs):
                break
            r = cand
        return r

    def sweep_reopened(self, base):
        """Tripwire of app:sweep (a ⊥ stays ⊥): closed jobs with a solution on ``base`` (must be 0)."""
        return sum(
            self._sweep_one(job, base, [], 0, need) is not None
            for job, need in self.sweep.closed.items()
        )

    def copy(self):
        new = object.__new__(FamilyBias)
        new.__dict__.update(self.__dict__)
        new.binary = [dict(entry) for entry in self.binary]
        new._offered = []
        new.proposals = list(self.proposals)
        # PyCONA copies B between stages. E+ and intervals remain shared.
        return new


# 3. FindC with weakest explanations and deferred attribution.


class FamilyFindC(FindC):
    """FindC for non-normalised B. Learn only what the evidence forces."""

    def generate_findc_query(self, L, delta):
        """Confirm pycona's negative solve result with its status (E)."""
        found = super().generate_findc_query(L, delta)
        if found is not False:
            return found
        sat = sum([c for c in delta])
        if solve_exact(cp.Model(list(L) + [sat < len(delta), sat > 0])):
            raise SolverStopped("FindC found no example, but one exists")
        return False

    def run(self, scope):
        assert self.ca is not None
        scope = list(scope)
        bias = self.ca.instance.bias
        delta = [c for c in bias.candidates_in(scope) if check_value(c) is False]
        explanations = [
            c for c in bias.candidates_in(scope, include_implicit=True) if check_value(c) is False
        ]
        if self.ca.verbose >= 3:
            print(
                f"  FindC on {[v.name for v in scope]}: {len(delta)} candidate(s), {len(explanations)} possible explanation(s)"
            )
        if len(delta) == 0:
            raise Collapse(f"no candidate in B for scope {[v.name for v in scope]}")
        if len(delta) == 1:
            return self._commit(delta[0], explanations, scope)
        sub_cl = get_con_subset(self.ca.instance.cl, scope)
        scope_values = [x.value() for x in scope]
        while True:
            if self.generate_findc_query(sub_cl, delta) is False:
                if len(delta) == 0:
                    raise Collapse(f"no candidate left for scope {[v.name for v in scope]}")
                restore_scope_values(scope, scope_values)
                return self._commit(delta[0], explanations, scope)
            self.ca.metrics.increase_findc_queries()
            if self.ca.ask_membership_query(scope):
                self.ca.remove_from_bias([c for c in explanations if check_value(c) is False])
                explanations = [c for c in explanations if check_value(c) is not False]
                delta = [c for c in delta if check_value(c) is not False]
                explanations = [c for c in explanations if bias.still_possible(c)]
                delta = [c for c in delta if bias.still_possible(c)]
            else:
                self.ca.instance.bias.mark_as_implicit(
                    [c for c in delta if check_value(c) is not False]
                )
                delta = [c for c in delta if check_value(c) is False]

    def _commit(self, chosen, explanations, scope):
        """Descend to a weakest explanation. Never learn from a tie."""
        bias = self.ca.instance.bias
        explanations = [c for c in explanations if bias.still_possible(c)]
        if not bias.still_possible(chosen):
            raise Collapse(f"candidate refuted while searching scope {[v.name for v in scope]}")
        best = self._weakest(chosen, explanations, scope)
        if getattr(self.ca, "defer_ambiguous", False):
            values = [x.value() for x in scope]
            resolved = self._resolve_ambiguous(best, explanations, scope, values)
            restore_scope_values(scope, values)
            if resolved is not None:
                return resolved
            rival = next(
                (
                    c
                    for c in explanations
                    if c is not best and (not entails(c, best)) and (not entails(best, c))
                ),
                None,
            )
            restore_scope_values(scope, values)
            if rival is not None:
                raise Ambiguous(
                    f"{best} and {rival} both explain scope {[v.name for v in scope]} and neither is weaker"
                )
        return best

    def _resolve_ambiguous(self, best, explanations, scope, e_values):
        """Ask discriminators. A new negative pool needs the minimal-rejection test (proof of thm:sound).

        A *yes* refutes rivals. A *no* supplies its own pool, not evidence
        for one member of the old pool. Test a new pool before a return.
        """
        bias = self.ca.instance.bias
        pool = [c for c in explanations if bias.still_possible(c)]
        if not pool:
            raise Collapse(
                f"every explanation refuted while resolving the tie on scope {[v.name for v in scope]}"
            )
        sub_cl = get_con_subset(self.ca.instance.cl, scope)
        seen = list(pool)
        balance = None
        scope_names = tuple(sorted(v.name for v in scope))
        agg_conds = set()
        for c in pool:
            hit = bias.lookup(c)
            if hit is None or hit[0].kind != AggregateFamily.kind:
                continue
            if hit[0].names != scope_names:
                continue
            agg_conds.add(hit[0].cond)
        if len(agg_conds) >= 2 and all(c is not None for c in agg_conds):
            bconds = [
                c
                for c in AggregateFamily.conds(bias, [bias.var(n) for n in scope_names])
                if c is not None
            ]
            if len(bconds) >= 2:
                balance = [
                    bias.family(AggregateFamily, None, scope_names, c, "<=").total() for c in bconds
                ]
        cap = len(bias.candidates_in(scope, include_implicit=True)) + 1
        visited = set()
        moved_q = None
        for _ in range(cap):
            pool = [c for c in pool if bias.still_possible(c)]
            seen = [c for c in seen if bias.still_possible(c)]
            if not pool:
                raise Collapse(
                    f"every explanation refuted while resolving the tie on scope {[v.name for v in scope]}"
                )
            state = frozenset(str(c) for c in pool)
            if state in visited:
                return self._resolve_cross_cond(pool, scope)
            visited.add(state)
            if len(pool) == 1:
                if (
                    moved_q is not None
                    and len(scope) >= 3
                    and (not self._minimal_rejection(scope, moved_q, e_values))
                ):
                    return None
                return pool[0]
            best = self._weakest(pool[0], pool, scope)
            rivals = [
                c
                for c in pool
                if c is not best and (not entails(c, best)) and (not entails(best, c))
            ]
            if not rivals:
                if moved_q is None:
                    return None
                if len(get_scope(best)) != len(scope):
                    return None
                if len(scope) >= 3 and (not self._minimal_rejection(scope, moved_q, e_values)):
                    return None
                return best
            discriminator = None
            for rival in rivals:
                bhit = bias.lookup(best)
                rhit = bias.lookup(rival)
                same_family = (
                    bhit is not None
                    and rhit is not None
                    and (bhit[0].kind == rhit[0].kind)
                    and (bhit[0].guard == rhit[0].guard)
                    and (bhit[0].names == rhit[0].names)
                    and (bhit[0].cond == rhit[0].cond)
                    and (bhit[0].op != rhit[0].op)
                )
                if same_family:
                    le, ge = (best, rival) if bhit[0].op == "<=" else (rival, best)
                    order = ((ge, le), (le, ge))
                else:
                    order = ((rival, best), (best, rival))
                for i, (viol, keep) in enumerate(order):
                    m = cp.Model(list(sub_cl) + [keep, ~cp.all([viol])])
                    others = [c for c in seen if c is not keep and c is not viol]
                    if same_family and i == 0:
                        m.minimize(bias.lookup(ge)[0].total())
                    elif balance is not None:
                        m.maximize(cp.min(balance) * 100 - cp.max(balance))
                    elif others:
                        m.maximize(cp.sum([c for c in others]))
                    lim = (
                        {"max_deterministic_time": 1.0}
                        if same_family and i == 0 or balance is not None or others
                        else {}
                    )
                    if solve_exact(m, **lim):
                        discriminator = m
                        break
                if discriminator is not None:
                    break
            if discriminator is None:
                return self._resolve_cross_cond(pool, scope)
            self.ca.metrics.increase_findc_queries()
            if self.ca.ask_membership_query(scope):
                self.ca.remove_from_bias([c for c in pool if check_value(c) is False])
                for x, val in zip(scope, e_values):
                    x._value = val
                pool = [c for c in pool if bias.still_possible(c)]
            else:
                nxt = [
                    c
                    for c in bias.candidates_in(scope, include_implicit=True)
                    if check_value(c) is False and bias.still_possible(c)
                ]
                q_values = [x.value() for x in scope]
                for x, val in zip(scope, e_values):
                    x._value = val
                if nxt:
                    pool = nxt
                    moved_q = q_values
                    seen = list(dict.fromkeys(seen + nxt))
            if not pool:
                raise Collapse(
                    f"every explanation refuted while resolving the tie on scope {[v.name for v in scope]}"
                )
        return self._resolve_cross_cond(pool, scope)

    def _minimal_rejection(self, scope, q_values, e_values):
        """Test each drop-one projection of a new negative (proof of thm:sound)."""
        bias = self.ca.instance.bias
        old_phase = getattr(self.ca, "_phase", None)
        if old_phase is not None:
            self.ca._phase = "minimal"
        try:
            for y in scope:
                rest = [x for x in scope if x is not y]
                for x, val in zip(scope, q_values):
                    x._value = val
                self.ca.metrics.increase_findc_queries()
                if not self.ca.ask_membership_query(rest):
                    return False
                self.ca.remove_from_bias(get_kappa(bias, rest))
            return True
        finally:
            if old_phase is not None:
                self.ca._phase = old_phase
            for x, val in zip(scope, e_values):
                x._value = val

    def _resolve_cross_cond(self, pool, scope):
        """Probe an indicator capacity boundary after a discriminator cycle.

        Balance the other indicators. Learn a singleton only after the
        boundary negative passes the minimal-rejection test.
        """
        bias = self.ca.instance.bias
        if bias.stage < 2:
            return None
        names = tuple(sorted(v.name for v in scope))
        le_member = None
        le_fam = None
        for c in pool:
            hit = bias.lookup(c)
            if hit is None or hit[0].kind != AggregateFamily.kind:
                continue
            if hit[0].names != names:
                continue
            if hit[0].op == "<=":
                if le_member is not None:
                    return None
                le_member, le_fam = (c, hit[0])
        if le_member is None:
            return None
        vars_ = [bias.var(n) for n in names]
        conds = [c for c in AggregateFamily.conds(bias, vars_) if c is not None]
        if len(conds) < 2 or le_fam.cond is None:
            return None
        sub_cl = get_con_subset(self.ca.instance.cl, scope)
        counts = [bias.family(AggregateFamily, None, names, c, "<=").total() for c in conds]
        values = [v.value() for v in scope]
        m = cp.Model(list(sub_cl) + [le_fam.total() == le_fam.lo + 1])
        m.maximize(cp.min(counts) * 100 - cp.max(counts))
        if not solve_exact(m):
            return None
        self.ca.metrics.increase_findc_queries()
        if self.ca.ask_membership_query(scope):
            self.ca.remove_from_bias([c for c in pool if check_value(c) is False])
            for v, val in zip(scope, values):
                v._value = val
            return None
        nxt = [
            c
            for c in bias.candidates_in(scope, include_implicit=True)
            if check_value(c) is False and bias.still_possible(c)
        ]
        y_values = [v.value() for v in scope]
        for v, val in zip(scope, values):
            v._value = val
        if len(nxt) == 1:
            if not self._minimal_rejection(scope, y_values, values):
                return None
            return nxt[0]
        le2 = None
        ge2 = []
        for c in nxt:
            hit = bias.lookup(c)
            if hit is None or hit[0].kind != AggregateFamily.kind:
                continue
            if hit[0].names != names:
                continue
            if hit[0].op == "<=":
                if le2 is not None:
                    return None
                le2 = c
            else:
                ge2.append(c)
        if le2 is None:
            return None
        for rival in ge2:
            m2 = cp.Model(list(sub_cl) + [le2, ~cp.all([rival])])
            m2.maximize(cp.min(counts) * 100 - cp.max(counts))
            if not solve_exact(m2):
                continue
            self.ca.metrics.increase_findc_queries()
            if self.ca.ask_membership_query(scope):
                self.ca.remove_from_bias([c for c in nxt if check_value(c) is False])
                for v, val in zip(scope, values):
                    v._value = val
                nxt = [c for c in nxt if bias.still_possible(c)]
                if len(nxt) == 1:
                    if not self._minimal_rejection(scope, y_values, values):
                        return None
                    return nxt[0]
                return None
            for v, val in zip(scope, values):
                v._value = val
        return None

    def _weakest(self, chosen, explanations, scope):
        """Descend by strict entailment, then restore the negative example."""
        values = [x.value() for x in scope]
        weaker = consequences_of(chosen, explanations)
        best = chosen
        improved = True
        while improved:
            improved = False
            for c in weaker:
                if strictly_weaker(c, best):
                    best, improved = (c, True)
        for x, v in zip(scope, values):
            x._value = v
        if best is not chosen and self.ca.verbose >= 3:
            print(f"    weakened {chosen} to {best}")
        return best


FINDC_CLASS = FamilyFindC


# 4. PQGen, the exact stop, and optional ascent auto.


class FamilyQGen(PQGen):
    """PQGen with family proposals and the exact stop test (E), (Q)."""

    def __init__(
        self, ca_env=None, *, objective_function=obj_max_viol, time_limit=1, blimit=100000
    ):
        super().__init__(
            ca_env, objective_function=objective_function, time_limit=time_limit, blimit=blimit
        )
        self.ascent = False
        self.ascent_stats = {
            "clean": 0,
            "exact": 0,
            "any": 0,
            "none": 0,
            "stage1_in_range": 0,
            "stage1_stock": 0,
        }
        self._auto_seen = {}
        self._auto_on = set()
        self._auto_off = set()
        self.n_sweep_queries = 0
        self.sweep_time = 0.0

    def generate(self, X=None):
        inst = self.env.instance
        self.env.resolve_pending()
        inst.bias.refresh(inst.cl, time_limit=self.time_limit)
        saved = inst.cl
        inst.cl = list(saved) + list(self.env.collapse_guards) + list(self.env.pending_guards)
        self._src = None
        try:
            if self.ascent:
                y = self._generate_ascent(X)
                if y:
                    self._mark_src(self._src or ("ascent", None))
                    return y
            y = super().generate(X)
            src = "stock"
            if not y:
                # Keep L[Y] non-empty. The second solve must see the all-zero
                # example that pycona's artificial sum(Y) >= 1 can hide (Q).
                inst.cl = inst.cl + [v >= v.lb for v in inst.X]
                y = super().generate(X)
                src = "stock_taut"
            if not y and inst.bias.sweep.on and inst.bias.stage >= 2:
                y = self._sweep_query()
                src = "sweep"
            if not y:
                self._confirm_stop(X)
            else:
                self._mark_src((src, None))
            return y
        finally:
            inst.cl = saved

    def _mark_src(self, src):
        if getattr(self.env, "qlog", None) is not None:
            self.env._qsrc = src

    def _sweep_query(self):
        """The sweep's example as a complete query, with its member offered.

        The member goes into the proposals, so FindScope and FindC see a
        candidate that the example violates. The next refresh drops it.
        """
        inst = self.env.instance
        t = time.monotonic()
        hit = inst.bias.sweep_witness(inst.cl)
        self.sweep_time += time.monotonic() - t
        if hit is None:
            return []
        fam, k, values = hit
        inst.bias.proposals.append(inst.bias.materialize(fam, k))
        for v in inst.X:
            if values.get(v.name) is not None:
                v._value = values[v.name]
        self.n_sweep_queries += 1
        return list(inst.X)

    def _confirm_stop(self, X=None):
        """Prove that L and the exclusion clauses cannot violate the view."""
        inst = self.env.instance
        B = get_con_subset(inst.bias, inst.X if X is None else X)
        if B and solve_exact(cp.Model(list(inst.cl) + [~cp.all(B)])):
            raise SolverStopped("PQGen stopped, but an example violates the view")

    ASCENT_DET_TIME = 2.0

    def _generate_ascent(self, X=None):
        """Choose an example one step outside E+'s range (app:bacp).

        First keep other families in range. Then prefer that range by an
        objective. Finally permit any violation. A failure returns to PQGen.
        """
        inst = self.env.instance
        bias = inst.bias
        if bias.stage < 2:
            return self._stage1_in_range(X)
        live = []
        for fam, cap in bias._anchors:
            if not bias._alive(fam):
                continue
            weak = fam.weakest()
            if cap is not None:
                weak = min(weak, cap) if fam.op == "<=" else max(weak, cap)
            if fam.lo <= weak <= fam.hi:
                live.append((fam, weak))
        if not live:
            return set()
        base = list(inst.cl) + [v >= v.lb for v in inst.X]

        def in_range(f):
            body = f.total() <= f.lo if f.op == "<=" else f.total() >= f.hi
            return body if f.gvar is None else f.gvar.implies(body)

        def unobserved(f):
            if f.op == "<=":
                return f.lo <= f.floor
            return f.hi >= f.extremes()[1]

        live.sort(key=lambda fw: (unobserved(fw[0]), fw[0].op != "<="))
        if self.ascent == "auto":
            prior = self._auto_prior(bias)
            climb = [f for f, w in live if self._auto_ascend(f, w, prior)]
        else:
            climb = [f for f, _ in live]
        live = [f for f, _ in live]
        if not climb:
            return set()
        for fam in climb:
            if fam.op == "<=":
                k, exact = (fam.lo, fam.total() == fam.lo + 1)
            else:
                k, exact = (fam.hi, fam.total() == fam.hi - 1)
            guard = [] if fam.gvar is None else [fam.gvar]
            keep = [in_range(f) for f in live if f is not fam]
            for tag, cons, soft in (
                ("clean", [exact] + keep, False),
                ("exact", [exact], True),
                ("any", [~fam.expr(k)], True),
            ):
                m = cp.Model(base + guard + cons)
                if soft and keep:
                    obj = cp.sum(keep)
                    m.maximize(obj)
                if _solve(m, max_deterministic_time=self.ASCENT_DET_TIME):
                    self.ascent_stats[tag] += 1
                    self._src = (f"ascent:{tag}", fam.cid)
                    return list(inst.X)
        self.ascent_stats["none"] += 1
        return set()

    def _auto_prior(self, bias):
        """Estimate true-family frequency from learned siblings, not T."""
        t = n = 0
        sib = {}
        for cid in self._auto_seen:
            fam = bias.families.get(cid)
            if fam is None:
                continue
            n += 1
            t += fam.learned
            s = sib.setdefault(self._sib_key(fam), {})
            s[cid] = fam.learned
        glob = (t + 1) / (n + 2)
        if AUTO_PRIOR == "global":
            return lambda fam: glob

        def prior(fam):
            s = sib.get(self._sib_key(fam), {})
            ts = sum((v for c, v in s.items() if c != fam.cid))
            ns = sum(1 for c in s if c != fam.cid)
            return (ts + 2 * glob) / (ns + 2)

        return prior

    @staticmethod
    def _sib_key(fam):
        return (fam.kind, fam.guard, fam.names, fam.op)

    def _auto_ascend(self, fam, weak, prior):
        """Select ascent when its expected cost is lower (app:bacp)."""
        g = weak - fam.lo + 1 if fam.op == "<=" else fam.hi - weak + 1
        g0 = self._auto_seen.setdefault(fam.cid, g)
        if g > g0:
            g0 = self._auto_seen[fam.cid] = g
        if fam.learned:
            p = 1.0
        else:
            q = prior(fam)
            p = q * g / (q * g + (1 - q) * g0)
        c = 2 * (len(fam.names) + (fam.guard is not None))
        on = g >= 2 and 1 - p < p * ((c - 1) / 2 + 1 / g)
        (self._auto_on if on else self._auto_off).add(fam.cid)
        return on

    def _stage1_in_range(self, X=None):
        """Prefer E+'s range on promoted scopes; retain the stock stop."""
        inst = self.env.instance
        bias = inst.bias
        keep = []
        prior = self._auto_prior(bias) if self.ascent == "auto" else None
        for key in bias._promoted:
            if len(key) < 3:
                continue
            for f in bias._families_for(key):
                if bias._alive(f) and (prior is None or self._auto_ascend(f, f.weakest(), prior)):
                    body = f.total() <= f.lo if f.op == "<=" else f.total() >= f.hi
                    keep.append(body if f.gvar is None else f.gvar.implies(body))
        if not keep:
            return set()
        saved = inst.cl
        inst.cl = list(saved) + keep
        try:
            y = PQGen.generate(self, X)
        finally:
            inst.cl = saved
        self.ascent_stats["stage1_in_range" if y else "stage1_stock"] += 1
        if y:
            self._src = ("stage1_in_range", None)
        return y


# 5. The explicit environment and the log of ASK(e[Y]).


class AnswerLog:
    """The oracle answers, as bit sets over (variable, value) items.

    Under Def. 1, ``ASK(f[Z]) = yes`` gives *yes* for each projection of f[Z],
    and ``ASK(g[W]) = no`` gives *no* for each q[Y] with q[W] = g[W]. These
    two rules give each answer that the log determines when the language of T
    is unknown. They use no premise on T and no state of B.
    """

    def __init__(self):
        self.n_pos = self.n_neg = 0
        self.pos_item = {}  # (name, value) -> bit set of positives with it
        self.neg_item = {}  # (name, value) -> bit set of negatives with it
        self.neg_var = {}  # name -> bit set of negatives that assign it

    def add(self, q, answer):
        if answer:
            bit, self.n_pos = (1 << self.n_pos, self.n_pos + 1)
            for item in q.items():
                self.pos_item[item] = self.pos_item.get(item, 0) | bit
        else:
            bit, self.n_neg = (1 << self.n_neg, self.n_neg + 1)
            for name, val in q.items():
                self.neg_item[name, val] = self.neg_item.get((name, val), 0) | bit
                self.neg_var[name] = self.neg_var.get(name, 0) | bit

    def deduce(self, q):
        """True if a positive contains q, False if q contains a negative, else None."""
        if self.n_pos and q:
            common = -1
            for item in q.items():
                common &= self.pos_item.get(item, 0)
                if not common:
                    break
            if common:
                return True
        if self.n_neg:
            # A negative is outside q if it assigns a variable that q does not
            # assign, or assigns a variable of q another value.
            outside = 0
            for name, mask in self.neg_var.items():
                if name in q:
                    outside |= mask & ~self.neg_item.get((name, q[name]), 0)
                else:
                    outside |= mask
            if ((1 << self.n_neg) - 1) & ~outside:
                return False
        return None


class FamilyEnv(ActiveCAEnv):
    """The stock environment with E+, the answer log, and ResolvePending."""

    def __init__(self, time_limit=1, max_queries=0, ascent=False):
        super().__init__(
            qgen=FamilyQGen(time_limit=time_limit),
            find_scope=FindScope(),
            findc=FamilyFindC(time_limit=time_limit),
        )
        self.qgen.ascent = ascent
        self.n_positive = self.n_negative = 0
        self.max_queries = max_queries
        self.max_blocked = 200
        self.defer_ambiguous = True
        self.collapse_guards, self.pending_guards = [], []
        self.collapses, self.pending = [], []
        self.n_resolved = 0
        self._phase = "other"
        self.phase_queries = {}
        self.answers = AnswerLog()
        self.deduce = True
        self.phase_deduced = {}
        self.qlog, self.qlog_episodes, self.deduced_log = [], {}, []
        self._episode = 0
        self._qsrc = None
        self._in_resolve = False
        self.on_learn = None  # Evaluation-only --check callback.
        self.check_scope = None
        self._pending_mark = None

    def ask_membership_query(self, Y=None):
        if Y is None:
            Y = sorted(self.instance.X, key=lambda v: v.name)
        else:
            Y = sorted(Y, key=lambda v: v.name)
        if self.verbose >= 3:
            shown = " ".join(f"{v.name}={v.value()}" for v in Y)
            print(f"  Q{self.metrics.membership_queries_count}: {shown}", end=" -> ")
        missing = [v for v in Y if v.value() is None]
        if missing:
            m = cp.Model(list(self.instance.cl))
            for v in Y:
                if v.value() is not None:
                    m += v == v.value()
            if solve_exact(m):
                for v in missing:
                    v._value = int(v.value())
        q = None
        if all(v.value() is not None for v in Y):
            q = {v.name: int(v.value()) for v in Y}
            answer = self.answers.deduce(q) if self.deduce else None
            if answer is not None:
                # Not an oracle query: no count, no E+ entry (f[Z] holds it).
                self.phase_deduced[self._phase] = self.phase_deduced.get(self._phase, 0) + 1
                self.deduced_log.append([len(self.qlog)] + self._qrecord(Y, answer))
                if self.verbose >= 3:
                    print("YES" if answer else "NO", "(deduced)")
                self.last_answer = answer
                return answer
        old, self.verbose = (self.verbose, 0)
        answer = super().ask_membership_query(Y)
        self.verbose = old
        if q is not None:
            self.answers.add(q, answer)
        self.phase_queries[self._phase] = self.phase_queries.get(self._phase, 0) + 1
        if self.qlog is not None:
            self._log_query(Y, answer)
        if answer:
            self.n_positive += 1
            self.instance.bias.record_positive(Y)
        else:
            self.n_negative += 1
        if self.verbose >= 3:
            print("YES" if answer else "NO")
        if self.max_queries and self.metrics.membership_queries_count > self.max_queries:
            raise BudgetExhausted(f"{self.max_queries} queries")
        return answer

    def _log_query(self, Y, answer):
        self.qlog.append(self._qrecord(Y, answer))

    def _qrecord(self, Y, answer):
        """The qlog record of a query. A top-level *no* opens an episode."""
        stage = getattr(self.instance.bias, "stage", 0)
        src, cid = (None, None)
        if self._in_resolve:
            phase = "resolve"
        elif self._phase == "other" and self._qsrc is not None:
            phase = "top"
            src, cid = self._qsrc
            self._qsrc = None
            if not answer:
                self._episode += 1
                self.qlog_episodes[self._episode] = {
                    "stage": stage,
                    "src": src,
                    "Y": len(Y),
                    "S": [],
                    "out": [],
                }
        else:
            phase = self._phase
        ep = self._episode if phase != "top" or not answer else 0
        return [phase, stage, int(bool(answer)), len(Y), ep, src, None if cid is None else str(cid)]

    def _run_findc_impl(self, scope):
        scope = list(scope)
        values = [x.value() for x in scope]
        try:
            c = self.findc.run(scope)
        except Ambiguous as ex:
            restore_scope_values(scope, values)
            self.pending.append(
                ([v.name for v in scope], {v.name: values[i] for i, v in enumerate(scope)})
            )
            self.pending_guards.append(cp.any([v != val for v, val in zip(scope, values)]))
            if self.verbose >= 2:
                print(f"  deferred on {[v.name for v in scope]}: {ex}")
            return None
        except Exception as ex:
            if not isinstance(ex, Collapse) and "Collapse" not in str(ex):
                raise
            restore_scope_values(scope, values)
            self.collapses.append(
                ([v.name for v in scope], {v.name: values[i] for i, v in enumerate(scope)})
            )
            self.collapse_guards.append(cp.any([v != val for v, val in zip(scope, values)]))
            if self.verbose >= 2:
                print(f"  collapse on {[v.name for v in scope]}: {ex}")
            if len(self.collapses) > self.max_blocked:
                raise BudgetExhausted(f"{self.max_blocked} blocked examples")
            return None
        if c is not None:
            restore_scope_values(scope, values)
        return c

    def run_findc(self, scope):
        old, self._phase = (self._phase, "findc")
        n_pend, n_coll = (len(self.pending), len(self.collapses))
        c = None
        try:
            c = self._run_findc_impl(scope)
            return c
        finally:
            self._phase = old
            ep = self.qlog_episodes.get(self._episode)
            if self.qlog is not None and ep is not None:
                if c is not None:
                    out = f"learn{len(get_scope(c))}"
                elif len(self.collapses) > n_coll:
                    out = "collapse"
                elif len(self.pending) > n_pend:
                    out = "parked"
                else:
                    out = "none"
                ep["out"].append([len(list(scope)), out])

    def run_find_scope(self, Y):
        old, self._phase = (self._phase, "findscope")
        S = None
        try:
            S = super().run_find_scope(Y)
            if self.check_scope is not None:
                self.check_scope(S)
            return S
        finally:
            self._phase = old
            ep = self.qlog_episodes.get(self._episode)
            if self.qlog is not None and ep is not None and (S is not None):
                ep["S"].append(len(list(S)))

    def run_query_generation(self, Y=None):
        old, self._phase = (self._phase, "qgen")
        try:
            return super().run_query_generation(Y)
        finally:
            self._phase = old

    def resolve_pending(self):
        """ResolvePending to a fixpoint, with a separate query-log phase."""
        old, self._in_resolve = (self._in_resolve, True)
        try:
            return self._resolve_pending_impl()
        finally:
            self._in_resolve = old

    def _resolve_pending_impl(self):
        if not self.pending:
            return
        bias = self.instance.bias
        mark = (len(bias.positives), len(self.instance.cl))
        if mark == self._pending_mark:
            return
        self._pending_mark = mark
        progress = True
        while progress and self.pending:
            progress, still = (False, [])
            for names, vals in self.pending:
                scope = [bias.var(n) for n in names]
                for v in scope:
                    v._value = vals[v.name]
                if any(check_value(c) is False for c in get_con_subset(self.instance.cl, scope)):
                    continue
                # Each pending e[S] is a minimal rejection (lem:findscope), so its
                # answer stays *no*; only L can release it.
                pool = [
                    c
                    for c in bias.candidates_in(scope, include_implicit=True)
                    if check_value(c) is False and bias.still_possible(c)
                ]
                if not pool:
                    self.collapses.append((names, vals))
                    continue
                for v in scope:
                    v._value = vals[v.name]
                best = min(pool, key=str)
                improved = True
                while improved:
                    improved = False
                    for c in pool:
                        if strictly_weaker(c, best):
                            best, improved = (c, True)
                rival = next(
                    (
                        c
                        for c in pool
                        if c is not best and (not entails(c, best)) and (not entails(best, c))
                    ),
                    None,
                )
                if rival is not None:
                    best = self._least_under_cl(pool, scope)
                    if best is None:
                        still.append((names, vals))
                        continue
                self.add_to_cl(best)
                self.n_resolved += 1
                progress = True
            self.pending = still

    def _least_under_cl(self, pool, scope):
        """Find b with L[S] and p entailing b for each p in the pool.

        Prefer a member over all of S. Under A1, lem:pool and sound L make
        this rule sound even when no discriminator can separate the rivals.
        """
        sub_cl = list(get_con_subset(self.instance.cl, scope))
        values = [x.value() for x in scope]
        order = sorted(pool, key=lambda c: (len(get_scope(c)) != len(scope), str(c)))
        try:
            for b in order:
                if all(
                    m is b or not solve_exact(cp.Model(sub_cl + [m, ~cp.all([b])])) for m in pool
                ):
                    return b
            return None
        finally:
            for x, v in zip(scope, values):
                x._value = v

    def remove_from_bias(self, C):
        if isinstance(C, Expression):
            C = [C]
        self.instance.bias.remove_from_bias(C)

    def add_to_cl(self, C):
        if C is None:
            return
        if isinstance(C, Expression):
            C = [C]
        if self.verbose >= 2:
            print(f"  learned: {[str(c) for c in C]}")
        self.instance.cl.extend(C)
        self.instance.bias.mark_as_learned(C)
        self.metrics.cl += len(C)
        if self.on_learn is not None:
            self.on_learn()


ENV_CLASS = FamilyEnv


def build_env(*, max_queries=0, qgen_time_limit=1.0, ascent=False):
    """Give stock QuAcq its explicit PQGen, FindScope, and FindC components."""
    return FamilyEnv(time_limit=qgen_time_limit, max_queries=max_queries, ascent=ascent)


class FamilyInstance(ProblemInstance):
    """Keep the bias when QuAcq starts a stage with an empty view."""

    def construct_bias(self, X=None):
        return


# 6. Evaluation boundary, two stages, result record, and frozen input.


def audit(learned, target):
    """Final evaluation only: missed T, false L, and consistency of L."""
    consistent = bool(solve_exact(cp.Model(list(learned)))) if learned else True
    missing = (
        [c for c in target if solve_exact(cp.Model(list(learned) + [~cp.all([c])]))]
        if consistent
        else list(target)
    )
    spurious = [c for c in learned if solve_exact(cp.Model(list(target) + [~cp.all([c])]))]
    return (missing, spurious, consistent)


def _target_item(c):
    if getattr(c, "name", None) == "->":
        g, body = c.args
        if is_bool(g):
            return (g.name, frozenset(v.name for v in get_variables(body)))
    return (None, frozenset(v.name for v in get_variables(c)))


def _as_scope_family(scopes, variables, guard_closure="cross"):
    """Return the scope family; the guard closure applies to ``"auto"`` only."""
    if scopes is None or isinstance(scopes, ScopeFamily):
        return scopes
    if isinstance(scopes, str):
        if scopes != "auto":
            raise ValueError(f"unknown scope declaration: {scopes!r}")
        family = ScopeFamily.from_vocab(variables)
        if guard_closure == "cross":
            family.add_guard_closure(variables)
        return family
    if isinstance(scopes, dict):
        return ScopeFamily(**scopes)
    return ScopeFamily(
        groups=[(g, n) for g, n in scopes if g is not None],
        scopes=[n for g, n in scopes if g is None],
    )


def learn(
    name,
    variables,
    target,
    verbose=3,
    max_queries=0,
    *,
    scopes="auto",
    ascent=False,
    check=False,
    verify=True,
    max_cond=12,
    qgen_time_limit=1.0,
    deduce=True,
    print_missing=True,
    sweep=False,
    sweep_arity="auto",
    sweep_budget=0,
    guard_closure="cross",
    **kw,
):
    """Learn L from ASK(e[Y]); return the trace and a final audit against T.

    ``check`` reads T during acquisition for evaluation only. It adds no query.
    ``verify`` controls the final audit. Neither result selects an example.
    Completeness is relative to the items of the final view (thm:complete).

    ``sweep`` adds the stop-time sweep (app:sweep): when PQGen finds no
    example in stage 2, an exact solve over scope selectors looks for an
    alive member over any sub-scope of a job that L does not entail. The
    stop then certifies Gamma (thm:sweep). ``sweep_arity="auto"`` deepens the
    arity bound from 3 (thm:level; same queries, the closed level is visible),
    an integer ``r`` fixes it (thm:level), and 0 removes it. ``sweep_budget``
    (seconds, 0 = none, the default) ends the deepening between two solves;
    the run is then certified up to its closed level.

    ``guard_closure="cross"`` (the default) adds the guarded splits of the
    declared classes to ``scopes="auto"`` (``ScopeFamily.add_guard_closure``);
    ``"none"`` gives the items of hash ``a10da459``. A ``ScopeFamily`` or an
    item list passes unchanged.
    """
    if kw.pop("scope_sources", "nodetect") != "nodetect":
        raise ValueError("only scope_sources='nodetect' is supported")
    if kw:
        raise TypeError(f"unsupported learn options: {', '.join(sorted(kw))}")
    if ascent not in (False, "auto"):
        raise ValueError("ascent must be False or 'auto'")
    if sweep_arity != "auto" and (not isinstance(sweep_arity, int) or sweep_arity < 0):
        raise ValueError("sweep_arity must be 'auto' or a non-negative integer")
    if sweep_budget and sweep_arity != "auto":
        raise ValueError("sweep_budget needs sweep_arity='auto'")
    if guard_closure not in ("cross", "none"):
        raise ValueError("guard_closure must be 'cross' or 'none'")
    variables, target = list(variables), list(target)
    if len({v.name for v in variables}) != len(variables):
        raise ValueError("the vocabulary needs distinct variable names")
    # A caller can learn several vocabularies in one process. A string alone
    # does not identify the domains across those vocabularies.
    _ENTAILS_CACHE.clear()
    bias = FamilyBias(
        build_pairwise_bias(variables),
        variables,
        verbose=verbose,
        max_cond=max_cond,
        scope_family=_as_scope_family(scopes, variables, guard_closure),
    )
    instance = FamilyInstance(variables=variables, bias=bias, name=name)
    oracle = ConstraintOracle(list(target))
    metrics = Metrics()
    env = build_env(max_queries=max_queries, qgen_time_limit=qgen_time_limit, ascent=ascent)
    env.deduce = deduce
    st = bias.sweep
    st.on = bool(sweep)
    st.deepen = sweep_arity == "auto"
    st.arity = 0 if st.deepen else sweep_arity
    checks = {"scopes": 0, "learned": 0}
    check_time = [0.0]
    hooks = []
    if check:
        # Evaluation boundary. These callbacks have no result for the learner.
        def check_scope(S):
            S = list(S)

            def answer(Y):
                return all(check_value(c) is not False for c in get_con_subset(target, Y))

            assert not answer(S), "FindScope returned a positive scope"
            for y in S:
                assert answer([v for v in S if v is not y]), "FindScope result is not minimal"
            checks["scopes"] += 1

        def check_learned():
            t = time.monotonic()
            saved = [(v, v.value()) for v in variables]
            try:
                for c in env.instance.cl[checks["learned"] :]:
                    assert not solve_exact(cp.Model(target + [~cp.all([c])])), (
                        f"T does not entail {c}"
                    )
                    checks["learned"] += 1
            finally:
                for v, val in saved:
                    v._value = val
                check_time[0] += time.monotonic() - t

        env.check_scope = check_scope
        hooks.append(check_learned)

    # #Q_A of QuAcq2 (Table 3): the queries until L first entails T. The rest,
    # up to #Q_C, is the cost of the certificate. Evaluation only: it reads T,
    # runs only under ``verify``, and its time is not in ``time``.
    first_equiv = {}
    if verify:
        target_all = cp.all(target) if target else None

        def on_equiv():
            if first_equiv or target_all is None:
                return
            t = time.monotonic()
            saved = [(v, v.value()) for v in variables]
            try:
                if not solve_exact(cp.Model(list(env.instance.cl) + [~target_all])):
                    first_equiv["queries"] = metrics.membership_queries_count
                    first_equiv["time"] = round(t - t0 - check_time[0], 3)
            finally:
                for v, val in saved:
                    v._value = val
                check_time[0] += time.monotonic() - t

        hooks.append(on_equiv)
    if hooks:

        def on_learn():
            for hook in hooks:
                hook()

        env.on_learn = on_learn

    t0 = time.monotonic()
    st.t0 = t0
    if st.on and st.deepen and sweep_budget:
        st.deadline = t0 + sweep_budget
    stopped = None
    no_proposals = False
    for stage in (1, 2):
        instance.bias.stage = stage
        if stage > 1:
            instance.bias.refresh(instance.cl)
            no_proposals = not instance.bias.proposals
            # The sweep runs only in stage 2: without it, there is no certificate.
            if no_proposals and not st.on:
                break
        try:
            instance = QuAcq(ca_env=env).learn(
                instance=instance, oracle=oracle, verbose=verbose, metrics=metrics
            )
        except BudgetExhausted as ex:
            stopped, instance = str(ex), env.instance
            break
    try:
        while True:
            env.instance = instance
            env._pending_mark = None
            n_cl = len(instance.cl)
            env.resolve_pending()
            if stopped is not None:
                break
            moved = 0
            if instance.bias.stage >= 2:
                before = {str(p) for p in instance.bias.proposals}
                instance.bias._anchor_mark = None
                instance.bias.refresh(instance.cl)
                moved += {str(p) for p in instance.bias.proposals} != before
                if instance.bias._items_dirty:
                    instance.bias._items_dirty = False
                    moved += 1
            if len(instance.cl) == n_cl and not moved:
                break
            instance = QuAcq(ca_env=env).learn(
                instance=instance, oracle=oracle, verbose=verbose, metrics=metrics
            )
    except BudgetExhausted as ex:
        stopped, instance = str(ex), env.instance
    elapsed = time.monotonic() - t0 - check_time[0]
    learned, bias = list(instance.cl), instance.bias
    # The certificate (Theorems 4 and 5), from the run's own state: a sweep
    # stop in stage 2, nothing pending, no collapse, no budget stop, no
    # excluded job, and no closed job that has a solution on the final state
    # (the tripwire of app:sweep, outside ``time``). It reads no target.
    top = bias.sweep_top_arity() if st.on else 0
    closed_arity = bias.sweep_closed_arity() if st.on else 0
    t_reopen = time.monotonic()
    reopened = (
        bias.sweep_reopened(
            list(instance.cl) + list(env.collapse_guards) + list(env.pending_guards)
        )
        if st.on
        else 0
    )
    reopen_time = time.monotonic() - t_reopen
    certified = bool(
        st.on
        and stopped is None
        and bias.stage >= 2
        and not env.pending
        and not env.collapses
        and st.n_known == 0
        and reopened == 0
        and (closed_arity >= 3 or top < 3)
    )
    qsizes = [(q[3], bool(q[2])) for q in env.qlog]

    def mean_size(answer=None):
        ns = [n for n, a in qsizes if answer is None or a == answer]
        return round(sum(ns) / len(ns), 1) if ns else None

    result = {
        "model": name,
        "findc": "FamilyFindC",
        "findscope": "FindScope",
        "families": [k.kind for k in bias.kinds],
        "variables": len(variables),
        "target": len(target),
        "bias_size": bias.initial_size,
        "queries": metrics.membership_queries_count,
        "queries_positive": env.n_positive,
        "queries_negative": env.n_negative,
        "phase_queries": env.phase_queries,
        "deduce": deduce,
        "deduced": len(env.deduced_log),
        "phase_deduced": env.phase_deduced,
        "deduced_log": env.deduced_log,
        "qlog": env.qlog,
        "qlog_episodes": env.qlog_episodes,
        "qlog_families": {
            str(cid): [f.kind, f.op, len(f.names), f.gvar is not None, bool(f.learned)]
            for cid, f in bias.families.items()
        },
        "query_size_mean": mean_size(),
        "query_size_positive_mean": mean_size(True),
        "query_size_negative_mean": mean_size(False),
        "n_learned": len(learned),
        "learned": [str(c) for c in learned],
        "collapses": len(env.collapses),
        "resolved": env.n_resolved,
        "pending": len(env.pending),
        "pending_examples": [{"scope": list(ns), "values": dict(vs)} for ns, vs in env.pending],
        "collapse_examples": [{"scope": list(ns), "values": dict(vs)} for ns, vs in env.collapses],
        "stopped": stopped,
        "time": round(elapsed, 3),
        "ge_fallbacks": bias.n_ge_fallback,
        "ascent": ascent,
        "ascent_stats": (
            dict(
                env.qgen.ascent_stats,
                auto_on=len(env.qgen._auto_on),
                auto_off=len(env.qgen._auto_off - env.qgen._auto_on),
            )
            if ascent
            else None
        ),
        "scope_sources": "nodetect",
        "mined_items": len(bias._mined),
        "shrunk_items": bias.n_shrunk_items,
        "stage2_no_proposals": no_proposals,
        "proved_options": True,
        "sweep": st.on,
        "sweep_arity": sweep_arity if st.on else None,
        "sweep_budget": sweep_budget if st.on else None,
        "certified": certified,
        "certified_arity": closed_arity if certified else 0,
        "certified_full": certified and closed_arity >= top,
        "sweep_top_arity": top,
        "sweep_out_of_time": st.out_of_time,
        "sweep_known": st.n_known,
        "sweep_item_hits": st.n_item_hits,
        "sweep_queries": env.qgen.n_sweep_queries,
        "sweep_time": round(env.qgen.sweep_time, 2),
        "sweep_push_solves": st.n_push,
        "sweep_push_optimal": st.n_push_optimal,
        "sweep_push_time": round(st.push_time, 2),
        "sweep_level_times": st.level_times,
        "sweep_reopened": reopened,
        "sweep_reopen_time": round(reopen_time, 2),
        "queries_to_equiv": first_equiv.get("queries"),
        "time_to_equiv": first_equiv.get("time"),
        "check": check,
        "checks": checks,
        "script_sha256": SCRIPT_SHA256,
        "reference_sha256": REFERENCE_SHA256,
        "missing": None,
        "spurious": None,
        "consistent": None,
    }
    result["items_complete"] = bool(stopped is None and not env.pending and not env.collapses)
    if bias.scope_family is not None:
        result["declared_scopes"] = bias.scope_family.report()
        result["declared_items"] = [[g, list(n)] for g, n in bias.scope_family.items()]
        result["declared_scope_source"] = "auto" if isinstance(scopes, str) else "object"
    result["guard_closure"] = guard_closure if isinstance(scopes, str) else "object"
    if verify:
        missing, spurious, consistent = audit(learned, target)
        result.update(
            missing=[str(c) for c in missing],
            spurious=[str(c) for c in spurious],
            consistent=consistent,
        )
        anchored = {(g, frozenset(ns)) for g, ns in bias._items()}
        declared = {(g, frozenset(ns)) for g, ns in bias._declared}
        nary = [(c, _target_item(c)) for c in target]
        nary = [(c, it) for c, it in nary if len(it[1]) + (it[0] is not None) >= 3]
        uncovered = [str(c) for c, it in nary if it not in anchored]
        decl_uncovered = [str(c) for c, it in nary if it not in declared]
        result.update(
            nary_target=len(nary),
            nary_covered=len(nary) - len(uncovered),
            nary_uncovered=uncovered,
            declared_covered=len(nary) - len(decl_uncovered),
            declared_uncovered=decl_uncovered,
        )
        if st.on:
            # The claim of thm:sweep (evaluation only): T members whose scope lies
            # in a job with the same guard, up to the certified arity. Two
            # reasons to be outside it stay apart: no job (a gap of the jobs of app:sweep if it
            # ever excuses a miss), or an arity above the certified bound.
            jobs = bias.sweep_job_scopes()
            bound = result["certified_arity"]
            nojob = [
                str(c) for c, (g, sc) in nary if not any(jg == g and sc <= jn for jg, jn in jobs)
            ]
            over = [str(c) for c, (g, sc) in nary if len(sc) + (g is not None) > bound]
            outside = sorted(set(nojob) | set(over))
            arities = [len(get_variables(c)) for c in target]
            result.update(
                sweep_outside_nojob=nojob,
                sweep_outside_arity=over,
                sweep_outside=outside,
                missing_nojob=[c for c in result["missing"] if c in nojob],
                claim_violations=[
                    c for c in result["missing"] if certified and c not in set(outside)
                ],
                target_max_arity=max(arities, default=0),
            )
    if verbose:
        print(f"{name}: {len(learned)} learned, {result['queries']} queries, {elapsed:.3f}s")
        print(f"  pending={len(env.pending)}, collapses={len(env.collapses)}, stopped={stopped}")
        if st.on:
            print(
                f"  sweep: {env.qgen.n_sweep_queries} queries, certified={certified}"
                f" (arity {result['certified_arity']} of {top}), #Q_A={first_equiv.get('queries')}"
            )
        if verify:
            print(
                f"  missing={len(result['missing'])}, spurious={len(result['spurious'])}, consistent={consistent}"
            )
            if print_missing:
                for c in result["missing"]:
                    print(f"    MISSING: {c}")
                for c in result["spurious"]:
                    print(f"    SPURIOUS: {c}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("demo", help="name of a frozen target (without __scale.pkl)")
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument(
        "--targets-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "targets",
        help="directory of trusted frozen (name, X, T, meta) pickles",
    )
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--max-queries", type=int, default=4000, help="query budget (0: no limit)")
    parser.add_argument(
        "--ascent", choices=["auto"], default=False, help="optional ascent cost rule; default off"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="evaluation only: read T to test each FindScope result and learned constraint; no counted queries",
    )
    parser.add_argument(
        "--no-deduce",
        action="store_true",
        help="ask the oracle even when the answer log determines the answer (also exact repeats; no cache)",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="stop-time sweep over all sub-scopes: the stop certifies Gamma (thm:sweep)",
    )
    parser.add_argument(
        "--sweep-arity",
        default="auto",
        help="'auto' (default): deepen the arity bound from 3; an integer r fixes it; 0: none",
    )
    parser.add_argument(
        "--sweep-budget",
        type=float,
        default=0,
        help="seconds for the deepening (0, the default: none); certified up to the closed level",
    )
    parser.add_argument(
        "--guard-closure",
        choices=["cross", "none"],
        default="cross",
        help="guarded splits of the declared classes (default cross; none: no guarded splits)",
    )
    parser.add_argument("--no-verify", action="store_true", help="omit the final audit against T")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args()
    if Path(args.demo).name != args.demo or args.scale < 1 or args.max_queries < 0:
        parser.error("use a target name, a positive scale, and a non-negative query budget")
    path = args.targets_dir / f"{args.demo}__{args.scale}.pkl"
    with path.open("rb") as fh:
        name, variables, target, _meta = pickle.load(fh)
    result = learn(
        name,
        variables,
        target,
        verbose=1 if args.quiet else 3,
        max_queries=args.max_queries,
        ascent=args.ascent,
        check=args.check,
        verify=not args.no_verify,
        deduce=not args.no_deduce,
        print_missing=args.json_out is None,
        sweep=args.sweep,
        sweep_arity=args.sweep_arity if args.sweep_arity == "auto" else int(args.sweep_arity),
        sweep_budget=args.sweep_budget,
        guard_closure=args.guard_closure,
    )
    result.update(demo=args.demo, scale=args.scale)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
