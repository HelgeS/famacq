#!/usr/bin/env python3
"""The materialised baseline of Paper B (sec:materialised, tab:materialised).

Stock QuAcq of PyConA 0.4.1 (FindScope2, PQGen with ``obj_max_viol``, FindC or
FindC2) on a plain list bias that holds the language of FamAcq, materialised
before the run:

    [guard ->] sigma(S) op k     sigma = sum over Booleans, sum([x == c]) over
                                 integers, NValue(S) over integers

plus the pair layer of ``famacq.build_pairwise_bias``.  ``--mode`` sets how much
of the scope space the bias holds:

    exact   the scopes of the target constraints: only the bounds are left
    needed  each scope with the arity of a target constraint
    upto    each scope of arity 2 to the largest arity of a target constraint
    full    each scope of each arity (``sizes`` gives |B|; no run of the paper)

The version space over each scope is the full interval of each family, so even
``exact`` learns the bounds by queries.  The scopes and arities come from the
frozen target (``extract_scopes`` reads the CPMpy expressions); weighted sums
are outside the language and are skipped.

Three changes to stock QuAcq, so that a run can finish on this bias:

* ``FixedFindC2`` is the FindC2 of PyConA 0.4.1 with line 11 of Algorithm 3 of
  the FindC2 paper restored (a *yes* removes ``κ_B(e')`` from ``B``) and with an
  empty ``Δ`` read as "no distinguishing query".
* A negative example that no candidate explains (``Collapse``) is blocked from
  query generation; the run goes on and counts it.
* A partial query is completed against ``L`` before ``ASK``.

    uv run python3 materialised.py one --demo features --mode exact --json-out r.json
    uv run python3 materialised.py one --demo nvalue --mode needed --findc2 --json-out r.json
    uv run python3 materialised.py sizes
"""

import argparse
import itertools
import json
import os
import sys
import time
from math import comb
from pathlib import Path

import cpmpy as cp
from cpmpy.expressions.core import Comparison, Expression, Operator
from cpmpy.expressions.globalconstraints import NValue
from cpmpy.expressions.variables import (
    _BoolVarImpl,
    _IntVarImpl,
    NegBoolView,
)
from pycona import (
    ActiveCAEnv,
    ConstraintOracle,
    FindC,
    FindScope2,
    Metrics,
    PQGen,
    ProblemInstance,
    QuAcq,
)
from pycona.find_constraint import FindC2
from pycona.query_generation.qgen_obj import obj_max_viol
from pycona.find_constraint.utils import join_con_net, unravel_conjunctions
from pycona.utils import (
    check_value,
    get_con_subset,
    get_kappa,
    get_scope,
    restore_scope_values,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from famacq import (  # noqa: E402
    BudgetExhausted,
    Collapse,
    audit,
    build_pairwise_bias,
    is_bool,
)

# Workers of each CP-SAT call that does not name its own (``CA_ORTOOLS_WORKERS``;
# ``default`` = the OR-Tools default).
ORTOOLS_WORKERS = os.environ.get("CA_ORTOOLS_WORKERS", "8")


def limit_ortools_workers():
    """Give each CP-SAT call without ``num_workers`` the value ``ORTOOLS_WORKERS``.

    PQGen and FindC2 pass ``num_workers=8``, but other calls do not (the join of
    FindC2, the entailment tests, the audit).  Without a value, OR-Tools starts
    one worker per CPU of the machine and ignores the CPU affinity of
    ``taskset``.  The runs of ``results/materialised/rerun_7200`` (2026-11-20) used
    8; the runs before them used the OR-Tools default (``CA_ORTOOLS_WORKERS=default``).
    """
    if ORTOOLS_WORKERS == "default":
        return
    from cpmpy.solvers.ortools import CPM_ortools
    if getattr(CPM_ortools.solve, "_workers", None) is not None:
        return
    n, solve = int(ORTOOLS_WORKERS), CPM_ortools.solve

    def solve_with_workers(self, *args, **kwargs):
        if "num_workers" not in kwargs and "num_search_workers" not in kwargs:
            kwargs["num_workers"] = n
        return solve(self, *args, **kwargs)

    solve_with_workers._workers = n
    CPM_ortools.solve = solve_with_workers



def _sum_terms(c):
    """``(names, cond)`` of a sum constraint, or ``None`` if not in-language.

    ``cond`` is ``None`` for a plain sum of Booleans (the group/clause
    language), an int for ``sum([x == cond] ...)``, and the constraint is
    rejected when the summands are weighted or otherwise outside the
    language (the ``pc``/``packing`` weighted sums are ``wsum`` operators).
    """
    inner = c.args[0]
    if not isinstance(inner, Operator) or inner.name not in ("sum", "+"):
        return None
    terms = list(inner.args)
    if len(terms) == 1 and isinstance(terms[0], list):
        terms = terms[0]
    if not terms:
        return None
    if all(isinstance(t, _BoolVarImpl) and not isinstance(t, NegBoolView)
           for t in terms):
        return tuple(t.name for t in terms), None
    if all(isinstance(t, Comparison) and t.name == "==" and len(t.args) == 2
           and isinstance(t.args[0], _IntVarImpl) and isinstance(t.args[1], int)
           for t in terms):
        names = tuple(t.args[0].name for t in terms)
        conds = {t.args[1] for t in terms}
        return names, (conds.pop() if len(conds) == 1 else None)
    return None


def _inner_scope(c):
    """One or zero ``(kind, names, cond)`` for a Comparison's LHS."""
    lhs = c.args[0]
    if isinstance(lhs, Operator) and lhs.name in ("sum", "+"):
        got = _sum_terms(c)
        if got is None:
            return []
        names, cond = got
        return [("sum" if cond is None else "indicator", names, cond)]
    if isinstance(lhs, NValue):
        return [("nvalue", tuple(v.name for v in lhs.args), None)]
    return []


def extract_scopes(target):
    """Walk a frozen target and return its aggregate scopes.

    Returns ``(records, needed)``:

      * ``records`` — one per aggregate constraint the materialised language
        can express: ``(kind, guard_name|None, scope_name_tuple, cond|None)``
        with ``kind`` in ``{"sum", "indicator", "nvalue"}``;
      * ``needed`` — sorted set of scope sizes (children counts for guarded
        forms), the knowledge the ``needed``/``upto`` modes encode.

    ``kind`` is the *family* the constraint needs: a plain Boolean sum is
    ``"sum"``, an indicator sum over integers is ``"indicator"``, a
    ``NValue`` bound is ``"nvalue"``.  Guarded forms record the guard
    separately; ``exact`` mode re-instantiates the full version space over
    exactly these (guard, scope, kind, cond) triples.
    """
    records, sizes = [], set()

    def note(kind, guard, names, cond):
        records.append((kind, guard, tuple(names), cond))
        sizes.add(len(names))

    for c in target:
        if not isinstance(c, (Operator, Comparison)):
            continue  # unary root, constants — covered by the pair self-loops
        if isinstance(c, Operator) and c.name == "->" and len(c.args) == 2:
            guard, inner = c.args
            if not (isinstance(guard, _BoolVarImpl) and not
                    isinstance(guard, NegBoolView)
                    and isinstance(inner, Comparison)):
                continue
            for kind, names, cond in _inner_scope(inner):
                note(kind, guard.name, names, cond)
        elif isinstance(c, Comparison):
            for kind, names, cond in _inner_scope(c):
                note(kind, None, names, cond)
    return records, sorted(sizes)


def needed_sizes_and_exact(target):
    """The target's aggregate (children) sizes and its exact
    ``(kind, guard, scope, cond)`` triples (deduplicated, sorted)."""
    records, needed = extract_scopes(target)
    key = lambda r: (r[0], r[1] or "", tuple(sorted(r[2])), r[3] or -1)
    exact = sorted({(kind, guard, names, cond)
                    for kind, guard, names, cond in records}, key=key)
    return needed, exact


# ------------------------------------------------------- candidate language


def _cond_values(variables, names, max_cond):
    """Indicator axis of ``AggregateFamily.conds`` over this scope (R1 mirror)."""
    vars_ = [variables[n] for n in names]
    if any(is_bool(v) for v in vars_):
        return [None]
    lbs, ubs = {int(v.lb) for v in vars_}, {int(v.ub) for v in vars_}
    if len(lbs) == 1 and len(ubs) == 1 and max(ubs) - min(lbs) < max_cond:
        return list(range(min(lbs), max(ubs) + 1))
    return []


def family_candidates(variables, kind, names, cond, guard=None, max_cond=12):
    """The full version space of one family over one scope, materialised.

    ``kind`` is ``"sum"`` (plain Boolean sum), ``"indicator"`` (sum of
    ``[x == cond]`` over ints) or ``"nvalue"``.  ``guard`` is a Boolean var
    name or ``None``.  The families of FamAcq: the guarded ``<=`` plain sum is
    *not* emitted (it is a consequence of the unguarded member), and an
    unguarded NValue starts at scope 3 (smaller scopes are binary).
    """
    vars_ = [variables[n] for n in names]
    k = len(vars_)
    if kind == "sum":
        if not all(is_bool(v) for v in vars_):
            return []
        cands = [cp.sum(vars_) >= b for b in range(1, k + 1)]
        if guard is None:
            cands += [cp.sum(vars_) <= b for b in range(0, k)]
    elif kind == "indicator":
        conds = [cond] if cond is not None else \
            _cond_values(variables, names, max_cond)
        if not conds:
            return []
        cands = []
        for cval in conds:
            terms = [v == cval for v in vars_]
            cands += [cp.sum(terms) >= b for b in range(1, k + 1)]
            cands += [cp.sum(terms) <= b for b in range(0, k)]
    elif kind == "nvalue":
        if any(is_bool(v) for v in vars_):
            return []
        if guard is None and k < 3:
            return []
        span = max(int(v.ub) for v in vars_) - min(int(v.lb) for v in vars_) + 1
        hi = min(k, span)
        cands = [cp.NValue(vars_) >= b for b in range(2, hi + 1)]
        cands += [cp.NValue(vars_) <= b for b in range(1, hi)]
    else:
        raise ValueError(kind)
    if guard is not None:
        g = variables[guard]
        cands = [g.implies(c) for c in cands]
    return cands


def _distance_bounds(u, v):
    """Non-trivial ``|u-v| op k`` candidates over one int pair."""
    span = int(v.ub) - int(u.lb)
    out = []
    for k in range(0, span):                      # |u-v| <= k
        out.append(cp.abs(u - v) <= k)
    for k in range(1, span + 1):                  # |u-v| >= k
        out.append(cp.abs(u - v) >= k)
    return out


# ----------------------------------------------------------- bias assembly


def scope_sets(variables, mode, needed, exact):
    """Yield ``(kind, guard, names, cond)`` triples to materialise.

    ``full``/``upto``/``needed`` enumerate every subset of the right size —
    of Booleans for ``"sum"``, of ints for ``"indicator"``/``"nvalue"`` —
    plus, for every subset, every Boolean guard outside it (guarded forms).
    ``exact`` replays the target's own triples.
    """
    bools = sorted(n for n, v in variables.items() if is_bool(v))
    ints = sorted(n for n, v in variables.items() if not is_bool(v))

    if mode == "exact":
        yield from exact
        return
    if mode == "full":
        sizes = list(range(2, max(len(bools), len(ints)) + 1))
    elif mode == "upto":
        sizes = list(range(2, max(needed) + 1)) if needed else []
    elif mode == "needed":
        sizes = list(needed)
    else:
        raise ValueError(mode)

    for k in sizes:
        for names in itertools.combinations(bools, k):
            yield "sum", None, names, None
            for g in bools:
                if g not in names:
                    yield "sum", g, names, None
        for names in itertools.combinations(ints, k):
            yield "indicator", None, names, None
            yield "nvalue", None, names, None
            for g in bools:
                yield "indicator", g, names, None
                yield "nvalue", g, names, None


#: Default --max-bias: a materialised bias above this is refused before
#: building.  ``full`` is the blow-up arm — the refusal is the point.
MAX_BIAS_REFUSAL = 2_000_000


def _count_family(variables, kind, names, cond, guard, max_cond):
    """Candidate count of one family over one scope, without building."""
    k = len(names)
    if kind == "sum":
        return k + (0 if guard else k)
    if kind == "indicator":
        conds = [cond] if cond is not None else \
            _cond_values(variables, names, max_cond)
        return 2 * k * len(conds)
    # nvalue
    if guard is None and k < 3:
        return 0
    vars_ = [variables[n] for n in names]
    span = max(int(v.ub) for v in vars_) - min(int(v.lb) for v in vars_) + 1
    return 2 * (min(k, span) - 1)


def _distance_layer_count(variables, distance):
    """Pairwise layer count: booleans (5 per pair + 2 self-loops), int pairs
    (4 relations, or 2 orderings + the per-pair distance version space when
    ``distance``)."""
    bools = [n for n, v in variables.items() if is_bool(v)]
    ints = [n for n, v in variables.items() if not is_bool(v)]
    total = 0
    if bools:
        total += 5 * comb(len(bools), 2) + 2 * len(bools)
    if ints:
        vs = [variables[n] for n in ints]
        if distance:
            total += sum(2 * (int(v.ub) - int(u.lb))
                         + 2 for u, v in itertools.combinations(vs, 2))
        else:
            total += 4 * comb(len(ints), 2)
    return total


def _upper_bound(variables, sizes, nb, ni, d, max_cond):
    """Closed-form upper bound over the given aggregate sizes (instant, for
    refusal).  The pairwise/distance layer is exact (``_distance_layer_count``);
    only the per-scope aggregate count is an upper bound (the indicator axis
    depends on the subset's domain class, which the closed form cannot see)."""
    total = 0
    for k in sizes:
        if nb >= k:
            total += comb(nb, k) * 2 * k
            total += comb(nb, k) * (nb - k) * k
        if ni >= k:
            conds = d if d <= max_cond else 0
            total += comb(ni, k) * (2 * k * conds
                                    + (2 * (k - 1) if k >= 3 else 0))
            total += comb(ni, k) * nb * (2 * k * conds + 2 * (k - 1))
    return total


def projected_size(variables, mode, needed, exact, distance, max_cond=12,
                   max_bias=MAX_BIAS_REFUSAL):
    """Candidate count for a mode, without building anything.

    Exact for ``exact``/``upto``/``needed`` (walks the scope generator and
    counts each family); ``full`` uses a closed-form *upper bound* (the
    per-scope indicator axis depends on the subset's domain class, which the
    closed form cannot see).  The upper bound is conservative: a ``full``
    bias that fits under ``--max-bias`` is also counted exactly before
    building, so ``bias_size`` is always the true count.
    """
    bools = [n for n, v in variables.items() if is_bool(v)]
    ints = [n for n, v in variables.items() if not is_bool(v)]
    nb, ni = len(bools), len(ints)
    d = 1
    if ints:
        vs = [variables[n] for n in ints]
        d = max(int(v.ub) for v in vs) - min(int(v.lb) for v in vs) + 1

    total = _distance_layer_count(variables, distance)

    if mode == "exact":
        for kind, guard, names, cond in exact:
            total += _count_family(variables, kind, names, cond, guard,
                                   max_cond)
        return total

    if mode == "full":
        sizes = list(range(2, max(nb, ni) + 1))
    elif mode == "upto":
        sizes = list(range(2, max(needed) + 1)) if needed else []
    elif mode == "needed":
        sizes = list(needed)
    else:
        raise ValueError(mode)

    # Fast refusal path: the upper bound is safe, so a projection that is
    # already over the cap stays over it after the exact count.
    ub = _upper_bound(variables, sizes, nb, ni, d, max_cond)
    if ub >= max_bias:
        return ub + total
    for kind, guard, names, cond in scope_sets(variables, mode, needed, None):
        total += _count_family(variables, kind, names, cond, guard, max_cond)
    return total


MAX_BIAS_REFUSAL = 2_000_000  # default --max-bias; see run_experiment


def build_materialised_bias(variables, target, mode, distance, max_cond=12):
    """Pairwise layer + every family candidate the mode calls for."""
    bias = build_pairwise_bias(list(variables.values()), distance=distance)
    if distance:
        for u, v in itertools.combinations(
                (v for v in variables.values() if not is_bool(v)), 2):
            bias += _distance_bounds(u, v)
    needed, exact = needed_sizes_and_exact(target)
    for kind, guard, names, cond in scope_sets(
            variables, mode, needed, exact):
        bias += family_candidates(variables, kind, names, cond,
                                  guard=guard, max_cond=max_cond)
    return bias, needed


# ------------------------------------------------- QuAcq on a plain list bias



class FixedFindC2(FindC2):
    """FindC2 of PyConA 0.4.1, with two changes.

    1. Line 11 of Algorithm 3 is restored.  PyConA reads

           delta = [c for c in delta if check_value(c) is not False]
           [self.ca.remove_from_bias(c) for c in delta if check_value(c) is False]

       which first keeps the candidates that the example satisfies and then
       removes the violated ones from that list, so the second line removes
       nothing and no *yes* inside FindC2 prunes the bias.  Line 11 is
       ``Δ ← Δ ∖ κ_Δ(e'); B ← B ∖ κ_B(e')``: the removal is over ``κ_B``, which
       also reaches the candidates on strict sub-scopes of ``scope``.
    2. An empty ``Δ`` means that no query can tell the candidates apart
       (PyConA reads ``delta[0]`` first and raises IndexError).

    The rest is PyConA's ``FindC2.run``, line for line.  At the end it returns
    the smallest conjunction that survives, as PyConA does.
    """

    def generate_findc_query(self, L, delta):
        if not delta:
            return False
        return super().generate_findc_query(L, delta)

    def run(self, scope):
        assert self.ca is not None
        scope = list(scope)
        scope_values = [x.value() for x in scope]

        # Initialize delta with constraints from bias that match the scope
        delta = get_con_subset(self.ca.instance.bias, scope)
        delta = [c for c in delta if len(get_scope(c)) == len(scope)]

        # Join the constraints in delta with the violated constraints in kappaD
        kappaD = [c for c in delta if check_value(c) is False]
        delta = join_con_net(delta, kappaD)

        # Get subset of learned constraints in the current scope
        sub_cl = get_con_subset(self.ca.instance.cl, scope)

        while True:
            # Generate a query to distinguish between candidate constraints
            if self.generate_findc_query(sub_cl, delta) is False:
                # If no example could be generated
                # Check if delta is the empty set, and if yes then collapse
                if len(delta) == 0:
                    raise Collapse(
                        f"no candidate in B for scope {[v.name for v in scope]}"
                    )

                restore_scope_values(scope, scope_values)

                return sorted(unravel_conjunctions(delta), key=len)[0]

            self.ca.metrics.increase_findc_queries()

            if self.ca.ask_membership_query(scope):
                # line 11: delta <- delta \ K_delta(e'); B <- B \ K_B(e')
                kappa_b = get_kappa(self.ca.instance.bias, scope)
                if kappa_b:
                    self.ca.remove_from_bias(kappa_b)
                delta = [c for c in delta if check_value(c) is not False]

            else:  # user says UNSAT
                # delta <- joint(delta,K_{delta}(e))

                kappaD = [c for c in delta if check_value(c) is False]
                scope2 = self.ca.run_find_scope(list(scope))
                if len(scope2) < len(scope):
                    # Recursively learn constraint in sub-scope
                    c = self.run(scope2)
                    self.ca.add_to_cl(c)
                    sub_cl.append(c)
                else:
                    delta = join_con_net(delta, kappaD)


class BaselineCAEnv(ActiveCAEnv):
    """Stock active environment, with the three patches of the baseline:

      * ``Collapse`` (nothing in B explains a negative) blocks the example
        instead of killing the run;
      * partial query assignments are completed against C_L before asking
        (stock ``ask_membership_query`` crashes on ``value() is None``);
      * ``max_queries`` raises ``BudgetExhausted``, reported as ``stopped``.
    """

    def __init__(self, findc2=False, time_limit=1.0, max_queries=0,
                 max_blocked=200):
        if findc2:
            findc = FixedFindC2(time_limit=time_limit)
        else:
            findc = FindC(time_limit=time_limit)
        super().__init__(
            qgen=PQGen(objective_function=obj_max_viol, time_limit=time_limit),
            find_scope=FindScope2(),
            findc=findc,
        )
        self.max_queries = max_queries
        self.max_blocked = max_blocked
        self.n_positive = 0
        self.n_negative = 0
        self._phase = "other"
        self.phase_queries = {}
        self.collapses = []
        self.collapse_guards = []

    def ask_membership_query(self, Y=None):
        Y = list(self.instance.X if Y is None else Y)
        missing = [v for v in Y if v.value() is None]
        if missing:
            m = cp.Model(list(self.instance.cl))
            for v in Y:
                if v.value() is not None:
                    m += v == v.value()
            if m.solve():
                for v in missing:
                    v._value = int(v.value())
        old, self.verbose = self.verbose, 0
        answer = super().ask_membership_query(Y)
        self.verbose = old
        self.phase_queries[self._phase] = self.phase_queries.get(self._phase, 0) + 1
        if answer:
            self.n_positive += 1
        else:
            self.n_negative += 1
        if self.max_queries and \
                self.metrics.membership_queries_count > self.max_queries:
            raise BudgetExhausted(f"{self.max_queries} queries")
        return answer

    def run_query_generation(self, X=None):
        # Block collapsed examples from generation.
        saved = self.instance.cl
        self.instance.cl = list(saved) + list(self.collapse_guards)
        old, self._phase = self._phase, "qgen"
        try:
            return super().run_query_generation(X)
        finally:
            self.instance.cl = saved
            self._phase = old

    def run_find_scope(self, Y):
        old, self._phase = self._phase, "findscope"
        try:
            return super().run_find_scope(Y)
        finally:
            self._phase = old

    def run_findc(self, scope):
        scope = list(scope)
        values = [x.value() for x in scope]
        old, self._phase = self._phase, "findc"
        try:
            return self.findc.run(scope)
        except Exception as ex:
            if not isinstance(ex, Collapse) and "Collapse" not in str(ex):
                raise
            restore_scope_values(scope, values)
            self.collapses.append(
                ([v.name for v in scope],
                 {v.name: values[i] for i, v in enumerate(scope)})
            )
            self.collapse_guards.append(
                cp.any([v != val for v, val in zip(scope, values)])
            )
            if len(self.collapses) > self.max_blocked:
                raise BudgetExhausted(f"{self.max_blocked} blocked examples")
            return None
        finally:
            self._phase = old

    def add_to_cl(self, C):
        if C is None:
            return
        if isinstance(C, Expression):
            C = [C]
        self.instance.cl.extend(C)
        self.metrics.cl += len(C)


class PlainBiasInstance(ProblemInstance):
    """ProblemInstance that never rebuilds its bias (QuAcq calls
    ``construct_bias`` when the bias looks empty, which must not swap the
    materialised list for anything)."""

    def construct_bias(self, X=None):
        return


class CountingOracle(ConstraintOracle):
    """Count the answers at the oracle."""

    def __init__(self, constraints):
        super().__init__(constraints)
        self.n_positive = 0
        self.n_negative = 0

    def answer_membership_query(self, Y):
        answer = super().answer_membership_query(Y)
        if answer:
            self.n_positive += 1
        else:
            self.n_negative += 1
        return answer


# ---------------------------------------------------------------- experiment


def cpmpy_hash_is_cached():
    """Is CPMpy caching Expression.__hash__ (a patch of the environment)?"""
    e = cp.boolvar(name="_probe_a").implies(cp.boolvar(name="_probe_b"))
    hash(e)
    return getattr(e, "_hash", None) is not None


def run_experiment(name, variables, target, mode, distance=False,
                   findc2=False, max_queries=4000, max_bias=2_000_000,
                   verify=True, max_cond=12, verbose=2):
    """One QuAcq run on a frozen target against a materialised bias."""
    variables = {v.name: v for v in variables}
    result = {
        "model": name,
        "algorithm": "quacq",
        "findc": "FindC2" if findc2 else "FindC",
        "ortools_workers": ORTOOLS_WORKERS,
        "mode": mode,
        "variables": len(variables),
        "target": len(target),
        "cpmpy_hash_cached": cpmpy_hash_is_cached(),
    }

    needed, exact = needed_sizes_and_exact(target)
    projected = projected_size(variables, mode, needed, exact, distance,
                               max_cond, max_bias=max_bias)
    result["projected_bias"] = projected
    result["group_sizes"] = needed
    if verbose:
        print(f"  mode {mode}: target group sizes {needed or 'none'}, "
              f"projected bias {projected:,}")

    if projected > max_bias:
        result["error"] = (
            f"bias too large: {projected:,} projected candidates > "
            f"--max-bias {max_bias:,}"
        )
        result["bias_size"] = None
        if verbose:
            print(f"  SKIP: {result['error']}")
        return result

    t0 = time.monotonic()
    bias, _ = build_materialised_bias(variables, target, mode, distance,
                                      max_cond)
    built = time.monotonic() - t0
    result["bias_size"] = len(bias)
    result["bias_build_s"] = round(built, 2)
    if verbose:
        print(f"  bias built: {len(bias):,} candidates in {built:.1f}s")

    instance = PlainBiasInstance(variables=list(variables.values()), bias=bias)
    oracle = CountingOracle(target)
    env = BaselineCAEnv(findc2=findc2, max_queries=max_queries)
    metrics = Metrics()

    t0 = time.monotonic()
    stopped = None
    try:
        learned_instance = QuAcq(ca_env=env).learn(
            instance=instance, oracle=oracle, verbose=verbose, metrics=metrics)
    except BudgetExhausted as ex:
        stopped = str(ex)
        learned_instance = env.instance
    elapsed = time.monotonic() - t0
    learned = list(learned_instance.cl)

    result.update({
        "queries": metrics.membership_queries_count,
        "queries_positive": env.n_positive,
        "queries_negative": env.n_negative,
        "n_learned": len(learned),
        "learned": [str(c) for c in learned],
        "collapses": len(env.collapses),
        "pending": 0,
        "stopped": stopped,
        "time": round(elapsed, 3),
    })
    if verbose:
        print(f"\n  learned {len(learned)} constraints in {elapsed:.2f}s "
              f"({metrics.membership_queries_count} queries, "
              f"{env.n_positive} yes / {env.n_negative} no)")
        if stopped:
            print(f"  stopped: {stopped}")

    if verify:
        missing, spurious, consistent = audit(learned, target)
        result["missing"] = [str(c) for c in missing]
        result["spurious"] = [str(c) for c in spurious]
        result["consistent"] = consistent
        if not consistent:
            print("  INCONSISTENT C_L — score is void")
        print(f"  target constraints entailed by C_L: "
              f"{len(target) - len(missing)}/{len(target)}")
        print(f"  learned constraints not entailed by the target: "
              f"{len(spurious)}")
    return result


def load_target(demo, scale):
    """The frozen target ``targets/{demo}__{scale}.pkl``: (name, X, T)."""
    import pickle
    with open(HERE / "targets" / f"{demo}__{scale}.pkl", "rb") as fh:
        name, variables, target, _meta = pickle.load(fh)
    return name, list(variables), list(target)


def cmd_one(args):
    if args.json_out:
        # Replaced at the end: a run that a timeout stops still leaves a record.
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(
            {"demo": args.demo, "scale": args.scale, "mode": args.mode,
             "error": "killed before finishing"}))
    name, variables, target = load_target(args.demo, args.scale)
    print(f"Model: {name}  (demo {args.demo}, scale {args.scale}, "
          f"mode {args.mode})")
    result = run_experiment(
        name, variables, target, args.mode,
        findc2=args.findc2,
        max_queries=args.max_queries,
        max_bias=args.max_bias,
        verify=not args.no_verify,
        verbose=1 if args.quiet else 2,
    )
    result["demo"] = args.demo
    result["scale"] = args.scale
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=2)
    else:
        print(json.dumps(result, indent=2, default=str))


DEMOS = ("features", "groups", "anchored", "nvalue", "nvalue-merged", "pc-count",
         "packing-count")


def cmd_sizes(args):
    """Print |B| of each mode for each target (``tab:materialised``, sec:materialised)."""
    print(f"{'target':14s} " + " ".join(f"{m:>12s}" for m in MODES))
    for demo in args.demos.split(","):
        _, variables, target = load_target(demo, args.scale)
        variables = {v.name: v for v in variables}
        needed, exact = needed_sizes_and_exact(target)
        sizes = [projected_size(variables, m, needed, exact, False, max_bias=float("inf"))
                 for m in MODES]
        print(f"{demo:14s} " + " ".join(f"{s:12,}" for s in sizes))


MODES = ("exact", "needed", "upto", "full")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("one", help="one run")
    one.add_argument("--demo", required=True, help="a target of targets/ (name without __scale.pkl)")
    one.add_argument("--scale", type=int, default=3)
    one.add_argument("--mode", required=True, choices=MODES)
    one.add_argument("--json-out", default=None)
    one.add_argument("--max-queries", type=int, default=4000)
    one.add_argument("--max-bias", type=int, default=2_000_000,
                     help="refuse a bias with more candidates than this")
    one.add_argument("--findc2", action="store_true", help="FixedFindC2 instead of FindC")
    one.add_argument("--no-verify", action="store_true")
    one.add_argument("-q", "--quiet", action="store_true")
    sizes = sub.add_parser("sizes", help="|B| of each mode")
    sizes.add_argument("--demos", default=",".join(DEMOS))
    sizes.add_argument("--scale", type=int, default=3)
    args = ap.parse_args()
    limit_ortools_workers()
    {"one": cmd_one, "sizes": cmd_sizes}[args.cmd](args)


if __name__ == "__main__":
    main()
