# FamAcq: replication package

This package reproduces the tables and the numbers of the paper on FamAcq, the
constraint acquisition with families of aggregate constraints.  It holds the
learner, the two baselines, the frozen targets, the job lists of each experiment,
the results of the paper (one JSON for each run) and the scripts that compute each
table from the results.

## Contents

| Path | What |
|---|---|
| `famacq.py` | FamAcq, one self-contained file |
| `materialised.py` | The materialised baseline: QuAcq of PyConA on a materialised bias (`sec:materialised`) |
| `acqnogoods.py` | AcqNogoods (our implementation), for `app:acqnogoods` |
| `run.py` | One FamAcq run on a frozen target, as the experiments of `tab:results` ran it |
| `targets/` | The frozen targets `T` (pickles of `(name, X, T, meta)`) |
| `jobs/` | One line for each run of the paper |
| `results/` | The results of the paper |
| `scripts/` | One report for each table, the fuzz harness and a patch of CPMpy |

The targets: `features`, `groups`, `anchored`, `nvalue`, `nvalue-merged`, `pc-count`,
`packing-count` and `synthetic-nodistance` (the paper calls it `synthetic`) at size
3; `groups` at 4, 6, 10 and `anchored` at 4 to 7; `bacp8-count` and `bacp10-count`
(BACP with 8 and 10 periods).  Load one with `pickle.load`; the variables and
constraints are CPMpy objects.  Only load the pickles of this package.

## Setup

The package needs [uv](https://docs.astral.sh/uv/) and Python 3.12.  `uv.lock` pins
the versions of the paper: PyConA 0.4.1, CPMpy 0.10.0, OR-Tools 9.14 and
python-sat 0.1.8.dev17.

```bash
uv sync
uv run python3 scripts/patch_cpmpy.py   # optional: the runs of the paper used it; it changes only the time
```

## Quick check

Each command takes seconds to a minute:

```bash
uv run python3 famacq.py features -q                         # one target; prints the audit against T
PYTHONHASHSEED=0 uv run python3 run.py features 3 0 ded /tmp/r.json
uv run python3 famacq.py groups -q --sweep                   # with the certificate for Gamma
uv run python3 materialised.py one --demo features --mode exact -q
uv run python3 acqnogoods.py run features --scale 3 --order-seed 0
uv run python3 acqnogoods.py check                           # the checks of the implementation
uv run python3 scripts/fuzz.py --shape mixed --seeds 0-4 --jobs 4
```

## Tables

Each report reads `results/` and prints the rows of its tables (LaTeX) and the
numbers of the text.  Run each script from the root of the package, for example
`uv run python3 scripts/report_targets.py`.

| Paper | Learner | Jobs | Results | Report |
|---|---|---|---|---|
| Table `tab:results`, Section `sec:results` | `run.py` (`famacq.py`) | `targets.txt`, `acqrerun.txt` | `targets/`, `acqrerun/` | `report_targets.py` |
| Table `tab:scales` (`app:scales`), scale text of `sec:results` | `famacq.py` | `scales.txt` | `scales/` | `report_targets.py` |
| Table `tab:materialised` (`app:baseline`), Section `sec:materialised` | `materialised.py`; FamAcq: `run.py ... raw` | `materialised.txt`, `acqrerun.txt` | `materialised/`, `acqrerun/` | `report_materialised.py` |
| Tables `tab:acqnogoods`, `tab:acqscales` and the text of `app:acqnogoods` | `acqnogoods.py`; FamAcq: `run.py`, `scripts/fuzz_one.py` | `acqnogoods.txt`, `targets.txt`, `acqrerun.txt` | `acqnogoods/`, `targets/`, `acqrerun/` | `report_acqnogoods.py` |
| Section `sec:fuzz` | `scripts/fuzz.py` | `fuzz.txt` | `fuzz/` | `report_fuzz.py` |
| `app:bacp` | `famacq.py --ascent auto` | `bacp.txt` | `bacp/` | `report_bacp.py` |

`report_materialised.py` checks each cell of `tab:materialised` against the tex.

### Experiments

- `targets`: FamAcq on the 8 targets, hash seeds 0 to 29, deduced answers (`ded`).
- `acqrerun`: FamAcq on the 7 targets without `synthetic` (30 seeds) and on
  `groups` at s = 4, 6, 10 (10 seeds), with (`ded`) and without (`raw`) deduced
  answers.  The `raw` runs are the FamAcq column of `tab:materialised`; the `ded`
  runs at s > 3 are the FamAcq columns of `tab:acqscales`.
- `scales`: FamAcq on `groups` (s = 6, 10) and `anchored` (s = 4 to 7), 3 seeds.
- `materialised`: QuAcq with FindC and with FindC2 on the `exact` and `needed`
  biases, 3 runs for each cell.  FindC ran with no time limit and FindC2 with
  2,400 s.  The cells with no result ran again with 7,200 s (`*/needed_7200/`).
  Of the FindC runs on `nvalue-merged` with `needed`, 1 ended; we stopped the other
  2 after 2 h, and they left no record.  A run that a limit stopped has the record
  `"error": "killed before finishing"`.  The logs of the 7,200 s runs held stack
  dumps of the development repository; we removed them.
- `acqnogoods`: AcqNogoods on the 7 targets (30 seeds) and on `groups` at s = 4, 6,
  10 (10 seeds), in the random (`shuf`) and in the declared (`decl`) variable order
  of OneNogood; FamAcq with the sweep on `groups` (`fam_groups_*_sweep.json`,
  30 minutes; `sweep_timeouts.log` lists the 16 runs that did not end); and the
  fuzz comparison, 60 targets of each shape (`fuzz_acqnogoods/`, `fuzz_famacq/`).
- `fuzz`: FamAcq with the default stop and with the sweep on 800 `mixed`, 400
  `cross` and 300 `guarded` targets (`scripts/fuzz.py`; the seed fixes the target).
- `bacp`: FamAcq with `--ascent auto` on BACP with 8 and 10 periods, and on 8
  periods with the sweep (stopped after six days; only its log is here).

## Checks

- `uv run python3 acqnogoods.py check`: OneNogood on a hand example, the oracle
  against the `ConstraintOracle` of PyConA on 6,000 random partial queries, the
  number of *yes* answers against `|sol(T)|`, and the `3^m` solutions of
  `prop:certcost`.
- `famacq.py --check` (evaluation only): tests each FindScope result and each
  learned constraint against `T`; it asks no counted query.

## Run the experiments again

Each line of a job list is one run.  Run a list from the root of the package, for
example with GNU parallel (on macOS, `timeout` is `gtimeout` of coreutils):

```bash
parallel -j 4 --joblog jobs.log :::: jobs/targets.txt
```

The job lists write into `results/`, so run them in a second copy of the package,
not in the copy that holds the results of the paper.  `run.py` checks the versions
of PyConA, CPMpy, OR-Tools and numpy.  The learning time of the runs of the paper:

| Jobs | Runs | Hours |
|---|---:|---:|
| `targets.txt` | 240 | 2 |
| `acqrerun.txt` | 480 | 2 |
| `scales.txt` | 18 | 7 |
| `bacp.txt` | 3 | 3, and six days for the sweep |
| `fuzz.txt` | 30 (1,500 seeds, 2 arms) | 5 |
| `acqnogoods.txt` | 880 | 14, and 8 for the sweeps at their limit |
| `materialised.txt` | 84 | 42, and about 32 for the runs at their limit |

### Determinism

Each solver call that only selects an example has a limit of 1 s, so the queries of
a run depend on the machine and its load.  The paper ran on Linux (x86-64).  On
other machines a run asks other queries; for example, the fuzz target `cross` 0
takes 60 queries on Linux and 88 on macOS (ARM) with the same code and target.
The claims of the paper are the outcomes: no false constraint, a consistent `L`,
which target constraints are missed, and the certificate.  On 15 fuzz seeds with
both arms (`results/fuzz`), a rerun on macOS gave the same outcome in each of the
30 runs.  The tables of the paper come from the results in this package.

`acqnogoods.py` and the target generators of `scripts/fuzz.py` use no solver time
limit: a rerun of AcqNogoods gives the same record.

### Provenance

- `famacq.py` is the file of the runs, with new docstrings and comments, two help
  texts, and two small changes: the default directory of the targets is `targets/`
  next to the file, and one attribute name of the OR-Tools pin.  The syntax trees
  are equal otherwise.  Each JSON of FamAcq records `script_sha256`, the SHA-256 of
  the file of its run:
  - `cb6a05d25380`: `targets`, `acqrerun`, the `acqnogoods` runs of FamAcq.
  - `a10da4595c5a`: `scales`, `fuzz`, `bacp`.  This earlier version had no
    built-in guard closure.  On `guarded`, the fuzz runs declared the same items
    through the scope argument (`guarded_items_cross` of the development
    repository).  On `mixed` and `cross` the closure adds no item, and on the
    targets of `scales` and `bacp` neither.  So `famacq.py` with its defaults
    reruns each experiment.
  - `REFERENCE_SHA256` in `famacq.py` names an earlier implementation that each
    result records; that file is not part of the package.
- `acqnogoods.py` is the file of the runs (`script_sha256` = `843b9ec5f8ee`), with
  new imports and docstrings.  The runs of `tab:acqnogoods` set the order of
  OneNogood through a wrapper; `--order declared` now does the same.  We reran 6
  records of the paper (both orders, 4 targets, one fuzz target): each one is
  identical.
- `materialised.py` merges the modules of the development repository that the
  baseline used, and drops the options that no run of the paper used.  The bias
  and the pair layer are the same code (`build_pairwise_bias`, `audit`, `is_bool`
  are imported from `famacq.py`; they are equal to the code of the runs).  The
  records hold no hash.  The runs used three states of the code:
  - `findc/exact`, `findc/needed` (2026-10-23): the same learner; the audit
    of the final `L` was an earlier version.
  - `findc2/exact`, `findc2/needed` (2026-11-13): the code of `materialised.py`.
  - `*/needed_7200` (2026-11-20): the code of `materialised.py`, with 8 CP-SAT
    workers for each call (`CA_ORTOOLS_WORKERS`); the runs before used the
    OR-Tools default.

  We ran the code of the runs and `materialised.py` with one CP-SAT worker and no
  solver time limits, so that each run is deterministic: EQUIV_RESULT

## License

MIT (see `LICENSE`).
