"""Figures for the SCS performance page.

Input: one run directory per family, typically the output of ``bench merge``.
The family's rows (after its dataset, problem and solver filters, and
without solver ids that carry no tolerance tag) are KKT-verified when they
are loaded, as every analysis command verifies them: each claimed solution
and certificate is checked against the harness's own KKT residuals at 10 x
the tolerance its solver was asked for, claims with nothing to check count as
unsolved, and inaccurate, limit or failed stops that pass are promoted (a run
written by ``bench kkt-verify`` is used as it recorded its verification). The 1 %
late rule (``mark_late``) is applied after verification, so a row returned
after the limit counts as a failure whatever verification made of it.
``--unverified``, ``--verify-tol``, ``--reverify``, ``--allow-missing``,
``--requested-tol`` and ``--tol-from-solver-id`` choose the verification as
for ``bench report``.

A figure compares solvers at one accuracy, so a series ``--use-run`` takes
from another tolerance's run (an interior-point solver at its 1e-6 run in
the 1e-4 figures) is verified at 10 x the figure's tolerance tag, as the
published 3.3.2 figures were (``bench kkt-verify --tol 10*eps``), not at 10 x
what its own run requested: its rows are verified again from their reported
statuses with the tag standing in for their requested tolerance (the same
slack, promotion and treatment of missing residuals as the family), and the
late rule applies after. stdout says so, ``geomean_summary.csv``'s
``verify_rule`` (``10 x the figure's tolerance``) and ``verify_tol`` record
it, and ``verification_summary.csv`` counts that verification in a row of
its own (``figure`` names the figure's tag). Under ``--verify-tol``, or a
``bench kkt-verify --tol`` copy, every series is already held to one
tolerance, and ``--unverified`` checks nothing; the series is then used as
the family's rows were.

Output: for each family and tolerance, a Dolan-Moré performance profile over
all problems and over the largest quartile by nonzeros, plus a
shifted-geometric-mean bar chart, with the SCS series drawn in front (bars
by shifted geometric mean, or with ``--bar-order rank`` by verified solves
and then shifted geometric mean; each bar is labelled with its time and, in
small type, its verified solves, or with ``--solved-panel`` the solves get a
bar panel of their own beside the times, in the same order);
``verification_summary.csv`` lists, per family and solver, the tolerances
its rows were checked at and what verification changed, after the late rule
(``late`` counts the claims it kept or promoted that the late rule made
failures; ``kept`` and ``promoted`` no longer include them), plus a row per
series shown in another tolerance's figure.

A problem a solver has no row for is charged to it as a failure, never
dropped for that solver alone. Unless the run's manifest excludes the problem
for that solver, its shard stopped early or never had it: stderr names the
solver and the problems, ``verification_summary.csv`` counts them
(``missing``), and they should be solved before the figures are used.

Usage:
  python tools/make_figures.py OUT_DIR qp=results/qp_merged lp=... [--tol-tag 1e-4]

A problem that no result row sized (every solver timed out, crashed or
raised on it) is loaded from its dataset to size it for the largest-quartile
figures. For the lpbig family (the Mittelmann LP set) that can mean parsing
several very large MPS files, which can be slow and need a lot of memory; pass
--no-size-lookup to skip it, in which case such problems are left out of the
largest quartile and named on stderr.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator

from solver_benchmarks.analysis.load import load_results
from solver_benchmarks.analysis.profiles import performance_profile, shifted_geomean
from solver_benchmarks.analysis.verify import (
    VERIFY_SLACK,
    VerifyInputError,
    VerifyPolicy,
    parse_requested_tol,
    verification_header,
    verification_info,
    verification_table,
    verify_frame,
)
from solver_benchmarks.core.config import manifest_dataset_entries
from solver_benchmarks.core.problem import QP, cone_dimensions, qp_dimensions
from solver_benchmarks.datasets import get_dataset
from solver_benchmarks.datasets.sdplib import SDPLIB_INFEASIBLE

# A family's title when its data sets do not give one (see sets_title); it
# names no data set the family's figures drop (FAMILY_DROP_DATASETS).
FAMILY_TITLES = {"qp": "Maros-Meszaros and QPLIB QPs", "lp": "Netlib, Kennington and MIPLIB-relaxation LPs",
                 "sdp": "SDPLIB and Mittelmann SDPs", "lpbig": "Mittelmann LP benchmark set", "infeas": "Netlib infeasible LPs",
                 "infsdp": "SDPLIB infeasible SDPs"}
# The Mittelmann LP set is its own family (lpbig); LP-family runs made when
# make_campaign still gave that family a Mittelmann shard carry its rows, so
# drop them here to keep the title honest.
FAMILY_DROP_DATASETS = {"lp": {"mittelmann"}, "qp": {"mpc"}}
# The five instances on the first published list (v1) of the MIPLIB 2017
# benchmark set that the current list (v2, 240 instances) does not have; runs
# staged from v1 carry them. The lp family drops them by default, so its
# figures are on exactly the current list (349 LPs with the other data sets,
# as in the campaigns before scs340_2026-12); --lp-all keeps them (every
# instance on either list).
MIPLIB_V1_ONLY = frozenset(("miplib_relax", n) for n in
                           ("n9-3", "neos-3754224-navua", "neos-5075914-elvire", "rococoC11-011100", "toll-like"))
FAMILY_DROP_PROBLEMS = {"lp": set(MIPLIB_V1_ONLY),
                        # SDPLIB's infeasible instances, recorded under the plain "sdplib"
                        # id by runs made before the dataset had subsets (they are the
                        # "infeasible" subset now); the plots measure time to a verified
                        # optimum, and every solver reports these infeasible.
                        "sdp": {("sdplib", n) for n in SDPLIB_INFEASIBLE}}
# Nominal time limit per family (make_campaign gives it to every solver that
# takes one). It applies to run_time_seconds, the wall time of the whole solve
# including setup. The SCS adapter gives SCS's solve the limit minus its setup
# time, since SCS's own limit covers only its iterations; runs made with an SCS
# whose update() cannot change settings, and runs before that change, gave the
# whole limit to the solve. A solve that takes longer than the limit plus
# LATE_GRACE counts as a failure for every solver, whatever status it
# reported: solvers that ignore their time limit (PIQP, ProxQP, SDPA) or have
# none (QTQP, CVXOPT) run on until the harness kills them at the limit plus
# make_campaign's 60 s margin, and must not be scored on time the
# self-limiting solvers were not given.
#
# infsdp, SDPLIB's infeasible SDPs (the sdplib dataset's "infeasible" subset;
# success is a verified infeasibility certificate), is a family of the figures
# only (FIGURES_ONLY_FAMILIES): make_campaign does not generate it (its infeas
# family is the infeasible Netlib LPs). Its runs solve those problems with the
# SDP family's solvers, so its limit is the SDP family's.
FAMILY_LIMIT = {"qp": 300.0, "lp": 300.0, "sdp": 900.0, "lpbig": 1800.0, "infeas": 300.0, "infsdp": 900.0}
FIGURES_ONLY_FAMILIES = frozenset({"infsdp"})
# A solve is late when run_time_seconds > limit * (1 + LATE_GRACE): 3 s for the
# 300 s families, 9 s for 900 s, 18 s for 1800 s. A solver that stops itself
# at its limit reports time_limit and fails anyway, so the grace does not
# rescue limit stops as such. What it admits is a row that ends inside the
# window with a solved status: a solve that converges on the iteration that
# crosses the limit (solvers check the clock only between iterations), or a
# limit stop whose point verification promotes, e.g. an SCS stop at the
# limit plus one iteration. The tradeoff: a solver that ignores its
# limit is credited the same way, with up to 1 % more time than the limit;
# the grace is kept that small so this cannot buy a solver much.
LATE_GRACE = 0.01
# Failures are charged this multiple of the family's time limit in the shifted
# geometric mean, so a failure always costs more than any admitted success.
FAILURE_PENALTY_FACTOR = 3.0
MISSING_NAMED = 10  # problems without a row that a warning names per solver
DATASET_NAMES = {"maros_meszaros": "Maros-Meszaros", "qplib": "QPLIB", "mpc": "MPC", "netlib": "Netlib",
                 "kennington": "Kennington", "miplib_relax": "MIPLIB-relaxation", "sdplib": "SDPLIB",
                 "mittelmann_sdp": "Mittelmann", "mittelmann0": "Mittelmann", "mittelmann1": "Mittelmann",
                 "mittelmann2": "Mittelmann"}
FAMILY_NOUN = {"qp": "QPs", "lp": "LPs", "sdp": "SDPs"}


def sets_title(family: str, df: pd.DataFrame) -> str:
    """'Maros-Meszaros and QPLIB QPs' from the data sets actually present."""
    if family not in FAMILY_NOUN or df.empty:
        return FAMILY_TITLES.get(family, family)
    names = []
    for d in df["dataset"].unique():
        n = DATASET_NAMES.get(d, d)
        if n not in names:
            names.append(n)
    order = list(DATASET_NAMES.values())
    names.sort(key=lambda n: order.index(n) if n in order else 99)
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return f"{joined} {FAMILY_NOUN[family]}"
SOLVER_LABELS = {
    "qtqp_mkl": "QTQP (CPU, MKL Pardiso)", "qtqp_cudss": "QTQP (GPU, cuDSS)",
    "scs_cpu": "SCS (CPU, MKL Pardiso)",
    "scs_cudss": "SCS (GPU, cuDSS)",
    "cuopt": "cuOpt (GPU)",
    "osqp": "OSQP", "clarabel": "Clarabel", "piqp": "PIQP", "proxqp": "ProxQP",
    "highs": "HiGHS", "pdlp": "PDLP (OR-Tools)", "cvxopt": "CVXOPT", "sdpa": "SDPA",
    "cpo3": "cpo3",
}
LABEL_OVERRIDE: dict[str, str] = {}


def solver_label(solver_id: str) -> str:
    base = base_solver(solver_id)
    return LABEL_OVERRIDE.get(base, SOLVER_LABELS.get(base, base))


SCS_STYLE = {"scs_cpu": ("#1f77b4", "-", 2.8), "scs_cudss": ("#d62728", "-", 2.8)}
OTHER_COLORS = ["#7f7f7f", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#bcbd22", "#17becf", "#ff7f0e"]
# One fixed colour per solver, the same in every plot (lines in both modes; bars in
# --neutral mode, where no solver is highlighted).
NEUTRAL = False
# Order of the bars in the geomean charts, pairs and grid, and of their rows in
# geomean_summary.csv (--bar-order; see order_bars).
BAR_ORDER = "sgm"
# --solved-panel: the verified solves drawn as bars of their own ("problems
# solved, higher is better") left of the shifted-geometric-mean bars, in the
# same rows, instead of as small text under each time label (draw_solved_and_time).
SOLVED_PANEL = False
SOLVER_COLORS = {"scs_cpu": "#1f77b4", "scs_cudss": "#d62728", "clarabel": "#7f7f7f", "piqp": "#e377c2",
                 "osqp": "#8c564b", "proxqp": "#bcbd22", "highs": "#9467bd", "pdlp": "#17becf",
                 "cuopt": "#2ca02c", "cvxopt": "#8c6d31", "sdpa": "#a55194", "qtqp_mkl": "#393b79",
                 "qtqp_cudss": "#ff7f0e", "cpo3": "#637939"}
NEUTRAL_COLORS = SOLVER_COLORS


# The tolerance tag that ends a campaign solver id (make_campaign's
# tolerance_tag): clarabel_1e-4, clarabel_5e-5, clarabel_1.5e-5.
TOL_TAG = r"\d(?:\.\d+)?e-\d+"


def base_solver(solver_id: str) -> str:
    return re.sub(rf"_{TOL_TAG}$", "", solver_id)


def solver_tol(solver_id: str) -> str | None:
    m = re.search(rf"_({TOL_TAG})$", solver_id)
    return m.group(1) if m else None


PROBLEM_KEYS = ["dataset", "problem"]
SizeLookup = Callable[[str, str], "float | None"]


def problem_sizes(df: pd.DataFrame, size_lookup: SizeLookup | None = None) -> pd.Series:
    """nnz(A) + nnz(P) of every (dataset, problem) in ``df``, NaN where unknown.

    Size is a property of the problem, not of a solve. When the solver
    returns, the worker records the problem's dimensions (``metadata.nnz_a`` /
    ``metadata.nnz_p``) on its row, whatever status the solver reported, so
    any such row sizes the problem. Three kinds of row carry no dimensions:
    the ``worker_error`` row the worker writes when loading the problem or the
    solver raised, and the rows the runner writes itself for a solve killed at
    the harness timeout or a worker that crashed. When every solver's row for
    a problem is one of those, typically on the largest instances,
    ``size_lookup(dataset, problem)`` is asked instead (see
    :func:`registry_size_lookup`).
    """
    def col(name: str) -> pd.Series:
        if name not in df.columns:
            return pd.Series(np.nan, index=df.index)
        return pd.to_numeric(df[name], errors="coerce")

    nnz_a = col("metadata.nnz_a")
    # Cone problems have no P; a row is sized exactly when it recorded nnz(A).
    row_size = (nnz_a + col("metadata.nnz_p").fillna(0)).where(nnz_a.notna())
    sizes = df.assign(__size=row_size).groupby(PROBLEM_KEYS)["__size"].max()
    if size_lookup is not None:
        for key in sizes.index[sizes.isna()]:
            size = size_lookup(*key)
            if size is not None:
                sizes.loc[key] = float(size)
    return sizes


def registry_size_lookup(run_dir: str | Path, repo_root: str | Path | None = None) -> SizeLookup:
    """A ``size_lookup`` that loads the problem through the dataset registry.

    The dataset id in a result row is the config entry id; the registry name
    and dataset options behind it come from ``RUN_DIR/manifest.json`` (a
    merged run's manifest lists every shard's entries). Returns None for a
    dataset the manifest does not list or a problem that cannot be loaded.
    """
    path = Path(run_dir) / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    entries = {entry["id"]: entry for entry in manifest_dataset_entries(manifest.get("config") or {})}
    datasets: dict[str, Any] = {}

    def lookup(dataset: str, problem: str) -> float | None:
        entry = entries.get(dataset)
        if entry is None:
            return None
        try:
            if dataset not in datasets:
                # Options the run recorded: read as the run did, unchecked.
                dataset_cls = get_dataset(entry["name"])
                from_recorded = getattr(dataset_cls, "from_recorded_options", None)
                datasets[dataset] = (
                    from_recorded(repo_root=repo_root, options=entry["dataset_options"])
                    if from_recorded is not None
                    else dataset_cls(repo_root=repo_root, **entry["dataset_options"])
                )
            data = datasets[dataset].load_problem(problem)
            dims = qp_dimensions(data.qp) if data.kind == QP else cone_dimensions(data.cone)
        except Exception as exc:  # a size is optional: report it and go on
            print(f"warning: could not load {dataset}/{problem} to size it: {exc}", file=sys.stderr)
            return None
        return float(dims.get("nnz_a", 0) + dims.get("nnz_p", 0))

    return lookup


def manifest_excludes(run_dir: str | Path) -> Callable[[str, str, str], bool]:
    """``excluded(solver_id, dataset, problem)``: whether the configs of the
    run (every shard's, for a merged run) leave the problem out for that
    solver on purpose: a shard of the solver excludes it and none plans it."""
    path = Path(run_dir) / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    config = manifest.get("config") or {}
    selections = (manifest.get("derived") or {}).get("selections") or [
        {"datasets": manifest_dataset_entries(config), "solvers": [s.get("id") for s in config.get("solvers") or []]}
    ]
    entries: dict[tuple[str, str], list[dict]] = {}
    for group in selections:
        for entry in manifest_dataset_entries({"datasets": group.get("datasets")}):
            for solver_id in group.get("solvers") or []:
                entries.setdefault((str(solver_id), entry["id"]), []).append(entry)

    def excluded(solver_id: str, dataset: str, problem: str) -> bool:
        shards = entries.get((solver_id, dataset), [])
        planned = any(problem not in e["exclude"] and (not e["include"] or problem in e["include"]) for e in shards)
        return not planned and any(problem in e["exclude"] for e in shards)

    return excluded


def missing_problems(df: pd.DataFrame, excluded: Callable[[str, str, str], bool],
                     source_ids: Mapping[str, str] = MappingProxyType({})) -> dict[str, list[str]]:
    """By solver id, the problems of ``df`` (the rows of one figure) that it
    has no row for and that ``excluded`` does not say were left out for it:
    solves its shard never reached or never had. ``source_ids`` gives the id in
    the run of a series shown under another."""
    problems = set(zip(df["dataset"], df["problem"], strict=True))
    return {
        str(solver_id): sorted(f"{dataset}/{problem}"
                               for dataset, problem in problems - set(zip(rows["dataset"], rows["problem"], strict=True))
                               if not excluded(source_ids.get(solver_id, str(solver_id)), dataset, problem))
        for solver_id, rows in df.groupby("solver_id")
    }


def largest_quartile(df: pd.DataFrame, sizes: pd.Series | None = None) -> pd.DataFrame:
    """Rows of the problems whose size is in the top quartile of ``df``'s problems.

    ``sizes`` is indexed by (dataset, problem), as from :func:`problem_sizes`
    (computed from ``df`` alone when omitted). A problem of unknown size is
    left out and named on stderr: counting it as size 0 would both drop it and
    pull the cutoff down.
    """
    if sizes is None:
        sizes = problem_sizes(df)
    present = pd.MultiIndex.from_frame(df[PROBLEM_KEYS].drop_duplicates())
    sizes = sizes.reindex(present)
    unknown = sizes.index[sizes.isna()]
    if len(unknown):
        names = ", ".join(f"{d}/{p}" for d, p in unknown)
        print(f"warning: size unknown for {len(unknown)} problems, left out of the largest quartile: {names}",
              file=sys.stderr)
    known = sizes.dropna()
    if known.empty:
        return df.iloc[0:0].copy()
    keep = known[known >= known.quantile(0.75)].index
    idx = pd.MultiIndex.from_frame(df[PROBLEM_KEYS])
    return df[idx.isin(keep)].copy()


def style_for(solver_id: str, i: int):
    base = base_solver(solver_id)
    color = SOLVER_COLORS.get(base, OTHER_COLORS[i % len(OTHER_COLORS)])
    if NEUTRAL:
        return color, "-", 2.0
    if base in SCS_STYLE:
        return SCS_STYLE[base]
    return color, "--", 1.6


TIME_FLOOR = 0.01
TAU_MAX = 1.0e4


def full_denominator_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Dolan-More profile whose denominator is every problem in ``df``.

    This is the harness's ``performance_profile``, so a solve counts exactly
    when ``solver_benchmarks.analysis.outcomes.success_mask`` says it does: an
    optimal status where a solution is expected, and on problems known to be
    infeasible or unbounded only the matching certificate (one the harness did
    not find invalid). Failures and solves a solver has no row for have an
    infinite ratio; problems every solver failed stay in the denominator, so
    the y axis is the fraction of all problems, matching the solved counts
    next to the bars. Times are floored at ``TIME_FLOOR`` and tau runs from 1
    to ``TAU_MAX``.
    """
    return performance_profile(df, metric="run_time_seconds", min_value=TIME_FLOOR, tau_max=TAU_MAX, n_tau=1000)


def draw_profile(ax, df: pd.DataFrame, title: str, compact: bool = False) -> bool:
    # Failures count as "never solved" (infinite ratio), a 10 ms floor keeps
    # sub-millisecond timings from producing meaningless ratios, and the
    # tau axis is capped at 1e4.
    df = df.assign(run_time_seconds=df["run_time_seconds"].clip(lower=TIME_FLOOR))
    prof = full_denominator_profile(df)
    if prof.empty:
        return False
    fs = 9.5 if compact else 10
    solvers = [c for c in prof.columns if c != "tau"]
    others = [s for s in solvers if base_solver(s) not in SCS_STYLE]
    for _i, s in enumerate(others + [s for s in solvers if base_solver(s) in SCS_STYLE]):
        color, ls, lw = style_for(s, others.index(s) if s in others else 0)
        ax.plot(prof["tau"], prof[s], color=color, linestyle=ls, linewidth=lw,
                label=solver_label(s), zorder=3 if base_solver(s) in SCS_STYLE else 2)
    ax.set_xscale("log")
    ax.set_xlim(1, prof["tau"].max())
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("time ratio to fastest solver, τ", fontsize=fs)
    ax.set_ylabel("fraction of problems solved within τ", fontsize=fs)
    ax.tick_params(labelsize=fs - 1)
    ax.set_title(title, fontsize=10.5 if compact else 11, loc="left" if compact else "center")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8 if compact else 8, framealpha=0.9)
    return True


def plot_profile(df: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    if draw_profile(ax, df, title):
        fig.tight_layout()
        fig.savefig(path, dpi=160)
    plt.close(fig)


def late_rows(df: pd.DataFrame, limit: float) -> pd.Series:
    """Rows slower than the limit plus LATE_GRACE."""
    return df["run_time_seconds"] > limit * (1.0 + LATE_GRACE)


def mark_late(df: pd.DataFrame, limit: float) -> pd.DataFrame:
    """A copy of ``df`` with every row slower than the limit plus LATE_GRACE
    recorded as time_limit, whatever status it reported."""
    late = late_rows(df, limit)
    df = df.copy()
    df.loc[late, "status"] = "time_limit"
    return df


def family_rows(df: pd.DataFrame, family: str, exclude_solvers: Iterable[str] = (),
                lp_all: bool = False) -> pd.DataFrame:
    """The rows a family's figures use: without its dropped datasets and
    problems (FAMILY_DROP_DATASETS, FAMILY_DROP_PROBLEMS) and the excluded
    solvers (base ids). ``lp_all`` keeps the lp family's MIPLIB_V1_ONLY
    instances (--lp-all)."""
    drop = FAMILY_DROP_DATASETS.get(family)
    if drop:
        df = df[~df["dataset"].isin(drop)]
    exclude = set(exclude_solvers)
    if exclude:
        df = df[~df["solver_id"].astype(str).apply(base_solver).isin(exclude)]
    drop_p = FAMILY_DROP_PROBLEMS.get(family)
    if lp_all and family == "lp" and drop_p:
        drop_p = set(drop_p) - MIPLIB_V1_ONLY
    if drop_p:
        df = df[~pd.Series(list(zip(df["dataset"], df["problem"], strict=True)), index=df.index).isin(drop_p)]
    return df


def verification_after_late(df: pd.DataFrame, late: pd.Series) -> pd.DataFrame:
    """``verification_table`` of a family's verified rows, with the claims
    verification kept or promoted that the late rule then made failures
    taken out of ``kept``, ``promoted`` and ``unverified`` and counted as
    ``late``."""
    table = verification_table(df)
    if table.empty:
        return table
    table["late"] = 0
    if late.any():
        counts = verification_table(df[late]).set_index("solver_id")
        index = table["solver_id"]
        for column in ("kept", "promoted", "unverified"):
            taken = index.map(counts[column]).fillna(0).astype(int)
            table[column] = table[column] - taken
            if column != "unverified":
                table["late"] = table["late"] + taken
    return table


def scs_time_limit_warnings(df: pd.DataFrame) -> list[str]:
    """Warnings about how SCS rows were given their time limit (the SCS
    adapter's info.scs_time_limit_mode): rows whose update() failed, and any
    solver id with rows not given the limit minus setup, which would compare
    runs given different amounts of time. Rows without the field (other solvers, older runs, no
    limit) are ignored."""
    mode_col = "info.scs_time_limit_mode"
    if mode_col not in df.columns:
        return []
    warnings = []
    error_col = "info.scs_time_limit_update_error"
    if error_col in df.columns:
        errors = df[df[error_col].notna()]
        for solver_id, rows in errors.groupby("solver_id"):
            warnings.append(f"{solver_id}: SCS update() failed on {len(rows)} row(s), which were "
                            f"rebuilt with the limit at construction (first: {rows[error_col].iloc[0]})")
    # Any SCS row not given limit minus setup: within one solver id that
    # mixes runs given different amounts of time, and across ids (two SCS
    # builds compared) one build may have had its setup on top of the limit.
    for solver_id, modes in df[df[mode_col].notna()].groupby("solver_id")[mode_col]:
        counts = modes.value_counts()
        other = {mode: n for mode, n in counts.items() if mode != "solve_minus_setup"}
        if other:
            mix = ", ".join(f"{mode} {n}" for mode, n in counts.items())
            warnings.append(f"{solver_id}: SCS rows not all given the limit minus setup ({mix})")
    return warnings


def failure_penalty(family: str | None) -> float:
    return FAILURE_PENALTY_FACTOR * FAMILY_LIMIT.get(family or "", 300.0)


def order_bars(gm: pd.DataFrame, order: str = "sgm") -> pd.DataFrame:
    """``shifted_geomean``'s table in bar order, top bar first.

    ``sgm`` sorts by shifted geometric mean alone (failures charged), so bar
    lengths grow down the chart. ``rank`` sorts by verified solves, most
    first, then by shifted geometric mean, the order in which solvers are
    judged (most solved first, then time): a solver that solves more is drawn
    above a faster one that solves fewer, so bar lengths need not grow down
    the chart. Under ``rank``, solvers equal on both keep ``shifted_geomean``'s
    order.
    """
    value_col = "run_time_seconds"  # shifted_geomean names its value column after the metric
    if order == "rank":
        gm = gm.sort_values(["success_count", value_col], ascending=[False, True], kind="mergesort")
    elif order == "sgm":
        gm = gm.sort_values(value_col)
    else:
        raise ValueError(f"unknown bar order {order!r}; expected 'sgm' or 'rank'")
    return gm.reset_index(drop=True)


def geomean_bars(df: pd.DataFrame, family: str | None = None) -> tuple[pd.DataFrame, int]:
    """``shifted_geomean``'s table of ``df`` in bar order (BAR_ORDER), and the
    number of problems in ``df``.

    shifted_geomean charges every (problem, solver) pair without a row as a
    failure, as the profiles do: the instances left out of a solver's shard
    because they take its container down (make_campaign's
    SOLVER_DATASET_EXCLUDE), and any its shard never reached
    (missing_problems, which main warns about).
    """
    gm = shifted_geomean(df, metric="run_time_seconds", max_value=failure_penalty(family))
    if not gm.empty:
        gm = order_bars(gm, BAR_ORDER)
    return gm, df.groupby(["dataset", "problem"]).ngroups


def bar_style(solver_ids: Iterable[str]) -> tuple[list[str], list[bool], list[str], list[str]]:
    """Labels, SCS highlighting (bold labels), and face and edge colours of
    the bars of ``solver_ids``, top bar first."""
    ids = [str(s) for s in solver_ids]
    labels = [solver_label(s) for s in ids]
    is_scs = [base_solver(s) in SCS_STYLE and not NEUTRAL for s in ids]
    if NEUTRAL:
        colors = [NEUTRAL_COLORS.get(base_solver(s), "#c4c4c4") for s in ids]
        edges = colors
    else:
        colors = [SCS_STYLE[base_solver(s)][0] if scs else "#c4c4c4" for s, scs in zip(ids, is_scs, strict=True)]
        edges = [SCS_STYLE[base_solver(s)][0] if scs else "#9a9a9a" for s, scs in zip(ids, is_scs, strict=True)]
    return labels, is_scs, colors, edges


def seconds_label(value: float) -> str:
    return f"{value:.1f} s" if value < 20 else f"{value:.0f} s"


def time_axis_label(family: str | None, compact: bool, two_lines: bool = False) -> str:
    """The x label of the shifted-geometric-mean bars; ``two_lines`` breaks it
    where a narrow panel needs it."""
    if compact:
        head, tail = "shifted geometric mean solve time (s),", "lower is better"
    else:
        head = "shifted geometric mean of solve time (s),"
        tail = f"lower is better; failures charged {failure_penalty(family):.0f} s"
    return head + ("\n" if two_lines else " ") + tail


def finish_bar_axes(ax) -> None:
    """Top bar first; no frame but the x axis; light vertical grid lines."""
    ax.invert_yaxis()
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(True, axis="x", which="major", color="#e0e0e0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def draw_geomean(ax, df: pd.DataFrame, title: str, compact: bool = False, family: str | None = None) -> pd.DataFrame:
    gm, n_problems = geomean_bars(df, family)
    if gm.empty:
        return gm
    value_col = "run_time_seconds"  # shifted_geomean names its value column after the metric
    fs = 9.5 if compact else 10
    labels, is_scs, colors, edges = bar_style(gm["solver_id"])
    y = np.arange(len(gm))
    ax.barh(y, gm[value_col], height=0.68, color=colors, edgecolor=edges, linewidth=0.8, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=fs)
    for tick, scs in zip(ax.get_yticklabels(), is_scs, strict=False):
        if scs:
            tick.set_fontweight("bold")
    hi = float(gm[value_col].max())
    ax.set_xlim(0, hi * 1.28)
    pad = hi * 0.012
    for yi, (v, solved) in enumerate(zip(gm[value_col], gm["success_count"], strict=True)):
        ax.text(v + pad, yi, seconds_label(v), va="center", ha="left", fontsize=fs - 1, color="#222222")
        ax.text(v + pad, yi, f"\n{int(solved)}/{n_problems} solved", va="top", ha="left", fontsize=fs - 2.5, color="#666666", linespacing=0.6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.tick_params(axis="x", labelsize=fs - 1)
    ax.set_xlabel(time_axis_label(family, compact), fontsize=fs - 1)
    if title:
        ax.set_title(title, fontsize=10.5, loc="left", pad=10, wrap=True)
    finish_bar_axes(ax)
    return gm


# --solved-panel layout. End labels sit END_LABEL_PAD points past their bar's
# end, and every panel's x range is fitted once the figure is laid out (see
# fit_end_labels) so the longest label ends END_LABEL_MARGIN points inside
# the axes, whatever the counts, times and panel widths.
END_LABEL_PAD = 3.0
END_LABEL_MARGIN = 4.0
# Figure sizes (inches) and width ratios. The two bar panels share one cell
# of the figure's grid (solved_axes), so the gap between them is their own
# (SOLVED_BAR_WSPACE, a fraction of their mean width) and not the one
# tight_layout makes for the solver names between the profile and the bars.
# The pairs and the grid are wider than without the option (11.0 and 9.6
# inches) to make room for the third panel. The pair's profile keeps about
# its width; the grid's stays narrower, as without the option, so that the
# grid's text shrinks less where a page scales the figure to its width.
SOLVED_PAIR_SIZE = (11.5, 3.8)
SOLVED_PAIR_RATIOS = (1.0, 1.25)  # profile, both bar panels
SOLVED_GRID_WIDTH = 10.6
SOLVED_GRID_ROW_HEIGHT = 3.6
SOLVED_GRID_RATIOS = (1.0, 1.39)
SOLVED_BAR_RATIOS = (0.75, 1.0)  # solves, times
SOLVED_BAR_WSPACE = 0.12
SOLVED_GEOMEAN_WIDTH = 9.0


class EndLabels:
    """The end labels of one bar panel, for fit_end_labels; its x range
    covers at least ``floor``. (Not a dataclass: this file is loaded by path,
    outside sys.modules, where dataclasses cannot resolve its annotations.)"""

    def __init__(self, ax: Any, labels: list[Any], floor: float = 0.0) -> None:
        self.ax = ax
        self.labels = labels
        self.floor = floor


class SolvedTicks(MaxNLocator):
    """The x ticks of the solves panel: matplotlib's default ticks for its x
    range, whole numbers only, and none past the number of problems, which
    the x range runs past to fit the end labels. Where that leaves only 0 (a
    panel too narrow for a default step within the number of problems), the
    ticks are 0 and the number of problems."""

    def __init__(self, n_problems: int) -> None:
        super().__init__(nbins="auto", steps=[1, 2, 2.5, 5, 10], integer=True)
        self.n_problems = n_problems

    def tick_values(self, vmin: float, vmax: float) -> np.ndarray:
        ticks = super().tick_values(vmin, vmax)
        ticks = ticks[ticks <= self.n_problems]
        return ticks if len(ticks) > 1 else np.array([0.0, float(self.n_problems)])


def solved_axes(fig, cell) -> tuple[Any, Any]:
    """The solves and times axes of --solved-panel, side by side in ``cell``
    (a SubplotSpec of ``fig``)."""
    inner = cell.subgridspec(1, 2, width_ratios=list(SOLVED_BAR_RATIOS), wspace=SOLVED_BAR_WSPACE)
    return fig.add_subplot(inner[0, 0]), fig.add_subplot(inner[0, 1])


def draw_solved_and_time(ax_s, ax_t, df: pd.DataFrame, title: str, compact: bool = False,
                         family: str | None = None) -> tuple[pd.DataFrame, list[EndLabels]]:
    """The bars of --solved-panel: verified solves on ``ax_s``, which carries
    the solver names, and the shifted geometric mean on ``ax_t``, in the same
    rows (BAR_ORDER) and colours as :func:`draw_geomean`'s.

    Each solves bar ends in a bold ``solved/problems`` label and each time bar
    in its time; the solves panel spans at least every problem in ``df``, and
    its x ticks and axis line stop at that number (:class:`SolvedTicks`).
    Returns ``draw_geomean``'s table and the panels' end labels, whose x
    ranges :func:`layout_bars` sets once the figure is laid out.
    """
    gm, n_problems = geomean_bars(df, family)
    if gm.empty:
        return gm, []
    fs = 9.5 if compact else 10
    labels, is_scs, colors, edges = bar_style(gm["solver_id"])
    y = np.arange(len(gm))
    solved = [int(k) for k in gm["success_count"]]
    times = [float(v) for v in gm["run_time_seconds"]]
    panels: list[EndLabels] = []
    for ax, values, texts, style, floor in (
            (ax_s, solved, [f"{k}/{n_problems}" for k in solved],
             {"fontsize": fs, "fontweight": "bold", "color": "#111111"}, float(n_problems)),
            (ax_t, times, [seconds_label(v) for v in times], {"fontsize": fs - 1, "color": "#222222"}, 0.0)):
        ax.barh(y, values, height=0.68, color=colors, edgecolor=edges, linewidth=0.8, zorder=3)
        ax.set_yticks(y)
        ends = []
        for yi, (value, text) in enumerate(zip(values, texts, strict=True)):
            label = ax.annotate(text, xy=(value, yi), xytext=(END_LABEL_PAD, 0), textcoords="offset points",
                                va="center", ha="left", **style)
            # Kept inside the axes by fit_end_labels, not by tight_layout.
            label.set_in_layout(False)
            ends.append(label)
        panels.append(EndLabels(ax, ends, floor))
        ax.set_xlim(0, max(max(values), floor) or 1.0)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(axis="x", labelsize=fs - 1)
        finish_bar_axes(ax)
    # The x range runs past the number of problems to fit the end labels
    # (fit_end_labels); the ticks and the axis line stop at it at any x range,
    # so that the axis does not read as a larger total.
    ax_s.xaxis.set_major_locator(SolvedTicks(n_problems))
    ax_s.spines["bottom"].set_bounds(0, n_problems)
    ax_s.set_yticklabels(labels, fontsize=fs)
    for tick, scs in zip(ax_s.get_yticklabels(), is_scs, strict=True):
        if scs:
            tick.set_fontweight("bold")
    ax_t.tick_params(axis="y", labelleft=False)
    ax_t.set_ylim(ax_s.get_ylim())
    ax_s.set_xlabel("problems solved,\nhigher is better" if compact else "problems solved, higher is better",
                    fontsize=fs - 1)
    ax_t.set_xlabel(time_axis_label(family, compact, two_lines=True), fontsize=fs - 1)
    if title:
        ax_s.set_title(title, fontsize=10.5, loc="left", pad=10, wrap=True)
    return gm, panels


def fit_end_labels(fig, panels: Iterable[EndLabels]) -> None:
    """Set each panel's x range to 0 .. the least value at which each end
    label (END_LABEL_PAD points past its bar's end) ends END_LABEL_MARGIN
    points inside the axes, and at least the panel's floor."""
    renderer = fig.canvas.get_renderer()
    margin = END_LABEL_MARGIN * fig.dpi / 72.0
    for panel in panels:
        width = panel.ax.get_window_extent(renderer).width
        right = panel.floor
        for label in panel.labels:
            value, row = label.xy
            # Pixels from the bar's end to the label's end: the same at any x range.
            reach = label.get_window_extent(renderer).x1 - panel.ax.transData.transform((value, row))[0] + margin
            if reach >= width:
                print(f"warning: bar panel too narrow for its label {label.get_text()!r}", file=sys.stderr)
                continue
            right = max(right, value * width / (width - reach))
        panel.ax.set_xlim(0, right or 1.0)


def layout_bars(fig, panels: list[EndLabels], **tight: float) -> None:
    """``fig.tight_layout(**tight)`` with the end labels of ``panels`` fitted
    inside their axes. Twice: the fitted x ranges can change the tick labels
    the layout makes room for."""
    for _ in range(2):
        fig.tight_layout(**tight)
        fit_end_labels(fig, panels)


def plot_geomean(df: pd.DataFrame, title: str, path: Path, family: str | None = None) -> pd.DataFrame:
    n = df["solver_id"].nunique()
    if SOLVED_PANEL:
        fig = plt.figure(figsize=(SOLVED_GEOMEAN_WIDTH, 0.42 * n + 1.9))
        ax_s, ax_t = solved_axes(fig, fig.add_gridspec(1, 1)[0, 0])
        gm, panels = draw_solved_and_time(ax_s, ax_t, df, title, family=family)
        if not gm.empty:
            layout_bars(fig, panels, w_pad=2.0)
            fig.savefig(path, dpi=220)
        plt.close(fig)
        return gm
    fig, ax = plt.subplots(figsize=(8.0, 0.42 * n + 1.6))
    gm = draw_geomean(ax, df, title, family=family)
    if not gm.empty:
        fig.tight_layout()
        fig.savefig(path, dpi=220)
    plt.close(fig)
    return gm


GRID_ROWS = (("qp", "largest"), ("lp", "largest"), ("lpbig", "all"))


def plot_pair(df: pd.DataFrame, title: str, path: Path, family: str) -> None:
    """One row of the landing grid on its own: profile left, geomean bars right
    (with --solved-panel, solves and then times)."""
    if SOLVED_PANEL:
        fig = plt.figure(figsize=SOLVED_PAIR_SIZE)
        cells = fig.add_gridspec(1, 2, width_ratios=list(SOLVED_PAIR_RATIOS))
        ax_p = fig.add_subplot(cells[0, 0])
        ax_s, ax_t = solved_axes(fig, cells[0, 1])
        if not draw_profile(ax_p, df, title, compact=True):
            plt.close(fig)
            return
        _, panels = draw_solved_and_time(ax_s, ax_t, df, "", compact=True, family=family)
        layout_bars(fig, panels, w_pad=1.5)
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return
    fig, (ax_p, ax_g) = plt.subplots(1, 2, figsize=(11.0, 3.6), gridspec_kw={"width_ratios": [1.0, 1.05]})
    if not draw_profile(ax_p, df, title, compact=True):
        plt.close(fig)
        return
    draw_geomean(ax_g, df, "", compact=True, family=family)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_grid(frames: dict, path: Path) -> None:
    """3 x 2 landing-page figure: one family per row, profile left, bars right
    (3 x 3 with --solved-panel: profile, solves, times)."""
    rows = [(fam, sub) for fam, sub in GRID_ROWS if (fam, sub) in frames]
    if not rows:
        return
    if SOLVED_PANEL:
        fig = plt.figure(figsize=(SOLVED_GRID_WIDTH, SOLVED_GRID_ROW_HEIGHT * len(rows)))
        cells = fig.add_gridspec(len(rows), 2, width_ratios=list(SOLVED_GRID_RATIOS))
        panels: list[EndLabels] = []
        for i, (fam, sub) in enumerate(rows):
            df, title, overrides = frames[(fam, sub)]
            LABEL_OVERRIDE.clear()
            LABEL_OVERRIDE.update(overrides)
            draw_profile(fig.add_subplot(cells[i, 0]), df, title, compact=True)
            panels += draw_solved_and_time(*solved_axes(fig, cells[i, 1]), df, "", compact=True, family=fam)[1]
        layout_bars(fig, panels, h_pad=2.0, w_pad=1.5)
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return
    fig, axes = plt.subplots(len(rows), 2, figsize=(9.6, 3.5 * len(rows)), gridspec_kw={"width_ratios": [1.0, 1.0]})
    axes = np.atleast_2d(axes)
    for (fam, sub), (ax_p, ax_g) in zip(rows, axes, strict=True):
        df, title, overrides = frames[(fam, sub)]
        LABEL_OVERRIDE.clear()
        LABEL_OVERRIDE.update(overrides)
        draw_profile(ax_p, df, title, compact=True)
        draw_geomean(ax_g, df, "", compact=True, family=fam)
    fig.tight_layout(h_pad=2.0, w_pad=1.5)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def verification_policy(args: argparse.Namespace) -> bool | VerifyPolicy:
    """``load_results``'s ``verify`` for the verification options (as the CLI's)."""
    others = (args.verify_tol is not None or args.reverify or args.allow_missing or args.requested_tol
              or args.tol_from_solver_id)
    if args.unverified and others:
        sys.exit("--unverified cannot be combined with --verify-tol, --reverify, --allow-missing, "
                 "--requested-tol or --tol-from-solver-id")
    if args.verify_tol is not None and args.reverify:
        sys.exit("--verify-tol and --reverify cannot be combined (--verify-tol always re-checks)")
    if args.verify_tol is not None and (args.requested_tol or args.tol_from_solver_id):
        sys.exit("--verify-tol holds every row to one tolerance; --requested-tol and --tol-from-solver-id "
                 "would not be used")
    if args.unverified:
        return False
    try:
        if args.verify_tol is not None:
            return VerifyPolicy(rule="fixed", tol=args.verify_tol, missing_is_failure=not args.allow_missing)
        return VerifyPolicy(rule="requested" if args.reverify else "auto",
                            missing_is_failure=not args.allow_missing,
                            requested_tol=parse_requested_tol(args.requested_tol),
                            tol_from_solver_id=args.tol_from_solver_id)
    except VerifyInputError as exc:
        sys.exit(str(exc))


def verify_rule(df: pd.DataFrame) -> str:
    """How a family's statuses were decided, for geomean_summary.csv."""
    info = verification_info(df)
    mode = info.get("mode")
    if mode == "unverified":
        return "unverified"
    rule = info.get("rule")
    if rule == "fixed":
        rule = f"fixed {float(info.get('tol')):g}" if info.get("tol") is not None else "fixed"
    elif rule == "requested" and info.get("slack") is not None:
        rule = f"{float(info.get('slack')):g} x requested"
    elif rule == "requested":
        rule = "requested (slack unknown)"
    else:
        rule = "per-row verify.tol"
    return f"recorded ({rule})" if mode == "recorded" else rule


def figure_verify_policy(info: dict) -> VerifyPolicy | None:
    """How a series shown in another tolerance's figure is verified there.

    ``info`` is the family's ``verification_info``. Under the requested
    tolerance rule (the default, ``--reverify``, or a ``bench kkt-verify``
    copy that used it), the family's own slack, promotion and treatment of
    missing residuals, with the figure's tag standing in for the requested
    tolerance (see :func:`verify_at_figure_tolerance`). None when the series
    keeps the family's verification: statuses as reported, or a fixed
    tolerance, which already holds every series to one value.
    """
    if info.get("mode") == "unverified" or info.get("rule") != "requested":
        return None
    # A bench kkt-verify copy written before the slack was recorded used the default.
    slack = info.get("slack") or VERIFY_SLACK
    promote = info.get("promote")
    missing_is_failure = info.get("missing_is_failure")
    return VerifyPolicy(rule="requested", slack=float(slack), promote=True if promote is None else bool(promote),
                        missing_is_failure=True if missing_is_failure is None else bool(missing_is_failure))


def shown_runs(use_run: dict[str, str], family: str, solver_ids: Iterable[str]) -> dict[str, str]:
    """``--use-run`` for one family with these solver ids: the tag of the run
    each named solver is shown from, by base id. "solver=tag" applies to every
    family, "family:solver=tag" to one and wins there. A solver without the
    run named is shown from its tightest one, with a warning
    (interior-point solvers overshoot anyway); one the family does not have
    is left out."""
    runs: dict[str, list[str]] = {}
    for solver_id in solver_ids:
        runs.setdefault(base_solver(solver_id), []).append(solver_tol(solver_id))
    shown = {}
    for key, tag in use_run.items():
        key_family, _, solver = key.rpartition(":")
        if solver not in runs or key_family not in ("", family) or (not key_family and f"{family}:{solver}" in use_run):
            continue
        if tag not in runs[solver]:
            tightest = min(runs[solver], key=float)
            print(f"warning: {family}: no {solver}_{tag} run for --use-run {key}={tag}; using {solver}_{tightest}",
                  file=sys.stderr)
            tag = tightest
        shown[solver] = tag
    return shown


def figure_rule(policy: VerifyPolicy) -> str:
    """``verify_rule`` of a series verified at its figure's tolerance."""
    return f"{policy.slack:g} x the figure's tolerance"


def verify_at_figure_tolerance(rows: pd.DataFrame, solver_id: str, tag: str, policy: VerifyPolicy) -> pd.DataFrame:
    """``rows`` of ``solver_id`` (from another tolerance's run, already
    verified) verified again from their reported statuses at ``policy``'s
    slack times the figure's tag ``tag``, as though the tag were what they
    requested; ``verify.requested_tol_source`` is ``figure``."""
    figure = dataclasses.replace(policy, requested_tol={solver_id: float(tag)})
    out = verify_frame(rows, {}, figure)
    checked = out["verify.requested_tol_source"].notna()
    out.loc[checked, "verify.requested_tol_source"] = "figure"
    return out


def verify_tols(df: pd.DataFrame) -> dict[str, str]:
    """The solution tolerance(s) each solver id's rows were checked at."""
    if "verify.tol" not in df.columns:
        return {}
    out = {}
    for solver_id, values in df.groupby("solver_id")["verify.tol"]:
        tols = sorted({float(v) for v in values.dropna()})
        out[str(solver_id)] = ", ".join(f"{v:g}" for v in tols)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("runs", nargs="+",
                    help="family=run_dir pairs; families qp, lp, sdp, lpbig (the Mittelmann LP set), infeas (the "
                         "infeasible Netlib LPs) and infsdp (the infeasible SDPLIB SDPs, from runs make_campaign "
                         "does not generate)")
    ap.add_argument("--tol-tag", default=None, help="only solver ids ending in this tag, e.g. 1e-4")
    ap.add_argument("--neutral", action="store_true", help="no highlighted solver; one colour per solver for lines and bars")
    ap.add_argument("--exclude-solver", action="append", default=[], metavar="BASE",
                    help="drop this solver (base id, e.g. qtqp_mkl) from every plot and table")
    ap.add_argument("--grid", type=Path, default=None,
                    help="also write a 3x2 landing-page grid (QP largest, LP largest, Mittelmann) to this path")
    ap.add_argument("--use-run", action="append", default=[], metavar="SOLVER=TAG",
                    help="show SOLVER from its TAG run in every plot (e.g. clarabel=1e-6); the legend and "
                         "bar labels say so (\"Clarabel (1e-6)\") when TAG differs from the plot's tolerance, "
                         "unless --no-run-tags, and geomean_summary.csv records the run used in its source_run "
                         "column. Under the default rule (also --reverify, or a bench kkt-verify copy that used "
                         "it) its rows are verified again at the family's slack (10, or a copy's recorded "
                         "--slack) x the plot's tolerance, like the plot's other series; --verify-tol, or a copy "
                         "at one --tol, holds them to that tolerance, and --unverified checks nothing")
    ap.add_argument("--repo-root", type=Path, default=None,
                    help="repository whose data directories hold the problems, for sizing problems no "
                         "result row recorded dimensions for (default: this checkout)")
    ap.add_argument("--no-size-lookup", action="store_true",
                    help="do not load problems that no result row sized; leave them out of the largest "
                         "quartile instead (loading the largest Mittelmann LPs is slow and memory-hungry)")
    ap.add_argument("--unverified", action="store_true",
                    help="use the statuses the solvers reported instead of the KKT-verified ones")
    ap.add_argument("--verify-tol", type=float, default=None,
                    help="hold every row to this one tolerance instead of 10 x its solver's requested one "
                         "(the 3.3.2 docs held the 1e-4 figures to 1e-3; the README says what else differs)")
    ap.add_argument("--reverify", action="store_true",
                    help="verify a bench kkt-verify copy again by the default rule instead of as it recorded")
    ap.add_argument("--allow-missing", action="store_true",
                    help="keep claims that recorded no residuals or no certificate to check (default: they "
                         "count as unsolved, since they cannot be verified)")
    ap.add_argument("--requested-tol", action="append", default=[], metavar="SOLVER_ID=TOL",
                    help="the tolerance SOLVER_ID was asked for, ahead of what the run records; repeatable")
    ap.add_argument("--tol-from-solver-id", action="store_true",
                    help="take a solver's requested tolerance from the tag ending its id when the run gives none")
    ap.add_argument("--bar-order", choices=("sgm", "rank"), default="sgm",
                    help="order of the bars (top first) in the geomean charts, pairs and grid, and of their rows "
                         "in geomean_summary.csv. sgm (default): by shifted geometric mean alone, so bar lengths "
                         "grow down each chart, but a fast solver that solves fewer problems can be drawn above "
                         "one that solves more. rank: by verified solves, most first, then by shifted geometric "
                         "mean, so position follows the solved count printed on each bar; bar lengths then need "
                         "not grow down the chart, and a difference of one solve can move a bar")
    ap.add_argument("--solved-panel", action="store_true",
                    help="draw each solver's verified solves as a bar panel of their own (\"problems solved, higher "
                         "is better\", each bar labelled solved/problems) left of the shifted-geometric-mean bars, "
                         "in the same rows and colours, in the geomean charts, pairs and grid, instead of as small "
                         "text under each time label. The pairs and grid gain a third panel and get wider; "
                         "geomean_summary.csv is the same either way")
    ap.add_argument("--no-run-tags", dest="run_tags", action="store_false",
                    help="label a series --use-run takes from another tolerance's run by its solver's name alone "
                         "(\"HiGHS\", not \"HiGHS (1e-6)\") in the legends, bar labels and geomean_summary.csv's "
                         "label column; source_run still names the run. A figure alone then does not say which "
                         "series come from another run, so state that where it is shown")
    ap.add_argument("--lp-all", action="store_true",
                    help="keep, in the lp family, the five MIPLIB instances on the first published MIPLIB 2017 "
                         "benchmark list (v1) that the current list (v2) does not have: "
                         + ", ".join(sorted(n for _, n in MIPLIB_V1_ONLY)) + ". By default they are left out, "
                         "so the family is exactly the current list's instances, the 349-problem set of the "
                         "campaigns before scs340_2026-12; with it, the figures count every instance on either "
                         "list that the run has")
    args = ap.parse_args()
    use_run = dict(kv.split("=", 1) for kv in args.use_run)
    named = {pair.split("=", 1)[0] for pair in args.runs} | {key.split(":", 1)[0] for key in use_run if ":" in key}
    unknown = sorted(named - set(FAMILY_LIMIT))
    if unknown:
        ap.error(f"unknown family {', '.join(unknown)}; the families are {', '.join(FAMILY_LIMIT)}")
    policy = verification_policy(args)
    global NEUTRAL, BAR_ORDER, SOLVED_PANEL
    NEUTRAL = bool(args.neutral)
    BAR_ORDER = args.bar_order
    SOLVED_PANEL = bool(args.solved_panel)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    verification = []
    frames: dict = {}
    failures: list[str] = []
    bases: dict[str, set[str]] = {}  # the solvers of each family plotted, by base id
    for pair in args.runs:
        family, run_dir = pair.split("=", 1)
        found: dict[str, list[str]] = {}

        def select(rows: pd.DataFrame, family=family, found=found) -> pd.DataFrame:
            # Only the rows the figures use are verified, so a solver left
            # out never needs a requested tolerance.
            rows = family_rows(rows, family, args.exclude_solver, lp_all=args.lp_all)
            found["solver_ids"] = sorted(rows["solver_id"].astype(str).unique())
            return rows[rows["solver_id"].astype(str).map(solver_tol).notna()]

        try:
            df = load_results(run_dir, verify=policy, select=select)
        except VerifyInputError as exc:
            failures.append(f"{family}: {exc}")
            continue
        if "solver_ids" not in found:
            print(f"{family}: no results in {run_dir}")
            continue
        solver_ids = found["solver_ids"]
        if not solver_ids:
            print(f"{family}: no results left in {run_dir} after the family's dataset, problem and solver "
                  "filters; skipped")
            continue
        untagged = [s for s in solver_ids if solver_tol(s) is None]
        if len(untagged) == len(solver_ids):
            failures.append(f"{family}: no solver id in {run_dir} ends in a tolerance tag such as _1e-4 "
                            f"(solver ids: {', '.join(solver_ids)}); make_figures groups the figures by that tag")
            continue
        if untagged:
            print(f"warning: {family}: left out solver ids without a tolerance tag: {', '.join(untagged)}",
                  file=sys.stderr)
        info = verification_info(df)
        rule = verify_rule(df)
        # How a series --use-run takes from another tolerance's run is verified in a figure.
        series_policy = figure_verify_policy(info)
        print(f"{family}: {verification_header(info)}")
        for warning in info.get("warnings") or []:
            print(f"warning: {family}: {warning}", file=sys.stderr)
        # Sized once per family, over every tolerance's rows, so the quartile
        # is the same set of problems in each tolerance's figures.
        lookup = None if args.no_size_lookup else registry_size_lookup(run_dir, repo_root=args.repo_root)
        sizes = problem_sizes(df, size_lookup=lookup)
        # After verification: a late row is a failure whatever it was verified as.
        limit = FAMILY_LIMIT[family]
        table = verification_after_late(df, late_rows(df, limit))
        excluded = manifest_excludes(run_dir)
        if not table.empty:
            missing = {solver_id: names for _, rows in df.groupby(df["solver_id"].map(solver_tol))
                       for solver_id, names in missing_problems(rows, excluded).items()}
            table["missing"] = [len(missing[s]) for s in table["solver_id"]]
            print(table.to_string(index=False))
            verification.append(table.assign(family=family, verify_rule=rule, figure=""))
        df = mark_late(df, limit)
        for warning in scs_time_limit_warnings(df):
            print(f"warning: {family}: {warning}", file=sys.stderr)
        ids = [str(s) for s in df["solver_id"].unique()]
        bases[family] = {base_solver(s) for s in ids}
        shown = shown_runs(use_run, family, ids)
        tags = sorted({solver_tol(s) for s in ids})
        if args.tol_tag:
            tags = [t for t in tags if t == args.tol_tag]
        for tag in tags:
            sub = df[df["solver_id"].str.endswith(f"_{tag}")]
            LABEL_OVERRIDE.clear()
            source_run: dict[str, str] = {}
            # verify_rule of the series verified at the figure's tolerance, by solver id as shown here.
            series_rule: dict[str, str] = {}
            # The verification of those series, by solver id as shown here.
            series_table: dict[str, pd.DataFrame] = {}
            for solver, run_tag in shown.items():
                if run_tag == tag:
                    continue
                source_id = f"{solver}_{run_tag}"
                alt = df[df["solver_id"] == source_id]
                how = ""
                if series_policy is not None:
                    # A figure compares solvers at one accuracy: the series is
                    # verified at the figure's tolerance, then the late rule.
                    alt = verify_at_figure_tolerance(alt, source_id, tag, series_policy)
                    series_table[f"{solver}_{tag}"] = verification_after_late(alt, late_rows(alt, limit))
                    alt = mark_late(alt, limit)
                    series_rule[f"{solver}_{tag}"] = figure_rule(series_policy)
                    how = f", {series_policy.slack:g} x the figure's tolerance"
                sub = pd.concat([sub[sub["solver_id"] != f"{solver}_{tag}"], alt.assign(solver_id=f"{solver}_{tag}")],
                                ignore_index=True)
                if args.run_tags:
                    LABEL_OVERRIDE[solver] = f"{SOLVER_LABELS.get(solver, solver)} ({run_tag})"
                source_run[solver] = run_tag
                checked = verify_tols(alt).get(source_id)
                if checked:
                    others = sorted({v for s, v in verify_tols(sub).items()
                                     if base_solver(s) != solver and s.endswith(f"_{tag}") and v})
                    print(f"{family} {tag}: {solver} is shown from its {run_tag} run, verified at {checked}{how} "
                          f"(other series: {'; '.join(others) or 'none verified'})")
            n_all = sub.groupby(["dataset", "problem"]).ngroups
            source_ids = {f"{solver}_{tag}": f"{solver}_{run_tag}" for solver, run_tag in source_run.items()}
            missing = missing_problems(sub, excluded, source_ids)
            for solver_id, table in series_table.items():
                table = table.assign(missing=len(missing[solver_id]))
                print(f"{family} {tag}: {source_ids[solver_id]} at the figure's tolerance")
                print(table.to_string(index=False))
                verification.append(table.assign(family=family, verify_rule=series_rule[solver_id], figure=tag))
            for solver_id, names in missing.items():
                if names:
                    more = f" and {len(names) - MISSING_NAMED} more" if len(names) > MISSING_NAMED else ""
                    print(f"warning: {family} {tag}: {source_ids.get(solver_id, solver_id)} has no row for "
                          f"{len(names)} of the {n_all} problems, each charged to it as a failure, and the run's "
                          f"manifest does not exclude them: {', '.join(names[:MISSING_NAMED])}{more}. Its "
                          "shards stopped early or never had them: solve them before using the figure (`bench "
                          f"missing {run_dir}` lists those a shard planned)",
                          file=sys.stderr)
            title = f"{sets_title(family, sub)}, tolerance {tag}, {n_all} problems"
            plot_profile(sub, title, args.out_dir / f"{family}_{tag}_profile.png")
            plot_pair(sub, title, args.out_dir / f"{family}_{tag}_pair.png", family)
            gm = plot_geomean(sub, title, args.out_dir / f"{family}_{tag}_geomean.png", family=family)
            big = largest_quartile(sub, sizes)
            n_big = big.groupby(["dataset", "problem"]).ngroups
            title_big = f"{sets_title(family, big)}, largest quartile ({n_big} problems), tolerance {tag}"
            plot_profile(big, title_big, args.out_dir / f"{family}_{tag}_profile_largest.png")
            plot_pair(big, title_big, args.out_dir / f"{family}_{tag}_pair_largest.png", family)
            gm_big = plot_geomean(big, title_big, args.out_dir / f"{family}_{tag}_geomean_largest.png", family=family)
            if tag == (args.tol_tag or "1e-4"):
                frames[(family, "all")] = (sub, title, dict(LABEL_OVERRIDE))
                frames[(family, "largest")] = (big, title_big, dict(LABEL_OVERRIDE))
            for label, table in (("all", gm), ("largest", gm_big)):
                if table is not None and not table.empty:
                    t = table.copy()
                    t.insert(0, "subset", label)
                    t.insert(0, "tol", tag)
                    t.insert(0, "family", family)
                    t["label"] = [solver_label(s) for s in t["solver_id"]]
                    t["source_run"] = [source_run.get(base_solver(s), tag) for s in t["solver_id"]]
                    # Last, so readers that pick columns by name are unaffected.
                    tols = verify_tols(sub)
                    t["verify_rule"] = [series_rule.get(str(s), rule) for s in t["solver_id"]]
                    t["verify_tol"] = [tols.get(str(s), "") for s in t["solver_id"]]
                    summary.append(t)
            print(f"{family} {tag}: {n_all} problems, largest quartile {n_big}")
    if args.grid:
        plot_grid(frames, args.grid)
        print(args.grid)
    if summary:
        pd.concat(summary).to_csv(args.out_dir / "geomean_summary.csv", index=False)
        print(args.out_dir / "geomean_summary.csv")
    if verification:
        table = pd.concat(verification, ignore_index=True)
        table = table[["family", "verify_rule", *[c for c in table.columns if c not in ("family", "verify_rule")]]]
        table.to_csv(args.out_dir / "verification_summary.csv", index=False)
        print(args.out_dir / "verification_summary.csv")
    for key, tag in use_run.items():
        key_family, _, solver = key.rpartition(":")
        plotted = [family for family in bases if key_family in ("", family)]
        if plotted and solver not in args.exclude_solver and not any(solver in bases[family] for family in plotted):
            # One option list often serves several sets of families, so a known
            # solver may be absent; any other name is a mistake.
            message = f"--use-run {key}={tag}: no {solver} run in {', '.join(plotted)}"
            if solver in SOLVER_LABELS:
                print(f"warning: {message}", file=sys.stderr)
            else:
                failures.append(message)
    if failures:
        sys.exit("\n".join(failures))


if __name__ == "__main__":
    main()
