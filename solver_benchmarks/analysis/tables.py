"""Higher-level benchmark report tables."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solver_benchmarks.analysis.outcomes import success_mask as solved_mask
from solver_benchmarks.analysis.profiles import (
    complete_results,
    deduplicate_for_pivot,
    profile_floor,
)
from solver_benchmarks.analysis.verify import KKT_FIELDS, worst_solution_residuals
from solver_benchmarks.core import status
from solver_benchmarks.core.config import manifest_dataset_entries, slugify
from solver_benchmarks.datasets import get_dataset
from solver_benchmarks.datasets.base import NoBundledDataError, filter_problem_specs_by_size

# Status of a planned solve with no recorded result (see complete_results).
NOT_ATTEMPTED = "not_attempted"

logger = logging.getLogger(__name__)


def one_row_per_solve(
    results: pd.DataFrame,
    *,
    success_statuses: set[str] | None = None,
    metric: str | None = None,
    expected: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The rows a comparison counts: one per ``(dataset, problem, solver)``.

    Duplicated attempts (merged shards, a resume after a settings change)
    resolve as in profiles and geomeans: a success beats a failure, then a
    usable ``metric`` beats a missing one, then the best ``metric``, then
    file order (see ``deduplicate_for_pivot``). The rows stay in file order. With ``expected``, solves that
    were planned but never recorded are added as ``not_attempted`` rows,
    as the geomean and profile charge them (see ``complete_results``).
    """
    if expected is not None:
        results = complete_results(results, expected=expected)
    if results.empty or "problem" not in results or "solver_id" not in results:
        return results
    resolved = deduplicate_for_pivot(
        results.assign(__position=np.arange(len(results))), _problem_keys(results), metric,
        success_statuses=success_statuses,
    )
    return resolved.sort_values("__position", kind="stable").drop(columns="__position")


def solver_metrics(
    results: pd.DataFrame,
    *,
    success_statuses: set[str] | None = None,
    expected: pd.DataFrame | None = None,
    metric: str = "run_time_seconds",
) -> pd.DataFrame:
    """Per-solver counts, rates and run time / iteration statistics.

    Counts are per solve (see :func:`one_row_per_solve`, which resolves a
    duplicated solve by ``metric`` as the profile does); ``total`` is the
    number of solves compared, which the rates are over: every recorded
    solve plus, when ``expected`` is given, the planned ones never
    attempted, so ``success_count + failure_count == total``. ``completed``
    is the number of solves with a recorded result. Totals cover every recorded solve; means,
    medians and maxima only the successful ones, so fast failures do not
    make a solver look fast.
    """
    if success_statuses is None:
        success_statuses = set(status.SOLUTION_PRESENT)
    columns = [
        "solver_id",
        "total",
        "completed",
        "success_count",
        "failure_count",
        "success_rate",
        "failure_rate",
        "run_time_total_seconds",
        "run_time_mean_seconds",
        "run_time_median_seconds",
        "run_time_max_seconds",
        "iterations_total",
        "iterations_mean",
        "iterations_median",
        "iterations_max",
    ]
    results = one_row_per_solve(results, success_statuses=success_statuses, metric=metric, expected=expected)
    if results.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for solver_id, group in results.groupby("solver_id", observed=True):
        total = len(group)
        successful = solved_mask(group, success_statuses)
        success_count = int(successful.sum())
        recorded = int(group["status"].ne(NOT_ATTEMPTED).sum())
        run_times = _numeric_column(group, "run_time_seconds")
        iterations = _numeric_column(group, "iterations")
        success_times = _numeric_column(group[successful], "run_time_seconds")
        success_iterations = _numeric_column(group[successful], "iterations")
        rows.append(
            {
                "solver_id": solver_id,
                "total": int(total),
                "completed": recorded,
                "success_count": success_count,
                "failure_count": int(total - success_count),
                "success_rate": _rate(success_count, total),
                "failure_rate": _rate(total - success_count, total),
                "run_time_total_seconds": _sum(run_times),
                "run_time_mean_seconds": _mean(success_times),
                "run_time_median_seconds": _median(success_times),
                "run_time_max_seconds": _max(success_times),
                "iterations_total": _sum(iterations),
                "iterations_mean": _mean(success_iterations),
                "iterations_median": _median(success_iterations),
                "iterations_max": _max(success_iterations),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values("solver_id")


def kkt_summary(
    results: pd.DataFrame,
    *,
    success_statuses: set[str] | None = None,
    metric: str = "run_time_seconds",
) -> pd.DataFrame:
    """Per-solver summary of KKT residuals on successful optimality claims.

    One row per solve, a duplicated solve resolved by ``metric`` (see
    :func:`one_row_per_solve`). Certificates on problems known to be infeasible or unbounded are
    successes too, but they carry certificate residuals, not these
    (see ``kkt_certificate_summary``), so they are not counted here.
    """
    if success_statuses is None:
        success_statuses = set(status.SOLUTION_PRESENT)
    residual_fields = [
        "primal_res_rel",
        "dual_res_rel",
        "comp_slack",
        "comp_slack_rel",
        "primal_cone_res",
        "dual_cone_res",
        "duality_gap_rel",
    ]
    base_columns = ["solver_id", "success_count", "kkt_count", "kkt_missing"]
    stat_columns = [
        f"{field}_{stat}"
        for field in residual_fields
        for stat in ("median", "p95", "max")
    ]
    columns = base_columns + stat_columns
    if results.empty:
        return pd.DataFrame(columns=columns)

    successful = optimality_successes(results, success_statuses, metric=metric)
    if successful.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for solver_id, group in successful.groupby("solver_id", observed=True):
        row: dict[str, Any] = {
            "solver_id": solver_id,
            "success_count": int(len(group)),
        }
        any_present = pd.Series(False, index=group.index)
        for field in residual_fields:
            col = f"kkt.{field}"
            values = _numeric_column(group, col)
            any_present = any_present | (
                pd.to_numeric(group.get(col, pd.Series(dtype=float)), errors="coerce").notna()
                if col in group
                else pd.Series(False, index=group.index)
            )
            row[f"{field}_median"] = _median(values)
            row[f"{field}_p95"] = _quantile(values, 0.95)
            row[f"{field}_max"] = _max(values)
        row["kkt_count"] = int(any_present.sum())
        row["kkt_missing"] = int(len(group) - row["kkt_count"])
        rows.append(row)
    return pd.DataFrame(rows, columns=columns).sort_values("solver_id")


def claimed_optimal_kkt_thresholds(
    results: pd.DataFrame,
    *,
    success_statuses: set[str] | None = None,
    thresholds: tuple[float, ...] = (1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2),
    metric: str = "run_time_seconds",
) -> pd.DataFrame:
    """Bucket claimed-optimal solves by their worst relative KKT residual.

    For each solver, takes the worst residual of the rows whose status
    indicates a solution is present (one row per solve, a duplicated solve
    resolved by ``metric``), then counts how many of those fall at or below
    each threshold. The residuals are read as verification reads them
    (``verify.worst_solution_residuals``), so the buckets show what a
    verification at each threshold would keep; a claim it would find
    incomplete is counted under ``missing_residuals`` only. A claim is what
    the solver reported: in a KKT-verified frame the rows are selected by
    ``status_reported``, so claims verification demoted are counted too. The
    ``count_above_max`` column flags claims of optimality whose worst
    relative residual exceeds the loosest threshold — a quick way to spot
    solvers labelling dubious solutions as ``optimal``.
    """
    if success_statuses is None:
        success_statuses = set(status.SOLUTION_PRESENT)
    threshold_columns = [f"count_le_{t:.0e}" for t in thresholds]
    columns = [
        "solver_id",
        "claimed_optimal",
        "with_residuals",
        "missing_residuals",
        "worst_max",
        "worst_p95",
        *threshold_columns,
        "count_above_max",
    ]
    if results.empty:
        return pd.DataFrame(columns=columns)
    if not any(f"kkt.{field}" in results for field in KKT_FIELDS):
        return pd.DataFrame(columns=columns)
    results = one_row_per_solve(results, success_statuses=success_statuses, metric=metric)
    claimed = results[_claimed_statuses(results).isin(success_statuses)].copy()
    if claimed.empty:
        return pd.DataFrame(columns=columns)
    claimed["__worst_kkt__"] = worst_solution_residuals(claimed)

    rows = []
    for solver_id, group in claimed.groupby("solver_id", observed=True):
        worst = group["__worst_kkt__"].dropna()
        claimed_optimal = int(len(group))
        with_residuals = int(worst.size)
        missing_residuals = claimed_optimal - with_residuals
        if worst.empty:
            row = {
                "solver_id": solver_id,
                "claimed_optimal": claimed_optimal,
                "with_residuals": with_residuals,
                "missing_residuals": missing_residuals,
                "worst_max": None,
                "worst_p95": None,
                "count_above_max": 0,
                **{column: 0 for column in threshold_columns},
            }
        else:
            row = {
                "solver_id": solver_id,
                "claimed_optimal": claimed_optimal,
                "with_residuals": with_residuals,
                "missing_residuals": missing_residuals,
                "worst_max": float(worst.max()),
                "worst_p95": float(worst.quantile(0.95)),
                "count_above_max": int((worst > thresholds[-1]).sum()),
                **{
                    column: int((worst <= threshold).sum())
                    for column, threshold in zip(threshold_columns, thresholds, strict=True)
                },
            }
        rows.append(row)
    return pd.DataFrame(rows, columns=columns).sort_values("solver_id")


def difficulty_scaling(
    results: pd.DataFrame,
    *,
    size_field: str = "metadata.n",
    metric: str = "run_time_seconds",
    success_statuses: set[str] | None = None,
    bin_count: int = 4,
) -> pd.DataFrame:
    """Median ``metric`` per solver across problems binned by size.

    Each problem is sized once, from any of its rows that recorded
    ``size_field``: the rows of solves killed at the time limit or lost to
    a worker crash carry no dimensions, since the worker records them only
    once it has loaded the problem. Bins are equal-population quantile
    buckets of the sized problems. Each row reports, for one
    ``(solver, bin)`` pair, the bin's size range (over all its problems,
    the same for every solver), the number of solves
    (``problem_count``), the number of successes, and the median / p95 of
    ``metric`` across successful solves (columns ``median_<metric>`` and
    ``p95_<metric>``). Solves of problems no row sized are counted in a row
    per solver with an empty ``size_bin`` and size range.
    """
    if success_statuses is None:
        success_statuses = set(status.SOLUTION_PRESENT)
    median_column, p95_column = f"median_{metric}", f"p95_{metric}"
    columns = [
        "solver_id",
        "size_bin",
        "size_min",
        "size_max",
        "problem_count",
        "success_count",
        median_column,
        p95_column,
    ]
    if results.empty or size_field not in results or metric not in results:
        return pd.DataFrame(columns=columns)

    keys = _problem_keys(results)
    raw_sizes = pd.to_numeric(results[size_field], errors="coerce").astype(float)
    raw_sizes = raw_sizes.where(np.isfinite(raw_sizes))
    sizes = raw_sizes.groupby([results[key] for key in keys], observed=True).first().dropna()
    unique_sizes = sizes.nunique()
    if unique_sizes < 2:
        return pd.DataFrame(columns=columns)
    bins = min(int(bin_count), int(unique_sizes))
    problem_bins = pd.Series(
        pd.qcut(sizes, q=bins, duplicates="drop", labels=False), index=sizes.index
    )
    by_problem = pd.DataFrame({"__size__": sizes, "__bin__": problem_bins})
    bin_ranges = by_problem.groupby("__bin__")["__size__"].agg(["min", "max"])

    frame = one_row_per_solve(results, success_statuses=success_statuses, metric=metric).copy()
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame.join(by_problem, on=keys)
    frame["__bin__"] = frame["__bin__"].fillna(-1).astype(int)

    rows = []
    for (solver_id, bin_id), group in frame.groupby(["solver_id", "__bin__"], observed=True):
        successful = group[solved_mask(group, success_statuses)]
        success_metric = pd.to_numeric(successful[metric], errors="coerce").dropna()
        unknown = bin_id < 0
        rows.append(
            {
                "solver_id": solver_id,
                "size_bin": pd.NA if unknown else int(bin_id),
                "size_min": np.nan if unknown else float(bin_ranges.loc[bin_id, "min"]),
                "size_max": np.nan if unknown else float(bin_ranges.loc[bin_id, "max"]),
                "problem_count": int(len(group)),
                "success_count": int(len(successful)),
                median_column: float(success_metric.median())
                if not success_metric.empty
                else None,
                p95_column: float(success_metric.quantile(0.95))
                if not success_metric.empty
                else None,
            }
        )
    table = pd.DataFrame(rows, columns=columns)
    table["size_bin"] = table["size_bin"].astype("Int64")
    return table.sort_values(["solver_id", "size_bin"], na_position="last").reset_index(drop=True)


def setup_solve_breakdown(
    results: pd.DataFrame,
    *,
    success_statuses: set[str] | None = None,
) -> pd.DataFrame:
    """Per-solver setup vs solve time on successful solves.

    Many adapters split ``run_time_seconds`` into ``setup_time_seconds`` (KKT
    factorization, scaling, internal preprocessing) and
    ``solve_time_seconds`` (the iterative loop). For QP-style direct-method
    solvers the setup phase often dominates and a fast ``solve`` time is
    misleading without that context. Solvers that do not report a split
    appear with ``with_breakdown = 0`` and null statistics.
    """
    if success_statuses is None:
        success_statuses = set(status.SOLUTION_PRESENT)
    columns = [
        "solver_id",
        "with_breakdown",
        "setup_median",
        "solve_median",
        "total_median",
        "setup_share_median",
        "setup_total",
        "solve_total",
    ]
    if results.empty:
        return pd.DataFrame(columns=columns)
    if (
        "setup_time_seconds" not in results
        or "solve_time_seconds" not in results
    ):
        return pd.DataFrame(columns=columns)
    results = one_row_per_solve(results, success_statuses=success_statuses, metric="run_time_seconds")
    successful = results[solved_mask(results, success_statuses)].copy()
    if successful.empty:
        return pd.DataFrame(columns=columns)
    successful["setup_time_seconds"] = pd.to_numeric(
        successful["setup_time_seconds"], errors="coerce"
    )
    successful["solve_time_seconds"] = pd.to_numeric(
        successful["solve_time_seconds"], errors="coerce"
    )

    rows = []
    for solver_id, group in successful.groupby("solver_id", observed=True):
        both = group.dropna(subset=["setup_time_seconds", "solve_time_seconds"])
        if both.empty:
            rows.append(
                {
                    "solver_id": solver_id,
                    "with_breakdown": 0,
                    "setup_median": None,
                    "solve_median": None,
                    "total_median": None,
                    "setup_share_median": None,
                    "setup_total": None,
                    "solve_total": None,
                }
            )
            continue
        setup = both["setup_time_seconds"]
        solve = both["solve_time_seconds"]
        total = setup + solve
        share = setup.divide(total.where(total > 0))
        rows.append(
            {
                "solver_id": solver_id,
                "with_breakdown": int(len(both)),
                "setup_median": float(setup.median()),
                "solve_median": float(solve.median()),
                "total_median": float(total.median()),
                "setup_share_median": float(share.median())
                if share.notna().any()
                else None,
                "setup_total": float(setup.sum()),
                "solve_total": float(solve.sum()),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values("solver_id")


def kkt_certificate_summary(
    results: pd.DataFrame,
    *,
    infeasible_statuses: set[str] | None = None,
    metric: str = "run_time_seconds",
) -> pd.DataFrame:
    """Per-solver validity counts for infeasibility certificates.

    Counts are per solve: a duplicated solve is the attempt
    :func:`one_row_per_solve` keeps with ``metric``. ``cert_count`` counts the claims that recorded a certificate, split into
    ``cert_valid``, ``cert_invalid`` and ``cert_unknown`` (a certificate the
    harness could not check, such as one on a complex PSD cone). Claims from
    adapters that record no certificate are in ``infeasible_count`` only.
    Claims are the statuses the solvers reported (``status_reported`` in a
    KKT-verified frame), and there validity is what the verification decided
    (``verify.certificate``); elsewhere it is the check recorded at solve time
    (``kkt.valid``).
    """
    if infeasible_statuses is None:
        infeasible_statuses = {
            status.PRIMAL_INFEASIBLE,
            status.PRIMAL_INFEASIBLE_INACCURATE,
            status.DUAL_INFEASIBLE,
            status.DUAL_INFEASIBLE_INACCURATE,
        }
    columns = [
        "solver_id",
        "infeasible_count",
        "cert_count",
        "cert_valid",
        "cert_invalid",
        "cert_unknown",
        "Aty_rel_max",
        "Px_rel_max",
    ]
    if results.empty:
        return pd.DataFrame(columns=columns)
    results = one_row_per_solve(results, metric=metric)
    infeasible = results[_claimed_statuses(results).isin(infeasible_statuses)]
    if infeasible.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for solver_id, group in infeasible.groupby("solver_id", observed=True):
        valid = group["kkt.valid"] if "kkt.valid" in group else pd.Series(None, index=group.index, dtype=object)
        if "verify.verdict" in group:
            valid = _verified_certificate_validity(group, valid)
        recorded = valid.notna()
        if "kkt.certificate" in group:
            recorded |= group["kkt.certificate"].notna()
        valid_count = int(valid.map(lambda v: v is True or v is np.True_).sum())
        invalid_count = int(valid.map(lambda v: v is False or v is np.False_).sum())
        aty = _numeric_column(group, "kkt.Aty_rel")
        px = _numeric_column(group, "kkt.Px_rel")
        rows.append(
            {
                "solver_id": solver_id,
                "infeasible_count": int(len(group)),
                "cert_count": int(recorded.sum()),
                "cert_valid": valid_count,
                "cert_invalid": invalid_count,
                "cert_unknown": int(recorded.sum()) - valid_count - invalid_count,
                "Aty_rel_max": _max(aty),
                "Px_rel_max": _max(px),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values("solver_id")


def _claimed_statuses(results: pd.DataFrame) -> pd.Series:
    """The status each row's solver reported: ``status_reported`` in a
    KKT-verified frame, else ``status``."""
    if "status_reported" in results.columns:
        return results["status_reported"].where(results["status_reported"].notna(), results["status"])
    return results["status"]


def _verified_certificate_validity(group: pd.DataFrame, recorded: pd.Series) -> pd.Series:
    """Whether each certificate claim passed verification, as it recorded in
    ``verify.certificate``: None when the certificate could not be fully
    checked (or none was recorded). Copies written before that was recorded
    are read from the verdict: True when kept or promoted, False when demoted
    or when the residual exceeds the row's tolerance. Rows the verification
    did not judge keep ``recorded`` (``kkt.valid``)."""
    accurate = status.CERTIFICATE_SUCCESS[status.EXPECT_INFEASIBLE]
    worst, cert_tol = (
        pd.to_numeric(group[name], errors="coerce") if name in group else pd.Series(np.nan, index=group.index)
        for name in ("verify.worst", "verify.tol")
    )
    decided = (
        group["verify.certificate"] if "verify.certificate" in group
        else pd.Series(None, index=group.index, dtype=object)
    )
    out: list[bool | None] = []
    for row_decided, row_verdict, row_status, row_worst, row_tol, fallback in zip(
        decided, group["verify.verdict"], group["status"], worst, cert_tol, recorded, strict=True
    ):
        if pd.notna(row_decided):
            out.append(bool(row_decided))
        elif row_verdict == "promoted":
            out.append(True)
        elif row_verdict == "demoted":
            out.append(False)
        elif row_verdict in ("unverified_certificate", "missing_residuals"):
            out.append(None)
        elif row_verdict == "kept":
            # An accurate claim kept passed; an inaccurate one kept was not
            # promoted: it failed, or could not be fully checked.
            if row_status in accurate:
                out.append(True)
            else:
                out.append(False if pd.notna(row_worst) and pd.notna(row_tol) and row_worst > row_tol else None)
        else:
            out.append(fallback)
    return pd.Series(out, index=group.index, dtype=object)


def failure_rates(
    results: pd.DataFrame,
    *,
    success_statuses: set[str] | None = None,
    expected: pd.DataFrame | None = None,
    metric: str = "run_time_seconds",
) -> pd.DataFrame:
    """Per-solver success and failure rates, one count per solve.

    A duplicated solve counts as the attempt :func:`one_row_per_solve`
    keeps with ``metric``. With ``expected``, planned solves that were never recorded count as
    failures under the status ``not_attempted``, as in the geomean.
    """
    if success_statuses is None:
        success_statuses = set(status.SOLUTION_PRESENT)
    columns = [
        "solver_id",
        "total",
        "success_count",
        "failure_count",
        "success_rate",
        "failure_rate",
        "statuses",
    ]
    results = one_row_per_solve(results, success_statuses=success_statuses, metric=metric, expected=expected)
    if results.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for solver_id, group in results.groupby("solver_id", observed=True):
        total = len(group)
        successful = solved_mask(group, success_statuses)
        success_count = int(successful.sum())
        status_counts = group["status"].value_counts(dropna=False).sort_index()
        rows.append(
            {
                "solver_id": solver_id,
                "total": int(total),
                "success_count": success_count,
                "failure_count": int(total - success_count),
                "success_rate": success_count / total if total else 0.0,
                "failure_rate": (total - success_count) / total if total else 0.0,
                "statuses": ", ".join(
                    f"{status_name}={count}"
                    for status_name, count in status_counts.items()
                ),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values("solver_id")


def _completed_by_pair(
    results: pd.DataFrame, has_dataset_col: bool
) -> tuple[dict[tuple[str, str | None], set[str]], dict[tuple[str, str | None], int]]:
    """Per-``(solver_id, dataset)`` completed-problem set + duplicate-row count.

    Replaces the per-(solver, dataset) ``results[results["solver_id"] == sid]``
    boolean masks in ``completion_summary`` and ``missing_results`` (each O(N)
    over the full results frame, called 144*N_datasets times on a big sweep)
    with a single ``groupby`` pass and dict lookups. ``dataset`` key is
    ``None`` for legacy single-dataset run dirs without a ``dataset`` column.
    """
    completed: dict[tuple[str, str | None], set[str]] = {}
    duplicates: dict[tuple[str, str | None], int] = {}
    if results.empty:
        return completed, duplicates
    # Split single-key vs multi-key explicitly: in current pandas,
    # ``groupby(["solver_id"])`` (list of length 1) yields *tuple* keys
    # while ``groupby("solver_id")`` yields scalars, and conflating the
    # two silently breaks the dict lookup downstream.
    if has_dataset_col:
        for (sid, dname), group in results.groupby(
            ["solver_id", "dataset"], observed=True
        ):
            key: tuple[str, str | None] = (str(sid), str(dname))
            completed[key] = set(group["problem"])
            duplicates[key] = int(group.duplicated(["problem", "solver_id"]).sum())
    else:
        for sid, group in results.groupby("solver_id", observed=True):
            key = (str(sid), None)
            completed[key] = set(group["problem"])
            duplicates[key] = int(group.duplicated(["problem", "solver_id"]).sum())
    return completed, duplicates


def expected_jobs(
    manifest: dict,
    *,
    repo_root: str | Path | None = None,
    data_root: str | Path | None = None,
    unknown: dict[str, str] | None = None,
) -> dict[tuple[str, str], set[str]]:
    """Return ``{(solver_id, dataset_id): expected problem names}`` for a manifest.

    A plain run expects every configured solver on every configured dataset.
    A merged run (``bench merge``) records each source's own selection under
    ``derived.selections`` as ``{"datasets": [entries], "solvers": [ids]}``
    groups; the expectation is then the union of the groups, so shards that
    ran different solvers on different datasets, or different problem
    selections per solver, do not cross into jobs nobody planned.

    ``data_root`` and ``unknown`` are as for ``_expected_by_dataset``.
    """
    config = manifest.get("config") or {}
    selections = (manifest.get("derived") or {}).get("selections") or [
        {
            "datasets": manifest_dataset_entries(config),
            "solvers": [str(solver.get("id")) for solver in config.get("solvers") or []],
        }
    ]
    jobs: dict[tuple[str, str], set[str]] = {}
    for group in selections:
        expected = _expected_by_dataset(
            {"datasets": group.get("datasets") or []},
            repo_root=repo_root,
            data_root=data_root,
            unknown=unknown,
        )
        for solver_id in group.get("solvers") or []:
            for dataset_id, problems in expected.items():
                jobs.setdefault((str(solver_id), str(dataset_id)), set()).update(problems)
    return jobs


@functools.lru_cache(maxsize=8)
def _expected_jobs_cached(
    manifest_path_str: str,
    repo_root_str: str | None,
    data_root_str: str | None,
    manifest_mtime_ns: int,  # noqa: ARG001  (cache invalidator)
) -> tuple[dict[tuple[str, str], set[str]], dict[str, str]]:
    """Cached ``expected_jobs``, keyed like ``_expected_by_dataset_cached``.

    Returns the jobs and ``{dataset_id: message}`` for the datasets whose
    expected problems are unknown (see ``_expected_by_dataset``).
    """
    manifest = json.loads(Path(manifest_path_str).read_text())
    unknown: dict[str, str] = {}
    jobs = expected_jobs(manifest, repo_root=repo_root_str, data_root=data_root_str, unknown=unknown)
    return jobs, unknown


def _jobs_for_run(
    manifest_path: Path, repo_root: str | Path | None, data_root: str | Path | None
) -> tuple[dict[tuple[str, str], set[str]], dict[str, str]]:
    return _expected_jobs_cached(
        str(manifest_path.resolve()),
        str(repo_root) if repo_root is not None else None,
        str(data_root) if data_root is not None else None,
        manifest_path.stat().st_mtime_ns,
    )


def expected_problems_unknown(
    run_dir: str | Path,
    *,
    repo_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> dict[str, str]:
    """``{dataset_id: message}`` for the datasets of a run whose expected problems are unknown.

    That is the case when no data for the dataset is found on this machine
    and the run's ``include`` list cannot stand in for the listing. Completion
    of such a dataset cannot be checked: ``completion_summary`` leaves its
    counts empty and marks it incomplete, and ``missing_results`` has no rows
    for it.
    """
    manifest_path = Path(run_dir) / "manifest.json"
    if not manifest_path.exists():
        return {}
    return dict(_jobs_for_run(manifest_path, repo_root, data_root)[1])


def _ordered_jobs(jobs: dict[tuple[str, str], set[str]], manifest_path: Path) -> list[tuple[str, str]]:
    """Order ``(solver, dataset)`` jobs by the configured solver order, then dataset."""
    config = json.loads(manifest_path.read_text()).get("config") or {}
    solver_order = {str(s.get("id")): i for i, s in enumerate(config.get("solvers") or [])}
    dataset_order = {str(d.get("id") or d.get("name")): i for i, d in enumerate(config.get("datasets") or [])}
    return sorted(
        jobs,
        key=lambda job: (
            solver_order.get(job[0], len(solver_order)),
            job[0],
            dataset_order.get(job[1], len(dataset_order)),
            job[1],
        ),
    )


def completion_summary(
    run_dir: str | Path,
    results: pd.DataFrame | None = None,
    *,
    repo_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> pd.DataFrame:
    """Expected, completed, missing, unexpected and duplicated rows per (solver, dataset).

    A dataset whose expected problems are unknown (``expected_problems_unknown``)
    gets empty ``expected``, ``missing`` and ``unexpected`` counts and
    ``complete`` False. Pairs with rows but no planned solve are not checked;
    ``rows_outside_manifest`` lists them.
    """
    run_dir = Path(run_dir)
    if results is None:
        from solver_benchmarks.analysis.load import load_results

        # Which rows exist, not their statuses: an unresolvable requested
        # tolerance must not stop a completion check.
        results = load_results(run_dir, verify=False)
    manifest_path = run_dir / "manifest.json"
    columns = [
        "solver_id",
        "dataset",
        "expected",
        "completed",
        "missing",
        "unexpected",
        "duplicate_rows",
        "complete",
    ]
    if not manifest_path.exists():
        return pd.DataFrame(columns=columns)

    jobs, unknown = _jobs_for_run(manifest_path, repo_root, data_root)

    has_dataset_col = not results.empty and "dataset" in results.columns
    completed_by_pair, duplicates_by_pair = _completed_by_pair(results, has_dataset_col)

    rows = []
    for solver_id, dataset_name in _ordered_jobs(jobs, manifest_path):
        expected_set = jobs[(solver_id, dataset_name)]
        key: tuple[str, str | None] = (
            (str(solver_id), str(dataset_name))
            if has_dataset_col
            else (str(solver_id), None)
        )
        completed_problems = completed_by_pair.get(key, set())
        duplicate_rows = duplicates_by_pair.get(key, 0)
        if dataset_name in unknown:
            rows.append(
                {
                    "solver_id": solver_id,
                    "dataset": dataset_name,
                    "expected": None,
                    "completed": len(completed_problems),
                    "missing": None,
                    "unexpected": None,
                    "duplicate_rows": duplicate_rows,
                    "complete": False,
                }
            )
            continue
        missing = len(expected_set - completed_problems)
        unexpected = len(completed_problems - expected_set)
        rows.append(
            {
                "solver_id": solver_id,
                "dataset": dataset_name,
                "expected": len(expected_set),
                "completed": len(completed_problems),
                "missing": int(missing),
                "unexpected": int(unexpected),
                "duplicate_rows": duplicate_rows,
                "complete": missing == 0
                and unexpected == 0
                and duplicate_rows == 0,
            }
        )

    table = pd.DataFrame(rows, columns=columns)
    if unknown:
        table = table.astype({"expected": "Int64", "missing": "Int64", "unexpected": "Int64"})
    return table


def rows_outside_manifest(
    run_dir: str | Path,
    results: pd.DataFrame,
    *,
    repo_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> pd.DataFrame:
    """Recorded rows per ``(solver, dataset)`` pair the manifest plans no solve for.

    A run directory used again with another config keeps the rows of the
    solvers and datasets the new config does not name (each ``bench run``
    rewrites the manifest), and merges written before ``derived.selections``
    plan only the first shard. Comparisons use these rows; completion checks
    know nothing about them. Empty without a manifest.
    """
    columns = ["solver_id", "dataset", "rows"]
    manifest_path = Path(run_dir) / "manifest.json"
    if results.empty or not manifest_path.exists():
        return pd.DataFrame(columns=columns)
    jobs, _ = _jobs_for_run(manifest_path, repo_root, data_root)
    planned_solvers = {solver_id for solver_id, _ in jobs}
    has_dataset = "dataset" in results.columns
    keys = ["solver_id", "dataset"] if has_dataset else ["solver_id"]
    counts = results.groupby(keys, observed=True).size().reset_index(name="rows")
    outside = [
        (str(row.solver_id), str(row.dataset)) not in jobs if has_dataset else str(row.solver_id) not in planned_solvers
        for row in counts.itertuples()
    ]
    return counts[outside].reindex(columns=columns).reset_index(drop=True)


def rows_outside_manifest_text(outside: pd.DataFrame, *, shown: int = 5) -> str:
    """``outside`` (:func:`rows_outside_manifest`) in one sentence, "" when it is empty."""
    if outside.empty:
        return ""
    pairs = [
        f"{row.solver_id}{'' if pd.isna(row.dataset) else f' on {row.dataset}'} ({row.rows})"
        for row in outside.itertuples()
    ]
    named = ", ".join(pairs[:shown]) + (f" and {len(pairs) - shown} more" if len(pairs) > shown else "")
    rows, what = int(outside["rows"].sum()), "solver/dataset pair" + ("" if len(pairs) == 1 else "s")
    return (
        f"{rows} row{'' if rows == 1 else 's'} of {len(pairs)} {what} the manifest does not plan "
        f"{'is' if rows == 1 else 'are'} compared too, but not checked for completeness: {named}."
    )


def missing_results(
    run_dir: str | Path,
    results: pd.DataFrame | None = None,
    *,
    repo_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> pd.DataFrame:
    """Expected ``(solver, dataset, problem)`` results the run has not recorded.

    A dataset whose expected problems are unknown (``expected_problems_unknown``)
    has no rows here.
    """
    run_dir = Path(run_dir)
    if results is None:
        from solver_benchmarks.analysis.load import load_results

        # Which rows exist, not their statuses: an unresolvable requested
        # tolerance must not stop a completion check.
        results = load_results(run_dir, verify=False)
    manifest_path = run_dir / "manifest.json"
    columns = ["solver_id", "dataset", "problem"]
    if not manifest_path.exists():
        return pd.DataFrame(columns=columns)

    jobs, _ = _jobs_for_run(manifest_path, repo_root, data_root)

    has_dataset_col = not results.empty and "dataset" in results.columns
    completed_by_pair, _ = _completed_by_pair(results, has_dataset_col)

    rows = []
    for solver_id, dataset_name in _ordered_jobs(jobs, manifest_path):
        expected_set = jobs[(solver_id, dataset_name)]
        key: tuple[str, str | None] = (
            (str(solver_id), str(dataset_name))
            if has_dataset_col
            else (str(solver_id), None)
        )
        completed = completed_by_pair.get(key, set())
        for problem in sorted(expected_set - completed):
            rows.append(
                {
                    "solver_id": solver_id,
                    "dataset": dataset_name,
                    "problem": problem,
                }
            )

    return pd.DataFrame(rows, columns=columns)


def pairwise_speedups(
    results: pd.DataFrame,
    *,
    metric: str = "run_time_seconds",
    success_statuses: set[str] | None = None,
    tie_rtol: float = 1.0e-3,
) -> pd.DataFrame:
    if success_statuses is None:
        success_statuses = set(status.SOLUTION_PRESENT)
    has_dataset = not results.empty and "dataset" in results.columns
    base_columns = [
        "solver_a",
        "solver_b",
        "common_successes",
        "a_wins",
        "b_wins",
        "ties",
        "median_speedup_a_over_b",
        "geomean_speedup_a_over_b",
    ]
    if has_dataset:
        winner_columns = [
            "biggest_a_win_dataset",
            "biggest_a_win_problem",
            "biggest_a_win_speedup",
            "biggest_b_win_dataset",
            "biggest_b_win_problem",
            "biggest_b_win_speedup",
        ]
    else:
        winner_columns = [
            "biggest_a_win_problem",
            "biggest_a_win_speedup",
            "biggest_b_win_problem",
            "biggest_b_win_speedup",
        ]
    columns = base_columns + winner_columns
    if results.empty or metric not in results:
        return pd.DataFrame(columns=columns)

    successful = successful_metric_values(results, metric, success_statuses)
    keys = _problem_keys(successful)
    index = keys[0] if len(keys) == 1 else keys
    pivot = successful.pivot_table(
        index=index,
        columns="solver_id",
        values=metric,
        aggfunc="first",
    )
    # Drop the per-pair pandas indexing (``pivot[[a,b]].dropna()``) and
    # operate on the underlying numpy matrix instead. With N solvers each
    # pair previously paid the cost of one DataFrame slice + one dropna +
    # several pd.Series reductions; profiling on a 144-solver / 432k-row
    # sweep showed this function dominating ``bench report`` (32 s of 79 s
    # on master). The vectorized form: convert pivot to a (n_problems,
    # n_solvers) numpy array once, build a finite-mask matrix once, then
    # per pair do two boolean slices and the per-pair stats with numpy
    # primitives. Same outputs, ~10× speedup at this scale.
    sorted_solvers = sorted(pivot.columns)
    if not sorted_solvers:
        return pd.DataFrame(columns=columns)
    pivot = pivot[sorted_solvers]
    mat = pivot.to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(mat)
    index_values = pivot.index.to_numpy()
    rows = []
    for i, j in combinations(range(len(sorted_solvers)), 2):
        solver_a = sorted_solvers[i]
        solver_b = sorted_solvers[j]
        mask = finite[:, i] & finite[:, j]
        n_common = int(mask.sum())
        if n_common == 0:
            rows.append(_empty_pairwise_row(solver_a, solver_b, has_dataset=has_dataset))
            continue
        a_vals = mat[mask, i]
        b_vals = mat[mask, j]
        speedup = b_vals / a_vals
        max_idx = int(np.argmax(speedup))
        min_idx = int(np.argmin(speedup))
        common_index = index_values[mask]
        biggest_a_key = common_index[max_idx]
        biggest_b_key = common_index[min_idx]
        row = {
            "solver_a": solver_a,
            "solver_b": solver_b,
            "common_successes": n_common,
            "a_wins": int(np.sum(speedup > 1.0 + tie_rtol)),
            "b_wins": int(np.sum(speedup < 1.0 / (1.0 + tie_rtol))),
            "ties": int(
                np.sum(
                    (speedup <= 1.0 + tie_rtol) & (speedup >= 1.0 / (1.0 + tie_rtol))
                )
            ),
            "median_speedup_a_over_b": float(np.median(speedup)),
            "geomean_speedup_a_over_b": float(np.exp(np.mean(np.log(speedup)))),
        }
        if has_dataset:
            row["biggest_a_win_dataset"] = biggest_a_key[0]
            row["biggest_a_win_problem"] = biggest_a_key[1]
            row["biggest_b_win_dataset"] = biggest_b_key[0]
            row["biggest_b_win_problem"] = biggest_b_key[1]
        else:
            row["biggest_a_win_problem"] = biggest_a_key
            row["biggest_b_win_problem"] = biggest_b_key
        row["biggest_a_win_speedup"] = float(speedup[max_idx])
        row["biggest_b_win_speedup"] = float(1.0 / speedup[min_idx])
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def objective_spreads(
    results: pd.DataFrame,
    *,
    success_statuses: set[str] | None = None,
    metric: str = "run_time_seconds",
) -> pd.DataFrame:
    """Spread of the objective values solvers reached on each problem.

    A duplicated solve contributes the objective of the attempt
    :func:`one_row_per_solve` keeps with ``metric``, as in every other view.
    """
    if success_statuses is None:
        success_statuses = set(status.SOLUTION_PRESENT)
    has_dataset = not results.empty and "dataset" in results.columns
    columns = [
        *(("dataset",) if has_dataset else ()),
        "problem",
        "solver_count",
        "objective_min",
        "objective_max",
        "absolute_spread",
        "relative_spread",
        "solver_min",
        "solver_max",
    ]
    if results.empty or "objective_value" not in results:
        return pd.DataFrame(columns=columns)

    results = one_row_per_solve(results, success_statuses=success_statuses, metric=metric)
    successful = results[solved_mask(results, success_statuses)].copy()
    successful["objective_value"] = pd.to_numeric(
        successful["objective_value"], errors="coerce"
    )
    successful = successful[np.isfinite(successful["objective_value"])]
    keys = _problem_keys(successful)
    index = keys[0] if len(keys) == 1 else keys
    pivot = successful.pivot_table(
        index=index,
        columns="solver_id",
        values="objective_value",
        aggfunc="first",
    )
    # Vectorized over the pivot's rows: replaces an iterrows loop where
    # every problem incurred a Python-level dict construction plus six
    # per-row pandas calls (.min/.max/.median/.idxmin/.idxmax/.dropna).
    # The same statistics computed with axis=1 reductions skip all of
    # the Python-loop overhead.
    solver_count = pivot.notna().sum(axis=1)
    keep = solver_count >= 2
    if not keep.any():
        return pd.DataFrame(columns=columns)
    filt = pivot.loc[keep]
    objective_min = filt.min(axis=1)
    objective_max = filt.max(axis=1)
    reference = filt.median(axis=1).abs().clip(lower=1.0)
    absolute_spread = objective_max - objective_min
    out = pd.DataFrame(
        {
            "solver_count": solver_count.loc[keep].astype(int),
            "objective_min": objective_min.astype(float),
            "objective_max": objective_max.astype(float),
            "absolute_spread": absolute_spread.astype(float),
            "relative_spread": (absolute_spread / reference).astype(float),
            "solver_min": filt.idxmin(axis=1).astype(str),
            "solver_max": filt.idxmax(axis=1).astype(str),
        }
    ).reset_index()
    return out.reindex(columns=columns).sort_values(
        ["relative_spread", "absolute_spread"], ascending=False
    ).reset_index(drop=True)


def slowest_solves(
    results: pd.DataFrame,
    *,
    metric: str = "run_time_seconds",
    limit: int = 25,
) -> pd.DataFrame:
    keys = _problem_keys(results) if not results.empty else ["problem"]
    columns = [
        *keys,
        "solver_id",
        "status",
        metric,
        "iterations",
        "objective_value",
        "artifact_dir",
        "error",
    ]
    columns = list(dict.fromkeys(columns))
    if results.empty or metric not in results:
        return pd.DataFrame(columns=columns)
    frame = results.copy()
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame[np.isfinite(frame[metric])]
    available = [column for column in columns if column in frame]
    return frame.sort_values(metric, ascending=False)[available].head(limit).reset_index(drop=True)


def failures_with_successful_alternatives(
    results: pd.DataFrame,
    *,
    metric: str = "run_time_seconds",
    success_statuses: set[str] | None = None,
) -> pd.DataFrame:
    if success_statuses is None:
        success_statuses = set(status.SOLUTION_PRESENT)
    keys = _problem_keys(results) if not results.empty else ["problem"]
    columns = [
        *keys,
        "solver_id",
        "status",
        "status_reported",
        "verify.reason",
        "best_success_solver",
        f"best_success_{metric}",
        "artifact_dir",
        "error",
    ]
    if results.empty:
        return pd.DataFrame(columns=columns)

    frame = one_row_per_solve(results, success_statuses=success_statuses, metric=metric).copy()
    if metric in frame:
        frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    solved = solved_mask(frame, success_statuses)
    successes = frame[solved].copy()
    failures = frame[~solved].copy()
    if successes.empty or failures.empty:
        return pd.DataFrame(columns=columns)

    success_metric = metric if metric in successes else "solver_id"
    best_successes = successes.sort_values(success_metric).groupby(keys, observed=True).first()
    # Vectorized join over (dataset, problem) keys: replaces a per-row
    # iterrows loop that did one MultiIndex.get() per failure. Build the
    # right-hand frame from best_successes with the columns the output
    # actually needs, then inner-merge on keys (inner = drop failures
    # whose problem has no successful alternative).
    best_lookup = best_successes[["solver_id"]].rename(
        columns={"solver_id": "best_success_solver"}
    )
    if metric in best_successes.columns:
        best_lookup[f"best_success_{metric}"] = best_successes[metric]
    best_lookup = best_lookup.reset_index()
    failure_columns = [
        col for col in (*keys, "solver_id", "status", "status_reported", "verify.reason", "artifact_dir", "error")
        if col in failures.columns
    ]
    merged = failures[failure_columns].merge(best_lookup, on=keys, how="inner")
    return merged.reindex(columns=columns)


def _problem_keys(results: pd.DataFrame) -> list[str]:
    """Return the row-identity columns for problem-keyed tables.

    Multi-dataset runs can have the same ``problem`` name in different
    datasets (e.g. ``afiro`` in two LP bundles), so any pivot/merge that
    keys on ``problem`` alone silently collapses them and can attach the
    wrong dimensions or status. Use ``(dataset, problem)`` whenever the
    frame carries a ``dataset`` column; fall back to ``("problem",)`` for
    legacy frames or empty inputs.
    """
    if "dataset" in results.columns:
        return ["dataset", "problem"]
    return ["problem"]


def status_matrix(results: pd.DataFrame, *, metric: str = "run_time_seconds") -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    keys = _problem_keys(results)
    index = keys[0] if len(keys) == 1 else keys
    # One row per solve, resolved as everywhere else (see deduplicate_for_pivot).
    deduped = deduplicate_for_pivot(results, keys, metric)
    return deduped.pivot_table(
        index=index,
        columns="solver_id",
        values="status",
        aggfunc="first",
        fill_value="missing",
    ).sort_index()


def problem_solver_comparison(
    results: pd.DataFrame,
    *,
    fields: tuple[str, ...] = (
        "status",
        "run_time_seconds",
        "iterations",
        "objective_value",
    ),
    metric: str = "run_time_seconds",
    dimensions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per problem with each solver's fields side by side.

    A duplicated solve shows the row profiles and geomeans count: the
    success, then the best ``metric``. ``dimensions`` (as from
    :func:`problem_dimensions`) defaults to the dimensions of ``results``;
    a caller whose frame is already resolved passes those of the raw rows,
    so a size recorded only by a discarded duplicate is kept.
    """
    if results.empty:
        return pd.DataFrame()

    keys = _problem_keys(results)
    if dimensions is None:
        dimensions = problem_dimensions(results)
    results = deduplicate_for_pivot(results, keys, metric)
    output = (
        results[keys]
        .dropna(subset=["problem"])
        .drop_duplicates()
        .sort_values(keys)
        .reset_index(drop=True)
    )
    if not dimensions.empty:
        output = output.merge(dimensions, on=keys, how="left")

    # Build the master row index once. Each per-solver lookup is then a
    # single vectorized reindex against this index, instead of a Python
    # list-comprehension of MultiIndex .get() calls. New columns are
    # accumulated in a dict and joined at the end with a single concat,
    # which avoids the O(N*M) DataFrame fragmentation cost of inserting
    # M columns one at a time (pandas' "highly fragmented" warning).
    output_index = (
        pd.Index(output[keys[0]])
        if len(keys) == 1
        else pd.MultiIndex.from_frame(output[keys])
    )
    new_cols: dict[str, np.ndarray] = {}
    for solver_id in sorted(results["solver_id"].dropna().unique()):
        solver_rows = (
            results.loc[results["solver_id"] == solver_id]
            .dropna(subset=["problem"])
            .set_index(keys)
        )
        for field in fields:
            if field not in solver_rows.columns:
                continue
            new_cols[f"{solver_id}__{field}"] = (
                solver_rows[field].reindex(output_index).to_numpy()
            )

    if new_cols:
        output = pd.concat(
            [output, pd.DataFrame(new_cols, index=output.index)],
            axis=1,
        )
    return output


def solver_problem_tables(
    results: pd.DataFrame, *, dimensions: pd.DataFrame | None = None
) -> dict[str, pd.DataFrame]:
    """One table per solver of its rows, with each problem's dimensions.

    ``dimensions`` (as from :func:`problem_dimensions`) defaults to the
    dimensions of ``results``. Complementary slackness is shown absolute
    (``kkt.comp_slack``, in objective units) and relative
    (``kkt.comp_slack_rel``, scaled like the duality gap) for inspection
    only: verification does not check it, so neither column changes a
    status. A residual a row did not record (a failed solve, an
    infeasibility certificate) is blank.
    """
    if results.empty:
        return {}
    if dimensions is None:
        dimensions = problem_dimensions(results)
    keys = _problem_keys(results)
    tables = {}
    base_columns = [
        *keys,
        "problem_kind",
        "status",
        # what the solver reported, and why verification kept or changed it
        "status_reported",
        "verify.reason",
        "run_time_seconds",
        "iterations",
        "objective_value",
        "kkt.primal_res_rel",
        "kkt.dual_res_rel",
        "kkt.comp_slack",
        # display only, like kkt.comp_slack (see the docstring)
        "kkt.comp_slack_rel",
        "kkt.duality_gap_rel",
        "artifact_dir",
        "error",
    ]
    # The set of columns kept per solver and the per-solver dimension
    # overlap don't actually depend on the solver — every group is a
    # slice of the same parent frame. Hoist both out of the loop and
    # build a single keys-indexed dimension frame for the join, instead
    # of repeating ``merge`` (and a column-list rebuild) for every solver.
    available = [column for column in base_columns if column in results.columns]
    dim_indexed: pd.DataFrame | None = None
    if not dimensions.empty:
        overlapping = [
            column
            for column in dimensions.columns
            if column in available and column not in keys
        ]
        dim_columns = dimensions.drop(columns=overlapping, errors="ignore")
        if not dim_columns.empty and any(col not in keys for col in dim_columns.columns):
            dim_indexed = dim_columns.set_index(keys)
    for solver_id, group in results.groupby("solver_id", observed=True):
        table = group[available].sort_values(keys).reset_index(drop=True)
        if dim_indexed is not None:
            table = table.join(dim_indexed, on=keys, how="left")
        tables[str(solver_id)] = table
    return tables


def problem_dimensions(results: pd.DataFrame) -> pd.DataFrame:
    keys = _problem_keys(results)
    if results.empty:
        return pd.DataFrame(columns=keys)
    dimension_columns = [
        column
        for column in [
            "problem_kind",
            "metadata.n",
            "metadata.m",
            "metadata.nnz_p",
            "metadata.nnz_a",
            "metadata.rows",
            "metadata.cols",
        ]
        if column in results
    ]
    if not dimension_columns:
        unique = (
            results[keys]
            .dropna(subset=["problem"])
            .drop_duplicates()
            .sort_values(keys)
            .reset_index(drop=True)
        )
        return unique
    # Rows of killed or crashed solves carry no dimensions (the worker
    # records them once it has loaded the problem), so take each column's
    # first recorded value over all rows of the problem.
    dimensions = (
        results[[*keys, *dimension_columns]]
        .groupby(keys, sort=True, observed=True)
        .first()
        .reset_index()
    )
    return dimensions.rename(
        columns={
            "metadata.n": "n",
            "metadata.m": "m",
            "metadata.nnz_p": "nnz_p",
            "metadata.nnz_a": "nnz_a",
            "metadata.rows": "rows",
            "metadata.cols": "cols",
        }
    )


def performance_ratio_matrix(
    results: pd.DataFrame,
    *,
    metric: str = "run_time_seconds",
    success_statuses: set[str] | None = None,
) -> pd.DataFrame:
    if success_statuses is None:
        success_statuses = set(status.SOLUTION_PRESENT)
    if results.empty or metric not in results:
        return pd.DataFrame()
    successful = successful_metric_values(results, metric, success_statuses)
    keys = _problem_keys(successful)
    index = keys[0] if len(keys) == 1 else keys
    pivot = successful.pivot_table(
        index=index,
        columns="solver_id",
        values=metric,
        aggfunc="first",
    )
    if pivot.empty:
        return pivot
    best = pivot.min(axis=1)
    return pivot.divide(best, axis=0).sort_index()


def successful_metric_values(
    results: pd.DataFrame, metric: str, success_statuses: set[str]
) -> pd.DataFrame:
    """Successful solves with a usable ``metric``, one per solve, floored.

    Ratio views share the profile's convention: values are floored at its
    resolution (0.01 s for times, 1 iteration), so a solve in presolve
    (0 iterations) or under the timer's resolution is a tie at the floor
    rather than dropped or a huge ratio. Values that remain zero (metrics
    without a floor) cannot form a ratio and are left out.
    """
    successful = results[solved_mask(results, success_statuses)].copy()
    successful[metric] = pd.to_numeric(successful[metric], errors="coerce")
    successful = successful[np.isfinite(successful[metric]) & successful[metric].ge(0.0)]
    successful[metric] = successful[metric].clip(lower=profile_floor(metric))
    successful = successful[successful[metric] > 0.0]
    return deduplicate_for_pivot(successful, _problem_keys(successful), metric, success_statuses=success_statuses)


def optimality_successes(
    results: pd.DataFrame, success_statuses: set[str], *, metric: str = "run_time_seconds"
) -> pd.DataFrame:
    """Successful solves that claim optimality (not certificates), one per solve.

    A duplicated solve is the attempt :func:`one_row_per_solve` keeps with ``metric``.
    """
    results = one_row_per_solve(results, success_statuses=success_statuses, metric=metric)
    if results.empty:
        return results
    return results[solved_mask(results, success_statuses) & results["status"].isin(success_statuses)]


def report_file_names(ids: Iterable[str]) -> dict[str, str]:
    """The report file name (without extension) of each solver or dataset id.

    A name is the id's artifact-directory slug (``core.config.slugify``,
    which keeps ``+`` and ``=``, so ``x=1e-06`` and ``x=1e+06`` differ).
    Ids whose slugs still coincide, compared case-insensitively as on macOS
    and Windows file systems (merged runs, dataset ids, ids the config check
    never saw), all get ``<slug>~<first 8 hex digits of the id's SHA-256>``
    instead, so none overwrites another. ``~`` is outside the slug
    alphabet, so such a name cannot coincide with a plain slug, and each
    id's name does not depend on the order of ``ids``.
    """
    unique = sorted(set(ids))
    groups: dict[str, list[str]] = {}
    for value in unique:
        groups.setdefault(slugify(value).lower(), []).append(value)
    names = {}
    for value in unique:
        slug = slugify(value)
        if len(groups[slug.lower()]) > 1:
            slug = f"{slug}~{hashlib.sha256(value.encode()).hexdigest()[:8]}"
        names[value] = slug
    return names


def _empty_pairwise_row(solver_a: str, solver_b: str, *, has_dataset: bool = False) -> dict:
    row = {
        "solver_a": solver_a,
        "solver_b": solver_b,
        "common_successes": 0,
        "a_wins": 0,
        "b_wins": 0,
        "ties": 0,
        "median_speedup_a_over_b": None,
        "geomean_speedup_a_over_b": None,
    }
    if has_dataset:
        row["biggest_a_win_dataset"] = None
        row["biggest_b_win_dataset"] = None
    row["biggest_a_win_problem"] = None
    row["biggest_a_win_speedup"] = None
    row["biggest_b_win_problem"] = None
    row["biggest_b_win_speedup"] = None
    return row


def _numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").dropna()


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _sum(values: pd.Series):
    return None if values.empty else float(values.sum())


def _mean(values: pd.Series):
    return None if values.empty else float(values.mean())


def _median(values: pd.Series):
    return None if values.empty else float(values.median())


def _max(values: pd.Series):
    return None if values.empty else float(values.max())


def _quantile(values: pd.Series, q: float):
    return None if values.empty else float(values.quantile(q))


@functools.cache
def _warn_once(message: str) -> None:
    """Log ``message`` as a warning the first time it comes up in this process.

    The expected problems of a run are worked out by more than one cached
    helper per command; each would otherwise repeat the same warning.
    """
    logger.warning(message)


def _expected_by_dataset(
    config: dict,
    *,
    repo_root: str | Path | None = None,
    data_root: str | Path | None = None,
    unknown: dict[str, str] | None = None,
) -> dict[str, set[str]]:
    """Return ``{dataset_id: set_of_expected_problem_names}`` for a manifest.

    Handles both the new ``datasets:`` list shape and the legacy
    ``dataset: name`` + ``dataset_options`` shape via
    ``manifest_dataset_entries``. Keys are dataset *ids* (the per-entry
    identity stamped into result rows), which equal the registry ``name``
    unless the config gave the entry an explicit ``id``.

    The datasets are listed where they are on this machine. ``data_root``
    replaces the ``data_root`` every entry recorded, as ``bench run
    --data-root`` sets it. Without it, a recorded ``data_root`` under which
    the dataset's folder does not exist here (a run made on another machine)
    is dropped with a warning, and the dataset is looked for under
    ``<repo_root>/problem_classes``. A dataset that reads no files keeps it
    silently.

    A dataset whose folder is not found has an empty expected set, unless its
    ``include`` list (without a size filter) supplies the names; so has one
    whose folder holds none of its problems (the folders of the downloaded
    datasets are in every checkout, empty). The expected problems of either
    are unknown: a warning says so, and when ``unknown`` is given its id is
    added there with that message.
    """
    expected: dict[str, set[str]] = {}
    for entry in manifest_dataset_entries(config):
        include = set(entry.get("include") or [])
        exclude = set(entry.get("exclude") or [])
        options = dict(entry.get("dataset_options") or {})
        if data_root is not None:
            options["data_root"] = str(data_root)
        dataset_cls = get_dataset(entry["name"])
        dataset = _recorded_dataset(dataset_cls, repo_root, options)
        # Under a data_root the data_dir is known without the checkout's data.
        recorded_dir = (
            getattr(dataset, "data_dir", None) if data_root is None and options.get("data_root") else None
        )
        if recorded_dir is not None and not recorded_dir.exists():
            _warn_once(
                f"data_root {options['data_root']} recorded for dataset {entry['id']!r} "
                f"does not hold it on this machine ({recorded_dir} not found); looking for "
                "the dataset under the repository root instead (pass --data-root to name "
                "its data directory)"
            )
            del options["data_root"]
            dataset = _recorded_dataset(dataset_cls, repo_root, options)
        try:
            data_dir = getattr(dataset, "data_dir", None)
            data_missing = data_dir is not None and not data_dir.exists()
            specs = [] if data_missing else dataset.list_problems()
        except NoBundledDataError:
            # An install without the checkout's data, and no data root given:
            # the data is missing, as when its directory is absent.
            data_missing, specs = True, []
            data_dir = dataset.repo_root / "problem_classes"
        if data_missing and include and options.get("max_size_mb") is None:
            expected[entry["id"]] = include - exclude
            continue
        if data_missing or (data_dir is not None and not specs):
            reason = f"{data_dir} not found" if data_missing else f"no problems found in {data_dir}"
            message = f"expected problems unknown for dataset {entry['id']}: {reason}"
            _warn_once(message)
            if unknown is not None:
                unknown[str(entry["id"])] = message
        problems = [problem.name for problem in specs]
        if include:
            problems = [name for name in problems if name in include]
        if exclude:
            problems = [name for name in problems if name not in exclude]
        specs_by_name = {problem.name: problem for problem in specs}
        filtered_specs = filter_problem_specs_by_size(
            [specs_by_name[name] for name in problems],
            options.get("max_size_mb"),
        )
        expected[entry["id"]] = {problem.name for problem in filtered_specs}
    return expected


def _recorded_dataset(dataset_cls, repo_root: str | Path | None, options: dict):
    # The options are the ones the run recorded: read them as the run did,
    # without the checks a new config gets.
    from_recorded = getattr(dataset_cls, "from_recorded_options", None)
    if from_recorded is not None:
        return from_recorded(repo_root=repo_root, options=options)
    return dataset_cls(repo_root=repo_root, **options)


@functools.lru_cache(maxsize=8)
def _expected_by_dataset_cached(
    manifest_path_str: str,
    repo_root_str: str | None,
    data_root_str: str | None,
    manifest_mtime_ns: int,  # noqa: ARG001  (cache invalidator)
) -> dict[str, set[str]]:
    """Cached wrapper around ``_expected_by_dataset``.

    ``write_run_report`` calls both ``completion_summary`` and
    ``missing_results`` in sequence, and they each independently
    instantiate every configured dataset adapter and call
    ``list_problems()`` (which can hit the filesystem). For multi-dataset
    sweeps that's measurable duplicate work; the CLI also calls them
    independently. Keying the cache on the resolved manifest path means a
    given run dir's expected sets are computed once per process.

    ``manifest_mtime_ns`` is part of the cache key but unused in the body —
    callers pass ``manifest_path.stat().st_mtime_ns`` so a long-lived
    process (notebook, library use) that rewrites the manifest in place
    automatically gets a fresh expected set instead of the stale cached
    one. The mtime check only fires when callers thread the value
    through; that's fine because every in-tree caller does so.
    """
    config = json.loads(Path(manifest_path_str).read_text())["config"]
    return _expected_by_dataset(config, repo_root=repo_root_str, data_root=data_root_str)


def expected_results(
    run_dir: str | Path,
    *,
    repo_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> pd.DataFrame | None:
    """Expected comparison identities, including entirely unrecorded solves.

    Selections use the dataset listing when local data is available; explicit
    includes are a fallback when the dataset directory is absent. Merged runs
    retain each source's filters and solver associations here. Comparison
    functions subsequently pad the combined problem/solver population, unlike
    completion reports, which count only planned jobs.
    Without a manifest, callers fall back to the observed problem/solver sets.
    ``data_root`` is as for ``_expected_by_dataset``.
    """
    manifest_path = Path(run_dir) / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    config = manifest.get("config", {})
    selections = (manifest.get("derived") or {}).get("selections")
    if selections:
        groups = [
            (_expected_by_dataset(
                {"datasets": group.get("datasets") or []}, repo_root=repo_root, data_root=data_root
            ),
             group.get("solvers") or [])
            for group in selections
        ]
    else:
        groups = [(_expected_by_dataset_cached(
            str(manifest_path.resolve()),
            str(repo_root) if repo_root is not None else None,
            str(data_root) if data_root is not None else None,
            manifest_path.stat().st_mtime_ns,
        ), [solver["id"] for solver in config.get("solvers", [])])]
    rows = [
        {"dataset": dataset, "problem": problem, "solver_id": solver_id}
        for problems, solver_ids in groups
        for dataset, names in problems.items()
        for problem in sorted(names)
        for solver_id in solver_ids
    ]
    return pd.DataFrame(rows, columns=["dataset", "problem", "solver_id"]).drop_duplicates()
