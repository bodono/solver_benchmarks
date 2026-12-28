"""Write full benchmark analysis reports."""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path

import pandas as pd

from solver_benchmarks import __version__ as BENCHMARK_VERSION
from solver_benchmarks.analysis.derive import (
    SOURCE_CONFIG_FILES,
    solver_variants,
    source_run_manifests,
)
from solver_benchmarks.analysis.load import load_results, status_counts
from solver_benchmarks.analysis.outcomes import success_mask as solved_mask
from solver_benchmarks.analysis.outcomes import with_expected_outcomes
from solver_benchmarks.analysis.plots import (
    geomean_kwargs,
    penalized_geomean_options,
    write_analysis_plots,
)
from solver_benchmarks.analysis.profiles import (
    comparable_solves,
    complete_results,
    performance_profile,
    shifted_geomean,
)
from solver_benchmarks.analysis.tables import (
    NOT_ATTEMPTED,
    claimed_optimal_kkt_thresholds,
    completion_summary,
    difficulty_scaling,
    expected_results,
    failure_rates,
    failures_with_successful_alternatives,
    kkt_certificate_summary,
    kkt_summary,
    missing_results,
    objective_spreads,
    one_row_per_solve,
    pairwise_speedups,
    performance_ratio_matrix,
    problem_dimensions,
    problem_solver_comparison,
    report_file_names,
    rows_outside_manifest,
    rows_outside_manifest_text,
    setup_solve_breakdown,
    slowest_solves,
    solver_metrics,
    solver_problem_tables,
    status_matrix,
)
from solver_benchmarks.analysis.verify import (
    VerifyPolicy,
    verification_changes,
    verification_header,
    verification_info,
    verification_table,
)
from solver_benchmarks.analysis.warmup_check import warmup_counts, warmup_warnings
from solver_benchmarks.core.config import manifest_dataset_entries

PLOT_IMAGE_WIDTH = 680
KKT_PLOT_IMAGE_WIDTH = 920


def write_run_report(
    run_dir: str | Path,
    *,
    metric: str = "run_time_seconds",
    output_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    max_value: float | None = None,
    data_root: str | Path | None = None,
    results: pd.DataFrame | None = None,
    verify: bool | VerifyPolicy = True,
) -> list[Path]:
    """Write the report of a run into ``output_dir`` (``RUN_DIR/report``).

    Statuses are KKT-verified as ``load_results`` verifies them, with
    ``verify`` choosing the rule (False: the solvers' own statuses); a
    caller that has loaded the run already passes it as ``results``.
    """
    run_dir = Path(run_dir)
    output_dir = Path(output_dir) if output_dir is not None else run_dir / "report"

    if results is None:
        results = load_results(run_dir, verify=verify)
    if results.empty:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)

    expected = expected_results(run_dir, repo_root=repo_root, data_root=data_root)
    # Without a recorded time limit only the penalized time geomean is left
    # out (with a note); every other table and plot is still written.
    geomean_options = penalized_geomean_options(run_dir, metric=metric, max_value=max_value)
    outputs: list[Path] = []
    # Duplicated attempts of a solve are resolved once (see
    # deduplicate_for_pivot) and every per-solve table and plot gets that
    # resolution (the plots and difficulty_scaling redo it themselves), so they
    # all describe the same attempt. Status counts, completion and the
    # slowest solves report the rows as recorded. Each row's expected outcome
    # is attached once (with_expected_outcomes) so the many success checks
    # below do not derive it again.
    scored = with_expected_outcomes(results)
    solves = one_row_per_solve(scored, metric=metric)
    # Problems are sized from every recorded row: a size recorded only by a
    # discarded duplicate still counts.
    dimensions = problem_dimensions(results)
    tables = {
        **_solver_summary_tables(solves, metric=metric, expected=expected, geomean_options=geomean_options),
        # Rows as recorded, as status_counts: what verification decided.
        "verification.csv": verification_table(results),
        "verification_changes.csv": verification_changes(results),
        "status_counts.csv": status_counts(results),
        "completion.csv": completion_summary(run_dir, results, repo_root=repo_root, data_root=data_root),
        "missing_results.csv": missing_results(run_dir, results, repo_root=repo_root, data_root=data_root),
        "rows_outside_manifest.csv": rows_outside_manifest(run_dir, results, repo_root=repo_root, data_root=data_root),
        f"performance_profile_{metric}.csv": performance_profile(solves, metric=metric, expected=expected),
        f"pairwise_speedups_{metric}.csv": pairwise_speedups(solves, metric=metric),
        f"performance_ratios_{metric}.csv": performance_ratio_matrix(
            solves,
            metric=metric,
        ),
        "problem_solver_comparison.csv": problem_solver_comparison(solves, metric=metric, dimensions=dimensions),
        "objective_spreads.csv": objective_spreads(solves, metric=metric),
        f"slowest_solves_{metric}.csv": slowest_solves(results, metric=metric),
        f"failures_with_successful_alternatives_{metric}.csv": (
            failures_with_successful_alternatives(solves, metric=metric)
        ),
        "status_matrix.csv": status_matrix(solves, metric=metric),
        "kkt_summary.csv": kkt_summary(solves, metric=metric),
        "claimed_optimal_kkt_thresholds.csv": claimed_optimal_kkt_thresholds(solves, metric=metric),
        "kkt_certificate_summary.csv": kkt_certificate_summary(solves, metric=metric),
        # Resolves duplicates itself, as solves were, after sizing from every row.
        f"difficulty_scaling_{metric}.csv": difficulty_scaling(scored, metric=metric),
        "setup_solve_breakdown.csv": setup_solve_breakdown(solves),
    }
    tables["failure_penalties.csv"] = _failure_penalty_table(tables, metric)
    tables = {
        name: _sort_report_table(name, table, metric=metric)
        for name, table in tables.items()
    }
    for name, table in tables.items():
        path = _write_table(output_dir / name, table)
        if path is not None:
            outputs.append(path)
    manifest = _load_manifest(run_dir)
    config = manifest.get("config", {})
    dataset_entries = manifest_dataset_entries(config)
    dataset_label = _dataset_label(dataset_entries)
    derived_tables = _derived_report_tables(
        run_dir=run_dir,
        manifest=manifest,
        config=config,
        dataset_entries=dataset_entries,
        dataset_label=dataset_label,
        metric=metric,
        results=results,
        solves=solves,
        tables=tables,
        expected=expected,
        geomean_options=geomean_options,
    )
    for name, table in derived_tables.items():
        path = _write_table(output_dir / name, table)
        if path is not None:
            outputs.append(path)
    # A folder of the older name rule emptied above goes too.
    for prefix in _legacy_dataset_prefixes(dataset_entries):
        try:
            (output_dir / prefix).rmdir()
        except OSError:
            pass
    # Names that carry a hash (ids sharing a slug) are labelled with their id
    # in the artifact index.
    artifact_labels = {
        output_dir / prefix / name: f"dataset `{key}`"
        for key, prefix in _per_dataset_artifact_prefixes(dataset_entries).items()
        if "~" in prefix
        for name in _PER_DATASET_TABLES
    }
    solver_tables_dir = output_dir / "solver_problem_tables"
    solver_tables = solver_problem_tables(solves, dimensions=dimensions)
    configured_solvers = set(_solver_name_by_id(config))
    solver_file_names = report_file_names(set(solver_tables) | configured_solvers)
    for solver_id, table in solver_tables.items():
        table = _sort_solver_problem_table(table)
        path = _write_table(solver_tables_dir / f"{solver_file_names[solver_id]}.csv", table)
        if path is not None:
            outputs.append(path)
            if "~" in solver_file_names[solver_id]:
                artifact_labels[path] = f"solver `{solver_id}`"
    # A configured solver with no rows now has no table; remove an earlier one,
    # and the table an earlier report wrote under the older name rule.
    for solver_id in configured_solvers - set(solver_tables):
        _write_table(solver_tables_dir / f"{solver_file_names[solver_id]}.csv", pd.DataFrame())
    for name in _legacy_report_file_names(solver_file_names):
        _write_table(solver_tables_dir / f"{name}.csv", pd.DataFrame())
    plot_outputs = write_analysis_plots(
        run_dir,
        metric=metric,
        output_dir=output_dir,
        repo_root=repo_root,
        data_root=data_root,
        max_value=max_value,
        results=scored,
        expected=expected,
        geomean_options=geomean_options,
    )
    outputs.extend(plot_outputs)
    markdown = _render_markdown_report(
        run_dir=run_dir,
        output_dir=output_dir,
        metric=metric,
        results=results,
        tables=tables,
        derived_tables=derived_tables,
        plot_outputs=plot_outputs,
        artifact_outputs=outputs,
        geomean_options=geomean_options,
        artifact_labels=artifact_labels,
        left_out=comparable_solves(solves, metric, expected=expected)[2],
        unplanned=_unplanned_solves(solves, expected, tables["completion.csv"]),
    )
    # Write the rendered markdown once as both index.md (default
    # GitHub directory landing page) and README.md (rendered on web
    # views). The previous code wrote the same bytes twice; sharing
    # avoids drift if anyone hand-edits one of them.
    index_path = output_dir / "index.md"
    readme_path = output_dir / "README.md"
    index_path.write_text(markdown)
    # Use a relative symlink when the platform supports it so the two
    # paths cannot drift, falling back to a copy on platforms (or
    # filesystems) that disallow symlinks.
    try:
        if readme_path.exists() or readme_path.is_symlink():
            readme_path.unlink()
        readme_path.symlink_to(index_path.name)
    except (OSError, NotImplementedError):
        readme_path.write_text(markdown)
    outputs.extend([index_path, readme_path])
    return outputs


def _write_table(path: Path, table: pd.DataFrame) -> Path | None:
    """Write ``table`` as CSV at ``path``; an empty table removes the file.

    The report owns its file names: a table that is empty now must not
    leave the CSV of an earlier report of the run under its name.
    """
    if table.empty:
        path.unlink(missing_ok=True)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=_has_meaningful_index(table))
    return path


def _has_meaningful_index(table: pd.DataFrame) -> bool:
    """Whether the index carries data (named, like the pivots keyed by
    problem) rather than leftover row labels from sorting or filtering."""
    return isinstance(table.index, pd.MultiIndex) or table.index.name is not None


def _derived_report_tables(
    *,
    run_dir: Path,
    manifest: dict,
    config: dict,
    dataset_entries: list[dict],
    dataset_label: str,
    metric: str,
    results: pd.DataFrame,
    solves: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    expected: pd.DataFrame | None = None,
    geomean_options: dict | None = None,
) -> dict[str, pd.DataFrame]:
    """Tables built from other tables, the manifest, and per-dataset slices.

    ``results`` are the rows as recorded, ``solves`` one row per solve.
    Every name the report can write here is a key, with an empty table when
    there is nothing to write, so an earlier file of that name is removed.
    """
    derived = {
        "run_scope.csv": _run_scope_table(
            run_dir=run_dir,
            manifest=manifest,
            config=config,
            dataset_label=dataset_label,
            metric=metric,
            results=results,
            tables=tables,
        ),
        "headline_solver_metrics.csv": _headline_solver_metrics(
            results=solves,
            tables=tables,
            config=config,
            metric=metric,
        ),
        "software_and_runtime.csv": _software_versions_table(results, config),
        "configured_solver_variants.csv": _configured_solvers_table(manifest),
        "runtime_environments.csv": _runtime_environments_table(results),
    }
    prefixes = _per_dataset_artifact_prefixes(dataset_entries)
    for prefix in [*prefixes.values(), *_legacy_dataset_prefixes(dataset_entries)]:
        for name in _PER_DATASET_TABLES:
            derived[f"{prefix}/{name}"] = pd.DataFrame()
    if len(dataset_entries) > 1 and "dataset" in results.columns:
        derived.update(
            _per_dataset_report_tables(
                solves,
                dataset_entries,
                config=config,
                metric=metric,
                expected=expected,
                geomean_options=geomean_options,
            )
        )
    return derived


def _render_markdown_report(
    *,
    run_dir: Path,
    output_dir: Path,
    metric: str,
    results: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    derived_tables: dict[str, pd.DataFrame],
    plot_outputs: list[Path],
    artifact_outputs: list[Path],
    geomean_options: dict | None = None,
    artifact_labels: dict[Path, str] | None = None,
    left_out: list[str] | None = None,
    unplanned: pd.DataFrame | None = None,
) -> str:
    """Compose the per-section render helpers.

    ``left_out`` says what the comparisons on ``metric`` leave out (see
    ``comparable_solves``) and ``unplanned`` holds the pairs they charge
    although the manifest does not plan them (see :func:`_unplanned_solves`).

    Each helper returns a list[str] of markdown lines for that section
    so the orchestration here stays linear and readable. Helpers accept
    the data they need explicitly — there's no shared mutable state.
    """
    manifest = _load_manifest(run_dir)
    config = manifest.get("config", {})
    dataset_entries = manifest_dataset_entries(config)
    dataset_label = _dataset_label(dataset_entries)

    lines: list[str] = []
    lines.extend(
        _render_summary_block(dataset_entries, results, tables, metric, manifest=manifest, left_out=left_out)
    )
    lines.extend(_render_verification_block(results, tables))
    lines.extend(_render_warmup_block(results))
    lines.extend(
        _render_scope_block(
            run_dir=run_dir,
            manifest=manifest,
            config=config,
            dataset_label=dataset_label,
            metric=metric,
            results=results,
            tables=tables,
            unavailable_penalty=(geomean_options or {}).get("unavailable_reason"),
            left_out=left_out,
            unplanned=unplanned,
        )
    )
    lines.extend(_render_completion_block(tables))
    lines.extend(_render_performance_plots_block(output_dir, plot_outputs, metric, left_out=left_out))
    lines.extend(_render_setup_solve_block(tables, output_dir, plot_outputs))
    lines.extend(_render_pairwise_block(tables, output_dir, plot_outputs, metric))
    lines.extend(_render_difficulty_scaling_block(tables, output_dir, plot_outputs, metric))
    lines.extend(_render_problem_level_block(tables, output_dir, plot_outputs, metric))
    lines.extend(_render_kkt_diagnostics_block(tables, output_dir, plot_outputs))
    if len(dataset_entries) > 1 and "dataset" in results.columns:
        lines.extend(_per_dataset_breakdown(dataset_entries, derived_tables))
    lines.extend(_render_provenance_block(run_dir, manifest, results, config=config))
    lines.extend(_render_artifact_index_block(output_dir, artifact_outputs, artifact_labels))
    return "\n".join(lines)


def _render_summary_block(
    dataset_entries: list[dict],
    results: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    metric: str,
    *,
    manifest: dict | None = None,
    left_out: list[str] | None = None,
) -> list[str]:
    return [
        "# Benchmark Report",
        "",
        "Generated by `bench report`. The report starts with run scope and",
        "headline solver metrics; detailed diagnostics, provenance, and raw",
        "artifact links follow.",
        "",
        "## Executive Summary",
        "",
        _executive_summary_text(
            dataset_entries=dataset_entries,
            results=results,
            tables=tables,
            metric=metric,
            manifest=manifest,
            left_out=left_out,
        ),
        "",
    ]


def _render_verification_block(results: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> list[str]:
    """How the statuses of every table and plot were decided, per solver."""
    info = verification_info(results)
    intro = verification_header(info)
    for warning in info.get("warnings") or []:
        intro += f" Warning: {warning}."
    table = tables.get("verification.csv", pd.DataFrame())
    if info.get("mode") != "unverified" and not table.empty:
        intro += (
            " Per solver: the tolerance its settings requested (`requested_tol`; `source` says where it "
            "came from) and the tolerance its solutions and certificates were checked at (`tol`); then "
            "claims kept, demoted (`no_residuals`: no complete residuals or no certificate), promoted, "
            "returned after the time limit (`over_limit`) and kept without a full check (`unverified`). "
            "`verification_changes.csv` counts each reported status against the verified one, and "
            "`status_reported` and `verify.reason` in the per-solver problem tables and the failures "
            "table give each row's reported status and the reason."
        )
    lines = _section_table(
        "Verification",
        table if info.get("mode") != "unverified" else pd.DataFrame(),
        intro=intro,
        max_rows=100,
        max_cols=len(table.columns) if not table.empty else 12,
        source_link="verification.csv",
    )
    if info.get("mode") == "unverified" and lines[-2:] == ["No rows for this section.", ""]:
        lines = lines[:-2]
    return lines


def _render_warmup_block(results: pd.DataFrame) -> list[str]:
    """Whether the timed rows were warmed up before their timed region
    (README, "Warm-up"); nothing when the run has no timed rows."""
    counts = warmup_counts(results)
    total = sum(counts.values())
    if not total:
        return []
    warnings = warmup_warnings(results)
    text = (
        f"Warning: {warnings[0]}"
        if warnings
        else f"All {total} timed rows were warmed up before their timed region (`metadata.warmup.complete`)."
    )
    return ["## Warm-up", "", text, ""]


def _render_scope_block(
    *,
    run_dir: Path,
    manifest: dict,
    config: dict,
    dataset_label: str,
    metric: str,
    results: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    unavailable_penalty: str | None = None,
    left_out: list[str] | None = None,
    unplanned: pd.DataFrame | None = None,
) -> list[str]:
    lines: list[str] = []
    run_scope = _run_scope_table(
        run_dir=run_dir,
        manifest=manifest,
        config=config,
        dataset_label=dataset_label,
        metric=metric,
        results=results,
        tables=tables,
    )
    lines.extend(
        _section_table(
            "Run Scope",
            run_scope,
            level=2,
            max_rows=50,
            max_cols=2,
            source_link="run_scope.csv",
        )
    )
    headline = _headline_solver_metrics(
        results=results,
        tables=tables,
        config=config,
        metric=metric,
    )
    intro = (
        "Sorted by penalized shifted geomean when available. Lower "
        "geomean and median values are better. A solve succeeds with "
        "an accurate `optimal`, or, on a problem known to be infeasible "
        "or unbounded, with the matching infeasibility certificate (see "
        "Known outcomes in the README). Every solver is counted on every "
        "problem of the run: `not_attempted` ones are those it has no result "
        "for, planned or not. Median and maximum times and iterations cover "
        "successful solves only."
    )
    if unplanned is not None and not unplanned.empty:
        solver_count = unplanned["solver_id"].nunique()
        intro += (
            f" {len(unplanned)} of the `not_attempted` solves, of {solver_count} "
            f"solver{'' if solver_count == 1 else 's'}, {'is' if len(unplanned) == 1 else 'are'} not in the "
            "manifest's plan: the solvers do not share one problem list, and each of these solves counts as "
            "a failure."
        )
        if len(manifest_dataset_entries(config)) > 1:
            intro += " The tables under By Dataset compare the solvers of each dataset only."
    intro += _sentences(left_out)
    lines.extend(
        _section_table(
            "Headline Solver Metrics",
            headline,
            intro=intro,
            max_rows=50,
            max_cols=20,
            source_link="headline_solver_metrics.csv",
        )
    )
    intro = (
        "Failed and missing solves receive the fixed costs below. Time metrics use "
        "three times each manifest time limit (the largest any solver of the run "
        "had, counting per-solver limits) unless an explicit penalty overrides it. "
        "Other metrics use their own fixed defaults. For pooled datasets with different "
        "limits, the geomean CSV leaves scalar `max_value` empty and records the costs "
        "in `max_value_by_dataset`. Solver selection does not change these costs."
    )
    if unavailable_penalty:
        intro += (
            f" The penalized `{metric}` geomean is omitted because the manifest records "
            f"no usable time limit ({unavailable_penalty.rstrip('.')}); run "
            "`bench report --max-value VALUE` to set the cost of a failure."
        )
    lines.extend(
        _section_table(
            "Failure Penalties",
            tables.get("failure_penalties.csv", pd.DataFrame()),
            intro=intro,
            source_link="failure_penalties.csv",
        )
    )
    return lines


def _sentences(notes: list[str] | None) -> str:
    return "".join(f" {note}." for note in notes or [])


def _unplanned_solves(
    solves: pd.DataFrame, expected: pd.DataFrame | None, completion: pd.DataFrame
) -> pd.DataFrame:
    """The ``not_attempted`` pairs of the comparison that the manifest does not plan.

    Every solver is compared on every problem (``complete_results``), so a
    merge of runs that covered different problems charges solves nobody
    planned. Empty when the plan is unknown (``expected`` None); a solver's
    pairs on a dataset it was planned on, but whose expected problems are
    unknown (see ``completion_summary``), are left out.
    """
    if expected is None or expected.empty:
        return pd.DataFrame(columns=["solver_id"])
    compared = complete_results(solves, expected=expected)
    keys = [key for key in ("dataset", "problem", "solver_id") if key in compared and key in expected]
    absent = compared.loc[compared["status"] == NOT_ATTEMPTED, keys]
    if "dataset" in keys and not completion.empty:
        unknown = pd.MultiIndex.from_frame(completion.loc[completion["expected"].isna(), ["dataset", "solver_id"]])
        absent = absent[~pd.MultiIndex.from_frame(absent[["dataset", "solver_id"]]).isin(unknown)]
    planned = absent.merge(expected[keys].drop_duplicates(), how="left", on=keys, indicator="planned")
    return planned.loc[planned["planned"] == "left_only", keys].reset_index(drop=True)


def _render_completion_block(tables: dict[str, pd.DataFrame]) -> list[str]:
    completion = tables.get("completion.csv", pd.DataFrame())
    intro = (
        "Use this first to confirm the run is complete. `missing = 0`, "
        "`unexpected = 0`, and `duplicate_rows = 0` are the expected clean state."
    )
    unknown = _datasets_with_unknown_expected(completion)
    if unknown:
        intro += (
            " Expected problems are unknown for "
            + ", ".join(f"`{dataset}`" for dataset in unknown)
            + ": none of its problems were found where the report was made (pass `--repo-root` or "
            "`--data-root`), so its `expected`, `missing` and `unexpected` cells are empty."
        )
    outside = rows_outside_manifest_text(tables.get("rows_outside_manifest.csv", pd.DataFrame()))
    if outside:
        intro += f" {outside} `rows_outside_manifest.csv` lists every pair."
    lines: list[str] = []
    lines.extend(_section_table("Run Completion", completion, source_link="completion.csv", intro=intro))
    return lines


def _datasets_with_unknown_expected(completion: pd.DataFrame) -> list[str]:
    """Datasets whose completion rows have no expected count (see ``completion_summary``)."""
    if completion.empty or "expected" not in completion or "dataset" not in completion:
        return []
    return sorted({str(dataset) for dataset in completion.loc[completion["expected"].isna(), "dataset"]})


def _render_setup_solve_block(
    tables: dict[str, pd.DataFrame],
    output_dir: Path,
    plot_outputs: list[Path],
) -> list[str]:
    table = tables.get("setup_solve_breakdown.csv", pd.DataFrame())
    if table.empty or _int_sum(table, "with_breakdown") == 0:
        return []
    lines: list[str] = []
    lines.extend(
        _section_table(
            "Setup vs Solve Time",
            table,
            source_link="setup_solve_breakdown.csv",
            intro=(
                "Many adapters split `run_time_seconds` into a setup phase "
                "(KKT factorization, scaling) and a solve phase (the iterative "
                "loop). Solvers that do not report a split show "
                "`with_breakdown = 0`."
            ),
        )
    )
    lines.extend(
        _plot_block(
            output_dir,
            plot_outputs,
            [("setup_solve_breakdown.png", "Setup vs Solve Time")],
        )
    )
    return lines


def _render_performance_plots_block(
    output_dir: Path,
    plot_outputs: list[Path],
    metric: str,
    left_out: list[str] | None = None,
) -> list[str]:
    lines: list[str] = ["## Performance Plots", ""]
    if left_out:
        lines.extend([_sentences(left_out).strip(), ""])
    lines.extend(
        _plot_block(
            output_dir,
            plot_outputs,
            [
                (f"performance_profile_{metric}.png", "Dolan-More Performance Profile"),
                (f"cactus_{metric}.png", "Cactus Plot"),
                (f"shifted_geomean_{metric}.png", "Penalized Shifted Geomean"),
                (f"performance_ratio_heatmap_{metric}.png", "Per-Problem Performance Ratio Heatmap"),
            ],
        )
    )
    return lines


def _render_pairwise_block(
    tables: dict[str, pd.DataFrame],
    output_dir: Path,
    plot_outputs: list[Path],
    metric: str,
) -> list[str]:
    lines: list[str] = ["## Pairwise Comparisons", ""]
    lines.extend(
        _plot_block(
            output_dir,
            plot_outputs,
            [(f"pairwise_scatter_{metric}.png", "Pairwise Solver Scatter")],
        )
    )
    lines.extend(
        _section_table(
            "Pairwise Speedups",
            tables.get(f"pairwise_speedups_{metric}.csv", pd.DataFrame()),
            source_link=f"pairwise_speedups_{metric}.csv",
        )
    )
    return lines


def _render_difficulty_scaling_block(
    tables: dict[str, pd.DataFrame],
    output_dir: Path,
    plot_outputs: list[Path],
    metric: str,
) -> list[str]:
    table = tables.get(f"difficulty_scaling_{metric}.csv", pd.DataFrame())
    if table.empty and not _has_plot(plot_outputs, f"difficulty_scaling_{metric}.png"):
        return []
    lines: list[str] = ["## Difficulty Scaling", ""]
    lines.extend(
        _plot_block(
            output_dir,
            plot_outputs,
            [(f"difficulty_scaling_{metric}.png", "Difficulty Scaling")],
        )
    )
    lines.extend(
        _section_table(
            f"Median {metric} by Problem Size",
            table,
            source_link=f"difficulty_scaling_{metric}.csv",
            intro=(
                "Problems are bucketed into equal-population quantile bins of "
                "`metadata.n`, each sized from any of its rows that recorded it. "
                f"Each row reports a solver's solves and successes in that bucket "
                f"and its median `{metric}` on the successful ones; failures are "
                "not averaged in. Solves of problems no row sized (every solver "
                "was killed or crashed on them) are in a row with an empty "
                "`size_bin`."
            ),
        )
    )
    return lines


def _render_problem_level_block(
    tables: dict[str, pd.DataFrame],
    output_dir: Path,
    plot_outputs: list[Path],
    metric: str,
) -> list[str]:
    slowest = tables.get(f"slowest_solves_{metric}.csv", pd.DataFrame())
    alternatives = tables.get(
        f"failures_with_successful_alternatives_{metric}.csv",
        pd.DataFrame(),
    )
    spreads = tables.get("objective_spreads.csv", pd.DataFrame())
    has_problem_plots = _has_plot(plot_outputs, "status_heatmap.png", "failure_rates.png")
    if slowest.empty and alternatives.empty and spreads.empty and not has_problem_plots:
        return []
    lines: list[str] = ["## Problem-Level Views", ""]
    if has_problem_plots:
        lines.extend(
            _plot_block(
                output_dir,
                plot_outputs,
                [
                    ("status_heatmap.png", "Status Heatmap"),
                    ("failure_rates.png", "Failure Rates"),
                ],
            )
        )
    if not slowest.empty:
        lines.extend(
            _section_table(
                "Slowest Solves",
                slowest,
                source_link=f"slowest_solves_{metric}.csv",
            )
        )
    if not alternatives.empty:
        lines.extend(
            _section_table(
                "Failures With Successful Alternatives",
                alternatives,
                source_link=f"failures_with_successful_alternatives_{metric}.csv",
            )
        )
    if not spreads.empty:
        lines.extend(
            _section_table(
                "Objective Spreads",
                spreads,
                source_link="objective_spreads.csv",
            )
        )
    lines.extend(
        [
            "Full problem-level tables:",
            "",
            f"- [Cross-solver comparison]({_relative(output_dir / 'problem_solver_comparison.csv', output_dir)})",
            f"- [Status matrix]({_relative(output_dir / 'status_matrix.csv', output_dir)})",
            f"- [Per-solver problem tables]({_relative(output_dir / 'solver_problem_tables', output_dir)})",
            "",
        ]
    )
    return lines


def _render_kkt_diagnostics_block(
    tables: dict[str, pd.DataFrame],
    output_dir: Path,
    plot_outputs: list[Path],
) -> list[str]:
    summary = tables.get("kkt_summary.csv", pd.DataFrame())
    thresholds = tables.get("claimed_optimal_kkt_thresholds.csv", pd.DataFrame())
    certificates = tables.get("kkt_certificate_summary.csv", pd.DataFrame())
    has_kkt_plots = _has_plot(
        plot_outputs,
        "kkt_residual_boxplot.png",
        "kkt_residual_heatmap.png",
        "kkt_accuracy_profile.png",
    )
    if summary.empty and thresholds.empty and certificates.empty and not has_kkt_plots:
        return []
    lines: list[str] = ["## KKT Diagnostics", ""]
    if has_kkt_plots:
        lines.extend(
            _plot_block(
                output_dir,
                plot_outputs,
                [
                    ("kkt_residual_boxplot.png", "KKT Residual Boxplot"),
                    ("kkt_residual_heatmap.png", "KKT Residual Heatmap"),
                    ("kkt_accuracy_profile.png", "KKT Accuracy Profile"),
                ],
                width=KKT_PLOT_IMAGE_WIDTH,
            )
        )
    if not summary.empty:
        lines.extend(
            _section_table(
                "KKT Summary",
                summary,
                source_link="kkt_summary.csv",
            )
        )
    if not thresholds.empty:
        lines.extend(
            _section_table(
                "Claimed-Optimal KKT Thresholds",
                thresholds,
                source_link="claimed_optimal_kkt_thresholds.csv",
                intro=(
                    "Counts of claimed-optimal solves whose worst relative KKT "
                    "residual is at or below each threshold. `count_above_max` "
                    "flags claims of optimality with residuals above the loosest "
                    "threshold — solutions that should not have been labelled "
                    "optimal."
                ),
            )
        )
    if not certificates.empty:
        lines.extend(
            _section_table(
                "KKT Certificate Summary",
                certificates,
                source_link="kkt_certificate_summary.csv",
            )
        )
    return lines


def _render_provenance_block(
    run_dir: Path,
    manifest: dict,
    results: pd.DataFrame,
    config: dict | None = None,
) -> list[str]:
    if config is None:
        config = manifest.get("config", {})
    lines: list[str] = ["## Provenance", ""]
    lines.extend(_derived_run_lines(manifest))
    lines.extend(_system_summary_lines(manifest))
    software_versions = _software_versions_table(results, config)
    lines.extend(
        _section_table(
            "Software and Runtime",
            software_versions,
            intro=(
                "Solver package versions as each result recorded them, with the "
                "commit of a build from source (`package=version@commit`). "
                "`solver_benchmarks` is the version that wrote this report."
            ),
            max_rows=50,
            max_cols=8,
            level=3,
            source_link="software_and_runtime.csv",
        )
    )
    merge = _first_merge_step(manifest.get("derived"))
    configured_solvers = _configured_solvers_table(manifest)
    if not configured_solvers.empty:
        lines.extend(
            _section_table(
                "Configured Solver Variants",
                configured_solvers,
                intro=None if merge is None else (
                    "One row per configuration of a solver id in the merged runs, with the datasets it ran on."
                    if _merge_input_manifests(merge)
                    else "Each solver id as the first merged run that has it configured it."
                ),
                max_rows=50,
                level=3,
                source_link="configured_solver_variants.csv",
            )
        )
    environment = _runtime_environments_table(results)
    if not environment.empty:
        lines.extend(
            _section_table(
                "Runtime Environments",
                environment,
                max_rows=50,
                level=3,
                source_link="runtime_environments.csv",
            )
        )
    lines.extend(_source_config_section(run_dir, manifest))
    lines.extend(
        [
            "### Manifest Excerpt",
            "",
            *(
                ["`run_id`, `created_at_utc` and `config_hash` are the first merged run's.", ""]
                if merge is not None
                else []
            ),
            "```json",
            json.dumps(_manifest_excerpt(manifest), indent=2, sort_keys=True, default=str),
            "```",
            "",
        ]
    )
    return lines


def _render_artifact_index_block(
    output_dir: Path, artifact_outputs: list[Path], labels: dict[Path, str] | None = None
) -> list[str]:
    """One link per written file; ``labels`` names the id of a file whose
    name carries a hash (see ``report_file_names``)."""
    lines: list[str] = ["## Artifact Index", ""]
    labels = labels or {}
    for output in sorted(set(artifact_outputs)):
        label = f" ({labels[output]})" if output in labels else ""
        lines.append(f"- [{_relative(output, output_dir)}]({_relative(output, output_dir)}){label}")
    lines.append("")
    return lines


def _per_dataset_breakdown(
    dataset_entries: list[dict],
    derived_tables: dict[str, pd.DataFrame],
) -> list[str]:
    """Emit headline solver metrics per dataset so a multi-dataset run
    can be read both as an aggregate and as dataset-level slices.

    The tables are the ones :func:`_per_dataset_report_tables` built.
    """
    lines = [
        "## By Dataset",
        "",
        "Headline solver metrics sliced per dataset. The sections above are",
        "cross-dataset aggregates over the same rows.",
        "",
    ]
    for entry in dataset_entries:
        label = _dataset_display_label(entry)
        artifact_prefix = _per_dataset_artifact_prefix(entry, dataset_entries)
        headline_table = derived_tables.get(f"{artifact_prefix}/headline_solver_metrics.csv", pd.DataFrame())
        kkt_summary_table = derived_tables.get(f"{artifact_prefix}/kkt_summary.csv", pd.DataFrame())
        if headline_table.empty and kkt_summary_table.empty:
            lines.extend([f"### {label}", "", "No rows for this dataset.", ""])
            continue
        lines.extend([f"### {label}", ""])
        lines.extend(
            _section_table(
                "Headline Solver Metrics",
                headline_table,
                level=4,
                max_cols=20,
                source_link=f"{artifact_prefix}/headline_solver_metrics.csv",
            )
        )
        if not kkt_summary_table.empty:
            lines.extend(
                _section_table(
                    "KKT Summary",
                    kkt_summary_table,
                    level=4,
                    source_link=f"{artifact_prefix}/kkt_summary.csv",
                )
            )
    return lines


# The tables written per dataset under by_dataset/<id>/.
_PER_DATASET_TABLES = ("failure_penalties.csv", "headline_solver_metrics.csv", "kkt_summary.csv")


def _per_dataset_report_tables(
    results: pd.DataFrame,
    dataset_entries: list[dict],
    *,
    config: dict,
    metric: str,
    expected: pd.DataFrame | None = None,
    geomean_options: dict | None = None,
) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for entry in dataset_entries:
        subset = results[results["dataset"] == entry["id"]]
        subset_expected = expected[expected["dataset"] == entry["id"]] if expected is not None else None
        if subset.empty and (subset_expected is None or subset_expected.empty):
            continue
        artifact_prefix = _per_dataset_artifact_prefix(entry, dataset_entries)
        subset_tables = _subset_solver_summary_tables(subset, metric=metric, expected=subset_expected, geomean_options=geomean_options)
        tables[f"{artifact_prefix}/failure_penalties.csv"] = _failure_penalty_table(subset_tables, metric)
        tables[f"{artifact_prefix}/headline_solver_metrics.csv"] = _headline_solver_metrics(
            results=subset,
            tables=subset_tables,
            config=config,
            metric=metric,
        )
        tables[f"{artifact_prefix}/kkt_summary.csv"] = _sort_report_table(
            "kkt_summary.csv",
            kkt_summary(subset, metric=metric),
            metric=metric,
        )
    return tables


def _dataset_key(entry: dict) -> str:
    return str(entry.get("id") or _dataset_display_label(entry))


def _per_dataset_artifact_prefixes(dataset_entries: list[dict]) -> dict[str, str]:
    """``by_dataset/<name>`` of each dataset, named by :func:`report_file_names`."""
    names = report_file_names(_dataset_key(entry) for entry in dataset_entries)
    return {key: f"by_dataset/{name}" for key, name in names.items()}


def _per_dataset_artifact_prefix(entry: dict, dataset_entries: list[dict]) -> str:
    return _per_dataset_artifact_prefixes(dataset_entries)[_dataset_key(entry)]


def _legacy_dataset_prefixes(dataset_entries: list[dict]) -> list[str]:
    """``by_dataset/<name>`` folders of the older name rule that are no current folder."""
    prefixes = _per_dataset_artifact_prefixes(dataset_entries)
    names = {key: prefix.split("/", 1)[1] for key, prefix in prefixes.items()}
    return [f"by_dataset/{name}" for name in _legacy_report_file_names(names)]


def _legacy_report_file_names(names: dict[str, str]) -> list[str]:
    """Names the older rule (every character outside ``[A-Za-z0-9_.-]``
    becomes ``-``) gives the ids in ``names`` (id -> current name), where
    that is no current name, so the report can remove files written under
    them. Compared case-insensitively, as on macOS and Windows."""
    current = {name.lower() for name in names.values()}
    legacy = set()
    for value in names:
        name = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("-") or "value"
        if name.lower() not in current:
            legacy.add(name)
    return sorted(legacy)


def _subset_solver_summary_tables(
    results: pd.DataFrame,
    *,
    metric: str,
    expected: pd.DataFrame | None = None,
    geomean_options: dict | None = None,
) -> dict[str, pd.DataFrame]:
    return {
        name: _sort_report_table(name, table, metric=metric)
        for name, table in _solver_summary_tables(results, metric=metric, expected=expected, geomean_options=geomean_options).items()
    }


def _solver_summary_tables(
    results: pd.DataFrame,
    *,
    metric: str,
    expected: pd.DataFrame | None = None,
    geomean_options: dict | None = None,
) -> dict[str, pd.DataFrame]:
    tables = {
        "solver_metrics.csv": solver_metrics(results, expected=expected, metric=metric),
        "failure_rates.csv": failure_rates(results, expected=expected, metric=metric),
        # Empty when the penalty is unavailable, so an earlier file is removed.
        f"shifted_geomean_{metric}.csv": pd.DataFrame(),
    }
    if (geomean_options or {}).get("available", True):
        tables[f"shifted_geomean_{metric}.csv"] = shifted_geomean(
            results, metric=metric, expected=expected, **geomean_kwargs(geomean_options)
        )
    tables[f"shifted_geomean_{metric}_success_only.csv"] = shifted_geomean(
        results,
        metric=metric,
        expected=expected,
        penalize_failures=False,
    )
    if metric != "iterations":
        tables["shifted_geomean_iterations.csv"] = pd.DataFrame()
        tables["shifted_geomean_iterations_success_only.csv"] = pd.DataFrame()
    if metric != "iterations" and "iterations" in results:
        tables["shifted_geomean_iterations.csv"] = shifted_geomean(
            results,
            metric="iterations",
            expected=expected,
        )
        tables["shifted_geomean_iterations_success_only.csv"] = shifted_geomean(
            results,
            metric="iterations",
            expected=expected,
            penalize_failures=False,
        )
    return tables


def _failure_penalty_table(tables: dict[str, pd.DataFrame], metric: str) -> pd.DataFrame:
    geomean = tables.get(f"shifted_geomean_{metric}.csv", pd.DataFrame())
    rows = []
    if not geomean.empty:
        first = geomean.iloc[0]
        by_dataset = first.get("max_value_by_dataset")
        if isinstance(by_dataset, str) and by_dataset:
            rows = [
                {"metric": metric, "dataset": dataset, "max_value": value}
                for dataset, value in json.loads(by_dataset).items()
            ]
        else:
            rows = [{"metric": metric, "dataset": "all", "max_value": first["max_value"]}]
    return pd.DataFrame(rows, columns=["metric", "dataset", "max_value"])


def _section_table(
    title: str,
    table: pd.DataFrame,
    *,
    intro: str | None = None,
    max_rows: int = 20,
    max_cols: int = 12,
    level: int = 2,
    source_link: str | None = None,
) -> list[str]:
    heading = "#" * max(1, min(level, 6))
    lines = [f"{heading} {title}", ""]
    if intro:
        lines.extend([intro, ""])
    if table.empty:
        lines.extend(["No rows for this section.", ""])
        return lines
    lines.extend(
        _dataframe_to_markdown(
            table,
            max_rows=max_rows,
            max_cols=max_cols,
            source_link=source_link,
        )
    )
    lines.append("")
    return lines


# Sort specs for fixed-name report tables. Each entry maps a CSV
# filename to a list of (column, ascending) tuples consumed by
# _sort_by_columns. Tables whose sort depends on the metric (so the
# filename includes the metric) live in _METRIC_SCOPED_SORTS below;
# tables with bespoke sort logic live in _SPECIAL_SORT_DISPATCH.
_FIXED_SORTS: dict[str, list[tuple[str, bool]]] = {
    "solver_metrics.csv": [
        ("success_rate", False),
        ("failure_rate", True),
        ("run_time_median_seconds", True),
        ("run_time_total_seconds", True),
        ("solver_id", True),
    ],
    "completion.csv": [
        # What needs attention first: the report shows the first 20 rows.
        ("complete", True),
        ("missing", False),
        ("unexpected", False),
        ("duplicate_rows", False),
        ("solver_id", True),
        ("dataset", True),
    ],
    "status_counts.csv": [
        ("count", False),
        ("solver_id", True),
        ("status", True),
    ],
    "verification.csv": [("solver_id", True)],
    "verification_changes.csv": [
        ("solver_id", True),
        ("status_reported", True),
        ("status", True),
    ],
    "failure_rates.csv": [
        ("failure_rate", True),
        ("failure_count", True),
        ("success_rate", False),
        ("solver_id", True),
    ],
    "objective_spreads.csv": [
        ("relative_spread", False),
        ("absolute_spread", False),
        ("solver_count", False),
    ],
    "kkt_summary.csv": [
        ("kkt_missing", True),
        ("primal_res_rel_max", True),
        ("dual_res_rel_max", True),
        ("duality_gap_rel_max", True),
        ("comp_slack_max", True),
        ("kkt_count", False),
        ("solver_id", True),
    ],
    "claimed_optimal_kkt_thresholds.csv": [
        ("count_above_max", False),
        ("worst_max", False),
        ("worst_p95", False),
        ("missing_residuals", False),
        ("solver_id", True),
    ],
    "kkt_certificate_summary.csv": [
        ("cert_invalid", True),
        ("Aty_rel_max", True),
        ("Px_rel_max", True),
        ("cert_valid", False),
        ("solver_id", True),
    ],
    "setup_solve_breakdown.csv": [
        ("total_median", True),
        ("solve_median", True),
        ("setup_median", True),
        ("with_breakdown", False),
        ("solver_id", True),
    ],
}


def _metric_scoped_sort(name: str, metric: str) -> list[tuple[str, bool]] | None:
    """Sort spec for tables whose filename embeds the metric.

    These can't live in the static _FIXED_SORTS dict because the keys
    depend on the runtime ``metric`` argument.
    """
    if name == f"slowest_solves_{metric}.csv":
        return [(metric, False), *_problem_sort_columns()]
    if name == f"failures_with_successful_alternatives_{metric}.csv":
        return [
            ("status", True),
            (f"best_success_{metric}", True),
            ("solver_id", True),
            *_problem_sort_columns(),
        ]
    if name == f"difficulty_scaling_{metric}.csv":
        return [
            ("size_bin", True),
            (f"median_{metric}", True),
            (f"p95_{metric}", True),
            ("success_count", False),
            ("solver_id", True),
        ]
    shifted_metric = _shifted_geomean_metric_from_name(name)
    if shifted_metric:
        return [
            (shifted_metric, True),
            ("failure_count", True),
            ("success_count", False),
            ("solver_id", True),
        ]
    return None


def _shifted_geomean_metric_from_name(name: str) -> str | None:
    if not name.startswith("shifted_geomean_") or not name.endswith(".csv"):
        return None
    metric = name.removeprefix("shifted_geomean_").removesuffix(".csv")
    return metric.removesuffix("_success_only")


def _sort_report_table(
    name: str,
    table: pd.DataFrame,
    *,
    metric: str,
) -> pd.DataFrame:
    """Dispatch ``name`` to the right sort strategy.

    Lookup order: fixed dict, metric-scoped dict, named specials,
    fallback to per-problem sort. Adding a new table type is now a
    one-line entry in ``_FIXED_SORTS`` (or ``_metric_scoped_sort`` if
    the filename embeds the metric).
    """
    if table.empty:
        return table

    fixed = _FIXED_SORTS.get(name)
    if fixed is not None:
        if name == "objective_spreads.csv":
            return _sort_by_columns(table, [*fixed, *_problem_sort_columns()])
        return _sort_by_columns(table, fixed)

    metric_scoped = _metric_scoped_sort(name, metric)
    if metric_scoped is not None:
        return _sort_by_columns(table, metric_scoped)

    if name == "missing_results.csv":
        return _sort_by_columns(table, _problem_sort_columns(prefix_solver=True))
    if name == f"pairwise_speedups_{metric}.csv":
        return _sort_pairwise_speedups(table)
    if name == f"performance_ratios_{metric}.csv":
        return _sort_by_row_numeric_max(table, ascending=False)
    if name == "problem_solver_comparison.csv":
        return _sort_problem_solver_comparison(table, metric=metric)
    if name == "status_matrix.csv":
        return table.sort_index()
    return _sort_by_columns(table, _problem_sort_columns(prefix_solver=True))


def _sort_solver_problem_table(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return table
    status_rank = None
    if "status" in table:
        status_rank = table["status"].eq("optimal").astype(int)
    frame = table.copy()
    if status_rank is not None:
        frame["__status_rank__"] = status_rank
    sort_order = [
        ("__status_rank__", True),
        ("run_time_seconds", False),
        *_problem_sort_columns(),
    ]
    return _sort_by_columns(frame, sort_order).drop(
        columns=["__status_rank__"],
        errors="ignore",
    )


def _sort_by_columns(
    table: pd.DataFrame,
    order: list[tuple[str, bool]],
) -> pd.DataFrame:
    columns = [column for column, _ in order if column in table]
    if not columns:
        return table
    ascending = [ascending for column, ascending in order if column in table]
    reset_index = isinstance(table.index, pd.RangeIndex)
    sorted_table = table.sort_values(
        columns,
        ascending=ascending,
        kind="mergesort",
        na_position="last",
    )
    if reset_index:
        return sorted_table.reset_index(drop=True)
    return sorted_table


def _sort_by_row_numeric_max(
    table: pd.DataFrame,
    *,
    ascending: bool,
) -> pd.DataFrame:
    numeric = table.apply(lambda column: pd.to_numeric(column, errors="coerce"))
    if numeric.empty:
        return table
    fill_value = math.inf if ascending else -math.inf
    order = numeric.max(axis=1).fillna(fill_value).sort_values(
        ascending=ascending,
        kind="mergesort",
    )
    return table.loc[order.index]


def _sort_pairwise_speedups(table: pd.DataFrame) -> pd.DataFrame:
    column = "geomean_speedup_a_over_b"
    if column not in table:
        return _sort_by_columns(table, [("solver_a", True), ("solver_b", True)])
    frame = table.copy()
    speedup = pd.to_numeric(frame[column], errors="coerce")
    frame["__effect_size__"] = speedup.map(
        lambda value: abs(math.log(value)) if value and math.isfinite(value) else None
    )
    sorted_table = _sort_by_columns(
        frame,
        [
            ("__effect_size__", False),
            ("common_successes", False),
            ("solver_a", True),
            ("solver_b", True),
        ],
    )
    return sorted_table.drop(columns=["__effect_size__"], errors="ignore")


def _sort_problem_solver_comparison(
    table: pd.DataFrame,
    *,
    metric: str,
) -> pd.DataFrame:
    metric_columns = [
        column for column in table.columns if str(column).endswith(f"__{metric}")
    ]
    if not metric_columns:
        return _sort_by_columns(table, _problem_sort_columns())
    frame = table.copy()
    frame["__max_solver_metric__"] = frame[metric_columns].apply(
        lambda column: pd.to_numeric(column, errors="coerce"),
    ).max(axis=1)
    sorted_table = _sort_by_columns(
        frame,
        [("__max_solver_metric__", False), *_problem_sort_columns()],
    )
    return sorted_table.drop(columns=["__max_solver_metric__"], errors="ignore")


def _problem_sort_columns(
    *,
    prefix_solver: bool = False,
) -> list[tuple[str, bool]]:
    columns = []
    if prefix_solver:
        columns.append(("solver_id", True))
    columns.extend([("dataset", True), ("problem", True)])
    return columns


def _executive_summary_text(
    *,
    dataset_entries: list[dict],
    results: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    metric: str,
    manifest: dict | None = None,
    left_out: list[str] | None = None,
) -> str:
    solver_count = results["solver_id"].nunique() if "solver_id" in results else 0
    problem_count = _problem_count(results)
    dataset_count = max(1, len(dataset_entries))
    summary = (
        f"This run compared {solver_count} solver variant"
        f"{'' if solver_count == 1 else 's'} on {problem_count} problem"
        f"{'' if problem_count == 1 else 's'} from {dataset_count} dataset"
        f"{'' if dataset_count == 1 else 's'}, producing {len(results)} result row"
        f"{'' if len(results) == 1 else 's'}. The primary metric is `{metric}`."
    )
    summary += f" {verification_header(results)}"
    derived_sentence = _derived_run_sentence((manifest or {}).get("derived"))
    if derived_sentence:
        summary += f" {derived_sentence}"
    geomean = tables.get(f"shifted_geomean_{metric}.csv", pd.DataFrame())
    if not geomean.empty and metric in geomean:
        # A solver that solved nothing has a geomean, all of it penalties.
        ranked = geomean[geomean["success_count"] > 0].sort_values(metric, na_position="last")
        if ranked.empty:
            summary += " No solver of the comparison solved a problem."
        else:
            best = ranked.iloc[0]
            summary += (
                f" The lowest penalized shifted geomean is `{best['solver_id']}` "
                f"at `{_format_cell(best[metric])}`."
            )
    summary += _sentences(left_out)
    outside = rows_outside_manifest_text(tables.get("rows_outside_manifest.csv", pd.DataFrame()))
    completion = tables.get("completion.csv", pd.DataFrame())
    if not completion.empty:
        missing = _int_sum(completion, "missing")
        unexpected = _int_sum(completion, "unexpected")
        duplicates = _int_sum(completion, "duplicate_rows")
        unknown = _datasets_with_unknown_expected(completion)
        if unknown:
            summary += (
                " Expected problems are unknown for dataset"
                f"{'' if len(unknown) == 1 else 's'} "
                + ", ".join(f"`{dataset}`" for dataset in unknown)
                + " (none of its problems found), so completion cannot be checked there."
            )
        if missing == 0 and unexpected == 0 and duplicates == 0:
            if not unknown:
                summary += " Completion checks found no missing, unexpected, or duplicate rows"
                summary += " among the solves the manifest plans." if outside else "."
        else:
            summary += (
                " Completion checks found "
                f"{missing} missing, {unexpected} unexpected, and "
                f"{duplicates} duplicate row entries."
            )
    if outside:
        summary += f" {outside}"
    return summary


def _run_scope_table(
    *,
    run_dir: Path,
    manifest: dict,
    config: dict,
    dataset_label: str,
    metric: str,
    results: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    solver_count = results["solver_id"].nunique() if "solver_id" in results else 0
    completion = tables.get("completion.csv", pd.DataFrame())
    # A merge's manifest is the first merged run's, with the datasets and
    # solvers of all of them.
    whose = "" if _first_merge_step(manifest.get("derived")) is None else " (first merged run)"
    outside = tables.get("rows_outside_manifest.csv", pd.DataFrame())
    rows = [
        (f"Run name{whose}", config.get("name") or manifest.get("run_id") or run_dir.name),
        ("Run directory", str(run_dir)),
        (f"Created at UTC{whose}", manifest.get("created_at_utc") or _unknown()),
        ("Datasets", dataset_label),
        ("Primary metric", metric),
        ("Result rows", len(results)),
        ("Problems with results", _problem_count(results)),
        ("Solver variants", solver_count),
        ("solver_benchmarks version", BENCHMARK_VERSION),
    ]
    if not completion.empty:
        unknown = _datasets_with_unknown_expected(completion)

        def counted(column: str):
            # A dataset whose expected problems are unknown has no count.
            count = _int_sum(completion, column)
            if not unknown:
                return count
            if set(unknown) >= {str(dataset) for dataset in completion["dataset"]}:
                return "unknown"
            return f"{count} (unknown for {', '.join(unknown)})"

        rows.extend(
            [
                ("Missing expected rows", counted("missing")),
                ("Unexpected rows", counted("unexpected")),
                ("Duplicate rows", _int_sum(completion, "duplicate_rows")),
            ]
        )
    if not completion.empty or not outside.empty:
        rows.append(("Rows outside the manifest", 0 if outside.empty else int(outside["rows"].sum())))
    rows.append((f"Config hash{whose}", config.get("config_hash", _unknown())))
    return pd.DataFrame(rows, columns=["field", "value"])


def _headline_solver_metrics(
    *,
    results: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    config: dict,
    metric: str,
) -> pd.DataFrame:
    metrics = tables.get("solver_metrics.csv", pd.DataFrame())
    geomean = tables.get(f"shifted_geomean_{metric}.csv", pd.DataFrame())
    if metrics.empty and geomean.empty:
        return pd.DataFrame()

    table = metrics.copy()
    if not geomean.empty:
        solver_ids = pd.Index(geomean["solver_id"]).union(pd.Index(table["solver_id"]))
        table = table.set_index("solver_id").reindex(solver_ids).rename_axis("solver_id").reset_index()
        for count in ("total", "completed", "success_count", "failure_count"):
            if count in table:
                table[count] = table[count].fillna(0).astype(int)
    solver_names = _solver_name_by_id(config)
    if solver_names and "solver_id" in table:
        solver_labels = table["solver_id"].map(solver_names).fillna("")
        if solver_labels.astype(str).ne("").any():
            table.insert(1, "solver", solver_labels)

    table = _merge_shifted_geomean_columns(table, tables, metric)
    if metric != "iterations" and "iterations" in results:
        table = _merge_shifted_geomean_columns(table, tables, "iterations")
    failure_table = tables.get("failure_rates.csv", pd.DataFrame())
    if not failure_table.empty and "statuses" in failure_table:
        table = table.merge(
            failure_table[["solver_id", "statuses"]],
            on="solver_id",
            how="left",
        )

    if metric not in {"run_time_seconds", "iterations"}:
        metric_aggregates = _metric_aggregates(results, metric)
        if not metric_aggregates.empty:
            table = table.merge(metric_aggregates, on="solver_id", how="left")

    table = table[[column for column in _headline_solver_metric_columns(metric) if column in table]]
    return _sort_headline_solver_metrics(table, metric=metric)


def _merge_shifted_geomean_columns(
    table: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    metric: str,
) -> pd.DataFrame:
    table = _merge_shifted_geomean_column(
        table,
        tables.get(f"shifted_geomean_{metric}.csv", pd.DataFrame()),
        metric=metric,
        column=f"penalized_shifted_geomean_{metric}",
    )
    return _merge_shifted_geomean_column(
        table,
        tables.get(f"shifted_geomean_{metric}_success_only.csv", pd.DataFrame()),
        metric=metric,
        column=f"success_only_shifted_geomean_{metric}",
    )


def _merge_shifted_geomean_column(
    table: pd.DataFrame,
    geomean: pd.DataFrame,
    *,
    metric: str,
    column: str,
) -> pd.DataFrame:
    if geomean.empty or metric not in geomean:
        return table
    return table.merge(
        geomean[["solver_id", metric]].rename(columns={metric: column}),
        on="solver_id",
        how="left",
    )


def _sort_headline_solver_metrics(table: pd.DataFrame, *, metric: str) -> pd.DataFrame:
    return _sort_by_columns(
        table,
        [
            (f"penalized_shifted_geomean_{metric}", True),
            ("success_rate", False),
            ("failure_rate", True),
            ("run_time_median_seconds", True),
            ("iterations_median", True),
            ("solver_id", True),
        ],
    )


def _headline_solver_metric_columns(metric: str) -> list[str]:
    columns = [
        "solver_id",
        "solver",
        f"penalized_shifted_geomean_{metric}",
        f"success_only_shifted_geomean_{metric}",
    ]
    if metric != "iterations":
        columns.extend(
            [
                "penalized_shifted_geomean_iterations",
                "success_only_shifted_geomean_iterations",
            ]
        )
    columns.extend(
        [
            "total",
            "completed",
            "success_count",
            "failure_count",
            "success_rate",
            "failure_rate",
            "run_time_median_seconds",
            "run_time_max_seconds",
            "iterations_median",
        ]
    )
    if metric not in {"run_time_seconds", "iterations"}:
        columns.extend(
            [
                f"median_{metric}",
                f"max_{metric}",
            ]
        )
    columns.append("statuses")
    return columns


def _metric_aggregates(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Median, total and maximum of ``metric`` over successful solves."""
    if results.empty or metric not in results or "solver_id" not in results:
        return pd.DataFrame()
    results = one_row_per_solve(results, metric=metric)
    results = results[solved_mask(results)]
    values = results[["solver_id", metric]].copy()
    values[metric] = pd.to_numeric(values[metric], errors="coerce")
    grouped = values.groupby("solver_id", dropna=False, observed=True)[metric]
    return grouped.agg(["median", "sum", "max"]).reset_index().rename(
        columns={
            "median": f"median_{metric}",
            "sum": f"total_{metric}",
            "max": f"max_{metric}",
        }
    )


def _configured_solvers_table(manifest: dict) -> pd.DataFrame:
    """The solver configurations of a run, in configured order.

    A merge has a row per distinct configuration of an id in the merged
    runs, with the datasets of the runs that used it.
    """
    runs = source_run_manifests(manifest)
    variants = solver_variants(runs)
    if not variants:
        return pd.DataFrame()
    ids = [variant["id"] for variant in variants]
    solvers = pd.DataFrame(sorted(variants, key=lambda variant: ids.index(variant["id"])))
    solvers["settings"] = solvers["settings"].map(_compact_json)
    solvers["datasets"] = solvers["datasets"].map(", ".join)
    columns = ["id", "solver", "timeout_seconds", "settings"]
    if solvers["timeout_seconds"].isna().all():
        columns.remove("timeout_seconds")
    if len(runs) > 1:
        columns.append("datasets")
    return solvers[columns]


def _software_versions_table(results: pd.DataFrame, config: dict) -> pd.DataFrame:
    solver_names = _solver_name_by_id(config)
    result_solver_ids = (
        set(_unique_series_values(results["solver_id"]))
        if "solver_id" in results
        else set()
    )
    solver_ids = sorted(set(solver_names) | result_solver_ids)
    # Group once instead of running a fresh ``results["solver_id"] == id``
    # boolean mask per solver_id (each mask walks the entire results
    # frame). ``get_group`` is an O(1) hashtable lookup against the
    # precomputed groupby, and we fall back to an empty frame for
    # solver_ids declared in the config that have no result rows.
    groups = (
        results.groupby("solver_id", observed=True)
        if "solver_id" in results and not results.empty
        else None
    )
    empty = pd.DataFrame()
    rows = []
    for solver_id in solver_ids:
        if groups is not None and solver_id in groups.groups:
            subset = groups.get_group(solver_id)
        else:
            subset = empty
        row = {
            "solver_id": solver_id,
            "solver": solver_names.get(solver_id, ""),
            "solver_benchmarks": BENCHMARK_VERSION,
            "solver_packages": _package_versions_summary(subset),
            "python_versions": _unique_values(subset, "metadata.runtime.python_version"),
            "environment_ids": _unique_values(subset, "metadata.environment_id"),
            "platforms": _unique_values(subset, "metadata.runtime.platform"),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _runtime_environments_table(results: pd.DataFrame) -> pd.DataFrame:
    environment_columns = [
        column
        for column in [
            "solver_id",
            "metadata.environment_id",
            "metadata.runtime.python_executable",
            "metadata.runtime.python_version",
            "metadata.runtime.platform",
            "metadata.runtime.cpu_model",
        ]
        if column in results
    ]
    if not environment_columns:
        return pd.DataFrame()
    return (
        results[environment_columns]
        .drop_duplicates()
        .sort_values(environment_columns[:1])
        .reset_index(drop=True)
    )


def _system_summary_lines(manifest: dict) -> list[str]:
    """Render the manifest's ``system`` block as a Markdown summary.

    The block is captured once at run-start and answers the implicit
    question "what hardware made these timings"; surface the most
    relevant fields up-front (CPU model and count, total RAM, OS,
    Python version) so a reviewer can size up the timing data
    without scrolling to the manifest. A merge has a table with a row per
    distinct system of the merged runs, naming the runs made on it. Older
    runs without a ``system`` block render as an empty section so
    downstream parsing doesn't break on legacy data.
    """
    merge = _first_merge_step(manifest.get("derived"))
    if merge is not None and _merge_input_manifests(merge):
        return _merged_systems_lines(source_run_manifests(manifest))
    rows = _system_rows(manifest.get("system") or {})
    if not rows:
        return []

    # Route both field name and value through ``_escape_cell`` so a
    # CPU model / platform / library string with a literal ``|`` or
    # newline doesn't break the Markdown table layout. Other report
    # tables (``_section_table``) do this routing already; pre-fix
    # ``_system_summary_lines`` was the one place that didn't.
    lines = ["### System", ""]
    if merge is not None:
        lines.extend(["The first merged run's: this merge did not keep the others'.", ""])
    lines.extend(["| Field | Value |", "| --- | --- |"])
    for field, value in rows:
        lines.append(f"| {_escape_cell(field)} | {_escape_cell(value)} |")
    lines.append("")
    return lines


def _merged_systems_lines(runs: list[dict]) -> list[str]:
    """The System section of a merge: one row per distinct system of ``runs``."""
    systems: dict[tuple[tuple[str, str], ...], list[str]] = {}
    for run in runs:
        # The free memory differs between runs on one machine.
        fields = tuple(row for row in _system_rows(run.get("system") or {}) if row[0] != "RAM available at start")
        names = systems.setdefault(fields, [])
        name = str(run.get("run_id") or (run.get("config") or {}).get("name") or _unknown())
        if name not in names:
            names.append(name)
    if not any(systems):
        return []
    table = pd.DataFrame([dict(fields) for fields in systems])
    table["Runs"] = [", ".join(names) for names in systems.values()]
    known = len(systems) - (() in systems)
    intro = f"The {len(runs)} merged runs were made on {'one system' if known == 1 else f'{known} systems'}"
    intro += "; the row without fields is of runs that recorded none." if () in systems else "."
    return _section_table("System", table, level=3, max_rows=50, intro=intro)


def _system_rows(system: dict) -> list[tuple[str, str]]:
    """The fields of a ``system`` block a report shows, as ``(name, value)``."""
    cpu = system.get("cpu") or {}
    memory = system.get("memory") or {}

    rows: list[tuple[str, str]] = []
    cpu_model = cpu.get("model")
    if cpu_model:
        rows.append(("CPU model", str(cpu_model)))
    logical = cpu.get("logical_count")
    physical = cpu.get("physical_count")
    # The CPUs this run could use (affinity, Slurm, a container cpuset),
    # recorded since the field existed.
    usable = cpu.get("usable_count")
    if logical or physical:
        cores = None
        if physical and logical and physical != logical:
            cores = f"{physical} physical / {logical} logical"
        elif logical:
            cores = f"{logical} logical"
        if cores is not None:
            if usable:
                cores += f", {usable} usable by this run"
            rows.append(("CPU cores", cores))
    max_freq = cpu.get("max_frequency_mhz")
    if max_freq:
        rows.append(("CPU max frequency", f"{float(max_freq):.0f} MHz"))
    total_mem = memory.get("total_bytes")
    if total_mem:
        rows.append(("Total RAM", _format_bytes(int(total_mem))))
    available_mem = memory.get("available_bytes")
    if available_mem:
        rows.append(("RAM available at start", _format_bytes(int(available_mem))))
    if system.get("platform"):
        rows.append(("OS", str(system["platform"])))
    if system.get("python_version"):
        rows.append(("Python", str(system["python_version"])))
    libs = system.get("library_versions") or {}
    if libs:
        formatted = ", ".join(
            f"{name} {version}" for name, version in sorted(libs.items()) if version
        )
        if formatted:
            rows.append(("Libraries", formatted))
    return rows


def _format_bytes(num_bytes: int) -> str:
    """Format a byte count as the largest sensible binary-prefix unit.

    Memory totals are typically reported in GiB / TiB; using SI
    prefixes (10^9) rounds 16 GiB DIMMs to the misleading 17.2 GB.
    """
    units = (("TiB", 1024**4), ("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024))
    for label, divisor in units:
        if num_bytes >= divisor:
            return f"{num_bytes / divisor:.1f} {label}"
    return f"{num_bytes} B"


def _source_config_section(run_dir: Path, manifest: dict) -> list[str]:
    lines = ["### Exact Source Config", ""]
    paths = _source_config_paths(run_dir)
    merge = _first_merge_step(manifest.get("derived"))
    if paths and merge is not None:
        # bench merge copies the config files of its first input only.
        sources = merge.get("sources") or []
        first = sources[0].get("run_dir") if sources and isinstance(sources[0], dict) else None
        lines.extend(
            [
                "This run is a merge: the files below are the source config of the first merged run"
                + (f" (`{first}`)" if first else "")
                + ", not of every merged run. See Derived Run above for all of them.",
                "",
            ]
        )
    if paths:
        for path in paths:
            lines.extend(
                [
                    f"Source: `{path.name}`",
                    "",
                    f"```{_fence_language(path)}",
                    path.read_text(encoding="utf-8").rstrip(),
                    "```",
                    "",
                ]
            )
        return lines

    config = manifest.get("config", {})
    lines.extend(
        [
            "No copied source config file was found in this run directory. "
            "The normalized manifest config is shown instead"
            + ("." if merge is None else ": the first merged run's, with the datasets and solvers of all of them."),
            "",
            "```json",
            json.dumps(config, indent=2, sort_keys=True, default=str),
            "```",
            "",
        ]
    )
    return lines


def _derived_steps(derived: dict | None) -> list[dict]:
    """The derivation steps of a run, newest first (a verification of a merge
    is ``[kkt_verify, merge]``)."""
    steps = []
    while isinstance(derived, dict) and derived:
        steps.append(derived)
        derived = derived.get("source_derived")
    return steps


def _first_merge_step(derived: dict | None) -> dict | None:
    return next((step for step in _derived_steps(derived) if step.get("kind") == "merge"), None)


def _is_count_table(value) -> bool:
    """A ``{solver_id: count}`` mapping, as kkt-verify records its tallies."""
    return isinstance(value, dict) and all(
        isinstance(count, int) and not isinstance(count, bool) for count in value.values()
    )


def _derived_step_text(step: dict) -> str:
    """Short description of one derivation step (a merge names how many of
    its inputs were derived themselves, and how)."""
    kind = step.get("kind")
    if kind == "kkt_verify":
        if step.get("rule") == "requested":
            slack = step.get("slack")
            text = (
                f"`bench kkt-verify` at `{_format_cell(slack)}` x each solver's requested tolerance"
                if slack is not None
                else "`bench kkt-verify` at each solver's requested tolerance"
            )
        else:
            text = f"`bench kkt-verify` at tolerance `{_format_cell(step.get('tol'))}`"
        text += " with `--promote`" if step.get("promote") else " without `--promote`"
        totals = [
            f"{sum(step[key].values())} {key}"
            for key in ("demoted", "promoted")
            if _is_count_table(step.get(key))
        ]
        if totals:
            text += f" ({', '.join(totals)})"
        return text
    if kind == "merge":
        text = f"a merge of {len(step.get('sources') or [])} runs (`bench merge`)"
        inputs = [_derivation_text(source.get("derived")) for source in _merge_input_manifests(step)]
        inputs = [description for description in inputs if description]
        if inputs:
            text += f", {len(inputs)} of them derived themselves ({'; '.join(inputs)})"
        return text
    return f"`{kind}`"


def _merge_input_manifests(step: dict) -> list[dict]:
    """The manifests of a merge's inputs, in the order of ``sources``."""
    return [source for source in step.get("source_manifests") or [] if isinstance(source, dict)]


def _derivation_text(derived: dict | None) -> str:
    """How a run was derived, newest step first ("" for a plain run)."""
    return ", applied to ".join(_derived_step_text(step) for step in _derived_steps(derived))


def _derived_run_sentence(derived: dict | None) -> str:
    """One sentence for the executive summary saying how the run was derived."""
    text = _derivation_text(derived)
    if not text:
        return ""
    return f"This run is derived: {text}. See Derived Run under Provenance."


def _derived_run_lines(manifest: dict) -> list[str]:
    """Provenance of a run written by ``bench kkt-verify`` or ``bench merge``.

    One block per derivation step, newest first: its settings, every
    per-solver tally the manifest records (whatever their names), and for
    a merge the merged run directories with their row counts.
    """
    steps = _derived_steps(manifest.get("derived"))
    if not steps:
        return []
    lines = [
        "### Derived Run",
        "",
        "This run was derived from other runs; the steps below are newest first.",
        "",
    ]
    for step in steps:
        kind = step.get("kind")
        title = {"kkt_verify": "`bench kkt-verify`", "merge": "`bench merge`"}.get(str(kind), f"`{kind}`")
        settings = []
        counts: dict[str, dict] = {}
        tables: dict[str, list[dict]] = {}
        for key, value in step.items():
            if key in {"source_derived", "source_manifests", "selections", "tolerances"}:
                continue  # tolerances: in the report's Verification table
            if key == "requested_tol" and isinstance(value, dict):
                if value:
                    overrides = ", ".join(f"{solver}={_format_cell(tol)}" for solver, tol in sorted(value.items()))
                    settings.append((key, overrides))
                continue
            if _is_count_table(value):
                counts[key] = value
            elif isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
                tables[key] = value
            elif isinstance(value, list):
                settings.append((key, ", ".join(str(item) for item in value) or "none"))
            elif not isinstance(value, dict):
                settings.append((key, value))
        lines.extend(
            _section_table(title, pd.DataFrame(settings, columns=["field", "value"]), level=4, max_rows=50)
        )
        if counts:
            solver_ids = sorted({str(solver) for tally in counts.values() for solver in tally})
            per_solver = pd.DataFrame(
                [
                    {"solver_id": solver, **{key: int(tally.get(solver, 0)) for key, tally in counts.items()}}
                    for solver in solver_ids
                ],
                columns=["solver_id", *counts],
            )
            lines.extend(
                _section_table(
                    "Rows per solver",
                    per_solver,
                    level=5,
                    max_rows=200,
                    max_cols=len(per_solver.columns),
                    intro="Each column is a tally the manifest records for this step.",
                )
            )
        for key, rows in tables.items():
            table = pd.DataFrame(rows)
            heading = key
            if (kind, key) == ("merge", "sources"):
                heading = "Merged runs"
                # An input that was itself derived (kkt-verified, or a merge)
                # says how; its manifest is kept in the same order.
                inputs = _merge_input_manifests(step)
                if len(inputs) == len(table):
                    derivations = [_derivation_text(source.get("derived")) for source in inputs]
                    if any(derivations):
                        table["derived"] = derivations
            lines.extend(_section_table(heading, table, level=5, max_rows=200, max_cols=len(table.columns)))
    return lines


def _source_config_paths(run_dir: Path) -> list[Path]:
    return [run_dir / name for name in SOURCE_CONFIG_FILES if (run_dir / name).exists()]


def _fence_language(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return "yaml"
    if suffix == ".json":
        return "json"
    return ""


def _compact_json(value) -> str:
    if isinstance(value, float):
        try:
            if pd.isna(value):
                return ""
        except ValueError:
            pass
    if value in (None, ""):
        return ""
    return json.dumps(value, sort_keys=True, default=str)


def _solver_name_by_id(config: dict) -> dict[str, str]:
    return {
        str(solver.get("id")): str(solver.get("solver", ""))
        for solver in config.get("solvers", [])
        if solver.get("id") is not None
    }


def _package_versions_summary(results: pd.DataFrame) -> str:
    if results.empty:
        return ""
    prefix = "metadata.runtime.solver_package_versions."
    parts = []
    for column in sorted(column for column in results.columns if column.startswith(prefix)):
        package = column[len(prefix):]
        versions = results[column]
        commit = f"metadata.runtime.solver_package_vcs.{package}.commit_id"
        if commit in results:
            # A version number does not identify a build from source.
            built = results[commit].map(lambda value: f"@{value[:7]}" if isinstance(value, str) else "")
            versions = (versions.astype(object).astype(str) + built.astype(str)).where(versions.notna())
        values = _unique_series_values(versions)
        if values:
            parts.append(f"{package}={','.join(values)}")
    return "; ".join(parts)


def _unique_values(results: pd.DataFrame, column: str) -> str:
    if results.empty or column not in results:
        return ""
    return ", ".join(_unique_series_values(results[column]))


def _unique_series_values(series: pd.Series) -> list[str]:
    values = []
    for value in series.dropna().unique():
        text = str(value)
        if text:
            values.append(text)
    return sorted(values)


def _int_sum(table: pd.DataFrame, column: str) -> int:
    if table.empty or column not in table:
        return 0
    return int(pd.to_numeric(table[column], errors="coerce").fillna(0).sum())


def _dataframe_to_markdown(
    table: pd.DataFrame,
    *,
    max_rows: int,
    max_cols: int,
    source_link: str | None = None,
) -> list[str]:
    frame = table.reset_index(drop=not _has_meaningful_index(table))
    total_rows = len(frame)
    total_cols = len(frame.columns)
    if total_rows > max_rows:
        frame = frame.head(max_rows)
    if total_cols > max_cols:
        frame = frame.iloc[:, :max_cols]
    columns = [str(column) for column in frame.columns]
    rows = [
        "| " + " | ".join(_escape_cell(column) for column in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        rows.append(
            "| "
            + " | ".join(_escape_cell(_format_cell(row[column])) for column in frame.columns)
            + " |"
        )
    if total_rows > max_rows or total_cols > max_cols:
        rows.extend(
            [
                "",
                f"Showing first {len(frame)} rows and {len(frame.columns)} columns "
                f"of {total_rows} rows and {total_cols} columns. "
                f"{_full_table_note(source_link)}",
            ]
        )
    return rows


def _full_table_note(source_link: str | None) -> str:
    if source_link:
        return f"See [full CSV]({source_link}) for the full table."
    return "See the [artifact index](#artifact-index) for available CSVs."


def _has_plot(plot_outputs: list[Path], *filenames: str) -> bool:
    available = {path.name for path in plot_outputs}
    return any(filename in available for filename in filenames)


def _plot_block(
    output_dir: Path,
    plot_outputs: list[Path],
    plots: list[tuple[str, str]],
    *,
    width: int = PLOT_IMAGE_WIDTH,
) -> list[str]:
    available = {path.name: path for path in plot_outputs}
    lines = []
    for filename, title in plots:
        path = available.get(filename)
        if path is None:
            continue
        relative = _relative(path, output_dir)
        lines.extend(
            [
                f"### {title}",
                "",
                (
                    f'<img src="{html.escape(relative, quote=True)}" '
                    f'alt="{html.escape(title, quote=True)}" width="{width}">'
                ),
                "",
            ]
        )
    if not lines:
        return ["No plots were generated for this section.", ""]
    return lines


def _format_cell(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except ValueError:
        pass
    if isinstance(value, float):
        if math.isfinite(value):
            return f"{value:.6g}"
        return ""
    return str(value)


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", "<br>")


def _relative(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def _load_manifest(run_dir: Path) -> dict:
    path = run_dir / "manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _dataset_label(dataset_entries: list[dict]) -> str:
    dataset_labels = [_dataset_display_label(entry) for entry in dataset_entries] or [
        _unknown()
    ]
    return dataset_labels[0] if len(dataset_labels) == 1 else ", ".join(dataset_labels)


def _manifest_excerpt(manifest: dict) -> dict:
    config = manifest.get("config", {})
    return {
        "run_id": manifest.get("run_id"),
        "created_at_utc": manifest.get("created_at_utc"),
        "datasets": manifest_dataset_entries(config),
        "include": config.get("include", []),
        "exclude": config.get("exclude", []),
        "config_hash": config.get("config_hash"),
        "solver_ids": [solver.get("id") for solver in config.get("solvers", [])],
    }


def _unknown() -> str:
    return "unknown"


def _problem_count(results: pd.DataFrame) -> int:
    if "problem" not in results.columns:
        return 0
    if "dataset" in results.columns:
        return int(results[["dataset", "problem"]].drop_duplicates().shape[0])
    return int(results["problem"].nunique())


def _dataset_display_label(entry: dict) -> str:
    entry_id = str(entry.get("id") or entry.get("name") or _unknown())
    name = str(entry.get("name") or entry_id)
    if entry_id != name:
        return f"{entry_id} ({name})"
    return entry_id
