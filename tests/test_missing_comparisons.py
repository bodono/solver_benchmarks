import json
import math

import pandas as pd
import pytest
from click.testing import CliRunner
from conftest import with_passing_kkt

from solver_benchmarks.analysis.load import load_results
from solver_benchmarks.analysis.markdown_report import write_run_report
from solver_benchmarks.analysis.profiles import performance_profile, shifted_geomean
from solver_benchmarks.analysis.tables import completion_summary, expected_results, missing_results
from solver_benchmarks.cli import main


def test_geomean_charges_solver_for_unattempted_observed_problem():
    frame = pd.DataFrame([
        {"problem": "easy", "solver_id": "a", "status": "optimal", "run_time_seconds": 1.0},
        {"problem": "hard", "solver_id": "a", "status": "optimal", "run_time_seconds": 100.0},
        {"problem": "easy", "solver_id": "b", "status": "optimal", "run_time_seconds": 1.0},
    ])
    gm = shifted_geomean(frame, max_value=1000).set_index("solver_id")
    assert gm.loc["b", "run_time_seconds"] == pytest.approx(math.sqrt(11 * 1010) - 10)
    assert gm.loc["b", "failure_count"] == 1
    assert gm.loc["a", "failure_count"] == 0
    success_only = shifted_geomean(frame, penalize_failures=False).set_index("solver_id")
    assert success_only.loc["b", "run_time_seconds"] == pytest.approx(1)
    assert success_only.loc["b", "failure_count"] == 1


def test_explicit_universe_covers_completely_absent_problems_and_solvers():
    expected = pd.DataFrame([
        {"dataset": d, "problem": "same-name", "solver_id": s}
        for d in ["first", "second"] for s in ["a", "b"]
    ])
    observed = pd.DataFrame([
        {"dataset": "first", "problem": "same-name", "solver_id": "a", "status": "optimal", "run_time_seconds": 1.0},
        {"dataset": "first", "problem": "same-name", "solver_id": "a", "status": "worker_error", "run_time_seconds": 0.1},
    ])
    gm = shifted_geomean(observed, max_value=1000, expected=expected).set_index("solver_id")
    assert gm.loc["a", "success_count"] == 1
    assert gm.loc["a", "failure_count"] == 1
    assert gm.loc["b", "failure_count"] == 2
    assert gm.loc["b", "run_time_seconds"] == pytest.approx(1000)
    profile = performance_profile(observed, expected=expected, n_tau=3)
    assert (profile["a"] == 0.5).all()
    assert (profile["b"] == 0).all()
    empty = shifted_geomean(pd.DataFrame(), max_value=1000, expected=expected)
    assert empty["failure_count"].tolist() == [2, 2]
    assert empty["run_time_seconds"].tolist() == pytest.approx([1000, 1000])


def _incomplete_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    config = {
        "timeout_seconds": 300,
        "datasets": [
            {"name": "synthetic_qp", "id": "first", "include": ["one_variable_eq", "one_variable_lp", "excluded"], "exclude": ["excluded"]},
            {"name": "synthetic_qp", "id": "second", "include": ["one_variable_eq"]},
        ],
        "solvers": [{"id": s, "solver": "scs", "settings": {}} for s in ["a", "b"]],
    }
    (run / "manifest.json").write_text(json.dumps({"config": config}))
    observed = {"dataset": "first", "problem": "one_variable_eq", "solver_id": "a", "status": "optimal", "run_time_seconds": 1.0}
    (run / "results.jsonl").write_text(json.dumps(with_passing_kkt(observed)) + "\n")
    return run


def test_run_commands_and_report_charge_completely_missing_solves(tmp_path):
    run = _incomplete_run(tmp_path)
    expected = expected_results(run)
    assert len(expected) == 6
    assert "excluded" not in set(expected["problem"])
    cli = CliRunner()
    result = cli.invoke(main, ["geomean", str(run), "--repo-root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    gm = pd.read_csv(run / "shifted_geomean_run_time_seconds.csv").set_index("solver_id")
    assert gm.loc["a", "failure_count"] == 2
    assert gm.loc["b", "failure_count"] == 3
    result = cli.invoke(main, ["profile", str(run), "--repo-root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    prof = pd.read_csv(run / "performance_profile_run_time_seconds.csv")
    assert prof["a"].iloc[-1] == pytest.approx(1 / 3)
    assert (prof["b"] == 0).all()
    write_run_report(run, repo_root=tmp_path)
    report = run / "report"
    report_gm = pd.read_csv(report / "shifted_geomean_run_time_seconds.csv").set_index("solver_id")
    pd.testing.assert_frame_equal(gm.sort_index(), report_gm.sort_index())
    headline = pd.read_csv(report / "headline_solver_metrics.csv").set_index("solver_id")
    assert headline.loc["b", "completed"] == 0
    assert headline.loc["b", "penalized_shifted_geomean_run_time_seconds"] == pytest.approx(900)
    for name, penalty in [("first", math.sqrt(11 * 910) - 10), ("second", 900)]:
        subset = pd.read_csv(report / "by_dataset" / name / "headline_solver_metrics.csv").set_index("solver_id")
        assert subset.loc["a", "penalized_shifted_geomean_run_time_seconds"] == pytest.approx(penalty)
        assert subset.loc["b", "completed"] == 0
    # Actual stored rows/completion are not inflated by comparison padding.
    completion = pd.read_csv(report / "completion.csv")
    assert completion["completed"].sum() == 1
    assert len((run / "results.jsonl").read_text().splitlines()) == 1
    assert (report / "shifted_geomean_run_time_seconds.png").is_file()


def test_recorded_solver_outside_manifest_uses_same_problem_universe():
    expected = pd.DataFrame([
        {"problem": "easy", "solver_id": "a"},
        {"problem": "hard", "solver_id": "a"},
    ])
    observed = pd.DataFrame([
        {"problem": "easy", "solver_id": "a", "status": "optimal", "run_time_seconds": 1.0},
        {"problem": "hard", "solver_id": "a", "status": "optimal", "run_time_seconds": 100.0},
        {"problem": "easy", "solver_id": "previous-solver", "status": "optimal", "run_time_seconds": 1.0},
    ])
    gm = shifted_geomean(observed, max_value=1000, expected=expected).set_index("solver_id")
    assert gm.loc["previous-solver", "failure_count"] == 1
    assert gm.loc["previous-solver", "run_time_seconds"] == pytest.approx(math.sqrt(11 * 1010) - 10)


@pytest.mark.parametrize("invalid", [-1.0, float("nan"), float("inf")])
def test_valid_successful_retry_beats_invalid_success_metric(invalid):
    observed = pd.DataFrame([
        {"problem": "p", "solver_id": "a", "status": "optimal", "run_time_seconds": invalid},
        {"problem": "p", "solver_id": "a", "status": "optimal", "run_time_seconds": 2.0},
        {"problem": "p", "solver_id": "b", "status": "optimal", "run_time_seconds": 4.0},
    ])
    gm = shifted_geomean(observed, max_value=1000).set_index("solver_id")
    assert gm.loc["a", "run_time_seconds"] == pytest.approx(2)
    assert gm.loc["a", "success_count"] == 1
    assert (performance_profile(observed, n_tau=3)["a"] == 1).all()


@pytest.mark.parametrize("metric", ["run_time_seconds", "iterations", "kkt.primal_res_rel"])
@pytest.mark.parametrize("penalty", [None, 1.0])
def test_geomean_penalty_is_fixed_even_when_successes_exceed_it(metric, penalty):
    # Exceed every built-in default, exercising the same invariant in all units.
    frame = pd.DataFrame([
        {"problem": p, "solver_id": "all", "status": "optimal", metric: 2e6}
        for p in ("p", "q")
    ] + [
        {"problem": "p", "solver_id": "some", "status": "optimal", metric: 1.5e6},
        {"problem": "q", "solver_id": "some", "status": "time_limit", metric: 1},
    ])
    # Missing "none" is charged on both problems even without recorded attempts.
    expected = pd.DataFrame([{"problem": p, "solver_id": "none"} for p in ("p", "q")])
    gm = shifted_geomean(frame, metric=metric, max_value=penalty, timeout_seconds=300, expected=expected).set_index("solver_id")
    fixed = penalty if penalty is not None else {"run_time_seconds": 900, "iterations": 1e6, "kkt.primal_res_rel": 1}[metric]
    assert (gm["max_value"] == fixed).all()
    assert gm.loc["none", metric] == pytest.approx(fixed)
    assert gm.loc["none", "failure_count"] == 2
    explicit = shifted_geomean(frame, metric=metric, max_value=3e6, expected=expected).set_index("solver_id")
    assert (explicit["max_value"] == 3e6).all()
    assert explicit.loc["none", metric] == pytest.approx(3e6)


def test_expected_includes_are_intersected_with_available_listing(tmp_path):
    run = _incomplete_run(tmp_path)
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["config"]["datasets"][0]["include"].append("typo")
    (run / "manifest.json").write_text(json.dumps(manifest))
    assert "typo" not in set(expected_results(run)["problem"])
    assert "typo" not in set(missing_results(run)["problem"])
    assert completion_summary(run)["expected"].sum() == 6


def test_missing_dataset_includes_fall_back_but_empty_staged_listing_does_not(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    config = {"datasets": [{"id": "lp", "name": "netlib", "include": ["planned", "excluded"],
                            "exclude": ["excluded"]}], "solvers": [{"id": "s"}]}
    (run / "manifest.json").write_text(json.dumps({"config": config}))
    expected = expected_results(run, repo_root=tmp_path)
    assert expected.to_dict("records") == [{"dataset": "lp", "problem": "planned", "solver_id": "s"}]
    # Different manifest path avoids the existing manifest-keyed listing cache.
    staged = tmp_path / "staged_run"
    staged.mkdir()
    (staged / "manifest.json").write_text(json.dumps({"config": config}))
    (tmp_path / "problem_classes" / "netlib_data" / "feasible").mkdir(parents=True)
    assert expected_results(staged, repo_root=tmp_path).empty


def test_merged_expected_groups_keep_filters_and_solver_associations(tmp_path):
    run = tmp_path / "merged"
    run.mkdir()
    # The display config's union is deliberately broader than the true source
    # selections, as can happen for mixed include/exclude filters in a merge.
    dataset = {"id": "qp", "name": "synthetic_qp"}
    group_a = {"datasets": [{**dataset, "exclude": ["one_variable_lp"]}], "solvers": ["a"]}
    group_b = {"datasets": [{**dataset, "include": ["one_variable_eq"]}], "solvers": ["b"]}
    manifest = {"config": {"datasets": [dataset], "solvers": [{"id": s} for s in ("a", "b")]},
                "derived": {"selections": [group_a, group_b, group_a]}}
    (run / "manifest.json").write_text(json.dumps(manifest))
    expected = expected_results(run)
    assert expected.to_dict("records") == [
        {"dataset": "qp", "problem": "one_variable_eq", "solver_id": "a"},
        {"dataset": "qp", "problem": "one_variable_eq", "solver_id": "b"},
    ]
    group_b["datasets"] = [{**dataset, "include": ["one_variable_lp"]}]
    (run / "manifest.json").write_text(json.dumps(manifest))
    expected = expected_results(run)
    assert len(expected) == 2
    assert expected.iloc[1].to_dict() == {"dataset": "qp", "problem": "one_variable_lp", "solver_id": "b"}
    # Comparisons intentionally use the common problem population, while
    # planned-job completion counts preserve the associations above.
    gm = shifted_geomean(pd.DataFrame(), max_value=1000, expected=expected)
    assert gm["failure_count"].tolist() == [2, 2]


def _run_with_options_now_rejected(tmp_path):
    """A run directory an earlier release wrote from a config with options the
    datasets ignored: ``subset`` on Maros-Meszaros (a run-level default) and
    the typo ``kernal`` on libsvm_qp. Both are rejected in a new config."""
    run = tmp_path / "old_run"
    run.mkdir()
    config = {
        "timeout_seconds": 300,
        "datasets": [
            {"name": "maros_meszaros", "id": "maros_meszaros", "include": ["AUG2D", "CVXQP1_S"],
             "dataset_options": {"subset": "feasible"}},
            {"name": "libsvm_qp", "id": "libsvm_qp",
             "dataset_options": {"kernal": "rbf", "subset": "heart,diabetes"}},
            {"name": "netlib", "id": "netlib", "include": ["afiro"],
             "dataset_options": {"subset": "all"}},
        ],
        "solvers": [{"id": "s", "solver": "scs", "settings": {}}],
    }
    (run / "manifest.json").write_text(json.dumps({"config": config}))
    observed = {"dataset": "maros_meszaros", "problem": "AUG2D", "solver_id": "s",
                "status": "optimal", "run_time_seconds": 1.0}
    (run / "results.jsonl").write_text(json.dumps(with_passing_kkt(observed)) + "\n")
    return run


def test_a_run_whose_manifest_has_options_now_rejected_is_still_read(tmp_path, repo_root):
    run = _run_with_options_now_rejected(tmp_path)

    completion = completion_summary(run, repo_root=repo_root).set_index("dataset")
    assert completion.loc["maros_meszaros", "expected"] == 2
    assert completion.loc["maros_meszaros", "completed"] == 1
    assert completion.loc["libsvm_qp", "expected"] == 2
    # NETLIB read the subset as a folder name, which does not exist: the
    # include list stands in for it, as for any missing data directory.
    assert completion.loc["netlib", "expected"] == 1
    missing = missing_results(run, repo_root=repo_root)
    assert sorted(missing["problem"]) == ["CVXQP1_S", "afiro", "svm_dual_diabetes", "svm_dual_heart"]
    for command in (["summary", str(run)], ["missing", str(run)]):
        result = CliRunner().invoke(main, [*command, "--repo-root", str(repo_root)])
        assert result.exit_code == 0, result.output
    write_run_report(run, repo_root=repo_root)
    assert (run / "report" / "completion.csv").is_file()


def test_a_run_of_bundled_data_is_read_without_the_data(tmp_path, monkeypatch):
    """An install without the checkout's data reads a run as if its data
    directory were missing, instead of failing."""
    from solver_benchmarks.datasets import base as base_module

    monkeypatch.setattr(base_module, "_installed_checkout", lambda: None)
    run = tmp_path / "run"
    run.mkdir()
    config = {"datasets": [{"id": "lp", "name": "netlib", "include": ["afiro"]},
                           {"id": "qp", "name": "maros_meszaros"}],
              "solvers": [{"id": "s", "solver": "scs"}]}
    (run / "manifest.json").write_text(json.dumps({"config": config}))
    expected = expected_results(run, repo_root=tmp_path)
    assert expected.to_dict("records") == [{"dataset": "lp", "problem": "afiro", "solver_id": "s"}]
    result = CliRunner().invoke(main, ["missing", str(run), "--repo-root", str(tmp_path)])
    assert result.exit_code == 0, result.output


def test_recorded_options_go_through_a_subclass_constructor():
    from solver_benchmarks.datasets.synthetic import SyntheticQPDataset

    class _WithInit(SyntheticQPDataset):
        option_names = None

        def __init__(self, repo_root=None, **options):
            super().__init__(repo_root=repo_root, **options)
            self.extra = options.get("extra")

    dataset = _WithInit.from_recorded_options(options={"extra": 3})
    assert dataset.extra == 3
    plain = SyntheticQPDataset.from_recorded_options(options={"unread": 1})
    assert plain.options == {"unread": 1}


# --- rows the manifest does not plan ---


def _planned_and_leftover_run(tmp_path, *, leftovers=True):
    """A finished plan of solver ``new`` on ``d``, and what an earlier config
    left in the directory: a solver and a dataset the manifest does not have."""
    run = tmp_path / "run"
    run.mkdir()
    config = {"datasets": [{"name": "synthetic_qp", "id": "d", "include": ["one_variable_eq", "one_variable_lp"]}],
              "solvers": [{"id": "new", "solver": "scs", "settings": {}}]}
    (run / "manifest.json").write_text(json.dumps({"config": config}))
    keys = [("d", "one_variable_eq", "new"), ("d", "one_variable_lp", "new")]
    if leftovers:
        keys += [("d", "one_variable_eq", "old"), ("gone", "one_variable_eq", "new"), ("gone", "x", "new")]
    rows = [with_passing_kkt({"dataset": d, "problem": p, "solver_id": s, "status": "optimal", "run_time_seconds": 1.0})
            for d, p, s in keys]
    (run / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return run


def test_rows_outside_the_manifest_are_named_and_still_compared(tmp_path):
    run = _planned_and_leftover_run(tmp_path)
    named = "3 rows of 2 solver/dataset pairs the manifest does not plan are compared too"
    runner = CliRunner()
    missing = runner.invoke(main, ["missing", str(run)])
    assert missing.exit_code == 0, missing.output
    assert "No missing results among the solves the manifest plans." in missing.output
    assert named in missing.output and "new on gone (2)" in missing.output and "old on d (1)" in missing.output
    assert named in runner.invoke(main, ["summary", str(run)]).output

    write_run_report(run)
    report = (run / "report" / "index.md").read_text()
    summary = report.split("## Executive Summary")[1].split("\n## ")[0]
    assert "duplicate rows among the solves the manifest plans." in summary and named in summary
    assert "duplicate rows." not in summary
    assert "| Rows outside the manifest | 3 |" in report
    assert named in report.split("## Run Completion")[1].split("\n## ")[0]
    outside = pd.read_csv(run / "report" / "rows_outside_manifest.csv")
    assert sorted(outside.itertuples(index=False, name=None)) == [("new", "gone", 2), ("old", "d", 1)]
    # The plan itself is complete, and the comparison keeps every row.
    completion = pd.read_csv(run / "report" / "completion.csv")
    assert completion["complete"].tolist() == [True]
    headline = pd.read_csv(run / "report" / "headline_solver_metrics.csv").set_index("solver_id")
    assert headline["success_count"].to_dict() == {"new": 4, "old": 1}


def test_a_run_of_the_planned_rows_only_gets_the_plain_all_clear(tmp_path):
    run = _planned_and_leftover_run(tmp_path, leftovers=False)
    assert CliRunner().invoke(main, ["missing", str(run)]).output == "No missing results.\n"
    write_run_report(run)
    report = (run / "report" / "index.md").read_text()
    assert "Completion checks found no missing, unexpected, or duplicate rows." in report
    assert "| Rows outside the manifest | 0 |" in report
    assert "does not plan" not in report


def test_a_problem_no_longer_included_is_unexpected(tmp_path):
    run = _planned_and_leftover_run(tmp_path, leftovers=False)
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["config"]["datasets"][0]["include"] = ["one_variable_eq"]
    (run / "manifest.json").write_text(json.dumps(manifest))
    (row,) = completion_summary(run, load_results(run)).to_dict("records")
    assert (row["expected"], row["missing"], row["unexpected"], row["complete"]) == (1, 0, 1, False)


# --- a directory that is no run, a run without its manifest, a metric nobody has ---


@pytest.mark.parametrize("command", ["summary", "failures", "missing", "profile", "geomean", "plot", "report"])
def test_analysis_of_a_directory_that_is_no_run_is_refused_and_writes_nothing(tmp_path, command):
    parent = tmp_path / "results"
    (parent / "run").mkdir(parents=True)
    result = CliRunner().invoke(main, [command, str(parent)])
    assert result.exit_code == 1 and "is not a run directory" in result.output
    assert [path.name for path in parent.iterdir()] == ["run"]


def test_a_report_of_a_run_without_results_leaves_no_empty_directory(tmp_path):
    run = _planned_and_leftover_run(tmp_path)
    (run / "results.jsonl").unlink()
    result = CliRunner().invoke(main, ["report", str(run)])
    assert result.exit_code == 0, result.output
    assert not (run / "report").exists()


def test_missing_without_a_manifest_says_nothing_was_checked(tmp_path):
    run = _planned_and_leftover_run(tmp_path)
    (run / "manifest.json").unlink()
    result = CliRunner().invoke(main, ["missing", str(run)])
    assert result.exit_code == 1
    assert "no manifest.json" in result.output and "No missing results" not in result.output
    # The other commands compare what was recorded.
    assert CliRunner().invoke(main, ["failures", str(run)]).exit_code == 0


def test_a_run_left_with_only_its_parquet_is_still_analysed(tmp_path):
    from solver_benchmarks.core.storage import normalize_table_for_parquet, read_results_jsonl

    run = _planned_and_leftover_run(tmp_path)
    normalize_table_for_parquet(read_results_jsonl(run / "results.jsonl")).to_parquet(run / "results.parquet")
    for name in ("results.jsonl", "manifest.json"):
        (run / name).unlink()
    result = CliRunner().invoke(main, ["failures", str(run)])
    assert result.exit_code == 0 and "old" in result.output


@pytest.mark.parametrize("command", ["profile", "geomean", "plot", "report"])
def test_a_metric_no_result_has_is_refused(tmp_path, command):
    run = _planned_and_leftover_run(tmp_path)
    before = sorted(run.iterdir())
    result = CliRunner().invoke(main, [command, str(run), "--metric", "run_time_second"])
    assert result.exit_code == 1
    assert "'run_time_second' (did you mean 'run_time_seconds'?)" in result.output
    assert sorted(run.iterdir()) == before
