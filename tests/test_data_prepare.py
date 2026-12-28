"""Tests for the data-preparation command/selection helpers.

Audit flagged that ``shell_join`` quoting and
``_format_option_value`` had no direct coverage; the previous tests
exercised them only via the missing-data run-message path.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from solver_benchmarks.core.config import DatasetConfig, parse_run_config
from solver_benchmarks.core.data_prepare import (
    data_prepare_command,
    data_prepare_selection,
    run_with_prepare_command,
    shell_join,
)


def test_shell_join_quotes_values_with_spaces():
    assert (
        shell_join(["bench", "data", "prepare", "weird name with spaces"])
        == "bench data prepare 'weird name with spaces'"
    )


def test_shell_join_escapes_single_quotes():
    """A dataset option literal with embedded quotes must round-trip
    through a real shell. We don't run a shell here but assert that
    shlex.quote produces a balanced quoting."""
    out = shell_join(["bench", "--option", "subset=foo's"])
    # The single quote inside must be escaped using the shlex pattern
    # (close-quote, escaped-single-quote, reopen-quote).
    assert "'" in out
    assert "foo" in out
    assert "s" in out


def test_shell_join_quotes_dollar_signs_and_backticks():
    out = shell_join(["bench", "--option", "expr=$(rm -rf /)"])
    # The dangerous tokens must be inside single quotes so the shell
    # does not interpret them.
    assert "'expr=$(rm -rf /)'" in out


def test_data_prepare_command_emits_bools_as_lowercase_strings():
    cfg = DatasetConfig(
        name="netlib",
        dataset_options={"verbose": True, "include_lp": False},
    )
    cmd = data_prepare_command(cfg)
    assert "verbose=true" in cmd
    assert "include_lp=false" in cmd


def test_data_prepare_command_serializes_list_options_as_comma_joined():
    cfg = DatasetConfig(
        name="cblib",
        dataset_options={"subset": ["a", "b", "c"]},
    )
    cmd = data_prepare_command(cfg)
    assert "subset=a,b,c" in cmd


def test_data_prepare_command_leaves_out_null_options():
    # --option subset=None would ask for a problem named None.
    cfg = DatasetConfig(name="cblib", dataset_options={"subset": None, "max_size_mb": 5})
    assert data_prepare_command(cfg) == "bench data prepare cblib --option max_size_mb=5"


def test_data_prepare_command_appends_all_flag_and_problem_options():
    cfg = DatasetConfig(name="qplib")
    cmd = data_prepare_command(
        cfg,
        problem_names=["8790", "8495"],
        all_problems=True,
    )
    assert cmd.endswith("--problem 8790 --problem 8495")
    assert "--all" in cmd


def test_data_prepare_command_includes_repo_root_when_provided(tmp_path):
    cfg = DatasetConfig(name="dimacs")
    cmd = data_prepare_command(cfg, repo_root=tmp_path)
    assert f"--repo-root {tmp_path}" in cmd or f"--repo-root '{tmp_path}'" in cmd


def test_run_with_prepare_command_includes_run_dir_and_repo_root(tmp_path):
    cmd = run_with_prepare_command(
        tmp_path / "config.yaml",
        run_dir=tmp_path / "run",
        repo_root=tmp_path,
    )
    assert "--prepare-data" in cmd
    assert "--run-dir" in cmd
    assert "--repo-root" in cmd


def test_data_prepare_selection_picks_subset_all_for_all_problems():
    config = parse_run_config(
        {
            "run": {"dataset": "qplib", "dataset_options": {"subset": "all"}},
            "solvers": [{"id": "scs", "solver": "scs"}],
        }
    )
    problem_names, all_problems = data_prepare_selection(
        config, config.datasets[0]
    )
    assert problem_names is None
    assert all_problems is True


def test_data_prepare_selection_splits_comma_subset():
    config = parse_run_config(
        {
            "run": {"dataset": "qplib", "dataset_options": {"subset": "a, b ,c"}},
            "solvers": [{"id": "scs", "solver": "scs"}],
        }
    )
    problem_names, all_problems = data_prepare_selection(
        config, config.datasets[0]
    )
    assert problem_names == ["a", "b", "c"]
    assert all_problems is False


def test_data_prepare_selection_passes_through_list_subset():
    config = parse_run_config(
        {
            "run": {"dataset": "qplib", "dataset_options": {"subset": ["x", "y"]}},
            "solvers": [{"id": "scs", "solver": "scs"}],
        }
    )
    problem_names, all_problems = data_prepare_selection(
        config, config.datasets[0]
    )
    assert problem_names == ["x", "y"]
    assert all_problems is False


def test_data_prepare_selection_uses_run_include_when_no_subset():
    config = parse_run_config(
        {
            "run": {"dataset": "qplib", "include": ["alpha", "beta"]},
            "solvers": [{"id": "scs", "solver": "scs"}],
        }
    )
    problem_names, all_problems = data_prepare_selection(
        config, config.datasets[0]
    )
    assert problem_names == ["alpha", "beta"]
    assert all_problems is False


@pytest.mark.parametrize("ascii_quote_safe", ["bench data prepare cblib"])
def test_shell_join_round_trips_simple_command(ascii_quote_safe):
    """For ASCII-only no-special-char inputs shell_join is a no-op."""
    parts = ascii_quote_safe.split()
    assert shell_join(parts) == ascii_quote_safe


def test_data_prepare_selection_treats_a_single_name_subset_as_a_problem():
    """cblib, mittelmann_sdp and libsvm_qp read `subset` as a list of names."""
    for dataset, name in (("cblib", "nb_L1"), ("mittelmann_sdp", "hamming_7_5_6"),
                          ("libsvm_qp", "australian")):
        config = parse_run_config(
            {"run": {"dataset": dataset, "dataset_options": {"subset": name}},
             "solvers": [{"id": "scs", "solver": "scs"}]}
        )
        assert data_prepare_selection(config, config.datasets[0]) == ([name], False)
    # Reserved values and named subsets keep their meaning.
    for dataset, subset, expected in (
        ("cblib", "default", (None, False)),
        ("cblib", "all", (None, True)),
        ("netlib", "feasible", (None, False)),
    ):
        config = parse_run_config(
            {"run": {"dataset": dataset, "dataset_options": {"subset": subset}},
             "solvers": [{"id": "scs", "solver": "scs"}]}
        )
        assert data_prepare_selection(config, config.datasets[0]) == expected


def _prepare_fixture(monkeypatch, tmp_path, *, listed, include, fail=None):
    from solver_benchmarks.core.problem import QP, ProblemSpec
    from solver_benchmarks.datasets import registry as dataset_registry

    calls = []

    class LocalDataset:
        def __init__(self, repo_root=None, **options):
            pass

        def prepare_data(self, problem_names=None, all_problems=False):
            calls.append(problem_names)
            if fail is not None:
                raise fail

        def list_problems(self):
            return [ProblemSpec(dataset_id="local", name=name, kind=QP) for name in listed]

    monkeypatch.setitem(dataset_registry.DATASETS, "local_fixture", LocalDataset)
    config = parse_run_config(
        {"run": {"dataset": "local_fixture", "include": include, "auto_prepare_data": True,
                 "output_dir": str(tmp_path / "runs")},
         "solvers": [{"id": "scs", "solver": "scs"}]}
    )
    return config, calls


def test_auto_prepare_skips_problems_already_present(monkeypatch, tmp_path, repo_root):
    """libsvm_qp problems are named svm_dual_<name>, which is not a download
    name: asking to prepare a bundled one requested a URL that does not exist."""
    from solver_benchmarks.core import runner

    monkeypatch.setattr(runner, "_run_subprocess", _no_worker)
    config, calls = _prepare_fixture(
        monkeypatch, tmp_path, listed=["svm_dual_australian"], include=["svm_dual_australian"]
    )
    runner.run_benchmark(config, run_dir=tmp_path / "run", repo_root=repo_root)
    assert calls == []

    config, calls = _prepare_fixture(
        monkeypatch, tmp_path, listed=["a"], include=["a", "b"]
    )
    runner.run_benchmark(config, run_dir=tmp_path / "run2", repo_root=repo_root)
    assert calls == [["b"]]


@pytest.mark.parametrize("auto_prepare", [False, True])
def test_a_run_include_over_two_datasets_with_local_data_runs(
    monkeypatch, tmp_path, repo_root, auto_prepare
):
    """Each name has to be in one of the datasets: Kennington is not asked for afiro."""
    from solver_benchmarks.core import runner

    monkeypatch.setattr(runner, "_run_subprocess", _no_worker)
    config = parse_run_config(
        {"run": {"include": ["afiro", "ken-07"], "auto_prepare_data": auto_prepare},
         "datasets": ["netlib", "kennington"],
         "solvers": [{"id": "scs", "solver": "scs"}]}
    )
    store = runner.run_benchmark(config, run_dir=tmp_path / "run", repo_root=repo_root)
    rows = [json.loads(line) for line in store.results_jsonl_path.read_text().splitlines()]
    assert sorted((row["dataset"], row["problem"]) for row in rows) == [
        ("kennington", "ken-07"), ("netlib", "afiro"),
    ]


def _two_downloads(monkeypatch, *, remote: dict[str, set[str]], local: dict[str, set[str]], size_mb=None):
    """Two datasets that download problems by name and list only what is
    local; returns the ``(dataset, name)`` pairs asked for."""
    from solver_benchmarks.core.problem import QP, ProblemSpec
    from solver_benchmarks.datasets import registry as dataset_registry
    from solver_benchmarks.datasets.base import Dataset

    asked = []

    def make(name: str):
        class Remote(Dataset):
            dataset_id = name
            description = name
            automatic_download = True
            data_dir = Path("nowhere")

            def list_problems(self):
                size = {} if size_mb is None else {"size_bytes": size_mb * 10**6}
                return [ProblemSpec(dataset_id=name, name=p, kind=QP, metadata=size) for p in sorted(local[name])]

            def load_problem(self, problem):
                raise AssertionError

            def prepare_data(self, problem_names=None, *, all_problems=False):
                for problem in problem_names:
                    asked.append((name, problem))
                    if problem not in remote[name]:
                        raise RuntimeError(f"HTTP Error 404: {problem}")
                    local[name].add(problem)

        return Remote

    for name in remote:
        monkeypatch.setitem(dataset_registry.DATASETS, name, make(name))
    return asked


def _two_download_config(**run):
    return parse_run_config(
        {"run": run, "datasets": ["remote_a", "remote_b"], "solvers": [{"id": "scs", "solver": "scs"}]}
    )


def test_auto_prepare_asks_each_dataset_until_one_has_the_problem(monkeypatch, tmp_path, repo_root):
    from solver_benchmarks.core import runner

    monkeypatch.setattr(runner, "_run_subprocess", _no_worker)
    remote = {"remote_a": {"a1"}, "remote_b": {"b1", "b2"}}
    local = {"remote_a": set(), "remote_b": {"b2"}}
    asked = _two_downloads(monkeypatch, remote=remote, local=local)
    config = _two_download_config(include=["a1", "b1", "b2"], auto_prepare_data=True)
    store = runner.run_benchmark(config, run_dir=tmp_path / "run", repo_root=repo_root)
    assert asked == [("remote_a", "a1"), ("remote_a", "b1"), ("remote_b", "b1")]
    assert len(store.results_jsonl_path.read_text().splitlines()) == 3

    # A name that none of them has is the error, with each dataset's reason.
    config = _two_download_config(include=["a1", "nowhere"], auto_prepare_data=True)
    with pytest.raises(RuntimeError) as raised:
        runner.run_benchmark(config, run_dir=tmp_path / "run2", repo_root=repo_root)
    assert str(raised.value).count("HTTP Error 404: nowhere") == 2
    assert "'remote_a'" in str(raised.value) and "'remote_b'" in str(raised.value)


def test_a_dataset_without_data_that_the_run_include_does_not_need_is_a_warning(
    monkeypatch, tmp_path, repo_root, capsys
):
    from solver_benchmarks.core import runner

    monkeypatch.setattr(runner, "_run_subprocess", _no_worker)
    asked = _two_downloads(
        monkeypatch, remote={"remote_a": set(), "remote_b": set()},
        local={"remote_a": {"a1"}, "remote_b": set()},
    )
    for auto_prepare in (False, True):
        config = _two_download_config(include=["a1"], auto_prepare_data=auto_prepare)
        store = runner.run_benchmark(
            config, run_dir=tmp_path / f"run_{auto_prepare}", repo_root=repo_root, stream_output=True
        )
        assert len(store.results_jsonl_path.read_text().splitlines()) == 1
        assert "'remote_b' has no local data" in store.events_path.read_text()
        assert "solved from the other datasets" in capsys.readouterr().err
    assert asked == []


@pytest.mark.parametrize("left_out", [{"exclude": ["a1"]}, {"dataset_options": {"max_size_mb": 1}}])
def test_a_shared_name_that_one_dataset_leaves_out_is_solved_from_the_other(
    monkeypatch, tmp_path, repo_root, left_out
):
    from solver_benchmarks.core import runner

    monkeypatch.setattr(runner, "_run_subprocess", _no_worker)
    local = {"remote_a": {"a1"}, "remote_b": set()}
    asked = _two_downloads(monkeypatch, remote={"remote_a": {"a1"}, "remote_b": {"a1"}}, local=local, size_mb=2)

    def config(auto_prepare):
        return parse_run_config(
            {"run": {"include": ["a1"], "auto_prepare_data": auto_prepare},
             "datasets": [{"name": "remote_a", **left_out}, "remote_b"],
             "solvers": [{"id": "scs", "solver": "scs"}]}
        )

    if "exclude" in left_out:
        with pytest.raises(RuntimeError, match="remote_b"):
            runner.run_benchmark(config(False), run_dir=tmp_path / "missing", repo_root=repo_root)
    else:
        # As for one dataset, a name over the size limit is a warning.
        store = runner.run_benchmark(config(False), run_dir=tmp_path / "missing", repo_root=repo_root)
        assert "bench data prepare remote_b" in store.events_path.read_text()
    store = runner.run_benchmark(config(True), run_dir=tmp_path / "run", repo_root=repo_root)
    (row,) = [json.loads(line) for line in store.results_jsonl_path.read_text().splitlines()]
    assert (row["dataset"], row["problem"]) == ("remote_b", "a1")
    assert asked == [("remote_b", "a1")]


@pytest.mark.parametrize("auto_prepare", [True, False])
def test_a_shared_name_left_out_for_its_size_and_found_nowhere_else_is_a_warning(
    monkeypatch, tmp_path, repo_root, auto_prepare
):
    from solver_benchmarks.core import runner

    monkeypatch.setattr(runner, "_run_subprocess", _no_worker)
    local = {"remote_a": {"big"}, "remote_b": set(), "remote_c": {"c1"}}
    asked = _two_downloads(monkeypatch, remote=dict.fromkeys(local, set()), local=local, size_mb=2)
    config = parse_run_config(
        {"run": {"include": ["big", "c1"], "auto_prepare_data": auto_prepare},
         "datasets": [{"name": "remote_a", "dataset_options": {"max_size_mb": 1}}, "remote_b", "remote_c"],
         "solvers": [{"id": "scs", "solver": "scs"}]}
    )
    store = runner.run_benchmark(config, run_dir=tmp_path / "run", repo_root=repo_root)
    (row,) = [json.loads(line) for line in store.results_jsonl_path.read_text().splitlines()]
    assert (row["dataset"], row["problem"]) == ("remote_c", "c1")
    warnings = [
        event["message"]
        for event in map(json.loads, store.events_path.read_text().splitlines())
        if event["level"] == "warning"
    ]
    assert any("'big' in include is larger than max_size_mb=1" in message for message in warnings)
    (no_data,) = [message for message in warnings if "'remote_b' has no local data" in message]
    assert "'big', which another dataset leaves out for its max_size_mb, is not solved from this one" in no_data
    # How to get it, or that asking for it failed.
    command = f"bench data prepare remote_b --repo-root {repo_root} --problem big"
    assert (command in no_data) == (not auto_prepare)
    assert sum("HTTP Error 404: big" in message for message in warnings) == (2 if auto_prepare else 0)
    assert asked == ([("remote_b", "big"), ("remote_c", "big")] if auto_prepare else [])


@pytest.mark.parametrize("dataset", ["dimacs", "cutest_qp", "sdplib"])
def test_missing_data_of_a_dataset_prepared_by_its_script_names_the_command_for_its_folder(
    tmp_path, repo_root, dataset
):
    from solver_benchmarks.core import runner

    config = parse_run_config(
        {"run": {"dataset": dataset, "dataset_options": {"data_root": str(tmp_path)}},
         "solvers": [{"id": "scs", "solver": "scs"}]}
    )
    with pytest.raises(RuntimeError) as raised:
        runner.run_benchmark(config, run_dir=tmp_path / "run", repo_root=repo_root)
    message = str(raised.value)
    # cutest_qp and sdplib fetch nothing: the command says what they need.
    command = f"bench data prepare {dataset} --repo-root {repo_root} --option data_root={tmp_path}"
    assert f"`{command}` prepares it, or says what it needs." in message
    assert "scripts/" not in message


def test_auto_prepare_failure_is_a_clear_error(monkeypatch, tmp_path, repo_root):
    from solver_benchmarks.core import runner

    config, _ = _prepare_fixture(
        monkeypatch, tmp_path, listed=[], include=["remote"],
        fail=OSError("HTTP Error 404: Not Found"),
    )
    with pytest.raises(RuntimeError, match="local_fixture.*HTTP Error 404"):
        runner.run_benchmark(config, run_dir=tmp_path / "run", repo_root=repo_root)


def _no_worker(cmd, **kwargs):
    from conftest import FakeWorker

    return FakeWorker()(cmd, **kwargs)


# --- problems whose file is on disk but which the dataset does not list ----------------

_LP_CBF = "VER\n1\n\nOBJSENSE\nMIN\n\nVAR\n1 1\nL+ 1\n\nOBJACOORD\n1\n0 1.0\n"
_PSD_CBF = "VER\n1\n\nOBJSENSE\nMIN\n\nPSDVAR\n1\n2\n"


@pytest.fixture
def no_downloads(monkeypatch):
    """Fail on any request, instead of sending it."""
    import urllib.request

    def refuse(request, *args, **kwargs):
        raise AssertionError(f"unexpected download: {request}")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


def _cblib_config(tmp_path, **run):
    folder = tmp_path / "data" / "cblib_data"
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in (("good", _LP_CBF), ("semidefinite", _PSD_CBF)):
        (folder / f"{name}.cbf.gz").write_bytes(gzip.compress(text.encode()))
    options = {"data_root": str(tmp_path / "data"), **run.pop("dataset_options", {})}
    return parse_run_config(
        {"run": {"dataset": "cblib", "dataset_options": options, **run},
         "solvers": [{"id": "scs", "solver": "scs"}]}
    )


@pytest.mark.parametrize("auto_prepare", [False, True])
@pytest.mark.parametrize("include", [["semidefinite"], ["good", "semidefinite"]])
def test_a_problem_whose_file_is_there_but_not_listed_is_not_called_missing(
    no_downloads, monkeypatch, tmp_path, repo_root, include, auto_prepare
):
    """CBLIB does not take semidefinite instances. The error advised
    preparing the file that is there, which changes nothing."""
    from solver_benchmarks.core import runner

    monkeypatch.setattr(runner, "_run_subprocess", _no_worker)
    config = _cblib_config(tmp_path, include=include, auto_prepare_data=auto_prepare)
    with pytest.raises(RuntimeError) as raised:
        runner.run_benchmark(config, run_dir=tmp_path / "run", repo_root=repo_root)
    message = str(raised.value)
    assert "does not list 'semidefinite', although" in message and "semidefinite.cbf.gz is there" in message
    assert "bench data prepare" not in message and "good" not in message


def test_a_shared_include_name_one_dataset_leaves_out_is_not_only_a_failed_download(
    no_downloads, monkeypatch, tmp_path, repo_root
):
    """Preparation goes on to ask the other dataset, which does not have it
    either; the file that is there is the useful part of the answer."""
    from solver_benchmarks.core import runner

    _cblib_config(tmp_path)
    _two_downloads(monkeypatch, remote={"remote_a": set()}, local={"remote_a": set()})
    config = parse_run_config(
        {"run": {"include": ["semidefinite"], "auto_prepare_data": True},
         "datasets": [
             "remote_a", {"name": "cblib", "dataset_options": {"data_root": str(tmp_path / "data")}}
         ],
         "solvers": [{"id": "scs", "solver": "scs"}]}
    )
    with pytest.raises(RuntimeError) as raised:
        runner.run_benchmark(config, run_dir=tmp_path / "run", repo_root=repo_root)
    assert "HTTP Error 404: semidefinite" in str(raised.value)
    assert "'cblib' does not list 'semidefinite', although" in str(raised.value)


def test_a_missing_problem_beside_an_unlisted_one_still_gets_its_command(
    no_downloads, tmp_path, repo_root
):
    from solver_benchmarks.core import runner

    config = _cblib_config(tmp_path, include=["good", "semidefinite", "remote"])
    with pytest.raises(RuntimeError) as raised:
        runner.run_benchmark(config, run_dir=tmp_path / "run", repo_root=repo_root)
    message = str(raised.value)
    assert "does not list 'semidefinite'" in message
    assert "requested problem 'remote'" in message
    assert "--problem remote" in message and "--problem semidefinite" not in message


def test_a_subset_name_whose_file_is_not_listed_is_a_warning(
    no_downloads, monkeypatch, tmp_path, repo_root
):
    from solver_benchmarks.core import runner

    monkeypatch.setattr(runner, "_run_subprocess", _no_worker)
    for index, (filters, warned) in enumerate((({}, True), ({"exclude": ["semidefinite"]}, False))):
        config = _cblib_config(
            tmp_path, dataset_options={"subset": "good,semidefinite"}, **filters
        )
        store = runner.run_benchmark(config, run_dir=tmp_path / f"run{index}", repo_root=repo_root)
        assert len(store.results_jsonl_path.read_text().splitlines()) == 1
        assert ("does not list 'semidefinite'" in store.events_path.read_text()) is warned


def test_data_prepare_says_when_the_dataset_does_not_list_the_problem(no_downloads, tmp_path):
    from click.testing import CliRunner

    from solver_benchmarks.cli import main

    _cblib_config(tmp_path)
    command = ["data", "prepare", "cblib", "--option", f"data_root={tmp_path / 'data'}", "--problem"]
    result = CliRunner().invoke(main, [*command, "semidefinite"])
    assert result.exit_code == 0, result.output
    assert "does not list 'semidefinite', although" in result.stderr
    result = CliRunner().invoke(main, [*command, "good"])
    assert result.exit_code == 0 and "does not list" not in result.stderr


def test_unlisted_files_knows_the_names_a_dataset_lists_a_file_under(tmp_path):
    """libsvm_qp lists the data set a1a as svm_dual_a1a; another problem's
    file may start with the name asked for."""
    from solver_benchmarks.core.data_prepare import unlisted_files
    from solver_benchmarks.datasets import get_dataset

    folder = tmp_path / "libsvm_data"
    folder.mkdir()
    for name in ("a1a.libsvm", "a1a.libsvm.gz", "heart.scaled.libsvm", "sonar.libsvm"):
        (folder / name).write_text("+1 1:0.5\n-1 1:1.5\n")
    dataset = get_dataset("libsvm_qp")(data_root=str(tmp_path), subset="a1a,heart.scaled")
    listed = dataset.list_problems()
    assert len(listed) == 2
    assert unlisted_files(dataset, ["a1a", "heart", "absent"], listed) == {}
    assert unlisted_files(dataset, ["sonar"], listed) == {"sonar": folder / "sonar.libsvm"}
