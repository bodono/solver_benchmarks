"""Tests for the campaign scripts under ``tools/``.

``tools/`` is not a package and nothing in the harness imports it, so these
tests load the scripts by path. They pin the parts that must agree with the
harness: the figures score outcomes exactly as ``solver_benchmarks.analysis``
does, the "largest quartile" is sized from problem metadata rather than from
whichever rows happen to carry it, and every campaign config the generator
writes is one the harness can load. ``tools/bench_modal.py`` imports Modal,
which is not installed here, so it is loaded with a stand-in for ``modal``.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import with_passing_kkt

from solver_benchmarks.analysis.profiles import shifted_geomean
from solver_benchmarks.core import status
from solver_benchmarks.core.config import load_run_config

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(f"_tools_{name}", TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def make_figures():
    return _load_tool("make_figures")


@pytest.fixture(scope="module")
def make_campaign():
    return _load_tool("make_campaign")


def _row(problem, solver_id, row_status, seconds, **extra):
    return {"dataset": "netlib_infeasible", "problem": problem, "solver_id": solver_id,
            "status": row_status, "run_time_seconds": seconds, **extra}


def _final_fractions(profile: pd.DataFrame) -> dict[str, float]:
    return profile.iloc[-1].drop("tau").to_dict()


def test_profile_scores_known_infeasible_problems_like_the_harness(make_figures):
    # On problems known to be infeasible the correct answer is a certificate;
    # a claim of optimality is wrong. The profile must agree with the geomean
    # bars drawn next to it, which go through the harness outcome helpers.
    expected = {"metadata.expected_status": status.EXPECT_INFEASIBLE}
    df = pd.DataFrame([
        row
        for problem in ("bgdbg1", "itest2")
        for row in (
            _row(problem, "scs_cpu_1e-4", status.PRIMAL_INFEASIBLE, 0.5, **expected),
            _row(problem, "osqp_1e-4", status.OPTIMAL, 0.2, **expected),
        )
    ])

    fractions = _final_fractions(make_figures.full_denominator_profile(df))

    assert fractions == {"osqp_1e-4": 0.0, "scs_cpu_1e-4": 1.0}
    bars = shifted_geomean(df, metric="run_time_seconds", max_value=make_figures.failure_penalty("infeas"))
    solved = dict(zip(bars["solver_id"], bars["success_count"]))
    assert {sid: fractions[sid] * 2 for sid in fractions} == solved


def test_profile_rejects_a_certificate_the_harness_found_invalid(make_figures):
    expected = {"metadata.expected_status": status.EXPECT_INFEASIBLE}
    df = pd.DataFrame([
        _row("bgdbg1", "scs_cpu_1e-4", status.PRIMAL_INFEASIBLE, 0.5, **{**expected, "kkt.valid": True}),
        _row("bgdbg1", "clarabel_1e-4", status.PRIMAL_INFEASIBLE, 0.3, **{**expected, "kkt.valid": False}),
    ])

    fractions = _final_fractions(make_figures.full_denominator_profile(df))

    assert fractions == {"clarabel_1e-4": 0.0, "scs_cpu_1e-4": 1.0}


def test_profile_keeps_unsolved_and_unattempted_problems_in_the_denominator(make_figures):
    df = pd.DataFrame([
        {"dataset": "lp", "problem": "a", "solver_id": "scs_cpu_1e-4", "status": status.OPTIMAL,
         "run_time_seconds": 1.0},
        {"dataset": "lp", "problem": "a", "solver_id": "highs_1e-4", "status": status.OPTIMAL,
         "run_time_seconds": 2.0},
        # Every solver failed on b; c has no highs row at all.
        {"dataset": "lp", "problem": "b", "solver_id": "scs_cpu_1e-4", "status": status.TIME_LIMIT,
         "run_time_seconds": 360.0},
        {"dataset": "lp", "problem": "b", "solver_id": "highs_1e-4", "status": status.SOLVER_ERROR,
         "run_time_seconds": 1.0},
        {"dataset": "lp", "problem": "c", "solver_id": "scs_cpu_1e-4", "status": status.OPTIMAL,
         "run_time_seconds": 1.0},
    ])

    profile = make_figures.full_denominator_profile(df)

    assert _final_fractions(profile) == pytest.approx({"scs_cpu_1e-4": 2 / 3, "highs_1e-4": 1 / 3})
    assert profile["tau"].iloc[0] == pytest.approx(1.0)
    assert profile["tau"].iloc[-1] == pytest.approx(make_figures.TAU_MAX)


def _sized_rows(known: int, unknown: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for i in range(1, known + 1):
        for sid in ("scs_cpu_1e-4", "clarabel_1e-4"):
            rows.append({"dataset": "lp", "problem": f"small{i}", "solver_id": sid,
                         "status": status.OPTIMAL, "run_time_seconds": 1.0,
                         "metadata.nnz_a": 1000 * i, "metadata.nnz_p": 0})
    # Rows the runner writes itself (harness timeout, crashed worker) carry
    # no dimensions; when every solver ended that way the results alone
    # cannot size the problem.
    for name in unknown:
        for sid in ("scs_cpu_1e-4", "clarabel_1e-4"):
            rows.append({"dataset": "lp", "problem": name, "solver_id": sid,
                         "status": status.TIME_LIMIT, "run_time_seconds": 360.0,
                         "metadata.nnz_a": np.nan, "metadata.nnz_p": np.nan})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("factor, late", [
    (0.5, False),
    (1.0, False),    # exactly the limit
    (1.005, False),  # inside the 1 % grace
    (1.02, True),    # past it
])
def test_a_solve_is_late_only_past_the_limit_plus_the_grace(make_figures, factor, late):
    assert make_figures.LATE_GRACE == 0.01
    limit = 300.0
    df = pd.DataFrame([_row("p", "scs_1e-4", status.OPTIMAL, limit * factor)])
    marked = make_figures.mark_late(df, limit)
    assert marked["status"].iloc[0] == (status.TIME_LIMIT if late else status.OPTIMAL)
    # The input frame is left alone.
    assert df["status"].iloc[0] == status.OPTIMAL


def test_scs_time_limit_warnings_flag_update_errors_and_mixed_modes(make_figures):
    mode = "info.scs_time_limit_mode"
    err = "info.scs_time_limit_update_error"
    df = pd.DataFrame([
        _row("a", "scs_1e-4", status.OPTIMAL, 1.0, **{mode: "solve_minus_setup", err: None}),
        _row("b", "scs_1e-4", status.OPTIMAL, 1.0, **{mode: "solve_minus_setup", err: None}),
        _row("a", "clarabel_1e-4", status.OPTIMAL, 1.0, **{mode: None, err: None}),
    ])
    assert make_figures.scs_time_limit_warnings(df) == []
    assert make_figures.scs_time_limit_warnings(df.drop(columns=[mode, err])) == []
    df.loc[1, mode] = "construction_after_update_error"
    df.loc[1, err] = "RuntimeError: boom"
    warnings = make_figures.scs_time_limit_warnings(df)
    assert len(warnings) == 2
    assert "update() failed on 1 row" in warnings[0] and "boom" in warnings[0]
    assert "not all given the limit minus setup" in warnings[1]
    # A whole solver id in construction mode (an SCS without settings in
    # update) is flagged too, so two builds compared differ visibly.
    df.loc[1, mode] = "solve_minus_setup"
    df.loc[1, err] = None
    df.loc[2, mode] = "construction"
    df.loc[2, "solver_id"] = "scs332_1e-4"
    warnings = make_figures.scs_time_limit_warnings(df)
    assert warnings == ["scs332_1e-4: SCS rows not all given the limit minus setup (construction 1)"]


def test_largest_quartile_sizes_unsized_problems_through_the_lookup(make_figures):
    df = _sized_rows(6, ("huge1", "huge2"))
    looked_up = []

    def lookup(dataset, problem):
        looked_up.append((dataset, problem))
        return 10_000_000

    sizes = make_figures.problem_sizes(df, size_lookup=lookup)
    big = make_figures.largest_quartile(df, sizes)

    assert sorted(looked_up) == [("lp", "huge1"), ("lp", "huge2")]
    assert sorted(big["problem"].unique()) == ["huge1", "huge2"]


def test_largest_quartile_reports_unknown_sizes_instead_of_counting_them_as_zero(make_figures, capsys):
    df = _sized_rows(4, ("huge1", "huge2", "huge3", "huge4"))

    big = make_figures.largest_quartile(df, make_figures.problem_sizes(df))

    # Zeros for the four unsized problems would pull the cutoff down to
    # 2250 and admit small3; the cutoff is taken over known sizes only.
    assert sorted(big["problem"].unique()) == ["small4"]
    err = capsys.readouterr().err
    assert "huge1" in err and "huge4" in err


def test_problem_sizes_use_any_row_that_recorded_dimensions(make_figures):
    # A solver that returned a failure status still went through the
    # worker, which records the problem's dimensions whatever status the
    # solver reported.
    df = pd.DataFrame([
        {"dataset": "lp", "problem": "p", "solver_id": "a", "status": status.SOLVER_ERROR,
         "run_time_seconds": 1.0, "metadata.nnz_a": 40, "metadata.nnz_p": 2},
        {"dataset": "lp", "problem": "p", "solver_id": "b", "status": status.TIME_LIMIT,
         "run_time_seconds": 360.0},
        {"dataset": "cone", "problem": "q", "solver_id": "a", "status": status.OPTIMAL,
         "run_time_seconds": 1.0, "metadata.nnz_a": 7},
    ])

    def lookup(dataset, problem):  # pragma: no cover - must not be needed
        raise AssertionError(f"{dataset}/{problem} should be sized from its rows")

    sizes = make_figures.problem_sizes(df, size_lookup=lookup)

    assert sizes.to_dict() == {("cone", "q"): 7.0, ("lp", "p"): 42.0}


def test_registry_size_lookup_loads_problems_named_in_the_manifest(make_figures, tmp_path, repo_root):
    manifest = {"config": {"datasets": [{"id": "qp_alias", "name": "synthetic_qp"}]}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    lookup = make_figures.registry_size_lookup(tmp_path, repo_root=repo_root)

    assert lookup("qp_alias", "one_variable_lp") == 1
    assert lookup("not_in_manifest", "one_variable_lp") is None


def test_make_figures_main_writes_figures_and_summary(make_figures, tmp_path, monkeypatch):
    run_dir = tmp_path / "lp_run"
    run_dir.mkdir()
    rows = _sized_rows(4, ())
    with (run_dir / "results.jsonl").open("w") as handle:
        for record in rows.to_dict("records"):
            handle.write(json.dumps(with_passing_kkt(record)) + "\n")
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"lp={run_dir}"])

    make_figures.main()

    for name in ("lp_1e-4_profile.png", "lp_1e-4_geomean.png", "lp_1e-4_profile_largest.png",
                 "geomean_summary.csv"):
        assert (out_dir / name).exists(), name
    summary = pd.read_csv(out_dir / "geomean_summary.csv")
    assert set(summary["subset"]) == {"all", "largest"}


def test_make_campaign_writes_configs_the_harness_can_load(make_campaign, tmp_path, monkeypatch):
    out_dir = tmp_path / "campaign"
    monkeypatch.setattr(sys, "argv", ["make_campaign.py", str(out_dir),
                                      "--families", "qp,lp,sdp,lpbig", "--tols", "1e-4"])

    make_campaign.main()

    shards = json.loads((out_dir / "campaign.json").read_text())
    assert shards
    for shard in shards:
        config = load_run_config(shard["config"])
        assert [solver.id for solver in config.solvers] == [shard["solver_id"]]
        assert config.parallelism == 1


def test_bench_modal_compiles():
    path = TOOLS / "bench_modal.py"
    compile(path.read_text(), str(path), "exec")


def _load_bench_modal(monkeypatch, **environ):
    """bench_modal with a stand-in for the ``modal`` package (images,
    volumes and decorators become mocks; plain functions stay real), loaded
    with only the image variables in ``environ`` set."""
    from unittest import mock

    for name in ("SCS_PYTHON_REF", "SCS_BUILD_THREADS", "BENCH_MODAL_PINS", "QTQP_REPO", "CPO3_REPO", "CPO3_REF"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setitem(sys.modules, "modal", mock.MagicMock(name="modal"))
    module = _load_tool("bench_modal")
    # The host record runs nvidia-smi, dpkg-query and git; here they would go
    # through the tests' fake Popen.
    module._command_output = lambda args: ""
    return module


@pytest.fixture
def bench_modal(monkeypatch):
    return _load_bench_modal(monkeypatch)


def _dockerignored(path: str, patterns: list[str]) -> bool:
    # Modal's ignore patterns follow .dockerignore: a pattern matches a path
    # or any of its parent directories; ``**`` matches any number of parts.
    from fnmatch import fnmatchcase

    parts = path.split("/")
    for pattern in patterns:
        pattern_parts = pattern.split("/")
        if pattern_parts[0] == "**":
            tail = pattern_parts[1:]
            windows = [parts[i:i + len(tail)] for i in range(len(parts) - len(tail) + 1)]
            if any(all(fnmatchcase(p, q) for p, q in zip(w, tail)) for w in windows):
                return True
            continue
        head = parts[:len(pattern_parts)]
        if len(head) == len(pattern_parts) and all(fnmatchcase(p, q) for p, q in zip(head, pattern_parts)):
            return True
    return False


def test_bench_modal_images_carry_the_reader_code_but_not_the_data(bench_modal):
    # The readers (problem_classes/*.py) must come from the checkout baked
    # into the image, not from whatever copy sits on the data volume.
    repo = TOOLS.parent
    for module in sorted((repo / "problem_classes").glob("*.py")):
        assert not _dockerignored(f"problem_classes/{module.name}", bench_modal.REPO_IGNORE), module.name
    folders = [path for path in (repo / "problem_classes").iterdir() if path.is_dir() and path.name != "__pycache__"]
    assert folders
    for folder in folders:
        for path in [folder, *sorted(folder.rglob("*"))[:5]]:
            relative = path.relative_to(repo).as_posix()
            assert _dockerignored(relative, bench_modal.REPO_IGNORE), relative


def test_bench_modal_runs_from_the_image_checkout_with_data_from_the_volume(bench_modal, tmp_path, monkeypatch):
    calls = []

    class FakeProcess:
        returncode = 0

        def __init__(self, cmd, **kwargs):
            calls.append((cmd, kwargs))
            self.waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise bench_modal.subprocess.TimeoutExpired("bench", timeout)
            return 0

        def poll(self):
            self.waits += 1
            return None if self.waits == 1 else 0

    monkeypatch.setattr(bench_modal.subprocess, "Popen", FakeProcess)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(bench_modal, "Path", lambda p: tmp_path / str(p).lstrip("/"))
    commits = []
    monkeypatch.setattr(bench_modal.results_vol, "commit", lambda: commits.append(1))
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    result = bench_modal._run("camp", "lp_netlib_scs_cpu_1e-4", "run: {}\n")

    (cmd, kwargs), = calls
    options = dict(zip(cmd, cmd[1:]))
    assert options.get("--repo-root") == "/root/repo"
    assert options.get("--data-root") == "/data/problem_classes"
    assert kwargs["cwd"] == "/root/repo"
    assert "/data" not in kwargs["env"].get("PYTHONPATH", "").split(os.pathsep)
    # One commit while the shard ran, one at the end, and no fixed sleep.
    assert len(commits) == 2
    assert sleeps == []
    assert result["exit"] == 0


@pytest.mark.parametrize("exported_omp", [None, ""], ids=["unset", "empty"])
def test_bench_modal_thread_settings_reach_the_workers_unchanged(bench_modal, tmp_path, monkeypatch, exported_omp):
    """bench_modal sets the OpenMP, MKL, OpenBLAS and Rayon thread counts for
    the shard's `bench run` to the container's reserved cores; the runner then
    leaves the BLAS / OpenMP variables alone, so a worker sees exactly what
    bench_modal set (no OpenBLAS cap of 1 next to OpenMP's 4)."""
    from solver_benchmarks.core import runner

    thread_vars = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    for name in thread_vars:
        monkeypatch.delenv(name, raising=False)
    if exported_omp is not None:
        monkeypatch.setenv("OMP_NUM_THREADS", exported_omp)
    calls = []

    class FakeProcess:
        returncode = 0

        def __init__(self, cmd, **kwargs):
            calls.append(kwargs)

        def wait(self, timeout=None):
            return 0

    real_popen = bench_modal.subprocess.Popen
    monkeypatch.setattr(bench_modal.subprocess, "Popen", FakeProcess)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(bench_modal, "Path", lambda p: tmp_path / str(p).lstrip("/"))
    monkeypatch.setattr(bench_modal.results_vol, "commit", lambda: None)
    bench_modal._run("camp", "shard", "run: {}\n")
    # The same subprocess module starts the worker below.
    monkeypatch.setattr(bench_modal.subprocess, "Popen", real_popen)
    (kwargs,) = calls
    shard_env = kwargs["env"]
    assert {name: shard_env[name] for name in bench_modal.THREAD_VARS} == dict.fromkeys(bench_modal.THREAD_VARS, "4")

    # The shard's runner, with that environment, starts a worker.
    for name, value in shard_env.items():
        monkeypatch.setenv(name, value)
    script = tmp_path / "show_threads.py"
    script.write_text(
        "import json, os\n"
        f"print(json.dumps({{name: os.environ.get(name) for name in {thread_vars!r}}}))\n"
    )
    result = runner._run_subprocess(
        [sys.executable, str(script)],
        cwd=tmp_path,
        timeout=60.0,
        stdout_path=tmp_path / "stdout.log",
        stderr_path=tmp_path / "stderr.log",
        stream_output=False,
        env=runner.worker_thread_environ({"threads": 2}),
    )
    assert result.returncode == 0
    seen = json.loads((tmp_path / "stdout.log").read_text())
    assert seen == {name: shard_env.get(name) for name in thread_vars}
    assert seen["OMP_NUM_THREADS"] == "4" and seen["OPENBLAS_NUM_THREADS"] == "4"


def test_bench_modal_installs_the_highspy_the_pdlp_extra_allows(bench_modal):
    import tomllib

    extras = tomllib.loads((TOOLS.parent / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    (pdlp_highspy,) = [req for req in extras["pdlp"] if req.startswith("highspy")]
    assert bench_modal.HIGHSPY == pdlp_highspy
    source = (TOOLS / "bench_modal.py").read_text()
    assert source.count('"highspy') == 1, "every image should use HIGHSPY"


def _fake_shard_process(bench_modal, tmp_path, monkeypatch) -> list[dict]:
    """Run _run against tmp_path with a shard process that exits at once; returns its Popen kwargs."""
    calls = []

    class FakeProcess:
        returncode = 0

        def __init__(self, cmd, **kwargs):
            calls.append(kwargs)

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(bench_modal.subprocess, "Popen", FakeProcess)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(bench_modal, "Path", lambda p: tmp_path / str(p).lstrip("/"))
    monkeypatch.setattr(bench_modal.results_vol, "commit", lambda: None)
    return calls


@pytest.mark.parametrize(("kind", "threads", "expected"), [("cpu", 0, "4"), ("gpu", 0, "8"), ("gpu", 4, "4")])
def test_bench_modal_threads_are_the_flag_or_the_reserved_cores(bench_modal, tmp_path, monkeypatch, kind,
                                                                threads, expected):
    calls = _fake_shard_process(bench_modal, tmp_path, monkeypatch)
    controls = json.dumps({"threads": threads, "require_cpu": "", "require_gpu": ""})

    result = bench_modal._run_kind(kind, "camp", "shard", "run: {}\n", controls)

    assert result["exit"] == 0
    (kwargs,) = calls
    assert {name: kwargs["env"][name] for name in bench_modal.THREAD_VARS} == dict.fromkeys(
        bench_modal.THREAD_VARS, expected)
    # host.txt: one block per container, appended, in the lines the campaign checks read.
    host = (tmp_path / "results" / "camp" / "shard" / "host.txt").read_text().splitlines()
    assert host[0].startswith("=== container start ") and " rows_before=0 host=" in host[0]
    assert f"threads {expected}" in host
    assert any(line.startswith("scs-python ") and " scs_source " in line for line in host)
    assert host[-1].startswith("=== container end ") and host[-1].endswith("exit=0 rows_after=0")


def _shard_child(bench_modal, tmp_path, monkeypatch, run):
    """Run _run against tmp_path; its `bench run` is ``run(run_dir)``, called when it is started."""
    _fake_shard_process(bench_modal, tmp_path, monkeypatch)
    popen = bench_modal.subprocess.Popen

    def start(cmd, **kwargs):
        run(Path(cmd[cmd.index("--run-dir") + 1]))
        return popen(cmd, **kwargs)

    monkeypatch.setattr(bench_modal.subprocess, "Popen", start)


class _FakeVolume:
    """A Modal volume mounted at ``view`` in one container, which sees it as it was when the container
    started until it reloads; a commit writes the container's files over the volume's."""

    def __init__(self, path: Path, view: Path):
        self.path, self.view = path, view
        self.reload()

    def reload(self):
        shutil.copytree(self.path, self.view, dirs_exist_ok=True)

    def commit(self):
        shutil.copytree(self.view, self.path, dirs_exist_ok=True)


def test_bench_modal_a_reused_container_resumes_what_a_lost_one_committed(bench_modal, tmp_path, monkeypatch):
    solved = []

    def bench_run(run_dir):
        # Like `bench run`: solve the problems without a row, and append their rows.
        results = run_dir / "results.jsonl"
        rows = results.read_text().splitlines() if results.exists() else []
        have = {json.loads(row)["problem"] for row in rows}
        new = [json.dumps({"problem": p}) for p in ("a", "b", "c", "d") if p not in have]
        solved.extend(new)
        results.write_text("".join(f"{row}\n" for row in rows + new))

    _shard_child(bench_modal, tmp_path, monkeypatch, bench_run)
    volume = tmp_path / "volume"
    volume.mkdir()
    monkeypatch.setattr(bench_modal, "results_vol", _FakeVolume(volume, tmp_path / "results"))
    # While this container was busy with another shard, one that took this shard committed three rows and was lost.
    shard = volume / "camp" / "shard"
    shard.mkdir(parents=True)
    (shard / "results.jsonl").write_text("".join(f'{{"problem": "{p}"}}\n' for p in "abc"))
    (shard / "host.txt").write_text(_started("12:00:00"))

    result = bench_modal._run("camp", "shard", "run: {}\n")

    assert solved == ['{"problem": "d"}'] and result["rows"] == 4
    assert len((shard / "results.jsonl").read_text().splitlines()) == 4
    assert (shard / "host.txt").read_text().count("=== container start ") == 2


def test_bench_modal_a_failed_reload_fails_the_shard_before_anything_runs(bench_modal, tmp_path, monkeypatch):
    calls = _fake_shard_process(bench_modal, tmp_path, monkeypatch)

    def reload():
        raise RuntimeError("volume busy")

    monkeypatch.setattr(bench_modal.results_vol, "reload", reload)
    with pytest.raises(RuntimeError, match="volume busy"):
        bench_modal._run("camp", "shard", "run: {}\n")
    assert calls == []


def test_bench_modal_a_shard_that_raises_returns_its_error(bench_modal, tmp_path, monkeypatch):
    """Raised, this one would read as the client's own error and be polled for ten more minutes."""
    _fake_shard_process(bench_modal, tmp_path, monkeypatch)

    def reload():
        raise RuntimeError("Deadline exceeded")

    monkeypatch.setattr(bench_modal.results_vol, "reload", reload)
    result = bench_modal._run_kind("cpu", "camp", "shard", "run: {}\n", "")
    assert result["name"] == "shard" and result["exit"] == -1 and "Deadline exceeded" in result["error"]


def test_bench_modal_a_failed_periodic_commit_is_tried_again(bench_modal, tmp_path, monkeypatch, capsys):
    _fake_shard_process(bench_modal, tmp_path, monkeypatch)
    waits = iter([None, None, 0])  # two commits are due before the shard ends

    def wait(self, timeout=None):
        if next(waits) is None:
            raise bench_modal.subprocess.TimeoutExpired("bench", timeout)
        return 0

    monkeypatch.setattr(bench_modal.subprocess.Popen, "wait", wait)
    commits = []

    def commit():
        commits.append(1)
        if len(commits) in failing:
            raise RuntimeError("commit refused")

    monkeypatch.setattr(bench_modal.results_vol, "commit", commit)
    failing = {1}
    assert bench_modal._run("camp", "shard", "run: {}\n")["exit"] == 0
    assert len(commits) == 3
    assert "volume commit failed" in capsys.readouterr().out

    # The last commit is what makes the results the volume's: without it the shard is not done.
    waits, commits[:], failing = iter([0]), [], {1}
    with pytest.raises(RuntimeError, match="commit refused"):
        bench_modal._run("camp", "shard", "run: {}\n")


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals")
@pytest.mark.parametrize("ignores_sigterm", [False, True])
def test_bench_modal_a_cancelled_shard_does_not_leave_its_run_solving(bench_modal, tmp_path, monkeypatch,
                                                                      ignores_sigterm):
    import signal

    class InputCancellation(BaseException):
        """What Modal raises in a container when its call is cancelled; the container takes other shards after."""

    children = []

    class Child(subprocess.Popen):
        def __init__(self, cmd, **kwargs):
            # An ignored signal stays ignored in the child, which is so from its first instruction.
            previous = signal.signal(signal.SIGTERM, signal.SIG_IGN) if ignores_sigterm else None
            try:
                super().__init__([sys.executable, "-c", "import time; time.sleep(600)"], **{**kwargs, "cwd": tmp_path})
            finally:
                if ignores_sigterm:
                    signal.signal(signal.SIGTERM, previous)
            children.append(self)
            self.cancelled = False

        def wait(self, timeout=None):
            if not self.cancelled:
                self.cancelled = True
                raise InputCancellation
            return super().wait(timeout)

    _fake_shard_process(bench_modal, tmp_path, monkeypatch)
    monkeypatch.setattr(bench_modal.subprocess, "Popen", Child)
    if ignores_sigterm:
        monkeypatch.setattr(bench_modal, "CHILD_SHUTDOWN_SECONDS", 0.2)
    try:
        with pytest.raises(InputCancellation):
            bench_modal._run("camp", "shard", "run: {}\n")
        (child,) = children
        assert child.poll() == -(signal.SIGKILL if ignores_sigterm else signal.SIGTERM)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()


@pytest.mark.parametrize("skip_reason, exit_status", [("solver_unavailable", 69), (None, 0)])
def test_bench_modal_a_shard_whose_solver_cannot_be_loaded_fails(bench_modal, tmp_path, monkeypatch, skip_reason,
                                                                 exit_status):
    from solver_benchmarks.core.storage import SKIP_SOLVER_UNAVAILABLE

    assert SKIP_SOLVER_UNAVAILABLE == "solver_unavailable"
    # A problem the solver cannot take is skipped too, and is a result like any other.
    metadata = {"skip_reason": skip_reason} if skip_reason else {}
    row = {"problem": "a", "status": status.SKIPPED_UNSUPPORTED, "metadata": metadata,
           "error": "Solver highs is unavailable; skipping dataset"}
    # The line a lost container was writing does not hide the shard's result.
    _shard_child(bench_modal, tmp_path, monkeypatch,
                 lambda run_dir: (run_dir / "results.jsonl").write_text('{"problem": "a", "sta\n' + json.dumps(row) + "\n"))

    result = bench_modal._run("camp", "shard", "run: {}\n")

    assert result["exit"] == exit_status
    if exit_status:
        assert result["error"] == "1 of 1 solves skipped: Solver highs is unavailable; skipping dataset"


def test_bench_modal_records_the_harness_commit(bench_modal, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                              capture_output=True, text=True, check=True).stdout.strip()

    monkeypatch.setattr(bench_modal, "REPO", repo)
    monkeypatch.setattr(bench_modal, "_command_output",
                        lambda args: subprocess.run(args, capture_output=True, text=True, check=False).stdout)
    assert bench_modal._harness_commit() == ""  # not a checkout
    git("init", "-q")
    (repo / "code.py").write_text("1\n")
    git("add", "code.py")
    git("commit", "-q", "-m", "code")
    (repo / "campaign.json").write_text("[]")  # an untracked file, such as a campaign's configs
    commit = git("rev-parse", "HEAD")
    assert bench_modal._harness_commit() == commit
    (repo / "code.py").write_text("2\n")
    assert bench_modal._harness_commit() == f"{commit} (modified)"

    monkeypatch.setattr(bench_modal, "_command_output", lambda args: "")
    (shard,) = bench_modal._prepare_shards([{"name": "s", "gpu": False}], harness=commit)
    _fake_shard_process(bench_modal, tmp_path, monkeypatch)
    bench_modal._run_kind("cpu", "camp", "shard", "run: {}\n", json.dumps(shard["controls"]))
    host = (tmp_path / "results" / "camp" / "shard" / "host.txt").read_text().splitlines()
    assert f"harness {commit}" in host


def test_bench_modal_wrong_host_does_nothing_and_stops_taking_inputs(bench_modal, monkeypatch):
    from unittest import mock

    def no_process(*args, **kwargs):
        raise AssertionError("a wrong-host container must not start the shard")

    monkeypatch.setattr(bench_modal.subprocess, "Popen", no_process)
    monkeypatch.setitem(sys.modules, "modal.experimental", mock.MagicMock())
    monkeypatch.setattr(bench_modal, "_cpu_family_model", lambda: "25/17")
    monkeypatch.setattr(bench_modal, "_gpu_name", lambda: "NVIDIA A100 80GB PCIe")
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")

    result = bench_modal._run("camp", "shard", "run: {}\n", require_cpu="25/1")

    assert result == {"name": "shard", "exit": 75, "rows": 0, "seconds": 0.0, "wrong_host": "25/17", "task": "ta-1"}
    sys.modules["modal"].experimental.stop_fetching_inputs.assert_called_once()
    assert bench_modal._host_ok("", "") == (True, "25/17")
    assert bench_modal._host_ok("25/17", "") == (True, "25/17")
    assert bench_modal._host_ok("", "NVIDIA A100 80GB PCIe|25/17") == (True, "NVIDIA A100 80GB PCIe|25/17")
    assert bench_modal._host_ok("", "NVIDIA A100 80GB PCIe")[0]
    assert not bench_modal._host_ok("", "NVIDIA A100-SXM4-80GB|25/17")[0]
    assert not bench_modal._host_ok("", "NVIDIA A100 80GB PCIe|25/1")[0]


def test_bench_modal_caps_stay_within_the_approved_ceilings(bench_modal):
    caps = bench_modal.HARD_CAPS
    assert caps["cpu"] <= 32 and caps["cpu_big"] <= 16
    assert bench_modal.GPU_LIMIT <= 10 and all(caps[k] <= bench_modal.GPU_LIMIT for k in bench_modal.GPU_KINDS)
    assert set(caps) == set(bench_modal.MAX_IN_FLIGHT) == set(bench_modal.CPUS) == set(bench_modal.RATES_PER_HOUR)
    assert bench_modal.CPU_KINDS | bench_modal.GPU_KINDS == set(caps)
    assert all(bench_modal.MAX_IN_FLIGHT[k] <= caps[k] for k in caps)
    # Each shard function's max_containers is its kind's ceiling.
    limits = sorted(c.kwargs["max_containers"] for c in bench_modal.app.function.call_args_list
                    if "max_containers" in c.kwargs)
    assert limits == sorted(caps.values())

    assert bench_modal._parse_max_in_flight("") == bench_modal.MAX_IN_FLIGHT
    raised = bench_modal._parse_max_in_flight(" cpu=32, cpu_big=16,gpu=9 ")
    assert raised == {**bench_modal.MAX_IN_FLIGHT, "cpu": 32, "cpu_big": 16, "gpu": 9}
    for bad in ("cpu=33", "cpu_big=17", "gpu=11", "gpu=0", "tpu=1", "cpu", "cpu=x"):
        with pytest.raises(SystemExit):
            bench_modal._parse_max_in_flight(bad)


def test_bench_modal_shards_get_their_kind_and_run_controls(bench_modal):
    def shards():
        return [
            {"name": "lp_scs_cpu", "gpu": False},
            {"name": "lp_scs_gpu", "gpu": True},
            {"name": "lp_pdlp", "gpu": False, "runner": "pdlp"},
            {"name": "lp_cuopt", "gpu": True, "runner": "cuopt", "require_gpu": ""},
            {"name": "sdp_big", "gpu": False, "require_cpu": "25/17"},
        ]

    out = {s["name"]: s for s in bench_modal._prepare_shards(
        shards(), big="sdp_big", threads=4, require_cpu="25/1", require_gpu="NVIDIA A100-SXM4-80GB|25/1")}

    assert {n: s["kind"] for n, s in out.items()} == {
        "lp_scs_cpu": "cpu", "lp_scs_gpu": "gpu", "lp_pdlp": "pdlp", "lp_cuopt": "cuopt", "sdp_big": "cpu_big"}
    controls = {n: (s["controls"]["require_cpu"], s["controls"]["require_gpu"]) for n, s in out.items()}
    assert controls == {
        "lp_scs_cpu": ("25/1", ""),
        "lp_scs_gpu": ("", "NVIDIA A100-SXM4-80GB|25/1"),
        "lp_pdlp": ("25/1", ""),
        "lp_cuopt": ("", ""),  # the shard's own (empty) requirement wins
        "sdp_big": ("25/17", ""),
    }
    assert {s["controls"]["threads"] for s in out.values()} == {4}
    with pytest.raises(SystemExit):
        bench_modal._prepare_shards([{"name": "s", "gpu": False, "require_gpu": "NVIDIA A100-SXM4-80GB"}])
    with pytest.raises(SystemExit):
        bench_modal._prepare_shards(shards(), threads=-1)
    with pytest.raises(SystemExit):
        bench_modal._prepare_shards([{"name": "s", "gpu": False, "runner": "tpu"}])
    pinned = [{"name": "s", "gpu": False, "scs_python_ref": "13a25e84"}]
    with pytest.raises(SystemExit):
        bench_modal._prepare_shards(pinned)
    with pytest.raises(SystemExit):
        bench_modal._prepare_shards(pinned, scs_python_ref="91df3fcd59757ba65e416cdf820880b4026415d7")
    assert bench_modal._prepare_shards(pinned, scs_python_ref="13a25e84830de2549792df16161532624f576920")
    for want, images, other in ((True, "1", "serial_psd"), ("serial_psd", "serial_psd", "1"), (False, "", "1"),
                                ("0", "", "serial_psd")):
        spec = [{"name": "s", "gpu": False, "scs_build_threads": want}]
        assert bench_modal._prepare_shards(spec, scs_build_threads=images)
        with pytest.raises(SystemExit, match="SCS_BUILD_THREADS"):
            bench_modal._prepare_shards(spec, scs_build_threads=other)
    assert bench_modal._prepare_shards([{"name": "s", "gpu": False}], scs_build_threads="1")


class _FakeCall:
    def __init__(self, results, active, peak):
        self.results, self.active, self.peak = results, active, peak
        self.polls = 0

    def get(self, timeout=None):
        self.polls += 1
        if self.polls == 1:
            raise TimeoutError
        self.active.discard(self)
        return self.results.pop(0)

    def cancel(self):
        self.active.discard(self)


class _FakeRunner:
    """A runner kind whose calls finish on their second poll with the next scripted result for the shard."""

    def __init__(self, scripts, active, peak):
        self.scripts, self.active, self.peak = scripts, active, peak
        self.spawned = []

    def spawn(self, campaign, name, config_yaml, controls):
        self.spawned.append((campaign, name, json.loads(controls)))
        script = self.scripts.get(name) or [{"name": name, "exit": 0, "rows": 1}]
        call = _FakeCall([script.pop(0) if len(script) > 1 else script[0]], self.active, self.peak)
        self.active.add(call)
        self.peak[0] = max(self.peak[0], len(self.active))
        return call


def _orchestrate(bench_modal, tmp_path, monkeypatch, shards, scripts, *, clock=None, **kwargs):
    if clock is None:
        monkeypatch.setattr(bench_modal.time, "sleep", lambda seconds: None)
    else:
        monkeypatch.setattr(bench_modal, "time", clock)
    for shard in shards:
        shard.setdefault("config", str(tmp_path / f"{shard['name']}.yaml"))
        Path(shard["config"]).write_text("run: {}\n")
    active, peak = set(), [0]
    runners = {kind: _FakeRunner(scripts, active, peak) for kind in bench_modal.CPUS}
    kwargs = {"campaign": "camp", "budget_usd": 1e6, "caps": bench_modal.MAX_IN_FLIGHT, **kwargs}
    summary = bench_modal._orchestrate(shards, runners, **kwargs)
    return summary, runners, peak[0]


def test_bench_modal_wrong_host_shards_are_queued_again_per_distinct_container(bench_modal, tmp_path, monkeypatch):
    def wrong(name, task):
        return {"name": name, "exit": 75, "rows": 0, "wrong_host": "25/17", "task": task}

    scripts = {
        # one container rejects the shard twice (one try), a second once, then a Milan host runs it
        "a": [wrong("a", "t1"), wrong("a", "t1"), wrong("a", "t2"), {"name": "a", "exit": 0, "rows": 3}],
        "b": [wrong("b", f"u{i}") for i in range(10)],
    }
    shards = bench_modal._prepare_shards([{"name": "a", "gpu": False}, {"name": "b", "gpu": False, "campaign": "other"}],
                                         require_cpu="25/1")

    summary, runners, _ = _orchestrate(bench_modal, tmp_path, monkeypatch, shards, scripts, max_host_tries=3)

    assert summary == {"done": 1, "failed": 1, "pending": 0, "cancelled": 0, "spent": pytest.approx(summary["spent"])}
    spawned = runners["cpu"].spawned
    assert [n for _, n, _ in spawned].count("a") == 4
    assert [n for _, n, _ in spawned].count("b") == 3  # gives up after three distinct containers
    assert {c for c, n, _ in spawned if n == "b"} == {"other"}  # a shard's own campaign
    assert all(controls["require_cpu"] == "25/1" for _, _, controls in spawned)


def test_bench_modal_same_named_shards_of_two_campaigns_have_their_own_tries(bench_modal, tmp_path, monkeypatch,
                                                                              capsys):
    shards = bench_modal._prepare_shards([{"name": "lp_x", "gpu": False, "campaign": c} for c in ("c1", "c2")],
                                         require_cpu="25/1")
    # In turn: each shard is refused twice, then accepted.
    wrong = [{"name": "lp_x", "exit": 75, "rows": 0, "wrong_host": "25/17", "task": f"t{i}"} for i in range(4)]
    scripts = {"lp_x": [*wrong, {"name": "lp_x", "exit": 0, "rows": 3}]}

    summary, _, _ = _orchestrate(bench_modal, tmp_path, monkeypatch, shards, scripts, max_host_tries=3)

    assert summary["done"] == 2 and summary["failed"] == 0
    out = capsys.readouterr().out
    assert "c1/lp_x: host 25/17" in out and "\nc2/lp_x " in out


def test_bench_modal_a_container_that_keeps_taking_the_shard_cannot_loop(bench_modal, tmp_path, monkeypatch):
    # The same container rejecting the requeued shard over and over adds no try;
    # the shard still ends after WRONG_HOST_RESULTS_PER_TRY * max_host_tries results.
    wrong = {"name": "a", "exit": 75, "rows": 0, "wrong_host": "25/17", "task": "stuck"}
    shards = bench_modal._prepare_shards([{"name": "a", "gpu": False}], require_cpu="25/1")

    summary, runners, _ = _orchestrate(bench_modal, tmp_path, monkeypatch, shards, {"a": [wrong] * 1000},
                                       max_host_tries=2)

    assert summary["failed"] == 1 and summary["done"] == 0
    assert len(runners["cpu"].spawned) == bench_modal.WRONG_HOST_RESULTS_PER_TRY * 2


def _started(time_of_day: str, rows: int = 0) -> str:
    """A host.txt block as _run starts it, on 2026-12-11."""
    return (f"=== container start 2026-12-11T{time_of_day}Z task=ta-{time_of_day} rows_before={rows} host=25/1\n"
            "threads 4\npkg scs 3.3.2\n")


def _ended(rows: int) -> str:
    return f"=== container end 2026-12-11T23:00:00Z exit=0 rows_after={rows}\n"


def test_bench_modal_counts_the_containers_a_shard_lost_in_a_row(bench_modal):
    count = bench_modal._lost_containers
    three = _started("12:00:00") + _started("12:10:00") + _started("12:20:00")

    assert count("", 0) == 0
    assert count(three, 0) == 3
    # A block with an end line (a run that finished, in an earlier launch) ends the count.
    assert count(_started("10:00:00") + _ended(0) + _started("12:10:00") + _started("12:20:00"), 0) == 2
    # A container that added rows before it was lost made progress: count from the next one.
    progress = _started("12:00:00", 0) + _started("12:10:00", 2) + _started("12:20:00", 2)
    assert count(progress, 2) == 2
    assert count(progress, 3) == 0  # the newest added a row before it was lost
    # Only the containers of this launch count.
    assert count(three, 0, since="2026-12-11T12:05:00Z") == 2
    assert count(three, 0, since="2026-12-11T12:20:00Z") == 1
    assert count(three, 0, since="2026-12-12T00:00:00Z") == 0


def test_bench_modal_a_shard_whose_containers_keep_getting_lost_ends_without_running(bench_modal, tmp_path,
                                                                                     monkeypatch):
    import calendar

    calls = _fake_shard_process(bench_modal, tmp_path, monkeypatch)
    run_dir = tmp_path / "results" / "camp" / "shard"
    run_dir.mkdir(parents=True)
    lost = _started("12:00:00") + _started("12:10:00") + _started("12:20:00")
    (run_dir / "host.txt").write_text(lost)

    result = bench_modal._run("camp", "shard", "run: {}\n", max_lost_containers=3)

    assert result == {"name": "shard", "exit": 137, "rows": 0, "seconds": 0.0,
                      "error": "3 containers lost in a row without a new row (out of memory or preempted)"}
    assert calls == []
    assert (run_dir / "host.txt").read_text() == lost  # no block for a container that runs nothing

    # Under the limit, or after losses in an earlier launch, the shard runs.
    next_day = calendar.timegm((2026, 12, 12, 0, 0, 0))
    for kwargs in ({"max_lost_containers": 4}, {"max_lost_containers": 3, "since": next_day}):
        (run_dir / "host.txt").write_text(lost)
        assert bench_modal._run("camp", "shard", "run: {}\n", **kwargs)["exit"] == 0
    assert len(calls) == 2


def test_bench_modal_a_wrong_host_requeue_keeps_the_lost_container_count(bench_modal, tmp_path, monkeypatch,
                                                                          capsys):
    # Seen on a cpo3 run: a one-problem shard ran out of memory on every Milan (25/1) container.
    # Modal runs a lost container's input again, up to a limit of its own, but each time the retry
    # landed on another host the shard was queued again as a new input, whose count starts at zero,
    # and the shard looped for hours. host.txt carries the count from one input to the next.
    from unittest import mock

    class ContainerLost(BaseException):
        """The container is gone, so nothing in it may catch this."""

    def out_of_memory(*args, **kwargs):
        raise ContainerLost  # the container dies with its host.txt block open

    monkeypatch.setattr(bench_modal.subprocess, "Popen", out_of_memory)
    monkeypatch.setitem(sys.modules, "modal.experimental", mock.MagicMock())
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(bench_modal.results_vol, "commit", lambda: None)
    monkeypatch.setattr(bench_modal.time, "sleep", lambda seconds: None)
    containers = iter(range(100))

    def container(host, kind, args):
        # Inside a container, / (the results volume, /tmp) is tmp_path.
        with monkeypatch.context() as inside:
            inside.setattr(bench_modal, "Path", lambda p: tmp_path / str(p).lstrip("/"))
            inside.setattr(bench_modal, "_cpu_family_model", lambda: host)
            inside.setenv("MODAL_TASK_ID", f"ta-{next(containers)}")
            return bench_modal._run_kind(kind, *args)

    class Call:
        """One Modal input: its container on a Milan host is lost, and Modal's retry lands on another host."""

        def __init__(self, kind, args):
            self.kind, self.args = kind, args

        def get(self, timeout=None):
            try:
                return container("25/1", self.kind, self.args)
            except ContainerLost:
                return container("25/17", self.kind, self.args)

        def cancel(self):
            pass

    class Runner:
        def __init__(self, kind):
            self.kind, self.spawned = kind, 0

        def spawn(self, *args):
            self.spawned += 1
            return Call(self.kind, args)

    (tmp_path / "solo.yaml").write_text("run: {}\n")
    shards = bench_modal._prepare_shards([{"name": "solo", "gpu": False, "runner": "cpo3_cpu",
                                           "config": str(tmp_path / "solo.yaml")}], require_cpu="25/1")
    runners = {kind: Runner(kind) for kind in bench_modal.CPUS}

    summary = bench_modal._orchestrate(shards, runners, campaign="camp", budget_usd=1e6,
                                       caps=bench_modal.MAX_IN_FLIGHT, max_lost_containers=3)

    assert summary["failed"] == 1 and summary["done"] == 0
    # Three inputs each lost a Milan container and were queued again from another host; the
    # fourth found three lost containers and ended the shard, long before max_host_tries.
    assert runners["cpo3_cpu"].spawned == 4 < bench_modal.MAX_HOST_TRIES
    host_txt = (tmp_path / "results" / "camp" / "solo" / "host.txt").read_text()
    assert host_txt.count("=== container start ") == 3 and "=== container end" not in host_txt
    out = capsys.readouterr().out
    assert "queued again (try 3)" in out and "queued again (try 4)" not in out
    assert "EXIT 137 3 containers lost in a row without a new row (out of memory or preempted)" in out


def test_bench_modal_max_lost_containers_reaches_the_run(bench_modal, tmp_path, monkeypatch):
    main = bench_modal.app.local_entrypoint.return_value.call_args.args[0]
    spec = tmp_path / "campaign.json"
    spec.write_text(json.dumps([{"name": "s", "gpu": False, "config": str(tmp_path / "s.yaml")}]))
    seen = {}

    def orchestrate(shards, runners, **kwargs):
        seen.update(kwargs)
        return {"done": 1, "failed": 0, "pending": 0, "cancelled": 0, "spent": 0.0}

    monkeypatch.setattr(bench_modal, "_orchestrate", orchestrate)

    main(campaign="camp", spec=str(spec))
    assert seen["max_lost_containers"] == bench_modal.MAX_LOST_CONTAINERS
    main(campaign="camp", spec=str(spec), max_lost_containers=5)
    assert seen["max_lost_containers"] == 5
    with pytest.raises(SystemExit, match="--max-lost-containers"):
        main(campaign="camp", spec=str(spec), max_lost_containers=0)


@pytest.mark.parametrize("shard, require_cpu, require_gpu", [
    ({"name": "s", "gpu": False}, "zen3", ""),
    ({"name": "s", "gpu": False, "require_cpu": "25-1"}, "", ""),
    ({"name": "s", "gpu": True}, "", "NVIDIA A100-SXM4-80GB|milan"),
    ({"name": "s", "gpu": True}, "", "|25/1"),
    ({"name": "s", "gpu": True, "require_cpu": "25/1"}, "", "NVIDIA A100-SXM4-80GB"),
])
def test_bench_modal_refuses_malformed_host_requirements(bench_modal, shard, require_cpu, require_gpu):
    with pytest.raises(SystemExit):
        bench_modal._prepare_shards([shard], require_cpu=require_cpu, require_gpu=require_gpu)


def test_bench_modal_gpu_kinds_together_stay_within_the_gpu_limit(bench_modal, tmp_path, monkeypatch):
    shards = bench_modal._prepare_shards(
        [{"name": f"g{i}", "gpu": True} for i in range(8)]
        + [{"name": f"c{i}", "gpu": True, "runner": "cuopt"} for i in range(8)])
    caps = bench_modal._parse_max_in_flight("gpu=10,cuopt=10")

    summary, _, peak = _orchestrate(bench_modal, tmp_path, monkeypatch, shards, {}, caps=caps)

    assert summary["done"] == 16 and summary["failed"] == 0
    assert peak == bench_modal.GPU_LIMIT


class _FakeClock:
    """bench_modal's ``time``: each poll interval (``sleep``) moves the clock an hour (or ``hours``) on."""

    def __init__(self, hours=1.0):
        self.now, self.hours = 0.0, hours

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += 3600.0 * self.hours

    def strftime(self, fmt):
        return "00:00"


def test_bench_modal_shards_cancelled_at_the_budget_are_counted_and_billed(bench_modal, tmp_path, monkeypatch, capsys):
    # Seen in a real campaign launch: the budget guard cancelled 3 running shards and the run still ended
    # "finished: done=48 failed=0 pending=0" with exit status 0, the cancelled shards counted nowhere.
    clock = _FakeClock()
    monkeypatch.setattr(bench_modal, "time", clock)
    shards = bench_modal._prepare_shards([{"name": n, "gpu": False} for n in ("a", "b")])
    for shard in shards:
        shard["config"] = str(tmp_path / f"{shard['name']}.yaml")
        Path(shard["config"]).write_text("run: {}\n")
    active, peak = set(), [0]
    runners = {kind: _FakeRunner({}, active, peak) for kind in bench_modal.CPUS}
    rate = bench_modal.RATES_PER_HOUR["cpu"]

    def still_running(self, timeout=None):
        raise TimeoutError

    monkeypatch.setattr(_FakeCall, "get", still_running)

    # Both shards start (the budget affords an hour of each), and neither has finished two hours
    # later, when the projected spend (four container-hours) is over the budget.
    summary = bench_modal._orchestrate(shards, runners, campaign="camp", budget_usd=2.5 * rate,
                                       caps=bench_modal.MAX_IN_FLIGHT)

    assert summary == {"done": 0, "failed": 0, "pending": 0, "cancelled": 2, "spent": pytest.approx(4 * rate)}
    assert not active  # both calls were cancelled
    assert f"finished: done=0 failed=0 pending=0 cancelled=2 spent~${4 * rate:.2f}" in capsys.readouterr().out
    assert bench_modal._exit_status(summary) == 1


def test_bench_modal_a_small_budget_starts_only_the_shards_it_can_finish(bench_modal, tmp_path, monkeypatch):
    # 16 half-hour shards and money for four and a half shard-hours. Tested one by one against the
    # money spent so far, all 16 would start at once and all be cancelled 17 minutes later.
    rate = bench_modal.RATES_PER_HOUR["cpu"]
    shards = bench_modal._prepare_shards([{"name": f"s{i}", "gpu": False} for i in range(16)])

    summary, _, _ = _orchestrate(bench_modal, tmp_path, monkeypatch, shards, {}, clock=_FakeClock(hours=0.5),
                                 budget_usd=4.5 * rate)

    # Four at a time at most: 4, 2, 1 and 1, each batch once the last one's unused half hours are free again.
    assert summary == {"done": 8, "failed": 0, "pending": 8, "cancelled": 0, "spent": pytest.approx(4 * rate)}


@pytest.mark.parametrize("scripts, budget, want", [
    ({}, 1e6, {"done": 2, "failed": 0, "pending": 0, "cancelled": 0}),
    ({"b": [{"name": "b", "exit": 1, "rows": 0}]}, 1e6, {"done": 1, "failed": 1, "pending": 0, "cancelled": 0}),
    ({}, 0.5, {"done": 0, "failed": 0, "pending": 2, "cancelled": 0}),  # no shard fits the budget
])
def test_bench_modal_exit_status_is_zero_only_when_every_shard_finished(bench_modal, tmp_path, monkeypatch,
                                                                         scripts, budget, want):
    shards = bench_modal._prepare_shards([{"name": n, "gpu": False} for n in ("a", "b")])

    summary, _, _ = _orchestrate(bench_modal, tmp_path, monkeypatch, shards, scripts, budget_usd=budget)

    assert {k: summary[k] for k in want} == want
    assert bench_modal._exit_status(summary) == (0 if want["done"] == 2 else 1)


class ServiceError(Exception):
    """As the Modal client's: the call may or may not have reached the server."""


@pytest.mark.parametrize("errors, want", [
    (2, {"done": 3, "pending": 0}),  # a short outage: every shard still runs
    (100, {"done": 1, "pending": 2}),  # a long one: the running shard finishes and the rest are given up
])
def test_bench_modal_a_failure_to_start_a_shard_does_not_end_the_running_ones(bench_modal, tmp_path, monkeypatch,
                                                                              errors, want):
    real_spawn, attempts = _FakeRunner.spawn, []

    def spawn(self, campaign, name, *args):
        attempts.append(name)
        if 1 < len(attempts) <= 1 + errors:
            raise ServiceError("unavailable")
        return real_spawn(self, campaign, name, *args)

    monkeypatch.setattr(_FakeRunner, "spawn", spawn)
    shards = bench_modal._prepare_shards([{"name": n, "gpu": False} for n in "abc"])
    rate = bench_modal.RATES_PER_HOUR["cpu"]

    summary, _, _ = _orchestrate(bench_modal, tmp_path, monkeypatch, shards, {}, clock=_FakeClock(hours=0.5))

    assert {k: summary[k] for k in want} == want and summary["failed"] == summary["cancelled"] == 0
    # A call whose answer was lost may be running unseen: each costs an hour of the budget.
    failed_calls = min(errors, bench_modal.MAX_SPAWN_ERRORS)
    assert len(attempts) == want["done"] + failed_calls
    assert summary["spent"] == pytest.approx((want["done"] * 0.5 + failed_calls) * rate)


def test_bench_modal_gives_up_starting_shards_only_after_errors_in_a_row(bench_modal, tmp_path, monkeypatch):
    real_spawn, attempts = _FakeRunner.spawn, []

    def spawn(self, campaign, name, *args):
        attempts.append(name)
        if len(attempts) % 2:
            raise ServiceError("unavailable")
        return real_spawn(self, campaign, name, *args)

    monkeypatch.setattr(_FakeRunner, "spawn", spawn)
    names = [f"s{i}" for i in range(bench_modal.MAX_SPAWN_ERRORS + 2)]
    shards = bench_modal._prepare_shards([{"name": name, "gpu": False} for name in names])
    summary, _, _ = _orchestrate(bench_modal, tmp_path, monkeypatch, shards, {})
    assert summary["done"] == len(names) and summary["pending"] == 0


def test_bench_modal_an_error_that_is_not_transient_still_ends_the_launch(bench_modal, tmp_path, monkeypatch):
    def spawn(self, *args):
        raise ValueError("bad config")

    monkeypatch.setattr(_FakeRunner, "spawn", spawn)
    with pytest.raises(ValueError, match="bad config"):
        _orchestrate(bench_modal, tmp_path, monkeypatch, bench_modal._prepare_shards([{"name": "a", "gpu": False}]), {})


@pytest.mark.parametrize("flags, selected", [
    ({}, ["lp_a", "lp_b", "qp_a"]),
    ({"names": "lp_a, qp_a", "big": "lp_b"}, ["lp_a", "qp_a"]),
    ({"only": "lp_", "exclude": "_b"}, ["lp_a"]),
    ({"names": "lp_a,lp_c"}, "--names: the spec has no shard named lp_c"),
    ({"big": "lp_c"}, "--big: the spec has no shard named lp_c"),
    ({"only": "sdp"}, "no shard of the spec matches"),
    ({"names": "lp_a", "only": "qp_"}, "no shard of the spec matches"),
])
def test_bench_modal_runs_the_named_shards_or_refuses(bench_modal, tmp_path, monkeypatch, flags, selected):
    main = bench_modal.app.local_entrypoint.return_value.call_args.args[0]
    spec = tmp_path / "campaign.json"
    spec.write_text(json.dumps([{"name": n, "gpu": False} for n in ("lp_a", "lp_b", "qp_a")]))
    ran = []

    def orchestrate(shards, runners, **kwargs):
        ran.extend(s["name"] for s in shards)
        return {"done": len(shards), "failed": 0, "pending": 0, "cancelled": 0, "spent": 0.0}

    monkeypatch.setattr(bench_modal, "_orchestrate", orchestrate)
    if isinstance(selected, str):
        with pytest.raises(SystemExit, match=selected):
            main(campaign="camp", spec=str(spec), **flags)
        assert ran == []
    else:
        main(campaign="camp", spec=str(spec), **flags)
        assert ran == selected


@pytest.mark.parametrize("counts, status", [
    ({"done": 3, "failed": 0, "pending": 0, "cancelled": 0}, None),
    ({"done": 2, "failed": 1, "pending": 0, "cancelled": 0}, 1),
    ({"done": 2, "failed": 0, "pending": 1, "cancelled": 0}, 1),
    ({"done": 2, "failed": 0, "pending": 0, "cancelled": 1}, 1),
])
def test_bench_modal_run_exits_non_zero_unless_every_shard_finished(bench_modal, tmp_path, monkeypatch,
                                                                     counts, status):
    # main is the entrypoint the stand-in decorator was given.
    main = bench_modal.app.local_entrypoint.return_value.call_args.args[0]
    spec = tmp_path / "campaign.json"
    spec.write_text(json.dumps([{"name": "s", "gpu": False, "config": str(tmp_path / "s.yaml")}]))
    monkeypatch.setattr(bench_modal, "_orchestrate", lambda shards, runners, **kwargs: {**counts, "spent": 1.0})

    if status is None:
        main(campaign="camp", spec=str(spec))
    else:
        with pytest.raises(SystemExit) as raised:
            main(campaign="camp", spec=str(spec))
        assert raised.value.code == status


def _write_pins(tmp_path, data) -> str:
    path = tmp_path / "pins.json"
    path.write_text(json.dumps(data))
    return str(path)


def test_bench_modal_pins_apply_by_package_name(monkeypatch, tmp_path):
    pins = {"pins": {"cpu": {"osqp": "1.1.3", "HighsPy": "1.15.1", "numpy": "2.5.3"},
                     "qtqp_gpu": {"nvmath_python": "<0.9", "qtqp": "0.0.7"}},
            "scs_python_ref": "13a25e84830de2549792df16161532624f576920"}
    bench_modal = _load_bench_modal(monkeypatch, BENCH_MODAL_PINS=_write_pins(tmp_path, pins))

    assert bench_modal.SCS_PYTHON_REF == "13a25e84830de2549792df16161532624f576920"
    assert bench_modal._pinned("cpu", ["osqp", bench_modal.HIGHSPY, "numpy", "scipy"]) == [
        "osqp==1.1.3", "highspy==1.15.1", "numpy==2.5.3", "scipy"]
    assert bench_modal._pinned("qtqp_gpu", ["nvmath-python[cu12]", "qtqp>=0.0.7"]) == [
        "nvmath-python[cu12]<0.9", "qtqp==0.0.7"]
    assert bench_modal._pinned("pdlp", ["osqp"]) == ["osqp"]


@pytest.mark.parametrize("data", [
    {"pins": {"cpu": {"no-such-solver": "1.0"}}},  # no image installs it
    {"pins": {"cuopt": {"osqp": "1.1.3"}}},  # not in that image
    {"pins": {"tpu": {"osqp": "1.1.3"}}},
    {"pins": {"cpu": {"osqp": ""}}},
    {"pin": {}},
    {"scs_python_ref": "91df3fcd59757ba65e416cdf820880b4026415d7"},  # differs from SCS_PYTHON_REF below
])
def test_bench_modal_refuses_pins_it_cannot_apply(monkeypatch, tmp_path, data):
    with pytest.raises(SystemExit):
        _load_bench_modal(monkeypatch, BENCH_MODAL_PINS=_write_pins(tmp_path, data), SCS_PYTHON_REF="13a25e84830de2549792df16161532624f576920")


@pytest.mark.parametrize("ref", ["13a25e84", "master", "13A25E84830DE2549792DF16161532624F576920"])
def test_bench_modal_refuses_an_scs_python_ref_that_is_not_a_full_sha(monkeypatch, tmp_path, ref):
    # git fetch origin <short sha> fails in the image build, and a branch name
    # would let Modal's layer cache reuse an old build.
    with pytest.raises(SystemExit, match="full 40-character"):
        _load_bench_modal(monkeypatch, SCS_PYTHON_REF=ref)
    with pytest.raises(SystemExit, match="full 40-character"):
        _load_bench_modal(monkeypatch, BENCH_MODAL_PINS=_write_pins(tmp_path, {"scs_python_ref": ref}))


def test_bench_modal_refuses_an_scs_pin_when_scs_is_built_from_source(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="scs pin"):
        _load_bench_modal(monkeypatch, BENCH_MODAL_PINS=_write_pins(tmp_path, {"pins": {"cpu": {"scs": "3.3.2"}}}),
                          SCS_PYTHON_REF="13a25e84830de2549792df16161532624f576920")
    # The cuOpt image installs PyPI's scs whatever the ref is, so a pin there applies.
    bench_modal = _load_bench_modal(monkeypatch, SCS_PYTHON_REF="13a25e84830de2549792df16161532624f576920",
                                    BENCH_MODAL_PINS=_write_pins(tmp_path, {"pins": {"cuopt": {"scs": "3.3.2"}}}))
    assert bench_modal.PINS == {"cuopt": {"scs": "3.3.2"}}


def test_bench_modal_refuses_a_local_checkout_that_is_not_there(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="CPO3_REPO"):
        _load_bench_modal(monkeypatch, CPO3_REPO=str(tmp_path / "nonexistent"))


CPO3_COMMIT = "3d20e201e08717ef5784152f85bbc907723af59f"


def test_bench_modal_builds_cpo3_from_a_commit_before_the_checkout(monkeypatch):
    bench_modal = _load_bench_modal(monkeypatch, CPO3_REF=CPO3_COMMIT)
    assert bench_modal.CPO3_REF == CPO3_COMMIT
    commands = _image_commands()
    build = [c for c in commands if "git+https://github.com/cpo3-org/cpo3.git@" in c]
    assert build == [f"PATH=/root/.cargo/bin:$PATH MATURIN_PEP517_ARGS=--locked "
                     f"pip install --no-deps 'cpo3 @ git+https://github.com/cpo3-org/cpo3.git@{CPO3_COMMIT}'"]
    at = commands.index(build[0])
    assert commands[at - 1] == bench_modal.RUSTUP
    # The build fails unless pip installed that commit, and it is recorded for host.txt.
    assert commands[at + 1] == bench_modal._cpo3_commit_check(CPO3_COMMIT)
    assert f"commit {CPO3_COMMIT}" in commands[at + 2] and bench_modal.CPO3_BUILD_RECORD in commands[at + 2]
    # The checkout is the cpo3 image's last layer, so a harness change keeps the cpo3 build cached.
    assert commands[-1] == "pip install --no-deps -e /root/repo"


def test_bench_modal_installs_the_released_cpo3_without_a_commit(monkeypatch):
    _load_bench_modal(monkeypatch)
    assert not any("cpo3-org/cpo3" in c for c in _image_commands())
    assert any(c[0].endswith("pip_install") and "cpo3>=0.0.1" in c[1]
               for c in sys.modules["modal"].mock_calls)


@pytest.mark.parametrize(
    "environ",
    [
        {"CPO3_REF": "3d20e201"},  # not a full SHA
        {"CPO3_REF": "main"},
        {"CPO3_REF": CPO3_COMMIT, "CPO3_REPO": "."},
    ],
    ids=["short", "branch", "with-local-checkout"],
)
def test_bench_modal_refuses_a_cpo3_build_it_cannot_identify(monkeypatch, environ):
    with pytest.raises(SystemExit, match="CPO3_REF"):
        _load_bench_modal(monkeypatch, **environ)


def test_bench_modal_refuses_a_cpo3_pin_with_a_cpo3_commit(monkeypatch, tmp_path):
    pins = _write_pins(tmp_path, {"pins": {"cpu": {"cpo3": "0.0.1"}}})
    with pytest.raises(SystemExit, match="drop the cpo3 pin"):
        _load_bench_modal(monkeypatch, BENCH_MODAL_PINS=pins, CPO3_REF=CPO3_COMMIT)


def test_bench_modal_cpo3_shards_need_the_commit_the_images_build(bench_modal):
    shard = [{"name": "lp_netlib_cpo3_1e-4", "gpu": False, "runner": "cpo3_cpu_small",
              "cpo3_ref": CPO3_COMMIT[:12]}]
    with pytest.raises(SystemExit, match="CPO3_REF"):
        bench_modal._prepare_shards([dict(s) for s in shard])
    with pytest.raises(SystemExit, match="needs cpo3"):
        bench_modal._prepare_shards([dict(s) for s in shard], cpo3_ref="0" * 40)
    (out,) = bench_modal._prepare_shards([dict(s) for s in shard], cpo3_ref=CPO3_COMMIT, require_cpu="25/1")
    assert out["kind"] == "cpo3_cpu_small" and out["controls"]["require_cpu"] == "25/1"


def test_bench_modal_cpo3_kinds_mirror_the_cpu_kinds(bench_modal):
    # cpo3_cpu_small has the cpu kind's 16 GiB and ceiling, cpo3_cpu the
    # big-CPU kind's 64 GiB and ceiling, so a cpo3 run can place each problem
    # on the memory the other solvers had.
    for cpo3_kind, cpu_kind in (("cpo3_cpu_small", "cpu"), ("cpo3_cpu", "cpu_big")):
        assert cpo3_kind in bench_modal.CPU_KINDS
        assert bench_modal.HARD_CAPS[cpo3_kind] == bench_modal.HARD_CAPS[cpu_kind]
        assert bench_modal.RATES_PER_HOUR[cpo3_kind] == bench_modal.RATES_PER_HOUR[cpu_kind]
        assert bench_modal.CPUS[cpo3_kind] == bench_modal.CPUS[cpu_kind]
    memory = {c.kwargs["max_containers"]: c.kwargs["memory"] for c in bench_modal.app.function.call_args_list
              if "max_containers" in c.kwargs and c.kwargs.get("image") is bench_modal.cpo3_image}
    assert memory == {32: 16384, 16: 65536}


def test_bench_modal_host_record_names_a_repository_build(bench_modal, tmp_path, monkeypatch):
    import importlib.metadata as md

    class Distribution:
        version = "0.0.1"  # importlib.metadata.version reads it through distribution()

        def read_text(self, name):
            return json.dumps({"url": "https://github.com/cpo3-org/cpo3.git",
                               "vcs_info": {"vcs": "git", "commit_id": CPO3_COMMIT}})

    real = md.distribution

    def distribution(name):
        if name == "cpo3":
            return Distribution()
        return real(name)

    monkeypatch.setattr(md, "distribution", distribution)
    record = tmp_path / "cpo3_build.txt"
    record.write_text(f"commit {CPO3_COMMIT} https://github.com/cpo3-org/cpo3.git\nrustc 1.97.1\n")
    monkeypatch.setattr(bench_modal, "CPO3_BUILD_RECORD", str(record))
    lines = bench_modal._host_report().splitlines()
    assert f"vcs cpo3 {CPO3_COMMIT} https://github.com/cpo3-org/cpo3.git" in lines
    assert lines[-4:-2] == [f"cpo3_build commit {CPO3_COMMIT} https://github.com/cpo3-org/cpo3.git",
                            "cpo3_build rustc 1.97.1"]
    assert lines[-2].startswith("scs-python ")  # the SCS lines stay last


def _image_commands() -> list[str]:
    """Every command the images run, in order (from the stand-in for modal)."""
    out = []
    for c in sys.modules["modal"].mock_calls:
        if c[0].endswith("run_commands"):
            out.extend(c[1])
    return out


def _scs_builds(commands: list[str]) -> list[str]:
    return [c for c in commands if "pip install -v --no-build-isolation" in c and "/opt/scs-python" in c]


def test_bench_modal_default_scs_builds_are_single_threaded(monkeypatch):
    # The commands of the single-threaded builds are those of the SCS 3.3.2
    # refresh, so the default images are the ones that campaign ran.
    bench_modal = _load_bench_modal(monkeypatch, SCS_PYTHON_REF="13a25e84830de2549792df16161532624f576920")
    commands = _image_commands()
    cpu, gpu = _scs_builds(commands)
    assert ("python -m pip install -v --no-build-isolation --no-deps --force-reinstall "
            "-Csetup-args=-Dmkl_static_prefix=/opt/mkl-static .") in cpu
    assert "python -m pip install -v --no-build-isolation -Csetup-args=-Dlink_cudss=true -Csetup-args=-Dint32=true ." in gpu
    assert not [c for c in commands if "openmp" in c or bench_modal.SCS_BUILD_RECORD in c]
    assert bench_modal.SCS_BUILD_THREADS == ""


@pytest.mark.parametrize("mode", ["1", "serial_psd"])
def test_bench_modal_threaded_scs_builds(monkeypatch, mode):
    bench_modal = _load_bench_modal(monkeypatch, SCS_PYTHON_REF="13a25e84830de2549792df16161532624f576920", SCS_BUILD_THREADS=mode)
    commands = _image_commands()
    cpu, gpu = _scs_builds(commands)
    for flag in ("-Dmkl_static_prefix=/opt/mkl-static", "-Dmkl_static_threading=gnu_thread", "-Duse_openmp=true"):
        assert f"-Csetup-args={flag}" in cpu
    for flag in ("-Dlink_cudss=true", "-Dint32=true", "-Duse_openmp=true"):
        assert f"-Csetup-args={flag}" in gpu
    assert "mkl_static" not in gpu
    assert ("-Csetup-args=-Duse_parallel_psd=true" in cpu) == ("-Csetup-args=-Duse_parallel_psd=true" in gpu) == (
        mode == "1")
    # the GPU build links the OpenMP OpenBLAS, put in place before it
    openblas = next(i for i, c in enumerate(commands) if "update-alternatives --set" in c)
    assert openblas < commands.index(gpu)
    # each threaded build is followed by its library check, which writes the record
    checks = [i for i, c in enumerate(commands) if bench_modal.SCS_BUILD_RECORD in c and "assert not missing" in c]
    assert len(checks) == 2
    assert commands.index(cpu) < checks[0] < commands.index(gpu) < checks[1]
    assert "'libgomp']" in commands[checks[0]] and "'openblas-openmp']" in commands[checks[1]]
    assert f"'threads {mode} _scs_mkl '" in commands[checks[0]]
    assert all(compile(c.split("\n", 1)[1].rsplit("\nPY", 1)[0], "check", "exec") for c in
               (commands[checks[0]], commands[checks[1]]))
    # Modal writes each command as a Dockerfile RUN, where nothing may follow a
    # heredoc's terminator: every heredoc command ends with it, and its script compiles.
    heredocs = [c for c in commands if "<<'PY'" in c]
    assert len(heredocs) >= 5
    for c in heredocs:
        assert c.endswith("\nPY"), c
        compile(c.split("\n", 1)[1].rsplit("\nPY", 1)[0], "heredoc", "exec")


@pytest.mark.parametrize("environ, pins, threads", [
    ({"SCS_BUILD_THREADS": "0"}, None, ""),
    ({"SCS_BUILD_THREADS": " serial_psd "}, None, "serial_psd"),
    ({}, {"scs_build_threads": True}, "1"),
    ({}, {"scs_build_threads": "serial_psd"}, "serial_psd"),
    ({"SCS_BUILD_THREADS": "1"}, {"scs_build_threads": True}, "1"),
    ({"SCS_BUILD_THREADS": "0"}, {"scs_build_threads": False}, ""),
])
def test_bench_modal_scs_build_threads_from_the_environment_or_the_pins_file(monkeypatch, tmp_path, environ, pins,
                                                                              threads):
    if pins is not None:
        environ = dict(environ, BENCH_MODAL_PINS=_write_pins(tmp_path, pins))
    bench_modal = _load_bench_modal(monkeypatch, SCS_PYTHON_REF="13a25e84830de2549792df16161532624f576920", **environ)
    assert bench_modal.SCS_BUILD_THREADS == threads


@pytest.mark.parametrize("environ, pins", [
    ({"SCS_BUILD_THREADS": "2"}, None),
    ({"SCS_BUILD_THREADS": "yes"}, None),
    ({"SCS_BUILD_THREADS": "1", "SCS_PYTHON_REF": ""}, None),  # the PyPI wheel cannot be threaded
    ({"SCS_BUILD_THREADS": "0"}, {"scs_build_threads": True}),
    ({"SCS_BUILD_THREADS": "1"}, {"scs_build_threads": "serial_psd"}),
    ({}, {"scs_build_threads": "true"}),
    ({}, {"scs_build_threads": 1}),
])
def test_bench_modal_refuses_scs_build_threads_it_cannot_honour(monkeypatch, tmp_path, environ, pins):
    environ = {"SCS_PYTHON_REF": "13a25e84830de2549792df16161532624f576920", **environ}
    if pins is not None:
        environ["BENCH_MODAL_PINS"] = _write_pins(tmp_path, pins)
    with pytest.raises(SystemExit):
        _load_bench_modal(monkeypatch, **environ)


def test_bench_modal_host_record_says_how_scs_was_built(bench_modal, tmp_path, monkeypatch):
    monkeypatch.setattr(bench_modal, "SCS_BUILD_RECORD", str(tmp_path / "scs_build.txt"))
    report = bench_modal._host_report()
    assert "scs_build threads 0" in report.splitlines()[-1]
    (tmp_path / "scs_build.txt").write_text("threads 1 _scs_mkl -Duse_openmp=true\nlibs /usr/lib/libgomp.so.1\n")
    lines = bench_modal._host_report().splitlines()
    assert lines[-2:] == ["scs_build threads 1 _scs_mkl -Duse_openmp=true", "scs_build libs /usr/lib/libgomp.so.1"]


@pytest.mark.parametrize("pins_file", sorted((TOOLS / "modal_pins").glob("*.json")), ids=lambda p: p.stem)
def test_bench_modal_pin_files_apply_to_the_images(monkeypatch, pins_file):
    bench_modal = _load_bench_modal(monkeypatch, BENCH_MODAL_PINS=str(pins_file))
    assert bench_modal.PINS


def test_make_figures_main_survives_a_family_with_no_sized_problem(make_figures, tmp_path, monkeypatch):
    run_dir = tmp_path / "qp_run"
    run_dir.mkdir()
    rows = _sized_rows(0, ("huge1", "huge2"))
    with (run_dir / "results.jsonl").open("w") as handle:
        for record in rows.to_dict("records"):
            handle.write(json.dumps(with_passing_kkt(record)) + "\n")
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"qp={run_dir}"])

    make_figures.main()

    assert (out_dir / "qp_1e-4_profile.png").exists()
    assert not (out_dir / "qp_1e-4_profile_largest.png").exists()


@pytest.mark.parametrize("skip_lookup", [False, True], ids=["lookup", "no-size-lookup"])
def test_make_figures_no_size_lookup_leaves_unsized_problems_out(make_figures, tmp_path, monkeypatch, capsys,
                                                                 skip_lookup):
    # Loading a problem to size it can mean parsing a multi-GB MPS file (the
    # Mittelmann LP set); --no-size-lookup skips that and leaves such problems
    # out of the largest quartile, naming them on stderr.
    run_dir = tmp_path / "lpbig_run"
    run_dir.mkdir()
    with (run_dir / "results.jsonl").open("w") as handle:
        for record in _sized_rows(4, ("huge1",)).to_dict("records"):
            handle.write(json.dumps(with_passing_kkt(record)) + "\n")
    looked_up = []

    def fake_registry_size_lookup(run_dir, repo_root=None):
        def lookup(dataset, problem):
            looked_up.append((dataset, problem))
            return 10_000_000
        return lookup

    monkeypatch.setattr(make_figures, "registry_size_lookup", fake_registry_size_lookup)
    out_dir = tmp_path / "figs"
    argv = ["make_figures.py", str(out_dir), f"lp={run_dir}"] + (["--no-size-lookup"] if skip_lookup else [])
    monkeypatch.setattr(sys, "argv", argv)

    make_figures.main()

    captured = capsys.readouterr()
    if skip_lookup:
        assert looked_up == []
        assert "huge1" in captured.err
        # small4 alone: the cutoff is taken over small1..small4.
        assert "lp 1e-4: 5 problems, largest quartile 1" in captured.out
    else:
        assert looked_up == [("lp", "huge1")]
        assert "lp 1e-4: 5 problems, largest quartile 2" in captured.out  # huge1 and small4


def _load_test_module(name: str):
    spec = importlib.util.spec_from_file_location(f"_tests_{name}", Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _importable(module: str) -> bool:
    try:
        importlib.import_module(module)
    except ImportError:
        return False
    return True


# Modules behind the campaign's platform-specific linear-solver backends.
PLATFORM_BACKEND_MODULES = {("qtqp", "pardiso"): "pymklpardiso"}


def _write_run(run_dir: Path, rows: list[dict]) -> Path:
    run_dir.mkdir(parents=True)
    with (run_dir / "results.jsonl").open("w") as handle:
        for record in rows:
            handle.write(json.dumps(with_passing_kkt(record)) + "\n")
    return run_dir


def _sized(row: dict) -> dict:
    return {"metadata.nnz_a": 10, "metadata.nnz_p": 0, **row}


def test_make_campaign_families_are_the_families_make_figures_plots(make_campaign, make_figures):
    figures_only = make_figures.FIGURES_ONLY_FAMILIES
    assert set(make_campaign.FAMILIES) == set(make_figures.FAMILY_LIMIT) - figures_only
    assert figures_only <= set(make_figures.FAMILY_LIMIT)
    # infsdp's runs solve SDPLIB's infeasible SDPs with the SDP family's solvers and limit.
    assert make_figures.FAMILY_LIMIT["infsdp"] == make_figures.FAMILY_LIMIT["sdp"] == make_campaign.SDP_TIMEOUT
    assert set(make_figures.FAMILY_TITLES) == set(make_figures.FAMILY_LIMIT)
    # The lp family's figures leave out the Mittelmann set (it is lpbig's),
    # so the lp family must not spend shards on it.
    for family, dropped in make_figures.FAMILY_DROP_DATASETS.items():
        ids = {dataset["id"] for dataset in make_campaign.FAMILIES[family]}
        assert not ids & dropped, family
    infeas = make_campaign.FAMILIES["infeas"]
    assert [dataset["dataset_options"] for dataset in infeas] == [{"subset": "infeasible"}]


def test_make_campaign_limits_match_the_figures_limits(make_campaign, make_figures, tmp_path, monkeypatch):
    out_dir = tmp_path / "campaign"
    families = ",".join(make_campaign.FAMILIES)
    monkeypatch.setattr(sys, "argv", ["make_campaign.py", str(out_dir), "--families", families, "--tols", "1e-4"])

    make_campaign.main()

    for shard in json.loads((out_dir / "campaign.json").read_text()):
        config = load_run_config(shard["config"])
        assert config.timeout_seconds - 60.0 == make_figures.FAMILY_LIMIT[shard["family"]], shard["name"]


# Each campaign solver's infeasibility knobs at three tags, written out rather
# than computed: the tighter of the tag and the solver's own default, knob by
# knob (the rule SCS's eps_infeas has had since 2026-11-21, every solver's
# since the SCS 3.4.0 baseline). Smaller is tighter except for the
# tol_infeas_abs margin of Clarabel, cpo3 and QTQP (default 1e-8). HiGHS's
# knobs are its feasibility tolerances (default 1e-7): its shard at the 1e-3
# and 1e-6 tags is highs_1e-7, so its values are keyed by that tolerance.
CAMPAIGN_CERTIFICATE_SETTINGS = {
    "scs": {"eps_infeas": {1e-3: 1e-7, 1e-6: 1e-7, 1e-9: 1e-9}},
    "clarabel": {"tol_infeas_abs": {1e-3: 1e-3, 1e-6: 1e-6, 1e-9: 1e-8},
                 "tol_infeas_rel": {1e-3: 1e-8, 1e-6: 1e-8, 1e-9: 1e-9}},
    "cpo3": {"tol_infeas_abs": {1e-3: 1e-3, 1e-6: 1e-6, 1e-9: 1e-8},
             "tol_infeas_rel": {1e-3: 1e-8, 1e-6: 1e-8, 1e-9: 1e-9}},
    "qtqp": {"tol_infeas_abs": {1e-3: 1e-3, 1e-6: 1e-6, 1e-9: 1e-8},
             "tol_infeas_rel": {1e-3: 1e-8, 1e-6: 1e-8, 1e-9: 1e-9}},
    "osqp": {"eps_prim_inf": {1e-3: 1e-4, 1e-6: 1e-6, 1e-9: 1e-9},
             "eps_dual_inf": {1e-3: 1e-4, 1e-6: 1e-6, 1e-9: 1e-9}},
    "proxqp": {"eps_primal_inf": {1e-3: 1e-4, 1e-6: 1e-6, 1e-9: 1e-9},
               "eps_dual_inf": {1e-3: 1e-4, 1e-6: 1e-6, 1e-9: 1e-9}},
    "piqp": {"eps_primal_inf": {1e-3: 1e-4, 1e-6: 1e-6, 1e-9: 1e-9},
             "eps_dual_inf": {1e-3: 1e-4, 1e-6: 1e-6, 1e-9: 1e-9}},
    "cuopt": {"primal_infeasible_tolerance": {1e-3: 1e-10, 1e-6: 1e-10, 1e-9: 1e-10},
              "dual_infeasible_tolerance": {1e-3: 1e-10, 1e-6: 1e-10, 1e-9: 1e-10}},
    "pdlp": {"eps_primal_infeasible": {1e-3: 1e-8, 1e-6: 1e-8, 1e-9: 1e-9},
             "eps_dual_infeasible": {1e-3: 1e-8, 1e-6: 1e-8, 1e-9: 1e-9}},
    "highs": {"primal_feasibility_tolerance": {1e-7: 1e-7, 1e-9: 1e-9},
              "dual_feasibility_tolerance": {1e-7: 1e-7, 1e-9: 1e-9}},
    "cvxopt": {"feastol": {1e-3: 1e-7, 1e-6: 1e-7, 1e-9: 1e-9}},
    "sdpa": {},
}


def _pdlp_certificate_tolerances(settings: dict) -> tuple[float, float, float]:
    """(eps_primal_infeasible, eps_dual_infeasible, eps_optimal_absolute) PDLP
    is given by ``settings``."""
    pytest.importorskip("ortools.pdlp.solvers_pb2")
    from solver_benchmarks.solvers.pdlp_adapter import _pdlp_parameters_from_settings

    criteria = _pdlp_parameters_from_settings(dict(settings)).termination_criteria
    return (criteria.eps_primal_infeasible, criteria.eps_dual_infeasible,
            criteria.simple_optimality_criteria.eps_optimal_absolute)


def test_a_generated_campaign_asks_every_solver_for_certificates_at_the_tighter_of_tag_and_default(
        make_campaign, tmp_path, monkeypatch):
    """Every shard's solver is asked for certificates at the tighter of the
    shard's tag and the solver's own default, knob by knob (for PDLP, the
    TerminationCriteria fields its parameters_text sets), so never looser
    than verification (10 x the tag) accepts them nor than the solver's
    default: below every default the tag, above it the default."""
    out_dir = tmp_path / "campaign"
    families = ",".join(make_campaign.FAMILIES)
    monkeypatch.setattr(sys, "argv", ["make_campaign.py", str(out_dir), "--families", families,
                                      "--tols", "1e-3,1e-6,1e-9"])
    make_campaign.main()

    seen = set()
    for shard in json.loads((out_dir / "campaign.json").read_text()):
        (solver,) = load_run_config(shard["config"]).solvers
        seen.add(solver.solver)
        expected = CAMPAIGN_CERTIFICATE_SETTINGS[solver.solver]
        assert list(make_campaign.CERTIFICATE_RULE[solver.solver]) == list(expected), solver.solver
        if solver.solver == "pdlp":
            want = (expected["eps_primal_infeasible"][shard["tol"]], expected["eps_dual_infeasible"][shard["tol"]],
                    shard["tol"])
            assert _pdlp_certificate_tolerances(solver.settings) == want, shard["name"]
            continue
        for knob, values in expected.items():
            assert solver.settings[knob] == values[shard["tol"]], (shard["name"], knob)
    assert seen == set(CAMPAIGN_CERTIFICATE_SETTINGS)


def test_the_certificate_rule_takes_the_tighter_value_in_each_knobs_direction(make_campaign):
    margin = make_campaign.CertificateKnob(1e-8, larger_is_tighter=True)
    bound = make_campaign.CertificateKnob(1e-4)
    assert [margin.at(t) for t in (1e-3, 1e-8, 1e-9)] == [1e-3, 1e-8, 1e-8]
    assert [bound.at(t) for t in (1e-3, 1e-4, 1e-6)] == [1e-4, 1e-4, 1e-6]
    assert make_campaign.certificate_settings("sdpa", 1e-4) == {}
    assert make_campaign.certificate_settings("pdlp", 1e-4) == {
        "parameters_text": "termination_criteria { eps_primal_infeasible: 1e-08 eps_dual_infeasible: 1e-08 }"}


def test_highs_runs_at_its_defaults_once_for_every_tag_from_1e_7_up(make_campaign, tmp_path, monkeypatch):
    """HiGHS's feasibility tolerances are its certificate test and its
    solution tolerances: at the 1e-4 and 1e-6 tags it runs at its default
    tolerances, one highs_1e-7 shard per dataset (as the SCS 3.4.0 baseline
    ran it), and below 1e-7 with every tolerance at the tag, so that its
    rows are verified at 10 x the tag like the other solvers'."""
    out_dir = tmp_path / "campaign"
    families = ("qp", "lp", "lpbig", "infeas")
    monkeypatch.setattr(sys, "argv", ["make_campaign.py", str(out_dir), "--families", ",".join(families),
                                      "--tols", "1e-4,1e-6,1e-8"])
    make_campaign.main()

    shards = json.loads((out_dir / "campaign.json").read_text())
    names = [shard["name"] for shard in shards]
    assert len(names) == len(set(names))
    highs = sorted((s["family"], s["dataset"], s["solver_id"], s["tol"]) for s in shards if s["solver_id"].startswith("highs"))
    datasets = [(family, dataset["id"]) for family in families for dataset in make_campaign.FAMILIES[family]]
    assert highs == sorted((family, dataset, sid, tol) for family, dataset in datasets
                           for sid, tol in (("highs_1e-7", 1e-7), ("highs_1e-8", 1e-8)))
    knobs = {1e-7: ["primal_feasibility_tolerance", "dual_feasibility_tolerance"]}
    knobs[1e-8] = [*knobs[1e-7], "primal_residual_tolerance", "dual_residual_tolerance", "optimality_tolerance"]
    for shard in shards:
        if shard["solver_id"].startswith("highs"):
            (solver,) = load_run_config(shard["config"]).solvers
            assert solver.settings == {**dict.fromkeys(knobs[shard["tol"]], shard["tol"]), "threads": 4,
                                       "time_limit": _family_timeout(make_campaign, shard["family"])}, shard["name"]
    # Its interior-point tolerance is 1e-8 by default, so only a tag below that sets it.
    (highs,) = [v for v in make_campaign.solver_variants("lp", 1e-9, 300.0) if v["solver"] == "highs"]
    assert {highs["settings"][knob] for knob in (*knobs[1e-8], "ipm_optimality_tolerance")} == {1e-9}


@pytest.mark.parametrize("argv, threads", [([], 4), (["--threads", "2"], 2)])
def test_a_campaign_runs_every_solver_with_a_thread_setting_on_the_same_count(
        make_campaign, bench_modal, tmp_path, monkeypatch, argv, threads):
    """PDLP included; the solvers threaded through OpenMP or a BLAS get the
    default count from bench_modal, the cores of its CPU containers."""
    out_dir = tmp_path / "campaign"
    monkeypatch.setattr(sys, "argv", ["make_campaign.py", str(out_dir), "--families", ",".join(make_campaign.FAMILIES),
                                      "--tols", "1e-4", *argv])
    make_campaign.main()

    given = {}
    for shard in json.loads((out_dir / "campaign.json").read_text()):
        (solver,) = load_run_config(shard["config"]).solvers
        given.setdefault((solver.solver, shard["gpu"]), set()).add(solver.settings.get("threads"))
    assert {solver for (solver, _), counts in given.items() if counts == {threads}} == {
        "clarabel", "highs", "piqp", "pdlp", "sdpa", "cpo3"}
    assert {key for key, counts in given.items() if counts == {None}} == {
        ("scs", False), ("scs", True), ("osqp", False), ("proxqp", False), ("cvxopt", False), ("cuopt", True),
        ("qtqp", False), ("qtqp", True)}
    assert {bench_modal.CPUS[kind] for kind in bench_modal.CPU_KINDS} == {make_campaign.DEFAULT_THREADS}


def test_make_campaign_refuses_a_thread_count_below_one(make_campaign, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["make_campaign.py", str(tmp_path / "campaign"), "--threads", "0"])
    with pytest.raises(SystemExit):
        make_campaign.main()
    assert not (tmp_path / "campaign").exists()


def test_a_campaign_leaves_out_only_the_instances_measured_to_take_the_container_down(
        make_campaign, tmp_path, monkeypatch):
    """Each instance left out is charged to the solver as a failure. Clarabel
    ran out of 64 GB on these four; it solves several others with a PSD block
    as large, so they run, in containers of that size."""
    out_dir = tmp_path / "campaign"
    monkeypatch.setattr(sys, "argv", ["make_campaign.py", str(out_dir), "--families", ",".join(make_campaign.FAMILIES),
                                      "--tols", "1e-4"])
    make_campaign.main()

    excluded = {}
    for shard in json.loads((out_dir / "campaign.json").read_text()):
        config = load_run_config(shard["config"])
        (dataset,) = config.datasets
        if dataset.exclude or config.exclude:
            excluded[shard["solver_id"], shard["dataset"]] = sorted([*dataset.exclude, *config.exclude])
        if shard["solver_id"].startswith("clarabel"):
            assert shard["runner"] == ("cpu_big" if shard["family"] == "sdp" else "cpu"), shard["name"]
    assert excluded == {("clarabel_1e-4", "sdplib"): ["equalG11", "equalG51", "maxG55"],
                        ("clarabel_1e-4", "mittelmann_sdp"): ["G40mc"]}


def test_two_different_shards_with_one_name_are_refused(make_campaign, tmp_path, monkeypatch):
    real = make_campaign.solver_variants

    def clashing(family, tol, timeout, threads):
        return [{**v, "id": "clash_1e-7", "settings": {**v["settings"], "tol_feas": tol}}
                for v in real(family, tol, timeout, threads) if v["solver"] == "clarabel"]

    monkeypatch.setattr(make_campaign, "solver_variants", clashing)
    monkeypatch.setattr(sys, "argv", ["make_campaign.py", str(tmp_path / "campaign"), "--families", "qp",
                                      "--tols", "1e-4,1e-6", "--only-dataset", "maros"])
    with pytest.raises(ValueError, match="two different configs named qp_maros_meszaros_clash_1e-7"):
        make_campaign.main()


# SCS's eps_infeas at each tag: the tighter of the tag and SCS's 1e-7
# default, written out rather than computed.
SCS_EPS_INFEAS_AT_TAG = {1e-4: 1e-7, 5e-5: 1e-7, 1e-5: 1e-7, 1e-6: 1e-7, 1e-7: 1e-7, 5e-8: 5e-8, 1e-8: 1e-8}


@pytest.mark.parametrize("tol", sorted(SCS_EPS_INFEAS_AT_TAG, reverse=True))
def test_every_campaign_scs_variant_asks_for_certificates_at_the_tighter_of_tag_and_default(
        make_campaign, tmp_path, monkeypatch, tol):
    """Every SCS shard (CPU and cuDSS, every family, feasible and infeasible
    problems alike) gets eps_infeas = min(tag, 1e-7): SCS's default at the
    1e-4 to 1e-6 tags, the tag below it; eps_abs and eps_rel stay the tag."""
    assert make_campaign.SCS_EPS_INFEAS_DEFAULT == 1e-7
    out_dir = tmp_path / "campaign"
    families = ",".join(make_campaign.FAMILIES)
    monkeypatch.setattr(sys, "argv", ["make_campaign.py", str(out_dir), "--families", families, "--tols", repr(tol)])
    make_campaign.main()

    scs_shards = set()
    for shard in json.loads((out_dir / "campaign.json").read_text()):
        (solver,) = load_run_config(shard["config"]).solvers
        if solver.solver != "scs":
            continue
        scs_shards.add((shard["family"], solver.settings.get("linear_solver", "cpu")))
        assert solver.settings["eps_infeas"] == SCS_EPS_INFEAS_AT_TAG[tol], shard["name"]
        assert solver.settings["eps_abs"] == solver.settings["eps_rel"] == tol, shard["name"]
    assert scs_shards == {(family, kind) for family in make_campaign.FAMILIES for kind in ("cpu", "cudss")}
    assert make_campaign.certificate_settings("scs", tol) == {"eps_infeas": SCS_EPS_INFEAS_AT_TAG[tol]}


# The settings a campaign variant gives its solver's time limit, the
# harness's budget for the family (not a solver setting the rule below
# constrains).
CAMPAIGN_TIME_LIMIT_KEYS = {"time_limit", "time_limit_secs", "solver_time_limit_sec"}


def _family_timeout(make_campaign, family: str) -> float:
    return {"sdp": make_campaign.SDP_TIMEOUT, "lpbig": make_campaign.LPBIG_TIMEOUT}.get(
        family, make_campaign.QP_LP_TIMEOUT)


def _general_settings(make_campaign, variant: dict, tol: float, timeout: float) -> dict:
    """``variant``'s settings with its tolerance tag written ``TAG``, its
    certificate knobs ``RULE(TAG)`` (checked to be the certificate rule's
    values at the tag) and its time limit ``LIMIT`` (checked to be the
    family's budget). HiGHS's other tolerances, which a tag below their
    default sets, are left out (checked to be the tag)."""
    certificate = make_campaign.certificate_settings(variant["solver"], tol)
    general = {}
    for key, value in variant["settings"].items():
        if variant["solver"] == "highs" and key in make_campaign.HIGHS_SOLUTION_TOLERANCES:
            assert value == tol < make_campaign.HIGHS_SOLUTION_TOLERANCES[key], (variant["id"], key)
            continue
        if key in CAMPAIGN_TIME_LIMIT_KEYS:
            assert value == timeout, (variant["id"], key)
            value = "LIMIT"
        elif key in certificate:
            assert value == certificate[key], (variant["id"], key)
            value = "RULE(TAG)"
        elif isinstance(value, float) and value == tol:
            value = "TAG"
        general[key] = value
    assert set(certificate) <= set(variant["settings"]), variant["id"]
    return general


def test_every_campaign_solver_runs_the_same_settings_on_every_problem(make_campaign):
    """No campaign solver is told whether a problem is feasible: a solver
    variant's settings are identical in every family and at every tolerance
    tag, apart from the tag (through its tolerances and the certificate
    rule) and its time limit, and the infeasible LPs run the LP family's
    variants as they are."""
    general: dict[str, dict] = {}
    for tol in (1e-4, 1e-6, 5e-5, 1e-8):
        for family in make_campaign.FAMILIES:
            timeout = _family_timeout(make_campaign, family)
            for variant in make_campaign.solver_variants(family, tol, timeout):
                # Every id ends in the tag but HiGHS's, which ends in the
                # tolerance it requests: 1e-7 at every tag from 1e-7 up.
                want = min(tol, 1e-7) if variant["solver"] == "highs" else tol
                assert variant["tol"] == want, variant["id"]
                tag = make_campaign.tolerance_tag(want)
                assert variant["id"].endswith(f"_{tag}"), variant["id"]
                base = variant["id"].removesuffix(f"_{tag}")
                settings = _general_settings(make_campaign, variant, tol, timeout)
                general.setdefault(base, settings)
                assert settings == general[base], (base, family, tol)
        assert make_campaign.solver_variants("infeas", tol, 300.0) == make_campaign.solver_variants("lp", tol, 300.0)
    assert {"scs_cpu", "clarabel", "osqp", "piqp", "highs", "proxqp", "cuopt", "qtqp_mkl", "cpo3", "pdlp",
            "cvxopt", "sdpa"} <= set(general)


def test_every_campaign_solver_keeps_infeasibility_detection_on(make_campaign):
    """cuOpt's PDLP detection is off by cuOpt's default: every cuOpt variant
    turns it on, in every family. No variant of any solver turns a
    detection switch off."""
    cuopt = 0
    for family in make_campaign.FAMILIES:
        for variant in make_campaign.solver_variants(family, 1e-4, _family_timeout(make_campaign, family)):
            if variant["solver"] == "cuopt":
                assert variant["settings"]["infeasibility_detection"] is True, (family, variant["id"])
                cuopt += 1
            for key, value in variant["settings"].items():
                if isinstance(value, bool) and ("infeas" in key or "detect" in key):
                    assert value is True, (family, variant["id"], key)
    assert cuopt == sum(1 for family in make_campaign.FAMILIES if family != "sdp")


def test_a_campaign_solver_without_a_certificate_decision_is_refused(make_campaign, monkeypatch):
    monkeypatch.delitem(make_campaign.CERTIFICATE_RULE, "osqp")
    with pytest.raises(KeyError, match="osqp"):
        make_campaign.solver_variants("qp", 1e-4, 300.0)


@pytest.mark.parametrize("solver, own", [("pdlp", {"parameters_text": "verbosity_level: 1"}),
                                         ("scs", {"eps_infeas": 1e-7})])
def test_certificate_settings_never_overwrite_a_variants_own(make_campaign, solver, own):
    """A variant that sets a certificate key itself (a PDLP variant's own
    parameters_text, which the certificate criteria would replace) is
    refused, not silently overwritten."""
    variant = {"id": f"{solver}_1e-4", "solver": solver, "settings": {"eps_abs": 1e-4, **own}}
    with pytest.raises(ValueError, match=next(iter(own))):
        make_campaign.with_certificate_settings(variant, 1e-4)
    assert variant["settings"] == {"eps_abs": 1e-4, **own}


@pytest.mark.parametrize("tol", [1e-4, 1e-6, 5e-5, 1.5e-5])
def test_make_figures_reads_the_tolerance_tag_of_every_campaign_solver_id(make_campaign, make_figures, tol):
    for family in make_campaign.FAMILIES:
        for variant in make_campaign.solver_variants(family, tol, 300.0):
            tag = make_figures.solver_tol(variant["id"])
            assert tag is not None and float(tag) == variant["tol"], variant["id"]
            assert variant["tol"] == (1e-7 if variant["solver"] == "highs" else tol), variant["id"]
            base = make_figures.base_solver(variant["id"])
            assert base in make_figures.SOLVER_LABELS, variant["id"]


def test_make_figures_fails_loudly_on_rows_without_a_tolerance_tag(make_figures, tmp_path, monkeypatch, capsys):
    bad = _write_run(tmp_path / "bad", [
        _sized({"dataset": "lp", "problem": "a", "solver_id": "clarabel", "status": status.OPTIMAL,
                "run_time_seconds": 1.0}),
    ])
    good = _write_run(tmp_path / "good", [
        _sized({"dataset": "qp", "problem": "a", "solver_id": "clarabel_1e-4", "status": status.OPTIMAL,
                "run_time_seconds": 1.0}),
    ])
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"lp={bad}", f"qp={good}",
                                      "--no-size-lookup"])

    with pytest.raises(SystemExit) as excinfo:
        make_figures.main()

    assert excinfo.value.code not in (0, None)
    assert "tolerance tag" in str(excinfo.value.code) and "clarabel" in str(excinfo.value.code)
    # The families that could be plotted are still written.
    summary = pd.read_csv(out_dir / "geomean_summary.csv")
    assert set(summary["family"]) == {"qp"}


def test_make_figures_names_untagged_solver_ids_it_leaves_out(make_figures, tmp_path, monkeypatch, capsys):
    run_dir = _write_run(tmp_path / "run", [
        _sized({"dataset": "lp", "problem": "a", "solver_id": "clarabel_1e-4", "status": status.OPTIMAL,
                "run_time_seconds": 1.0}),
        _sized({"dataset": "lp", "problem": "a", "solver_id": "scs_default", "status": status.OPTIMAL,
                "run_time_seconds": 1.0}),
    ])
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"lp={run_dir}", "--no-size-lookup"])

    make_figures.main()

    assert "scs_default" in capsys.readouterr().err
    summary = pd.read_csv(out_dir / "geomean_summary.csv")
    assert set(summary["solver_id"]) == {"clarabel_1e-4"}


def test_make_figures_skips_a_family_whose_rows_are_all_filtered_out(make_figures, tmp_path, monkeypatch, capsys):
    # An old lp-family archive that holds only the Mittelmann shard, which
    # the lp family's figures drop.
    run_dir = _write_run(tmp_path / "run", [
        _sized({"dataset": "mittelmann", "problem": "qap15", "solver_id": "clarabel_1e-4",
                "status": status.OPTIMAL, "run_time_seconds": 1.0}),
    ])
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"lp={run_dir}", "--no-size-lookup"])

    make_figures.main()

    assert "skipped" in capsys.readouterr().out
    assert not (out_dir / "geomean_summary.csv").exists()


def test_make_figures_counts_a_solve_past_the_nominal_limit_as_a_failure(make_figures, tmp_path, monkeypatch):
    # PIQP ignores its time limit and runs until the harness kills it at the
    # limit + 60 s; Clarabel stops itself at the limit. A PIQP solve that ends
    # 30 s past the limit must not be scored as a success.
    limit = make_figures.FAMILY_LIMIT["qp"]
    run_dir = _write_run(tmp_path / "run", [
        _sized({"dataset": "qp", "problem": "a", "solver_id": "piqp_1e-4", "status": status.OPTIMAL,
                "run_time_seconds": limit + 30.0}),
        _sized({"dataset": "qp", "problem": "a", "solver_id": "clarabel_1e-4", "status": status.TIME_LIMIT,
                "run_time_seconds": limit}),
        _sized({"dataset": "qp", "problem": "b", "solver_id": "piqp_1e-4", "status": status.OPTIMAL,
                "run_time_seconds": 1.0}),
        _sized({"dataset": "qp", "problem": "b", "solver_id": "clarabel_1e-4", "status": status.OPTIMAL,
                "run_time_seconds": 1.0}),
    ])
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"qp={run_dir}", "--no-size-lookup"])

    make_figures.main()

    summary = pd.read_csv(out_dir / "geomean_summary.csv")
    solved = summary[summary["subset"] == "all"].set_index("solver_id")["success_count"].to_dict()
    assert solved == {"piqp_1e-4": 1, "clarabel_1e-4": 1}


@pytest.mark.parametrize("run_tags", [True, False], ids=["run-tags", "no-run-tags"])
def test_make_figures_use_run_marks_the_substituted_run(make_figures, tmp_path, monkeypatch, run_tags):
    rows = []
    for problem in ("a", "b"):
        rows += [
            _sized({"dataset": "lp", "problem": problem, "solver_id": "clarabel_1e-4", "status": status.OPTIMAL,
                    "run_time_seconds": 10.0}),
            _sized({"dataset": "lp", "problem": problem, "solver_id": "clarabel_1e-6", "status": status.OPTIMAL,
                    "run_time_seconds": 1.0}),
            _sized({"dataset": "lp", "problem": problem, "solver_id": "highs_1e-4", "status": status.OPTIMAL,
                    "run_time_seconds": 2.0}),
        ]
    run_dir = _write_run(tmp_path / "run", rows)
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"lp={run_dir}", "--tol-tag", "1e-4",
                                      "--use-run", "clarabel=1e-6", "--no-size-lookup",
                                      *([] if run_tags else ["--no-run-tags"])])

    make_figures.main()

    summary = pd.read_csv(out_dir / "geomean_summary.csv", dtype={"source_run": str})
    rows = summary[summary["subset"] == "all"].set_index("solver_id")
    # --no-run-tags drops the tag from the label (the figures draw the same
    # label); source_run names the run either way.
    assert rows.loc["clarabel_1e-4", "label"] == ("Clarabel (1e-6)" if run_tags else "Clarabel")
    assert make_figures.solver_label("clarabel_1e-4") == rows.loc["clarabel_1e-4", "label"]
    assert rows.loc["clarabel_1e-4", "source_run"] == "1e-6"
    assert rows.loc["clarabel_1e-4", "run_time_seconds"] == pytest.approx(1.0)
    assert rows.loc["highs_1e-4", "label"] == "HiGHS"
    assert rows.loc["highs_1e-4", "source_run"] == "1e-4"


def _run_figures(make_figures, monkeypatch, out: Path, *args) -> pd.DataFrame:
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out), *args, "--no-size-lookup"])
    make_figures.main()
    summary = pd.read_csv(out / "geomean_summary.csv", dtype={"tol": str, "source_run": str})
    return summary[summary["subset"] == "all"].set_index(["family", "tol", "solver_id"])


def test_make_figures_names_the_problems_a_shard_never_reached(make_figures, tmp_path, monkeypatch, capsys):
    """Every problem without a row is a failure, for a deliberate exclusion
    and for a shard that stopped early or never had it alike; only an
    exclusion is not reported with its count and names."""
    from solver_benchmarks.analysis.derive import merge_runs

    problems = ["a", "b", "c", "d"]

    def shard(name, solver_id, solver, solved, **dataset):
        run_dir = _write_run(tmp_path / name, [
            _sized({"dataset": "sdplib", "problem": problem, "solver_id": solver_id, "status": status.OPTIMAL,
                    "run_time_seconds": 1.0}) for problem in solved])
        (run_dir / "manifest.json").write_text(json.dumps({"run_id": name, "config": {
            "datasets": [{"name": "sdplib", "id": "sdplib", **dataset}],
            "solvers": [{"id": solver_id, "solver": solver, "settings": {}}]}}))
        return run_dir

    merged = tmp_path / "merged"
    merge_runs([shard("cvxopt", "cvxopt_1e-4", "cvxopt", problems),
                # c and d are excluded; d has a shard of its own, which wrote no row
                shard("clarabel", "clarabel_1e-6", "clarabel", ["a", "b"], exclude=["c", "d"]),
                shard("clarabel_d", "clarabel_1e-6", "clarabel", [], include=["d"]),
                # stopped after its first problem
                shard("scs", "scs_cpu_1e-4", "scs", ["a"]),
                # never given d, so `bench missing` does not list it
                shard("sdpa", "sdpa_1e-4", "sdpa", ["a", "b", "c"], include=["a", "b", "c"])], merged)

    out = tmp_path / "figs"
    rows = _run_figures(make_figures, monkeypatch, out, f"sdp={merged}", "--verify-tol", "1e-3", "--tol-tag", "1e-4",
                        "--use-run", "clarabel=1e-6")

    err = capsys.readouterr().err
    assert "scs_cpu_1e-4 has no row for 3 of the 4 problems" in err
    assert "sdplib/b, sdplib/c, sdplib/d" in err
    assert "clarabel_1e-6 has no row for 1 of the 4 problems" in err
    assert "manifest does not exclude them: sdplib/d." in err
    assert "sdpa_1e-4 has no row for 1 of the 4 problems" in err
    assert f"`bench missing {merged}` lists those a shard planned" in err
    assert "cvxopt_1e-4 has no row" not in err
    # The scoring is the same for both kinds: all four problems count for every solver.
    assert rows["failure_count"].to_dict() == {("sdp", "1e-4", "cvxopt_1e-4"): 0, ("sdp", "1e-4", "clarabel_1e-4"): 2,
                                               ("sdp", "1e-4", "scs_cpu_1e-4"): 3, ("sdp", "1e-4", "sdpa_1e-4"): 1}
    missing = pd.read_csv(out / "verification_summary.csv").set_index("solver_id")["missing"]
    assert missing["scs_cpu_1e-4"] == 3 and missing["cvxopt_1e-4"] == 0


def test_make_figures_counts_the_missing_rows_of_a_series_in_the_figure_it_is_shown_in(make_figures, tmp_path,
                                                                                         monkeypatch, capsys):
    rows = [_sized({"dataset": "lp", "problem": problem, "solver_id": solver_id, "status": status.OPTIMAL,
                    "run_time_seconds": 1.0, **_residuals(1e-9)})
            for solver_id, problems in (("piqp_1e-4", "abc"), ("clarabel_1e-6", "a")) for problem in problems]
    run_dir = _verified_run(tmp_path / "run", rows)
    _run_figures(make_figures, monkeypatch, tmp_path / "figs", f"lp={run_dir}", "--use-run", "clarabel=1e-6")

    table = pd.read_csv(tmp_path / "figs" / "verification_summary.csv", dtype={"figure": str})
    missing = {(row.solver_id, row.figure): row.missing for row in table.fillna({"figure": ""}).itertuples()}
    # In its own 1e-6 figure clarabel is alone, so nothing is missing there.
    assert missing == {("piqp_1e-4", ""): 0, ("clarabel_1e-6", ""): 0, ("clarabel_1e-6", "1e-4"): 2}
    err = capsys.readouterr().err
    assert "lp 1e-4: clarabel_1e-6 has no row for 2 of the 3 problems" in err and "lp 1e-6" not in err


def _two_family_runs(tmp_path: Path) -> list[str]:
    def run(family, solver_ids):
        return f"{family}=" + str(_write_run(tmp_path / family, [
            _sized({"dataset": family, "problem": "a", "solver_id": solver_id, "status": status.OPTIMAL,
                    "run_time_seconds": 1.0}) for solver_id in solver_ids]))

    return [run("lp", ["scs_cpu_1e-4", "highs_1e-7", "highs_1e-3"]), run("sdp", ["scs_cpu_1e-4", "sdpa_1e-6"])]


def test_make_figures_use_run_falls_back_to_the_tightest_run_there_is(make_figures, tmp_path, monkeypatch, capsys):
    rows = _run_figures(make_figures, monkeypatch, tmp_path / "figs", *_two_family_runs(tmp_path), "--tol-tag", "1e-4",
                        "--use-run", "highs=1e-6", "--use-run", "sdpa=1e-6", "--use-run", "sdp:highs=1e-8",
                        "--use-run", "cvxopt=1e-6")

    # A solver of one family only is fine in a command that plots both.
    assert rows["source_run"].to_dict() == {("lp", "1e-4", "scs_cpu_1e-4"): "1e-4", ("lp", "1e-4", "highs_1e-4"): "1e-7",
                                            ("sdp", "1e-4", "scs_cpu_1e-4"): "1e-4", ("sdp", "1e-4", "sdpa_1e-4"): "1e-6"}
    err = capsys.readouterr().err
    assert "no highs_1e-6 run for --use-run highs=1e-6; using highs_1e-7" in err
    assert "--use-run cvxopt=1e-6: no cvxopt run in lp, sdp" in err
    assert "sdpa" not in err


@pytest.mark.parametrize("use_run", [["lp:highs=1e-3", "highs=1e-7"], ["highs=1e-7", "lp:highs=1e-3"]])
def test_make_figures_use_run_of_one_family_wins_wherever_it_is_given(make_figures, tmp_path, monkeypatch, use_run):
    rows = _run_figures(make_figures, monkeypatch, tmp_path / "figs", *_two_family_runs(tmp_path), "--tol-tag", "1e-4",
                        *(arg for value in use_run for arg in ("--use-run", value)))
    assert rows["source_run"][("lp", "1e-4", "highs_1e-4")] == "1e-3"


@pytest.mark.parametrize("use_run, message", [
    ("higs=1e-7", "--use-run higs=1e-7: no higs run in lp, sdp"),
    ("lp:higs=1e-7", "--use-run lp:higs=1e-7: no higs run in lp"),
])
def test_make_figures_refuses_a_use_run_solver_nobody_knows(make_figures, tmp_path, monkeypatch, use_run, message):
    runs = _two_family_runs(tmp_path)
    for plot in ("plot_profile", "plot_pair", "plot_geomean"):
        monkeypatch.setattr(make_figures, plot, lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(tmp_path / "figs"), *runs, "--no-size-lookup",
                                      "--use-run", use_run])
    with pytest.raises(SystemExit, match=f"^{message}$"):
        make_figures.main()
    # Excluded on the same command line, it is not expected.
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--exclude-solver", "higs"])
    make_figures.main()


@pytest.mark.parametrize("args", [["lps=run"], ["lp=run", "--use-run", "lps:highs=1e-7"]])
def test_make_figures_refuses_an_unknown_family(make_figures, tmp_path, monkeypatch, capsys, args):
    # Its rows would have no time limit, so none would be late.
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(tmp_path / "figs"), *args])
    with pytest.raises(SystemExit):
        make_figures.main()
    assert "unknown family lps" in capsys.readouterr().err


def _bar_order_run(run_dir: Path, solver_ids=("clarabel_1e-4", "piqp_1e-4", "highs_1e-4")) -> Path:
    """clarabel (the first of ``solver_ids``) solves 3 of 4 problems in 0.01 s
    each and fails the fourth; piqp and highs (the others) solve all 4, in
    100 s and 200 s each. clarabel has the lowest shifted geometric mean
    (about 21 s, its failure charged 900 s), piqp and highs the most solves."""
    fast, mid, slow = solver_ids
    rows = []
    for problem in ("a", "b", "c", "d"):
        clarabel = (status.TIME_LIMIT, 300.0) if problem == "d" else (status.OPTIMAL, 0.01)
        for solver_id, (row_status, seconds) in ((fast, clarabel), (mid, (status.OPTIMAL, 100.0)),
                                                 (slow, (status.OPTIMAL, 200.0))):
            rows.append(_sized({"dataset": "lp", "problem": problem, "solver_id": solver_id, "status": row_status,
                                "run_time_seconds": seconds}))
    return _write_run(run_dir, rows)


@pytest.mark.parametrize("options, expected", [
    ([], ["clarabel_1e-4", "piqp_1e-4", "highs_1e-4"]),
    (["--bar-order", "sgm"], ["clarabel_1e-4", "piqp_1e-4", "highs_1e-4"]),
    (["--bar-order", "rank"], ["piqp_1e-4", "highs_1e-4", "clarabel_1e-4"]),
], ids=["default", "sgm", "rank"])
def test_make_figures_bar_order(make_figures, tmp_path, monkeypatch, options, expected):
    # geomean_summary.csv lists each table's rows in the order of its bars, top first.
    run_dir = _bar_order_run(tmp_path / "run")
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"lp={run_dir}", "--no-size-lookup", *options])

    make_figures.main()

    summary = pd.read_csv(out_dir / "geomean_summary.csv")
    for subset in ("all", "largest"):
        assert list(summary.loc[summary["subset"] == subset, "solver_id"]) == expected, subset


def test_order_bars_keeps_the_given_order_of_solvers_equal_on_both_keys(make_figures):
    gm = pd.DataFrame({"solver_id": ["b", "a", "c"], "run_time_seconds": [2.0, 2.0, 1.0],
                       "success_count": [5, 5, 4]})
    assert list(make_figures.order_bars(gm, "rank")["solver_id"]) == ["b", "a", "c"]
    assert list(make_figures.order_bars(gm, "sgm")["solver_id"])[0] == "c"
    with pytest.raises(ValueError, match="bar order"):
        make_figures.order_bars(gm, "time")


def _capture_figures(monkeypatch) -> dict[str, dict]:
    """What each figure make_figures saves draws, by file name: its size and,
    per axes, the visible y tick labels (bold ones apart), bar lengths, texts,
    end labels (annotations), x label, x range, x ticks drawn, the bounds of
    the x axis line, and where its texts sit."""
    from matplotlib.figure import Figure
    from matplotlib.text import Annotation

    figures: dict[str, dict] = {}
    savefig = Figure.savefig

    def capture(fig, path, *args, **kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axes = []
        for ax in fig.axes:
            ticks = [t for t in ax.get_yticklabels() if t.get_visible()]
            box = ax.get_window_extent(renderer)
            ends = [t for t in ax.texts if isinstance(t, Annotation)]
            lo, hi = ax.get_xlim()
            axes.append({
                "xlim": (lo, hi),
                "xticks": [float(t) for t in ax.get_xticks() if lo <= t <= hi],
                "spine": ax.spines["bottom"].get_bounds(),
                "names": [t.get_text() for t in ticks],
                "bold": [t.get_text() for t in ticks if t.get_fontweight() == "bold"],
                "bars": [p.get_width() for p in ax.patches],
                "texts": [t.get_text() for t in ax.texts],
                "end_labels": [t.get_text() for t in ends],
                "ends_inside": all(box.x0 <= t.get_window_extent(renderer).x0
                                   and t.get_window_extent(renderer).x1 <= box.x1 for t in ends),
                "xlabel": ax.get_xlabel(),
                "xlabel_box": ax.xaxis.label.get_window_extent(renderer),
            })
        figures[Path(path).name] = {"size": tuple(float(v) for v in fig.get_size_inches()), "axes": axes}
        return savefig(fig, path, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    return figures


@pytest.mark.parametrize("bar_order, expected", [
    ("sgm", ["clarabel_1e-4", "scs_cpu_1e-4", "piqp_1e-4"]),
    ("rank", ["scs_cpu_1e-4", "piqp_1e-4", "clarabel_1e-4"]),
])
def test_make_figures_solved_panel_draws_the_solves_beside_the_times(make_figures, tmp_path, monkeypatch, bar_order,
                                                                     expected):
    # Restored after the test: main() sets them for the whole module.
    monkeypatch.setattr(make_figures, "SOLVED_PANEL", False)
    monkeypatch.setattr(make_figures, "BAR_ORDER", "sgm")
    run_dir = _bar_order_run(tmp_path / "run", ("clarabel_1e-4", "scs_cpu_1e-4", "piqp_1e-4"))
    plain_dir = tmp_path / "plain"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(plain_dir), f"lp={run_dir}", "--no-size-lookup",
                                      "--bar-order", bar_order])
    make_figures.main()
    figures = _capture_figures(monkeypatch)
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"lp={run_dir}", "--no-size-lookup",
                                      "--bar-order", bar_order, "--solved-panel", "--grid", str(out_dir / "grid.png")])

    make_figures.main()

    # The option changes the figures only.
    assert (out_dir / "geomean_summary.csv").read_bytes() == (plain_dir / "geomean_summary.csv").read_bytes()
    summary = pd.read_csv(out_dir / "geomean_summary.csv")
    for name, subset, n_axes in (("lp_1e-4_pair.png", "all", 3), ("lp_1e-4_pair_largest.png", "largest", 3),
                                 ("lp_1e-4_geomean.png", "all", 2), ("lp_1e-4_geomean_largest.png", "largest", 2),
                                 ("grid.png", "largest", 3)):
        figure = figures[name]
        assert len(figure["axes"]) == n_axes, name
        solves, times = figure["axes"][-2:]
        rows = summary[summary["subset"] == subset]
        assert list(rows["solver_id"]) == expected, name
        n_problems = 4
        # The solves panel carries the solver names, in bar order, SCS in bold.
        assert solves["names"] == [make_figures.solver_label(s) for s in expected], name
        assert solves["bold"] == ["SCS (CPU, MKL Pardiso)"], name
        assert solves["bars"] == list(rows["success_count"]), name
        assert solves["end_labels"] == [f"{k}/{n_problems}" for k in rows["success_count"]], name
        assert solves["end_labels"] == (["4/4", "4/4", "3/4"] if bar_order == "rank" else ["3/4", "4/4", "4/4"])
        # The times panel shares the rows: no names of its own, no solved text.
        assert times["names"] == [], name
        assert times["bars"] == pytest.approx(list(rows["run_time_seconds"])), name
        assert times["end_labels"] == [make_figures.seconds_label(v) for v in rows["run_time_seconds"]], name
        assert not any("solved" in text for text in times["texts"]), name
        # The solves panel's x range runs past the problems to fit the end
        # labels, but its ticks (whole numbers, from 0) and axis line stop at
        # them; the times panel's axis line is whole.
        assert solves["xlim"][1] > n_problems, name
        assert len(solves["xticks"]) > 1 and solves["xticks"][0] == 0, name
        assert all(t == int(t) and t <= n_problems for t in solves["xticks"]), name
        assert solves["spine"] == (0, n_problems), name
        assert times["spine"] is None, name
        compact = name != "lp_1e-4_geomean.png" and name != "lp_1e-4_geomean_largest.png"
        assert solves["xlabel"] == ("problems solved,\nhigher is better" if compact
                                    else "problems solved, higher is better"), name
        assert times["xlabel"] == ("shifted geometric mean solve time (s),\nlower is better" if compact else
                                   "shifted geometric mean of solve time (s),\nlower is better; failures charged 900 s")
        # Every end label is inside its panel, and the panels' x labels do not overlap.
        assert solves["ends_inside"] and times["ends_inside"], name
        assert not solves["xlabel_box"].overlaps(times["xlabel_box"]), name
    assert figures["lp_1e-4_pair.png"]["size"] == make_figures.SOLVED_PAIR_SIZE
    assert figures["grid.png"]["size"] == (make_figures.SOLVED_GRID_WIDTH, make_figures.SOLVED_GRID_ROW_HEIGHT)


def test_make_figures_bars_are_unchanged_without_solved_panel(make_figures, tmp_path, monkeypatch):
    monkeypatch.setattr(make_figures, "SOLVED_PANEL", False)
    monkeypatch.setattr(make_figures, "BAR_ORDER", "sgm")
    run_dir = _bar_order_run(tmp_path / "run", ("clarabel_1e-4", "scs_cpu_1e-4", "piqp_1e-4"))
    figures = _capture_figures(monkeypatch)
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"lp={run_dir}", "--no-size-lookup",
                                      "--grid", str(out_dir / "grid.png")])

    make_figures.main()

    assert make_figures.SOLVED_PANEL is False
    rows = pd.read_csv(out_dir / "geomean_summary.csv").query("subset == 'all'")
    for name, n_axes, size in (("lp_1e-4_pair.png", 2, (11.0, 3.6)), ("lp_1e-4_geomean.png", 1, (8.0, 0.42 * 3 + 1.6)),
                               ("grid.png", 2, (9.6, 3.5))):
        figure = figures[name]
        assert len(figure["axes"]) == n_axes, name
        assert figure["size"] == pytest.approx(size), name
        bars = figure["axes"][-1]
        # One bar panel: the time bars, each labelled with its time and, under it, its solves.
        assert bars["names"] == [make_figures.solver_label(s) for s in rows["solver_id"]], name
        assert bars["bars"] == pytest.approx(list(rows["run_time_seconds"])), name
        assert bars["end_labels"] == [], name
        assert bars["spine"] is None, name
        assert bars["texts"][0::2] == [make_figures.seconds_label(v) for v in rows["run_time_seconds"]], name
        assert bars["texts"][1::2] == [f"\n{k}/4 solved" for k in rows["success_count"]], name
    assert figures["lp_1e-4_pair.png"]["axes"][1]["xlabel"] == "shifted geometric mean solve time (s), lower is better"
    assert figures["lp_1e-4_geomean.png"]["axes"][0]["xlabel"] == (
        "shifted geometric mean of solve time (s), lower is better; failures charged 900 s")


def test_fit_end_labels_keeps_long_labels_inside_a_narrow_panel(make_figures, monkeypatch):
    # Two panels of about an inch each, whose end labels take up half a panel:
    # the x ranges grow past the bars until every label ends inside its axes.
    import matplotlib.pyplot as plt

    monkeypatch.setattr(make_figures, "SOLVED_PANEL", False)
    monkeypatch.setattr(make_figures, "BAR_ORDER", "rank")
    rows = []
    for i in range(6):
        for solver_id, solved in (("scs_cpu_1e-4", 6), ("clarabel_1e-4", 3)):
            rows.append({"dataset": "lp", "problem": f"p{i}", "solver_id": solver_id,
                         "status": status.OPTIMAL if i < solved else status.TIME_LIMIT, "run_time_seconds": 250.0})
    df = pd.DataFrame(rows)
    fig = plt.figure(figsize=(4.0, 2.0))
    ax_s, ax_t = make_figures.solved_axes(fig, fig.add_gridspec(1, 1)[0, 0])
    gm, panels = make_figures.draw_solved_and_time(ax_s, ax_t, df, "", compact=True, family="lp")
    make_figures.layout_bars(fig, panels)
    renderer = fig.canvas.get_renderer()
    try:
        assert list(gm["solver_id"]) == ["scs_cpu_1e-4", "clarabel_1e-4"]
        assert [panel.ax for panel in panels] == [ax_s, ax_t]
        for panel in panels:
            right = panel.ax.get_window_extent(renderer).x1
            assert all(label.get_window_extent(renderer).x1 <= right for label in panel.labels)
            assert panel.ax.get_xlim()[1] > max(label.xy[0] for label in panel.labels)
        assert ax_s.get_xlim()[1] > 6  # the solves panel spans every problem, and more for "6/6"
        # Its ticks and axis line stop at the number of problems.
        lo, hi = ax_s.get_xlim()
        ticks = [t for t in ax_s.get_xticks() if lo <= t <= hi]
        assert len(ticks) > 1 and ticks[0] == 0 and all(t == int(t) and t <= 6 for t in ticks)
        assert ax_s.spines["bottom"].get_bounds() == (0, 6)
        assert [label.get_text() for label in panels[0].labels] == ["6/6", "3/6"]
        assert [label.get_text() for label in panels[1].labels] == [
            make_figures.seconds_label(v) for v in gm["run_time_seconds"]]
    finally:
        plt.close(fig)


def test_solved_ticks_stop_at_the_number_of_problems(make_figures):
    # matplotlib's default ticks for the x range (0, 50, ..., 250 here), those
    # up to the number of problems ...
    ticks = make_figures.SolvedTicks(157)
    ticks.set_params(nbins=5)
    assert list(ticks.tick_values(0, 239.4)) == [0, 50, 100, 150]
    # ... or, where that leaves only 0 (0, 10, 20 here), 0 and that number.
    ticks = make_figures.SolvedTicks(6)
    ticks.set_params(nbins=1)
    assert list(ticks.tick_values(0, 10.5)) == [0, 6]


@pytest.mark.parametrize("lp_all", [False, True], ids=["default", "lp-all"])
def test_make_figures_lp_all_keeps_the_miplib_v1_only_instances(make_figures, tmp_path, monkeypatch, capsys,
                                                                 lp_all):
    run_dir = _write_run(tmp_path / "run", [
        _sized({"dataset": dataset, "problem": problem, "solver_id": "highs_1e-4", "status": status.OPTIMAL,
                "run_time_seconds": 1.0})
        for dataset, problem in (("netlib", "afiro"), ("miplib_relax", "air03"), ("miplib_relax", "n9-3"),
                                 ("miplib_relax", "toll-like"))
    ])
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"lp={run_dir}", "--no-size-lookup",
                                      *(["--lp-all"] if lp_all else [])])

    make_figures.main()

    n = 4 if lp_all else 2
    assert f"lp 1e-4: {n} problems" in capsys.readouterr().out
    summary = pd.read_csv(out_dir / "geomean_summary.csv")
    assert summary.loc[summary["subset"] == "all", "success_count"].tolist() == [n]
    # The option changes no other family's filters and leaves the defaults as they were.
    sdp = pd.DataFrame([{"dataset": "sdplib", "problem": p, "solver_id": "scs_cpu_1e-4"} for p in ("infp1", "truss1")])
    assert make_figures.family_rows(sdp, "sdp", lp_all=True)["problem"].tolist() == ["truss1"]
    assert make_figures.FAMILY_DROP_PROBLEMS["lp"] == set(make_figures.MIPLIB_V1_ONLY)


@pytest.mark.parametrize("family, title, solved", [
    ("infsdp", "SDPLIB infeasible SDPs", 2),
    ("infeas", "Netlib infeasible LPs", 1),
])
def test_make_figures_plots_sdplib_infeasible_sdps_at_the_sdp_limit(make_figures, tmp_path, monkeypatch, family,
                                                                     title, solved):
    # A certificate returned after 600 s is inside infsdp's 900 s limit (the
    # SDP family's) and late under the infeasible Netlib LPs' 300 s.
    expected = {"metadata.expected_status": status.EXPECT_INFEASIBLE}
    run_dir = _write_run(tmp_path / "run", [
        _sized({"dataset": "sdplib_infeasible", "problem": problem, "solver_id": "scs_cpu_1e-4",
                "status": status.PRIMAL_INFEASIBLE, "run_time_seconds": seconds, **expected})
        for problem, seconds in (("infp1", 1.0), ("infp2", 600.0))
    ])
    titles = []
    monkeypatch.setattr(make_figures, "plot_profile", lambda df, figure_title, path: titles.append(figure_title))
    out_dir = tmp_path / "figs"
    # Statuses as reported: the family's limit, not certificate checking, is under test.
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"{family}={run_dir}", "--no-size-lookup",
                                      "--unverified"])

    make_figures.main()

    assert titles[0] == f"{title}, tolerance 1e-4, 2 problems"
    summary = pd.read_csv(out_dir / "geomean_summary.csv")
    row = summary[summary["subset"] == "all"].iloc[0]
    assert row["success_count"] == solved
    assert row["max_value"] == make_figures.FAILURE_PENALTY_FACTOR * make_figures.FAMILY_LIMIT[family]


def test_family_titles_match_the_data_sets_the_figures_keep(make_figures, make_campaign):
    # The fallback title of a family named after its data sets is the title
    # its full data give, after the family drops datasets (the qp family's
    # said "and MPC QPs" while its figures drop MPC).
    for family in make_figures.FAMILY_NOUN:
        ids = [dataset["id"] for dataset in make_campaign.FAMILIES[family]]
        ids += sorted(make_figures.FAMILY_DROP_DATASETS.get(family, ()))
        df = pd.DataFrame({"dataset": ids, "problem": "p", "solver_id": "scs_cpu_1e-4"})
        kept = make_figures.family_rows(df, family)
        assert make_figures.sets_title(family, kept) == make_figures.FAMILY_TITLES[family], family


def _verified_run(run_dir: Path, rows: list[dict]) -> Path:
    """A raw (unverified) run with a manifest giving each solver's settings."""
    run_dir.mkdir(parents=True)
    with (run_dir / "results.jsonl").open("w") as handle:
        for record in rows:
            handle.write(json.dumps(record) + "\n")
    solvers = {
        "piqp_1e-4": {"solver": "piqp", "settings": {"eps_abs": 1e-4, "eps_rel": 1e-4}},
        "clarabel_1e-4": {"solver": "clarabel", "settings": {"tol_feas": 1e-4, "tol_gap_abs": 1e-4,
                                                             "tol_gap_rel": 1e-4}},
        "clarabel_1e-6": {"solver": "clarabel", "settings": {"tol_feas": 1e-6, "tol_gap_abs": 1e-6,
                                                             "tol_gap_rel": 1e-6}},
    }
    (run_dir / "manifest.json").write_text(json.dumps({"run_id": "run", "config": {
        "solvers": [{"id": key, **value} for key, value in solvers.items()]}}))
    return run_dir


def _residuals(worst):
    return {"kkt": {"form": "qp", "primal_res_rel": worst, "dual_res_rel": 1e-12, "duality_gap_rel": 1e-12,
                    "primal_obj_reported": 1.0}}


def test_make_figures_verifies_a_raw_run_before_the_late_rule(make_figures, tmp_path, monkeypatch, capsys):
    """Statuses are verified at load (10 x each solver's requested tolerance,
    promotion included) and the 1 % late rule applies after: a limit stop
    whose point passes counts, unless it came back after the limit."""
    limit = make_figures.FAMILY_LIMIT["qp"]
    run_dir = _verified_run(tmp_path / "run", [
        # claimed optimal, residual 5e-3 > 1e-3: demoted
        _sized({"dataset": "qp", "problem": "a", "solver_id": "piqp_1e-4", "status": status.OPTIMAL,
                "run_time_seconds": 1.0, **_residuals(5e-3)}),
        _sized({"dataset": "qp", "problem": "b", "solver_id": "piqp_1e-4", "status": status.OPTIMAL,
                "run_time_seconds": 1.0, **_residuals(1e-6)}),
        # a limit stop whose point passes: promoted
        _sized({"dataset": "qp", "problem": "a", "solver_id": "clarabel_1e-4", "status": status.MAX_ITER_REACHED,
                "run_time_seconds": 2.0, **_residuals(1e-6)}),
        # promoted too, but returned 30 s past the limit: late, a failure
        _sized({"dataset": "qp", "problem": "b", "solver_id": "clarabel_1e-4", "status": status.TIME_LIMIT,
                "run_time_seconds": limit + 30.0, **_residuals(1e-6)}),
    ])
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"qp={run_dir}", "--no-size-lookup"])

    make_figures.main()

    assert "Statuses are KKT-verified" in capsys.readouterr().out
    summary = pd.read_csv(out_dir / "geomean_summary.csv", dtype={"verify_tol": str})
    rows = summary[summary["subset"] == "all"].set_index("solver_id")
    assert rows["success_count"].to_dict() == {"piqp_1e-4": 1, "clarabel_1e-4": 1}
    assert list(summary.columns[-2:]) == ["verify_rule", "verify_tol"]
    assert set(rows["verify_rule"]) == {"10 x requested"}
    assert rows.loc["piqp_1e-4", "verify_tol"] == "0.001"
    verification = pd.read_csv(out_dir / "verification_summary.csv").set_index("solver_id")
    assert verification.loc["piqp_1e-4", "demoted"] == 1
    # both clarabel stops pass; the late one is counted as late, not promoted
    assert verification.loc["clarabel_1e-4", "promoted"] == 1
    assert verification.loc["clarabel_1e-4", "late"] == 1
    assert verification.loc["piqp_1e-4", "late"] == 0
    assert set(verification["family"]) == {"qp"}

    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(tmp_path / "raw"), f"qp={run_dir}",
                                      "--no-size-lookup", "--unverified"])
    make_figures.main()
    raw = pd.read_csv(tmp_path / "raw" / "geomean_summary.csv")
    raw_rows = raw[raw["subset"] == "all"].set_index("solver_id")
    assert raw_rows["success_count"].to_dict() == {"piqp_1e-4": 2, "clarabel_1e-4": 0}
    assert set(raw_rows["verify_rule"]) == {"unverified"}


def _swapped_series_run(run_dir: Path) -> Path:
    """clarabel_1e-6 and piqp_1e-4 with residuals of 1e-4: they pass 10 x the
    1e-4 tag (1e-3) and fail 10 x the 1e-6 tag (1e-5)."""
    limit = 300.0
    rows = [_sized({"dataset": "lp", "problem": problem, "solver_id": "clarabel_1e-4", "status": status.OPTIMAL,
                    "run_time_seconds": 10.0, **_residuals(1e-9)}) for problem in ("a", "b")]
    for problem in ("a", "b"):
        for solver_id in ("clarabel_1e-6", "piqp_1e-4"):
            rows.append(_sized({"dataset": "lp", "problem": problem, "solver_id": solver_id,
                                "status": status.OPTIMAL, "run_time_seconds": 1.0, **_residuals(1e-4)}))
    # a limit stop whose point passes at 1e-3, returned 30 s past the limit
    rows.append(_sized({"dataset": "lp", "problem": "c", "solver_id": "clarabel_1e-6", "status": status.TIME_LIMIT,
                        "run_time_seconds": limit + 30.0, **_residuals(1e-4)}))
    return _verified_run(run_dir, rows)


def _figure_summaries(make_figures, monkeypatch, out: Path, run_dir: Path, *options):
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out), f"lp={run_dir}", "--use-run", "clarabel=1e-6",
                                      "--use-run", "piqp=1e-4", "--no-size-lookup", *options])
    make_figures.main()
    summary = pd.read_csv(out / "geomean_summary.csv", dtype={"verify_tol": str, "tol": str, "source_run": str})
    summary = summary[summary["subset"] == "all"].set_index(["tol", "solver_id"])
    verification = pd.read_csv(out / "verification_summary.csv", dtype={"tol": str, "figure": str})
    return summary, verification


def test_make_figures_verifies_a_swapped_series_at_the_figures_tolerance(make_figures, tmp_path, monkeypatch):
    """A figure compares solvers at one accuracy: a series --use-run takes
    from another tolerance's run is held to 10 x the figure's tag, tighter or
    looser than its own run's, and the late rule still applies after."""
    run_dir = _swapped_series_run(tmp_path / "run")
    summary, verification = _figure_summaries(make_figures, monkeypatch, tmp_path / "figs", run_dir)

    # clarabel from its 1e-6 run in the 1e-4 figure: checked at 1e-3, not its own 1e-5
    clarabel = summary.loc[("1e-4", "clarabel_1e-4")]
    assert clarabel["source_run"] == "1e-6"
    assert clarabel["success_count"] == 2  # a and b; c passes but came back late
    assert clarabel["verify_tol"] == "0.001"
    assert clarabel["verify_rule"] == "10 x the figure's tolerance"
    # piqp from its 1e-4 run in the 1e-6 figure: checked at 1e-5, not its own 1e-3
    piqp = summary.loc[("1e-6", "piqp_1e-6")]
    assert piqp["source_run"] == "1e-4" and piqp["success_count"] == 0 and piqp["verify_tol"] == "1e-05"
    # each series in its own figure keeps 10 x what it requested
    assert summary.loc[("1e-4", "piqp_1e-4"), "success_count"] == 2
    assert summary.loc[("1e-4", "piqp_1e-4"), "verify_rule"] == "10 x requested"
    assert summary.loc[("1e-6", "clarabel_1e-6"), "success_count"] == 0
    assert summary.loc[("1e-6", "clarabel_1e-6"), "verify_tol"] == "1e-05"

    # verification_summary.csv counts the figure's verification of each swapped series
    swapped = verification[verification["figure"].notna()].set_index("figure")
    assert sorted(swapped.index) == ["1e-4", "1e-6"]
    at_1e4 = swapped.loc["1e-4"]
    assert at_1e4["solver_id"] == "clarabel_1e-6" and at_1e4["tol"] == "0.001" and at_1e4["source"] == "figure"
    assert (at_1e4["kept"], at_1e4["promoted"], at_1e4["late"]) == (2, 0, 1)
    assert at_1e4["verify_rule"] == "10 x the figure's tolerance"
    at_1e6 = swapped.loc["1e-6"]
    assert at_1e6["solver_id"] == "piqp_1e-4" and at_1e6["tol"] == "1e-05" and at_1e6["demoted"] == 2
    own = verification[verification["figure"].isna()].set_index("solver_id")
    assert own.loc["clarabel_1e-6", "tol"] == "1e-05" and own.loc["piqp_1e-4", "tol"] == "0.001"


def test_make_figures_verify_tol_holds_a_swapped_series_to_it(make_figures, tmp_path, monkeypatch):
    run_dir = _swapped_series_run(tmp_path / "run")
    summary, verification = _figure_summaries(make_figures, monkeypatch, tmp_path / "figs", run_dir,
                                              "--verify-tol", "1e-3")
    assert summary.loc[("1e-6", "piqp_1e-6"), "success_count"] == 2
    assert set(summary["verify_rule"]) == {"fixed 0.001"} and set(summary["verify_tol"]) == {"0.001"}
    assert verification["figure"].isna().all()


def test_make_figures_verifies_a_swapped_series_of_a_kkt_verify_copy_at_the_figures_tolerance(
        make_figures, tmp_path, monkeypatch):
    from solver_benchmarks.analysis.derive import kkt_verify

    run_dir = _swapped_series_run(tmp_path / "run")
    kkt_verify(run_dir, tmp_path / "copy")
    summary, _ = _figure_summaries(make_figures, monkeypatch, tmp_path / "figs", tmp_path / "copy")
    assert summary.loc[("1e-4", "clarabel_1e-4"), "success_count"] == 2
    assert summary.loc[("1e-6", "piqp_1e-6"), "success_count"] == 0
    assert summary.loc[("1e-6", "piqp_1e-6"), "verify_rule"] == "10 x the figure's tolerance"
    assert summary.loc[("1e-4", "piqp_1e-4"), "verify_rule"] == "recorded (10 x requested)"
    # a copy at one fixed tolerance already holds every series to it
    kkt_verify(run_dir, tmp_path / "fixed", tol=1e-3)
    fixed, verification = _figure_summaries(make_figures, monkeypatch, tmp_path / "figs_fixed", tmp_path / "fixed")
    assert fixed.loc[("1e-6", "piqp_1e-6"), "success_count"] == 2
    assert verification["figure"].isna().all()


def _family_settings_run(run_dir: Path) -> Path:
    """clarabel_1e-6, shown in the 1e-4 figure, with one row per setting a
    family's verification can change: a claimed optimum without residuals
    (--allow-missing), a certificate with cert_res 1e-4 (held to the
    figure's tolerance like solutions), an iteration-limited stop whose point
    passes at 1e-3 (promotion), and a claimed optimum with residual 5e-3
    (fails 10 x 1e-4, passes 100 x 1e-4: the slack)."""
    infeasible = {"metadata.expected_status": "infeasible"}

    def certificate(cert_res):
        return {"kkt": {"form": "cone", "certificate": "primal_infeasible", "bty": -1.0, "Aty_inf": cert_res,
                        "dual_cone_res": 0.0, "cert_res": cert_res, "cert_tol": 1e-3, "valid": True}}

    rows = []
    for problem in ("bare", "limit", "loose"):
        rows.append(_sized({"dataset": "lp", "problem": problem, "solver_id": "clarabel_1e-4",
                            "status": status.OPTIMAL, "run_time_seconds": 10.0, **_residuals(1e-9)}))
    rows.append(_sized({"dataset": "lp", "problem": "cert", "solver_id": "clarabel_1e-4",
                        "status": status.PRIMAL_INFEASIBLE, "run_time_seconds": 10.0, **certificate(1e-9),
                        **infeasible}))
    for problem, row_status, extra in (
        ("bare", status.OPTIMAL, {}),
        ("cert", status.PRIMAL_INFEASIBLE, {**certificate(1e-4), **infeasible}),
        ("limit", status.MAX_ITER_REACHED, _residuals(1e-4)),
        ("loose", status.OPTIMAL, _residuals(5e-3)),
    ):
        rows.append(_sized({"dataset": "lp", "problem": problem, "solver_id": "clarabel_1e-6", "status": row_status,
                            "run_time_seconds": 1.0, **extra}))
    return _verified_run(run_dir, rows)


def test_make_figures_verifies_a_swapped_series_with_the_familys_settings(make_figures, tmp_path, monkeypatch):
    """A series --use-run takes from another tolerance's run is verified at
    the figure's tag with the family's own settings: --allow-missing, and a
    bench kkt-verify copy's recorded slack and promotion; its certificates
    are held to the figure's tolerance like its solutions."""
    from solver_benchmarks.analysis.derive import kkt_verify

    run_dir = _family_settings_run(tmp_path / "run")

    def swapped(out, run, *options):
        summary, verification = _figure_summaries(make_figures, monkeypatch, out, run, *options)
        row = verification[verification["figure"] == "1e-4"].set_index("solver_id").loc["clarabel_1e-6"]
        counts = {column: int(row[column]) for column in ("kept", "demoted", "promoted", "no_residuals")}
        return summary.loc[("1e-4", "clarabel_1e-4")], counts, summary

    # default: the certificate passes 1e-3, the limit stop is promoted, the
    # bare claim and the 5e-3 point fail
    shown, counts, summary = swapped(tmp_path / "figs", run_dir)
    assert shown["success_count"] == 2 and shown["verify_tol"] == "0.001"
    assert counts == {"kept": 1, "demoted": 2, "promoted": 1, "no_residuals": 1}
    # in its own 1e-6 figure (1e-5) the certificate and the limit stop fail too
    assert summary.loc[("1e-6", "clarabel_1e-6"), "success_count"] == 0

    # --allow-missing keeps the claim without residuals
    shown, counts, _ = swapped(tmp_path / "figs_missing", run_dir, "--allow-missing")
    assert shown["success_count"] == 3
    assert counts == {"kept": 2, "demoted": 1, "promoted": 1, "no_residuals": 1}

    # a copy verified at slack 100, without promotion, missing residuals
    # tolerated: the series is held to 100 x 1e-4 the same way
    kkt_verify(run_dir, tmp_path / "copy", slack=100.0, promote=False, missing_is_failure=False)
    shown, counts, _ = swapped(tmp_path / "figs_copy", tmp_path / "copy")
    assert shown["success_count"] == 3  # bare, cert, loose; the limit stop is not promoted
    assert shown["verify_tol"] == "0.01" and shown["verify_rule"] == "100 x the figure's tolerance"
    assert counts == {"kept": 3, "demoted": 0, "promoted": 0, "no_residuals": 1}


def test_make_figures_verifies_only_the_rows_it_plots(make_figures, tmp_path, monkeypatch, capsys):
    # Solvers the figures leave out (excluded, or ids without a tolerance
    # tag) are not verified, so their tolerance need not be known.
    rows = [
        _sized({"dataset": "qp", "problem": "a", "solver_id": "piqp_1e-4", "status": status.OPTIMAL,
                "run_time_seconds": 1.0, **_residuals(1e-6)}),
        _sized({"dataset": "qp", "problem": "a", "solver_id": "mine_1e-4", "status": status.OPTIMAL,
                "run_time_seconds": 1.0, **_residuals(1e-6)}),
        _sized({"dataset": "qp", "problem": "a", "solver_id": "other", "status": status.OPTIMAL,
                "run_time_seconds": 1.0, **_residuals(1e-6)}),
    ]
    run_dir = _verified_run(tmp_path / "run", rows)
    out_dir = tmp_path / "figs"
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(out_dir), f"qp={run_dir}", "--no-size-lookup",
                                      "--exclude-solver", "mine"])
    make_figures.main()
    captured = capsys.readouterr()
    assert "left out solver ids without a tolerance tag: other" in captured.err
    summary = pd.read_csv(out_dir / "geomean_summary.csv")
    assert set(summary["solver_id"]) == {"piqp_1e-4"}
    verification = pd.read_csv(out_dir / "verification_summary.csv")
    assert set(verification["solver_id"]) == {"piqp_1e-4"}


def test_make_figures_says_at_what_a_swapped_series_was_verified(make_figures, tmp_path, monkeypatch, capsys):
    rows = []
    for solver_id in ("clarabel_1e-4", "clarabel_1e-6", "piqp_1e-4"):
        rows.append(_sized({"dataset": "lp", "problem": "a", "solver_id": solver_id, "status": status.OPTIMAL,
                            "run_time_seconds": 1.0, **_residuals(1e-9)}))
    run_dir = _verified_run(tmp_path / "run", rows)
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(tmp_path / "figs"), f"lp={run_dir}", "--tol-tag", "1e-4",
                                      "--use-run", "clarabel=1e-6", "--no-size-lookup"])
    make_figures.main()
    assert ("lp 1e-4: clarabel is shown from its 1e-6 run, verified at 0.001, 10 x the figure's tolerance "
            "(other series: 0.001)") in capsys.readouterr().out


@pytest.mark.parametrize("options", [["--verify-tol", "1e-3", "--requested-tol", "a=1e-4"],
                                     ["--verify-tol", "1e-3", "--tol-from-solver-id"],
                                     ["--unverified", "--allow-missing"]])
def test_make_figures_refuses_options_it_would_not_use(make_figures, tmp_path, monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(tmp_path / "figs"), f"qp={tmp_path}", *options])
    with pytest.raises(SystemExit, match="cannot be combined|would not be used"):
        make_figures.main()


def test_make_figures_reports_an_unknown_tolerance(make_figures, tmp_path, monkeypatch):
    run_dir = _write_run(tmp_path / "run", [
        _sized({"dataset": "qp", "problem": "a", "solver_id": "mine_1e-4", "status": status.OPTIMAL,
                "run_time_seconds": 1.0, **_residuals(1e-6)}),
    ])
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(tmp_path / "figs"), f"qp={run_dir}", "--no-size-lookup"])
    with pytest.raises(SystemExit, match="--tol-from-solver-id"):
        make_figures.main()
    monkeypatch.setattr(sys, "argv", ["make_figures.py", str(tmp_path / "figs"), f"qp={run_dir}", "--no-size-lookup",
                                      "--tol-from-solver-id"])
    make_figures.main()
    assert (tmp_path / "figs" / "geomean_summary.csv").exists()


@pytest.mark.parametrize("family", ["qp", "lp", "sdp", "lpbig", "infeas"])
def test_campaign_solver_settings_are_accepted_by_the_installed_adapters(make_campaign, repo_root, tmp_path,
                                                                          family):
    # load_run_config only parses the YAML; this runs each campaign variant
    # (CPU ones, on solvers installed here) so the adapters accept its settings.
    from solver_benchmarks.datasets import get_dataset
    from solver_benchmarks.solvers import get_solver

    if family == "sdp":
        problem = get_dataset("synthetic_cone")(repo_root=repo_root).load_problem("one_variable_cone_lp")
    else:
        name = "one_variable_eq" if family == "qp" else "one_variable_lp"
        problem = get_dataset("synthetic_qp")(repo_root=repo_root).load_problem(name)
    portable = _load_test_module("test_bundled_configs").PORTABLE_BACKENDS
    ran = []
    for variant in make_campaign.solver_variants(family, 1e-4, 300.0):
        solver_cls = get_solver(variant["solver"])
        if variant["gpu"] or not solver_cls.is_available():
            continue
        backend = variant["settings"].get("linear_solver")
        if backend not in portable.get(variant["solver"], {backend}):
            # A backend the extras install on some platforms only (QTQP's
            # pardiso through py-mkl-pardiso): run it where it is installed.
            module = PLATFORM_BACKEND_MODULES.get((variant["solver"], backend))
            if module is None or not _importable(module):
                continue
        out = tmp_path / variant["id"]
        out.mkdir()
        result = solver_cls(dict(variant["settings"])).solve(problem, out)
        assert result.status == status.OPTIMAL, (variant["id"], result.status, result.info)
        # The campaign's thread count goes to the adapters that can set it, and to no other.
        threads = variant["settings"].get("threads")
        assert result.info.get("threads") == threads, (variant["id"], result.info)
        assert "threads_ignored" not in result.info, (variant["id"], result.info)
        ran.append(variant["id"])
    if not ran:
        pytest.skip(f"no CPU solver of the {family} campaign is installed")


@pytest.mark.parametrize("family", ["qp", "lp", "lpbig"])
def test_campaign_cuopt_settings_are_accepted_by_the_cuopt_adapter(make_campaign, repo_root, fake_cuopt, tmp_path,
                                                                     family):
    # cuOpt needs a GPU, so the test above skips it. The fake, which like
    # cuOpt refuses a parameter name it does not know, takes every setting
    # the campaign gives cuOpt, its certificate tolerances included.
    from solver_benchmarks.datasets import get_dataset
    from solver_benchmarks.solvers import get_solver

    (variant,) = [v for v in make_campaign.solver_variants(family, 1e-4, 300.0) if v["solver"] == "cuopt"]
    name = "one_variable_eq" if family == "qp" else "one_variable_lp"
    problem = get_dataset("synthetic_qp")(repo_root=repo_root).load_problem(name)
    fake_cuopt.returns("Optimal", x=[1.0], y=[0.0], objective=1.0)

    get_solver("cuopt")(dict(variant["settings"])).solve(problem, tmp_path)

    assert fake_cuopt.optimality_tolerance == 1e-4
    # Its certificate tolerances at its 1e-10 default, the tighter of the two.
    for knob in make_campaign.CERTIFICATE_RULE["cuopt"]:
        assert fake_cuopt.parameters[knob] == 1e-10, knob
    assert fake_cuopt.parameters["infeasibility_detection"] is True
