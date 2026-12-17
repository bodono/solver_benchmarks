"""``run.worker_memory_limit_mb`` caps each solve's worker with RLIMIT_DATA.

The option goes from the config into the worker payload, and the worker
sets the limit before it loads the problem. Linux enforces it: a solve that
needs more memory than the cap fails, and its row is a ``worker_error``.
Where the cap cannot be set (``setrlimit`` raises, as on macOS 26; there is
no ``resource`` module, as on Windows) the worker says so in one line on
stderr and solves without it. Every row a worker ran records in
``metadata.memory_limit`` whether the cap was applied (core/memory_limit.py),
and the run ends with one warning counting its solves that did not apply it.

The module imports without ``resource`` (Windows): the tests that patch
``resource.setrlimit`` skip there, and the simulation of a platform without
it runs everywhere.
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from solver_benchmarks import worker
from solver_benchmarks.analysis.load import load_results
from solver_benchmarks.core import memory_limit, runner, status, warmup
from solver_benchmarks.core.config import parse_run_config
from solver_benchmarks.core.runner import run_benchmark
from solver_benchmarks.solvers import get_solver

try:
    import resource
except ImportError:  # Windows
    HAVE_RESOURCE = False
else:
    HAVE_RESOURCE = True

needs_resource = pytest.mark.skipif(
    not HAVE_RESOURCE, reason="no resource module on this platform: setrlimit cannot be patched"
)

REFUSAL = "current limit exceeds maximum limit"  # macOS 26's ValueError
LEFT_NO_RECORD = "the worker left no record of whether the limit was applied"


def _config(tmp_path: Path, limit_mb, problems=("one_variable_lp",)):
    return parse_run_config({
        "run": {
            "dataset": "synthetic_qp",
            "include": list(problems),
            "output_dir": str(tmp_path / "runs"),
            "timeout_seconds": 60,
            "worker_memory_limit_mb": limit_mb,
            "resume": True,
        },
        "solvers": [{"id": "clarabel", "solver": "clarabel", "settings": {"verbose": False}}],
    })


def _require_clarabel():
    if not get_solver("clarabel").is_available():
        pytest.skip("clarabel is not installed")


def _rows(store) -> list[dict]:
    return [json.loads(line) for line in store.results_jsonl_path.read_text().splitlines() if line.strip()]


def _refuse_setrlimit(monkeypatch):
    def refuse(kind, limits):
        raise ValueError(REFUSAL)

    monkeypatch.setattr(resource, "setrlimit", refuse)


def _remove_resource_module(monkeypatch):
    # ``import resource`` then raises ImportError, as on Windows.
    monkeypatch.setitem(sys.modules, "resource", None)


_CANNOT_APPLY = {
    "setrlimit refused": (_refuse_setrlimit, f"setrlimit(RLIMIT_DATA) raised ValueError: {REFUSAL}"),
    "no resource module": (_remove_resource_module, "this platform has no resource module"),
}
# The cases as test parameters: refusing setrlimit needs the resource module.
CANNOT_APPLY_CASES = [
    pytest.param("setrlimit refused", marks=needs_resource),
    "no resource module",
]


def _warnings(text: str) -> list[str]:
    return [line for line in text.splitlines() if "worker_memory_limit_mb" in line]


def _run_warnings(store) -> list[dict]:
    """The run's warning events about the memory limit."""
    events = [json.loads(line) for line in store.events_path.read_text().splitlines() if line.strip()]
    return [
        event for event in events
        if event["level"] == "warning" and "worker_memory_limit_mb" in event["message"]
    ]


# --- the worker ------------------------------------------------------------------


@needs_resource
def test_apply_sets_rlimit_data(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(resource, "setrlimit", lambda kind, limits: calls.append((kind, limits)))

    record = memory_limit.apply(64)

    assert calls == [(resource.RLIMIT_DATA, (64 * 1024 * 1024, 64 * 1024 * 1024))]
    assert record == {"requested_mb": 64, "applied": True}
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "error",
    [
        ValueError(REFUSAL),
        OSError(1, "Operation not permitted"),
        OverflowError("Python int too large to convert to C long"),
    ],
    ids=["ValueError", "OSError", "OverflowError"],
)
@needs_resource
def test_a_refused_limit_is_not_applied_and_one_line_says_why(monkeypatch, capsys, error):
    def refuse(kind, limits):
        raise error

    monkeypatch.setattr(resource, "setrlimit", refuse)

    record = memory_limit.apply(64)

    reason = f"setrlimit(RLIMIT_DATA) raised {type(error).__name__}: {error}"
    assert record == {"requested_mb": 64, "applied": False, "reason": reason}
    assert capsys.readouterr().err == (
        f"worker: warning: run.worker_memory_limit_mb=64 is not applied ({reason}); "
        "solving without the requested limit\n"
    )


def test_without_a_resource_module_the_limit_is_not_applied(monkeypatch, capsys):
    _remove_resource_module(monkeypatch)

    record = memory_limit.apply(64)

    assert record == {
        "requested_mb": 64, "applied": False, "reason": "this platform has no resource module",
    }
    (line,) = _warnings(capsys.readouterr().err)
    assert "not applied (this platform has no resource module)" in line


def test_worker_applies_the_payload_limit_before_solving(tmp_path, monkeypatch):
    order = []
    monkeypatch.setattr(
        worker, "_limit_memory", lambda limit, artifacts_dir: order.append(("limit", limit, artifacts_dir))
    )

    class _Result:
        def to_record(self):
            return {}

    def fake_run_payload(payload):
        order.append(("solve", payload["problem"]))
        return _Result()

    monkeypatch.setattr(worker, "run_payload", fake_run_payload)
    payload = tmp_path / "payload.json"
    payload.write_text(json.dumps({"memory_limit_mb": 256, "problem": "p", "artifacts_dir": str(tmp_path)}))

    assert worker.main(["--payload", str(payload)]) == 0
    assert order == [("limit", 256, tmp_path), ("solve", "p")]


@pytest.mark.parametrize("cannot_apply", CANNOT_APPLY_CASES)
def test_the_worker_records_a_limit_it_cannot_apply_for_the_runner(tmp_path, monkeypatch, capsys, cannot_apply):
    simulate, reason = _CANNOT_APPLY[cannot_apply]
    simulate(monkeypatch)

    worker._limit_memory(256, tmp_path)

    assert warmup.read_state(tmp_path / memory_limit.STATE_FILE) == {
        "requested_mb": 256, "applied": False, "reason": reason,
    }
    assert len(_warnings(capsys.readouterr().err)) == 1


# --- the row ---------------------------------------------------------------------


class _InProcessWorker:
    """``runner._run_subprocess`` running the real worker (``worker.main``) in
    this process, its stderr going to the solve's stderr.log. Only for tests
    that stop the cap from being set: applied here, it would cap pytest."""

    def __init__(self):
        self.calls = 0

    def __call__(self, cmd, *, stdout_path, stderr_path, **_ignored):
        self.calls += 1
        stdout_path.write_text("")
        with open(stderr_path, "w") as err, contextlib.redirect_stderr(err):
            code = worker.main(cmd[-2:])
        return SimpleNamespace(returncode=code, stderr=stderr_path.read_text(), timed_out=False)


@pytest.mark.parametrize("cannot_apply", CANNOT_APPLY_CASES)
def test_a_limit_that_cannot_be_applied_still_solves_and_the_row_says_why(
    tmp_path, repo_root, monkeypatch, cannot_apply
):
    _require_clarabel()
    simulate, reason = _CANNOT_APPLY[cannot_apply]
    simulate(monkeypatch)
    monkeypatch.setattr(runner, "_run_subprocess", _InProcessWorker())

    store = run_benchmark(_config(tmp_path, 8192), repo_root=repo_root)

    (row,) = _rows(store)
    assert row["status"] == status.OPTIMAL, row
    assert row["metadata"]["memory_limit"] == {"requested_mb": 8192, "applied": False, "reason": reason}
    (line,) = _warnings((Path(row["artifact_dir"]) / "stderr.log").read_text())
    assert f"not applied ({reason})" in line


@pytest.mark.parametrize("ending", ["killed", "timed out"])
@needs_resource
def test_a_row_the_runner_writes_itself_records_the_workers_outcome(
    tmp_path, repo_root, monkeypatch, ending
):
    _require_clarabel()
    _refuse_setrlimit(monkeypatch)

    def worker_that_ends_without_a_result(cmd, *, stdout_path, stderr_path, **_ignored):
        payload = json.loads(Path(cmd[-1]).read_text())
        with open(stderr_path, "w") as err, contextlib.redirect_stderr(err):
            worker._limit_memory(payload["memory_limit_mb"], Path(payload["artifacts_dir"]))
        stdout_path.write_text("")
        return SimpleNamespace(
            returncode=-9, stderr=stderr_path.read_text(), timed_out=ending == "timed out"
        )

    monkeypatch.setattr(runner, "_run_subprocess", worker_that_ends_without_a_result)

    store = run_benchmark(_config(tmp_path, 8192), repo_root=repo_root)

    (row,) = _rows(store)
    assert row["status"] == (status.TIME_LIMIT if ending == "timed out" else status.WORKER_ERROR)
    assert row["metadata"]["memory_limit"] == {
        "requested_mb": 8192,
        "applied": False,
        "reason": f"setrlimit(RLIMIT_DATA) raised ValueError: {REFUSAL}",
    }


def test_row_record_without_a_readable_record_is_unknown(tmp_path):
    path = tmp_path / memory_limit.STATE_FILE
    unknown = {"requested_mb": 8192, "applied": None, "reason": LEFT_NO_RECORD}

    assert memory_limit.row_record(8192, path) == unknown
    path.write_text("{not json")
    assert memory_limit.row_record(8192, path) == unknown
    path.write_text(json.dumps({"requested_mb": 4096, "applied": True}))  # another limit's
    assert memory_limit.row_record(8192, path) == unknown
    assert memory_limit.row_record(None, path) is None


@pytest.mark.parametrize("ending", ["killed", "solved"])
def test_a_worker_that_left_no_record_gives_an_unknown_outcome(tmp_path, repo_root, monkeypatch, ending):
    """Killed before it wrote the record, or solved after the write failed
    (``warmup.write_state`` ignores a failed write): the outcome is unknown."""
    _require_clarabel()
    if ending == "killed":
        monkeypatch.setattr(
            runner,
            "_run_subprocess",
            lambda cmd, *, stdout_path, stderr_path, **_: SimpleNamespace(returncode=-9, stderr="", timed_out=False),
        )
    else:
        _remove_resource_module(monkeypatch)  # the in-process worker must not cap pytest
        write_state = warmup.write_state

        def write_fails_for_the_record(path, state):
            if path is None or path.name != memory_limit.STATE_FILE:
                write_state(path, state)

        monkeypatch.setattr(warmup, "write_state", write_fails_for_the_record)
        monkeypatch.setattr(runner, "_run_subprocess", _InProcessWorker())

    store = run_benchmark(_config(tmp_path, 8192), repo_root=repo_root)

    (row,) = _rows(store)
    assert row["status"] == (status.WORKER_ERROR if ending == "killed" else status.OPTIMAL), row
    assert row["metadata"]["memory_limit"] == {"requested_mb": 8192, "applied": None, "reason": LEFT_NO_RECORD}


def test_rows_of_a_run_without_the_limit_have_no_record(tmp_path, repo_root, fake_worker):
    _require_clarabel()

    store = run_benchmark(_config(tmp_path, None), repo_root=repo_root)

    (row,) = _rows(store)
    assert "memory_limit" not in row["metadata"]


def test_a_resume_keeps_rows_with_and_without_the_record(tmp_path, repo_root, monkeypatch, fake_worker):
    """The record is not in the resume signature: a resume neither reruns nor
    supersedes rows because of it, and rows recorded before it existed (or
    without the limit) count as complete, as the limit itself always has."""
    _require_clarabel()

    def applying_worker(cmd, **kwargs):
        payload = json.loads(Path(cmd[-1]).read_text())
        if payload.get("memory_limit_mb"):
            warmup.write_state(
                Path(payload["artifacts_dir"]) / memory_limit.STATE_FILE,
                {"requested_mb": payload["memory_limit_mb"], "applied": True},
            )
        return fake_worker(cmd, **kwargs)

    monkeypatch.setattr(runner, "_run_subprocess", applying_worker)
    config = _config(tmp_path, 8192)
    store = run_benchmark(config, repo_root=repo_root)
    (row,) = _rows(store)
    assert row["metadata"]["memory_limit"] == {"requested_mb": 8192, "applied": True}

    run_benchmark(config, run_dir=store.run_dir, repo_root=repo_root)
    assert len(fake_worker.calls) == 1

    # As a row recorded before the record existed.
    del row["metadata"]["memory_limit"]
    store.results_jsonl_path.write_text(json.dumps(row) + "\n")
    for limit_mb in (8192, None, 4096):
        run_benchmark(_config(tmp_path, limit_mb), run_dir=store.run_dir, repo_root=repo_root)
    assert len(fake_worker.calls) == 1
    assert _rows(store) == [row]
    assert not (Path(store.run_dir) / "results.superseded.jsonl").exists()


# --- the run's warning -------------------------------------------------------------


@pytest.mark.parametrize("cannot_apply", CANNOT_APPLY_CASES)
def test_the_run_warns_once_when_its_solves_did_not_apply_the_limit(
    tmp_path, repo_root, monkeypatch, capsys, cannot_apply
):
    _require_clarabel()
    simulate, _reason = _CANNOT_APPLY[cannot_apply]
    simulate(monkeypatch)
    monkeypatch.setattr(runner, "_run_subprocess", _InProcessWorker())
    config = _config(tmp_path, 8192, problems=("one_variable_lp", "one_variable_eq"))

    store = run_benchmark(config, repo_root=repo_root, stream_output=True)

    message = (
        "run.worker_memory_limit_mb=8192 was not applied in 2 of 2 solves of this run; "
        "metadata.memory_limit says why."
    )
    (warning,) = _run_warnings(store)
    assert warning["message"] == message
    assert warning["memory_limit_mb"] == 8192
    assert warning["memory_limit_counts"] == {"solves": 2, "not_applied": 2}
    assert _warnings(capsys.readouterr().err) == [f"[bench] warning: {message}"]


def _worker_recording(fake_worker, applied_by_problem: dict):
    """``fake_worker`` writing the memory limit's record as the worker would:
    ``applied`` per problem, or no record for a problem mapped to None."""

    def run(cmd, **kwargs):
        payload = json.loads(Path(cmd[-1]).read_text())
        applied = applied_by_problem[payload["problem"]]
        if payload.get("memory_limit_mb") and applied is not None:
            record = {"requested_mb": payload["memory_limit_mb"], "applied": applied}
            if not applied:
                record["reason"] = "refused"
            warmup.write_state(Path(payload["artifacts_dir"]) / memory_limit.STATE_FILE, record)
        return fake_worker(cmd, **kwargs)

    return run


def test_the_run_warning_counts_unknown_outcomes_and_not_applied_solves(
    tmp_path, repo_root, monkeypatch, fake_worker, capsys
):
    """K of M: a solve that applied the cap is not counted; one whose worker
    left no record (applied null) is."""
    _require_clarabel()
    monkeypatch.setattr(
        runner, "_run_subprocess",
        _worker_recording(fake_worker, {"one_variable_lp": True, "one_variable_eq": None}),
    )
    config = _config(tmp_path, 8192, problems=("one_variable_lp", "one_variable_eq"))

    store = run_benchmark(config, repo_root=repo_root, stream_output=True)

    (warning,) = _run_warnings(store)
    assert warning["message"].startswith("run.worker_memory_limit_mb=8192 was not applied in 1 of 2 solves")
    assert warning["memory_limit_counts"] == {"solves": 2, "not_applied": 1}
    assert len(_warnings(capsys.readouterr().err)) == 1


@pytest.mark.parametrize("limit_mb", [8192, None], ids=["applied", "unset"])
def test_no_run_warning_when_every_solve_applied_the_limit_or_it_is_unset(
    tmp_path, repo_root, monkeypatch, fake_worker, capsys, limit_mb
):
    _require_clarabel()
    monkeypatch.setattr(
        runner, "_run_subprocess",
        _worker_recording(fake_worker, {"one_variable_lp": True, "one_variable_eq": True}),
    )
    config = _config(tmp_path, limit_mb, problems=("one_variable_lp", "one_variable_eq"))

    store = run_benchmark(config, repo_root=repo_root, stream_output=True)

    assert len(fake_worker.calls) == 2
    assert _run_warnings(store) == []
    assert _warnings(capsys.readouterr().err) == []


def test_the_run_warning_does_not_count_rows_a_resume_kept(tmp_path, repo_root, monkeypatch, fake_worker):
    _require_clarabel()
    monkeypatch.setattr(
        runner, "_run_subprocess",
        _worker_recording(fake_worker, {"one_variable_lp": False, "one_variable_eq": False}),
    )
    config = _config(tmp_path, 8192, problems=("one_variable_lp", "one_variable_eq"))
    store = run_benchmark(config, repo_root=repo_root)
    (first,) = _run_warnings(store)
    assert first["memory_limit_counts"] == {"solves": 2, "not_applied": 2}

    # Nothing left to solve: no warning about the kept rows.
    run_benchmark(config, run_dir=store.run_dir, repo_root=repo_root)
    assert len(fake_worker.calls) == 2
    assert _run_warnings(store) == [first]

    # One row dropped: the resume solves that problem again and counts it alone.
    kept, dropped = _rows(store)
    store.results_jsonl_path.write_text(json.dumps(kept) + "\n")
    run_benchmark(config, run_dir=store.run_dir, repo_root=repo_root)
    assert fake_worker.problems[2:] == [dropped["problem"]]
    _, last = _run_warnings(store)
    assert last["message"].startswith("run.worker_memory_limit_mb=8192 was not applied in 1 of 1 solves")
    assert last["memory_limit_counts"] == {"solves": 1, "not_applied": 1}


# --- real workers ----------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux enforces RLIMIT_DATA for all allocations")
def test_a_worker_over_its_memory_limit_is_a_worker_error(tmp_path, repo_root):
    _require_clarabel()
    store = run_benchmark(_config(tmp_path, 1), repo_root=repo_root)
    (row,) = load_results(store.run_dir).to_dict("records")
    payload = json.loads(next(Path(store.run_dir).rglob("payload.json")).read_text())

    assert payload["memory_limit_mb"] == 1
    assert row["status"] == status.WORKER_ERROR, row


def test_a_generous_memory_limit_lets_the_solve_finish(tmp_path, repo_root):
    """Applied (Linux) or not (macOS 26 refuses it), the solve finishes, and
    the row and the worker's stderr agree on which."""
    _require_clarabel()
    store = run_benchmark(_config(tmp_path, 8192), repo_root=repo_root)
    (row,) = load_results(store.run_dir).to_dict("records")

    assert row["status"] == status.OPTIMAL, row
    (recorded,) = _rows(store)
    record = recorded["metadata"]["memory_limit"]
    assert record["requested_mb"] == 8192
    assert isinstance(record["applied"], bool), record
    warnings = _warnings((Path(recorded["artifact_dir"]) / "stderr.log").read_text())
    if record["applied"]:
        assert "reason" not in record and warnings == []
    else:
        assert record["reason"] and len(warnings) == 1 and record["reason"] in warnings[0]
    if sys.platform == "linux":
        assert record["applied"] is True


@pytest.mark.parametrize("limit_mb", [0, -1, True, 1.5])
def test_config_rejects_a_limit_that_is_not_a_positive_integer(tmp_path, limit_mb):
    with pytest.raises(ValueError, match="integer >= 1"):
        _config(tmp_path, limit_mb)


def test_config_rejects_a_limit_python_cannot_pass_to_setrlimit(tmp_path):
    # 2**43 MiB is 2**63 bytes, which Python 3.11 and 3.12 pass to setrlimit
    # through a signed C long: OverflowError in every worker.
    with pytest.raises(ValueError, match="below 2\\*\\*43"):
        _config(tmp_path, 2**43)
    assert _config(tmp_path, 2**43 - 1).worker_memory_limit_mb == 2**43 - 1
