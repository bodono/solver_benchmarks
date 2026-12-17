"""``run.worker_memory_limit_mb`` caps each solve's worker with RLIMIT_DATA.

The option goes from the config into the worker payload, and the worker
sets the limit before it loads the problem. Linux enforces it: a solve that
needs more memory than the cap fails, and its row is a ``worker_error``.
Where the cap cannot be set (``setrlimit`` raises, as on macOS 26; there is
no ``resource`` module, as on Windows) the worker says so in one line on
stderr and solves without it. Every row a worker ran records in
``metadata.memory_limit`` whether the cap was applied (core/memory_limit.py).
"""

from __future__ import annotations

import contextlib
import json
import resource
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

REFUSAL = "current limit exceeds maximum limit"  # macOS 26's ValueError


def _config(tmp_path: Path, limit_mb):
    return parse_run_config({
        "run": {
            "dataset": "synthetic_qp",
            "include": ["one_variable_lp"],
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


def _warnings(text: str) -> list[str]:
    return [line for line in text.splitlines() if "worker_memory_limit_mb" in line]


# --- the worker ------------------------------------------------------------------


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


@pytest.mark.parametrize("cannot_apply", list(_CANNOT_APPLY))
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


@pytest.mark.parametrize("cannot_apply", list(_CANNOT_APPLY))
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


def test_a_worker_that_left_no_record_gives_an_unknown_outcome(tmp_path, repo_root, monkeypatch):
    _require_clarabel()
    monkeypatch.setattr(
        runner,
        "_run_subprocess",
        lambda cmd, *, stdout_path, stderr_path, **_: SimpleNamespace(returncode=-9, stderr="", timed_out=False),
    )

    store = run_benchmark(_config(tmp_path, 8192), repo_root=repo_root)

    (row,) = _rows(store)
    assert row["status"] == status.WORKER_ERROR
    assert row["metadata"]["memory_limit"] == {
        "requested_mb": 8192,
        "applied": None,
        "reason": "the worker ended before it recorded whether the limit was applied",
    }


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
