"""Run benchmark configs across externally managed Python environments."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from solver_benchmarks.core.atomic import atomic_write_text
from solver_benchmarks.core.config import (
    EnvironmentConfig,
    EnvironmentRunConfig,
    RunConfig,
    resolve_data_roots,
    resolve_output_dir,
)
from solver_benchmarks.core.runner import (
    RunDirLock,
    harness_import_roots,
    harness_pythonpath,
    refuse_to_change_warmup,
    refuse_to_rerun_into,
)
from solver_benchmarks.core.storage import ResultStore, make_run_id
from solver_benchmarks.datasets.base import default_repo_root


def run_environment_matrix(
    config: EnvironmentRunConfig,
    *,
    run_dir: Path | None = None,
    repo_root: Path | None = None,
    stream_output: bool = True,
    stream_solver_output: bool | None = None,
    source_config_path: Path | None = None,
) -> Path:
    repo_root = Path(repo_root).resolve() if repo_root else default_repo_root()
    if stream_solver_output is None:
        stream_solver_output = stream_output
    combined_config = replace(
        config.run,
        solvers=[
            solver
            for environment in config.environments
            for solver in environment.solvers
        ],
    )
    combined_config = resolve_output_dir(combined_config, repo_root)
    combined_config = replace(
        combined_config, datasets=resolve_data_roots(combined_config.datasets, repo_root)
    )
    if run_dir is None:
        env_name = (
            f"{combined_config.name}_env"
            if combined_config.name is not None
            else "environment_run"
        )
        named_config = replace(combined_config, name=env_name)
        run_dir = combined_config.output_dir / make_run_id(named_config)
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    previous_manifest_path = run_dir / PREVIOUS_MANIFEST_NAME
    with _locked(run_dir):
        # As in _run_benchmark, before ResultStore.create rewrites the manifest.
        if not combined_config.resume:
            refuse_to_rerun_into(run_dir, combined_config)
        previous_manifest = ResultStore.read_manifest(run_dir)
        refuse_to_change_warmup(run_dir, combined_config, previous_manifest)
        if previous_manifest is None:
            previous_manifest_path.unlink(missing_ok=True)
        else:
            atomic_write_text(previous_manifest_path, json.dumps(previous_manifest, indent=2))
        store = ResultStore.create(combined_config, run_dir=run_dir)
        store.results_parquet_path.unlink(missing_ok=True)
        if source_config_path is not None:
            store.copy_source_config(source_config_path, name="environment_config")

    if not harness_import_roots():
        print(
            "[bench env] no harness directory is handed to the environments "
            "(solver_benchmarks is not imported from a checkout or a PYTHONPATH "
            "directory): each environment runs the solver_benchmarks installed in it",
            file=sys.stderr,
        )
    failures: list[tuple[str, str]] = []
    for environment in config.environments:
        try:
            _install_environment(
                environment,
                repo_root=repo_root,
                stream_output=stream_output,
            )
        except (subprocess.CalledProcessError, OSError, KeyError, IndexError, ValueError) as exc:
            # OSError: the python or installer does not exist or cannot run.
            # KeyError/IndexError/ValueError: the command has stray braces.
            error = _describe_failure(exc)
            message = f"environment {environment.id} install failed: {error}"
            store.append_event(
                "error",
                "environment_install_failed",
                environment_id=environment.id,
                returncode=getattr(exc, "returncode", None),
                error=error,
            )
            print(f"[bench env] {message}", file=sys.stderr)
            failures.append((environment.id, "install"))
            continue
        child_config = replace(combined_config, solvers=environment.solvers)
        child_path = run_dir / f"{environment.id}_config.json"
        child_path.write_text(
            json.dumps(child_config.to_manifest(), indent=2, default=str)
        )
        # The environment's interpreter and installed solver packages run
        # this harness's code: -P keeps the data root (the working
        # directory) off sys.path and _run_child puts the harness first on
        # PYTHONPATH.
        cmd = [
            environment.python,
            "-P",
            "-m",
            "solver_benchmarks.cli",
            "run",
            str(child_path),
            "--run-dir",
            str(run_dir),
            "--repo-root",
            str(repo_root),
            "--environment-id",
            environment.id,
            "--environment-metadata",
            json.dumps(environment.metadata, sort_keys=True),
        ]
        if not stream_solver_output:
            cmd.append("--no-stream-output")
        if stream_output:
            print(f"[bench env] running {environment.id}: {' '.join(cmd)}", file=sys.stderr)
        try:
            _run_child(cmd, cwd=repo_root, env={PREVIOUS_MANIFEST_ENV: str(previous_manifest_path)})
        except (subprocess.CalledProcessError, OSError) as exc:
            # OSError: a mistyped `python:` or a venv that does not exist yet.
            error = _describe_failure(exc)
            message = f"environment {environment.id} run failed: {error}"
            store.append_event(
                "error",
                "environment_run_failed",
                environment_id=environment.id,
                returncode=getattr(exc, "returncode", None),
                error=error,
            )
            print(f"[bench env] {message}", file=sys.stderr)
            failures.append((environment.id, "run"))
        finally:
            _write_combined_manifest(
                store,
                combined_config,
                complete=not failures and environment is config.environments[-1],
            )
    if failures:
        # Surface any per-environment failures as a single error after
        # the matrix has finished, so the partial results are still
        # written to disk and inspectable.
        labels = ", ".join(f"{env_id} ({phase})" for env_id, phase in failures)
        raise RuntimeError(f"environment matrix had failures: {labels}")
    return run_dir


@contextmanager
def _locked(run_dir: Path) -> Iterator[None]:
    """Hold the run directory's lock. Each environment's `bench run` takes it
    itself, so this process holds it only around its own writes."""
    lock = RunDirLock()
    lock.acquire(run_dir)
    try:
        yield
    finally:
        lock.release()


def _write_combined_manifest(store: ResultStore, config: RunConfig, *, complete: bool) -> None:
    """Put back the whole matrix's manifest after an environment's run wrote
    its own, and remove its results.parquet unless the matrix is ``complete``:
    the file marks a run whose every solve is done."""
    try:
        with _locked(store.run_dir):
            store.write_manifest(config)
            if not complete:
                store.results_parquet_path.unlink(missing_ok=True)
    except RuntimeError as exc:
        # Another run took the directory between two environments: the
        # manifest is that run's now.
        print(f"[bench env] manifest not updated: {exc}", file=sys.stderr)


# How long a child `bench run` gets to kill its workers after a SIGTERM
# before it is killed itself.
_CHILD_SHUTDOWN_SECONDS = 10.0
# Tells a child `bench run` which matrix runner started it, so that it stops
# when that runner dies (see cli.run_cmd).
MATRIX_RUNNER_PID_ENV = "SOLVER_BENCHMARKS_MATRIX_RUNNER_PID"
# The manifest as the matrix found it, saved because the environments' runs
# start after it is rewritten and compare recorded rows with it; the variable
# names the file for them. A variable, not an option: an environment may run
# an older solver_benchmarks, which would refuse the option.
PREVIOUS_MANIFEST_NAME = "previous_manifest.json"
PREVIOUS_MANIFEST_ENV = "SOLVER_BENCHMARKS_PREVIOUS_MANIFEST"


def _run_child(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    """Run one environment's ``bench run`` like ``subprocess.run(check=True)``.

    If this process is interrupted (Ctrl+C, or the SIGTERM handler's
    SystemExit) while the child runs, the child is asked to stop with
    SIGTERM and given time to kill its workers, which run in their own
    sessions; ``subprocess.run`` would SIGKILL it at once and leave them
    solving with no time limit. It is killed only if it does not exit in
    time. The child also gets this process's pid in its environment, so that
    it stops the same way if this process is killed outright, and the
    directories this process imports the harness from first on its
    PYTHONPATH (see runner.harness_pythonpath), and the variables in ``env``.
    """
    env = {**os.environ, **(env or {}), MATRIX_RUNNER_PID_ENV: str(os.getpid())}
    pythonpath = harness_pythonpath(os.environ.get("PYTHONPATH"))
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    else:
        # Separators only would put the data root (the working directory)
        # on the child's sys.path.
        env.pop("PYTHONPATH", None)
    process = subprocess.Popen(cmd, cwd=cwd, env=env)
    try:
        returncode = process.wait()
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=_CHILD_SHUTDOWN_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, cmd)


def _describe_failure(exc: BaseException) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        return f"{' '.join(map(str, exc.cmd))} -> exit {exc.returncode}"
    return f"{type(exc).__name__}: {exc}"


def _install_environment(
    environment: EnvironmentConfig,
    *,
    repo_root: Path,
    stream_output: bool,
) -> None:
    for command in environment.install:
        # Tokenize first, then substitute, so a python path or repository root
        # with a space or a quote stays one argument.
        cmd = [
            token.format(python=environment.python, repo_root=repo_root)
            for token in shlex.split(command)
        ]
        if stream_output:
            print(f"[bench env] install {environment.id}: {shlex.join(cmd)}", file=sys.stderr)
        subprocess.run(cmd, cwd=repo_root, check=True)
