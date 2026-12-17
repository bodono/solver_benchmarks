"""``run.worker_memory_limit_mb``: the cap on each solve's worker, and the row's record of it.

The worker caps its data segment (``RLIMIT_DATA``) before it loads the
problem (``apply``). Linux enforces the cap. Where it cannot be set (macOS 26
refuses ``setrlimit(RLIMIT_DATA, ...)`` with ``ValueError`` for any limit below
the process's virtual size, hundreds of GiB, so for every practical value;
Windows has no ``resource`` module) the rule is the same everywhere: the worker
writes one warning line to stderr and solves without the cap.

Either way the worker writes the outcome to ``STATE_FILE`` in the solve's
artifacts directory, and the runner puts it in the row as
``metadata.memory_limit`` (``row_record``), in rows it writes itself (a
timeout, a worker that died) too: ``{"requested_mb": N, "applied": true}``, or
``"applied": false`` and the ``reason``. Rows of a run without the cap have no
``metadata.memory_limit``. The record is not part of the resume signature, so
rows recorded before it existed resume as before. At the end of a run the
runner warns once how many of the run's solves did not apply the cap
(``not_applied_warning``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from solver_benchmarks.core.warmup import read_state

STATE_FILE = "memory_limit.json"


def apply(limit_mb: int) -> dict[str, Any]:
    """Cap this process's data segment at ``limit_mb`` MiB; the outcome as
    the row records it. A cap that cannot be set is not applied: one line on
    stderr says so and why, and the process carries on without it."""
    record: dict[str, Any] = {"requested_mb": int(limit_mb), "applied": False}
    try:
        import resource
    except ImportError:
        record["reason"] = "this platform has no resource module"
    else:
        limit_bytes = int(limit_mb) * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_DATA, (limit_bytes, limit_bytes))
        except (ValueError, OSError, OverflowError) as exc:
            record["reason"] = f"setrlimit(RLIMIT_DATA) raised {type(exc).__name__}: {exc}"
        else:
            record["applied"] = True
            return record
    print(
        f"worker: warning: run.worker_memory_limit_mb={int(limit_mb)} is not applied "
        f"({record['reason']}); solving without the requested limit",
        file=sys.stderr,
        flush=True,
    )
    return record


def row_record(limit_mb: int | None, path: Path) -> dict[str, Any] | None:
    """The row's ``metadata.memory_limit``: what the worker wrote to ``path``;
    None when the run sets no cap. No readable record there (the worker ended
    before writing it, the write failed, or it wrote something else) gives
    ``"applied": null`` with the reason."""
    if not limit_mb:
        return None
    state = read_state(path)
    if (
        state is not None
        and state.get("requested_mb") == int(limit_mb)
        and isinstance(state.get("applied"), bool)
    ):
        return state
    return {
        "requested_mb": int(limit_mb),
        "applied": None,
        "reason": "the worker left no record of whether the limit was applied",
    }


def not_applied_warning(limit_mb: int | None, solves: int, not_applied: int) -> str | None:
    """The run's warning about its solves that did not apply the cap: of
    ``solves`` rows with a ``metadata.memory_limit``, ``not_applied`` without
    ``"applied": true`` (false or null). None when the run sets no cap or
    every solve applied it."""
    if not limit_mb or not not_applied:
        return None
    return (
        f"run.worker_memory_limit_mb={int(limit_mb)} was not applied in {not_applied} of "
        f"{solves} solves of this run; metadata.memory_limit says why."
    )
