"""When the worker starts its solve, so that the runner's deadline counts from then.

The runner kills a worker that is still running at its deadline: the time
limit plus a grace (``runner._subprocess_timeout``). What a worker does
before the solve (interpreter start, imports, loading the problem, building
the adapter, the warm-up) is not the solver's time, and on a large problem it
is not small: loading an 8 GB MPS file took five to six minutes in a recent
campaign, which counted against a 30-minute limit gave that solve up to a
fifth less time than others. So the worker writes the wall-clock time at
which it calls the adapter's ``solve`` to ``STATE_FILE`` in the solve's
artifacts directory (``mark``), and when the deadline runs out the runner
extends it by the time from the worker's launch to then
(``seconds_before``): the solve gets the limit and the grace from its own
start. A mark the worker fails to write is ignored, and the deadline then
counts from the worker's launch.

A worker that has not reached its solve by the deadline counted from its
launch is killed then, as before, so that a hang in loading or in the
warm-up is bounded; one stuck in its warm-up is then run again without it
(core/warmup.py).

What the adapter does outside its own timer but inside ``solve``
(converting the problem to the solver's form; the residuals of the point it
returns) stays on the clock and counts against the limit and the grace. An
adapter whose untimed work there takes longer than the grace can still be
killed before its solver's own limit; the row of a worker killed while it
computed residuals says so (``info["killed_in_residuals"]``).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from solver_benchmarks.core.warmup import read_state, write_state

STATE_FILE = "solve_start.json"


def mark(path: Path | None) -> None:
    """Record that the solve starts now (the worker, just before calling the adapter)."""
    write_state(path, {"wall_time": time.time()})


def note_residuals(path: Path) -> None:
    """Add to the mark that the worker is computing the returned point's
    residuals (the worker, shortly before the runner's deadline)."""
    write_state(path, {**(read_state(path) or {}), "computing_residuals": True})


def residuals_noted(path: Path) -> bool:
    """Whether the worker said so (the runner, of a worker killed at its deadline)."""
    return (read_state(path) or {}).get("computing_residuals") is True


def seconds_before(path: Path, launched_at: float, at_most: float | None = None) -> float | None:
    """Seconds from the worker's launch (``launched_at``, the runner's ``time.time()``)
    to the start of its solve, from the worker's state file; None when the worker has
    not reached its solve or the file does not say. Wall-clock times of one host: a
    clock stepped back gives 0 (no extension), and the result is never more than the
    time since the launch nor ``at_most`` (the runner passes the time it has waited,
    so that a clock stepped forward cannot extend the deadline by more than that)."""
    state = read_state(path)
    if not state:
        return None
    started = state.get("wall_time")
    if isinstance(started, bool) or not isinstance(started, (int, float)) or not math.isfinite(started):
        return None
    seconds = max(0.0, min(float(started), time.time()) - launched_at)
    return seconds if at_most is None else min(seconds, max(0.0, at_most))
