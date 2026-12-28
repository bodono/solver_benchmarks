"""``run_time_seconds`` covers a solver's setup, for every solver alike.

It is the time every table and figure uses, so a clock started after the
setup (the factorization, presolve or reformulation) would rank that solver
too well. Clarabel's and SCS's setup time is checked in their own tests, and
the commercial solvers' run time with their fakes.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from conftest import qp_with_multipliers_of_both_signs

from solver_benchmarks.core import status
from solver_benchmarks.core.problem import QP, ProblemData
from solver_benchmarks.solvers import get_solver

_SETUP_SECONDS = 0.05


@pytest.mark.parametrize("solver, settings, module, owner, setup", [
    ("osqp", {"eps_abs": 1e-6, "eps_rel": 1e-6}, "osqp", "OSQP", "setup"),
    ("highs", {}, "highspy", "Highs", "addRows"),
    ("piqp", {}, "piqp", "SparseSolver", "setup"),
    ("piqp", {"backend": "dense"}, "piqp", "DenseSolver", "setup"),
    ("proxqp", {}, "proxsuite", "proxqp.sparse.QP", "init"),
    ("proxqp", {"backend": "dense"}, "proxsuite", "proxqp.dense.QP", "init"),
    ("qtqp", {}, "qtqp", "QTQP", "__init__"),
    ("ecos", {}, "solver_benchmarks.solvers.ecos_adapter", "", "_qp_to_ecos_via_socp"),
])
def test_setup_is_inside_the_run_time(monkeypatch, tmp_path: Path, solver, settings, module, owner, setup):
    if solver == "ecos":
        pytest.importorskip("ecos")
    target = pytest.importorskip(module)
    for name in filter(None, owner.split(".")):
        target = getattr(target, name)
    original = getattr(target, setup)

    def slow_setup(*args, **kwargs):
        time.sleep(_SETUP_SECONDS)
        return original(*args, **kwargs)

    monkeypatch.setattr(target, setup, slow_setup)
    qp, _, _ = qp_with_multipliers_of_both_signs()
    result = get_solver(solver)({"verbose": False, **settings}).solve(ProblemData("test", "p", QP, qp), tmp_path)

    assert result.status == status.OPTIMAL
    # The solve alone takes well under a millisecond.
    assert result.run_time_seconds >= _SETUP_SECONDS
