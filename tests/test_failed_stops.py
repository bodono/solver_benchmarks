"""A solver that stops on a failure is judged on the point it returned.

The libraries' own failures are not reproducible, so each test solves a small
problem and replaces the status the library reported: the adapter must keep
``solver_error``, record the point's residuals, and leave the verdict to the
KKT verification. Vectors that are not the solver's answer get no residuals.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from solver_benchmarks.analysis.verify import classify
from solver_benchmarks.core import status
from solver_benchmarks.core.problem import CONE, QP, ProblemData
from solver_benchmarks.solvers import get_solver

INF = np.inf


def _lp() -> dict:
    # min -x1 - x2 s.t. x1 + x2 <= 1, x >= 0: optimum -1.
    return {
        "P": sp.csc_matrix((2, 2)),
        "q": np.array([-1.0, -1.0]),
        "A": sp.csc_matrix([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
        "l": np.array([-INF, 0.0, 0.0]),
        "u": np.array([1.0, INF, INF]),
    }


def _qp() -> dict:
    # min 0.5 |x|^2 - x1 - x2 s.t. 0 <= x <= 0.5: optimum x = 0.5, multipliers 0.5.
    return {
        "P": sp.eye(2, format="csc"),
        "q": np.array([-1.0, -1.0]),
        "A": sp.eye(2, format="csc"),
        "l": np.zeros(2),
        "u": np.full(2, 0.5),
    }


def _solve(solver: str, data: dict, tmp_path, kind=QP, **settings):
    return get_solver(solver)(settings).solve(ProblemData("test", "p", kind, data), tmp_path)


def _verdict(result, tol=1e-5):
    kkt = dict(result.kkt or {})
    if "primal_obj" in kkt:
        kkt["primal_obj_reported"] = kkt["primal_obj"]  # the worker's job
    return classify(
        {"status": result.status, "kkt": kkt, "info": result.info, "objective_value": result.objective_value},
        tolerance=lambda: tol,
    )


def _assert_promoted(result, objective):
    assert result.status == status.SOLVER_ERROR
    assert result.objective_value is None
    verdict = _verdict(result)
    assert (verdict.verdict, verdict.status) == ("promoted", status.OPTIMAL)
    assert verdict.objective == pytest.approx(objective, abs=1e-5)


def _assert_no_point(result):
    assert result.status == status.SOLVER_ERROR
    assert result.kkt is None
    verdict = _verdict(result)
    assert (verdict.verdict, verdict.status) == ("not_checked", status.SOLVER_ERROR)


# --- Clarabel -------------------------------------------------------------------


def _clarabel_reports(monkeypatch, raw_status: str):
    clarabel = pytest.importorskip("clarabel")
    real = clarabel.DefaultSolver

    class Solver:
        def __init__(self, *args):
            self._solver = real(*args)

        def solve(self):
            solution = self._solver.solve()
            fields = {name: getattr(solution, name) for name in ("x", "z", "s", "obj_val", "iterations", "solve_time")}
            return SimpleNamespace(status=raw_status, **fields)

    monkeypatch.setattr(clarabel, "DefaultSolver", Solver)


@pytest.mark.parametrize("raw_status", ["NumericalError", "InsufficientProgress"])
def test_clarabel_breakdown_is_judged_on_its_point(monkeypatch, tmp_path, raw_status):
    _clarabel_reports(monkeypatch, raw_status)
    result = _solve("clarabel", _qp(), tmp_path)
    assert result.info["raw_status"] == raw_status
    _assert_promoted(result, -0.75)


def test_clarabel_unsolved_has_no_point(monkeypatch, tmp_path):
    _clarabel_reports(monkeypatch, "Unsolved")
    _assert_no_point(_solve("clarabel", _qp(), tmp_path))


# --- SDPA -----------------------------------------------------------------------


def _sdp() -> dict:
    # min X11 + 2 X22 s.t. trace X = 1, X in S^2_+: optimum 1.
    return {
        "P": None,
        "q": np.array([1.0, 0.0, 2.0]),
        "A": sp.csc_matrix(np.vstack([[1.0, 0.0, 1.0], -np.eye(3)])),
        "b": np.array([1.0, 0.0, 0.0, 0.0]),
        "cone": {"z": 1, "s": [2]},
    }


@pytest.mark.parametrize("phase", ["dFEAS", "pFEAS", "noINFO"])
def test_sdpa_breakdown_is_judged_on_its_point(monkeypatch, tmp_path, phase):
    # SDPA ends a stop on numerical trouble with the phase it had reached.
    sdpap = pytest.importorskip("sdpap")
    real = sdpap.solve

    def solve(*args, **kwargs):
        x, y, sdpap_info, time_info, sdpa_info = real(*args, **kwargs)
        return x, y, {**sdpap_info, "phasevalue": phase}, time_info, sdpa_info

    monkeypatch.setattr(sdpap, "solve", solve)
    result = _solve("sdpa", _sdp(), tmp_path, kind=CONE)
    assert result.info["raw_status"] == phase
    _assert_promoted(result, 1.0)


# --- cpo3 (a stand-in: the package is not needed) ---------------------------------


@dataclasses.dataclass
class _Cpo3Settings:
    verbose: bool = False
    threads: int = 1
    tol_feas: float = 1e-8
    tol_gap_abs: float = 1e-8
    tol_gap_rel: float = 1e-8
    max_iters: int = 200


class _Cpo3Status(enum.Enum):
    NUMERICAL_ERROR = "numerical_error"


def test_cpo3_numerical_error_is_judged_on_its_point(monkeypatch, tmp_path):
    # Rows [x <= 0.5; -x <= 0]: multipliers 0.5 on the first two.
    solution = SimpleNamespace(
        status=_Cpo3Status.NUMERICAL_ERROR,
        x=np.full(2, 0.5), y=np.array([0.5, 0.5, 0.0, 0.0]), s=np.array([0.0, 0.0, 0.5, 0.5]),
        info=SimpleNamespace(iters=9, pobj=-0.75),
    )
    module = SimpleNamespace(
        __spec__=None,
        Settings=_Cpo3Settings,
        NonnegativeCone=lambda dim: ("l", dim),
        ZeroCone=lambda dim: ("z", dim),
        Problem=lambda **data: data,
        solve=lambda problem, settings: solution,
    )
    monkeypatch.setitem(sys.modules, "cpo3", module)
    result = _solve("cpo3", _qp(), tmp_path)
    assert result.info["raw_status"] == "numerical_error"
    assert result.kkt["form"] == "qp"
    _assert_promoted(result, -0.75)
    # A point that is not a solution is not one whatever the stop is called.
    solution.x = np.zeros(2)
    verdict = _verdict(_solve("cpo3", _qp(), tmp_path))
    assert (verdict.verdict, verdict.status) == ("kept", status.SOLVER_ERROR)


# --- the other adapters -----------------------------------------------------------


@pytest.mark.parametrize("flag, judged", [(-2, True), (-3, True), (-7, False)])
def test_ecos_breakdown_is_judged_on_its_point(monkeypatch, tmp_path, flag, judged):
    # -2 numerical problems and -3 outside the cone return ECOS's best
    # iterate; -7 is a failure before the first one.
    ecos = pytest.importorskip("ecos")
    real = ecos.solve

    def solve(*args, **kwargs):
        solution = real(*args, **kwargs)
        return {**solution, "info": {**solution["info"], "exitFlag": flag}}

    monkeypatch.setattr(ecos, "solve", solve)
    result = _solve("ecos", _lp(), tmp_path)
    if judged:
        _assert_promoted(result, -1.0)
    else:
        _assert_no_point(result)


def test_qtqp_failed_is_judged_on_its_point_and_unfinished_is_not(monkeypatch, tmp_path):
    qtqp = pytest.importorskip("qtqp")
    real = qtqp.QTQP.solve
    reported = {}

    def solve(self, **kwargs):
        solution = real(self, **kwargs)
        return SimpleNamespace(status=reported["status"], x=solution.x, y=solution.y, s=solution.s, stats=[])

    # Keep the signature: the adapter reads it to check the settings.
    solve.__signature__ = inspect.signature(real)
    monkeypatch.setattr(qtqp.QTQP, "solve", solve)
    reported["status"] = "failed"
    _assert_promoted(_solve("qtqp", _qp(), tmp_path), -0.75)
    reported["status"] = "unfinished"
    _assert_no_point(_solve("qtqp", _qp(), tmp_path))


@pytest.mark.parametrize("name, judged", [("PIQP_NUMERICS", True), ("PIQP_UNSOLVED", False)])
def test_piqp_breakdown_is_judged_on_its_point(monkeypatch, tmp_path, name, judged):
    piqp = pytest.importorskip("piqp")
    real = piqp.SparseSolver

    class Solver:
        def __init__(self, *args):
            object.__setattr__(self, "_solver", real(*args))

        def __getattr__(self, attribute):
            return getattr(self._solver, attribute)

        def solve(self):
            self._solver.solve()
            return getattr(piqp, name)

    monkeypatch.setattr(piqp, "SparseSolver", Solver)
    result = _solve("piqp", _qp(), tmp_path)
    if judged:
        _assert_promoted(result, -0.75)
    else:
        _assert_no_point(result)


def test_proxqp_not_run_has_no_point(monkeypatch, tmp_path):
    proxsuite = pytest.importorskip("proxsuite")
    if not hasattr(proxsuite.proxqp, "PROXQP_NOT_RUN"):
        pytest.skip("this ProxSuite has no such status")
    from solver_benchmarks.solvers import proxqp_adapter

    real = proxqp_adapter._new_qp

    def new_qp(*args):
        solver = real(*args)

        class Solver:
            settings, init, solve = solver.settings, solver.init, solver.solve

            @property
            def results(self):
                results = solver.results
                info = SimpleNamespace(status=proxsuite.proxqp.PROXQP_NOT_RUN, iter=0)
                return SimpleNamespace(x=results.x, y=results.y, z=results.z, info=info)

        return Solver()

    monkeypatch.setattr(proxqp_adapter, "_new_qp", new_qp)
    _assert_no_point(_solve("proxqp", _qp(), tmp_path, eps_abs=1e-8))


def test_osqp_non_convex_has_no_point(monkeypatch, tmp_path):
    # A stationary point of a non-convex QP passes a KKT check without being
    # optimal, so whatever OSQP returns with this status is not recorded.
    osqp = pytest.importorskip("osqp")
    real = osqp.OSQP.solve

    def solve(self, *args, **kwargs):
        raw = real(self, *args, **kwargs)
        info = SimpleNamespace(status="non convex", status_val=osqp.constant("OSQP_NON_CVX"), iter=raw.info.iter,
                               obj_val=raw.info.obj_val)
        return SimpleNamespace(x=raw.x, y=raw.y, info=info)

    monkeypatch.setattr(osqp.OSQP, "solve", solve)
    _assert_no_point(_solve("osqp", _qp(), tmp_path, eps_abs=1e-8, eps_rel=1e-8, max_iter=10000))


@pytest.mark.parametrize("reason, judged", [
    ("TERMINATION_REASON_NUMERICAL_ERROR", True), ("TERMINATION_REASON_INVALID_PROBLEM", False),
])
def test_pdlp_breakdown_is_judged_on_its_point(monkeypatch, tmp_path, reason, judged):
    if not get_solver("pdlp").is_available():
        pytest.skip("pdlp not installed")
    from ortools.pdlp import solve_log_pb2

    from solver_benchmarks.solvers import pdlp_adapter

    real = pdlp_adapter._solve_request

    def solve_request(*args):
        response = real(*args)
        log = solve_log_pb2.SolveLog.FromString(response.solver_specific_info)
        log.termination_reason = solve_log_pb2.TerminationReason.Value(reason)
        response.solver_specific_info = log.SerializeToString()
        return response

    monkeypatch.setattr(pdlp_adapter, "_solve_request", solve_request)
    result = _solve("pdlp", _lp(), tmp_path, eps_abs=1e-8, eps_rel=1e-8)
    if judged:
        _assert_promoted(result, -1.0)
    else:
        _assert_no_point(result)
