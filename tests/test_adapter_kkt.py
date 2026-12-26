"""Integration tests: each adapter runs a small problem and reports KKT residuals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from solver_benchmarks.core import status
from solver_benchmarks.core.problem import CONE, QP, ProblemData
from solver_benchmarks.solvers import get_solver

SOLVER_SETTINGS = {
    "highs": {"verbose": False},
    "osqp": {"verbose": False, "eps_abs": 1e-8, "eps_rel": 1e-8, "max_iter": 10000, "polish": True},
    "proxqp": {"verbose": False, "eps_abs": 1e-8, "eps_rel": 1e-8, "max_iter": 10000},
    "piqp": {"verbose": False, "eps_abs": 1e-8, "eps_rel": 1e-8, "max_iter": 10000},
    "scs": {"verbose": False, "eps_abs": 1e-8, "eps_rel": 1e-8, "max_iters": 5000},
    "clarabel": {"verbose": False},
    "qtqp": {"verbose": False},
    "cpo3": {"verbose": False},
    "cvxopt": {"verbose": False, "abstol": 1e-8, "reltol": 1e-8, "feastol": 1e-8},
    "ecos": {"verbose": False, "feastol": 1e-9, "abstol": 1e-9, "reltol": 1e-9},
    "pdlp": {"time_limit_sec": 10.0, "use_glop": False},
    "sdpa": {"verbose": False, "max_iter": 50, "optimality_tolerance": 1e-5},
}


def _small_qp():
    # min 0.5 (x1^2 + x2^2) + x1 + x2 s.t. -5 <= x1,x2 <= 5.
    # Unconstrained optimum at x* = (-1, -1), bounds inactive.
    return {
        "P": sp.csc_matrix(np.eye(2)),
        "q": np.array([1.0, 1.0]),
        "A": sp.csc_matrix(np.eye(2)),
        "l": np.array([-5.0, -5.0]),
        "u": np.array([5.0, 5.0]),
        "n": 2,
        "m": 2,
        "obj_type": "min",
    }


def _small_lp():
    # min -x1 - x2 s.t. x1 + x2 <= 1, 0 <= x1, 0 <= x2. Optimum obj = -1.
    return {
        "P": sp.csc_matrix((2, 2)),
        "q": np.array([-1.0, -1.0]),
        "A": sp.csc_matrix([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
        "l": np.array([-np.inf, 0.0, 0.0]),
        "u": np.array([1.0, np.inf, np.inf]),
        "n": 2,
        "m": 3,
        "obj_type": "min",
    }


def _infeasible_lp():
    # x >= 2 and x <= 1  =>  infeasible
    return {
        "P": sp.csc_matrix((1, 1)),
        "q": np.array([0.0]),
        "A": sp.csc_matrix([[1.0], [1.0]]),
        "l": np.array([2.0, -np.inf]),
        "u": np.array([np.inf, 1.0]),
        "n": 1,
        "m": 2,
        "obj_type": "min",
    }


def _unbounded_lp():
    # min -x s.t. x >= 0 (no upper bound) -> unbounded below.
    return {
        "P": sp.csc_matrix((1, 1)),
        "q": np.array([-1.0]),
        "A": sp.csc_matrix([[1.0]]),
        "l": np.array([0.0]),
        "u": np.array([np.inf]),
        "n": 1,
        "m": 1,
        "obj_type": "min",
    }


def _small_cone_lp():
    # min x s.t. x >= 1 in cone form A x + s = b, s >= 0.
    return {
        "P": None,
        "q": np.array([1.0]),
        "A": sp.csc_matrix([[-1.0]]),
        "b": np.array([-1.0]),
        "r": 0.0,
        "n": 1,
        "m": 1,
        "cone": {"l": 1},
        "obj_type": "min",
    }


def _small_sdp():
    # min trace(C X) s.t. trace(X) = 1, X in S^2_+, with C = diag(1, 2).
    # The PSD-cone variables are stored col-major lower:
    # x = [X[0,0], X[1,0], X[1,1]]. Optimum: X = diag(1, 0), value = 1.
    a = sp.csc_matrix(
        np.vstack(
            [
                np.array([[1.0, 0.0, 1.0]]),  # trace(X) = 1 (zero cone row)
                -np.eye(3),                    # -X + S = 0 with S in PSD-triangle
            ]
        )
    )
    return {
        "P": None,
        "q": np.array([1.0, 0.0, 2.0]),  # objective: X[0,0] + 2 X[1,1]
        "A": a,
        "b": np.array([1.0, 0.0, 0.0, 0.0]),
        "r": 0.0,
        "n": 3,
        "m": 4,
        "cone": {"z": 1, "s": [2]},
        "obj_type": "min",
    }


def _solve(solver_name: str, qp: dict, tmp_path: Path):
    adapter_cls = get_solver(solver_name)
    if not adapter_cls.is_available():
        pytest.skip(f"{solver_name} not installed")
    adapter = adapter_cls(SOLVER_SETTINGS.get(solver_name, {}))
    problem = ProblemData("test", "p", QP, qp)
    artifacts = tmp_path / solver_name
    artifacts.mkdir(parents=True, exist_ok=True)
    return adapter.solve(problem, artifacts)


def _solve_cone(solver_name: str, cone_problem: dict, tmp_path: Path):
    adapter_cls = get_solver(solver_name)
    if not adapter_cls.is_available():
        pytest.skip(f"{solver_name} not installed")
    adapter = adapter_cls(SOLVER_SETTINGS.get(solver_name, {}))
    problem = ProblemData("test", "p", CONE, cone_problem)
    artifacts = tmp_path / solver_name
    artifacts.mkdir(parents=True, exist_ok=True)
    return adapter.solve(problem, artifacts)


@pytest.mark.parametrize("solver_name", ["osqp", "scs", "clarabel", "qtqp", "cpo3", "highs", "proxqp", "piqp", "cvxopt", "ecos"])
def test_adapter_reports_kkt_for_small_qp(solver_name: str, tmp_path: Path):
    result = _solve(solver_name, _small_qp(), tmp_path)
    assert result.status == status.OPTIMAL, result.status
    assert result.kkt is not None
    for key in ("primal_res_rel", "dual_res_rel", "comp_slack"):
        assert key in result.kkt
        assert np.isfinite(result.kkt[key])
    assert result.kkt["primal_res_rel"] < 1e-4
    assert result.kkt["dual_res_rel"] < 1e-4
    assert result.kkt["duality_gap_rel"] < 1e-4


@pytest.mark.parametrize("solve", [_solve, _solve_cone])
def test_clarabel_reports_its_own_solve_time(solve, tmp_path: Path):
    # Clarabel's solve_time (setup included) is solve_time_seconds, as cpo3's is.
    data = _small_qp() if solve is _solve else _small_cone_lp()
    result = solve("clarabel", data, tmp_path)
    assert result.status == status.OPTIMAL
    assert result.solve_time_seconds == result.info["solve_time"]
    assert 0.0 < result.solve_time_seconds <= result.run_time_seconds
    assert result.setup_time_seconds is None


@pytest.mark.parametrize("solver_name", ["osqp", "scs", "clarabel", "qtqp", "cpo3", "pdlp", "highs", "proxqp", "piqp", "cvxopt", "ecos"])
def test_adapter_reports_kkt_for_small_lp(solver_name: str, tmp_path: Path):
    result = _solve(solver_name, _small_lp(), tmp_path)
    assert result.status == status.OPTIMAL, result.status
    assert result.objective_value == pytest.approx(-1.0, abs=1e-4)
    assert result.kkt is not None
    assert np.isfinite(result.kkt["primal_res_rel"])
    assert np.isfinite(result.kkt["dual_res_rel"])
    assert result.kkt["primal_res_rel"] < 1e-4
    assert result.kkt["dual_res_rel"] < 1e-4


@pytest.mark.parametrize("solver_name", ["sdpa", "cpo3"])
def test_cone_adapter_reports_kkt_for_small_cone_lp(solver_name: str, tmp_path: Path):
    result = _solve_cone(solver_name, _small_cone_lp(), tmp_path)
    assert result.status == status.OPTIMAL, result.status
    assert result.objective_value == pytest.approx(1.0, abs=1e-4)
    assert result.kkt is not None
    assert result.kkt["primal_res_rel"] < 1e-4
    assert result.kkt["dual_res_rel"] < 1e-4


def _small_soc_problem(q) -> dict:
    # min t s.t. x1 >= 1 and (t, x1, x2) in the second-order cone: optimum 1.
    cone = {"l": 1, "q": q} if q else {"l": 1}
    rows = [[0.0, -1.0, 0.0]]
    if q:
        rows += [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    return {
        "P": None,
        "q": np.array([1.0, 0.0, 0.0]),
        "A": sp.csc_matrix(rows),
        "b": np.array([-1.0] + [0.0] * (len(rows) - 1)),
        "r": 0.0,
        "n": 3,
        "m": len(rows),
        "cone": cone,
        "obj_type": "min",
    }


@pytest.mark.parametrize("q", [[3], 3])
def test_sdpa_skips_a_problem_with_a_second_order_cone(tmp_path: Path, q):
    # sdpa-python ends the Python process on a second-order cone (exit status
    # 0, no result), so the adapter must refuse the problem before the call.
    # If it did not, this test would take the test run down with it.
    result = _solve_cone("sdpa", _small_soc_problem(q), tmp_path)
    assert result.status == status.SKIPPED_UNSUPPORTED
    assert "second-order" in result.info["reason"]


def test_sdpa_still_prepares_a_problem_whose_second_order_list_is_empty():
    sdpap = pytest.importorskip("sdpap")
    from solver_benchmarks.solvers.sdpa_adapter import _prepare_sdpap_problem

    problem = _small_soc_problem([])
    problem["cone"] = {"l": 1, "q": []}
    prepared = _prepare_sdpap_problem(problem, sdpap)
    assert prepared.a.shape[0] == 1


def test_sdpa_skips_a_second_order_cone_given_as_an_array(tmp_path: Path):
    problem = _small_soc_problem([3])
    problem["cone"] = {"l": np.int64(1), "q": np.array([3])}
    result = _solve_cone("sdpa", problem, tmp_path)
    assert result.status == status.SKIPPED_UNSUPPORTED
    assert "second-order" in result.info["reason"]


_SOC_LIST_CONE = {"l": 1, "q": [3]}
_SOC_OTHER_FORMS = {
    "numpy integers": {"l": np.int64(1), "q": np.int64(3)},
    "list of numpy integers": {"l": 1, "q": [np.int64(3)]},
    "tuple": {"l": 1, "q": (3,)},
    "array": {"l": np.int64(1), "q": np.array([3])},
}
_SDP_LIST_CONE = {"z": 1, "s": [2]}
_SDP_OTHER_FORMS = {
    "numpy integers": {"z": np.int64(1), "s": np.int64(2)},
    "list of numpy integers": {"z": 1, "s": [np.int64(2)]},
    "tuple": {"z": 1, "s": (2,)},
    "array": {"z": np.int64(1), "s": np.array([2])},
}


@pytest.mark.parametrize(
    ("solver_name", "build", "form"),
    [
        *[(solver, "soc", form) for solver in ("scs", "clarabel", "ecos", "cvxopt") for form in _SOC_OTHER_FORMS],
        *[(solver, "sdp", form) for solver in ("scs", "clarabel", "sdpa", "cvxopt") for form in _SDP_OTHER_FORMS],
    ],
)
def test_cone_dimensions_in_other_forms_solve_like_lists(
    solver_name: str, build: str, form: str, tmp_path: Path
):
    def problem(cone):
        built = _small_soc_problem([3]) if build == "soc" else _small_sdp()
        built["cone"] = cone
        return built

    list_cone, other = (
        (_SOC_LIST_CONE, _SOC_OTHER_FORMS[form])
        if build == "soc"
        else (_SDP_LIST_CONE, _SDP_OTHER_FORMS[form])
    )
    expected = _solve_cone(solver_name, problem(dict(list_cone)), tmp_path / "list")
    result = _solve_cone(solver_name, problem(dict(other)), tmp_path / "other")
    assert expected.status == status.OPTIMAL
    assert result.status == expected.status
    assert result.objective_value == pytest.approx(expected.objective_value, rel=1e-9)
    assert result.iterations == expected.iterations
    assert result.kkt is not None
    assert result.kkt["primal_res_rel"] < 1e-4


@pytest.mark.parametrize(
    ("list_cone", "numpy_cone"),
    [
        # Power cone: max x3 with (x1, x2, x3) in K_pow(alpha), x1 + x2 <= 2.
        ({"l": 1, "p": [0.3]}, {"l": np.int64(1), "p": np.array([0.3])}),
        ({"l": 1, "p": [-0.3]}, {"l": 1, "p": np.array([-0.3])}),
        # Box cone: max x1 + x2 with t = 1 and bl <= x <= bu.
        ({"bu": [1.0, 2.0], "bl": [-1.0, 0.0]}, {"bu": np.array([1, 2]), "bl": np.array([-1, 0])}),
    ],
)
def test_scs_reads_float_cone_fields_given_as_arrays(list_cone, numpy_cone, tmp_path: Path):
    def problem(cone):
        if "p" in cone:
            a = np.vstack([[[1.0, 1.0, 0.0]], -np.eye(3)])
            q, b = np.array([0.0, 0.0, -1.0]), np.array([2.0, 0.0, 0.0, 0.0])
        else:
            a = np.vstack([np.zeros((1, 2)), -np.eye(2)])
            q, b = np.array([-1.0, -1.0]), np.array([1.0, 0.0, 0.0])
        return {
            "P": None, "q": q, "A": sp.csc_matrix(a), "b": b, "r": 0.0,
            "n": a.shape[1], "m": a.shape[0], "cone": cone, "obj_type": "min",
        }

    expected = _solve_cone("scs", problem(list_cone), tmp_path / "list")
    result = _solve_cone("scs", problem(numpy_cone), tmp_path / "numpy")
    assert expected.status == status.OPTIMAL
    assert result.status == expected.status
    assert result.objective_value == pytest.approx(expected.objective_value, rel=1e-9)
    assert result.iterations == expected.iterations


@pytest.mark.parametrize("solver_name", ["scs", "clarabel", "sdpa", "cvxopt"])
def test_solvers_agree_on_small_sdp_with_psd_cone(solver_name: str, tmp_path: Path):
    # Verifies that all conic adapters interpret the canonical PSD triangle vec
    # (col-major lower with √2 off-diagonal scaling) consistently. Regression
    # guard against the SDPLIB row-major-lower bug.
    result = _solve_cone(solver_name, _small_sdp(), tmp_path)
    assert result.status == status.OPTIMAL, result.status
    assert result.objective_value == pytest.approx(1.0, abs=1e-4)
    assert result.kkt is not None
    assert result.kkt["primal_res_rel"] < 1e-4
    assert result.kkt["dual_res_rel"] < 1e-4


@pytest.mark.parametrize("solver_name", ["scs", "clarabel", "osqp", "ecos", "cpo3", "highs", "gurobi", "cplex", "mosek"])
def test_adapter_reports_primal_infeasibility_certificate(solver_name: str, tmp_path: Path):
    result = _solve(solver_name, _infeasible_lp(), tmp_path)
    assert result.status in {
        status.PRIMAL_INFEASIBLE,
        status.PRIMAL_INFEASIBLE_INACCURATE,
    }, result.status
    assert result.kkt is not None
    assert result.kkt.get("certificate") == "primal_infeasible"
    # Either the cone-form (bty) or QP-form (support) witness must be negative.
    witness = result.kkt.get("bty", result.kkt.get("support"))
    assert witness is not None and witness < 0.0


def test_osqp_infeasible_result_has_no_reported_objective(tmp_path: Path):
    result = _solve("osqp", _infeasible_lp(), tmp_path)

    assert result.status in {
        status.PRIMAL_INFEASIBLE,
        status.PRIMAL_INFEASIBLE_INACCURATE,
    }
    assert result.objective_value is None
    assert "obj_val" in result.info


@pytest.mark.parametrize(
    "status_val, expected",
    [
        (1, status.OPTIMAL),
        (2, status.OPTIMAL_INACCURATE),
        (-1, status.DUAL_INFEASIBLE),
        (-2, status.PRIMAL_INFEASIBLE),
        (-3, status.SOLVER_ERROR),
        (-4, status.SOLVER_ERROR),
        (-5, status.SOLVER_ERROR),
        (-6, status.DUAL_INFEASIBLE_INACCURATE),
        (-7, status.PRIMAL_INFEASIBLE_INACCURATE),
    ],
)
def test_scs_status_val_mapping(status_val: int, expected: str):
    from solver_benchmarks.solvers.scs_adapter import _map_scs_status

    assert _map_scs_status({"status_val": status_val, "status": ""}) == expected


@pytest.mark.parametrize(
    "raw_status, expected",
    [
        ("solved", status.OPTIMAL),
        ("infeasible", status.PRIMAL_INFEASIBLE),
        ("unbounded", status.DUAL_INFEASIBLE),
        ("hit_max_iter", status.MAX_ITER_REACHED),
        ("unfinished", status.SOLVER_ERROR),
        ("failed", status.SOLVER_ERROR),
        ("totally-unknown", status.SOLVER_ERROR),
    ],
)
def test_qtqp_status_mapping(raw_status: str, expected: str):
    from solver_benchmarks.solvers.qtqp_adapter import _map_qtqp_status

    assert _map_qtqp_status(raw_status) == expected


@pytest.mark.parametrize("solver_name", ["scs", "clarabel", "ecos", "cpo3", "highs", "gurobi", "cplex", "mosek"])
def test_adapter_reports_dual_infeasibility_certificate(solver_name: str, tmp_path: Path):
    result = _solve(solver_name, _unbounded_lp(), tmp_path)
    assert result.status in {
        status.DUAL_INFEASIBLE,
        status.DUAL_INFEASIBLE_INACCURATE,
    }, result.status
    assert result.kkt is not None
    assert result.kkt.get("certificate") == "dual_infeasible"
    assert result.kkt.get("qtx") is not None and result.kkt["qtx"] < 0.0


@pytest.mark.parametrize(
    "solver_name",
    ["osqp", "scs", "clarabel", "qtqp", "cpo3", "highs", "proxqp", "piqp", "gurobi", "mosek", "cplex"],
)
def test_adapter_does_not_add_r_offset_to_reported_objective(solver_name: str, tmp_path: Path):
    # Regression: every QP adapter must return ``c^T x + 0.5 x^T P x`` (no
    # offset) — ``solver_benchmarks.worker._reported_objective`` adds ``r``
    # exactly once. Adding it again inside an adapter would double-count.
    qp = _small_qp()
    qp["r"] = 42.0
    result = _solve(solver_name, qp, tmp_path)
    assert result.status == status.OPTIMAL, result.status
    # Optimum of min 0.5(x1^2 + x2^2) + x1 + x2 is x* = (-1, -1), value = -1.
    assert result.objective_value == pytest.approx(-1.0, abs=1e-4)


@pytest.mark.parametrize(
    "phase, errors, expected",
    [
        # sdpapinfo['phasevalue'] is in CLP form — pUNBD = primal unbounded
        # = dual infeasible; dUNBD = dual unbounded = primal infeasible.
        ("pdOPT", 0.0, status.OPTIMAL),
        ("pdFEAS", 0.0, status.OPTIMAL),
        ("pdFEAS", 1.0, status.OPTIMAL_INACCURATE),
        ("pINF_dFEAS", 0.0, status.PRIMAL_INFEASIBLE),
        ("pFEAS_dINF", 0.0, status.DUAL_INFEASIBLE),
        ("pUNBD", 0.0, status.DUAL_INFEASIBLE),
        ("dUNBD", 0.0, status.PRIMAL_INFEASIBLE),
        ("pdINF", 0.0, status.PRIMAL_OR_DUAL_INFEASIBLE),
        ("noINFO", 0.0, status.SOLVER_ERROR),
    ],
)
def test_sdpa_phase_mapping(phase: str, errors: float, expected: str):
    from solver_benchmarks.solvers.sdpa_adapter import _map_sdpa_status

    sdpap_info = {
        "phasevalue": phase,
        "primalError": errors,
        "dualError": errors,
        "dualityGap": errors,
    }
    sdpa_info = {"iteration": 0}
    assert _map_sdpa_status(sdpap_info, sdpa_info, {"maxIteration": 100}, 1.0e-5) == expected


@pytest.mark.parametrize("solver_name", ["cplex", "mosek", "gurobi"])
@pytest.mark.parametrize("quadratic", [False, True])
def test_commercial_adapter_kkt_original_rows(solver_name, quadratic, tmp_path):
    # Includes a skipped free row, equality, lower/upper bounds, and two
    # ranged rows active on opposite sides. Off-diagonal P tests symmetry.
    p = np.eye(5)
    p[0, 1] = p[1, 0] = 0.25
    qp = {
        "P": sp.csc_matrix(p if quadratic else np.zeros((5, 5))),
        "q": np.array([1.0, 2.0, -3.0, 2.0, -3.0]),
        "A": sp.csc_matrix(np.vstack([np.ones(5), np.eye(5)])),
        "l": np.array([-np.inf, 1.0, 0.0, -np.inf, 0.0, 0.0]),
        "u": np.array([np.inf, 1.0, np.inf, 1.0, 1.0, 1.0]),
    }
    result = _solve(solver_name, qp, tmp_path)
    assert result.status == status.OPTIMAL, result.info
    assert result.kkt is not None
    for field in ("primal_res_rel", "dual_res_rel", "duality_gap_rel"):
        assert result.kkt[field] < 1e-6


@pytest.mark.parametrize("solver_name", ["cplex", "mosek", "gurobi", "highs"])
@pytest.mark.parametrize("problem, claim", [
    (_infeasible_lp, status.PRIMAL_INFEASIBLE),
    (_unbounded_lp, status.DUAL_INFEASIBLE),
])
def test_lp_infeasibility_claim_carries_a_certificate_that_passes(solver_name, problem, claim, tmp_path):
    # These adapters recorded no certificate, so their claims could not be
    # verified (the commercial ones are skipped where they are not installed).
    # valid holds cert_res to kkt.CERT_TOL (1e-3): a conversion error gives
    # inf or a residual of order one, while an interior-point certificate
    # (MOSEK's) is not exact.
    result = _solve(solver_name, problem(), tmp_path)
    assert result.status == claim
    assert result.kkt is not None and result.kkt["certificate"] == claim
    assert result.kkt["valid"] is True


@pytest.mark.parametrize("solver_name", ["clarabel", "cplex", "gurobi", "highs", "mosek", "piqp", "cpo3"])
def test_solver_error_retains_kkt(solver_name, tmp_path, monkeypatch):
    import importlib

    module = importlib.import_module(f"solver_benchmarks.solvers.{solver_name}_adapter")
    # Numerical errors are not reproducible: keep a real point and report an error.
    reported = status.SOLVER_ERROR
    if solver_name == "cpo3":
        monkeypatch.setattr(module, "_STATUS", dict.fromkeys(module._STATUS, reported))
    else:
        monkeypatch.setattr(
            module, f"_map_{solver_name}_status", lambda *args, **kwargs: reported
        )
    result = _solve(solver_name, _small_qp(), tmp_path)
    assert result.status == reported
    assert result.kkt is not None
    for field in ("primal_res_rel", "dual_res_rel", "duality_gap_rel"):
        assert result.kkt[field] < 1e-6


@pytest.fixture(scope="module")
def limit_qp():
    # Dense positive-definite QP, large enough to exercise early termination.
    # Stay within CPLEX Community Edition's variable/constraint limits.
    n = 400
    rng = np.random.default_rng(0)
    b = rng.normal(size=(n, n))
    return {
        "P": sp.csc_matrix(b.T @ b / n + np.eye(n)),
        "q": -np.linspace(1.0, 3.0, n),
        "A": sp.eye(n, format="csc"),
        "l": np.zeros(n),
        "u": np.ones(n),
    }


@pytest.fixture(scope="module")
def limit_lp():
    # Feasible, bounded random LP for the LP-only adapters (PDLP).
    n, m = 200, 300
    rng = np.random.default_rng(1)
    a = sp.random(m, n, density=0.05, random_state=1, format="csc")
    a = a + sp.vstack([sp.eye(n), sp.csc_matrix((m - n, n))])
    x0 = rng.uniform(size=n)
    return {
        "P": sp.csc_matrix((n, n)),
        "q": rng.normal(size=n),
        "A": sp.vstack([a, sp.eye(n)], format="csc"),
        "l": np.concatenate([a @ x0 - 1.0, np.full(n, -10.0)]),
        "u": np.concatenate([a @ x0 + 1.0, np.full(n, 10.0)]),
    }


_LP_ONLY = {"pdlp"}


def _limit_problem(solver_name, request):
    return request.getfixturevalue("limit_lp" if solver_name in _LP_ONLY else "limit_qp")


# Every adapter that returns its iterate at a limit must report KKT residuals
# for it, so ``bench kkt-verify --promote`` can promote any solver's
# limit-hit point that passes the check, not only some solvers'.
@pytest.mark.parametrize("solver_name, settings", [
    ("clarabel", {"presolve_enable": False, "time_limit": 0.001}),
    ("cpo3", {"presolve": False, "time_limit": 0.001}),
    ("cplex", {"qpmethod": 4, "preprocessing.presolve": 0, "threads": 1, "time_limit": 0.1}),
    ("mosek", {"MSK_IPAR_PRESOLVE_USE": 0, "time_limit": 0.001}),
    ("highs", {"presolve": "off", "time_limit": 0.001}),
    ("gurobi", {"Method": 2, "Presolve": 0, "threads": 1, "time_limit": 0.1}),
    ("osqp", {"time_limit": 1e-4}),
    ("pdlp", {"time_limit": 1e-3}),
])
def test_time_limit_retains_kkt(solver_name, settings, request, tmp_path, monkeypatch):
    monkeypatch.setitem(SOLVER_SETTINGS, solver_name, settings)
    result = _solve(solver_name, _limit_problem(solver_name, request), tmp_path)
    assert result.status == status.TIME_LIMIT
    assert result.kkt is not None
    for field in ("primal_res_rel", "dual_res_rel", "duality_gap_rel"):
        assert np.isfinite(result.kkt[field])


@pytest.mark.parametrize("solver_name, settings", [
    ("clarabel", {"max_iter": 1, "presolve_enable": False}),
    ("cpo3", {"max_iter": 1, "presolve": False}),
    ("piqp", {"max_iter": 1}),
    ("cplex", {"barrier.limits.iteration": 1, "qpmethod": 4, "preprocessing.presolve": 0}),
    ("mosek", {"MSK_IPAR_INTPNT_MAX_ITERATIONS": 1, "MSK_IPAR_PRESOLVE_USE": 0}),
    ("highs", {"qp_iteration_limit": 1, "presolve": "off"}),
    ("gurobi", {"Method": 2, "Presolve": 0, "BarIterLimit": 1}),
    ("osqp", {"max_iter": 5}),
    ("proxqp", {"max_iter": 1}),
    ("qtqp", {"max_iter": 1}),
    ("pdlp", {"max_iter": 10}),
])
def test_iteration_limit_retains_kkt(solver_name, settings, request, tmp_path, monkeypatch):
    monkeypatch.setitem(SOLVER_SETTINGS, solver_name, settings)
    result = _solve(solver_name, _limit_problem(solver_name, request), tmp_path)
    assert result.status == status.MAX_ITER_REACHED
    assert result.kkt is not None
    for field in ("primal_res_rel", "dual_res_rel", "duality_gap_rel"):
        assert np.isfinite(result.kkt[field])


# objective_value is reported only with a solution (optimal or
# optimal_inaccurate); a limit-hit iterate, a certificate or an error has
# none, so a number next to such a status in a table never looks like an
# objective. The point's own objective is still on ``kkt.primal_obj``.
_QP_ADAPTERS = ["osqp", "piqp", "proxqp", "qtqp", "highs", "pdlp", "cpo3"]


@pytest.mark.parametrize("solver_name", _QP_ADAPTERS)
def test_qp_adapter_reports_no_objective_for_an_infeasible_problem(solver_name, tmp_path):
    result = _solve(solver_name, _infeasible_lp(), tmp_path)
    # ProxQP does not detect this infeasibility and stops on max_iter.
    assert result.status in status.ANY_INFEASIBLE | {status.MAX_ITER_REACHED}, result.status
    assert result.objective_value is None


@pytest.mark.parametrize("solver_name, settings", [
    ("osqp", {"max_iter": 5}),
    ("piqp", {"max_iter": 1}),
    ("proxqp", {"max_iter": 1}),
    ("qtqp", {"max_iter": 1}),
    ("highs", {"max_iter": 1, "presolve": "off"}),
    ("pdlp", {"max_iter": 10}),
    ("cpo3", {"max_iter": 1}),
])
def test_qp_adapter_reports_no_objective_at_a_limit(
    solver_name, settings, request, tmp_path, monkeypatch
):
    monkeypatch.setitem(SOLVER_SETTINGS, solver_name, settings)
    result = _solve(solver_name, _limit_problem(solver_name, request), tmp_path)
    assert result.status == status.MAX_ITER_REACHED
    assert result.objective_value is None
    assert result.kkt is not None and np.isfinite(result.kkt["primal_obj"])


@pytest.mark.parametrize("solver_name", _QP_ADAPTERS)
def test_qp_adapter_reports_objective_with_a_solution(solver_name, tmp_path):
    result = _solve(solver_name, _small_lp(), tmp_path)
    assert result.status == status.OPTIMAL
    assert result.objective_value == pytest.approx(-1.0, abs=1e-4)


@pytest.mark.parametrize("itr_x, bas_x, expected", [
    ([-1.0, -1.0], [0.0, 0.0], "itr"),
    ([0.0, 0.0], [-1.0, -1.0], "bas"),
    ([-1.0, -1.0], [-1.0, -1.0], "itr"),
    ([np.nan, np.nan], [-1.0, -1.0], "bas"),
    (None, [-1.0, -1.0], "bas"),
    ([-1.0, -1.0], None, "itr"),
])
def test_mosek_selects_point_by_kkt(itr_x, bas_x, expected):
    from types import SimpleNamespace

    mosek = pytest.importorskip("mosek")
    from solver_benchmarks.solvers.mosek_adapter import _select_mosek_solution

    points = {mosek.soltype.itr: itr_x, mosek.soltype.bas: bas_x}
    task = SimpleNamespace(
        solutiondef=lambda slot: points.get(slot) is not None,
        getsolsta=lambda slot: mosek.solsta.optimal,
        getxx=lambda slot: points[slot],
        gety=lambda slot: [0.0, 0.0],
    )
    selected, residuals, unavailable = _select_mosek_solution(task, mosek, _small_qp())
    assert unavailable is None
    assert selected == getattr(mosek.soltype, expected)
    assert residuals["primal_obj"] == pytest.approx(-1.0)
    assert residuals["dual_res_rel"] == 0.0


@pytest.mark.parametrize("free_bound", [np.inf, 1e20])
def test_highs_omits_free_rows_and_verifies_original_problem(free_bound, tmp_path, monkeypatch):
    highspy = pytest.importorskip("highspy")
    # HiPO (where free rows once corrupted the heap) is an optional HiGHS
    # component; builds without it reject solver=hipo, so let HiGHS choose.
    probe = highspy.Highs()
    probe.setOptionValue("output_flag", False)
    hipo = probe.setOptionValue("solver", "hipo") == highspy.HighsStatus.kOk
    solver = highspy.Highs()
    monkeypatch.setattr(highspy, "Highs", lambda: solver)
    monkeypatch.setitem(SOLVER_SETTINGS, "highs", {
        "verbose": False,
        "solver": "hipo" if hipo else "choose",
        "optimality_tolerance": 1e-9,
    })
    qp = {
        "P": sp.eye(2, format="csc"),
        "q": np.array([1.0, -2.0]),
        "A": sp.csc_matrix([[1.0, 1.0], [1.0, 0.0], [2.0, -1.0], [0.0, 1.0]]),
        "l": np.array([-free_bound, 0.0, -free_bound, -np.inf]),
        "u": np.array([free_bound, np.inf, free_bound, 1.0]),
    }
    result = _solve("highs", qp, tmp_path)
    assert solver.getNumRow() == 2
    assert result.status == status.OPTIMAL, result.info
    assert result.objective_value == pytest.approx(-1.5, abs=1e-6)
    for field in ("primal_res_rel", "dual_res_rel", "duality_gap_rel"):
        assert result.kkt[field] < 1e-6


# ---------------------------------------------------------------------------
# PIQP and ProxQP infeasibility claims carry the harness certificate check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("problem, kind", [
    (_infeasible_lp, status.PRIMAL_INFEASIBLE),
    (_unbounded_lp, status.DUAL_INFEASIBLE),
])
def test_piqp_infeasibility_claims_are_checked(problem, kind, tmp_path):
    # PIQP returned kkt None for these, so the claim was scored unchecked.
    result = _solve("piqp", problem(), tmp_path)
    assert result.status == kind
    assert result.kkt is not None
    assert result.kkt["certificate"] == kind
    assert result.kkt["valid"] is True


def _netlib_problem(subset: str, name: str):
    from solver_benchmarks.datasets import get_dataset

    repo_root = Path(__file__).resolve().parent.parent
    return get_dataset("netlib")(repo_root=repo_root, subset=subset).load_problem(name)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("dataset, name", [("netlib", "afiro"), ("maros_meszaros", "QRECIPE")])
def test_proxqp_solves_feasible_problems_with_upper_bounds_alone(dataset, name, dense, tmp_path):
    """A sign error in ProxSuite's infeasibility test calls both of these
    primal infeasible (afiro after 3 iterations) when their rows without a
    lower bound are passed as they are. Restated as lower bounds they solve,
    and the KKT check, which reads the multipliers of the rows as posed,
    accepts the solution."""
    from solver_benchmarks.datasets import get_dataset

    if not get_solver("proxqp").is_available():
        pytest.skip("proxqp not installed")
    problem = get_dataset(dataset)(repo_root=Path(__file__).resolve().parent.parent).load_problem(name)
    adapter = get_solver("proxqp")({"verbose": False, "eps_abs": 1e-6, "eps_rel": 1e-6, "dense": dense})
    result = adapter.solve(problem, tmp_path)
    assert result.status == status.OPTIMAL
    for field in ("primal_res_rel", "dual_res_rel", "duality_gap_rel", "dual_bound_res_rel"):
        assert result.kkt[field] < 1e-4


def test_proxqp_invalid_certificate_is_not_a_success_on_an_infeasible_problem(tmp_path):
    # On NETLIB bgprtr (infeasible) ProxQP's claim was a success although its
    # returned dual fails the check that rejects CVXOPT's claim there.
    import pandas as pd

    from solver_benchmarks.analysis.outcomes import success_mask

    if not get_solver("proxqp").is_available():
        pytest.skip("proxqp not installed")
    problem = _netlib_problem("infeasible", "bgprtr")
    result = get_solver("proxqp")({"verbose": False}).solve(problem, tmp_path)
    if result.status != status.PRIMAL_INFEASIBLE:
        pytest.skip(f"this ProxSuite build does not claim infeasibility ({result.status})")
    assert result.kkt is not None and result.kkt["valid"] is False
    row = pd.DataFrame([{
        "status": result.status,
        "metadata.expected_status": problem.metadata["expected_status"],
        "kkt.valid": result.kkt["valid"],
    }])
    assert not success_mask(row).iloc[0]
