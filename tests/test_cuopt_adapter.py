"""cuOpt adapter tests against a fake ``cuopt.linear_programming`` module.

cuOpt needs an NVIDIA GPU, so CI cannot run it. These tests pin the parts of
the adapter that were only ever checked by hand on a GPU
(``tools/bench_modal.py`` ``probe_cuopt``): the QP objective mapping
``Q = P / 2``, the dual sign used for the harness KKT residuals, the
termination-status table, and option forwarding. If a cuOpt release changes
one of these conventions, update the fake (``FakeCuOpt`` in conftest.py, shared
with test_commercial_adapters_fake.py) to match ``probe_cuopt``'s output and
the adapter with it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from solver_benchmarks.core import status
from solver_benchmarks.core.problem import QP, ProblemData
from solver_benchmarks.solvers import cuopt_adapter
from solver_benchmarks.solvers.cuopt_adapter import CuOptSolverAdapter, _map_status


def _problem(P, q, A, l, u) -> ProblemData:
    return ProblemData(
        dataset_id="unit", name="unit", kind=QP,
        data={"P": sp.csc_matrix(P), "q": np.asarray(q, float), "A": sp.csc_matrix(A),
              "l": np.asarray(l, float), "u": np.asarray(u, float), "r": 0.0, "n": len(q), "m": len(l)},
    )


@pytest.mark.parametrize("name, expected", sorted(cuopt_adapter._STATUS_MAP.items()))
def test_every_documented_termination_name_maps(name, expected):
    assert _map_status(name) == expected
    # Enum reprs such as ``PDLPTerminationStatus.Optimal`` map on the member name.
    assert _map_status(f"PDLPTerminationStatus.{name}") == expected


@pytest.mark.parametrize("name, expected", [
    ("Primal_Infeasible", status.PRIMAL_INFEASIBLE),
    ("timelimit", status.TIME_LIMIT),
    ("Feasible_Found", status.OPTIMAL_INACCURATE),
    ("NumericalError", status.SOLVER_ERROR),
    ("PRIMAL_FEASIBLE", status.SOLVER_ERROR),
    ("7", status.SOLVER_ERROR),
])
def test_termination_names_match_case_and_underscore_insensitively(name, expected):
    assert _map_status(name) == expected


def test_qp_objective_is_passed_as_half_of_p(fake_cuopt, tmp_path: Path):
    # min x1^2 + 2 x2^2 - 2 x1 - 4 x2, i.e. P = diag(2, 4): optimum x = (1, 1).
    fake = fake_cuopt.returns("Optimal", x=[1.0, 1.0], y=[0.0, 0.0], objective=-3.0)
    problem = _problem(np.diag([2.0, 4.0]), [-2.0, -4.0], np.eye(2), [-10.0, -10.0], [10.0, 10.0])

    result = CuOptSolverAdapter({"verbose": False}).solve(problem, tmp_path)

    data, indices, indptr = fake.model_calls["set_quadratic_objective_matrix"]
    q_matrix = sp.csr_matrix((data, indices, indptr), shape=(2, 2)).toarray()
    # cuOpt minimizes c'x + (1/2) x'(Q + Q')x, so Q = P / 2 gives the harness objective.
    np.testing.assert_allclose(q_matrix, np.diag([1.0, 2.0]))
    np.testing.assert_allclose(fake.model_calls["set_objective_coefficients"][0], [-2.0, -4.0])
    np.testing.assert_allclose(fake.model_calls["set_variable_lower_bounds"][0], [-np.inf, -np.inf])
    assert result.status == status.OPTIMAL
    assert result.objective_value == pytest.approx(-3.0)
    assert result.iterations == 17
    assert result.kkt["dual_res_rel"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("termination, expected", [("PrimalInfeasible", 0), ("UnboundedOrInfeasible", 0), ("TimeLimit", None)])
def test_an_unset_iteration_count_is_not_a_count(fake_cuopt, tmp_path: Path, termination, expected):
    # cuOpt reports -1 when presolve settles the LP; a negative metric is
    # charged as a failure (HiGHS records 0 for the same LPs).
    fake_cuopt.returns(termination, x=[1.0], y=[1.0], objective=1.0, iterations=-1)
    problem = _problem(np.zeros((1, 1)), [1.0], np.eye(1), [1.0], [10.0])
    result = CuOptSolverAdapter({"verbose": False}).solve(problem, tmp_path)
    assert result.iterations == expected
    assert result.info["lp_stats"]["nb_iterations"] == -1


def test_lp_sends_no_quadratic_objective(fake_cuopt, tmp_path: Path):
    fake = fake_cuopt.returns("Optimal", x=[1.0], y=[1.0], objective=1.0)
    problem = _problem(np.zeros((1, 1)), [1.0], np.eye(1), [1.0], [10.0])

    CuOptSolverAdapter({"verbose": False}).solve(problem, tmp_path)

    assert "set_quadratic_objective_matrix" not in fake.model_calls


def test_kkt_residuals_use_the_negated_cuopt_dual(fake_cuopt, tmp_path: Path):
    # min x s.t. 1 <= x <= 10: x = 1 and, in the harness convention
    # (y = lambda_u - lambda_l), y = -1. cuOpt reports the opposite sign.
    problem = _problem(np.zeros((1, 1)), [1.0], np.eye(1), [1.0], [10.0])
    fake_cuopt.returns("Optimal", x=[1.0], y=[1.0], objective=1.0)

    default = CuOptSolverAdapter({"verbose": False}).solve(problem, tmp_path)
    overridden = CuOptSolverAdapter({"verbose": False, "dual_sign": 1.0}).solve(problem, tmp_path)

    assert default.kkt["dual_res_rel"] == pytest.approx(0.0, abs=1e-12)
    assert overridden.kkt["dual_res_rel"] > 0.5


def test_infeasible_termination_reports_no_point(fake_cuopt, tmp_path: Path):
    fake_cuopt.returns("PrimalInfeasible", x=[0.0], y=[0.0], objective=0.0)
    problem = _problem(np.zeros((1, 1)), [1.0], np.eye(1), [1.0], [10.0])

    result = CuOptSolverAdapter({"verbose": False}).solve(problem, tmp_path)

    assert result.status == status.PRIMAL_INFEASIBLE
    assert result.objective_value is None
    assert result.kkt is None


def test_options_are_forwarded_to_cuopt_parameters(fake_cuopt, tmp_path: Path):
    fake = fake_cuopt.returns("TimeLimit", x=[1.0], y=[1.0], objective=1.0)
    problem = _problem(np.zeros((1, 1)), [1.0], np.eye(1), [1.0], [10.0])

    result = CuOptSolverAdapter({
        "verbose": False, "eps": 1e-4, "eps_rel": 1e-6, "time_limit": 30, "threads": 2,
        "method": 1,
    }).solve(problem, tmp_path)

    assert fake.optimality_tolerance == pytest.approx(1e-4)
    for kind in ("primal", "dual", "gap"):
        assert fake.parameters[f"relative_{kind}_tolerance"] == pytest.approx(1e-6)
        assert f"absolute_{kind}_tolerance" not in fake.parameters
    assert fake.parameters["time_limit"] == pytest.approx(30.0)
    assert fake.parameters["num_cpu_threads"] == 2
    assert fake.parameters["method"] == 1
    assert result.status == status.TIME_LIMIT


@pytest.mark.parametrize("settings, expected", [({}, True), ({"infeasibility_detection": False}, False)],
                         ids=["default", "configured off"])
def test_pdlp_infeasibility_detection_is_on_unless_configured(fake_cuopt, tmp_path: Path, settings, expected):
    # cuOpt's PDLP never stops on an infeasible problem with its detection
    # off (cuOpt's default), which is right only for a problem known in
    # advance to be feasible: the adapter turns it on, and the row says what
    # the solve ran with.
    fake = fake_cuopt.returns("PrimalInfeasible", x=[1.0], y=[1.0], objective=1.0)
    problem = _problem(np.zeros((1, 1)), [1.0], np.eye(1), [1.0], [10.0])

    result = CuOptSolverAdapter({"verbose": False, **settings}).solve(problem, tmp_path)

    assert fake.parameters["infeasibility_detection"] is expected
    assert result.info["infeasibility_detection"] is expected
    assert result.status == status.PRIMAL_INFEASIBLE


def test_a_value_cuopt_cannot_read_as_a_bool_is_refused(fake_cuopt, tmp_path: Path):
    # cuOpt reads a bool parameter from str(value); "yes" is not one it takes.
    from solver_benchmarks.solvers.base import SolverConfigError

    fake_cuopt.returns("Optimal", x=[1.0], y=[1.0], objective=1.0)
    problem = _problem(np.zeros((1, 1)), [1.0], np.eye(1), [1.0], [10.0])
    with pytest.raises(SolverConfigError, match="infeasibility_detection"):
        CuOptSolverAdapter({"verbose": False, "infeasibility_detection": "yes"}).solve(problem, tmp_path)


@pytest.mark.parametrize("alias", ["eps", "eps_abs", "eps_rel"])
def test_boolean_tolerance_alias_is_refused(fake_cuopt, tmp_path: Path, alias):
    from solver_benchmarks.solvers.base import SolverConfigError

    fake_cuopt.returns("Optimal", x=[1.0], y=[1.0], objective=1.0)
    problem = _problem(np.zeros((1, 1)), [1.0], np.eye(1), [1.0], [10.0])
    with pytest.raises(SolverConfigError, match=alias):
        CuOptSolverAdapter({"verbose": False, alias: True}).solve(problem, tmp_path)


def test_unavailable_without_cuopt(monkeypatch):
    monkeypatch.setitem(sys.modules, "cuopt", None)

    assert CuOptSolverAdapter.is_available() is False


def test_docstring_points_at_the_real_convention_check():
    # The module has no runtime probe; the conventions are checked by hand
    # on a GPU with tools/bench_modal.py and pinned by the tests above.
    doc = cuopt_adapter.__doc__
    assert "``_probe``" not in doc
    assert "probe_cuopt" in doc


def test_free_rows_are_left_out_and_get_a_zero_dual(fake_cuopt, tmp_path: Path):
    # min x1^2 + x2^2 s.t. x1 + x2 = 1 (row 1), between two rows that bound
    # nothing (one spelled with infinities, one with the 1e20 a loader may
    # use): x = (0.5, 0.5) and, in the harness convention, y = -1 on row 1.
    # cuOpt sees only that row and reports its dual with the opposite sign; a
    # dual put back on the wrong row would leave a dual residual.
    A = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    problem = _problem(2 * np.eye(2), [0.0, 0.0], A, [-np.inf, 1.0, -1e20], [np.inf, 1.0, 1e20])
    fake = fake_cuopt.returns("Optimal", x=[0.5, 0.5], y=[1.0], objective=0.5)

    result = CuOptSolverAdapter({"verbose": False}).solve(problem, tmp_path)

    data, indices, indptr = fake.model_calls["set_csr_constraint_matrix"]
    sent = sp.csr_matrix((data, indices, indptr), shape=(1, 2)).toarray()
    np.testing.assert_allclose(sent, [[1.0, 1.0]])
    np.testing.assert_allclose(fake.model_calls["set_constraint_lower_bounds"][0], [1.0])
    np.testing.assert_allclose(fake.model_calls["set_constraint_upper_bounds"][0], [1.0])
    assert result.info["free_rows_dropped"] == 2
    assert result.status == status.OPTIMAL
    # The residuals are on the full problem, with zero duals on the free rows.
    assert result.kkt["dual_res_rel"] == pytest.approx(0.0, abs=1e-12)
    assert result.kkt["primal_res_rel"] == pytest.approx(0.0, abs=1e-12)


def test_a_problem_without_free_rows_reaches_cuopt_unchanged(fake_cuopt, tmp_path: Path):
    A = sp.csr_matrix(np.array([[1.0, 2.0], [0.0, 3.0], [4.0, 0.0]]))
    l = np.array([-1.0, -np.inf, 0.0])
    u = np.array([np.inf, 5.0, 0.0])
    problem = _problem(np.zeros((2, 2)), [1.0, 1.0], A, l, u)
    fake = fake_cuopt.returns("Optimal", x=[0.0, 0.0], y=[0.0, 0.0, 0.0], objective=0.0)

    result = CuOptSolverAdapter({"verbose": False}).solve(problem, tmp_path)

    data, indices, indptr = fake.model_calls["set_csr_constraint_matrix"]
    np.testing.assert_array_equal(data, A.data)
    np.testing.assert_array_equal(indices, A.indices)
    np.testing.assert_array_equal(indptr, A.indptr)
    np.testing.assert_array_equal(fake.model_calls["set_constraint_lower_bounds"][0], l)
    np.testing.assert_array_equal(fake.model_calls["set_constraint_upper_bounds"][0], u)
    assert result.info["free_rows_dropped"] == 0
    assert result.kkt is not None


def _bounded_lp(declared=True) -> ProblemData:
    """min 2 x1 - x2 + x3 with x1 + x2 = 4 between the bounds x1 >= 1,
    x2 <= 5 (inactive), 0 <= x3 <= 2 and a free x4: x = (1, 3, 0, 0), and in
    the harness's signs y = 1 on the equality and -3, 0, -1, 0 on the bounds."""
    A = np.array([[1.0, 0, 0, 0], [1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    problem = _problem(np.zeros((4, 4)), [2.0, -1.0, 1.0, 0.0], A,
                       [1.0, 4.0, -1e20, 0.0, -np.inf], [np.inf, 4.0, 5.0, 2.0, 1e20])
    if declared:
        problem.data["variable_bounds"] = {"rows": np.array([0, 2, 3, 4]), "columns": np.arange(4)}
    return problem


def test_declared_bounds_go_to_cuopt_as_bounds_on_variables(fake_cuopt, tmp_path: Path):
    # cuOpt's signs: its duals and reduced costs are minus the harness's.
    fake = fake_cuopt.returns("Optimal", x=[1.0, 3.0, 0.0, 0.0], y=[-1.0], z=[3.0, 0.0, 1.0, 0.0], objective=-1.0)

    result = CuOptSolverAdapter({"verbose": False}).solve(_bounded_lp(), tmp_path)

    data, indices, indptr = fake.model_calls["set_csr_constraint_matrix"]
    sent = sp.csr_matrix((data, indices, indptr), shape=(1, 4)).toarray()
    np.testing.assert_array_equal(sent, [[1.0, 1.0, 0.0, 0.0]])
    np.testing.assert_array_equal(fake.model_calls["set_constraint_lower_bounds"][0], [4.0])
    np.testing.assert_array_equal(fake.model_calls["set_constraint_upper_bounds"][0], [4.0])
    np.testing.assert_array_equal(fake.model_calls["set_variable_lower_bounds"][0], [1.0, -np.inf, 0.0, -np.inf])
    np.testing.assert_array_equal(fake.model_calls["set_variable_upper_bounds"][0], [np.inf, 5.0, 2.0, np.inf])
    assert result.info["variable_bounds"] == 4
    # The free variable's row is one of the bounds, not a free row left out.
    assert result.info["free_rows_dropped"] == 0
    assert result.status == status.OPTIMAL
    for residual in ("primal_res_rel", "dual_res_rel", "comp_slack_rel", "duality_gap_rel"):
        assert result.kkt[residual] == pytest.approx(0.0, abs=1e-12), residual


@pytest.mark.parametrize("z", [[-3.0, 0.0, -1.0, 0.0], [3.0, 0.0, 1.0, 0.5]],
                         ids=["the other sign", "a multiplier on the free variable"])
def test_reduced_costs_that_fit_no_bound_are_dual_residual(fake_cuopt, tmp_path: Path, z):
    c_minus_aty = np.array([3.0, 0.0, 1.0, 0.0])
    q_shift = np.asarray(z) - c_minus_aty if z[3] else np.zeros(4)
    problem = _bounded_lp()
    problem.data["q"] = problem.data["q"] + q_shift
    fake_cuopt.returns("Optimal", x=[1.0, 3.0, 0.0, 0.0], y=[-1.0], z=z, objective=-1.0)

    result = CuOptSolverAdapter({"verbose": False}).solve(problem, tmp_path)

    assert result.kkt["dual_res_rel"] > 0.1


def test_undeclared_bounds_stay_rows_and_reduced_costs_are_not_read(fake_cuopt, tmp_path: Path):
    fake = fake_cuopt.returns("Optimal", x=[1.0, 3.0, 0.0, 0.0], y=[3.0, -1.0, 0.0, 1.0], z=[9.0] * 4, objective=-1.0)

    result = CuOptSolverAdapter({"verbose": False}).solve(_bounded_lp(declared=False), tmp_path)

    np.testing.assert_array_equal(fake.model_calls["set_constraint_lower_bounds"][0], [1.0, 4.0, -np.inf, 0.0])
    assert np.isneginf(fake.model_calls["set_variable_lower_bounds"][0]).all()
    assert np.isposinf(fake.model_calls["set_variable_upper_bounds"][0]).all()
    assert result.info["variable_bounds"] == 0 and result.info["free_rows_dropped"] == 1
    assert result.kkt["dual_res_rel"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("empty_row", [False, True])
def test_bounds_alone_stay_rows(fake_cuopt, tmp_path: Path, empty_row):
    # cuOpt 26.10.1 answers a constraint matrix without entries with a
    # ValidationError. min x1 - x2 with x1 >= 1 and x2 <= 3.
    A = np.vstack([np.eye(2), np.zeros((int(empty_row), 2))])
    problem = _problem(np.zeros((2, 2)), [1.0, -1.0], A, [1.0, -np.inf, 0.0][:len(A)], [np.inf, 3.0, 1.0][:len(A)])
    problem.data["variable_bounds"] = {"rows": np.arange(2), "columns": np.arange(2)}
    fake = fake_cuopt.returns("Optimal", x=[1.0, 3.0], y=[1.0, -1.0, 0.0][:len(A)], z=[0.0, 0.0], objective=-2.0)

    result = CuOptSolverAdapter({"verbose": False}).solve(problem, tmp_path)

    assert fake.model_calls["set_csr_constraint_matrix"][0].size == 2
    assert np.isneginf(fake.model_calls["set_variable_lower_bounds"][0]).all()
    assert result.info["variable_bounds"] == 0
    assert result.kkt["dual_res_rel"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("z", [[], [3.0, np.nan, 1.0, 0.0]], ids=["none", "not finite"])
def test_a_point_without_the_bounds_multipliers_is_not_checked(fake_cuopt, tmp_path: Path, z):
    fake_cuopt.returns("NumericalError", x=[1.0, 3.0, 0.0, 0.0], y=[-1.0], z=z)

    result = CuOptSolverAdapter({"verbose": False}).solve(_bounded_lp(), tmp_path)

    assert result.status == status.SOLVER_ERROR
    assert result.kkt is None
