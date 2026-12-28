"""Round-trip tests for the QP-split helpers used by piqp/proxqp, and the KKT
records of the adapters that solve a QP in cone form.

These helpers were entirely uncovered before; a sign error in
combine_qp_duals would silently feed the wrong dual into KKT.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from solver_benchmarks.analysis import kkt
from solver_benchmarks.core import status
from solver_benchmarks.core.problem import QP, ProblemData
from solver_benchmarks.solvers import get_solver
from solver_benchmarks.solvers.cone_layout import qp_kkt_from_cone
from solver_benchmarks.solvers.qp_split import (
    combine_qp_duals,
    dual_from_lower_upper,
    split_qp_for_range_constraints,
)


def _qp_with_eq_and_ineq() -> dict:
    return {
        "P": sp.csc_matrix(np.eye(2)),
        "q": np.array([0.0, 0.0]),
        "A": sp.csc_matrix([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
        "l": np.array([1.0, 0.0, -np.inf]),
        "u": np.array([1.0, np.inf, 2.0]),
        "n": 2,
        "m": 3,
        "obj_type": "min",
    }


def test_split_qp_separates_eq_and_ineq_rows():
    qp = _qp_with_eq_and_ineq()
    p, q, aeq, b, g, h_l, h_u, eq_idx, ineq_idx = split_qp_for_range_constraints(qp)
    assert p.shape == (2, 2)
    assert q.tolist() == [0.0, 0.0]
    assert aeq is not None
    assert aeq.toarray().tolist() == [[1.0, 1.0]]
    assert b.tolist() == [1.0]
    assert g is not None
    # Two ineq rows preserved.
    assert g.toarray().tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert h_l.tolist() == [0.0, -np.inf]
    assert h_u.tolist() == [np.inf, 2.0]
    assert eq_idx.tolist() == [0]
    assert ineq_idx.tolist() == [1, 2]


def test_combine_qp_duals_round_trip_preserves_row_alignment():
    """eq + ineq slots must be deposited at the original row indices."""
    qp = _qp_with_eq_and_ineq()
    _, _, _, _, _, _, _, eq_idx, ineq_idx = split_qp_for_range_constraints(qp)
    eq_dual = np.array([3.0])
    ineq_dual = np.array([1.0, -2.0])
    y = combine_qp_duals(qp["A"].shape[0], eq_idx, eq_dual, ineq_idx, ineq_dual)
    assert y is not None
    # Row 0 (eq) -> 3.0, row 1 (first ineq) -> 1.0, row 2 (second ineq) -> -2.0.
    assert y.tolist() == [3.0, 1.0, -2.0]


def test_combine_qp_duals_returns_none_when_both_missing():
    assert combine_qp_duals(3, np.array([0]), None, np.array([1, 2]), None) is None


def test_dual_from_lower_upper_handles_one_sided_inputs():
    # OSQP-style returns lower / upper duals separately; the canonical
    # QP dual is upper - lower.
    z_l = np.array([0.0, 1.0])
    z_u = np.array([2.0, 0.0])
    assert dual_from_lower_upper(z_l, z_u).tolist() == [2.0, -1.0]
    # Either side absent should not crash; absent side acts as zero.
    assert dual_from_lower_upper(None, np.array([1.0, 2.0])).tolist() == [1.0, 2.0]
    assert dual_from_lower_upper(np.array([1.0, 2.0]), None).tolist() == [-1.0, -2.0]
    assert dual_from_lower_upper(None, None) is None


def test_normalize_qp_bounds_uses_the_transform_layer_cutoff():
    from solver_benchmarks.solvers.qp_split import normalize_qp_bounds

    # +-1e20 is the documented sentinel; MM .mat files store it with a few ULPs
    # of error and split_qp_bounds (like the MM and QPS readers) treats every
    # |bound| >= 1e19 as infinite. A wrong-signed huge bound is data.
    l = np.array([-1e20, -9.999999999999998e19, -5e19, -1e18, 2e19, 0.0])
    u = np.array([1e20, 9.999999999999998e19, 5e19, 1e18, 3e19, -2e19])
    lo, hi = normalize_qp_bounds(l, u)
    assert lo.tolist() == [-np.inf, -np.inf, -np.inf, -1e18, 2e19, 0.0]
    assert hi.tolist() == [np.inf, np.inf, np.inf, 1e18, np.inf, -2e19]
    # The inputs are not modified in place.
    assert l[0] == -1e20 and u[0] == 1e20


def test_split_qp_treats_near_sentinel_bounds_as_infinite():
    qp = _qp_with_eq_and_ineq()
    qp["l"] = np.array([1.0, 0.0, -9.999999999999998e19])
    qp["u"] = np.array([1.0, 5e19, 2.0])
    *_, h_l, h_u, _, ineq_idx = split_qp_for_range_constraints(qp)
    assert ineq_idx.tolist() == [1, 2]
    assert h_l.tolist() == [0.0, -np.inf]
    assert h_u.tolist() == [np.inf, 2.0]


@pytest.mark.parametrize("free_bound", [np.inf, 1e20, 9.999999999999998e19])
def test_split_qp_drops_free_rows_and_maps_their_duals_to_zero(free_bound):
    qp = _qp_with_eq_and_ineq()
    qp["A"] = sp.csc_matrix([[1.0, 1.0], [1.0, 0.0], [3.0, 4.0], [0.0, 1.0]])
    qp["l"] = np.array([1.0, 0.0, -free_bound, -np.inf])
    qp["u"] = np.array([1.0, np.inf, free_bound, 2.0])
    qp["m"] = 4
    _, _, aeq, b, g, h_l, h_u, eq_idx, ineq_idx = split_qp_for_range_constraints(qp)
    # Row 2 constrains nothing and is not handed to the solver.
    assert eq_idx.tolist() == [0]
    assert ineq_idx.tolist() == [1, 3]
    assert g.toarray().tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert h_l.tolist() == [0.0, -np.inf]
    assert h_u.tolist() == [np.inf, 2.0]
    y = combine_qp_duals(4, eq_idx, np.array([3.0]), ineq_idx, np.array([1.0, -2.0]))
    assert y.tolist() == [3.0, 1.0, 0.0, -2.0]


def test_split_qp_with_only_free_rows_has_no_inequalities():
    qp = _qp_with_eq_and_ineq()
    qp["A"] = sp.csc_matrix([[1.0, 1.0]])
    qp["l"] = np.array([-np.inf])
    qp["u"] = np.array([np.inf])
    _, _, aeq, b, g, h_l, h_u, eq_idx, ineq_idx = split_qp_for_range_constraints(qp)
    assert aeq is None and g is None and h_l is None and h_u is None
    assert eq_idx.size == 0 and ineq_idx.size == 0


# --- a QP solved in cone form ----------------------------------------------------


def test_a_qp_solved_in_cone_form_is_held_to_the_qp_gap():
    # min -1e-4 x, -1e4 <= x <= 1e4, at x = 1e4 with multiplier 5e-5 on both
    # sides: they cancel in the stationarity condition, whose residual 1e-4 is
    # small, and add 1 to the cone form's gap, which hides that the primal
    # objective is -1 and the dual one 0.
    box = 1e4
    qp = {"P": sp.csc_matrix((1, 1)), "q": np.array([-1e-4]), "A": sp.eye(1, format="csc"),
          "l": np.array([-box]), "u": np.array([box])}
    x, y = np.array([box]), np.array([5e-5, 5e-5])
    a, b = sp.csc_matrix([[1.0], [-1.0]]), np.array([box, box])
    cone = kkt.cone_residuals(qp["P"], qp["q"], a, b, {"l": 2}, x, y, b - a @ x)
    record = qp_kkt_from_cone(status.OPTIMAL, qp, x, y, 0)
    assert cone["dual_res_rel"] < 1e-3 and record["dual_res_rel"] == pytest.approx(cone["dual_res_rel"])
    assert cone["duality_gap_rel"] < 1e-12
    assert record["duality_gap_rel"] == pytest.approx(0.5)


def test_a_qp_solved_in_cone_form_gets_a_record_of_what_was_returned():
    # Row 0 is an equality, row 1 has both bounds, row 2 only a lower one: the
    # solver's rows are [eq 0; upper 1; lower 1; lower 2].
    qp = {"P": sp.eye(2, format="csc"), "q": np.array([1.0, -1.0]),
          "A": sp.csc_matrix([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
          "l": np.array([1.0, -1.0, -3.0]), "u": np.array([1.0, 2.0, np.inf])}
    x, y = np.array([0.5, 0.5]), np.array([0.25, 0.5, 0.125, 2.0])
    expected = kkt.qp_residuals(qp["P"], qp["q"], qp["A"], qp["l"], qp["u"], x, np.array([0.25, 0.375, -2.0]))
    for returned in status.ANY_FEASIBLE:
        assert qp_kkt_from_cone(returned, qp, x, y, 1) == expected
    primal = qp_kkt_from_cone(status.PRIMAL_INFEASIBLE_INACCURATE, qp, None, y, 1)
    assert primal["certificate"] == status.PRIMAL_INFEASIBLE
    dual = qp_kkt_from_cone(status.DUAL_INFEASIBLE, qp, np.array([-1.0, 1.0]), None, 1)
    assert dual["certificate"] == status.DUAL_INFEASIBLE and dual["qtx"] == pytest.approx(-2.0)
    # Nothing to judge: no answer, an ambiguous status, a missing or NaN vector.
    for returned, x_given, y_given in [
        (None, x, y), (status.PRIMAL_OR_DUAL_INFEASIBLE, x, y), (status.OPTIMAL, None, None),
        (status.OPTIMAL, x, None), (status.OPTIMAL, x, y * np.nan), (status.PRIMAL_INFEASIBLE, x, None),
    ]:
        assert qp_kkt_from_cone(returned, qp, x_given, y_given, 1) is None


@pytest.mark.parametrize("solver", ["clarabel", "qtqp", "cpo3", "ecos", "cvxopt"])
@pytest.mark.parametrize("lower, upper", [
    ([0.0, 0.0], [np.inf, np.inf]),
    ([1.0, 1.0], [1.0, 1.0]),
    ([1.0, -2.0], [1.0, -0.5]),
])
def test_cone_form_adapters_record_the_qp_residuals(solver, lower, upper, tmp_path):
    adapter = get_solver(solver)
    if not adapter.is_available():
        pytest.skip(f"{solver} not installed")
    qp = {"P": sp.csc_matrix([[2.0, 0.5], [0.5, 1.0]]), "q": np.array([1.0, 1.0]), "A": sp.eye(2, format="csc"),
          "l": np.array(lower), "u": np.array(upper)}
    result = adapter({"verbose": False}).solve(ProblemData("test", "p", QP, qp), tmp_path)
    assert result.status == status.OPTIMAL
    assert result.kkt["form"] == "qp"
    assert max(result.kkt[key] for key in ("primal_res_rel", "dual_res_rel", "duality_gap_rel")) < 1e-3
