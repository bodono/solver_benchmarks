"""Rows a loader declares to be bounds on variables (``qp["variable_bounds"]``),
and the adapters that pass them to their solver as such."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from solver_benchmarks.analysis import kkt
from solver_benchmarks.core import status
from solver_benchmarks.core.problem import QP, ProblemData
from solver_benchmarks.datasets import get_dataset
from solver_benchmarks.solvers import get_solver
from solver_benchmarks.solvers.qp_split import split_variable_bounds, with_bound_duals

INF = np.inf
REPO_ROOT = Path(__file__).resolve().parents[1]

# The solvers that are given the bounds, with settings that solve the small
# problems here to about 1e-8.
SOLVERS = {
    "highs": ("highs", {}),
    "piqp-sparse": ("piqp", {"eps_abs": 1e-9, "eps_rel": 1e-9}),
    "piqp-dense": ("piqp", {"eps_abs": 1e-9, "eps_rel": 1e-9, "dense": True}),
    "pdlp": ("pdlp", {"eps_abs": 1e-9, "eps_rel": 1e-9, "time_limit": 20}),
    # Needs an NVIDIA GPU, so CI skips it.
    "cuopt": ("cuopt", {"eps": 1e-8, "time_limit": 20}),
}


def _qp(p, q, rows, l, u, bounds=None) -> dict:
    a = sp.csc_matrix(np.asarray(rows, dtype=float))
    n = len(q)
    qp = {
        "P": sp.csc_matrix((n, n)) if p is None else sp.csc_matrix(np.asarray(p, dtype=float)),
        "q": np.asarray(q, dtype=float), "r": 0.0, "A": a,
        "l": np.asarray(l, dtype=float), "u": np.asarray(u, dtype=float), "n": n, "m": a.shape[0],
    }
    if bounds is not None:
        qp["variable_bounds"] = {"rows": np.array(list(bounds)), "columns": np.array(list(bounds.values()))}
    return qp


def _solve(which: str, qp: dict, tmp_path: Path):
    name, settings = SOLVERS[which]
    if not get_solver(name).is_available():
        pytest.skip(f"{name} not installed")
    problem = ProblemData(dataset_id="test", name="bounds", kind=QP, data=qp)
    return get_solver(name)({"verbose": False, **settings}).solve(problem, tmp_path)


def _mixed(p=None) -> dict:
    """Six variables with a lower bound, an upper bound, both, a fixed value
    and none (twice), their bounds among the rows, and a row that is free."""
    return _qp(
        p, [2, -1, 1, 5, 1, 0],
        [
            [1, 0, 0, 0, 0, 0],   # x1 >= 1
            [1, 0, 0, 0, 1, 0],   # x1 + x5 = 4
            [0, 1, 0, 0, 0, 0],   # x2 <= 3
            [0, 0, 1, 0, 0, 0],   # -1 <= x3 <= 2
            [1, 1, 1, 1, 1, 1],   # free
            [0, 0, 0, 1, 0, 0],   # x4 = 2
            [0, 0, 1, 0, 0, 1],   # x3 + x6 = 0
            [0, 0, 0, 0, 0, 1],   # -10 <= x6 <= 10, inactive
        ],
        [1, 4, -INF, -1, -INF, 2, 0, -10],
        [INF, 4, 3, 2, INF, 2, 0, 10],
        {0: 0, 2: 1, 3: 2, 5: 3, 7: 5},
    )


# The optimum of both problems is at X; the multipliers follow by hand, each
# minus what q + Px and the other rows leave in its column. The LP's P is
# zero; the QP's changes every multiplier and not the optimum.
X = [1, 3, -1, 2, 3, 1]
MIXED = {
    "lp": (None, [-1, -1, 1, -1, 0, -5, 0, 0]),
    "qp": (np.diag([0, 0.2, 0, 1, 0.1, 0.5]), [-0.7, -1.3, 0.4, -0.5, 0, -7, -0.5, 0]),
}


@pytest.mark.parametrize("which", list(SOLVERS))
@pytest.mark.parametrize("kind", list(MIXED))
@pytest.mark.parametrize("declared", [True, False], ids=["declared", "rows alone"])
def test_multipliers_of_every_kind_of_bound(which, kind, declared, monkeypatch, tmp_path):
    if (which, kind) == ("pdlp", "qp"):
        pytest.skip("PDLP solves LPs only")
    p, y = MIXED[kind]
    qp = _mixed(p)
    if not declared:
        del qp["variable_bounds"]
    seen = {}
    real = kkt.qp_residuals

    def record(*args):
        seen["x"], seen["y"] = args[5], args[6]
        return real(*args)

    monkeypatch.setattr(kkt, "qp_residuals", record)
    result = _solve(which, qp, tmp_path)
    assert result.status == status.OPTIMAL
    np.testing.assert_allclose(seen["x"], X, atol=1e-4)
    np.testing.assert_allclose(seen["y"], y, atol=1e-4)
    # PIQP keeps the fixed variable's row as an equality.
    given = 4 if which.startswith("piqp") else 5
    assert result.info["variable_bounds"] == (given if declared else 0)


def _primal_infeasible() -> dict:
    # x1 - x2 = 3 with x1 <= 1 and x2 >= 0: the certificate needs both bounds.
    return _qp(None, [0, 0], [[1, -1], [1, 0], [0, 1]], [3, -INF, 0], [3, 1, INF], {1: 0, 2: 1})


def _dual_infeasible() -> dict:
    # min -x1 - x2 with x1 - x2 <= 1 and x >= 0.
    return _qp(None, [-1, -1], [[1, -1], [1, 0], [0, 1]], [-INF, 0, 0], [1, INF, INF], {1: 0, 2: 1})


# cuOpt's API exposes no certificate.
@pytest.mark.parametrize("which", [which for which in SOLVERS if which != "cuopt"])
@pytest.mark.parametrize("make, claim", [
    (_primal_infeasible, status.PRIMAL_INFEASIBLE),
    (_dual_infeasible, status.DUAL_INFEASIBLE),
])
def test_certificates_cover_the_bounds(which, make, claim, tmp_path):
    qp = make()
    if which.startswith("piqp") and claim == status.PRIMAL_INFEASIBLE:
        # piqp 0.6 runs small problems to its iteration limit, bounds or rows.
        qp = get_dataset("netlib")(repo_root=REPO_ROOT, subset="infeasible").load_problem("bgprtr").qp
    result = _solve(which, qp, tmp_path)
    assert result.status == claim
    assert result.info["variable_bounds"] == qp["variable_bounds"]["rows"].size
    assert result.kkt["certificate"] == claim
    assert result.kkt["valid"]


@pytest.mark.parametrize("which", list(SOLVERS))
def test_a_second_bound_on_a_variable_is_not_lost(which, tmp_path):
    # x >= 0 and, in a second row, x >= 1.
    qp = _qp(None, [1], [[1], [1]], [0, 1], [INF, 5], {0: 0, 1: 0})
    result = _solve(which, qp, tmp_path)
    assert result.status == status.OPTIMAL
    assert result.objective_value == pytest.approx(1.0, abs=1e-4)
    assert result.info["variable_bounds"] == 1


@pytest.mark.parametrize("which", list(SOLVERS))
def test_a_problem_of_bounds_alone_is_checked(which, tmp_path):
    # PDLP returns no row duals for it, which read as no dual at all, and
    # cuOpt refuses it unless the bounds are rows.
    qp = _qp(None, [1, -1], [[1, 0], [0, 1]], [1, -INF], [INF, 3], {0: 0, 1: 1})
    result = _solve(which, qp, tmp_path)
    assert result.status == status.OPTIMAL
    for residual in ("primal_res_rel", "dual_res_rel", "comp_slack_rel", "duality_gap_rel"):
        assert abs(result.kkt[residual]) < 1e-4, residual


def test_highs_certifies_an_unbounded_problem_of_bounds_alone(tmp_path):
    # HiGHS gives no ray for an LP without a matrix entry: the bounds stay rows.
    qp = _qp(None, [1, -1], [[1, 0], [0, 1], [1, 1]], [0, 0, -INF], [INF, INF, INF], {0: 0, 1: 1})
    result = _solve("highs", qp, tmp_path)
    assert result.status == status.DUAL_INFEASIBLE
    assert result.info["variable_bounds"] == 0
    assert result.kkt["valid"] and result.kkt["cert_proof"]


@pytest.mark.parametrize("which", list(SOLVERS))
def test_crossed_bounds_are_infeasible(which, tmp_path):
    qp = _qp(None, [1, 1], [[1, 1], [1, 0], [0, 1]], [0, 2, 0], [10, 1, INF], {1: 0, 2: 1})
    assert _solve(which, qp, tmp_path).status != status.OPTIMAL


def test_split_keeps_undeclared_second_and_fixed_rows():
    rows = np.eye(3)[[0, 1, 1, 2, 2]]
    qp = _qp(None, [0, 0, 0], rows, [0, -1e20, -1, 2, 0], [1e20, 4, 1, 2, 9], {0: 0, 1: 1, 2: 1, 3: 2})
    bounds = split_variable_bounds(qp)
    # Row 2 is a second bound on variable 1, and row 4 is not declared.
    assert bounds.rows.tolist() == [0, 1, 3] and bounds.columns.tolist() == [0, 1, 2]
    assert bounds.general.tolist() == [False, False, True, False, True]
    assert bounds.lower.tolist() == [0, -INF, 2] and bounds.upper.tolist() == [INF, 4, 2]
    assert split_variable_bounds(qp, fixed=False).rows.tolist() == [0, 1]
    # Multipliers go back to their rows, but not one on a side with no bound.
    y = with_bound_duals([0, 0, 7, 0, 8], bounds, [-1, -2, 3])
    assert y.tolist() == [-1, 0, 7, 3, 8]

    del qp["variable_bounds"]
    bounds = split_variable_bounds(qp)
    assert bounds.general.all() and np.isneginf(bounds.lower).all() and np.isposinf(bounds.upper).all()


@pytest.mark.parametrize("matrix_format", ["csc", "csr", "coo", "dense"])
def test_a_wrong_declaration_is_refused(matrix_format):
    rows = [[1, 1], [0, 1], [2, 0], [1, 0]]

    def problem(bound_rows, columns):
        qp = _qp(None, [0, 0], rows, [0] * 4, [1] * 4)
        qp["A"] = qp["A"].toarray() if matrix_format == "dense" else qp["A"].asformat(matrix_format)
        qp["variable_bounds"] = {"rows": bound_rows, "columns": columns}
        return ProblemData(dataset_id="test", name="declared", kind=QP, data=qp)

    problem([1, 3], [1, 0])
    problem([], [])
    for bound_rows, columns, message in [
        ([1], [1, 0], "one length"),
        ([4], [0], "integers from 0 to 3"),
        ([1], [2], "integers from 0 to 1"),
        ([1.0], [1], "integers"),
        ([1, 1], [1, 1], "more than once"),
        ([1, 0], [1, 0], "row 0 of A is variable 0"),  # two entries
        ([2], [0], "not a single 1"),                  # the entry 2
        ([1], [0], "not a single 1"),                  # another column
    ]:
        with pytest.raises(ValueError, match=message) as refused:
            problem(bound_rows, columns)
        assert "'declared'" in str(refused.value)


def test_pdlp_counts_a_multiplier_on_a_far_bound_as_residual():
    """The rule of PDLP's own stopping test: a bound further from x than x is
    from zero is infinite to it."""
    from types import SimpleNamespace

    from solver_benchmarks.solvers.pdlp_adapter import _drop_far_bound_duals

    qp = _qp(None, [0] * 4, np.eye(4), [0, 0, -1, 0], [1e6, 1e6, 1, INF], {i: i for i in range(4)})
    x, bound_dual = np.array([5.0, 5, 1, 0]), np.array([0.1, -0.2, 3, -4])
    rule = "handle_some_primal_gradients_on_finite_bounds_as_residuals"
    dropped = _drop_far_bound_duals(x, bound_dual, split_variable_bounds(qp), SimpleNamespace(**{rule: True}))
    assert dropped.tolist() == [0, -0.2, 3, -4]
    kept = _drop_far_bound_duals(x, bound_dual, split_variable_bounds(qp), SimpleNamespace(**{rule: False}))
    assert kept.tolist() == bound_dual.tolist()


@pytest.mark.parametrize("subset, name, claim", [
    ("feasible", "sierra", status.OPTIMAL), ("infeasible", "mondou2", status.PRIMAL_INFEASIBLE),
])
def test_pdlp_points_with_far_bounds_verify(subset, name, claim, tmp_path):
    if not get_solver("pdlp").is_available():
        pytest.skip("pdlp not installed")
    problem = get_dataset("netlib")(repo_root=REPO_ROOT, subset=subset).load_problem(name)
    settings = {"verbose": False, "eps_abs": 1e-4, "eps_rel": 1e-4, "time_limit": 30}
    result = get_solver("pdlp")(settings).solve(problem, tmp_path)
    assert result.status == claim
    if claim == status.OPTIMAL:
        assert max(result.kkt[f"{part}_rel"] for part in ("primal_res", "dual_res", "duality_gap")) < 1e-3
    else:
        assert result.kkt["valid"]


def test_pdlp_model_has_the_bounds_and_only_the_other_rows():
    pytest.importorskip("ortools.linear_solver.linear_solver_pb2")
    from solver_benchmarks.solvers.pdlp_adapter import _build_lp_model_from_qp

    model = _build_lp_model_from_qp(_mixed())
    assert [(v.lower_bound, v.upper_bound) for v in model.variable] == [
        (1, INF), (-INF, 3), (-1, 2), (2, 2), (-INF, INF), (-10, 10)
    ]
    assert [(list(c.var_index), c.lower_bound, c.upper_bound) for c in model.constraint] == [
        ([0, 4], 4, 4), ([2, 5], 0, 0)
    ]


def test_pdlp_size_check_leaves_out_the_rows_passed_as_bounds(monkeypatch, tmp_path):
    from solver_benchmarks.solvers import pdlp_adapter as mod

    sizes = []

    def stop(*size):
        sizes.append(size)
        return "too large"

    monkeypatch.setattr(mod, "_import_ortools", lambda: None)
    monkeypatch.setattr(mod, "_preflight_model_size", stop)
    qp = _mixed()
    problem = ProblemData(dataset_id="test", name="size", kind=QP, data=qp)
    assert mod.PDLPSolverAdapter({}).solve(problem, tmp_path) == "too large"
    # Without the free row the matrix need not be copied to be counted.
    keep = np.array([0, 1, 2, 3, 5, 6, 7])
    small = dict(qp, A=sp.csc_matrix(qp["A"][keep]), l=qp["l"][keep], u=qp["u"][keep], m=7)
    small["variable_bounds"] = {"rows": np.array([0, 2, 3, 4, 6]), "columns": qp["variable_bounds"]["columns"]}
    problem = ProblemData(dataset_id="test", name="size", kind=QP, data=small)
    monkeypatch.setattr(mod.sp, "csr_matrix", lambda *_args: pytest.fail("unnecessary sparse copy"))
    assert mod.PDLPSolverAdapter({}).solve(problem, tmp_path) == "too large"
    assert sizes == [(6, 2, 4), (6, 2, 4)]
