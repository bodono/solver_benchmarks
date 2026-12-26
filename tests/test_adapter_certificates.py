"""Infeasibility certificates of the adapters that run here, checked end to end.

Each installed adapter solves known infeasible and unbounded problems. The
certificate it records must pass the harness's verification at ``BUG_TOL``,
and the same solve with the certificate corrupted on its way out of the
library (its sign flipped, the likeliest conversion error, or that of its
largest entry) must fail it.
Gurobi, CPLEX, MOSEK and cuOpt are not installed here; their conversions are
pinned against fakes in test_commercial_adapters_fake.py and
test_mosek_adapter_fake.py.
"""

from __future__ import annotations

import time
import types
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from solver_benchmarks.analysis.kkt import CERT_TOL
from solver_benchmarks.analysis.verify import classify
from solver_benchmarks.core import status
from solver_benchmarks.core.problem import CONE, QP, ProblemData
from solver_benchmarks.solvers import get_solver

INF = np.inf


def _qp(p, q, a, lower, upper) -> dict:
    a = sp.csc_matrix(np.asarray(a, dtype=float))
    n = a.shape[1]
    return {
        "P": sp.csc_matrix((n, n)) if p is None else sp.csc_matrix(np.asarray(p, dtype=float)),
        "q": np.asarray(q, dtype=float),
        "A": a,
        "l": np.asarray(lower, dtype=float),
        "u": np.asarray(upper, dtype=float),
        "n": n,
        "m": a.shape[0],
        "obj_type": "min",
    }


def _infeasible_lp() -> dict:
    # x1 + x2 <= 1, x1 >= 1, a free row (left out by HiGHS), 1 <= x2 <= 2:
    # the first row minus the second and fourth gives 0 <= -1.
    return _qp(None, [1.0, 1.0], [[1, 1], [1, 0], [5, 7], [0, 1]], [-INF, 1, -INF, 1], [1, INF, INF, 2])


def _infeasible_equality_lp() -> dict:
    # x1 + x2 = 3 with 0 <= x1 <= 1 and 0 <= x2 <= 1.
    return _qp(None, [0.0, 0.0], [[1, 1], [1, 0], [0, 1]], [3, 0, 0], [3, 1, 1])


def _infeasible_qp() -> dict:
    return _qp(np.eye(2), [1.0, 1.0], [[1, 1], [1, 0], [0, 1]], [-INF, 1, 1], [1, INF, INF])


def _unbounded_lp() -> dict:
    # min -x1 - x2 with x1 - x2 <= 1, x1, x2 >= 0 and a free row: ray (1, 1).
    return _qp(None, [-1.0, -1.0], [[1, -1], [1, 0], [0, 1], [1, 1]], [-INF, 0, 0, -INF], [1, INF, INF, INF])


def _unbounded_qp() -> dict:
    # min x1^2 / 2 - x2 with x2 >= 0, -1 <= x1 <= 1.
    return _qp(np.diag([1.0, 0.0]), [0.0, -1.0], [[0, 1], [1, 0]], [0, -1], [INF, 1])


def _netlib(name: str) -> ProblemData:
    from solver_benchmarks.datasets import get_dataset

    repo_root = Path(__file__).resolve().parent.parent
    return get_dataset("netlib")(repo_root=repo_root, subset="infeasible").load_problem(name)


def _problem(data) -> ProblemData:
    return data if isinstance(data, ProblemData) else ProblemData("test", "p", QP, data)


def _adapter(name: str, settings: dict):
    adapter_cls = get_solver(name)
    if not adapter_cls.is_available():
        pytest.skip(f"{name} not installed")
    return adapter_cls(settings)


# The tolerance the verification is made at here: what a conversion error
# fails by orders of magnitude (a wrong sign gives cert_res = inf, a wrong
# row one of order one), not the solver's accuracy. At ten times what the
# settings request, a solver release with looser certificates turns the test
# red with no bug (PIQP 0.7.0's NETLIB bgprtr has cert_res 1.4e-6 against
# 1e-7; 0.6.4's 2.4e-8).
BUG_TOL = CERT_TOL


# Every problem here is infeasible or unbounded by construction (the NETLIB
# ones are labelled infeasible), of the kind each test asserts the solver
# claims before verifying it. The verification is told that known outcome, as
# it is for a labelled dataset, so a certificate of a non-simplex solver (not
# a proof, see kkt.cert_proof) is held to BUG_TOL.
KNOWN_OUTCOME = {status.PRIMAL_INFEASIBLE: status.EXPECT_INFEASIBLE, status.DUAL_INFEASIBLE: status.EXPECT_UNBOUNDED}


def _verdict(result):
    """The verification of ``result`` at ``BUG_TOL``, on a problem whose known
    outcome is the kind it claims."""
    view = {"status": result.status, "kkt": result.kkt, "expected_status": KNOWN_OUTCOME.get(result.status)}
    return classify(view, tolerance=lambda: BUG_TOL)


def _flip(values):
    return -np.asarray(values, dtype=float)


def _negate_largest(values):
    values = np.array(values, dtype=float)
    values[np.argmax(np.abs(values))] *= -1.0
    return values


# A sign convention read the wrong way round, for the whole certificate or
# for one row (as a mistake on one kind of row, say range rows, would do).
CORRUPTIONS = {"sign flipped": _flip, "largest entry negated": _negate_largest}


# ---------------------------------------------------------------------------
# HiGHS: getDualRay / getPrimalRay


HIGHS_SETTINGS = {"verbose": False}

HIGHS_CLAIMS = [
    pytest.param(_infeasible_lp, status.PRIMAL_INFEASIBLE, id="lp-infeasible-free-and-range-rows"),
    pytest.param(_infeasible_equality_lp, status.PRIMAL_INFEASIBLE, id="lp-infeasible-equality"),
    pytest.param(_infeasible_qp, status.PRIMAL_INFEASIBLE, id="qp-infeasible"),
    pytest.param(_unbounded_lp, status.DUAL_INFEASIBLE, id="lp-unbounded"),
    # NETLIB: HiGHS proves these on the presolved LP, so the ray comes from
    # the re-solve getDualRay makes without presolve.
    pytest.param(lambda: _netlib("bgprtr"), status.PRIMAL_INFEASIBLE, id="netlib-bgprtr"),
    pytest.param(lambda: _netlib("woodinfe"), status.PRIMAL_INFEASIBLE, id="netlib-woodinfe"),
    pytest.param(lambda: _netlib("forest6"), status.PRIMAL_INFEASIBLE, id="netlib-forest6"),
]


@pytest.mark.parametrize("make, claim", HIGHS_CLAIMS)
def test_highs_certificate_passes_the_verification(make, claim, tmp_path):
    result = _adapter("highs", HIGHS_SETTINGS).solve(_problem(make()), tmp_path)
    assert result.status == claim
    assert result.kkt is not None and result.kkt["certificate"] == claim
    assert "cert_proof" in result.kkt
    verdict = _verdict(result)
    assert (verdict.verdict, verdict.status) == ("kept", claim), verdict.reason
    assert result.info["certificate_seconds"] >= 0.0
    assert "certificate_unavailable" not in result.info


@pytest.mark.parametrize("make, claim", HIGHS_CLAIMS[:4])
def test_highs_simplex_ray_is_a_proof_without_a_known_outcome(make, claim, tmp_path):
    """On small problems with integer data HiGHS's simplex ray is exact, so it
    is accepted with no known outcome at all (kkt.cert_proof). Of its NETLIB
    rays with highspy 1.15.1, 25 of 49 are proofs; the others leave
    residuals on free columns that are exactly nonzero, below their rounding
    error, so they are not pinned here."""
    result = _adapter("highs", HIGHS_SETTINGS).solve(_problem(make()), tmp_path)
    assert result.status == claim
    assert result.kkt["cert_proof"] is True
    verdict = classify({"status": result.status, "kkt": result.kkt}, tolerance=lambda: BUG_TOL)
    assert (verdict.verdict, verdict.status) == ("kept", claim), verdict.reason


@pytest.mark.parametrize("corrupt", CORRUPTIONS.values(), ids=CORRUPTIONS.keys())
@pytest.mark.parametrize("make, claim", HIGHS_CLAIMS)
def test_highs_corrupted_certificate_fails_the_verification(make, claim, corrupt, monkeypatch, tmp_path):
    import highspy

    getter = "getDualRay" if claim == status.PRIMAL_INFEASIBLE else "getPrimalRay"
    real = getattr(highspy.Highs, getter)

    def corrupted(self):
        api_status, has_ray, values = real(self)
        return api_status, has_ray, corrupt(values)

    monkeypatch.setattr(highspy.Highs, getter, corrupted)
    result = _adapter("highs", HIGHS_SETTINGS).solve(_problem(make()), tmp_path)
    assert result.status == claim
    assert result.kkt is not None and result.kkt["certificate"] == claim
    verdict = _verdict(result)
    assert verdict.verdict == "demoted"
    assert verdict.status == f"{claim}_inaccurate"


def test_highs_counts_the_time_its_certificate_takes(monkeypatch, tmp_path):
    import highspy

    real = highspy.Highs.getDualRay

    def slow(self):
        time.sleep(0.2)
        return real(self)

    monkeypatch.setattr(highspy.Highs, "getDualRay", slow)
    result = _adapter("highs", HIGHS_SETTINGS).solve(_problem(_infeasible_lp()), tmp_path)
    assert result.status == status.PRIMAL_INFEASIBLE
    assert result.info["certificate_seconds"] >= 0.2
    assert result.run_time_seconds >= result.info["certificate_seconds"]


def _no_ray(self):
    return None, False, np.zeros(0)


@pytest.mark.parametrize("make, claim, reason", [
    # HiGHS's QP solver gives no ray for an unbounded QP (highspy 1.15.1
    # and 1.16.0).
    (_unbounded_qp, status.DUAL_INFEASIBLE, "HiGHS returned no primal ray"),
    # Which LP claims get no dual ray depends on the HiGHS release (1.15.1:
    # none after interior point or PDLP; NETLIB cplex2, klein1 and qual in
    # 1.15.1 and 1.16.0), so this one is made to have none.
    (_infeasible_lp, status.PRIMAL_INFEASIBLE, "HiGHS returned no dual ray"),
])
def test_highs_claim_without_a_ray_is_not_verified(make, claim, reason, monkeypatch, tmp_path):
    import highspy

    if claim == status.PRIMAL_INFEASIBLE:
        monkeypatch.setattr(highspy.Highs, "getDualRay", _no_ray)
    result = _adapter("highs", HIGHS_SETTINGS).solve(_problem(make()), tmp_path)
    assert result.status == claim
    assert result.kkt is None
    assert result.info["certificate_unavailable"] == reason
    verdict = _verdict(result)
    assert (verdict.verdict, verdict.status) == ("missing_residuals", f"{claim}_inaccurate")


def test_highs_attempt_without_a_ray_does_not_count_in_the_run_time(monkeypatch, tmp_path):
    # The claim is unverified whatever the attempt cost; counting it turned a
    # claim made in time into a time_limit row (NETLIB gosh with a 1 s limit:
    # the claim in 0.01 s, the ray's re-solve cut at the limit).
    import highspy

    def slow_no_ray(self):
        time.sleep(0.2)
        return _no_ray(self)

    monkeypatch.setattr(highspy.Highs, "getDualRay", slow_no_ray)
    result = _adapter("highs", HIGHS_SETTINGS).solve(_problem(_infeasible_lp()), tmp_path)
    assert result.status == status.PRIMAL_INFEASIBLE
    assert result.kkt is None
    assert result.info["certificate_seconds"] >= 0.2
    assert result.run_time_seconds < result.info["certificate_seconds"]


@pytest.mark.parametrize("ray, reason", [
    # An error from the re-solve getDualRay makes (pybind11 raises
    # RuntimeError for a C++ exception).
    (RuntimeError("re-solve failed"), "getDualRay failed: RuntimeError: re-solve failed"),
    ([np.nan, 1.0, 1.0], "HiGHS's dual ray is not finite"),
    # One entry per row HiGHS was given: three, the free row being left out.
    ([1.0, 1.0], "HiGHS's dual ray has 2 entries for 3"),
], ids=["error", "not finite", "wrong size"])
def test_highs_unusable_ray_leaves_the_claim_without_a_certificate(ray, reason, monkeypatch, tmp_path):
    # The claim is already made when the ray is asked for: a ray that cannot
    # be had or used costs the certificate, not the row, and says why.
    import highspy

    def broken(self):
        if isinstance(ray, Exception):
            raise ray
        return None, True, np.asarray(ray, dtype=float)

    monkeypatch.setattr(highspy.Highs, "getDualRay", broken)
    result = _adapter("highs", HIGHS_SETTINGS).solve(_problem(_infeasible_lp()), tmp_path)
    assert result.status == status.PRIMAL_INFEASIBLE
    assert result.kkt is None
    assert result.info["certificate_unavailable"] == reason


def test_highs_feasible_solve_does_not_look_for_a_certificate(tmp_path):
    lp = _qp(None, [-1.0, -1.0], [[1, 1], [1, 0], [0, 1]], [-INF, 0, 0], [1, INF, INF])
    result = _adapter("highs", HIGHS_SETTINGS).solve(_problem(lp), tmp_path)
    assert result.status == status.OPTIMAL
    assert "certificate_seconds" not in result.info
    assert "certificate" not in result.kkt


# ---------------------------------------------------------------------------
# PIQP, ProxQP and SDPA return their certificate in the solution vectors,
# which the adapters already record; these pin that and its sign.


PIQP_SETTINGS = {"verbose": False}


@pytest.mark.parametrize("make, claim", [
    # Instances whose certificate is nearly unique (PIQP's and HiGHS's agree
    # in direction, cosine 0.91 and 0.998), so that negating its largest
    # entry leaves no certificate at all (cert_res = inf with either
    # solver's): on chemcom or mondou2 the same corruption gives only 1e-4,
    # which passes at BUG_TOL. As returned, cert_res is 2.4e-8 and 3e-15 with
    # piqp 0.6.4, 1.4e-6 for bgprtr with 0.7.0.
    pytest.param(lambda: _netlib("bgprtr"), status.PRIMAL_INFEASIBLE, id="netlib-bgprtr"),
    pytest.param(lambda: _netlib("forest6"), status.PRIMAL_INFEASIBLE, id="netlib-forest6"),
    pytest.param(_unbounded_lp, status.DUAL_INFEASIBLE, id="lp-unbounded"),
    pytest.param(_unbounded_qp, status.DUAL_INFEASIBLE, id="qp-unbounded"),
])
@pytest.mark.parametrize("corrupt", [None, *CORRUPTIONS.values()], ids=["as returned", *CORRUPTIONS])
def test_piqp_certificate_is_verified(make, claim, corrupt, monkeypatch, tmp_path):
    adapter = _adapter("piqp", PIQP_SETTINGS)
    if corrupt is not None:
        import piqp

        real = piqp.SparseSolver

        class Corrupted:
            """PIQP's solver, with the certificate in its result corrupted."""

            def __init__(self):
                self._solver = real()

            def __getattr__(self, name):
                return getattr(self._solver, name)

            @property
            def result(self):
                result = self._solver.result
                # The adapter's dual is z_u - z_l on inequality rows, y on
                # equality rows: corrupt that combination.
                m_eq, m_in = len(result.y), len(result.z_u)
                dual = corrupt(np.concatenate([result.y, result.z_u - result.z_l]))
                return types.SimpleNamespace(
                    x=corrupt(result.x) if claim == status.DUAL_INFEASIBLE else result.x,
                    y=dual[:m_eq] if claim == status.PRIMAL_INFEASIBLE else result.y,
                    z_u=(np.maximum(dual[m_eq:m_eq + m_in], 0.0)
                         if claim == status.PRIMAL_INFEASIBLE else result.z_u),
                    z_l=(np.maximum(-dual[m_eq:m_eq + m_in], 0.0)
                         if claim == status.PRIMAL_INFEASIBLE else result.z_l),
                    info=result.info,
                )

        monkeypatch.setattr(piqp, "SparseSolver", Corrupted)
    result = adapter.solve(_problem(make()), tmp_path)
    assert result.status == claim
    assert result.kkt is not None and result.kkt["certificate"] == claim
    assert "cert_proof" in result.kkt
    verdict = _verdict(result)
    if corrupt is None:
        assert (verdict.verdict, verdict.status) == ("kept", claim), verdict.reason
    else:
        assert (verdict.verdict, verdict.status) == ("demoted", f"{claim}_inaccurate")


# ---------------------------------------------------------------------------
# A limit stop that holds a certificate (an inaccurate one, by the solver's
# reduced tolerances): the row keeps the limit as its status, and its record
# must hold the certificate, not the certificate's residuals as a solution.
# Which cap leaves one depends on the release, so each library solves the
# problem and its answer is relabelled as such a stop.

LIMIT_STOP_CLAIMS = [
    pytest.param(_infeasible_lp, status.PRIMAL_INFEASIBLE, id="infeasible"),
    pytest.param(_unbounded_lp, status.DUAL_INFEASIBLE, id="unbounded"),
]


def _scs_limit_stop(monkeypatch, claim):
    import scs

    real = scs.solve
    code, text = (-7, "infeasible") if claim == status.PRIMAL_INFEASIBLE else (-6, "unbounded")

    def solve(data, cone, **settings):
        raw = real(data, cone, **settings)
        limit = {"status_val": code, "status": f"{text} (inaccurate - reached max_iters)"}
        return {**raw, "info": {**raw["info"], **limit}}

    monkeypatch.setattr(scs, "solve", solve)


def _ecos_limit_stop(monkeypatch, claim):
    import ecos

    real = ecos.solve
    flag = 11 if claim == status.PRIMAL_INFEASIBLE else 12

    def solve(*args, **kwargs):
        raw = real(*args, **kwargs)
        return {**raw, "info": {**raw["info"], "exitFlag": flag, "iter": 100}}

    monkeypatch.setattr(ecos, "solve", solve)


def _clarabel_limit_stop(monkeypatch, claim):
    import clarabel

    real = clarabel.DefaultSolver
    raw_status = "AlmostPrimalInfeasible" if claim == status.PRIMAL_INFEASIBLE else "AlmostDualInfeasible"

    class Solver:
        def __init__(self, *args):
            self._solver = real(*args)

        def solve(self):
            solution = self._solver.solve()
            return types.SimpleNamespace(status=raw_status, x=solution.x, z=solution.z, s=solution.s,
                                         obj_val=solution.obj_val, iterations=200, solve_time=solution.solve_time)

    monkeypatch.setattr(clarabel, "DefaultSolver", Solver)


@pytest.mark.parametrize("make, claim", LIMIT_STOP_CLAIMS)
@pytest.mark.parametrize("name, stop_at_limit, settings", [
    ("scs", _scs_limit_stop, {"verbose": False}),
    ("ecos", _ecos_limit_stop, {"verbose": False, "max_iters": 100}),
    ("clarabel", _clarabel_limit_stop, {"verbose": False, "max_iter": 200}),
])
def test_a_limit_stop_keeps_the_certificate_it_returned(
    name, stop_at_limit, settings, make, claim, monkeypatch, tmp_path
):
    adapter = _adapter(name, settings)
    stop_at_limit(monkeypatch, claim)
    result = adapter.solve(_problem(make()), tmp_path)
    assert result.status == status.MAX_ITER_REACHED
    assert result.kkt["certificate"] == claim and "primal_res_rel" not in result.kkt
    view = {"status": result.status, "kkt": result.kkt, "expected_status": KNOWN_OUTCOME[claim]}
    verdict = classify(view, tolerance=lambda: BUG_TOL)
    assert (verdict.verdict, verdict.status) == ("promoted", claim), verdict.reason


PROXQP_SETTINGS = {"verbose": False}


@pytest.mark.parametrize("corrupt", [None, *CORRUPTIONS.values()], ids=["as returned", *CORRUPTIONS])
def test_proxqp_certificate_is_verified(corrupt, monkeypatch, tmp_path):
    # ProxSuite writes its certificate (its last Newton step) into x, y and z
    # (proxqp/sparse/solver.hpp, "certificate of infeasibility").
    # It detects no unbounded problem here, so only a Farkas certificate is
    # checked.
    adapter = _adapter("proxqp", PROXQP_SETTINGS)
    if corrupt is not None:
        import proxsuite

        real = proxsuite.proxqp.sparse.QP

        class Corrupted:
            """ProxSuite's QP object, whose results carry a corrupted dual."""

            def __init__(self, *args):
                self._qp = real(*args)
                self.settings = self._qp.settings

            def init(self, *args, **kwargs):
                self._qp.init(*args, **kwargs)

            def solve(self):
                self._qp.solve()

            @property
            def results(self):
                result = self._qp.results
                dual = corrupt(np.concatenate([result.y, result.z]))
                return types.SimpleNamespace(
                    x=result.x, y=dual[:len(result.y)], z=dual[len(result.y):], info=result.info,
                )

        monkeypatch.setattr(proxsuite.proxqp.sparse, "QP", Corrupted)
    result = adapter.solve(_problem(_infeasible_equality_lp()), tmp_path)
    assert result.status == status.PRIMAL_INFEASIBLE
    assert result.kkt is not None and result.kkt["certificate"] == status.PRIMAL_INFEASIBLE
    assert "cert_proof" in result.kkt
    verdict = _verdict(result)
    if corrupt is None:
        assert (verdict.verdict, verdict.status) == ("kept", status.PRIMAL_INFEASIBLE), verdict.reason
    else:
        assert (verdict.verdict, verdict.status) == ("demoted", status.PRIMAL_INFEASIBLE_INACCURATE)


def test_proxqp_certificate_of_a_badly_scaled_problem_without_the_preconditioner(tmp_path):
    # 100 x1 + 100 x2 = -100, x >= 0. ProxSuite 0.7.3 unscales its certificate
    # twice (cert_res 98 here with its preconditioner on, the default);
    # compute_preconditioner: false, which the README names, avoids it.
    lp = _qp(None, [1.0, 1.0], [[100, 100], [1, 0], [0, 1]], [-100, 0, 0], [-100, INF, INF])
    result = _adapter("proxqp", {**PROXQP_SETTINGS, "compute_preconditioner": False}).solve(_problem(lp), tmp_path)
    assert result.status == status.PRIMAL_INFEASIBLE
    assert result.kkt["valid"]
    assert result.kkt["cert_res"] < 1e-4


def _cone(q, a, b, cone) -> ProblemData:
    a = sp.csc_matrix(np.asarray(a, dtype=float))
    data = {"P": None, "q": np.asarray(q, dtype=float), "A": a, "b": np.asarray(b, dtype=float), "r": 0.0,
            "n": a.shape[1], "m": a.shape[0], "cone": cone, "obj_type": "min"}
    return ProblemData("test", "p", CONE, data)


SDPA_SETTINGS = {"verbose": False}


@pytest.mark.parametrize("problem, claim", [
    # x >= 2 and x <= 1 in cone form (A x + s = b, s >= 0).
    pytest.param(_cone([0.0], [[-1.0], [1.0]], [-2.0, 1.0], {"l": 2}), status.PRIMAL_INFEASIBLE, id="infeasible"),
    # min -x with x >= 0.
    pytest.param(_cone([-1.0], [[-1.0]], [0.0], {"l": 1}), status.DUAL_INFEASIBLE, id="unbounded"),
])
@pytest.mark.parametrize("corrupt", [None, _flip], ids=["as returned", "sign flipped"])
def test_sdpa_certificate_is_verified(problem, claim, corrupt, monkeypatch, tmp_path):
    adapter = _adapter("sdpa", SDPA_SETTINGS)
    if corrupt is not None:
        import sdpap

        real = sdpap.solve

        def corrupted(*args, **kwargs):
            x, y, *rest = real(*args, **kwargs)
            return (corrupt(np.asarray(x.toarray() if sp.issparse(x) else x).ravel()),
                    corrupt(np.asarray(y.toarray() if sp.issparse(y) else y).ravel()), *rest)

        monkeypatch.setattr(sdpap, "solve", corrupted)
    result = adapter.solve(problem, tmp_path)
    assert result.status == claim
    assert result.kkt is not None and result.kkt["certificate"] == claim
    verdict = _verdict(result)
    if corrupt is None:
        assert (verdict.verdict, verdict.status) == ("kept", claim), verdict.reason
    else:
        assert (verdict.verdict, verdict.status) == ("demoted", f"{claim}_inaccurate")
