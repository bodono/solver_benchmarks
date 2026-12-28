"""Helpers for handing ``l <= A x <= u`` QPs to solver APIs.

Every QP adapter takes its infinite bounds from :func:`normalize_qp_bounds`,
so all solvers see the same problem whatever spelling a loader used for an
absent bound, and leaves out the rows that constrain nothing
(:func:`free_row_mask`), mapping their duals back as zero. The adapters of
solvers with bounds on variables pass the rows a loader declares to be such
bounds that way (:func:`split_variable_bounds`).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import scipy.sparse as sp

from solver_benchmarks.analysis import kkt
from solver_benchmarks.analysis.derive import worst_relative_residual
from solver_benchmarks.core import status
from solver_benchmarks.transforms.cones import _INF_CUT, equal_bounds, split_qp_bounds

from .base import SolverConfigError, finite_point

# Bounds at or beyond this magnitude are infinite. The datasets document
# +-1e20 as the sentinel, some Maros-Meszaros files store it with a few ULPs
# of error (-9.999999999999998e19), and the transform layer
# (``split_qp_bounds``) and the MM / QPS readers already cut at 1e19, so the
# adapters share that cutoff rather than each testing for 1e20.
INF_CUT = _INF_CUT


def normalize_qp_bounds(l, u) -> tuple[np.ndarray, np.ndarray]:
    """Return float copies of ``l`` and ``u`` with sentinels replaced by +-inf.

    Only the correct side is converted, as in ``split_qp_bounds``: a lower
    bound <= -1e19 becomes -inf and an upper bound >= 1e19 becomes +inf. A
    wrong-signed huge bound (``u <= -1e19`` or ``l >= 1e19``) encodes an
    infeasible demand, not infinity, and is kept as data.
    """
    lower = np.array(l, dtype=float, copy=True).reshape(-1)
    upper = np.array(u, dtype=float, copy=True).reshape(-1)
    lower[lower <= -INF_CUT] = -np.inf
    upper[upper >= INF_CUT] = np.inf
    return lower, upper


def free_row_mask(l, u) -> np.ndarray:
    """Rows with no finite bound on either side (after normalization)."""
    lower, upper = normalize_qp_bounds(l, u)
    return np.isneginf(lower) & np.isposinf(upper)


def scatter_rows(row_count: int, kept, values) -> np.ndarray | None:
    """Place per-kept-row ``values`` at the original row indices, zero elsewhere.

    ``kept`` is a boolean mask or an index array over the original rows.
    Returns None when ``values`` is None.
    """
    if values is None:
        return None
    out = np.zeros(int(row_count))
    out[np.asarray(kept)] = np.asarray(values, dtype=float).reshape(-1)
    return out


class VariableBounds(NamedTuple):
    """The rows of a QP that its loader declares to be bounds on variables, as such bounds."""

    # One entry per variable, -inf / +inf where it has no such bound.
    lower: np.ndarray
    upper: np.ndarray
    # The rows of A they come from, and the variable each one bounds.
    rows: np.ndarray
    columns: np.ndarray
    # Mask of the rows of A that stay constraints.
    general: np.ndarray


def split_variable_bounds(qp: dict, *, fixed: bool = True, crossed: bool = True) -> VariableBounds:
    """The ``variable_bounds`` rows of ``qp`` (see ``core.problem.check_qp_layout``)
    as bounds on its variables, for a solver that takes them.

    Nothing in ``A`` is searched for bounds: a row its loader does not
    declare stays a constraint. So does a second row for the same variable,
    with ``fixed=False`` one that fixes its variable (both sides equal, as
    ``split_qp_bounds`` tests it), for a solver whose bounds need room
    between them, and with ``crossed=False`` one whose lower side is above
    its upper, for a solver that does not say what it makes of such a bound.
    :func:`with_bound_duals` puts the bounds' multipliers back on the rows.
    """
    lower, upper = normalize_qp_bounds(qp["l"], qp["u"])
    n = int(np.size(qp["q"]))
    declared = qp.get("variable_bounds") or {"rows": [], "columns": []}
    rows = np.asarray(declared["rows"], dtype=int)
    columns = np.asarray(declared["columns"], dtype=int)
    equal = equal_bounds(lower, upper)
    lower[equal] = upper[equal]  # not a rounding error apart, or crossed by one
    keep = (fixed | ~equal[rows]) & (crossed | (lower[rows] <= upper[rows]))
    rows, columns = rows[keep], columns[keep]
    first = np.sort(np.unique(columns, return_index=True)[1])
    rows, columns = rows[first], columns[first]
    x_lower, x_upper = np.full(n, -np.inf), np.full(n, np.inf)
    x_lower[columns], x_upper[columns] = lower[rows], upper[rows]
    general = np.ones(lower.size, dtype=bool)
    general[rows] = False
    return VariableBounds(x_lower, x_upper, rows, columns, general)


def with_bound_duals(y, bounds: VariableBounds, bound_dual) -> np.ndarray | None:
    """``y`` (one entry per row of ``A``) with the multipliers of the variables'
    bounds, ``bound_dual`` (one entry per variable, positive on an upper
    bound), on the rows the bounds came from.

    A multiplier on a side with no bound is left out: a solver counts that
    part of a reduced cost as dual infeasibility, and without it the harness's
    stationarity residual shows it as such. None when either part is missing.
    """
    if y is None or bound_dual is None:
        return None
    y = np.array(y, dtype=float)
    values = np.asarray(bound_dual, dtype=float).reshape(-1)[bounds.columns]
    absent = ((values > 0) & np.isposinf(bounds.upper[bounds.columns])) | (
        (values < 0) & np.isneginf(bounds.lower[bounds.columns])
    )
    y[bounds.rows] = np.where(absent, 0.0, values)
    return y


def remaining_bound_dual(qp: dict, y, x=None) -> np.ndarray:
    """The multipliers the variables' bounds need, one per variable as
    :func:`with_bound_duals` takes them, given ``y``, the multipliers of the
    other rows (zero on the bounds' own): ``-(Px + q + A'y)`` at the point
    ``x`` (minus its reduced costs), or ``-A'y`` for a Farkas certificate.
    """
    rest = sp.csc_matrix(qp["A"]).T @ np.asarray(y, dtype=float)
    if x is not None:
        rest = rest + sp.csc_matrix(qp["P"]) @ np.asarray(x, dtype=float) + np.asarray(qp["q"], dtype=float)
    return -rest


def drop_far_bound_duals(x, bound_dual, bounds: VariableBounds) -> np.ndarray:
    """``bound_dual`` without the multipliers on bounds further from ``x`` than
    ``x`` is from zero (the bounds PDLP's stopping test takes as infinite)."""
    distance = np.where(bound_dual > 0, bounds.upper - x, x - bounds.lower)
    return np.where(np.abs(distance) > np.abs(x), 0.0, bound_dual)


def bounded_solution_kkt(qp: dict, x, y, bounds: VariableBounds, bound_dual) -> dict | None:
    """The KKT record of a point of a solver that got the variables' bounds.

    ``y`` holds the multipliers of the rows and ``bound_dual`` those of the
    bounds. What an inexact solve leaves in a column often comes back as the
    multiplier of a bound far from ``x``, and multiplied by the distance to it
    gives a good point a large gap: 6e-9 on a bound of 1e6 (NETLIB grow7), a
    relative gap of 1e-5. So the point is checked with ``bound_dual`` and
    without its part on far bounds (:func:`drop_far_bound_duals`), which then
    counts as dual residual, and the record with the smaller worst residual is
    returned. Both are full sets of multipliers, held to the residuals every
    solver is held to. None without a finite point.
    """
    if not finite_point(x, y, bound_dual):
        return None
    x, bound_dual = np.asarray(x, dtype=float), np.asarray(bound_dual, dtype=float)
    best, least = None, np.inf
    near = drop_far_bound_duals(x, bound_dual, bounds)
    for dual in (bound_dual,) if np.array_equal(near, bound_dual) else (bound_dual, near):
        record = kkt.qp_residuals(
            qp["P"], qp["q"], qp["A"], qp["l"], qp["u"], x, with_bound_duals(y, bounds, dual)
        )
        worst = worst_relative_residual({"kkt": record})
        if best is None or (worst is not None and worst < least):
            best, least = record, np.inf if worst is None else worst
    return best


def split_qp_for_range_constraints(qp: dict, rows: np.ndarray | None = None):
    """Return ``P, q, Aeq, b, G, h_l, h_u, eq_indices, ineq_indices``, of the
    rows in the mask ``rows`` alone if one is given.

    Rows whose bounds are both infinite are left out of ``G`` (and so of
    ``ineq_indices``): they constrain nothing, PIQP warns about each one and
    ProxQP pays for them in every iteration. :func:`combine_qp_duals` gives
    them a zero multiplier.
    """
    p = sp.csc_matrix(qp["P"])
    q = np.asarray(qp["q"], dtype=float)
    a, l, u, eq, finite_l, finite_u = split_qp_bounds(qp)
    if rows is not None:
        eq, finite_l, finite_u = eq & rows, finite_l & rows, finite_u & rows
    if np.any(eq):
        aeq = sp.csc_matrix(a[eq, :])
        b = np.asarray(u[eq], dtype=float)
    else:
        aeq = None
        b = None

    ineq = finite_l | finite_u
    if np.any(ineq):
        g = sp.csc_matrix(a[ineq, :])
        # The masks from split_qp_bounds already apply the shared cutoff.
        h_l = np.where(finite_l[ineq], l[ineq], -np.inf)
        h_u = np.where(finite_u[ineq], u[ineq], np.inf)
        ineq_indices = np.flatnonzero(ineq)
    else:
        g = None
        h_l = None
        h_u = None
        ineq_indices = np.array([], dtype=int)

    return p, q, aeq, b, g, h_l, h_u, np.flatnonzero(eq), ineq_indices


def combine_qp_duals(
    row_count: int,
    eq_indices,
    eq_dual,
    ineq_indices,
    ineq_dual,
) -> np.ndarray | None:
    if eq_dual is None and ineq_dual is None:
        return None
    y = np.zeros(row_count)
    if eq_dual is not None and len(eq_indices):
        y[np.asarray(eq_indices, dtype=int)] = np.asarray(eq_dual, dtype=float).reshape(-1)
    if ineq_dual is not None and len(ineq_indices):
        y[np.asarray(ineq_indices, dtype=int)] = np.asarray(ineq_dual, dtype=float).reshape(-1)
    return y


def dual_from_lower_upper(z_l, z_u) -> np.ndarray | None:
    if z_l is None and z_u is None:
        return None
    lower = np.asarray(z_l if z_l is not None else 0.0, dtype=float)
    upper = np.asarray(z_u if z_u is not None else 0.0, dtype=float)
    return upper - lower


def dense_backend_requested(settings: dict, solver: str) -> bool:
    """Pop ``dense`` / ``backend`` and return whether the dense backend is asked for.

    ``dense`` must be a boolean and ``backend`` ``"sparse"`` or ``"dense"``;
    anything else (``dense: 'false'``, a misspelled backend) raises
    ``SolverConfigError`` instead of silently picking a backend.
    """
    dense_flag = settings.pop("dense", None)
    backend = settings.pop("backend", None)
    if dense_flag is not None and not isinstance(dense_flag, bool):
        raise SolverConfigError(f"{solver} setting 'dense' must be true or false (got {dense_flag!r})")
    if backend is not None and str(backend).lower() not in {"sparse", "dense"}:
        raise SolverConfigError(
            f"{solver} setting 'backend' must be 'sparse' or 'dense' (got {backend!r})"
        )
    return bool(dense_flag) or (backend is not None and str(backend).lower() == "dense")


PRIMAL_CERTIFICATE_STATUSES = frozenset({status.PRIMAL_INFEASIBLE, status.PRIMAL_INFEASIBLE_INACCURATE})
DUAL_CERTIFICATE_STATUSES = frozenset({status.DUAL_INFEASIBLE, status.DUAL_INFEASIBLE_INACCURATE})


def qp_certificate_kkt(mapped: str, P, q, A, l, u, *, farkas=None, ray=None):
    """Certificate check for an infeasibility claim on ``l <= A x <= u``.

    ``farkas`` is a primal-infeasibility certificate over the rows of ``A``
    in the harness's dual sign (positive on a row whose upper bound it uses,
    negative on one whose lower bound it uses, as the solution duals are),
    so that ``A'y = 0`` and ``u'y⁺ − l'y⁻ < 0``; ``ray`` is an unbounded
    direction over the variables (``Px = 0``, ``q'x < 0``, ``Ax`` in the
    recession cone of the bounds). Returns the matching
    ``kkt.qp_*_infeasibility_cert`` record, or None when ``mapped`` is not
    an infeasibility claim or the matching vector is missing or not finite
    (the claim then has no certificate to check).
    """
    if mapped in PRIMAL_CERTIFICATE_STATUSES:
        if not finite_point(farkas):
            return None
        return kkt.qp_primal_infeasibility_cert(A, l, u, farkas)
    if mapped in DUAL_CERTIFICATE_STATUSES:
        if not finite_point(ray):
            return None
        return kkt.qp_dual_infeasibility_cert(P, q, A, l, u, ray)
    return None


def split_qp_kkt(mapped: str, qp: dict, x, y):
    """KKT record for an adapter that splits a QP's rows (PIQP, ProxQP and,
    through ``cone_layout.qp_kkt_from_cone``, Clarabel, QTQP and cpo3) from
    ``x`` and the combined dual ``y``: solution residuals for a status that
    may carry a point, the certificate checks for infeasibility claims (``y``
    a Farkas certificate, ``x`` an unbounded ray: these solvers return their
    certificate in these vectors, though ProxSuite 0.7.3 distorts it when its
    preconditioner is on, by unscaling it twice), None if the vector is not
    finite."""
    if mapped in status.ANY_FEASIBLE:
        if not finite_point(x, y):
            return None
        return kkt.qp_residuals(qp["P"], qp["q"], qp["A"], qp["l"], qp["u"], x, y)
    return qp_certificate_kkt(mapped, qp["P"], qp["q"], qp["A"], qp["l"], qp["u"], farkas=y, ray=x)
