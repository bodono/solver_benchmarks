"""Existing DC OPF construction and dataset checks using numeric MATPOWER cases."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

# ---------------------------------------------------------------------------
# MATPOWER fixtures.
# ---------------------------------------------------------------------------


# A 3-bus DC OPF: 2 generators (at buses 1 and 2), 1 load (at bus 3),
# 3 lines forming a triangle. Cheap generator at bus 1 ($10/MWh),
# expensive at bus 2 ($30/MWh). Load = 100 MW at bus 3. Generator
# limits and line ratings are loose so the optimum is to source
# everything from generator 1 (60 MW) and the rest from generator 2.
# Actually with 100 MW load and balanced topology the optimum
# depends on line limits — fixture is sized so optimum is interior.
THREE_BUS = {
    "baseMVA": 100.0,
    "bus": np.array(
        [
            [1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
            [2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
            [3.0, 1.0, 100.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
        ]
    ),
    "gen": np.array(
        [
            [1.0, 0.0, 0.0, 100.0, -100.0, 1.0, 100.0, 1.0, 200.0, 0.0],
            [2.0, 0.0, 0.0, 100.0, -100.0, 1.0, 100.0, 1.0, 200.0, 0.0],
        ]
    ),
    "branch": np.array(
        [
            [1.0, 2.0, 0.0, 0.1, 0.0, 200.0, 200.0, 200.0, 0.0, 0.0, 1.0, -360.0, 360.0],
            [2.0, 3.0, 0.0, 0.1, 0.0, 200.0, 200.0, 200.0, 0.0, 0.0, 1.0, -360.0, 360.0],
            [1.0, 3.0, 0.0, 0.1, 0.0, 200.0, 200.0, 200.0, 0.0, 0.0, 1.0, -360.0, 360.0],
        ]
    ),
    "gencost": np.array([[2.0, 0.0, 0.0, 2.0, 10.0, 0.0], [2.0, 0.0, 0.0, 2.0, 30.0, 0.0]]),
}


# A degenerate 2-bus case with one constraint to test edge cases:
# 1 generator, 1 load, 1 line. All flow goes through the line.
TWO_BUS = {
    "baseMVA": 100.0,
    "bus": np.array(
        [
            [1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
            [2.0, 1.0, 50.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
        ]
    ),
    "gen": np.array([[1.0, 0.0, 0.0, 100.0, -100.0, 1.0, 100.0, 1.0, 100.0, 0.0]]),
    "branch": np.array(
        [[1.0, 2.0, 0.0, 0.1, 0.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1.0, -360.0, 360.0]]
    ),
    "gencost": np.array([[2.0, 0.0, 0.0, 2.0, 20.0, 5.0]]),
}


def _write_mat(folder: Path, name: str, case: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.mat"
    savemat(path, {"mpc": case})
    return path


def _local_dataset(folder: Path, **options):
    from solver_benchmarks.datasets.dc_opf import DCOPFDataset

    class _Local(DCOPFDataset):
        @property
        def folder(self) -> Path:  # type: ignore[override]
            return folder

        @property
        def data_dir(self) -> Path:  # type: ignore[override]
            return folder

    return _Local(**options)


# ---------------------------------------------------------------------------
# Registry.
# ---------------------------------------------------------------------------


def test_dc_opf_is_registered():
    from solver_benchmarks.datasets import registry

    cls = registry.get_dataset("dc_opf")
    assert cls.dataset_id == "dc_opf"


# ---------------------------------------------------------------------------
# DC OPF LP construction.
# ---------------------------------------------------------------------------


def test_dc_opf_lp_shape_and_variable_layout():
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = deepcopy(THREE_BUS)
    problem, metadata = dc_opf_lp(case)
    n_gen = 2
    n_bus = 3
    n_vars = n_gen + n_bus
    assert problem["P"].shape == (n_vars, n_vars)
    assert problem["P"].nnz == 0  # LP, P is zero.
    assert problem["q"].shape == (n_vars,)
    # Linear costs in $/MW: row col 4 of gencost is c1 = [10, 30].
    # Convert to per-unit by multiplying by baseMVA = 100 → [1000, 3000].
    assert problem["q"][:n_gen].tolist() == [1000.0, 3000.0]
    # Theta variables have zero cost.
    assert (problem["q"][n_gen:] == 0.0).all()
    assert metadata["num_buses"] == 3
    assert metadata["num_generators"] == 2
    assert metadata["num_branches_active"] == 3


def test_dc_opf_lp_includes_reference_bus_constraint():
    """θ_ref must be fixed to 0; the LP must include an equality row
    that picks out the reference-bus angle."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = deepcopy(THREE_BUS)
    problem, metadata = dc_opf_lp(case)
    # The reference-bus row is the row right after the n_bus power-
    # balance equality rows. Power-balance has n_bus = 3 rows, so
    # the reference row sits at index 3.
    a = problem["A"].toarray()
    n_gen = 2
    ref_row = a[3]
    expected_col = n_gen + metadata["reference_bus_index"]
    assert ref_row[expected_col] == 1.0
    # The bound is exactly zero.
    assert problem["l"][3] == 0.0 and problem["u"][3] == 0.0
    # It and the generators' limits, the last rows, are declared bounds.
    m = problem["m"]
    assert problem["variable_bounds"]["rows"].tolist() == [3, m - 2, m - 1]
    assert problem["variable_bounds"]["columns"].tolist() == [expected_col, 0, 1]


def test_dc_opf_lp_generator_bounds_use_per_unit():
    """Generator bounds in the LP are per-unit (MW / baseMVA)."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = deepcopy(THREE_BUS)
    problem, _ = dc_opf_lp(case)
    # Bounds rows are at the bottom (last n_gen rows). Generator 1
    # has Pmax = 200 MW = 2.0 p.u., Pmin = 0.
    # Last 2 rows are the gen bounds.
    n_total = problem["A"].shape[0]
    pg_lower = problem["l"][n_total - 2 : n_total]
    pg_upper = problem["u"][n_total - 2 : n_total]
    assert pg_lower.tolist() == [0.0, 0.0]
    assert pg_upper.tolist() == [2.0, 2.0]


def test_dc_opf_lp_uses_tap_in_susceptance():
    """A non-unity transformer tap divides the susceptance: ``b_l =
    1 / (x * tau)``. Verify the bus susceptance matrix entry for a
    branch with x=0.1, tau=2.0 ends up at b = 1/(0.1*2) = 5, not
    1/0.1 = 10."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = {
        "baseMVA": 100.0,
        "bus": np.array(
            [
                [1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
                [2.0, 1.0, 100.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
            ]
        ),
        "gen": np.array([[1.0, 0.0, 0.0, 100.0, -100.0, 1.0, 100.0, 1.0, 200.0, 0.0]]),
        "branch": np.array(
            [[1.0, 2.0, 0.0, 0.1, 0.0, 200.0, 200.0, 200.0, 2.0, 0.0, 1.0, -360.0, 360.0]]
        ),
        "gencost": np.array([[2.0, 0.0, 0.0, 2.0, 10.0, 0.0]]),
    }
    problem, metadata = dc_opf_lp(case)
    assert metadata["has_transformer_taps"] is True
    # The first 2 rows of A are the power-balance equality constraints.
    # B_bus[0, 1] should be -b = -5.0 (using b = 1/(0.1*2)). Since the
    # power balance is M Pg - B theta = ..., the corresponding column
    # of A for theta_2 in row 0 (bus 0) is +5.0 (negation cancels).
    a_dense = problem["A"].toarray()
    n_gen = 1
    # Row 0 (bus 1's power balance), column for theta_2 (= n_gen + 1).
    assert a_dense[0, n_gen + 1] == pytest.approx(5.0)
    assert a_dense[0, n_gen + 0] == pytest.approx(-5.0)


def test_dc_opf_lp_phase_shift_adjusts_power_balance_and_flow_bounds():
    """A phase shifter ``shift_deg`` adds a constant offset to the
    affected branch flow and modifies the power balance via the
    phase-shift injection. Verify both the metadata flag and the
    flow-bound shift."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = {
        "baseMVA": 100.0,
        "bus": np.array(
            [
                [1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
                [2.0, 1.0, 50.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
            ]
        ),
        "gen": np.array([[1.0, 0.0, 0.0, 100.0, -100.0, 1.0, 100.0, 1.0, 100.0, 0.0]]),
        "branch": np.array(
            [[1.0, 2.0, 0.0, 0.1, 0.0, 100.0, 100.0, 100.0, 0.0, 30.0, 1.0, -360.0, 360.0]]
        ),
        "gencost": np.array([[2.0, 0.0, 0.0, 2.0, 20.0, 0.0]]),
    }
    problem, metadata = dc_opf_lp(case)
    assert metadata["has_phase_shifts"] is True
    # b_l = 1/0.1 = 10. shift = 30 deg = pi/6 rad.
    # rate = 100 MW = 1.0 p.u. Flow bounds: ±1.0 + 10 * pi/6.
    expected_offset = 10.0 * (np.pi / 6.0)
    # The flow row sits between equalities (2 rows: power balance
    # for 2 buses) + reference (1 row) + flow rows. So flow row is
    # at index 3.
    flow_row_idx = 3
    assert problem["l"][flow_row_idx] == pytest.approx(-1.0 + expected_offset)
    assert problem["u"][flow_row_idx] == pytest.approx(1.0 + expected_offset)


def test_dc_opf_lp_preserves_quadratic_cost_rows():
    """Quadratic costs retain their MW scaling in the per-unit QP."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = {
        "baseMVA": 100.0,
        "bus": np.array(
            [
                [1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
                [2.0, 1.0, 50.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
            ]
        ),
        "gen": np.array([[1.0, 0.0, 0.0, 100.0, -100.0, 1.0, 100.0, 1.0, 100.0, 0.0]]),
        "branch": np.array(
            [[1.0, 2.0, 0.0, 0.1, 0.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1.0, -360.0, 360.0]]
        ),
        "gencost": np.array([[2.0, 0.0, 0.0, 3.0, 0.01, 20.0, 5.0]]),
    }
    problem, metadata = dc_opf_lp(case)
    x = np.array([0.5, 0.0, 0.0])
    objective = 0.5 * x @ problem["P"] @ x + problem["q"] @ x + problem["r"]
    assert objective == pytest.approx(0.01 * 50**2 + 20 * 50 + 5)
    dropped = metadata["dropped_cost_rows"]
    assert dropped["higher_order"] == []
    assert dropped["unknown_model"] == []


def test_dc_opf_lp_preserves_pwl_cost_rows():
    """Piecewise-linear costs add an epigraph with correct MW scaling."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = {
        "baseMVA": 100.0,
        "bus": np.array(
            [
                [1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
                [2.0, 1.0, 50.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95],
            ]
        ),
        "gen": np.array([[1.0, 0.0, 0.0, 100.0, -100.0, 1.0, 100.0, 1.0, 100.0, 0.0]]),
        "branch": np.array(
            [[1.0, 2.0, 0.0, 0.1, 0.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1.0, -360.0, 360.0]]
        ),
        "gencost": np.array([[1.0, 0.0, 0.0, 3.0, 0.0, 5.0, 50.0, 505.0, 100.0, 1505.0]]),
    }
    problem, metadata = dc_opf_lp(case)
    assert metadata["num_piecewise_linear_costs"] == 1
    assert problem["n"] == 4
    # The epigraph's rows follow the bounds: reference angle and generator.
    assert problem["variable_bounds"]["rows"].tolist() == [2, problem["m"] - 3]
    assert problem["variable_bounds"]["columns"].tolist() == [1, 0]
    for pg, cost in [(0.25, 255.0), (0.5, 505.0), (0.75, 1005.0)]:
        x = np.array([pg, 0.0, 0.0, cost])
        slack = problem["u"][-2:] - problem["A"][-2:] @ x
        assert np.all(slack >= -1e-10)
        assert min(slack) == pytest.approx(0)
        assert problem["q"] @ x == cost


def test_dc_opf_lp_skips_unlimited_lines():
    """A branch with rateA = 0 (MATPOWER convention for unlimited)
    must not produce a flow-limit row."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = deepcopy(THREE_BUS)
    case["branch"][0, 5] = 0
    _, metadata = dc_opf_lp(case)
    # 3 lines total, 1 unlimited → 2 flow-limit rows.
    assert metadata["num_lines_with_flow_limit"] == 2


def test_dc_opf_lp_solves_to_known_optimum_with_clarabel(tmp_path: Path):
    """Three-bus economic-dispatch problem: gen 1 ($10/MWh) wants to
    serve the entire 100 MW load. Line 1→3 has limit 200 MW so it
    can; gen 2 idles. Optimum cost = 10 * 100 = $1000."""
    pytest.importorskip("clarabel")
    from solver_benchmarks.core import status
    from solver_benchmarks.core.problem import QP, ProblemData
    from solver_benchmarks.solvers.clarabel_adapter import ClarabelSolverAdapter
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = deepcopy(THREE_BUS)
    problem, _ = dc_opf_lp(case)
    pd = ProblemData("test", "case3", QP, problem)
    adapter = ClarabelSolverAdapter({"verbose": False})
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    result = adapter.solve(pd, artifacts)
    assert result.status == status.OPTIMAL
    # The LP minimum equals the dispatch cost in $/h.
    # 100 MW * $10/MWh = $1000/h.
    # In LP coords: q = [1000, 3000, 0, 0, 0], optimum at Pg = [1, 0]
    # in p.u. so q'x = 1000.
    assert result.objective_value == pytest.approx(1000.0, abs=1.0)
    assert result.kkt is not None
    assert result.kkt["primal_res_rel"] < 1e-4
    assert result.kkt["dual_res_rel"] < 1e-4


def test_dc_opf_lp_two_bus_minimal_case_solves(tmp_path: Path):
    pytest.importorskip("clarabel")
    from solver_benchmarks.core import status
    from solver_benchmarks.core.problem import QP, ProblemData
    from solver_benchmarks.solvers.clarabel_adapter import ClarabelSolverAdapter
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = deepcopy(TWO_BUS)
    problem, metadata = dc_opf_lp(case)
    assert metadata["num_buses"] == 2
    assert metadata["num_generators"] == 1
    pd = ProblemData("test", "case2tiny", QP, problem)
    result = ClarabelSolverAdapter({"verbose": False}).solve(pd, tmp_path)
    assert result.status == status.OPTIMAL


def test_dc_opf_lp_rejects_case_with_no_buses():
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = {
        "baseMVA": 100.0,
        "bus": np.zeros((0, 13)),
        "gen": np.zeros((1, 10)),
        "branch": np.zeros((0, 13)),
        "gencost": np.zeros((0, 6)),
    }
    with pytest.raises(ValueError, match="no buses"):
        dc_opf_lp(case)


def test_dc_opf_lp_rejects_case_with_no_generators():
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = {
        "baseMVA": 100.0,
        "bus": np.array([[1, 1, 0, 0, 0, 0, 1, 1, 0, 135, 1, 1.05, 0.95]]),
        "gen": np.zeros((0, 10)),
        "branch": np.zeros((0, 13)),
        "gencost": np.zeros((0, 6)),
    }
    with pytest.raises(ValueError, match="no generators"):
        dc_opf_lp(case)


# ---------------------------------------------------------------------------
# Out-of-service elements: MATPOWER removes them from the problem.
# ---------------------------------------------------------------------------


_ISOLATED_BUS = [4.0, 4.0, 50.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 135.0, 1.0, 1.05, 0.95]
_BRANCH_TO_ISOLATED = [3.0, 4.0, 0.0, 0.1, 0.0, 200.0, 200.0, 200.0, 0.0, 0.0, 1.0, -360.0, 360.0]


def _assert_same_problem(got: dict, expected: dict) -> None:
    assert got["n"] == expected["n"] and got["m"] == expected["m"]
    assert (got["A"] != expected["A"]).nnz == 0
    assert (got["P"] != expected["P"]).nnz == 0
    for key in ("q", "l", "u"):
        np.testing.assert_array_equal(got[key], expected[key])
    assert got["r"] == expected["r"]


@pytest.mark.parametrize("with_branch", [False, True])
def test_dc_opf_lp_drops_isolated_bus_with_its_demand_and_branches(with_branch: bool):
    """A type 4 bus is not part of the network. Its demand cannot be
    served (kept in the balance it makes the case infeasible, or, with a
    branch still marked in service, it is served although MATPOWER says
    the bus is out), so the problem is the one without the bus."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    expected, expected_metadata = dc_opf_lp(deepcopy(THREE_BUS))
    case = deepcopy(THREE_BUS)
    case["bus"] = np.vstack([case["bus"], _ISOLATED_BUS])
    if with_branch:
        case["branch"] = np.vstack([case["branch"], _BRANCH_TO_ISOLATED])
    problem, metadata = dc_opf_lp(case)

    _assert_same_problem(problem, expected)
    assert metadata["num_buses"] == 3
    assert metadata["num_isolated_buses"] == 1
    assert metadata["num_branches_active"] == 3
    assert expected_metadata["num_isolated_buses"] == 0


def test_dc_opf_lp_isolated_bus_before_the_others_keeps_indices_right():
    """Removing a bus shifts the rows of the ones after it: the generator
    and branch endpoints must follow, and so must the reference bus."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    expected, expected_metadata = dc_opf_lp(deepcopy(THREE_BUS))
    case = deepcopy(THREE_BUS)
    first = list(_ISOLATED_BUS)
    first[0] = 7.0
    case["bus"] = np.vstack([first, case["bus"]])
    problem, metadata = dc_opf_lp(case)

    _assert_same_problem(problem, expected)
    assert metadata["reference_bus_index"] == expected_metadata["reference_bus_index"]


def test_dc_opf_lp_generator_at_isolated_bus_is_off():
    """It keeps its variable, fixed at zero, and brings no cost."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    base, _ = dc_opf_lp(deepcopy(THREE_BUS))
    case = deepcopy(THREE_BUS)
    case["bus"] = np.vstack([case["bus"], _ISOLATED_BUS])
    case["gen"] = np.vstack(
        [case["gen"], [4.0, 0.0, 0.0, 100.0, -100.0, 1.0, 100.0, 1.0, 200.0, 0.0]]
    )
    case["gencost"] = np.vstack([case["gencost"], [2.0, 0.0, 0.0, 2.0, 1.0, 9.0]])
    problem, metadata = dc_opf_lp(case)

    assert problem["n"] == base["n"] + 1
    column = problem["A"][:, 2].toarray().ravel()
    bound_row = problem["m"] - 1  # generator bounds are the last rows
    assert np.flatnonzero(column).tolist() == [bound_row]
    assert problem["l"][bound_row] == 0.0 and problem["u"][bound_row] == 0.0
    assert problem["q"][2] == 0.0
    assert problem["r"] == base["r"] == 0.0
    assert metadata["num_generators"] == 3
    assert metadata["num_generators_in_service"] == 2


def test_dc_opf_lp_generator_that_is_off_adds_no_constant_cost():
    """MATPOWER leaves a generator with status 0 out of the objective, so
    its constant term must not be in ``r``."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = deepcopy(TWO_BUS)
    case["gen"] = np.vstack(
        [case["gen"], [1.0, 0.0, 0.0, 100.0, -100.0, 1.0, 100.0, 0.0, 100.0, 0.0]]
    )
    case["gencost"] = np.vstack([case["gencost"], [2.0, 0.0, 0.0, 2.0, 3.0, 7.0]])
    problem, metadata = dc_opf_lp(case)

    assert problem["r"] == 5.0  # the generator in service; not 5 + 7
    assert problem["q"].tolist() == [2000.0, 0.0, 0.0, 0.0]
    assert problem["l"][-1] == 0.0 and problem["u"][-1] == 0.0
    assert metadata["num_generators_in_service"] == 1


def test_dc_opf_lp_generator_that_is_off_gets_no_piecewise_linear_cost():
    """With a cost variable it would be charged its cost at zero output
    (here 5), which MATPOWER does not count."""
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = deepcopy(TWO_BUS)
    case["gencost"] = np.array([[2.0, 0.0, 0.0, 2.0, 20.0, 5.0, 0.0, 0.0, 0.0, 0.0]])
    case["gen"] = np.vstack(
        [case["gen"], [1.0, 0.0, 0.0, 100.0, -100.0, 1.0, 100.0, 0.0, 100.0, 0.0]]
    )
    case["gencost"] = np.vstack(
        [case["gencost"], [1.0, 0.0, 0.0, 3.0, 0.0, 5.0, 50.0, 505.0, 100.0, 1505.0]]
    )
    problem, metadata = dc_opf_lp(case)

    assert metadata["num_piecewise_linear_costs"] == 0
    assert problem["n"] == 2 + 2  # two generators, two buses, no cost variable
    assert problem["r"] == 5.0


def test_dc_opf_lp_isolated_bus_case_solves_to_the_optimum_without_it(tmp_path: Path):
    """End to end: with the bus kept, this case is infeasible."""
    pytest.importorskip("clarabel")
    from solver_benchmarks.core import status
    from solver_benchmarks.core.problem import QP, ProblemData
    from solver_benchmarks.solvers.clarabel_adapter import ClarabelSolverAdapter
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = deepcopy(THREE_BUS)
    case["bus"] = np.vstack([case["bus"], _ISOLATED_BUS])
    problem, _ = dc_opf_lp(case)
    result = ClarabelSolverAdapter({"verbose": False}).solve(
        ProblemData("test", "case3iso", QP, problem), tmp_path
    )
    assert result.status == status.OPTIMAL
    assert result.objective_value == pytest.approx(1000.0, abs=1.0)


def test_dc_opf_lp_rejects_case_with_every_bus_isolated():
    from solver_benchmarks.transforms.dc_opf import dc_opf_lp

    case = deepcopy(TWO_BUS)
    case["bus"][:, 1] = 4.0
    with pytest.raises(ValueError, match="no buses in service"):
        dc_opf_lp(case)


# ---------------------------------------------------------------------------
# Dataset list_problems / load_problem.
# ---------------------------------------------------------------------------


@pytest.fixture
def dc_opf_data_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "dc_opf_data"
    _write_mat(folder, "case3", THREE_BUS)
    _write_mat(folder, "case2tiny", TWO_BUS)
    return folder


def test_list_problems_returns_specs_for_all_local_files(dc_opf_data_folder: Path):
    dataset = _local_dataset(dc_opf_data_folder)
    names = sorted(spec.name for spec in dataset.list_problems())
    assert names == ["case2tiny", "case3"]


def test_list_problems_filters_by_subset(dc_opf_data_folder: Path):
    dataset = _local_dataset(dc_opf_data_folder, subset="case3")
    names = [spec.name for spec in dataset.list_problems()]
    assert names == ["case3"]


def test_load_problem_returns_canonical_qp_form_lp(dc_opf_data_folder: Path):
    dataset = _local_dataset(dc_opf_data_folder)
    pd = dataset.load_problem("case3")
    qp = pd.qp
    assert qp["P"].nnz == 0  # LP.
    # 2 generators + 3 buses = 5 vars.
    assert qp["q"].size == 5
    assert pd.metadata["num_buses"] == 3
    assert pd.metadata["num_generators"] == 2
    assert pd.metadata["format"] == "matpower-dc-opf"


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def test_normalize_subset_none_means_no_filter():
    from solver_benchmarks.datasets.dc_opf import _normalize_subset

    assert _normalize_subset(None) is None
    assert _normalize_subset("all") is None


def test_normalize_subset_accepts_comma_string_and_list():
    from solver_benchmarks.datasets.dc_opf import _normalize_subset

    assert _normalize_subset("case5, case9") == {"case5", "case9"}
    assert _normalize_subset(["case14"]) == {"case14"}


def test_download_keeps_a_name_with_parent_components_inside_the_folder(monkeypatch, tmp_path: Path):
    import io

    from solver_benchmarks.datasets import dc_opf as module

    payload = io.BytesIO()
    savemat(payload, {"mpc": TWO_BUS})
    urls = []

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return payload.getvalue()

    def fake_urlopen(url, timeout=None):
        urls.append(url)
        return _Response()

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)
    folder = tmp_path / "data" / "problem_classes" / "dc_opf_data" / "rev"
    folder.mkdir(parents=True)

    target = module.download_matpower_case("../../../../escaped_case", folder)

    assert target == folder / "escaped_case.mat"
    assert target.exists()
    assert not (tmp_path / "escaped_case.mat").exists()
    assert urls == [f"{module.MATPOWER_BASE_URL}/escaped_case.mat"]
