"""Tests for the MPS reader."""

from __future__ import annotations

import bz2
import gzip
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from problem_classes import qpsreader

_TINY_MPS = """\
NAME          TINY
ROWS
 N  COST
 L  C1
 G  C2
 E  C3
COLUMNS
    X1   COST        1.0   C1   1.0
    X1   C2          1.0
    X2   COST        1.0   C1   1.0
    X2   C3          1.0
RHS
    RHS   C1   10.0   C2   2.0
    RHS   C3   5.0
BOUNDS
 LO BND   X1   0.0
 UP BND   X1   8.0
 LO BND   X2   0.0
ENDATA
"""

_SENTINEL_BOUND_MPS = """\
NAME          SENT
ROWS
 N  COST
 G  C1
COLUMNS
    X1   COST        1.0   C1   1.0
    X2   COST        1.0   C1   1.0
RHS
    RHS   C1   1.0
BOUNDS
 UP BND   X1   1.0e+20
 LO BND   X2   -1.0e+20
 UP BND   X2   1.0e+20
ENDATA
"""


def _write(path: Path, body: str) -> Path:
    path.write_text(body)
    return path


def test_readMpsLp_plain_mps(tmp_path: Path):
    path = _write(tmp_path / "tiny.mps", _TINY_MPS)
    a, c, l, u = qpsreader.readMpsLp(str(path))
    # 2 columns, 3 row constraints + 2 finite-bound variables = 5 rows.
    assert c.shape == (2,)
    assert a.shape[0] == l.shape[0] == u.shape[0]
    assert a.shape[1] == 2
    # Row constraints reproduce the CONST rows: C1 (<=10), C2 (>=2), C3 (==5).
    # The order may vary but all bounds should be present in (l, u).
    bounds = sorted(zip(l[: a.shape[0] - 2].tolist(), u[: a.shape[0] - 2].tolist()))
    assert bounds == sorted([(-np.inf, 10.0), (2.0, np.inf), (5.0, 5.0)])


def test_readMpsLp_gzip(tmp_path: Path):
    plain = _write(tmp_path / "tiny.mps", _TINY_MPS)
    plain_result = qpsreader.readMpsLp(str(plain))

    gz_path = tmp_path / "tiny.mps.gz"
    gz_path.write_bytes(gzip.compress(_TINY_MPS.encode()))
    gz_result = qpsreader.readMpsLp(str(gz_path))

    # Both readers should produce identical canonical tuples.
    assert np.allclose(plain_result[1], gz_result[1])
    assert plain_result[0].shape == gz_result[0].shape
    assert np.allclose(plain_result[0].toarray(), gz_result[0].toarray())
    assert np.allclose(plain_result[2], gz_result[2])
    assert np.allclose(plain_result[3], gz_result[3])


def test_readMpsLp_bz2(tmp_path: Path):
    bz2_path = tmp_path / "tiny.mps.bz2"
    bz2_path.write_bytes(bz2.compress(_TINY_MPS.encode()))
    a, c, l, u = qpsreader.readMpsLp(str(bz2_path))
    assert c.shape == (2,)
    assert a.shape[1] == 2


def test_readMpsLp_accepts_highs_warning_with_populated_model(monkeypatch, tmp_path: Path):
    class FakeStatus:
        kOk = "ok"
        kWarning = "warning"
        kError = "error"

    class FakeMatrix:
        num_row_ = 1
        num_col_ = 1
        value_ = [1.0]
        index_ = [0]
        start_ = [0, 1]

    class FakeLp:
        num_col_ = 1
        a_matrix_ = FakeMatrix()
        col_cost_ = [1.0]
        col_lower_ = [0.0]
        col_upper_ = [1.0e30]
        row_lower_ = [-1.0e30]
        row_upper_ = [1.0]
        sense_ = "minimize"
        offset_ = 0.0

    class FakeObjSense:
        kMinimize = "minimize"
        kMaximize = "maximize"

    class FakeHighs:
        def silent(self):
            pass

        def readModel(self, filename):
            return FakeStatus.kWarning

        def getLp(self):
            return FakeLp()

        def getModel(self):
            return types.SimpleNamespace(hessian_=types.SimpleNamespace(dim_=0))

    fake_highspy = types.SimpleNamespace(
        Highs=FakeHighs, HighsStatus=FakeStatus, ObjSense=FakeObjSense
    )
    monkeypatch.setitem(sys.modules, "highspy", fake_highspy)

    path = tmp_path / "warning.mps"
    path.write_text(_TINY_MPS)
    a, c, l, u = qpsreader._read_uncompressed_mps(str(path))

    assert a.shape == (2, 1)
    assert c.tolist() == [1.0]
    # HiGHS-style 1e30 infinities are normalized to true np.inf.
    assert l.tolist() == [-np.inf, 0.0]
    assert u.tolist() == [1.0, np.inf]


def test_readMpsLp_missing_file_raises(tmp_path: Path):
    with pytest.raises(RuntimeError):
        qpsreader.readMpsLp(str(tmp_path / "does_not_exist.mps"))


def test_readMpsLp_missing_gz_raises(tmp_path: Path):
    # Without the fix, qpsreader silently stripped ``.gz`` and read whatever
    # ``.mps`` happened to live alongside; verify that a missing ``.gz`` errors
    # rather than returning empty matrices.
    with pytest.raises((RuntimeError, FileNotFoundError, OSError)):
        qpsreader.readMpsLp(str(tmp_path / "does_not_exist.mps.gz"))


# min x1 + x2 + 0.5 x'Hx, H = [[2, 1], [1, 4]], x1 + x2 >= 1, x >= 0. The
# optimum is 1.875 at x = (0.75, 0.25); without H (the LP) it is 1.
_QUADOBJ_BODY = """\
NAME          QPEX
ROWS
 N  OBJ
 G  C1
COLUMNS
    X1        OBJ       1.0        C1        1.0
    X2        OBJ       1.0        C1        1.0
RHS
    RHS       C1        1.0
{section}
ENDATA
"""
_QUADOBJ = "QUADOBJ\n    X1        X1        2.0\n    X1        X2        1.0\n    X2        X2        4.0"
_QMATRIX = (
    "QMATRIX\n    X1        X1        2.0\n    X1        X2        1.0\n"
    "    X2        X1        1.0\n    X2        X2        4.0"
)


@pytest.mark.parametrize("section", [_QUADOBJ, _QMATRIX], ids=["QUADOBJ", "QMATRIX"])
def test_readMpsProblem_returns_the_quadratic_objective(tmp_path: Path, section: str):
    """HiGHS parses QUADOBJ / QMATRIX into its Hessian; the reader used to
    drop it with a warning and the problem was solved as the LP."""
    pytest.importorskip("highspy")
    path = _write(tmp_path / "qp.mps", _QUADOBJ_BODY.format(section=section))

    problem = qpsreader.readMpsProblem(str(path))

    assert problem.hessian is not None
    np.testing.assert_array_equal(problem.hessian.toarray(), [[2.0, 1.0], [1.0, 4.0]])


def test_readMpsLp_warns_that_it_leaves_out_a_quadratic_objective(tmp_path: Path):
    # readMpsLp returns four values, so it cannot return the Hessian; it
    # used to say so, and must keep saying so now that readMpsProblem reads it.
    pytest.importorskip("highspy")
    import warnings

    path = _write(tmp_path / "qp.mps", _QUADOBJ_BODY.format(section=_QUADOBJ))
    with pytest.warns(qpsreader.QuadraticDataIgnoredWarning, match="qp.mps"):
        a, c, l, u = qpsreader.readMpsLp(str(path))
    assert c.tolist() == [1.0, 1.0] and a.shape[1] == 2

    lp = _write(tmp_path / "lp.mps", _QUADOBJ_BODY.format(section=""))
    with warnings.catch_warnings():
        warnings.simplefilter("error", qpsreader.QuadraticDataIgnoredWarning)
        qpsreader.readMpsLp(str(lp))


def test_readMpsProblem_negates_the_hessian_of_a_maximisation(tmp_path: Path):
    pytest.importorskip("highspy")
    body = _QUADOBJ_BODY.format(section=_QUADOBJ.replace("2.0", "-2.0").replace("4.0", "-4.0"))
    path = _write(tmp_path / "qpmax.mps", body.replace("NAME          QPEX\n", "NAME          QPEX\nOBJSENSE\n    MAX\n"))

    problem = qpsreader.readMpsProblem(str(path))

    assert problem.maximise is True
    assert problem.c.tolist() == [-1.0, -1.0]
    np.testing.assert_array_equal(problem.hessian.toarray(), [[2.0, -1.0], [-1.0, 4.0]])


def test_mps_dataset_solves_a_qps_file_as_the_qp(tmp_path: Path):
    pytest.importorskip("highspy")
    pytest.importorskip("clarabel")
    from solver_benchmarks.datasets import get_dataset
    from solver_benchmarks.solvers.registry import get_solver

    data_root = tmp_path / "problem_classes"
    folder = data_root / "netlib_data" / "feasible"
    folder.mkdir(parents=True)
    gz = folder / "qpex.mps.gz"
    with gzip.open(gz, "wt") as handle:
        handle.write(_QUADOBJ_BODY.format(section=_QUADOBJ))

    problem = get_dataset("netlib")(repo_root=tmp_path, data_root=data_root).load_problem("qpex")
    result = get_solver("clarabel")({"verbose": False}).solve(problem, tmp_path)

    assert result.objective_value == pytest.approx(1.875, abs=1e-6)


def test_readMpsProblem_of_an_lp_has_no_hessian(tmp_path: Path):
    path = _write(tmp_path / "tiny.mps", _TINY_MPS)
    assert qpsreader.readMpsProblem(str(path)).hessian is None


def test_readMpsProblem_declares_the_rows_that_are_bounds(tmp_path: Path):
    tiny = qpsreader.readMpsProblem(str(_write(tmp_path / "tiny.mps", _TINY_MPS)))
    assert tiny.variable_bounds["rows"].tolist() == [3, 4]
    assert tiny.variable_bounds["columns"].tolist() == [0, 1]
    # Column 0 is free, so it has no row and the one bound is on column 1.
    free = _TINY_MPS.replace(" LO BND   X1   0.0\n UP BND   X1   8.0\n", " FR BND   X1\n")
    free = qpsreader.readMpsProblem(str(_write(tmp_path / "free.mps", free)))
    assert free.variable_bounds["rows"].tolist() == [3]
    assert free.variable_bounds["columns"].tolist() == [1]


# min x + y s.t. x + y >= -10 with only "UP BND X -2": CPLEX, Gurobi and
# lp_solve take a negative upper bound without a lower bound as x <= -2
# with x free below, and the optimum is -10. HiGHS keeps the default lower
# bound 0 and warns about the inconsistent bounds [0, -2]; posed like that
# the problem is infeasible.
_NEGATIVE_UP = """\
NAME          NEGUB
ROWS
 N  COST
 G  R1
COLUMNS
    X         COST      1.0        R1        1.0
    Y         COST      1.0        R1        1.0
RHS
    RHS       R1        -10.0
BOUNDS
{bounds}ENDATA
"""


def test_negative_upper_bound_alone_frees_the_lower_bound(tmp_path: Path):
    pytest.importorskip("highspy")
    path = _write(tmp_path / "negub.mps", _NEGATIVE_UP.format(bounds=" UP BND       X         -2.0\n"))

    with pytest.warns(UserWarning, match="negative upper bound"):
        a, c, l, u = qpsreader.readMpsLp(str(path))

    # One constraint row, then one row per variable with a finite bound.
    assert l.tolist() == [-10.0, -np.inf, 0.0]
    assert u.tolist() == [np.inf, -2.0, np.inf]


def test_negative_upper_bound_is_freed_when_highs_reads_it_without_a_warning(tmp_path: Path, monkeypatch):
    """highspy 1.16 returns kOk for a lone negative UP bound (it only logs
    the inconsistent bounds), so the fix must not depend on kWarning."""
    highspy = pytest.importorskip("highspy")
    real_read = highspy.Highs.readModel

    def read_model_ok(self, *args, **kwargs):
        real_read(self, *args, **kwargs)
        return highspy.HighsStatus.kOk

    monkeypatch.setattr(highspy.Highs, "readModel", read_model_ok)
    path = _write(tmp_path / "negub.mps", _NEGATIVE_UP.format(bounds=" UP BND       X         -2.0\n"))

    with pytest.warns(UserWarning, match="negative upper bound"):
        _, _, l, u = qpsreader.readMpsLp(str(path))

    assert l.tolist() == [-10.0, -np.inf, 0.0]
    assert u.tolist() == [np.inf, -2.0, np.inf]


def test_negative_upper_bound_with_a_stated_lower_bound_is_kept(tmp_path: Path):
    # The file states 0 <= x <= -2: infeasible as written, and posed so.
    pytest.importorskip("highspy")
    bounds = " LO BND       X         0.0\n UP BND       X         -2.0\n"
    path = _write(tmp_path / "neglo.mps", _NEGATIVE_UP.format(bounds=bounds))

    a, c, l, u = qpsreader.readMpsLp(str(path))

    assert l.tolist() == [-10.0, 0.0, 0.0]
    assert u.tolist() == [np.inf, -2.0, np.inf]


def test_negative_upper_bound_in_a_compressed_file(tmp_path: Path):
    pytest.importorskip("highspy")
    path = tmp_path / "negub.mps.bz2"
    path.write_bytes(bz2.compress(_NEGATIVE_UP.format(bounds=" UP BND       X         -2.0\n").encode()))

    with pytest.warns(UserWarning, match="negative upper bound"):
        _, _, l, _ = qpsreader.readMpsLp(str(path))

    assert l.tolist() == [-10.0, -np.inf, 0.0]


_TWO_SETS = """\
NAME          SETS
ROWS
 N  COST
 L  R1
 G  R2
COLUMNS
    X         COST      1.0        R1        1.0
    Y         COST      1.0        R1        1.0
    Y         R2        1.0
RHS
{rhs}RANGES
{ranges}BOUNDS
{bounds}ENDATA
"""
_FIRST_SETS = {
    "rhs": "    A         R1        10.0       R2        2.0\n",
    "ranges": "    A         R1        4.0\n",
    "bounds": " LO A         X         1.0\n FR A         Y\n",
}
_SECOND_SETS = {
    "rhs": "    B         R1        99.0\n    B         COST      -5.0\n",
    "ranges": "    B         R2        3.0\n",
    "bounds": " UP B         X         7.0\n UP B         Y         8.0\n",
}


@pytest.mark.parametrize("suffix", ["", ".gz"])
def test_the_first_set_of_each_section_is_used(tmp_path: Path, suffix, recwarn):
    """HiGHS merges the sets of a section, whatever their names: X would get
    the upper bound 7 of the second set beside the first's lower bound."""

    def read(name: str, sets: dict[str, str]):
        body = _TWO_SETS.format(**sets).encode()
        path = tmp_path / f"{name}.mps{suffix}"
        path.write_bytes(gzip.compress(body) if suffix else body)
        return qpsreader.readMpsProblem(str(path))

    one = read("one", _FIRST_SETS)
    assert not recwarn.list
    assert one.l.tolist() == [6.0, 2.0, 1.0] and one.u.tolist() == [10.0, np.inf, np.inf]
    two = read("two", {key: _FIRST_SETS[key] + _SECOND_SETS[key] for key in _FIRST_SETS})
    assert [str(w.message) for w in recwarn.list] == [
        f"two.mps{suffix}: only the first set of each section is used, not RHS B, RANGES B, BOUNDS B"
    ]
    assert two.l.tolist() == one.l.tolist() and two.u.tolist() == one.u.tolist()
    assert two.offset == one.offset == 0.0
    assert (two.mat != one.mat).nnz == 0


def test_lines_that_name_no_set_are_all_kept(tmp_path: Path, recwarn):
    # Without set names the first word of a line is a row or a column.
    sets = {
        "rhs": "              R1        10.0\n              R2        2.0\n",
        "ranges": _FIRST_SETS["ranges"],
        "bounds": " UP           X         7.0\n UP           Y         8.0\n",
    }
    path = _write(tmp_path / "unnamed.mps", _TWO_SETS.format(**sets))
    problem = qpsreader.readMpsProblem(str(path))
    assert problem.l.tolist() == [6.0, 2.0, 0.0, 0.0]
    assert problem.u.tolist() == [10.0, np.inf, 7.0, 8.0]
    assert not recwarn.list


def test_sets_are_told_from_names_with_spaces(tmp_path: Path):
    # Fixed-format names may contain spaces (NETLIB forplan's do), and a set
    # may have the name of a column.
    body = """\
ROWS
 N  COST
 L  R 1
RHS
    A         R 1       10.0
    R 1       10.0
    B         R 1       99.0
BOUNDS
 UP Y         X 1       1.0
 MI X 1
 FR Y         X 1
 UP Z         X 1       2.0
 BV Z         Y
 LO Y         0.0
ENDATA
"""
    path = _write(tmp_path / "spaces.mps", body)
    later, sets = qpsreader._lines_of_later_sets(str(path), types.SimpleNamespace(col_names_=["X  1", "Y"]))
    lines = body.splitlines()
    assert [lines[index].split()[:2] for index in sorted(later)] == [["B", "R"], ["UP", "Z"], ["BV", "Z"]]
    assert sets == ["RHS B", "BOUNDS Z"]


def test_compressed_file_is_decompressed_in_pieces(tmp_path: Path, monkeypatch):
    """A compressed file was read whole into memory (twice, with the text
    scan for quadratic sections) before HiGHS saw it."""
    pytest.importorskip("highspy")
    path = tmp_path / "tiny.mps.gz"
    with gzip.open(path, "wt") as handle:
        handle.write(_TINY_MPS)
    real_open = gzip.open

    class _NoWholeRead:
        def __init__(self, handle):
            self._handle = handle

        def read(self, size=-1):
            assert size is not None and size > 0, "the whole file was read at once"
            return self._handle.read(size)

        def readinto(self, buffer):
            return self._handle.readinto(buffer)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self._handle.close()

    monkeypatch.setattr(qpsreader.gzip, "open", lambda *args, **kwargs: _NoWholeRead(real_open(*args, **kwargs)))

    a, c, l, u = qpsreader.readMpsLp(str(path))
    assert c.tolist() == [1.0, 1.0]


def test_readMpsLp_normalizes_sentinel_bounds_to_inf(tmp_path: Path):
    # +-1e20 bound values are infinity sentinels, not data: they must come
    # back as true np.inf, and a variable whose bounds are both sentinels
    # must not get a bound row at all (previously X1's u leaked as 1e20).
    path = _write(tmp_path / "sent.mps", _SENTINEL_BOUND_MPS)
    a, c, l, u = qpsreader.readMpsLp(str(path))
    # 1 constraint row + 1 bound row for X1 (finite default lower of 0);
    # X2 is free after sentinel normalization so its row is dropped.
    assert a.shape == (2, 2)
    assert l.tolist() == [1.0, 0.0]
    assert u.tolist() == [np.inf, np.inf]


_MAX_BODY = """\
ROWS
 N  COST
 L  C1
 L  C2
COLUMNS
    X    COST   3.0   C1   1.0
    X    C2     1.0
    Y    COST   2.0   C1   1.0
    Y    C2     3.0
RHS
    RHS   C1   4.0   C2   6.0
BOUNDS
 UP BND   X   3.0
ENDATA
"""


@pytest.mark.parametrize(
    ("objsense", "expected_cost"),
    [
        # maximise 3x + 2y is posed as minimise -3x - 2y.
        ("OBJSENSE\n    MAX\n", [-3.0, -2.0]),
        ("OBJSENSE\n    MAXIMIZE\n", [-3.0, -2.0]),
        ("OBJSENSE MAX\n", [-3.0, -2.0]),
        ("OBJSENSE\n    MIN\n", [3.0, 2.0]),
        ("", [3.0, 2.0]),
    ],
)
def test_readMpsLp_poses_a_maximisation_as_a_minimisation(
    tmp_path: Path, objsense: str, expected_cost: list[float]
):
    pytest.importorskip("highspy")
    path = _write(tmp_path / "sense.mps", "NAME          SENSE\n" + objsense + _MAX_BODY)
    a, c, l, u = qpsreader.readMpsLp(str(path))
    assert c.tolist() == expected_cost
    # The constraints do not depend on the sense.
    assert a.toarray().tolist() == [[1.0, 1.0], [1.0, 3.0], [1.0, 0.0], [0.0, 1.0]]
    assert l.tolist() == [-np.inf, -np.inf, 0.0, 0.0]
    assert u.tolist() == [4.0, 6.0, 3.0, np.inf]


@pytest.mark.parametrize(("suffix", "opener"), [(".mps.gz", gzip.open), (".mps.bz2", bz2.open)])
def test_readMpsLp_sense_survives_compression(tmp_path: Path, suffix: str, opener):
    pytest.importorskip("highspy")
    body = "NAME          SENSE\nOBJSENSE\n    MAX\n" + _MAX_BODY
    path = tmp_path / f"sense{suffix}"
    with opener(path, "wb") as handle:
        handle.write(body.encode())
    _, c, _, _ = qpsreader.readMpsLp(str(path))
    assert c.tolist() == [-3.0, -2.0]


def test_readMpsLp_fails_if_highs_does_not_report_the_sense(monkeypatch, tmp_path: Path):
    # A build without the sense must not hand a maximisation back as a
    # minimisation: there is no fallback.
    highspy = pytest.importorskip("highspy")
    monkeypatch.delattr(highspy, "ObjSense")
    path = _write(tmp_path / "sense.mps", "NAME          SENSE\nOBJSENSE\n    MAX\n" + _MAX_BODY)
    with pytest.raises(AttributeError, match="ObjSense"):
        qpsreader.readMpsLp(str(path))


def test_mps_dataset_solves_a_maximisation_to_its_optimum(tmp_path: Path):
    # maximise 3x + 2y, x + y <= 4, x + 3y <= 6, 0 <= x <= 3, y >= 0: the
    # optimum is 11 at (3, 1). Read as a minimisation of 3x + 2y, which is
    # what the loader used to do, the answer is 0 at the origin.
    pytest.importorskip("highspy")
    from solver_benchmarks.core import status
    from solver_benchmarks.datasets import get_dataset
    from solver_benchmarks.solvers.registry import get_solver

    data_root = tmp_path / "problem_classes"
    folder = data_root / "netlib_data" / "feasible"
    folder.mkdir(parents=True)
    _write(folder / "maxlp.mps", "NAME          MAXLP\nOBJSENSE\n    MAX\n" + _MAX_BODY)

    dataset = get_dataset("netlib")(repo_root=tmp_path, data_root=data_root)
    problem = dataset.load_problem("maxlp")
    assert problem.qp["q"].tolist() == [-3.0, -2.0]
    assert problem.qp["obj_type"] == "min"

    result = get_solver("highs")({"verbose": False}).solve(problem, tmp_path)
    assert result.status == status.OPTIMAL
    assert result.objective_value == pytest.approx(-11.0, abs=1e-7)


def test_mps_dataset_reports_an_unbounded_maximisation_as_unbounded(tmp_path: Path):
    # maximise x + y with x - y <= 1 and x, y >= 0 has no upper bound. Read as
    # a minimisation it has the optimum 0 at the origin.
    pytest.importorskip("highspy")
    from solver_benchmarks.core import status
    from solver_benchmarks.datasets import get_dataset
    from solver_benchmarks.solvers.registry import get_solver

    data_root = tmp_path / "problem_classes"
    folder = data_root / "netlib_data" / "feasible"
    folder.mkdir(parents=True)
    _write(folder / "unbounded.mps", "\n".join([
        "NAME          UNB", "OBJSENSE", "    MAX", "ROWS", " N  COST", " L  C1", "COLUMNS",
        "    X    COST   1.0   C1   1.0", "    Y    COST   1.0   C1   -1.0",
        "RHS", "    RHS   C1   1.0", "ENDATA", "",
    ]))

    problem = get_dataset("netlib")(repo_root=tmp_path, data_root=data_root).load_problem("unbounded")
    result = get_solver("highs")({"verbose": False}).solve(problem, tmp_path)
    assert result.status in {status.DUAL_INFEASIBLE, status.PRIMAL_OR_DUAL_INFEASIBLE}


# minimise x + 10 subject to x >= 4: the constant is the negated right-hand
# side of the objective row.
_CONSTANT_MIN = """\
NAME          CONST
ROWS
 N  COST
 G  C1
COLUMNS
    X    COST   1.0   C1   1.0
RHS
    RHS   COST   -10.0   C1   4.0
ENDATA
"""

# maximise 3x + 2y + 5 over the region of _MAX_BODY: 11 + 5 = 16.
_CONSTANT_MAX = "NAME          CONSTMAX\nOBJSENSE\n    MAX\n" + _MAX_BODY.replace(
    "    RHS   C1   4.0   C2   6.0\n", "    RHS   C1   4.0   C2   6.0\n    RHS   COST   -5.0\n"
)


def test_readMpsProblem_returns_the_objective_constant(tmp_path: Path):
    pytest.importorskip("highspy")
    minimise = qpsreader.readMpsProblem(str(_write(tmp_path / "min.mps", _CONSTANT_MIN)))
    assert minimise.c.tolist() == [1.0] and minimise.offset == 10.0 and minimise.maximise is False
    # A maximisation is returned as the minimisation of minus its objective,
    # the constant included.
    maximise = qpsreader.readMpsProblem(str(_write(tmp_path / "max.mps", _CONSTANT_MAX)))
    assert maximise.c.tolist() == [-3.0, -2.0] and maximise.offset == -5.0 and maximise.maximise is True
    # readMpsLp keeps its four values.
    a, c, l, u = qpsreader.readMpsLp(str(tmp_path / "max.mps"))
    assert c.tolist() == [-3.0, -2.0] and a.shape == (4, 2)


def _solve_netlib_file(tmp_path: Path, name: str, body: str):
    from solver_benchmarks.datasets import get_dataset
    from solver_benchmarks.solvers.registry import get_solver
    from solver_benchmarks.worker import _reported_objective

    data_root = tmp_path / "problem_classes"
    folder = data_root / "netlib_data" / "feasible"
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / f"{name}.mps", body)
    problem = get_dataset("netlib")(repo_root=tmp_path, data_root=data_root).load_problem(name)
    result = get_solver("highs")({"verbose": False}).solve(problem, tmp_path)
    return problem, result, _reported_objective(problem, result.objective_value)


def test_mps_dataset_records_the_objective_with_its_constant(tmp_path: Path):
    pytest.importorskip("highspy")
    from solver_benchmarks.core import status

    problem, result, reported = _solve_netlib_file(tmp_path, "constmin", _CONSTANT_MIN)
    assert problem.qp["r"] == 10.0 and problem.metadata["original_obj_type"] == "min"
    assert result.status == status.OPTIMAL
    assert reported == pytest.approx(14.0, abs=1e-7)  # 4 + 10, the optimum the file states

    problem, result, reported = _solve_netlib_file(tmp_path, "constmax", _CONSTANT_MAX)
    assert problem.qp["r"] == -5.0 and problem.metadata["original_obj_type"] == "max"
    assert problem.qp["obj_type"] == "min"
    assert result.status == status.OPTIMAL
    assert reported == pytest.approx(-16.0, abs=1e-7)  # minus the file's optimum, 11 + 5


def test_netlib_e226_is_recorded_with_its_constant(tmp_path):
    # The one bundled file with a constant term (7.113). Its optimum as HiGHS
    # solves the file is -11.6389; the Netlib table lists -18.7519, the value
    # without the constant, which is what the harness used to record.
    pytest.importorskip("highspy")
    from solver_benchmarks.core import status
    from solver_benchmarks.datasets import get_dataset
    from solver_benchmarks.solvers.registry import get_solver
    from solver_benchmarks.worker import _reported_objective

    dataset = get_dataset("netlib")()
    if "e226" not in {spec.name for spec in dataset.list_problems()}:
        pytest.skip("bundled Netlib data is not present")
    problem = dataset.load_problem("e226")
    assert problem.qp["r"] == pytest.approx(7.113)
    assert problem.metadata["original_obj_type"] == "min"
    result = get_solver("highs")({"verbose": False}).solve(problem, tmp_path)
    assert result.status == status.OPTIMAL
    assert result.objective_value == pytest.approx(-18.7519290, rel=1e-6)
    assert _reported_objective(problem, result.objective_value) == pytest.approx(-11.6389290, rel=1e-6)
