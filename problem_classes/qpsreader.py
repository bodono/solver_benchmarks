"""Read MPS (and QPS) files into the canonical (A, c, l, u) form via HiGHS."""

from __future__ import annotations

import bz2
import contextlib
import gzip
import os
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import sparse

# Bound magnitudes at or beyond this are infinity sentinels (the MPS
# datasets document +-1e20, sometimes stored with representation error;
# HiGHS hands the literal values back). Normalized to true np.inf on the
# correct side only — a wrong-signed huge bound (u <= -1e19 or
# l >= +1e19) encodes an infeasible-scale demand, not infinity, and is
# kept as data (same policy as transforms/cones.py).
_INF_SENTINEL = 1.0e19


def _sanitize_lower(v: np.ndarray) -> np.ndarray:
    return np.where(v <= -_INF_SENTINEL, -np.inf, v)


def _sanitize_upper(v: np.ndarray) -> np.ndarray:
    return np.where(v >= _INF_SENTINEL, np.inf, v)


class QuadraticDataIgnoredWarning(UserWarning):
    """A reader that returns only the linear part dropped a quadratic objective.

    ``readMpsLp`` returns ``(A, c, l, u)``; ``readMpsProblem`` returns the
    quadratic objective as well.
    """


class MpsProblem(NamedTuple):
    """An LP read from an MPS file, as the minimisation the harness solves:
    minimise ``c'x + offset`` subject to ``l <= mat x <= u``."""

    mat: sparse.csc_matrix
    c: np.ndarray
    l: np.ndarray
    u: np.ndarray
    # Constant term of the objective of the minimisation: the file's constant,
    # with its sign changed if the file states a maximisation.
    offset: float
    # Whether the file states a maximisation. ``c``, ``offset`` and
    # ``hessian`` are then minus the file's, and the optimum of the file is
    # minus the optimum of the minimisation.
    maximise: bool
    # The symmetric ``P`` of a quadratic objective ``0.5 x'Px`` (QUADOBJ,
    # QMATRIX or QSECTION, as HiGHS reads them), or None for an LP.
    hessian: sparse.csc_matrix | None = None
    # The rows of ``mat`` that are bounds on single columns, in the form of a
    # QP's ``variable_bounds`` (solver_benchmarks.core.problem.check_qp_layout).
    variable_bounds: dict[str, np.ndarray] | None = None


def readMpsProblem(filename) -> MpsProblem:
    """Read an MPS file as the minimisation the harness solves.

    Supports plain ``.mps``, gzip-compressed ``.mps.gz``, and bzip2-compressed
    ``.mps.bz2`` files. HiGHS' ``readModel`` only accepts plain MPS files on
    disk, so compressed inputs are first decompressed, in pieces, to a
    temporary file. A quadratic objective section is returned as
    ``hessian``. Of several sets in an RHS, RANGES or BOUNDS section the
    first is used, as the MPS convention has it, with a warning.
    """

    path = Path(filename)
    suffix = "".join(path.suffixes[-2:]).lower() if path.suffixes else ""

    if suffix.endswith(".gz") or path.suffix.lower() == ".gz":
        with _decompressed_temp_file(path, gzip.open) as tmp:
            return _read_uncompressed_mps_problem(tmp, source_name=path.name)
    if suffix.endswith(".bz2") or path.suffix.lower() == ".bz2":
        with _decompressed_temp_file(path, bz2.open) as tmp:
            return _read_uncompressed_mps_problem(tmp, source_name=path.name)
    return _read_uncompressed_mps_problem(str(path))


def readMpsLp(filename):
    """Read an MPS LP file and return ``(mat, c, l, u)`` in canonical bound form.

    The objective's constant term is left out; ``readMpsProblem`` returns it.
    A quadratic objective section (QPS) is left out too, with a
    ``QuadraticDataIgnoredWarning``: the four values are then only the
    linear part of the problem the file states.
    """
    return _linear_part(readMpsProblem(filename), filename)


@contextlib.contextmanager
def _decompressed_temp_file(path: Path, opener):
    fd, tmp_path = tempfile.mkstemp(suffix=".mps")
    try:
        with os.fdopen(fd, "wb") as out_handle, opener(path, "rb") as in_handle:
            # In pieces: decompressed MIPLIB and Mittelmann files reach
            # gigabytes.
            shutil.copyfileobj(in_handle, out_handle)
        yield tmp_path
    finally:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass


def _read_uncompressed_mps(filename: str):
    return _linear_part(_read_uncompressed_mps_problem(filename), filename)


def _linear_part(problem: MpsProblem, filename) -> tuple:
    if problem.hessian is not None and problem.hessian.nnz:
        warnings.warn(
            f"MPS file {Path(filename).name} has a quadratic objective section "
            "(QUADOBJ/QMATRIX/QSECTION), which readMpsLp leaves out; use "
            "readMpsProblem to keep it.",
            QuadraticDataIgnoredWarning,
            stacklevel=3,
        )
    return tuple(problem[:4])


def _read_uncompressed_mps_problem(filename: str, source_name: str | None = None) -> MpsProblem:
    import highspy

    h = highspy.Highs()
    # Silence HiGHS console output; otherwise readModel pollutes stdout.
    with contextlib.suppress(Exception):
        h.silent()
    read_status = h.readModel(str(filename))
    warning_status = getattr(highspy.HighsStatus, "kWarning", None)
    if read_status not in (highspy.HighsStatus.kOk, warning_status):
        raise RuntimeError(
            f"HiGHS failed to read MPS file {filename!r} (status={read_status!r})"
        )
    lp = h.getLp()
    if lp.num_col_ == 0:
        raise RuntimeError(f"HiGHS read empty model from {filename!r}")
    later, sets = _lines_of_later_sets(filename, lp)
    if later:
        source_name = source_name or Path(filename).name
        warnings.warn(
            f"{source_name}: only the first set of each section is used, not {', '.join(sets)}",
            UserWarning,
            stacklevel=3,
        )
        with tempfile.TemporaryDirectory() as folder:
            first_sets = Path(folder) / "first_sets.mps"
            with open(filename, "rb") as source, open(first_sets, "wb") as target:
                target.writelines(line for index, line in enumerate(source) if index not in later)
            return _read_uncompressed_mps_problem(str(first_sets), source_name)
    raw = lp.a_matrix_
    a = sparse.csc_matrix(
        (np.asarray(raw.value_, dtype=float), raw.index_, raw.start_),
        shape=(raw.num_row_, raw.num_col_),
    )
    c = np.asarray(lp.col_cost_, dtype=float)
    # Everything downstream minimises. A file that HiGHS reads as a
    # maximisation is posed as the minimisation of minus its objective,
    # constant term included, as the CBLIB and QPLIB loaders do. The sense
    # is read without a fallback: a HiGHS build that does not report it must
    # fail here, not hand back a maximisation as a minimisation.
    offset = float(lp.offset_)
    maximise = bool(lp.sense_ == highspy.ObjSense.kMaximize)
    if maximise:
        c = -c
        offset = -offset
    n = c.size
    x_low = _sanitize_lower(np.asarray(lp.col_lower_, dtype=float))
    x_upper = _sanitize_upper(np.asarray(lp.col_upper_, dtype=float))
    # Not gated on HiGHS' read status: some highspy versions warn about the
    # inconsistent bounds, others (1.16) return kOk. The check returns at
    # once when no column has lower bound 0 and a negative upper bound.
    x_low = _free_lower_bounds_below_negative_upper(
        filename, lp, x_low, x_upper, source_name or Path(filename).name
    )
    c_low = _sanitize_lower(np.asarray(lp.row_lower_, dtype=float))
    c_upper = _sanitize_upper(np.asarray(lp.row_upper_, dtype=float))

    finite_var_bounds = np.flatnonzero(np.isfinite(x_low) | np.isfinite(x_upper))
    l = np.hstack((c_low, x_low[finite_var_bounds]))
    u = np.hstack((c_upper, x_upper[finite_var_bounds]))
    mat = sparse.vstack(
        (a, sparse.eye(n, format="csr")[finite_var_bounds, :]),
        format="csc",
    )
    hessian = _symmetric_hessian(h.getModel().hessian_, n)
    if hessian is not None and maximise:
        hessian = -hessian
    variable_bounds = {
        "rows": np.arange(a.shape[0], mat.shape[0]),
        "columns": finite_var_bounds,
    }
    return MpsProblem(mat, c, l, u, offset, maximise, hessian, variable_bounds)


def _symmetric_hessian(hessian, n: int) -> sparse.csc_matrix | None:
    """The full symmetric matrix of HiGHS' Hessian, or None if there is none.

    HiGHS stores the Hessian of ``0.5 x'Qx`` by columns, as its lower
    triangle (``kTriangular``, what it builds from QUADOBJ, QMATRIX and
    QSECTION) or whole (``kSquare``).
    """
    dim = int(getattr(hessian, "dim_", 0))
    if dim == 0 or len(hessian.value_) == 0:
        return None
    stored = sparse.csc_matrix(
        (np.asarray(hessian.value_, dtype=float), np.asarray(hessian.index_), np.asarray(hessian.start_)),
        shape=(dim, dim),
    )
    if dim != n:
        raise RuntimeError(f"HiGHS returned a Hessian of order {dim} for {n} columns")
    import highspy

    if hessian.format_ == highspy.HessianFormat.kSquare:
        return stored
    lower = sparse.tril(stored, format="csc")
    return sparse.csc_matrix(lower + sparse.tril(lower, -1).T)


def _lines_of_later_sets(filename: str, lp) -> tuple[set[int], list[str]]:
    """The lines (by index) of an MPS file that belong to a second RHS,
    RANGES or BOUNDS set, and those sets as ``SECTION name``.

    A file may state several sets of each, of which a run uses one, by
    default the first. HiGHS (checked on 1.14 and 1.15.1) ignores the names
    and merges the sets into a problem that is none of them. The name of a
    set may be left out and names may contain spaces, so a word counts as a
    set's name only where the line is unreadable without it: a line that
    names no set is kept.
    """
    words_seen: dict[str, set[str]] = {}
    for _, section, words in _data_lines(filename, _SET_SECTIONS):
        words_seen.setdefault(section, set()).add(words[0])
    several = {section for section, words in words_seen.items() if len(words) > 1}
    if not several:
        return set(), []
    columns = {" ".join(name.split()) for name in lp.col_names_}
    rows = {" ".join(words[1:]) for _, _, words in _data_lines(filename, {"ROWS"})}
    first: dict[str, str] = {}
    later: set[int] = set()
    sets: dict[str, None] = {}
    for index, section, words in _data_lines(filename, several):
        names = columns if section == "BOUNDS" else rows
        if _starts_with_name(words, names) or not _starts_with_name(words[1:], names):
            continue
        if words[0] != first.setdefault(section, words[0]):
            later.add(index)
            sets[f"{section} {words[0]}"] = None
    return later, list(sets)


_SET_SECTIONS = frozenset({"RHS", "RANGES", "BOUNDS"})


def _data_lines(filename: str, sections):
    """``(index, section, words)`` of each data line of ``sections``, a bound
    without its type."""
    section = ""
    # latin-1 reads any byte, and lines end only where they do for a binary file.
    with open(filename, encoding="latin-1", newline="\n") as handle:
        for index, line in enumerate(handle):
            if line[0].isspace():
                if section not in sections:
                    continue
            elif line[0] == "*":
                continue
            words = line.split()
            if not words:
                continue
            word = words[0].upper()
            # A free-format data line may start in the first column too, and
            # name its set RHS.
            if not line[0].isspace() and word in _MPS_SECTIONS and (len(words) == 1 or word != section):
                section = word
            elif section in sections:
                words = words[1:] if section == "BOUNDS" else words
                if words:
                    yield index, section, words


def _starts_with_name(words: list[str], names: set[str]) -> bool:
    """Whether ``words`` are one of ``names`` followed by a number or nothing."""
    return any(
        " ".join(words[:end]) in names and (end == len(words) or _is_number(words[end]))
        for end in range(1, len(words) + 1)
    )


def _is_number(word: str) -> bool:
    try:
        float(word)
    except ValueError:
        return False
    return True


# Bound types that state a lower bound (MI and FR state -infinity).
_LOWER_BOUND_TYPES = frozenset({"LO", "FX", "FR", "MI", "BV", "LI"})
# Section keywords, which start in the first column (a free-format data
# line may too, so the keyword decides).
_MPS_SECTIONS = frozenset(
    {
        "NAME", "OBJSENSE", "OBJSENSEMPS", "OBJNAME", "ROWS", "USERCUTS", "LAZYCONS",
        "COLUMNS", "RHS", "RANGES", "BOUNDS", "SOS", "QUADOBJ", "QMATRIX", "QSECTION",
        "QCMATRIX", "CSECTION", "INDICATORS", "GENCONS", "PWLOBJ", "ENDATA",
    }
)


def _free_lower_bounds_below_negative_upper(
    filename: str, lp, x_low: np.ndarray, x_upper: np.ndarray, source_name: str
) -> np.ndarray:
    """Apply the usual MPS convention to a negative upper bound alone.

    A column with an ``UP`` bound below zero and no lower bound of its own
    is free below in CPLEX, Gurobi and lp_solve. HiGHS keeps the default
    lower bound 0 and only reports the inconsistent bounds, which would
    pose an infeasible problem. Columns that show this (lower bound 0,
    upper bound negative) are checked against the BOUNDS section of the
    file, streamed: those with no lower bound stated
    get -infinity. A lower bound the file does state is kept, and the
    problem stays infeasible, as written.
    """
    suspects = np.flatnonzero((x_low == 0.0) & (x_upper < 0.0))
    if suspects.size == 0:
        return x_low
    names = list(lp.col_names_)
    if len(names) != x_low.size:
        return x_low
    wanted = {names[i]: i for i in suspects}
    stated: set[str] = set()
    in_bounds = False
    with open(filename, encoding="ascii", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if not fields or line.startswith("*"):
                continue
            if not line[0].isspace() and fields[0].upper() in _MPS_SECTIONS:
                in_bounds = fields[0].upper() == "BOUNDS"
                continue
            if in_bounds and fields[0].upper() in _LOWER_BOUND_TYPES:
                # Free format may leave out the bound set's name, so the
                # column is the second or the third field.
                stated.update(name for name in fields[1:3] if name in wanted)
    freed = [i for name, i in wanted.items() if name not in stated]
    if not freed:
        return x_low
    warnings.warn(
        f"{source_name}: {len(freed)} column(s) with a negative upper bound and "
        "no lower bound are taken as free below (as CPLEX and Gurobi read them); HiGHS "
        "kept the default lower bound 0",
        UserWarning,
        stacklevel=4,
    )
    x_low = x_low.copy()
    x_low[freed] = -np.inf
    return x_low
