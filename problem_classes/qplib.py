"""QPLIB problem loader.

Reads a single ``.qplib`` text file into a (P, q, r, A, l, u, n, m)
QP. The previous implementation called ``linecache.getline`` once per
header line and then ``pandas.read_csv(skiprows=...)`` once per COO
section, which re-read the file from byte zero on every section. For
QPLIB instances with many sections this was O(file_size · num_sections)
and dominated the load step.

This rewrite reads the file once into memory and walks it with a
single cursor; that rewrite did not change the output. The objective
Hessian follows qplib.zib.de's convention (see the objective entries
below).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as spa


class UnsupportedQPLIBProblem(ValueError):
    """A QPLIB problem of a type that is not a convex, continuous QP."""


class QPLIB:
    """QPLIB problem loaded from a ``.qplib`` text file."""

    def __init__(self, file_name: str, prob_name: str) -> None:
        self.prob_name = prob_name
        self._load_qplib_problem(file_name)
        self.qp_problem = self._generate_qp_problem()

    def _load_qplib_problem(self, filename: str) -> None:
        cursor = _Cursor(filename)

        cursor.next_line()  # The problem's name.
        self._check_type(cursor.next_line())

        # min / max
        # The sense is the first word of the line, in any case; the rest
        # of the line is a comment. Anything else is an error: guessing
        # would negate the objective of a file that says MINIMIZE.
        line = cursor.next_line()
        words = line.split()
        sense = words[0].lower() if words else ""
        if sense not in ("minimize", "maximize"):
            raise ValueError(
                f"QPLIB objective sense must be 'minimize' or 'maximize', got {line!r}"
            )
        original_obj_type = "min" if sense == "minimize" else "max"

        # number of variables
        n = cursor.next_int_with_keyword("variables")

        # number of constraints (optional row)
        m_value = cursor.optional_int_with_keyword("constraints")
        m = m_value if m_value is not None else 0

        # number of listed objective entries (optional row)
        n_obj_entries_value = cursor.optional_int_with_keyword(
            "quadratic", required_keyword2="objective"
        )
        n_obj_entries = n_obj_entries_value if n_obj_entries_value is not None else 0

        # Objective entries (i j v), n_obj_entries rows. qplib.zib.de defines
        # the objective as 1/2 x'Q0 x + b0'x + q0 with Q0 the lower-left
        # triangular matrix of the listed entries (https://qplib.zib.de/doc.html),
        # so a listed off-diagonal v contributes v/2 x_i x_j. The site's
        # .gms, .lp and .sol files and its published optima use that
        # reading: QPLIB_0018 lists "2 1 -19.8356" for the term
        # -9.9178 x2 x3. P is the symmetric matrix of the same quadratic
        # form, (Q0 + Q0')/2: the diagonal as listed and each off-diagonal
        # entry halved in both triangles. Mirroring the entries instead,
        # as the QPLIB paper's format appendix reads them, doubles every
        # cross term: 8 of the 19 convex instances then differ from the
        # published ones (8559 and 8567 become Maros-Meszaros CVXQP1_L and
        # CVXQP3_L, and 8515 a nonconvex QP).
        if n_obj_entries > 0:
            triplets = cursor.read_triplets(n_obj_entries)
            Q0 = spa.csc_matrix(
                (triplets[:, 2], (triplets[:, 0].astype(int) - 1, triplets[:, 1].astype(int) - 1)),
                shape=(n, n),
            )
            P = ((Q0 + Q0.T) * 0.5).tocsc()
        else:
            P = spa.csc_matrix((n, n))

        # q default + non-default entries
        q_dflt = cursor.next_float()
        q = _read_default_overrides(cursor, n, q_dflt)

        # objective constant r
        r = cursor.next_float()

        # constraint matrix A (only when there are constraints)
        if m > 0:
            nnz_A = cursor.next_int()
            if nnz_A > 0:
                triplets = cursor.read_triplets(nnz_A)
                A = spa.csc_matrix(
                    (
                        triplets[:, 2],
                        (
                            triplets[:, 0].astype(int) - 1,
                            triplets[:, 1].astype(int) - 1,
                        ),
                    ),
                    shape=(m, n),
                )
            else:
                A = spa.csc_matrix((m, n))
        else:
            A = spa.csc_matrix((0, n))

        # infinity sentinel (header marker; we keep the raw bound values
        # downstream and the solver layer interprets them).
        cursor.next_line()

        # constraint bounds (only when there are constraints)
        if m > 0:
            l_dflt = cursor.next_float()
            lc = _read_default_overrides(cursor, m, l_dflt)
            u_dflt = cursor.next_float()
            uc = _read_default_overrides(cursor, m, u_dflt)
        else:
            lc = np.array([], dtype=float)
            uc = np.array([], dtype=float)

        # variable bounds
        lx_dflt = cursor.next_float()
        lx = _read_default_overrides(cursor, n, lx_dflt)
        ux_dflt = cursor.next_float()
        ux = _read_default_overrides(cursor, n, ux_dflt)

        # x0 / y0 / w0 are read for spec completeness but the benchmark
        # pipeline does not use them. Keeping the cursor advanced means a
        # malformed file fails here instead of leaking into the next
        # section's parse.
        x0_dflt = cursor.next_float()
        _ = _read_default_overrides(cursor, n, x0_dflt)
        y0_dflt = cursor.next_float()
        _ = _read_default_overrides(cursor, m, y0_dflt)
        w0_dflt = cursor.next_float()
        _ = _read_default_overrides(cursor, n, w0_dflt)

        # Assemble the QP. QPLIB encodes either a min or max direction;
        # we always present the loaded data as a minimization problem
        # and record the original direction in ``original_obj_type`` for
        # callers that want to surface it. Without this, the worker's
        # _reported_objective would apply a second negation when
        # obj_type == "max".
        self.n = n
        self.m = m + n  # Combine variable bounds with linear constraints
        self.A = spa.vstack([A, spa.eye(n)]).tocsc()
        self.l = np.hstack([lc, lx])
        self.u = np.hstack([uc, ux])
        self.variable_bounds = {"rows": np.arange(m, m + n), "columns": np.arange(n)}
        self.P = P
        self.q = q
        self.r = r
        self.original_obj_type = original_obj_type
        if original_obj_type == "max":
            self.P = self.P * -1
            self.q = self.q * -1
            self.r = -self.r
        self.obj_type = "min"

    def _check_type(self, line: str) -> None:
        """Refuse a problem this reader would misread, or no solver here solves.

        The type is three letters: the objective (linear, diagonal convex,
        convex or, as Q, any other quadratic), the variables (continuous or
        with integers) and the constraints (none, box, linear or with
        quadratic ones). Integer variables would load as their relaxation,
        and quadratic constraints as linear ones with every later section
        read from the wrong lines. Of a nonconvex objective any stationary
        point passes the KKT check as an optimum.
        """
        words = line.split()
        code = words[0].upper() if words else ""
        if len(code) != 3:
            raise ValueError(f"QPLIB problem {self.prob_name}: {line!r} is not a problem type such as CCL")
        objective, variables, constraints = tuple(code)
        reasons = []
        if objective not in "LDC":
            reasons.append("a nonconvex objective")
        if variables != "C":
            reasons.append("integer variables")
        if constraints not in "NBL":
            reasons.append("quadratic constraints")
        if reasons:
            raise UnsupportedQPLIBProblem(
                f"QPLIB problem {self.prob_name} is of type {code}, with {' and '.join(reasons)}; "
                "only convex QPs with continuous variables and linear constraints are supported"
            )

    @staticmethod
    def name() -> str:
        return "QPLIB"

    def _generate_qp_problem(self) -> dict:
        return {
            "P": self.P,
            "q": self.q,
            "r": self.r,
            "A": self.A,
            "l": self.l,
            "u": self.u,
            "n": self.n,
            "m": self.m,
            "variable_bounds": self.variable_bounds,
        }


class _Cursor:
    """Single-pass cursor over a QPLIB file's whitespace-tokenized lines.

    Lines are stripped of trailing newlines. Blank lines are dropped at
    read time so the cursor never has to peek for them.
    """

    def __init__(self, filename: str) -> None:
        with open(filename, encoding="utf-8") as handle:
            # Strip blank lines so a stray trailing newline in a fixture
            # doesn't shift the cursor and cause a parse error several
            # sections later.
            self._lines = [line.rstrip("\n") for line in handle if line.strip()]
        self._idx = 0

    def _peek(self) -> str | None:
        if self._idx >= len(self._lines):
            return None
        return self._lines[self._idx]

    def next_line(self) -> str:
        if self._idx >= len(self._lines):
            raise ValueError("QPLIB file ended unexpectedly")
        line = self._lines[self._idx]
        self._idx += 1
        return line

    def next_int(self) -> int:
        return int(self.next_line().split()[0])

    def next_float(self) -> float:
        return float(self.next_line().split()[0])

    def next_int_with_keyword(self, keyword: str) -> int:
        line = self.next_line()
        parts = line.split()
        if keyword not in parts:
            raise ValueError(
                f"Expected QPLIB header line containing {keyword!r}, got {line!r}"
            )
        return int(parts[0])

    def optional_int_with_keyword(
        self,
        keyword: str,
        *,
        required_keyword2: str | None = None,
    ) -> int | None:
        """Read the current line if it is the keyword line; otherwise
        leave the cursor where it was so the caller can parse the
        following section. Returns the integer value if present.
        """
        line = self._peek()
        if line is None:
            return None
        parts = line.split()
        if keyword not in parts:
            return None
        if required_keyword2 is not None and required_keyword2 not in parts:
            return None
        self._idx += 1
        return int(parts[0])

    def read_triplets(self, count: int) -> np.ndarray:
        """Read ``count`` whitespace-separated lines of three numbers.

        Returns a (count, 3) float array. ``i, j`` columns are 1-indexed
        in the file and are not converted here — callers cast and
        subtract 1 as needed for the matrix they're building.
        """
        rows: list[list[float]] = []
        for _ in range(count):
            line = self.next_line()
            parts = line.split()
            if len(parts) < 3:
                raise ValueError(
                    f"Expected three values per triplet line, got {line!r}"
                )
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
        return np.array(rows, dtype=float)

    def read_index_value_pairs(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Read ``count`` ``index value`` lines. Returns
        (1-indexed index ints, float values).
        """
        if count == 0:
            return np.array([], dtype=int), np.array([], dtype=float)
        indices = np.empty(count, dtype=int)
        values = np.empty(count, dtype=float)
        for k in range(count):
            line = self.next_line()
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(
                    f"Expected two values per index/value line, got {line!r}"
                )
            indices[k] = int(parts[0])
            values[k] = float(parts[1])
        return indices, values


def _read_default_overrides(
    cursor: _Cursor, length: int, default_value: float
) -> np.ndarray:
    """Read a ``<count>`` line followed by ``count`` ``<index> <value>``
    lines and return a length-``length`` array filled with
    ``default_value`` and overridden at the indices.
    """
    count = cursor.next_int()
    out = np.full(length, float(default_value), dtype=float)
    if count > 0:
        indices, values = cursor.read_index_value_pairs(count)
        # File indices are 1-based.
        out[indices - 1] = values
    return out
