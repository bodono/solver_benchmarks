"""QP dataset loaders: the .npz schema, subsets, preparation and downloads.

- An .npz P stored as one triangle reached the solvers as it was: adapters
  that read the upper triangle, the lower triangle or the whole matrix then
  solved three different problems, all reporting "optimal".
- .npz files were loaded with allow_pickle=True, which unpickles (and so
  can run) whatever a downloaded object array holds.
- Preparation ignored a single-valued subset (a QPLIB category, one MPC
  name), and a list subset was ignored by cutest_qp and crashed qplib.
- CUTEst preparation raised even when the exported files were present.
- QPLIB and DC OPF cached whatever the server returned, and QPLIB retried
  over plain HTTP after any HTTP error, a 404 included.
"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import scipy.io
import scipy.sparse as sp

from solver_benchmarks.datasets import cblib as cblib_module
from solver_benchmarks.datasets import dc_opf as dc_opf_module
from solver_benchmarks.datasets import get_dataset
from solver_benchmarks.datasets import libsvm_qp as libsvm_module
from solver_benchmarks.datasets import mittelmann_sdp as mittelmann_sdp_module
from solver_benchmarks.datasets import mpc_qpbenchmark as mpc_module
from solver_benchmarks.datasets import qplib as qplib_module
from solver_benchmarks.datasets import tsplib_sdp as tsplib_module
from solver_benchmarks.datasets.mpc_qpbenchmark import read_mpc_qpbenchmark_npz


def _dataset(name: str, tmp_path: Path, **options):
    return get_dataset(name)(repo_root=tmp_path, data_root=tmp_path / "problem_classes", **options)


def _folder(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / "problem_classes" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# ---------------------------------------------------------------------------
# The Hessian of an .npz file.
# ---------------------------------------------------------------------------

_FULL = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, -1.0], [0.0, -1.0, 3.0]])


@pytest.mark.parametrize("stored", [np.triu(_FULL), np.tril(_FULL)], ids=["upper", "lower"])
def test_npz_hessian_stored_as_one_triangle_is_mirrored(tmp_path: Path, stored):
    path = tmp_path / "tri.npz"
    np.savez(path, P=stored, q=np.ones(3))

    qp, metadata = read_mpc_qpbenchmark_npz(path)

    np.testing.assert_array_equal(qp["P"].toarray(), _FULL)
    assert metadata["nnz_p"] == 7


def test_npz_symmetric_and_diagonal_hessians_are_kept_as_stored(tmp_path: Path):
    for name, matrix in (("full", _FULL), ("diag", np.diag([1.0, 2.0, 3.0]))):
        np.savez(tmp_path / f"{name}.npz", P=matrix, q=np.ones(3))
        qp, _ = read_mpc_qpbenchmark_npz(tmp_path / f"{name}.npz")
        np.testing.assert_array_equal(qp["P"].toarray(), matrix)


def test_npz_hessian_with_rounding_asymmetry_is_symmetrized(tmp_path: Path):
    """A numerically computed export can be symmetric only to rounding; its
    symmetric part defines the same objective, so it loads."""
    matrix = np.array([[2.0, 1.0], [1.0 + 1e-11, 2.0]])
    path = tmp_path / "rounded.npz"
    np.savez(path, P=matrix, q=np.ones(2))
    qp, _ = read_mpc_qpbenchmark_npz(path)
    p = qp["P"].toarray()
    np.testing.assert_array_equal(p, p.T)
    np.testing.assert_allclose(p, (matrix + matrix.T) / 2, rtol=0, atol=0)


def test_npz_hessian_neither_symmetric_nor_triangular_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.npz"
    np.savez(path, P=np.array([[2.0, 1.0], [3.0, 2.0]]), q=np.ones(2))

    with pytest.raises(ValueError, match="neither symmetric nor triangular"):
        read_mpc_qpbenchmark_npz(path)


def test_cutest_dataset_mirrors_a_triangular_hessian(tmp_path: Path):
    folder = _folder(tmp_path, "cutest_qp_data")
    np.savez(folder / "TRI.npz", P=np.triu(_FULL), q=-np.ones(3))

    problem = _dataset("cutest_qp", tmp_path).load_problem("TRI")

    np.testing.assert_array_equal(problem.qp["P"].toarray(), _FULL)


# ---------------------------------------------------------------------------
# The objective of a .qplib file.
# ---------------------------------------------------------------------------


def _write_qplib_objective(folder: Path, name: str, entries: list[str]) -> None:
    """A 2-variable box QP whose objective lists ``entries`` (i j v)."""
    lines = ["TINY", "CCB", "minimize", "2 variables", "0 constraints"]
    lines += [f"{len(entries)} quadratic objective"]
    lines += entries
    lines += ["0.0", "0", "0.0", "1.0e30", "-1.0", "0", "1.0", "0"]
    lines += ["0.0", "0", "0.0", "0", "0.0", "0", ""]
    (folder / f"QPLIB_{name}.qplib").write_text("\n".join(lines))


def test_qplib_off_diagonal_objective_entry_counts_once(tmp_path: Path):
    """qplib.zib.de: 1/2 x'Q0 x with Q0 the lower triangle as listed, so
    "2 1 -2.0" is the term -x1 x2 (QPLIB_0018 lists "2 1 -19.8356" for
    -9.9178 x2 x3). Mirroring it gave -2 x1 x2: 8 of the 19 convex QPLIB
    instances then missed their published optima."""
    folder = _folder(tmp_path, "qplib_data")
    (folder / "list_convex_qps.txt").write_text("CCB (1)\n-------\n9999\n")
    _write_qplib_objective(folder, "9999", ["1 1 2.0", "2 1 -2.0", "2 2 4.0"])

    qp = _dataset("qplib", tmp_path).load_problem("9999").qp

    # x1^2 - x1 x2 + 2 x2^2 = 1/2 x'Px.
    np.testing.assert_array_equal(qp["P"].toarray(), [[2.0, -1.0], [-1.0, 4.0]])
    x = np.array([1.0, 1.0])
    assert 0.5 * x @ qp["P"] @ x == 2.0


def test_qplib_objective_entry_above_the_diagonal_gives_the_same_symmetric_p(tmp_path: Path):
    """No benchmark file lists one, but 1/2 x'Q0 x is the same form whichever
    triangle holds the entry, so P is its symmetric part either way."""
    folder = _folder(tmp_path, "qplib_data")
    (folder / "list_convex_qps.txt").write_text("CCB (1)\n-------\n9999\n")
    _write_qplib_objective(folder, "9999", ["1 1 2.0", "1 2 -2.0", "2 2 4.0"])

    qp = _dataset("qplib", tmp_path).load_problem("9999").qp

    np.testing.assert_array_equal(qp["P"].toarray(), [[2.0, -1.0], [-1.0, 4.0]])


def test_qplib_diagonal_objective_is_kept_as_listed(tmp_path: Path):
    folder = _folder(tmp_path, "qplib_data")
    (folder / "list_convex_qps.txt").write_text("CCB (1)\n-------\n9999\n")
    _write_qplib_objective(folder, "9999", ["1 1 2.5", "2 2 0.1"])

    qp = _dataset("qplib", tmp_path).load_problem("9999").qp

    np.testing.assert_array_equal(qp["P"].toarray(), [[2.5, 0.0], [0.0, 0.1]])


# ---------------------------------------------------------------------------
# Object arrays in an .npz file.
# ---------------------------------------------------------------------------

UNPICKLED: list[str] = []


def _record(tag: str) -> str:
    UNPICKLED.append(tag)
    return tag


class _Payload:
    def __reduce__(self):
        return (_record, ("ran",))


@pytest.mark.parametrize(
    ("arrays", "message"),
    [
        ({"G": np.eye(2)}, "G is given without h"),
        ({"G": np.eye(2), "h": np.ones(1)}, "h has 1 entries but G has 2 rows"),
        ({"A": np.ones((1, 3)), "b": np.ones(1)}, r"A has shape \(1, 3\) but q has 2 entries"),
        ({"A": np.ones((1, 2))}, "A is given without b"),
        ({"lb": np.zeros(3)}, "lb has 3 entries but q has 2"),
        ({"ub": np.ones(1)}, "ub has 1 entries but q has 2"),
        ({"P": np.eye(3)}, r"P has shape \(3, 3\) but q has 2 entries"),
    ],
)
def test_npz_arrays_that_do_not_fit_together_are_rejected(tmp_path: Path, arrays, message):
    path = tmp_path / "BAD.npz"
    np.savez(path, **{"P": np.eye(2), "q": np.ones(2), **arrays})
    with pytest.raises(ValueError, match=f"BAD.npz: {message}"):
        read_mpc_qpbenchmark_npz(path)


def test_npz_one_dimensional_rows_and_scalar_rhs_are_one_constraint(tmp_path: Path):
    path = tmp_path / "ROW.npz"
    np.savez(path, P=np.eye(2), q=np.ones(2), A=np.array([1.0, 1.0]), b=np.array(1.0))
    qp, _ = read_mpc_qpbenchmark_npz(path)
    assert qp["A"].shape == (1, 2)
    assert qp["l"].tolist() == [1.0] and qp["u"].tolist() == [1.0]
    assert qp["variable_bounds"]["rows"].tolist() == []


@pytest.mark.parametrize("bounds", [{"lb": np.zeros(2)}, {"ub": np.ones(2)}, {"lb": np.zeros(2), "ub": np.ones(2)}])
def test_npz_bounds_are_declared_as_such(tmp_path: Path, bounds):
    path = tmp_path / "bounds.npz"
    # The rows of G are single variables too, but constraints of the file.
    np.savez(path, P=np.eye(2), q=np.ones(2), G=np.eye(2), h=np.ones(2), **bounds)
    qp, _ = read_mpc_qpbenchmark_npz(path)
    assert qp["variable_bounds"]["rows"].tolist() == [2, 3]
    assert qp["variable_bounds"]["columns"].tolist() == [0, 1]


def test_npz_none_placeholders_load_as_missing(tmp_path: Path):
    path = tmp_path / "none.npz"
    np.savez(path, P=np.eye(2), q=np.ones(2), G=None, h=None, A=None, b=None, lb=np.zeros(2), ub=None)

    qp, _ = read_mpc_qpbenchmark_npz(path)

    assert qp["A"].shape == (2, 2)  # the bounds only
    assert qp["l"].tolist() == [0.0, 0.0]


def test_npz_object_arrays_other_than_none_are_not_unpickled(tmp_path: Path):
    UNPICKLED.clear()
    path = tmp_path / "payload.npz"
    np.savez(path, P=np.eye(2), q=np.ones(2), G=np.array(_Payload(), dtype=object))

    with pytest.raises(ValueError, match="object array"):
        read_mpc_qpbenchmark_npz(path)
    assert UNPICKLED == []


def test_npz_sparse_hessian_is_refused_with_a_message(tmp_path: Path):
    import scipy.sparse as sp

    path = tmp_path / "sparse.npz"
    np.savez(path, P=sp.csc_matrix(np.eye(2)), q=np.ones(2))

    with pytest.raises(ValueError, match="object array"):
        read_mpc_qpbenchmark_npz(path)


def test_mpc_downloads_from_the_pinned_revision(tmp_path: Path, monkeypatch):
    urls = []
    buffer = io.BytesIO()
    np.savez(buffer, P=np.eye(1), q=np.ones(1))

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(url, timeout=None):
        urls.append(url)
        return _Response(buffer.getvalue())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    mpc_module.download_mpc_qpbenchmark_problem("LIPMWALK0", tmp_path)

    assert urls == [
        "https://raw.githubusercontent.com/qpsolvers/mpc_qpbenchmark/"
        f"{mpc_module.MPC_QPBENCHMARK_REVISION}/data/LIPMWALK0.npz"
    ]
    assert f"ref={mpc_module.MPC_QPBENCHMARK_REVISION}" in mpc_module.MPC_QPBENCHMARK_API_URL


# ---------------------------------------------------------------------------
# CUTEst preparation and subsets.
# ---------------------------------------------------------------------------


def test_cutest_prepare_returns_when_the_requested_files_are_present(tmp_path: Path):
    folder = _folder(tmp_path, "cutest_qp_data")
    for name in ("HS35", "QAFIRO"):
        np.savez(folder / f"{name}.npz", P=np.eye(1), q=np.ones(1))

    _dataset("cutest_qp", tmp_path).prepare_data()
    _dataset("cutest_qp", tmp_path).prepare_data(problem_names=["HS35"])
    _dataset("cutest_qp", tmp_path).prepare_data(all_problems=True)
    _dataset("cutest_qp", tmp_path, subset="HS35,QAFIRO").prepare_data()


def test_cutest_prepare_names_only_the_missing_exports(tmp_path: Path):
    folder = _folder(tmp_path, "cutest_qp_data")
    np.savez(folder / "HS35.npz", P=np.eye(1), q=np.ones(1))

    with pytest.raises(RuntimeError) as excinfo:
        _dataset("cutest_qp", tmp_path).prepare_data(problem_names=["HS35", "QAFIRO"])
    assert "QAFIRO" in str(excinfo.value)
    assert "HS35" not in str(excinfo.value)
    assert (folder / "EXPORT_README.md").exists()

    with pytest.raises(RuntimeError, match="HS35MOD, QAFIRO, QPCBLEND"):
        _dataset("cutest_qp", tmp_path, subset="default").prepare_data()


def test_cutest_prepare_without_any_data_still_explains_the_export(tmp_path: Path):
    with pytest.raises(RuntimeError, match="cannot be downloaded automatically"):
        _dataset("cutest_qp", tmp_path).prepare_data()


def test_cutest_list_subset_filters(tmp_path: Path):
    folder = _folder(tmp_path, "cutest_qp_data")
    for name in ("HS35", "QAFIRO", "TRI"):
        np.savez(folder / f"{name}.npz", P=np.eye(1), q=np.ones(1))

    names = [spec.name for spec in _dataset("cutest_qp", tmp_path, subset=["HS35", "TRI"]).list_problems()]

    assert names == ["HS35", "TRI"]


# ---------------------------------------------------------------------------
# QPLIB subsets.
# ---------------------------------------------------------------------------


def _qplib_folder(tmp_path: Path) -> Path:
    folder = _folder(tmp_path, "qplib_data")
    (folder / "list_convex_qps.txt").write_text(
        "CCB (3)\n-------\n8790\n8792\n8991\n\nDCL (2)\n--------\n8495\n8500\n"
    )
    for problem_id in ("8790", "8792", "8495", "9001"):
        (folder / f"QPLIB_{problem_id}.qplib").write_text("")
    return folder


def test_qplib_list_subset_accepts_ids_and_categories(tmp_path: Path):
    _qplib_folder(tmp_path)

    def names(subset):
        return sorted(spec.name for spec in _dataset("qplib", tmp_path, subset=subset).list_problems())

    assert names(["9001"]) == ["9001"]
    assert names(["9001", "8495"]) == ["8495", "9001"]
    assert names(["ccb"]) == ["8790", "8792"]
    assert names("ccb,9001") == ["8790", "8792", "9001"]
    assert names("ccb") == ["8790", "8792"]
    assert names("9001") == ["9001"]


@pytest.mark.parametrize(
    ("subset", "expected"),
    [
        ("ccb", ["8790", "8792", "8991"]),
        ("dcl", ["8495", "8500"]),
        ("8792", ["8792"]),
        (None, list(qplib_module.QPLIB_DEFAULT_SUBSET)),
        ("default", list(qplib_module.QPLIB_DEFAULT_SUBSET)),
    ],
)
def test_qplib_prepare_downloads_the_configured_subset(tmp_path: Path, monkeypatch, subset, expected):
    _qplib_folder(tmp_path)
    fetched = []
    monkeypatch.setattr(qplib_module, "download_qplib_problem", lambda name, folder: fetched.append(name))

    _dataset("qplib", tmp_path, subset=subset).prepare_data()

    assert sorted(fetched) == sorted(expected)


@pytest.mark.parametrize(
    ("subset", "expected"),
    [
        (["ccb", "dcl"], ["8495", "8500", "8790", "8792", "8991"]),
        ("ccb,8495", ["8495", "8790", "8792", "8991"]),
        (["DCL", "QPLIB_9001"], ["8495", "8500", "9001"]),
    ],
)
def test_qplib_auto_prepare_expands_categories_in_a_list_subset(
    tmp_path: Path, monkeypatch, subset, expected
):
    # A list or comma-separated subset is forwarded by auto-prepare as
    # problem names; a category among them raised "QPLIB problem names must
    # be numeric IDs" although listing accepts the same subset.
    from solver_benchmarks.core.config import parse_run_config
    from solver_benchmarks.core.data_prepare import data_prepare_selection

    _qplib_folder(tmp_path)
    config = parse_run_config(
        {"run": {"dataset": "qplib", "dataset_options": {"subset": subset}},
         "solvers": [{"id": "scs", "solver": "scs"}]}
    )
    problem_names, all_problems = data_prepare_selection(config, config.datasets[0])
    assert problem_names is not None and not all_problems
    fetched = []
    monkeypatch.setattr(qplib_module, "download_qplib_problem", lambda name, folder: fetched.append(name))

    _dataset("qplib", tmp_path, subset=subset).prepare_data(problem_names)

    assert fetched == expected


@pytest.mark.parametrize(
    ("dataset_id", "module", "function", "subset", "expected"),
    [
        ("mpc_qpbenchmark", mpc_module, "download_mpc_qpbenchmark_problem", "LIPMWALK1", ["LIPMWALK1"]),
        ("libsvm_qp", libsvm_module, "download_libsvm_dataset", "a1a", ["a1a"]),
        ("cblib", cblib_module, "download_cblib_problem", "nql60", ["nql60"]),
        ("mittelmann_sdp", mittelmann_sdp_module, "download_mittelmann_sdp_problem", "theta1", ["theta1"]),
        ("tsplib_sdp", tsplib_module, "download_tsplib_instance", "berlin52", ["berlin52"]),
        ("dc_opf", dc_opf_module, "download_matpower_case", "case118", ["case118"]),
        ("dc_opf", dc_opf_module, "download_matpower_case", ["case118", "case300"], ["case118", "case300"]),
    ],
)
def test_prepare_downloads_a_single_named_subset(
    tmp_path: Path, monkeypatch, dataset_id, module, function, subset, expected
):
    fetched = []
    monkeypatch.setattr(module, function, lambda name, folder: fetched.append(name))
    if dataset_id == "dc_opf":
        labels = tmp_path / "labels.json"
        labels.write_text("{}")
        monkeypatch.setattr(dc_opf_module, "download_feasibility_labels", lambda folder: labels)

    _dataset(dataset_id, tmp_path, subset=subset).prepare_data()

    assert sorted(fetched) == sorted(expected)


# ---------------------------------------------------------------------------
# Download validation.
# ---------------------------------------------------------------------------

_QPLIB_BODY = "\n".join(
    [
        "TINY", "CCB", "minimize", "1 variables", "0 constraints",
        "1 quadratic objective", "1 1 2.0", "0.0", "0", "0.0", "1.0e30",
        "0.0", "0", "1.0", "0", "0.0", "0", "0.0", "0", "0.0", "0", "",
    ]
).encode()


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _fake_urlopen(monkeypatch, replies: dict[str, object]):
    calls: list[str] = []

    def fake(url, timeout=None):
        calls.append(url)
        scheme = url.split(":", 1)[0]
        reply = replies[scheme]
        if isinstance(reply, BaseException):
            raise reply
        return _Response(reply)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return calls


def test_qplib_download_does_not_fall_back_to_http_after_an_http_error(tmp_path: Path, monkeypatch):
    not_found = urllib.error.HTTPError("https://x", 404, "Not Found", {}, None)
    calls = _fake_urlopen(monkeypatch, {"https": not_found, "http": _QPLIB_BODY})

    with pytest.raises(urllib.error.HTTPError):
        qplib_module.download_qplib_problem("8790", tmp_path)

    assert [url.split(":", 1)[0] for url in calls] == ["https"]
    assert not (tmp_path / "QPLIB_8790.qplib").exists()


def test_qplib_download_falls_back_to_http_on_a_transport_error(tmp_path: Path, monkeypatch):
    calls = _fake_urlopen(
        monkeypatch, {"https": urllib.error.URLError("TLS handshake failed"), "http": _QPLIB_BODY}
    )

    path = qplib_module.download_qplib_problem("8790", tmp_path)

    assert [url.split(":", 1)[0] for url in calls] == ["https", "http"]
    assert path.read_bytes() == _QPLIB_BODY


@pytest.mark.parametrize("code, reason", [
    ("CML", "with integer variables;"),
    ("LIL", "with integer variables;"),
    ("CCQ", "with quadratic constraints;"),
    ("QCL", "with a nonconvex objective;"),
    ("QBC", "with a nonconvex objective and integer variables and quadratic constraints;"),
])
def test_qplib_problem_of_another_type_is_refused(tmp_path: Path, monkeypatch, code, reason):
    """The reader skipped the type and loaded integer variables as their
    relaxation and quadratic constraints as rows of A."""
    body = _QPLIB_BODY.replace(b"CCB", code.encode())
    _fake_urlopen(monkeypatch, {"https": body})
    with pytest.raises(RuntimeError, match=f"QPLIB problem 2456 is of type {code}, {reason}"):
        qplib_module.download_qplib_problem("2456", tmp_path)
    assert not (tmp_path / "QPLIB_2456.qplib").exists()

    # One that is on disk already is refused when it is loaded.
    (_folder(tmp_path, "qplib_data") / "QPLIB_2456.qplib").write_bytes(body)
    with pytest.raises(ValueError, match=f"QPLIB problem 2456 is of type {code}, {reason}"):
        _dataset("qplib", tmp_path).load_problem("2456")


def test_qplib_types_of_the_convex_list_are_read(tmp_path: Path):
    folder = _folder(tmp_path, "qplib_data")
    for code in (b"CCB", b"CCL", b"DCL", b"LCN", b"dcb  # comment"):
        (folder / "QPLIB_1.qplib").write_bytes(_QPLIB_BODY.replace(b"CCB", code))
        assert _dataset("qplib", tmp_path).load_problem("1").qp["n"] == 1
    (folder / "QPLIB_1.qplib").write_bytes(_QPLIB_BODY.replace(b"CCB", b"minimize"))
    with pytest.raises(ValueError, match="'minimize' is not a problem type"):
        _dataset("qplib", tmp_path).load_problem("1")


def test_qplib_download_rejects_a_body_that_is_not_qplib(tmp_path: Path, monkeypatch):
    _fake_urlopen(monkeypatch, {"https": b"<html><body>Service unavailable</body></html>"})

    with pytest.raises(RuntimeError, match="did not download as a readable QPLIB file"):
        qplib_module.download_qplib_problem("8790", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_dc_opf_downloads_are_checked_before_caching(tmp_path: Path, monkeypatch):
    _fake_urlopen(monkeypatch, {"https": b"<html><body>Service unavailable</body></html>"})

    with pytest.raises(RuntimeError, match="MATPOWER"):
        dc_opf_module.download_matpower_case("case9", tmp_path)
    with pytest.raises(RuntimeError, match="feasibility labels"):
        dc_opf_module.download_feasibility_labels(tmp_path)
    assert list(tmp_path.iterdir()) == []

    buffer = io.BytesIO()
    scipy.io.savemat(buffer, {"mpc": {"baseMVA": 100.0}})
    _fake_urlopen(monkeypatch, {"https": buffer.getvalue()})
    assert dc_opf_module.download_matpower_case("case9", tmp_path).exists()
    _fake_urlopen(monkeypatch, {"https": json.dumps({"case9": "feasible"}).encode()})
    assert dc_opf_module.download_feasibility_labels(tmp_path).exists()


def _qp(**overrides):
    qp = {
        "P": sp.csc_matrix(np.eye(2)),
        "q": np.ones(2),
        "r": 0.0,
        "A": sp.csc_matrix(np.ones((1, 2))),
        "l": np.zeros(1),
        "u": np.ones(1),
        "n": 2,
        "m": 1,
        "obj_type": "min",
    }
    return {**qp, **overrides}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"P": sp.csc_matrix(np.eye(3))}, r"P has shape \(3, 3\) but q has 2 entries"),
        ({"A": sp.csc_matrix(np.ones((1, 3)))}, r"A has shape \(1, 3\) but q has 2 entries"),
        ({"l": np.zeros(2)}, r"l has shape \(2,\) but A has 1 rows"),
        ({"u": np.ones((1, 1))}, r"u has shape \(1, 1\) but A has 1 rows"),
        ({"u": np.array([np.nan])}, "u has NaN entries"),
        ({"A": np.array([1.0, 1.0])}, r"A has shape \(2,\); it must be 2-D \(m x n\)"),
    ],
)
def test_qp_problem_data_checks_its_layout(overrides, message):
    from solver_benchmarks.core.problem import QP, ProblemData

    ProblemData("d", "ok", QP, _qp())
    with pytest.raises(ValueError, match=f"Problem 'bad': {message}"):
        ProblemData("d", "bad", QP, _qp(**overrides))


@pytest.mark.parametrize("subset", ["HS35.npz", ["HS35.npz"], "HS35.npz, QAFIRO"])
def test_cutest_auto_prepare_reads_names_like_the_subset(tmp_path: Path, subset):
    from solver_benchmarks.core.config import parse_run_config
    from solver_benchmarks.core.runner import _prepare_data

    folder = tmp_path / "problem_classes" / "cutest_qp_data"
    folder.mkdir(parents=True)
    for name in ("HS35", "QAFIRO"):
        np.savez(folder / f"{name}.npz", P=np.eye(1), q=np.ones(1))
    config = parse_run_config(
        {
            "run": {
                "dataset": "cutest_qp",
                "dataset_options": {"subset": subset, "data_root": str(tmp_path / "problem_classes")},
                "auto_prepare_data": True,
            },
            "solvers": [{"id": "s", "solver": "clarabel"}],
        }
    )
    dataset_config = config.datasets[0]
    dataset = get_dataset("cutest_qp")(repo_root=tmp_path, **dataset_config.dataset_options)

    _prepare_data(dataset, config, dataset_config)  # nothing is missing

    assert not (folder / "EXPORT_README.md").exists()
    with pytest.raises(RuntimeError, match="Missing: MISSING$|Missing: MISSING\\."):
        dataset.prepare_data(["HS35.npz", "MISSING.npz"])
