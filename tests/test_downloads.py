"""What preparing data does with the answers a server can give: errors, empty and cut bodies.

No test here leaves this machine: a body cut on the way comes from a server on
the loopback interface, since only http.client knows how it reports one, and
the other answers from a replaced ``urlopen``.
"""

from __future__ import annotations

import errno
import gzip
import http.server
import io
import threading
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from solver_benchmarks.cli import main
from solver_benchmarks.datasets import (
    cblib,
    dc_opf,
    dimacs,
    download,
    get_dataset,
    libsvm_qp,
    mittelmann_sdp,
    mpc_qpbenchmark,
    mps,
    qplib,
    tsplib_sdp,
)

_CBF = gzip.compress(b"VER\n1\nOBJSENSE\nMIN\nVAR\n1 1\nL+ 1\nOBJACOORD\n1\n0 1.0\n")
_MPS = b"NAME TINY\nROWS\n N COST\nCOLUMNS\n    X COST 1\nRHS\nENDATA\n"


class _Server(http.server.ThreadingHTTPServer):
    """Answers each path with the next of its replies; the last one is repeated.

    A reply is ``(framing, body, sent)``: the framing announces the whole body
    (``length``), sends it as a chunk (``chunked``) or announces nothing
    (``close``), and only the first ``sent`` bytes of the body are sent.
    """

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.replies: dict[str, list[tuple[str, bytes, int]]] = {}
        self.requests: list[str] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server

    def do_GET(self):
        self.server.requests.append(self.path)
        replies = self.server.replies.get(self.path)
        if replies is None:
            self.send_error(404)
            return
        framing, body, sent = replies.pop(0) if len(replies) > 1 else replies[0]
        self.send_response(200)
        self.send_header("Connection", "close")
        if framing == "length":
            self.send_header("Content-Length", str(len(body)))
        elif framing == "chunked":
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        if framing == "chunked":
            self.wfile.write(b"%x\r\n" % len(body))
        self.wfile.write(body[:sent])
        if framing == "chunked" and sent == len(body):
            self.wfile.write(b"\r\n0\r\n\r\n")
        self.close_connection = True

    def log_message(self, format, *args):
        pass


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with _Server() as running:
        thread = threading.Thread(target=running.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        yield running
        running.shutdown()
        thread.join()


def _answer(monkeypatch, body: bytes) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: io.BytesIO(body))


def _prepare(*args: str):
    return CliRunner().invoke(main, ["data", "prepare", *args])


# --- reading one body --------------------------------------------------------------------


@pytest.mark.parametrize("framing", ["length", "chunked"])
def test_a_body_cut_on_the_way_is_a_download_error(server, framing):
    body = b"x" * 5000
    server.replies["/file"] = [(framing, body, 2000), (framing, body, 5000)]

    with pytest.raises(urllib.error.URLError) as failure:
        download.read_url(f"{server.url}/file", timeout=10)
    assert failure.value.filename == f"{server.url}/file"
    assert download.read_url(f"{server.url}/file", timeout=10) == body


def test_an_empty_body_is_a_download_error(server):
    server.replies["/file"] = [("length", b"", 0)]

    with pytest.raises(urllib.error.URLError, match="the server sent an empty file"):
        download.read_url(f"{server.url}/file", timeout=10)


@pytest.mark.parametrize(
    "payload",
    [b"", gzip.compress(b""), _CBF[:-4], _CBF[:10] + b"\x07" + b"\x00" * 20],
    ids=["no-bytes", "gzip-of-nothing", "cut", "damaged"],
)
def test_gzip_data_without_content_or_damaged_is_rejected(payload):
    with pytest.raises(gzip.BadGzipFile):
        download.validate_gzip_payload(payload)


# --- nothing empty or cut is cached ------------------------------------------------------


@pytest.mark.parametrize("body", [b"", gzip.compress(b"")], ids=["no-bytes", "gzip-of-nothing"])
@pytest.mark.parametrize("dataset_id", ["cblib", "dimacs", "miplib", "mittelmann_sdp"])
def test_an_empty_gzip_download_is_not_cached(monkeypatch, tmp_path: Path, dataset_id, body):
    """gzip reads no bytes as an empty file. Cached, that was a CBLIB problem
    of size zero, which Clarabel called optimal."""
    _answer(monkeypatch, body)

    result = _prepare(dataset_id, "--option", f"data_root={tmp_path}", "--problem", "toy")

    assert result.exit_code == 1
    assert f"Error: Preparing {dataset_id} failed: " in result.output and "toy" in result.output
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


@pytest.mark.parametrize(
    "content",
    [b"", gzip.compress(b""), gzip.compress(b"VER\n1\n\nOBJSENSE\nMIN\n")],
    ids=["no-bytes", "gzip-of-nothing", "header-only"],
)
def test_a_cbf_file_without_variables_is_not_a_problem(tmp_path: Path, content):
    folder = tmp_path / "cblib_data"
    folder.mkdir()
    (folder / "empty.cbf.gz").write_bytes(content)
    dataset = cblib.CBLIBDataset(data_root=tmp_path)

    with pytest.warns(UserWarning, match="Skipping unreadable CBLIB file empty.cbf.gz: .*no VAR"):
        assert dataset.list_problems() == []
    with pytest.raises(ValueError, match="no VAR section"):
        dataset.load_problem("empty")


def test_a_cut_gzip_without_an_announced_length_is_named(monkeypatch, tmp_path: Path, server):
    """gzip's EOFError made click print "Aborted!" and nothing else."""
    monkeypatch.setattr(cblib, "CBLIB_BASE_URL", server.url)
    server.replies["/toy.cbf.gz"] = [("close", _CBF, len(_CBF) - 4)]

    result = _prepare("cblib", "--option", f"data_root={tmp_path}", "--problem", "toy")

    assert result.exit_code == 1
    assert "Preparing cblib failed: Could not download 'toy'" in result.output
    assert "end-of-stream" in result.output and "Aborted" not in result.output
    assert list((tmp_path / "cblib_data").iterdir()) == []


def test_a_cut_npz_is_a_download_error(monkeypatch, tmp_path: Path):
    buffer = io.BytesIO()
    np.savez(buffer, P=np.eye(1), q=np.ones(1))
    _answer(monkeypatch, buffer.getvalue()[:-30])

    with pytest.raises(RuntimeError, match="'LIPMWALK0': response was not a valid .npz archive"):
        mpc_qpbenchmark.download_mpc_qpbenchmark_problem("LIPMWALK0", tmp_path)
    assert list(tmp_path.iterdir()) == []


# --- a dropped connection is retried like any other transport failure --------------------


def test_mittelmann_sdp_retries_a_dropped_connection(monkeypatch, tmp_path: Path, server):
    monkeypatch.setattr(mittelmann_sdp, "MITTELMANN_SDP_BASE_URL", server.url)
    body = gzip.compress(b"an SDP")
    server.replies["/trto3.dat-s.gz"] = [("length", body, 5), ("length", body, len(body))]

    path = mittelmann_sdp.download_mittelmann_sdp_problem("trto3", tmp_path)

    assert path.read_bytes() == body
    assert server.requests == ["/trto3.dat-s.gz"] * 2


@pytest.mark.parametrize("framing", ["length", "chunked"])
def test_mittelmann_retries_a_dropped_index_and_a_dropped_instance(
    monkeypatch, tmp_path: Path, server, framing
):
    """Read in pieces, a body that ends before its Content-Length looks whole:
    half the index was taken for all of it."""
    import bz2

    monkeypatch.setattr(mps, "MITTELMANN_BASE_URL", server.url)
    monkeypatch.setattr(mps, "MITTELMANN_DOWNLOAD_RETRY_DELAY", 0.0)
    index = b'<html><a href="one.mps.bz2">1</a> <a href="two.mps.bz2">2</a></html>'
    body = bz2.compress(_MPS)
    server.replies = {
        "/": [(framing, index, 40), (framing, index, len(index))],
        "/one.mps.bz2": [(framing, body, len(body))],
        "/two.mps.bz2": [(framing, body, 20), (framing, body, len(body))],
    }
    dataset = mps.MittelmannDataset(data_root=tmp_path)

    dataset.prepare_data(all_problems=True)

    assert [spec.name for spec in dataset.list_problems()] == ["one", "two"]
    assert server.requests == ["/", "/", "/one.mps.bz2", "/two.mps.bz2", "/two.mps.bz2"]


def test_miplib_uses_the_local_instances_when_the_index_is_dropped(
    monkeypatch, tmp_path: Path, server
):
    monkeypatch.setattr(mps, "MIPLIB_BENCHMARK_LIST_URL", f"{server.url}/list")
    server.replies["/list"] = [("length", b"local.mps.gz other.mps.gz", 12)]
    folder = tmp_path / "miplib_data"
    folder.mkdir()
    (folder / "local.mps").write_bytes(_MPS)

    with pytest.warns(UserWarning, match="using the 1 MIPLIB instances already in"):
        mps.MiplibDataset(data_root=tmp_path, max_size_mb=5).prepare_data()


# --- an index without names --------------------------------------------------------------


@pytest.mark.parametrize("dataset_id", ["cblib", "dimacs", "miplib", "mittelmann", "mpc_qpbenchmark"])
def test_an_index_without_instances_is_an_error(monkeypatch, tmp_path: Path, dataset_id):
    page = b"[]" if dataset_id == "mpc_qpbenchmark" else b"<html>We have moved</html>"
    _answer(monkeypatch, page)

    result = _prepare(dataset_id, "--option", f"data_root={tmp_path}", "--all")

    assert result.exit_code == 1
    assert "problem index contained no ." in result.output


def test_miplib_uses_the_local_instances_when_the_index_has_none(monkeypatch, tmp_path: Path):
    """The run then solved what was on disk without a word."""
    _answer(monkeypatch, b"<html>We have moved</html>")
    folder = tmp_path / "miplib_data"
    folder.mkdir()
    (folder / "local.mps").write_bytes(_MPS)

    with pytest.warns(UserWarning, match="contained no .mps.gz instances; using the 1 MIPLIB"):
        mps.MiplibDataset(data_root=tmp_path, max_size_mb=5).prepare_data()


def test_an_index_page_without_its_end_is_reported():
    """The end of a page sent without a length is where the connection closed."""
    whole = b'<HTML><a href="one.bz2">1</a> <a href="two.bz2">2</a></HTML>\n'
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert download.linked_files(whole, "Test", ".bz2") == ["one.bz2", "two.bz2"]
    with pytest.warns(UserWarning, match="cut short after the 1 instances"):
        assert download.linked_files(whole[:40], "Test", ".bz2") == ["one.bz2"]


@pytest.mark.parametrize("dataset_id", ["libsvm_qp", "mittelmann_sdp", "tsplib_sdp"])
def test_all_problems_of_a_source_without_an_index_says_what_it_prepares(
    monkeypatch, tmp_path: Path, dataset_id
):
    module, function = _DOWNLOADERS[dataset_id]
    fetched: list[str] = []
    monkeypatch.setattr(module, function, lambda name, folder: fetched.append(name))
    dataset = get_dataset(dataset_id)(data_root=tmp_path)

    with pytest.warns(UserWarning, match=f"{dataset_id} has no index .*default subset"):
        dataset.prepare_data(all_problems=True)
    assert len(fetched) == 6

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dataset.prepare_data()
        dataset.prepare_data(["named"], all_problems=True)
    assert fetched[-1] == "named"


# --- one problem that fails does not stop the others -------------------------------------

_DOWNLOADERS = {
    "cblib": (cblib, "download_cblib_problem"),
    "dc_opf": (dc_opf, "download_matpower_case"),
    "dimacs": (dimacs, "_download_dimacs_problem"),
    "libsvm_qp": (libsvm_qp, "download_libsvm_dataset"),
    "miplib": (mps, "_download_miplib_problem"),
    "mittelmann": (mps, "_download_mittelmann_problem"),
    "mittelmann_sdp": (mittelmann_sdp, "download_mittelmann_sdp_problem"),
    "mpc_qpbenchmark": (mpc_qpbenchmark, "download_mpc_qpbenchmark_problem"),
    "qplib": (qplib, "download_qplib_problem"),
    "tsplib_sdp": (tsplib_sdp, "download_tsplib_instance"),
}


@pytest.mark.parametrize("dataset_id", sorted(_DOWNLOADERS))
def test_a_problem_that_fails_does_not_stop_the_others(monkeypatch, tmp_path: Path, dataset_id):
    module, function = _DOWNLOADERS[dataset_id]
    asked: list[str] = []

    def fetch(name, folder):
        asked.append(name)
        if name == "2":
            raise urllib.error.HTTPError("https://host/2", 404, "Not Found", None, None)

    monkeypatch.setattr(module, function, fetch)
    labels = tmp_path / "labels.json"
    labels.write_text("{}")
    monkeypatch.setattr(dc_opf, "download_feasibility_labels", lambda folder: labels)

    with pytest.raises(RuntimeError) as failure:
        get_dataset(dataset_id)(data_root=tmp_path).prepare_data(["1", "2", "3"])

    assert asked == ["1", "2", "3"]
    assert str(failure.value) == (
        "1 of 3 problems could not be prepared:\n"
        "  Could not download '2' from https://host/2: HTTP Error 404: Not Found"
    )


def test_following_an_index_continues_past_a_missing_file(monkeypatch, tmp_path: Path, server):
    monkeypatch.setattr(cblib, "CBLIB_BASE_URL", server.url)
    index = b"".join(b'<a href="%s.cbf.gz">x</a>' % name for name in (b"a", b"b", b"c"))
    server.replies = {
        "/": [("length", index, len(index))],
        "/a.cbf.gz": [("length", _CBF, len(_CBF))],
        "/c.cbf.gz": [("length", _CBF, len(_CBF))],
    }

    result = _prepare("cblib", "--option", f"data_root={tmp_path}", "--all")

    assert result.exit_code == 1
    assert f"Could not download 'b' from {server.url}/b.cbf.gz: HTTP Error 404" in result.output
    dataset = cblib.CBLIBDataset(data_root=tmp_path)
    assert [spec.name for spec in dataset.list_problems()] == ["a", "c"]


@pytest.mark.parametrize(
    ("dataset_id", "module", "index", "size_of"),
    [
        ("cblib", cblib, "cblib_remote_problem_names", "cblib_remote_size_bytes"),
        ("miplib", mps, "_miplib_remote_problem_names", "_miplib_remote_size_bytes"),
    ],
    ids=["cblib", "miplib"],
)
def test_a_problem_without_a_size_does_not_stop_the_others(
    monkeypatch, tmp_path: Path, dataset_id, module, index, size_of
):
    def size(name):
        if name == "b":
            raise RuntimeError("Could not fetch the size for 'b'")
        return {"a": 1_000_000, "c": 9_000_000, "d": 2_000_000}[name]

    fetched: list[str] = []
    monkeypatch.setattr(module, index, lambda: ["a", "b", "c", "d"])
    monkeypatch.setattr(module, size_of, size)
    _, function = _DOWNLOADERS[dataset_id]
    monkeypatch.setattr(module, function, lambda name, folder: fetched.append(name))

    with pytest.raises(RuntimeError, match="1 of 3 problems could not .*\n  .*size for 'b'"):
        get_dataset(dataset_id)(data_root=tmp_path, max_size_mb=5).prepare_data(all_problems=True)
    assert fetched == ["a", "d"]


@pytest.mark.parametrize("dataset_id", ["cblib", "dimacs", "miplib"])
def test_a_full_disk_stops_the_preparation(monkeypatch, tmp_path: Path, dataset_id):
    """It is no fault of the problem, and every later one would meet it too."""
    requested: list[str] = []

    def urlopen(url, timeout=None):
        requested.append(url)
        return io.BytesIO(_CBF)

    def full(path, data):
        raise OSError(errno.ENOSPC, "No space left on device")

    module, _ = _DOWNLOADERS[dataset_id]
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(module, "atomic_write_bytes", full)

    with pytest.raises(OSError, match="No space left") as failure:
        get_dataset(dataset_id)(data_root=tmp_path).prepare_data(["one", "two"])
    assert failure.value.errno == errno.ENOSPC
    assert len(requested) == 1


def test_a_disk_that_fills_while_a_body_arrives_is_not_retried(monkeypatch):
    requested: list[str] = []

    def urlopen(url, timeout=None):
        requested.append(url)
        return io.BytesIO(_MPS)

    class Full(io.BytesIO):
        def write(self, data):
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(mps.time, "sleep", lambda seconds: None)

    with pytest.raises(OSError, match="No space left"):
        mps._download_mittelmann_url_to_stream("https://host/one", Full())
    assert len(requested) == 1
