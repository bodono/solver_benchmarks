"""Downloading, shared by the dataset loaders.

An empty body or one cut short is never handed on as a file, an index that
names nothing is an error, and a problem that cannot be downloaded does not
keep the others from being prepared.
"""

from __future__ import annotations

import contextlib
import gzip
import http.client
import io
import re
import urllib.error
import urllib.request
import warnings
import zlib
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

_CHUNK_BYTES = 1 << 20


@contextlib.contextmanager
def _url_errors(url: str) -> Iterator[None]:
    """Make every failed request a ``URLError`` that has the address as its ``filename``."""
    try:
        yield
    except urllib.error.HTTPError as exc:
        # Nobody reads the error page; an open one holds its connection.
        if exc.fp is not None:
            exc.fp.close()
        raise
    except urllib.error.URLError as exc:
        raise urllib.error.URLError(exc.reason, url) from exc
    except (OSError, http.client.HTTPException) as exc:
        raise urllib.error.URLError(exc, url) from exc


def url_chunks(url: str, *, timeout: float) -> Iterator[bytes]:
    """The body of ``url`` in pieces.

    Every failure is a ``urllib.error.URLError`` with the address as its
    ``filename``: an HTTP error (``HTTPError``), no connection, a connection
    dropped on the way, an empty body, and a body shorter than its
    ``Content-Length``, which http.client does not report when the body is
    read in pieces. A server that sends neither a ``Content-Length`` nor
    chunks marks the end of the body by closing the connection; there only
    the format of the file can show a cut, so callers check that as well.
    """
    received = 0
    with _url_errors(url), urllib.request.urlopen(url, timeout=timeout) as response:
        headers = getattr(response, "headers", None)
        announced = headers.get("Content-Length") if headers is not None else None
        while chunk := response.read(_CHUNK_BYTES):
            received += len(chunk)
            yield chunk
    if announced is not None and announced.isdigit() and received < int(announced):
        raise urllib.error.URLError(
            f"the connection closed after {received} of {announced} bytes", url
        )
    if not received:
        raise urllib.error.URLError("the server sent an empty file", url)


def read_url(url: str, *, timeout: float) -> bytes:
    """The whole body of ``url``; fails as ``url_chunks`` does."""
    return b"".join(url_chunks(url, timeout=timeout))


def validate_gzip_payload(compressed: bytes) -> None:
    """Raise ``gzip.BadGzipFile`` unless ``compressed`` is a whole gzip stream with content.

    Decompresses the payload in 64 KiB chunks, so peak memory does not grow
    with the decompressed size, and gzip checks the CRC and the end-of-stream
    marker. Reading one byte checks only the header: a stream with its tail
    cut off passes, is cached, and fails at every later parse. gzip reads an
    empty payload as an empty file without an error, so that is checked here.
    """
    empty = True
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
            while stream.read(64 * 1024):
                empty = False
    except (EOFError, zlib.error) as exc:
        raise gzip.BadGzipFile(f"damaged gzip data: {exc}") from exc
    if empty:
        raise gzip.BadGzipFile("gzip data without content")


def index_names(names: Iterable[str], label: str, suffix: str) -> list[str]:
    """The names found in an index, sorted and once each; none at all is an error.

    A maintenance or "moved" page is an HTTP 200 as well; following it would
    prepare nothing and report success.
    """
    found = sorted(set(names))
    if not found:
        raise RuntimeError(f"The {label} problem index contained no {suffix} instances")
    return found


def linked_files(page: bytes, label: str, suffix: str) -> list[str]:
    """The files ending in ``suffix`` that an HTML index page links to."""
    html = page.decode("utf-8", "replace")
    files = index_names(re.findall(rf'href="([^"]+{re.escape(suffix)})"', html), label, suffix)
    if "<html" in html.lower() and "</html>" not in html.lower():
        warnings.warn(
            f"The {label} problem index does not end with </html>: it may have been cut short "
            f"after the {len(files)} instances found in it",
            stacklevel=3,
        )
    return files


def remote_size(url: str, label: str, name: str) -> int:
    """The size in bytes a HEAD request gives for a problem's file; RuntimeError if none."""
    request = urllib.request.Request(url, method="HEAD")
    try:
        with _url_errors(url), urllib.request.urlopen(request, timeout=30) as response:
            content_length = response.headers.get("Content-Length")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not fetch {label} size for {name!r}: {exc}") from exc
    if content_length is None:
        raise RuntimeError(f"{label} did not report a Content-Length for {name!r}")
    try:
        return int(content_length)
    except ValueError as exc:
        raise RuntimeError(
            f"{label} reported an invalid Content-Length for {name!r}: {content_length!r}"
        ) from exc


def remote_sizes(
    names: Iterable[str], size_of: Callable[[str], int]
) -> tuple[dict[str, int], list[RuntimeError]]:
    """``size_of`` each name, a few at a time, and the errors of the names without a size."""

    def attempt(name: str) -> int | RuntimeError:
        try:
            return size_of(name)
        except RuntimeError as exc:
            return exc

    names = list(names)
    sizes: dict[str, int] = {}
    failures: list[RuntimeError] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, answer in zip(names, pool.map(attempt, names), strict=True):
            if isinstance(answer, RuntimeError):
                failures.append(answer)
            else:
                sizes[name] = answer
    return sizes, failures


def prepare_each(
    names: Iterable[str],
    prepare_one: Callable[[str], object],
    failures: Iterable[RuntimeError] = (),
) -> None:
    """Call ``prepare_one`` with every name, then raise one error naming those that failed.

    A file that an index lists and the server does not have would otherwise
    keep every later problem from being prepared, on each new attempt too. A
    ``RuntimeError`` of ``prepare_one`` names its problem; the other download
    errors get the name and the address here. Any other error is one of this
    machine, such as a full disk, and is raised at once. ``failures`` are
    problems that had already failed.
    """
    names = list(names)
    failed = list(failures)
    total = len(names) + len(failed)
    for name in names:
        try:
            prepare_one(name)
        except RuntimeError as exc:
            failed.append(exc)
        except (urllib.error.URLError, gzip.BadGzipFile, ValueError) as exc:
            address = getattr(exc, "filename", None)
            error = RuntimeError(
                f"Could not download {name!r}{f' from {address}' if address else ''}: {exc}"
            )
            error.__cause__ = exc
            failed.append(error)
    if not failed:
        return
    if total == 1:
        raise failed[0]
    raise RuntimeError(
        f"{len(failed)} of {total} problems could not be prepared:\n"
        + "\n".join(f"  {error}" for error in failed)
    )


def warn_no_index(dataset_id: str) -> None:
    """Say that a request for all problems prepares the default subset only."""
    warnings.warn(
        f"The source of {dataset_id} has no index to follow: `--all` and `subset: all` prepare "
        "its default subset. Name any other problem to prepare it.",
        stacklevel=3,
    )
