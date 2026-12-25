"""Fail-first unit tests for #4094: case-insensitive HTTP headers in calibre_opds.

Pure stdlib + app modules only (zero top-level hypothesis imports; bare-Python CI safe).
"""
import socket
import struct
import tempfile
import threading
import unittest
from pathlib import Path

import requests.structures

import calibre_opds as opds

EPUB_BYTES = b"PK\x03\x04" + b"synthetic-epub-payload" * 32
ATOM = (
    'xmlns="http://www.w3.org/2005/Atom" '
    'xmlns:opds="http://opds-spec.org/2010/catalog"'
)


def _feed_xml(title):
    return f"<?xml version='1.0'?><feed {ATOM}><title>{title}</title></feed>".encode()


class _FakeResponse:
    def __init__(self, status_code=200, headers=None, chunks=EPUB_BYTES, url="http://127.0.0.1/book.epub"):
        self.status_code = status_code
        self.headers = headers
        self.url = url
        self._chunks = list(chunks) if isinstance(chunks, (list, tuple)) else [chunks]
        self.closed = False
        self.read_count = 0

    def iter_content(self, chunk_size):
        for chunk in self._chunks:
            self.read_count += 1
            yield chunk

    def close(self):
        self.closed = True


class _GetOnlyHeaders:
    """Minimal header mapping exposing only .get() (no .items())."""

    def __init__(self, mapping):
        self._mapping = dict(mapping)

    def get(self, key, default=None):
        return self._mapping.get(key, default)


class _ItemsHeaders:
    """Minimal header container yielding raw (key, value) pairs from .items()."""

    def __init__(self, pairs):
        self._pairs = list(pairs)

    def items(self):
        return list(self._pairs)


class _SequenceTransport:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def get(self, url, headers, timeout):
        self.calls.append((url, dict(headers), timeout))
        return self._responses.pop(0)


class _RawWireServer:
    """Tiny local raw-socket HTTP/1.1 server sending exact header lines."""

    _REASONS = {200: "OK", 302: "Found", 404: "Not Found"}

    def __init__(self):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(64)
        self.port = self.listener.getsockname()[1]
        self.routes = {}  # path -> (status, list[(name, value)], body_bytes)
        self.seen_paths = []
        self.errors = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._handlers = set()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    @property
    def origin(self):
        return f"http://127.0.0.1:{self.port}"

    def route(self, path, body, status=200, header_pairs=()):
        self.routes[path] = (status, list(header_pairs), body)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        try:
            self.listener.close()
        except OSError:
            pass
        self._thread.join(timeout=5)
        with self._lock:
            handlers = list(self._handlers)
        for handler in handlers:
            handler.join(timeout=5)
        if self.errors:
            raise AssertionError(f"_RawWireServer errors: {self.errors}")

    def _serve(self):
        self.listener.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            t = threading.Thread(target=self._handle, args=(conn,), daemon=True)
            with self._lock:
                self._handlers.add(t)
            t.start()

    def _handle(self, conn):
        try:
            conn.settimeout(5.0)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 1))
            buf = bytearray()
            while b"\r\n\r\n" not in buf and len(buf) < 65536:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
            if not buf:
                return
            first_line = bytes(buf).split(b"\r\n", 1)[0].decode("latin-1", "replace")
            parts = first_line.split(" ")
            path = parts[1] if len(parts) >= 2 else "/"
            with self._lock:
                self.seen_paths.append(path)
                entry = self.routes.get(path)
            if entry is None:
                status, pairs, body = 404, [("Content-Type", "text/plain")], b"not found"
            else:
                status, pairs, body = entry
            reason = self._REASONS.get(status, "OK")
            lines = [f"HTTP/1.1 {status} {reason}"]
            for name, value in pairs:
                lines.append(f"{name}: {value}")
            lines.append(f"Content-Length: {len(body)}")
            lines.append("Connection: close")
            wire = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body
            conn.sendall(wire)
            try:
                conn.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        except OSError as exc:
            if not self._stop.is_set():
                with self._lock:
                    self.errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            try:
                conn.close()
            except OSError:
                pass


class CalibreOpdsMimeCaseTests(unittest.TestCase):
    def _entry(self, url="http://127.0.0.1/book.epub"):
        return opds.OpdsEntry(
            stable_id="urn:synthetic:mime-case",
            title="Synthetic Book",
            acquisition=opds.OpdsLink(
                href=url,
                rel="http://opds-spec.org/acquisition",
                type=opds.EPUB_MIME,
            ),
        )

    def test_lowercase_and_mixed_case_disallowed_content_type_rejected(self):
        # Exact #4094 repro plus uppercase/mixed-case/parameterized variants.
        bad_headers_list = [
            {"content-type": "text/html"},
            {"CONTENT-TYPE": "text/html; charset=utf-8"},
            {"CoNtEnT-tYpE": "TEXT/PLAIN"},
            {"content-type": "application/pdf"},
            {"content-type": "; charset=utf-8"},
            {"content-type": "   "},
            {"Content-Type": "application/epub+zip", "content-type": "text/html"},
            {"content-type": "text/html", "Content-Type": "application/epub+zip"},
            {"Content-Type": "", "content-type": "text/html"},
            {"Content-Type": b"text/html"},
            {"content-type": b"text/html"},
            {"Content-Type": 123},
            {"Content-Type": ["text/html"]},
            {"content-type": ["text/html"]},
            {"Content-Type": {"mime": "text/html"}},
            {"Content-Type": "application/epub+zip", "content-type": b"text/html"},
            {b"content-type": "text/html"},
            {b"Content-Type": b"text/html"},
            _ItemsHeaders([(bytearray(b"content-type"), "text/html")]),
            requests.structures.CaseInsensitiveDict({"content-type": "text/html"}),
            _GetOnlyHeaders({"content-type": "text/html"}),
            _GetOnlyHeaders({"CONTENT-TYPE": "text/html"}),
            _GetOnlyHeaders({b"content-type": "text/html"}),
            _GetOnlyHeaders({"Content-Type": b"text/html"}),
        ]
        for headers in bad_headers_list:
            with self.subTest(headers=headers):
                fake = _FakeResponse(headers=headers, chunks=EPUB_BYTES)
                transport = _SequenceTransport([fake])
                with tempfile.TemporaryDirectory() as td:
                    keep = Path(td) / "keep.txt"
                    keep.write_bytes(b"unrelated")
                    with self.assertRaises(opds.ProtectedOrUnsupportedError):
                        opds.capture_epub(
                            self._entry(),
                            td,
                            transport=transport,
                            limit=opds.Limits(timeout_seconds=5),
                        )
                    self.assertEqual([p.name for p in Path(td).iterdir()], ["keep.txt"])
                    self.assertTrue(fake.closed)
                    self.assertEqual(fake.read_count, 0)

    def test_allowed_mime_variants_preserve_normalized_mime_type(self):
        cases = [
            ({"content-type": "application/epub+zip"}, "application/epub+zip"),
            ({"content-type": " application/epub+zip ; charset=utf-8"}, "application/epub+zip"),
            ({"CONTENT-TYPE": "APPLICATION/EPUB+ZIP; charset=binary"}, "application/epub+zip"),
            ({"content-type": "application/octet-stream"}, "application/octet-stream"),
            ({"CoNtEnT-tYpE": "application/zip; name=book.epub"}, "application/zip"),
            (requests.structures.CaseInsensitiveDict({"content-type": "application/octet-stream"}), "application/octet-stream"),
            (_GetOnlyHeaders({"content-type": "application/zip"}), "application/zip"),
            ({}, opds.EPUB_MIME),
            (None, opds.EPUB_MIME),
            ({"content-type": ""}, opds.EPUB_MIME),
            ({"Content-Type": None}, opds.EPUB_MIME),
        ]
        for headers, expected_mime in cases:
            with self.subTest(headers=headers):
                fake = _FakeResponse(headers=headers, chunks=EPUB_BYTES)
                transport = _SequenceTransport([fake])
                with tempfile.TemporaryDirectory() as td:
                    captured = opds.capture_epub(
                        self._entry(),
                        td,
                        transport=transport,
                        limit=opds.Limits(timeout_seconds=5),
                    )
                    try:
                        self.assertEqual(captured.mime_type, expected_mime)
                        self.assertEqual(Path(captured.path).read_bytes(), EPUB_BYTES)
                        self.assertTrue(fake.closed)
                    finally:
                        opds.discard_capture(captured)

    def test_non_ascii_lookalike_header_key_does_not_match_ascii_name(self):
        # Kelvin sign U+212A lowercases to ASCII 'k'; ASCII-only lookup must ignore it.
        fake_kelvin = _FakeResponse(headers={"X-\u212aey": "lookalike"}, chunks=EPUB_BYTES)
        self.assertEqual(opds._get_header_values(fake_kelvin, "X-Key"), [])
        self.assertEqual(opds._get_header_values(_FakeResponse(headers={"X-Key": b"raw"}), "X-Key"), [])
        self.assertEqual(opds._get_header_values(_FakeResponse(headers=_GetOnlyHeaders({"X-Key": b"raw"})), "X-Key"), [])
        raw_stub = type("_Raw", (), {"status": 200, "getheaders": lambda self: [("X-Key", b"raw"), ("x-key", "   "), ("X-KEY", "ok")]})()
        http_resp = opds._HttpResponse(raw_stub, "http://127.0.0.1/")
        self.assertEqual(opds._get_header_values(http_resp, "X-Key"), ["   ", "ok"])
        self.assertEqual(opds._get_header(http_resp, "X-Key"), "ok")
        self.assertEqual(opds._get_header(_FakeResponse(headers={"Location": "   ", "location": "/opds/final"}), "Location"), "/opds/final")
        fake = _FakeResponse(headers={"Content-Typ\u0130": "text/html"}, chunks=EPUB_BYTES)
        transport = _SequenceTransport([fake])
        with tempfile.TemporaryDirectory() as td:
            captured = opds.capture_epub(
                self._entry(),
                td,
                transport=transport,
                limit=opds.Limits(timeout_seconds=5),
            )
            try:
                self.assertEqual(captured.mime_type, opds.EPUB_MIME)
            finally:
                opds.discard_capture(captured)

    def test_redirect_location_lookup_is_case_insensitive(self):
        for header_name in ("Location", "location", "LOCATION", "LoCaTiOn"):
            with self.subTest(header_name=header_name):
                redir = _FakeResponse(
                    status_code=302,
                    headers={header_name: "/opds/final"},
                    chunks=b"",
                    url="http://127.0.0.1/opds/start",
                )
                final = _FakeResponse(
                    status_code=200,
                    headers={"content-type": "application/atom+xml"},
                    chunks=_feed_xml("Final"),
                    url="http://127.0.0.1/opds/final",
                )
                transport = _SequenceTransport([redir, final])
                feed = opds.fetch_feed(
                    "http://127.0.0.1/opds/start",
                    transport=transport,
                    limit=opds.Limits(timeout_seconds=5),
                )
                self.assertEqual(feed.title, "Final")
                self.assertEqual(feed.feed_url, "http://127.0.0.1/opds/final")
                self.assertTrue(redir.closed)
                self.assertTrue(final.closed)

    def test_redirect_blank_location_raises_broken_link(self):
        for headers in ({"LOCATION": ""}, {"location": "   "}, {}):
            with self.subTest(headers=headers):
                redir = _FakeResponse(status_code=302, headers=headers, chunks=b"", url="http://127.0.0.1/opds/start")
                transport = _SequenceTransport([redir])
                with self.assertRaises(opds.BrokenLinkError):
                    opds.fetch_feed(
                        "http://127.0.0.1/opds/start",
                        transport=transport,
                        limit=opds.Limits(timeout_seconds=5),
                    )
                self.assertTrue(redir.closed)

    def test_real_wire_lowercase_and_duplicate_content_type_rejected(self):
        server = _RawWireServer().start()
        try:
            server.route(
                "/book-lower.epub",
                EPUB_BYTES,
                header_pairs=[("content-type", "text/html")],
            )
            server.route(
                "/book-upper.epub",
                EPUB_BYTES,
                header_pairs=[("CONTENT-TYPE", "text/html; charset=utf-8")],
            )
            server.route(
                "/book-dup-same-case.epub",
                EPUB_BYTES,
                header_pairs=[
                    ("Content-Type", "text/html"),
                    ("Content-Type", "application/epub+zip"),
                ],
            )
            server.route(
                "/book-dup-diff-case.epub",
                EPUB_BYTES,
                header_pairs=[
                    ("Content-Type", "application/epub+zip"),
                    ("content-type", "text/html"),
                ],
            )
            server.route(
                "/book-ok-lower.epub",
                EPUB_BYTES,
                header_pairs=[("content-type", "application/octet-stream")],
            )
            server.route(
                "/redir-upper",
                b"",
                status=302,
                header_pairs=[("LOCATION", "/book-ok-lower.epub")],
            )

            for bad_path in (
                "/book-lower.epub",
                "/book-upper.epub",
                "/book-dup-same-case.epub",
                "/book-dup-diff-case.epub",
            ):
                with self.subTest(bad_path=bad_path), tempfile.TemporaryDirectory() as td:
                    with self.assertRaises(opds.ProtectedOrUnsupportedError):
                        opds.capture_epub(
                            self._entry(f"{server.origin}{bad_path}"),
                            td,
                            root_url=server.origin,
                            limit=opds.Limits(timeout_seconds=5),
                        )
                    self.assertEqual(list(Path(td).iterdir()), [])

            with tempfile.TemporaryDirectory() as td:
                captured = opds.capture_epub(
                    self._entry(f"{server.origin}/redir-upper"),
                    td,
                    root_url=server.origin,
                    limit=opds.Limits(timeout_seconds=5),
                )
                try:
                    self.assertEqual(captured.mime_type, "application/octet-stream")
                    self.assertEqual(captured.final_url, f"{server.origin}/book-ok-lower.epub")
                    self.assertEqual(Path(captured.path).read_bytes(), EPUB_BYTES)
                finally:
                    opds.discard_capture(captured)
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
