"""Hypothesis property tests for Wave B1-3 (#4094, #4095, #4096).

Kept in a separate sibling module so bare-Python unit modules stay
Hypothesis-free. Uses tests.hypothesis_profile for bounded deterministic CI.
"""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

from hypothesis import example, given, strategies as st

import audiobookshelf_delivery as delivery
import calibre_opds as opds
from tests import hypothesis_profile

EPUB_BYTES = b"PK\x03\x04" + b"synthetic-epub-property" * 16
_DISALLOWED_MIMES = (
    "text/html",
    "text/plain",
    "application/pdf",
    "application/json",
    "image/png",
    "audio/mpeg",
    "application/xml",
)
_ALLOWED_MIMES = (
    opds.EPUB_MIME,
    "application/octet-stream",
    "application/zip",
)


def _apply_case_mask(word, mask):
    return "".join(ch.upper() if bit else ch.lower() for ch, bit in zip(word, mask, strict=True))


_CONTENT_TYPE_KEY = st.lists(st.booleans(), min_size=len("content-type"), max_size=len("content-type")).map(
    lambda mask: _apply_case_mask("content-type", mask)
)
_LOCATION_KEY = st.lists(st.booleans(), min_size=len("location"), max_size=len("location")).map(
    lambda mask: _apply_case_mask("location", mask)
)
_MIME_PARAM = st.sampled_from(["", "; charset=utf-8", "; charset=binary", "; name=book.epub"])


class _PropResponse:
    def __init__(self, status_code=200, headers=None, chunks=EPUB_BYTES, url="http://127.0.0.1/book.epub"):
        self.status_code = status_code
        self.headers = headers
        self.url = url
        self._chunks = [chunks]
        self.closed = False
        self.read_count = 0

    def iter_content(self, chunk_size):
        for chunk in self._chunks:
            self.read_count += 1
            yield chunk

    def close(self):
        self.closed = True


class _PropTransport:
    def __init__(self, responses):
        self._responses = list(responses)

    def get(self, url, headers, timeout):
        return self._responses.pop(0)


def _valid_ledger_row(entry_id="prop-1", status="in_flight", **overrides):
    row = {
        "id": entry_id,
        "status": status,
        "created_at": 1.0,
        "book_token": "a" * 64,
        "sha256": "b" * 64,
        "library_id": "lib_1",
        "folder_id": "fol_1",
        "output_bytes": 512,
    }
    row.update(overrides)
    return row


def _clear_recovered(*dirs):
    if hasattr(delivery, "_recovered_dirs"):
        with delivery._ledger_lock:
            for d in dirs:
                key = (
                    delivery._normalize_data_dir(d)
                    if hasattr(delivery, "_normalize_data_dir")
                    else os.path.normcase(os.path.realpath(os.fspath(d)))
                )
                delivery._recovered_dirs.discard(key)
    elif hasattr(delivery, "_recovered"):
        delivery._recovered = False


class B13PropertyTests(unittest.TestCase):
    def test_property_module_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(found), 4)
        for name, configured in found.items():
            self.assertEqual(configured, hypothesis_profile.ACTIVE_SETTINGS, name)

    @given(
        header_key=_CONTENT_TYPE_KEY,
        bad_mime=st.sampled_from(_DISALLOWED_MIMES),
        upper_val=st.booleans(),
        param=_MIME_PARAM,
    )
    @example(header_key="content-type", bad_mime="text/html", upper_val=False, param="")
    def test_any_content_type_casing_rejects_disallowed_mime(self, header_key, bad_mime, upper_val, param):
        mime_header = (bad_mime.upper() if upper_val else bad_mime) + param
        fake = _PropResponse(headers={header_key: mime_header}, chunks=EPUB_BYTES)
        entry = opds.OpdsEntry(
            stable_id="urn:prop:bad",
            title="Synthetic",
            acquisition=opds.OpdsLink(
                href="http://127.0.0.1/book.epub",
                rel="http://opds-spec.org/acquisition",
                type=opds.EPUB_MIME,
            ),
        )
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(opds.ProtectedOrUnsupportedError):
                opds.capture_epub(
                    entry,
                    td,
                    transport=_PropTransport([fake]),
                    limit=opds.Limits(timeout_seconds=5),
                )
            self.assertEqual(list(Path(td).iterdir()), [])
            self.assertTrue(fake.closed)
            self.assertEqual(fake.read_count, 0)

    @given(
        header_key=_CONTENT_TYPE_KEY,
        allowed_mime=st.sampled_from(_ALLOWED_MIMES),
        upper_val=st.booleans(),
        param=_MIME_PARAM,
    )
    @example(header_key="content-type", allowed_mime="application/octet-stream", upper_val=False, param="")
    def test_any_content_type_casing_accepts_and_normalizes_allowed_mime(
        self, header_key, allowed_mime, upper_val, param
    ):
        mime_header = (allowed_mime.upper() if upper_val else allowed_mime) + param
        fake = _PropResponse(headers={header_key: mime_header}, chunks=EPUB_BYTES)
        entry = opds.OpdsEntry(
            stable_id="urn:prop:ok",
            title="Synthetic",
            acquisition=opds.OpdsLink(
                href="http://127.0.0.1/book.epub",
                rel="http://opds-spec.org/acquisition",
                type=opds.EPUB_MIME,
            ),
        )
        with tempfile.TemporaryDirectory() as td:
            captured = opds.capture_epub(
                entry,
                td,
                transport=_PropTransport([fake]),
                limit=opds.Limits(timeout_seconds=5),
            )
            try:
                self.assertEqual(captured.mime_type, allowed_mime)
                self.assertTrue(fake.closed)
            finally:
                opds.discard_capture(captured)

    @given(header_key=_LOCATION_KEY)
    @example(header_key="LOCATION")
    def test_any_location_casing_follows_same_origin_redirect(self, header_key):
        redir = _PropResponse(
            status_code=302,
            headers={header_key: "/opds/next"},
            chunks=b"",
            url="http://127.0.0.1/opds/start",
        )
        final = _PropResponse(
            status_code=200,
            headers={"content-type": "application/atom+xml"},
            chunks=b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><title>OK</title></feed>',
            url="http://127.0.0.1/opds/next",
        )
        feed = opds.fetch_feed(
            "http://127.0.0.1/opds/start",
            transport=_PropTransport([redir, final]),
            limit=opds.Limits(timeout_seconds=5),
        )
        self.assertEqual(feed.feed_url, "http://127.0.0.1/opds/next")
        self.assertTrue(redir.closed)
        self.assertTrue(final.closed)

    @given(
        bad_created_at=st.one_of(
            st.none(),
            st.booleans(),
            st.text(max_size=12),
            st.lists(st.integers(), max_size=3),
            st.dictionaries(st.text(max_size=4), st.integers(), max_size=2),
            st.sampled_from([float("nan"), float("inf"), float("-inf"), 10 ** 400]),
        ),
        status=st.sampled_from(["in_flight", "unknown", "sent", "failed"]),
    )
    @example(bad_created_at=None, status="in_flight")
    def test_malformed_created_at_is_rejected_and_never_crashes_get_ledger(self, bad_created_at, status):
        corrupt = _valid_ledger_row("corrupt", status=status, created_at=bad_created_at)
        self.assertIsNone(delivery._validate_ledger_entry(corrupt))
        # Also verify finite non-JSON-safe floats don't trip when written via json.dumps
        if not (isinstance(bad_created_at, float) and not math.isfinite(bad_created_at)):
            with tempfile.TemporaryDirectory() as td:
                _clear_recovered(td)
                try:
                    good = _valid_ledger_row("good", status="in_flight", created_at=1.0)
                    Path(delivery._ledger_path(td)).write_text(
                        json.dumps([corrupt, good]),
                        encoding="utf-8",
                    )
                    rows = delivery.get_ledger(td)
                    self.assertEqual([r["id"] for r in rows], ["good"])
                    self.assertEqual(rows[0]["status"], "unknown")
                finally:
                    _clear_recovered(td)

    @given(
        dir_count=st.integers(min_value=2, max_value=5),
        use_pathlib=st.booleans(),
    )
    @example(dir_count=2, use_pathlib=False)
    def test_distinct_data_dirs_all_recover_independently(self, dir_count, use_pathlib):
        with tempfile.TemporaryDirectory() as root:
            dirs = [Path(root) / f"dir_{i}" for i in range(dir_count)]
            for idx, d in enumerate(dirs):
                d.mkdir()
                Path(delivery._ledger_path(d)).write_text(
                    json.dumps([_valid_ledger_row(f"stale-{idx}", status="in_flight", created_at=1.0)]),
                    encoding="utf-8",
                )
            _clear_recovered(*dirs)
            try:
                for idx, d in enumerate(dirs):
                    arg = d if use_pathlib else str(d)
                    rows = delivery.get_ledger(arg)
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0]["id"], f"stale-{idx}")
                    self.assertEqual(rows[0]["status"], "unknown")
            finally:
                _clear_recovered(*dirs)


if __name__ == "__main__":
    unittest.main()
