"""Phase 5 — sanitized diagnostics redaction and bounding tests.

Exercises diagnostics.py directly (pure module, no server) across the secret
forms the plan calls out: API keys, bearer/basic auth, URL credentials, nested
secrets, home paths, oversized values, malformed records, and Unicode.
"""

import errno
import json
import unittest

from hypothesis import example, given, strategies as st

import diagnostics
from review_startup import get_path_free_text, get_path_free_traceback, get_safe_error
import tests.hypothesis_profile  # noqa: F401


class RedactionTests(unittest.TestCase):
    def test_sensitive_keys_are_fully_redacted_at_any_depth(self):
        obj = {
            "api_key": "sk-secret",
            "llm": {"API_KEY": "abc", "model_name": "gemma", "base_url": "http://x"},
            "headers": {"Authorization": "Bearer xyz", "X-Auth-Token": "t"},
            "client_secret": "cs", "session_cookie": "c", "passphrase": "p",
            "list": [{"password": "pw"}, {"safe": "ok"}],
        }
        out = diagnostics.redact(obj)
        self.assertEqual(diagnostics.REDACTED, out["api_key"])
        self.assertEqual(diagnostics.REDACTED, out["llm"]["API_KEY"])
        self.assertEqual("gemma", out["llm"]["model_name"])  # non-sensitive kept
        self.assertEqual(diagnostics.REDACTED, out["headers"]["Authorization"])
        self.assertEqual(diagnostics.REDACTED, out["headers"]["X-Auth-Token"])
        self.assertEqual(diagnostics.REDACTED, out["client_secret"])
        self.assertEqual(diagnostics.REDACTED, out["session_cookie"])
        self.assertEqual(diagnostics.REDACTED, out["passphrase"])
        self.assertEqual(diagnostics.REDACTED, out["list"][0]["password"])
        self.assertEqual("ok", out["list"][1]["safe"])

    def test_url_credentials_in_values_are_stripped(self):
        out = diagnostics.redact({"endpoint": "https://user:hunter2@example.com/v1"})
        self.assertNotIn("hunter2", out["endpoint"])
        self.assertIn("[REDACTED]@example.com", out["endpoint"])

    def test_inline_credentials_in_free_text_are_scrubbed(self):
        line = "connecting with token=abc123 and password: p@ss to server"
        out = diagnostics.redact_text(line)
        self.assertNotIn("abc123", out)
        self.assertNotIn("p@ss", out)
        self.assertIn("[REDACTED]", out)

    def test_bare_secret_tokens_are_scrubbed_by_shape(self):
        # A credential stored as a plain value under an innocent key must still be
        # scrubbed by its recognizable format.
        secrets = {
            "note": "key is sk-abcdEFGH1234ijklMNOP5678zzzz",
            "detail": "pushed with ghp_16CharsMinimumAbc123456789",
            "jwt": "eyJhbGciOi.eyJzdWIiOiJ4.SflKxwRJSMeKKF2QT4",
            "slack": "hook xoxb-1234567890-abcdefghij",
        }
        out = diagnostics.redact(secrets)
        for value in out.values():
            self.assertIn("[REDACTED]", value)
        self.assertNotIn("sk-abcdEFGH", out["note"])
        self.assertNotIn("ghp_16Chars", out["detail"])
        self.assertNotIn("eyJzdWIiOiJ4", out["jwt"])

    def test_bearer_token_is_scrubbed_without_leaking_the_tail(self):
        # Regression: the inline key=value rule used to eat only "Bearer" and
        # leave the real token exposed after it.
        token = "aVeryLongOpaqueBearerToken1234567890"
        out = diagnostics.redact_text(f"Authorization: Bearer {token}")
        self.assertNotIn(token, out)

    def test_surfaced_hashes_and_revisions_are_not_mistaken_for_secrets(self):
        # The bundle deliberately surfaces git revisions and sha256 evidence
        # hashes (pure hex); the token heuristic must never clobber them.
        git_sha = "5f5cdc6a1b2c3d4e5f60718293a4b5c6d7e8f901"          # 40 hex
        sha256 = "341cc1ffb7b3e1d623c36460dbf87afa2f4f26f946d7c9427e3176de6891aab6"  # 64 hex
        for value in (git_sha, sha256, "dfa059c1", "just some ordinary prose here"):
            self.assertEqual(value, diagnostics.redact_text(value))

    def test_home_paths_are_collapsed(self):
        out = diagnostics.redact_text("/home/alice/models/adapter and /Users/bob/x",
                                      home_dir="/home/alice")
        self.assertNotIn("alice", out)
        self.assertNotIn("bob", out)
        self.assertNotIn("/home/", out)
        self.assertNotIn("/Users/", out)

    def test_long_strings_are_truncated_with_marker(self):
        out = diagnostics.redact_text("x" * (diagnostics.MAX_STRING_CHARS + 500))
        self.assertTrue(out.endswith(diagnostics.STRING_TRUNCATION_MARKER))
        self.assertLessEqual(len(out),
                             diagnostics.MAX_STRING_CHARS + len(diagnostics.STRING_TRUNCATION_MARKER))

    def test_long_lists_are_capped_with_marker(self):
        out = diagnostics.redact(list(range(diagnostics.MAX_LIST_ITEMS + 20)))
        self.assertEqual(diagnostics.MAX_LIST_ITEMS + 1, len(out))
        self.assertEqual(diagnostics.LIST_TRUNCATION_MARKER, out[-1])

    def test_unicode_is_preserved(self):
        out = diagnostics.redact({"note": "café — 日本語 — naïve"})
        self.assertEqual("café — 日本語 — naïve", out["note"])

    def test_non_string_scalars_pass_through(self):
        out = diagnostics.redact({"n": 3, "f": 1.5, "b": True, "z": None})
        self.assertEqual({"n": 3, "f": 1.5, "b": True, "z": None}, out)


class IOErrorRedactionTests(unittest.TestCase):
    def test_error_reasons_survive_log_and_traceback_redaction(self):
        for reason in ("Input/output error", "I/O error", "Remote I/O error"):
            with self.subTest(reason=reason):
                error = OSError(errno.EIO, reason, "/home/alice/secret.wav")
                self.assertEqual(reason, get_path_free_text(reason))
                self.assertEqual(reason, diagnostics.redact_text(reason))
                self.assertEqual(f"OSError ({reason})", get_safe_error(error))
                self.assertEqual(f"OSError: [Errno {errno.EIO}] {reason}: 'secret.wav'\n",
                                 get_path_free_traceback(error))

    @given(st.lists(st.text(alphabet="abc XYZ音", min_size=1, max_size=12), min_size=1, max_size=4),
           st.sampled_from(("/", "\\")))
    @example(["tmp", "Input", "output"], "/")
    def test_oserror_keeps_the_reason_and_only_the_filename(self, folders, separator):
        path = separator + separator.join([*folders, "secret.wav"])
        error = OSError(errno.EIO, "Input/output error", path)
        expected = f"[Errno {errno.EIO}] Input/output error: 'secret.wav'"
        self.assertEqual(expected, get_path_free_text(error))
        self.assertEqual(expected, diagnostics.redact_text(str(error)))

    @given(st.sampled_from(("/home", "/Users", "C:/Users")),
           st.sampled_from(("No such file", "Input/output error", "Remote I/O error", "I/O error")),
           st.lists(st.text(alphabet="abc XYZ音", min_size=1, max_size=12), min_size=1, max_size=4))
    @example("/home", "No such file", ["books"])
    def test_only_diagnostics_keep_the_home_relative_filename(self, root, reason, folders):
        tail = "/".join([*folders, "x.epub"])
        error = OSError(2, reason, f"{root}/fixtureuser/{tail}")
        self.assertEqual(f"[Errno 2] {reason}: '~/{tail}'", diagnostics.redact_text(str(error)))
        self.assertEqual(f"[Errno 2] {reason}: 'x.epub'", get_path_free_text(error))
        for private in ("..", "192.168.10.20"):
            error = OSError(2, reason, f"{root}/fixtureuser/{private}/{tail}")
            self.assertEqual(f"[Errno 2] {reason}: 'x.epub'", diagnostics.redact_text(str(error)))

    def test_io_words_in_real_paths_still_hide_directories(self):
        for path, relative, name in (
            ("/home/alice/secret.wav", "~/secret.wav", "secret.wav"),
            ("/home/alice/Input/output/book.txt", "~/Input/output/book.txt", "book.txt"),
            (r"C:\Users\alice\Input/output\book.txt", r"~\Input/output\book.txt", "book.txt"),
        ):
            with self.subTest(path=path):
                error = str(OSError(errno.EIO, "Input/output error", path))
                self.assertEqual(name, get_path_free_text(path))
                self.assertEqual(f"[Errno {errno.EIO}] Input/output error: '{name}'", get_path_free_text(error))
                self.assertEqual(f"[Errno {errno.EIO}] Input/output error: {relative!r}", diagnostics.redact_text(error))
        for path, name in (
            (r"\\server\share\Input\output\book.txt", "book.txt"),
            ("/tmp/Input/output/secret.txt", "secret.txt"),
            (r"C:\book.txt", "book.txt"),
            (r"\\server\share", "share"),
            ("/book.txt", "book.txt"),
            ("foo/bar/baz", "baz"),
            ("Input/output error/secret.txt", "secret.txt"),
            (r"I/O error\secret.txt", "secret.txt"),
        ):
            with self.subTest(path=path):
                error = str(OSError(errno.EIO, "Input/output error", path))
                expected = f"[Errno {errno.EIO}] Input/output error: '{name}'"
                self.assertEqual(name, get_path_free_text(path))
                self.assertEqual(expected, get_path_free_text(error))
                self.assertEqual(expected, diagnostics.redact_text(error))
        for raw, expected in (
            ("file:///home/alice/Input/output/book.epub", "<redacted>"),
            ("file:///C:/Users/alice/Input/output/book.epub", "<redacted>"),
            ("file:///tmp/secret/Input/output/book.epub", "<redacted>"),
            ("FILE://server/share/private/voice.wav", "<redacted>"),
            (r"\\server\share\Input\output\book.txt", "book.txt"),
            (r'"\\server\share\book.txt"', '"book.txt"'),
            ("Input/output error/secret.txt", "secret.txt"),
            (r"I/O error\secret.txt", "secret.txt"),
            ("/home/alice/Input/output/book.txt", "~/Input/output/book.txt"),
            (r"C:\Users\alice\Input/output\book.txt", r"~\Input/output\book.txt"),
            (r"C:\\Users\\alice\\models\\voice", r"~\\models\\voice"),
            ("C:/Users/alice/Input/output/book.txt", "~/Input/output/book.txt"),
            ("Failed to read '/tmp/secret/book.epub': Input/output error",
             "Failed to read 'book.epub': Input/output error"),
            ('Failed to read "private/book.epub": Remote I/O error',
             'Failed to read "book.epub": Remote I/O error'),
            ("Input/output error: '9/a.wav'", "Input/output error: 'a.wav'"),
            ("Input/output error: 'dir/9'", "Input/output error: '9'"),
            ("Input/output error: '123/456'", "Input/output error: '456'"),
            ("Input/output error: 9/a.wav", "Input/output error: a.wav"),
            ("Input/output error: dir/9", "Input/output error: 9"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(expected, diagnostics.redact_text(raw))

    def test_diagnostics_distinguish_file_errors_from_other_slashes(self):
        for raw, expected in (
            ('[WinError 5] Access denied: "C:\\Users\\alice\\books\\x.epub"',
             '[WinError 5] Access denied: "~\\books\\x.epub"'),
            ("[Errno 2] No such file: '/home/alice/sk-abcdef0123456789/x.epub'",
             "[Errno 2] No such file: '~/[REDACTED]/x.epub'"),
            ("[Errno 2] /tmp/private/a: '/home/alice/books/b'", "[Errno 2] a: 'b'"),
            ("[Errno 2] No such file: '/home/alice/books/a\"/private/b'", "[Errno 2] No such file: 'b'"),
            ("[Errno 5] Input/output error: '/home/alice/books/a' -> '/tmp/private/b'",
             "[Errno 5] Input/output error: 'b'"),
            ("[Errno 2] No such file: '/home/alice/books/a' token=opaque/tail",
             "[Errno 2] No such file: 'a' token=[REDACTED]"),
            ("[Errno 5] Input/output error: '/home/alice/books/a'/private/b", "[Errno 5] b"),
            ("Failed to open '/tmp/secret/book.epub': (Input/output error)",
             "Failed to open 'book.epub': (Input/output error)"),
            # Traversal, UNC, second-path, endpoint, colon, and newline smuggling must not bypass redaction.
            ("[Errno 2] No such file: '~/../etc/passwd'", "[Errno 2] No such file: 'passwd'"),
            ("[Errno 2] No such file: '/home/alice/../bob/secret/x.epub'", "[Errno 2] No such file: 'x.epub'"),
            ("[Errno 2] No such file: '/home/alice/books/../../var/private/db.sqlite'",
             "[Errno 2] No such file: 'db.sqlite'"),
            ("[Errno 2] No such file: '/home/alice/..'", "[Errno 2] No such file: '..'"),
            (str(OSError(2, "No such file", r"C:\Users\alice\..\bob\secret\x.epub")),
             "[Errno 2] No such file: 'x.epub'"),
            ("[Errno 5] Input/output error: '/home/alice/../bob/secret/book.epub'",
             "[Errno 5] Input/output error: 'book.epub'"),
            (r"[Errno 2] No such file: '/home/alice/\\corp-nas\private\secret.txt'",
             "[Errno 2] No such file: 'secret.txt'"),
            (r"[Errno 2] No such file: '~\\corp-nas\private\secret.txt'",
             "[Errno 2] No such file: 'secret.txt'"),
            (r"[Errno 2] No such file: '~\\books\private\\x.epub'",
             "[Errno 2] No such file: 'x.epub'"),
            ("[Errno 2] No such file: '~//corp-nas/private/secret.txt'",
             "[Errno 2] No such file: 'secret.txt'"),
            (str(OSError(2, "No such file", r"C:\Users\alice\\corp-nas\private\x.epub")),
             "[Errno 2] No such file: 'x.epub'"),
            (r"[Errno 2] No such file: '/home/alice/\corp-nas\private\secret.txt'",
             "[Errno 2] No such file: 'secret.txt'"),
            ("[Errno 2] No such file: '/home/alice/books/x.epub -> /etc/secret/y.epub'",
             "[Errno 2] No such file: 'y.epub'"),
            ("[Errno 2] No such file: '/home/alice/books/x.epub /home/bob/private/y.epub'",
             "[Errno 2] No such file: 'y.epub'"),
            (r"[Errno 2] No such file: '/home/alice/books/x.epub C:\Users\bob\private\y.epub'",
             "[Errno 2] No such file: 'y.epub'"),
            ("[Errno 2] No such file: '/home/alice/file:///etc/passwd'",
             "[Errno 2] No such file: '<redacted>"),
            (r"[Errno 2] No such file: '/home/alice/D:\secret\x.epub'",
             "[Errno 2] No such file: 'x.epub'"),
            ("[Errno 2] No such file: '/home/alice/books\n/etc/secret/x.epub'",
             "[Errno 2] No such file: 'books\nx.epub'"),
            ("[Errno 2] No such file: '/home/alice/books/x.epub\"",
             "[Errno 2] No such file: 'x.epub\""),
            ("[Errno 2] No such file: '~bob/secret/x.epub'",
             "[Errno 2] No such file: 'x.epub'"),
            ("[Errno 5] Connection to 192.168.10.20 failed: '/home/alice/books/x.epub'",
             "[Errno 5] Connection to <redacted> failed: 'x.epub'"),
            ("[Errno 5] Access to 192.168.10.20 denied: '/home/alice/books/x.epub'",
             "[Errno 5] Access to <redacted> denied: 'x.epub'"),
            ("[Errno 2] No such file: '/home/alice/books/192.168.10.20.epub'",
             "[Errno 2] No such file: '<redacted>.epub'"),
            ("[Errno 5] Failed to resolve secret-host.internal: '/home/alice/books/x.epub'",
             "[Errno 5] Failed to resolve <redacted>: 'x.epub'"),
            ("[Errno 5] user=alice99 host=prod-box.internal: '/home/alice/books/x.epub'",
             "[Errno 5] <redacted> <redacted>: 'x.epub'"),
            ("[Errno 5] alice@internal.corp.local failed: '/home/alice/books/x.epub'",
             "[Errno 5] <redacted> failed: 'x.epub'"),
            ("[Errno 2] No such file: '/home/alice/alice@internal.corp.local/x.epub'",
             "[Errno 2] No such file: 'x.epub'"),
            ("[Errno 5] Remote (Input/output error: '/home/alice/books/x.epub'",
             "[Errno 5] Remote (Input/output error: 'x.epub'"),
            # A NUL byte or a home path without a name must not pass as a file in home.
            ("[Errno 2] No such file: '/home/alice/books\x00/etc/secret/x.epub'", "[Errno 2] No such file: 'x.epub'"),
            ("[Errno 2] No such\x00file: '/home/alice/books/x.epub'", "[Errno 2] No such\x00file: 'x.epub'"),
            ("[Errno 2] No such file: '/home/alice/'", "[Errno 2] No such file: '<redacted>'"),
            (r"[Errno 21] Is a directory: 'C:\\Users\\alice\\'", "[Errno 21] Is a directory: '<redacted>'"),
            # The last octet decides: 255 ends an address, and 256 or a fourth digit does not.
            ("[Errno 2] No such file: '/home/alice/10.0.0.255/x.epub'", "[Errno 2] No such file: 'x.epub'"),
            ("[Errno 2] No such file: '/home/alice/10.0.0.256/x.epub'", "[Errno 2] No such file: '~/10.0.0.256/x.epub'"),
            ("[Errno 2] No such file: '/home/alice/10.0.0.1234/x.epub'", "[Errno 2] No such file: '~/10.0.0.1234/x.epub'"),
            ("[Errno 2] No such file: '/home/alice/256.0.0.1/x.epub'", "[Errno 2] No such file: '~/256.0.0.1/x.epub'"),
            # Benign dot and tilde names inside home stay relative to home.
            ("[Errno 2] No such file: '/home/alice/books/vol..2/ch..1.epub'",
             "[Errno 2] No such file: '~/books/vol..2/ch..1.epub'"),
            ("[Errno 2] No such file: '/home/alice/2026.12.29.1/vol.999.1.2.3.epub'",
             "[Errno 2] No such file: '~/2026.12.29.1/vol.999.1.2.3.epub'"),
            ("[Errno 2] No such file: '/home/alice/.config/books/~draft.epub'",
             "[Errno 2] No such file: '~/.config/books/~draft.epub'"),
            (str(OSError(2, "No such file", r"C:\Users\alice\books\x.epub")),
             "[Errno 2] No such file: '~\\\\books\\\\x.epub'"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(expected, diagnostics.redact_text(raw))
        for text in ("yes/no or read/write", "model org/name loaded 2/3", "read/write error",
                     "read/write error: '/tmp/secret/book.txt'", "2026/12/28",
                     "/api/voicelab/diagnostics", "v1/chat/completions", "org/model/v2",
                     "https://example.org/api/status", "started at 2/3/2026",
                     "Input/output error: retrying 1/3", "Input/output error (attempt 1/3)",
                     "Input/output error on 2026/12/28"):
            with self.subTest(text=text):
                self.assertEqual(text, diagnostics.redact_text(text))
        self.assertEqual(
            "~/models/adapter and ~/x",
            diagnostics.redact_text("/home/alice/models/adapter and /Users/bob/x", home_dir="/home/alice"),
        )
        self.assertEqual(
            "~/pinokio/api/rocm/bin/python",
            diagnostics.redact_text("/home/alice/pinokio/api/rocm/bin/python", home_dir="/home/alice"),
        )
        for prefix in ("[Errno 5] Input/output error", "[Errno 13] Permission denied", "[WinError 5] Access is denied",
                       "Input/output error", "Remote I/O error"):
            with self.subTest(prefix=prefix):
                self.assertEqual(f"{prefix}: 'book.txt' token=[REDACTED]",
                                 diagnostics.redact_text(f"{prefix}: 'private/book.txt' token=opaque"))

    def test_only_a_complete_error_phrase_is_prose(self):
        two_file = str(OSError(errno.EIO, "Input/output error", "/tmp/secret_a/in.wav", None, "/tmp/secret_b/out.wav"))
        for text, expected in (
            ("OSError (Input/output error)", "OSError (Input/output error)"),
            ("Failed: Input/output error.", "Failed: Input/output error."),
            ("Input/output error: /tmp/private/a.wav", "Input/output error: a.wav"),
            ('Input/output error: "/tmp/private/a.wav"', 'Input/output error: "a.wav"'),
            ("Input/output error: 'alice's/a.wav'", "Input/output error: 'a.wav'"),
            ("Input/output error for 'Private Folder/a.wav'", "Input/output error for 'a.wav'"),
            ("I/O error in /tmp/private/a.wav", "I/O error in a.wav"),
            ("Input/output error while opening '/tmp/secret/book.epub'",
             "Input/output error while opening 'book.epub'"),
            ("Failed to read '/tmp/secret/book.epub': Input/output error",
             "Failed to read 'book.epub': Input/output error"),
            ("Input/output error (1/3)", "Input/output error (1/3)"),
            ("Input/output error: 1/3", "Input/output error: 1/3"),
            ("Input/output error: retrying 1/3", "Input/output error: retrying 1/3"),
            ("Input/output error (attempt 1/3)", "Input/output error (attempt 1/3)"),
            ("Input/output error for /tmp/secret/a.wav", "Input/output error for a.wav"),
            ("Input/output error: Alice's/a.wav", "Input/output error: a.wav"),
            (two_file, f"[Errno {errno.EIO}] Input/output error: 'out.wav'"),
            ("Input/output", "output"),
            ("Input/output error.txt", "output error.txt"),
            ("privateInput/output error", "output error"),
            ('"file"Input/output error', '"file"output error'),
            ("'Input/output error'", "'output error'"),
            ("' Private Input/output error", "'output error"),
            ("/tmp/private Input/output error", "output error"),
            ("Input/output error Private Folder/secret.txt", "secret.txt"),
            ("Input/output error 'alice'/secret.txt", "secret.txt"),
            ("Input/output error for 'alice'/secret.txt", "secret.txt"),
            ("Input/output error in 'alice'/bob/secret.txt", "secret.txt"),
            ('Input/output error "alice"\\secret.txt', "secret.txt"),
            ("Input/output error: 'alice' /home/bob/secret.txt", "secret.txt"),
            ("I/O error for 'alice'/secret.txt", "secret.txt"),
            ("Remote I/O error 'alice'/secret.txt", "Remote secret.txt"),
            ("Input/output error for 'alice's dir'/secret.txt", "secret.txt"),
            ("Input/output error: '/tmp/a' secret_word /bob/c", "c"),
            ("Input/output error: a'b'/secret.txt", "secret.txt"),
            ("Input/output error: 1/3 private_folder /tmp/item.wav", "Input/output error: item.wav"),
            ("Input/output error: https://example.org private_folder /tmp/item.wav", "item.wav"),
            ("Input/output error: host=private/path private_folder /tmp/item.wav", "item.wav"),
            ("Read 'abc': Input/output error private_folder '/tmp/item.wav'", "Read 'abc': item.wav'"),
            ("Input/output error: 'a/b' -> 'c/d'/item.wav", "item.wav"),
            ('Input/output error: "a/b" -> "c/d"', 'Input/output error: "d"'),
            ("Input/output error: 'Alice's/a' -> \"c/d\"", 'Input/output error: "d"'),
        ):
            with self.subTest(text=text):
                self.assertEqual(expected, get_path_free_text(text))


class BundleTests(unittest.TestCase):
    def test_bundle_is_versioned_and_wraps_sections(self):
        bundle = diagnostics.build_diagnostics({"runtime": {"python": "3.10"}})
        self.assertEqual(diagnostics.SCHEMA_VERSION, bundle["schema_version"])
        self.assertIn("generated_at", bundle)
        self.assertEqual("3.10", bundle["sections"]["runtime"]["python"])

    def test_bundle_redacts_secrets_in_sections(self):
        bundle = diagnostics.build_diagnostics(
            {"config": {"api_key": "sk-live", "base_url": "https://u:p@h/v1"}})
        blob = json.dumps(bundle)
        self.assertNotIn("sk-live", blob)
        self.assertNotIn("u:p@h", blob)

    def test_malformed_none_section_is_bounded_not_fatal(self):
        # A missing/unavailable section arrives as None and must not raise.
        bundle = diagnostics.build_diagnostics({"latest_run": None, "logs": []})
        self.assertIsNone(bundle["sections"]["latest_run"])
        self.assertEqual([], bundle["sections"]["logs"])

    def test_oversized_bundle_is_dropped_to_stay_within_budget(self):
        # Many keys of near-max strings — dict size is not capped by redaction,
        # so this survives bounding and still blows the total-byte budget.
        huge = {f"k{i}": "y" * 1900 for i in range(60)}
        bundle = diagnostics.build_diagnostics({"runtime": {"python": "3.10"}, "huge": huge})
        size = len(json.dumps(bundle, ensure_ascii=False).encode("utf-8"))
        self.assertLessEqual(size, diagnostics.MAX_TOTAL_BYTES)
        # Largest section dropped; small one retained.
        self.assertIn("omitted", json.dumps(bundle["sections"]["huge"]))
        self.assertEqual("3.10", bundle["sections"]["runtime"]["python"])


if __name__ == "__main__":
    unittest.main()
