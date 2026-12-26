"""Security, DoS, and parity tests for saved-script preflight and sibling reads (#4158)."""
import contextlib
import errno
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import tests.hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import example, given, strategies as st

import audio_take_history
import core
from routers import scripts_library
from script_preflight import audit_script
from tests.test_support import create_test_symlink_or_skip
from utils import is_generic_speaker


_OUTSIDE_TEXT = st.text(
    alphabet=st.characters(
        blacklist_categories=("Cs",),
        blacklist_characters="\x00\r\n",
    ),
    min_size=1,
    max_size=80,
)
_VALID_SOURCE_TEXT = st.text(
    alphabet=st.characters(
        blacklist_categories=("Cs",),
        blacklist_characters="\x00",
    ),
    max_size=160,
)


def _entry(text="The sage walked quietly.", speaker="Narrator", instruct="Calm."):
    return {"text": text, "speaker": speaker, "instruct": instruct}


def _unblock_fifo_if_hung(fifo_path: Path, worker: threading.Thread) -> None:
    """Release a reader blocked on an unfixed FIFO open so ThreadPoolExecutor exits."""
    if not worker.is_alive():
        return
    try:
        fd = os.open(fifo_path, os.O_WRONLY | os.O_NONBLOCK)
    except OSError:
        return
    try:
        os.close(fd)
    finally:
        worker.join(timeout=2.0)


class ScriptsLibraryPreflightSafetyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data_dir = self.root / "data"
        self.scripts_dir = self.data_dir / "scripts"
        self.uploads_dir = self.data_dir / "uploads"
        self.outside_dir = self.root / "outside"
        for directory in (self.data_dir, self.scripts_dir, self.uploads_dir, self.outside_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.api = FastAPI()
        self.api.include_router(scripts_library.router)

    @contextlib.contextmanager
    def _client(self, *, uploads_dir=None, scripts_dir=None, max_script_bytes=None):
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(scripts_library, "DATA_DIR", str(self.data_dir)))
            stack.enter_context(
                patch.object(scripts_library, "SCRIPTS_DIR", str(scripts_dir or self.scripts_dir))
            )
            stack.enter_context(
                patch.object(scripts_library, "UPLOADS_DIR", str(uploads_dir or self.uploads_dir))
            )
            if max_script_bytes is not None:
                stack.enter_context(
                    patch.object(scripts_library, "MAX_SCRIPT_BYTES", max_script_bytes)
                )
            client = stack.enter_context(TestClient(self.api, raise_server_exceptions=False))
            yield client

    def _write_saved_script(self, name="book", entries=None):
        payload = [_entry()] if entries is None else entries
        path = self.scripts_dir / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path, payload

    def _assert_no_host_path(self, response, *secrets):
        text = response.text
        for secret in (str(self.root), str(self.data_dir), str(self.outside_dir), *secrets):
            if secret:
                self.assertNotIn(secret, text)

    def test_preflight_refuses_source_symlink_outside_inside_and_dangling(self):
        self._write_saved_script("book", [_entry("Alpha beta gamma delta epsilon.")])
        outside_file = self.outside_dir / "secret_note.txt"
        outside_file.write_text("Alpha beta gamma delta epsilon.", encoding="utf-8")
        inside_file = self.uploads_dir / "real.txt"
        inside_file.write_text("Alpha beta gamma delta epsilon.", encoding="utf-8")
        missing_target = self.outside_dir / "never_existed.txt"

        cases = (
            ("outside", outside_file, "sym_outside.txt"),
            ("inside", inside_file, "sym_inside.txt"),
            ("dangling", missing_target, "sym_dangling.txt"),
        )
        with self._client() as client:
            for label, target, link_name in cases:
                with self.subTest(kind=label):
                    link_path = self.uploads_dir / link_name
                    create_test_symlink_or_skip(link_path, target)
                    response = client.post(
                        "/api/scripts/book/preflight",
                        json={"source_filename": link_name},
                    )
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertEqual(
                        {"detail": "Source file identity requires inspection."},
                        response.json(),
                    )
                    self._assert_no_host_path(response, "secret_note.txt", "never_existed.txt")

    def test_preflight_refuses_source_hardlink(self):
        self._write_saved_script("book", [_entry("Hardlink source line.")])
        outside_file = self.outside_dir / "linked_secret.txt"
        outside_file.write_text("Hardlink source line.", encoding="utf-8")
        hardlink = self.uploads_dir / "hardlinked.txt"
        os.link(outside_file, hardlink)

        with self._client() as client:
            response = client.post(
                "/api/scripts/book/preflight",
                json={"source_filename": "hardlinked.txt"},
            )
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual(
            {"detail": "Source file identity requires inspection."},
            response.json(),
        )
        self._assert_no_host_path(response, "linked_secret.txt")

    def test_preflight_refuses_source_fifo_without_blocking_saved_book_lock(self):
        self._write_saved_script("book", [_entry("FIFO probe line.")])
        regular = self.uploads_dir / "sim_fifo.txt"
        regular.write_text("FIFO probe line.", encoding="utf-8")
        real_stat = regular.lstat()
        fifo_stat = os.stat_result((stat.S_IFIFO | 0o600,) + tuple(real_stat)[1:])
        real_lstat = Path.lstat

        def simulated_fifo_lstat(path_self, *args, **kwargs):
            if path_self.name == "sim_fifo.txt":
                return fifo_stat
            return real_lstat(path_self, *args, **kwargs)

        with patch.object(Path, "lstat", simulated_fifo_lstat), self._client() as client:
            response = client.post(
                "/api/scripts/book/preflight",
                json={"source_filename": "sim_fifo.txt"},
            )
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual({"detail": "Source file identity requires inspection."}, response.json())

        if hasattr(os, "mkfifo"):
            fifo_path = self.uploads_dir / "pipe_source.txt"
            os.mkfifo(fifo_path)
            outcome = {}

            def run_request():
                with self._client() as client:
                    outcome["response"] = client.post(
                        "/api/scripts/book/preflight",
                        json={"source_filename": "pipe_source.txt"},
                    )

            worker = threading.Thread(target=run_request, daemon=True)
            worker.start()
            worker.join(timeout=3.0)
            hung = worker.is_alive()
            _unblock_fifo_if_hung(fifo_path, worker)
            self.assertFalse(hung, "preflight hung on source FIFO while holding lock")
            response = outcome["response"]
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(
                {"detail": "Source file identity requires inspection."},
                response.json(),
            )
            self._assert_no_host_path(response, "pipe_source.txt")

            # Verify saved-book lock was released cleanly by running a follow-up request.
            with self._client() as client:
                followup = client.post("/api/scripts/book/preflight", json={})
            self.assertEqual(200, followup.status_code, followup.text)

            # Race simulation: regular file replaced with FIFO right before os.open.
            race_file = self.uploads_dir / "race_fifo.txt"
            race_file.write_text("Regular text.", encoding="utf-8")
            real_open = audio_take_history.os.open

            def swap_to_fifo(path, flags, *args, **kwargs):
                if Path(path).name == "race_fifo.txt":
                    race_file.unlink()
                    os.mkfifo(race_file)
                return real_open(path, flags, *args, **kwargs)

            race_outcome = {}

            def run_race():
                with patch.object(audio_take_history.os, "open", side_effect=swap_to_fifo), \
                     self._client() as client:
                    race_outcome["response"] = client.post(
                        "/api/scripts/book/preflight",
                        json={"source_filename": "race_fifo.txt"},
                    )

            race_worker = threading.Thread(target=run_race, daemon=True)
            race_worker.start()
            race_worker.join(timeout=3.0)
            race_hung = race_worker.is_alive()
            _unblock_fifo_if_hung(race_file, race_worker)
            self.assertFalse(race_hung, "preflight hung on FIFO race at os.open")
            self.assertEqual(409, race_outcome["response"].status_code, race_outcome["response"].text)

    def test_preflight_refuses_source_directory_oversized_and_unreadable(self):
        self._write_saved_script("book", [_entry("Hello world.")])
        (self.uploads_dir / "dir_source.txt").mkdir()
        (self.uploads_dir / "big.txt").write_text("A" * 128, encoding="utf-8")
        (self.uploads_dir / "ok_small.txt").write_text("Hello world.", encoding="utf-8")

        with self._client(max_script_bytes=96) as client:
            dir_resp = client.post(
                "/api/scripts/book/preflight",
                json={"source_filename": "dir_source.txt"},
            )
            self.assertEqual(409, dir_resp.status_code, dir_resp.text)
            self.assertEqual({"detail": "Source file identity requires inspection."}, dir_resp.json())
            self._assert_no_host_path(dir_resp, "dir_source.txt")

            big_resp = client.post(
                "/api/scripts/book/preflight",
                json={"source_filename": "big.txt"},
            )
            self.assertEqual(409, big_resp.status_code, big_resp.text)
            self.assertEqual({"detail": "Source file identity requires inspection."}, big_resp.json())
            self._assert_no_host_path(big_resp, "big.txt")

            ok_resp = client.post(
                "/api/scripts/book/preflight",
                json={"source_filename": "ok_small.txt"},
            )
            self.assertEqual(200, ok_resp.status_code, ok_resp.text)

        # Simulated OSError carrying a private host path must be sanitized to 409.
        with patch.object(
            scripts_library,
            "capture_scope_file",
            side_effect=[
                ({"exists": True}, json.dumps([_entry("Hello world.")]).encode("utf-8")),
                PermissionError(errno.EACCES, "Permission denied", str(self.uploads_dir / "secret.txt")),
            ],
        ), self._client() as client:
            err_resp = client.post(
                "/api/scripts/book/preflight",
                json={"source_filename": "ok_small.txt"},
            )
        self.assertEqual(409, err_resp.status_code, err_resp.text)
        self.assertEqual({"detail": "Source file identity requires inspection."}, err_resp.json())
        self._assert_no_host_path(err_resp, "secret.txt")

    def test_preflight_source_invalid_utf8_missing_and_symlinked_uploads_dir(self):
        self._write_saved_script("book", [_entry("Hello world.")])
        (self.uploads_dir / "bad_utf8.txt").write_bytes(b"\xff\xfeinvalid")

        with self._client() as client:
            bad_utf8 = client.post(
                "/api/scripts/book/preflight",
                json={"source_filename": "bad_utf8.txt"},
            )
            self.assertEqual(422, bad_utf8.status_code, bad_utf8.text)
            self.assertEqual({"detail": "Source file is not valid UTF-8."}, bad_utf8.json())

            missing = client.post(
                "/api/scripts/book/preflight",
                json={"source_filename": "missing.txt"},
            )
            self.assertEqual(404, missing.status_code, missing.text)
            self.assertEqual({"detail": "Uploaded source 'missing.txt' not found."}, missing.json())

            bad_ext = client.post(
                "/api/scripts/book/preflight",
                json={"source_filename": "book.epub"},
            )
            self.assertEqual(400, bad_ext.status_code, bad_ext.text)
            self.assertEqual({"detail": "Source must be a TXT or Markdown file."}, bad_ext.json())

        # Missing plain UPLOADS_DIR still returns 404 for a missing source.
        missing_uploads = self.data_dir / "no_uploads_yet"
        with self._client(uploads_dir=missing_uploads) as client:
            missing_dir_resp = client.post(
                "/api/scripts/book/preflight",
                json={"source_filename": "missing.txt"},
            )
            self.assertEqual(404, missing_dir_resp.status_code, missing_dir_resp.text)

        # Symlinked UPLOADS_DIR (both pointing to existing outside dir and dangling)
        # and a missing UPLOADS_DIR under a symlinked parent must all be refused with 409.
        (self.outside_dir / "escaped.txt").write_text("Hello world.", encoding="utf-8")
        sym_uploads = self.data_dir / "sym_uploads"
        create_test_symlink_or_skip(sym_uploads, self.outside_dir)
        dangling_uploads = self.data_dir / "dangling_uploads"
        create_test_symlink_or_skip(dangling_uploads, self.outside_dir / "no_such_dir")
        nested_under_sym = sym_uploads / "missing_child"
        for label, target_uploads, filenames in (
            ("existing_sym", sym_uploads, ("escaped.txt", "absent.txt")),
            ("dangling_sym", dangling_uploads, ("absent.txt",)),
            ("missing_under_sym_parent", nested_under_sym, ("absent.txt",)),
        ):
            with self._client(uploads_dir=target_uploads) as client:
                for filename in filenames:
                    with self.subTest(kind=label, filename=filename):
                        resp = client.post(
                            "/api/scripts/book/preflight",
                            json={"source_filename": filename},
                        )
                        self.assertEqual(409, resp.status_code, resp.text)
                        self.assertEqual(
                            {"detail": "Source file identity requires inspection."},
                            resp.json(),
                        )
                        self._assert_no_host_path(resp, "escaped.txt", "no_such_dir")

        # Empty-string source_filename behaves like None; invalid-sanitizing filename returns 400.
        with self._client() as client:
            empty_src = client.post("/api/scripts/book/preflight", json={"source_filename": ""})
            self.assertEqual(200, empty_src.status_code, empty_src.text)
            bad_name = client.post("/api/scripts/book/preflight", json={"source_filename": "..."})
            self.assertEqual(400, bad_name.status_code, bad_name.text)

    def test_preflight_refuses_unsafe_saved_script_files_and_deep_json(self):
        outside_script = self.outside_dir / "outside_script.json"
        outside_script.write_text(json.dumps([_entry("Outside script secret.")]), encoding="utf-8")
        create_test_symlink_or_skip(self.scripts_dir / "sym_out.json", outside_script)
        create_test_symlink_or_skip(
            self.scripts_dir / "sym_dangling.json", self.outside_dir / "missing_script.json"
        )
        os.link(outside_script, self.scripts_dir / "hard_script.json")
        (self.scripts_dir / "dir_script.json").mkdir()
        (self.scripts_dir / "big_script.json").write_text(
            json.dumps([_entry("X" * 200)]), encoding="utf-8"
        )
        (self.scripts_dir / "bad_json.json").write_text("{not json", encoding="utf-8")
        (self.scripts_dir / "bad_utf8.json").write_bytes(b"\xff\xfe[]")
        (self.scripts_dir / "bad_utf8_in_str.json").write_bytes(
            b'[{"text": "a\xffb", "speaker": "Narrator", "instruct": ""}]'
        )
        (self.scripts_dir / "not_list.json").write_text('{"a": 1}', encoding="utf-8")
        (self.scripts_dir / "deep_json.json").write_text("[" * 1500 + "]" * 1500, encoding="utf-8")
        (self.scripts_dir / "huge_int.json").write_text("[1" + "0" * 5000 + "]", encoding="utf-8")

        with self._client(max_script_bytes=120) as client:
            for name in ("sym_out", "sym_dangling", "hard_script", "dir_script", "big_script"):
                with self.subTest(refused_409=name):
                    resp = client.post(f"/api/scripts/{name}/preflight", json={})
                    self.assertEqual(409, resp.status_code, resp.text)
                    self.assertEqual(
                        {"detail": "Saved script identity requires inspection."},
                        resp.json(),
                    )
                    self._assert_no_host_path(resp, "outside_script.json")

            for name in ("bad_json", "bad_utf8", "bad_utf8_in_str"):
                with self.subTest(invalid_json_422=name):
                    resp = client.post(f"/api/scripts/{name}/preflight", json={})
                    self.assertEqual(422, resp.status_code, resp.text)
                    self.assertEqual(
                        {"detail": f"Saved script '{name}' is not valid JSON."},
                        resp.json(),
                    )

            not_list = client.post("/api/scripts/not_list/preflight", json={})
            self.assertEqual(422, not_list.status_code, not_list.text)
            self.assertEqual(
                {"detail": "Saved script 'not_list' must contain a list of entries."},
                not_list.json(),
            )

            missing = client.post("/api/scripts/does_not_exist/preflight", json={})
            self.assertEqual(404, missing.status_code, missing.text)
            self.assertEqual(
                {"detail": "Saved script 'does_not_exist' not found."},
                missing.json(),
            )

        real_loads = json.loads

        def raise_recursion_on_script(raw, *args, **kwargs):
            if isinstance(raw, str) and raw.startswith("[["):
                raise RecursionError("depth limit")
            return real_loads(raw, *args, **kwargs)

        with self._client() as client:
            # Depth-64 stays accepted while depth-65 and depth-1500 map to 422 on all Pythons.
            (self.scripts_dir / "depth_64.json").write_text("[" * 64 + "]" * 64, encoding="utf-8")
            (self.scripts_dir / "depth_65.json").write_text("[" * 65 + "]" * 65, encoding="utf-8")
            ok_64 = client.post("/api/scripts/depth_64/preflight", json={})
            self.assertEqual(200, ok_64.status_code, ok_64.text)
            for deep_name in ("depth_65", "deep_json", "huge_int"):
                with self.subTest(deep_preflight=deep_name):
                    deep_resp = client.post(f"/api/scripts/{deep_name}/preflight", json={})
                    self.assertEqual(422, deep_resp.status_code, deep_resp.text)
                    self.assertEqual(
                        {"detail": f"Saved script '{deep_name}' is not valid JSON."},
                        deep_resp.json(),
                    )

            # Explicit RecursionError from json.loads must always map cleanly to 422 on all Pythons.
            with patch.object(scripts_library.json, "loads", side_effect=raise_recursion_on_script):
                rec_resp = client.post("/api/scripts/depth_64/preflight", json={})
            self.assertEqual(422, rec_resp.status_code, rec_resp.text)
            self.assertEqual(
                {"detail": "Saved script 'depth_64' is not valid JSON."},
                rec_resp.json(),
            )

            # Simulated OSError on saved script capture must map cleanly to 409 without leaking host paths.
            with patch.object(
                scripts_library,
                "capture_scope_file",
                side_effect=PermissionError(
                    errno.EACCES, "Permission denied", str(self.scripts_dir / "secret_script.json")
                ),
            ):
                oserr_resp = client.post("/api/scripts/deep_json/preflight", json={})
            self.assertEqual(409, oserr_resp.status_code, oserr_resp.text)
            self.assertEqual(
                {"detail": "Saved script identity requires inspection."},
                oserr_resp.json(),
            )
            self._assert_no_host_path(oserr_resp, "secret_script.json")

        if hasattr(os, "mkfifo"):
            fifo_script = self.scripts_dir / "fifo_script.json"
            os.mkfifo(fifo_script)
            outcome = {}

            def run_fifo_script():
                with self._client() as client:
                    outcome["response"] = client.post("/api/scripts/fifo_script/preflight", json={})

            worker = threading.Thread(target=run_fifo_script, daemon=True)
            worker.start()
            worker.join(timeout=3.0)
            hung = worker.is_alive()
            _unblock_fifo_if_hung(fifo_script, worker)
            self.assertFalse(hung, "preflight hung on saved script FIFO")
            self.assertEqual(409, outcome["response"].status_code, outcome["response"].text)

    def test_preflight_valid_parity_across_txt_md_empty_crlf_and_none(self):
        entries = [
            _entry("The sage walked quietly.", "Narrator", "Calm."),
            _entry("He said привет and left.", "Alice", "Warm."),
            _entry("彼はありがとうと言った。", "Bob", ""),
        ]
        script_path, _ = self._write_saved_script("valid_book", entries)
        script_before = script_path.read_bytes()

        sources = {
            "story.txt": "The sage walked quietly.\nHe said привет and left.\n彼はありがとうと言った。\n",
            "story_crlf.txt": "The sage walked quietly.\r\nHe said привет and left.\r\n彼はありがとうと言った。\r\n",
            "notes.md": "# Chapter 1\n\nThe sage walked quietly. He said привет and left. 彼はありがとうと言った。\n",
            "UPPER.TXT": "The sage walked quietly.\nHe said привет and left.\n彼はありがとうと言った。\n",
            "empty.txt": "",
        }
        for filename, content in sources.items():
            (self.uploads_dir / filename).write_bytes(content.encode("utf-8"))

        with self._client() as client:
            no_source = client.post("/api/scripts/valid_book/preflight", json={})
            self.assertEqual(200, no_source.status_code, no_source.text)
            self.assertEqual(audit_script(entries, None, is_generic_speaker), no_source.json())

            for filename, content in sources.items():
                with self.subTest(filename=filename):
                    source_before = (self.uploads_dir / filename).read_bytes()
                    resp = client.post(
                        "/api/scripts/valid_book/preflight",
                        json={"source_filename": filename},
                    )
                    self.assertEqual(200, resp.status_code, resp.text)
                    self.assertEqual(
                        audit_script(entries, content, is_generic_speaker),
                        resp.json(),
                    )
                    self.assertEqual(source_before, (self.uploads_dir / filename).read_bytes())

        self.assertEqual(script_before, script_path.read_bytes())

    def test_deterministic_repair_preview_refuses_dangling_symlinks_and_deep_json(self):
        self._write_saved_script("book", [_entry("Please take саге of it.")])
        (self.uploads_dir / "valid.txt").write_text("Please take саге of it.", encoding="utf-8")
        create_test_symlink_or_skip(
            self.uploads_dir / "dangling_src.txt", self.outside_dir / "missing_src.txt"
        )
        create_test_symlink_or_skip(
            self.scripts_dir / "dangling_book.json", self.outside_dir / "missing_book.json"
        )
        (self.scripts_dir / "deep_repair.json").write_text("[" * 1500 + "]" * 1500, encoding="utf-8")
        (self.scripts_dir / "deep_500.json").write_text("[" * 500 + "]" * 500, encoding="utf-8")
        (self.scripts_dir / "bad_utf8_str_repair.json").write_bytes(
            b'[{"text": "a\xffb", "speaker": "Narrator", "instruct": ""}]'
        )
        outside_hl = self.outside_dir / "rep_hl_secret.txt"
        outside_hl.write_text("Please take sage of it.", encoding="utf-8")
        os.link(outside_hl, self.uploads_dir / "rep_hardlink.txt")
        (self.uploads_dir / "rep_big.txt").write_text("A" * 200, encoding="utf-8")

        with self._client() as client:
            dangling_src = client.post(
                "/api/scripts/book/repair/deterministic/preview",
                json={"source_filename": "dangling_src.txt"},
            )
            self.assertEqual(409, dangling_src.status_code, dangling_src.text)
            self.assertEqual({"detail": "Source file identity requires inspection."}, dangling_src.json())

            dangling_book = client.post(
                "/api/scripts/dangling_book/repair/deterministic/preview",
                json={"source_filename": "valid.txt"},
            )
            self.assertEqual(409, dangling_book.status_code, dangling_book.text)
            self.assertEqual({"detail": "Saved script identity requires inspection."}, dangling_book.json())

            # Speaker and content repair preview/apply routes also refuse dangling script symlinks with 409.
            for method, path, body in (
                ("get", "/api/scripts/dangling_book/repair/speakers/preview", None),
                ("post", "/api/scripts/dangling_book/repair/speakers/apply", {"expected_sha256": "a" * 64}),
                ("get", "/api/scripts/dangling_book/repair/content/preview", None),
                ("post", "/api/scripts/dangling_book/repair/content/apply", {"expected_sha256": "a" * 64}),
            ):
                with self.subTest(route=path):
                    call = getattr(client, method)
                    resp = call(path) if body is None else call(path, json=body)
                    self.assertEqual(409, resp.status_code, resp.text)
                    self.assertEqual({"detail": "Saved script identity requires inspection."}, resp.json())

            # Direct get_repair_script_snapshot on a vanished script still raises 409 (not 404).
            with self.assertRaises(scripts_library.HTTPException) as missing_snap:
                scripts_library.get_repair_script_snapshot(str(self.scripts_dir / "vanished.json"))
            self.assertEqual(409, missing_snap.exception.status_code)

            real_loads = json.loads

            def raise_recursion_on_script(raw, *args, **kwargs):
                if isinstance(raw, str) and raw.startswith("[["):
                    raise RecursionError("depth limit")
                return real_loads(raw, *args, **kwargs)

            with patch.object(scripts_library.json, "loads", side_effect=raise_recursion_on_script):
                deep_repair = client.post(
                    "/api/scripts/deep_repair/repair/deterministic/preview",
                    json={"source_filename": "valid.txt"},
                )
            self.assertEqual(422, deep_repair.status_code, deep_repair.text)
            self.assertEqual({"detail": "Saved script must contain a JSON array."}, deep_repair.json())

            # Unmocked deep JSON (depth 500, depth 1500, and nested text inside speaker context
            # that would crash FastAPI jsonable_encoder on Py 3.14) must return 422 across all repair routes.
            deep_ctx_payload = (
                '[{"speaker": "Subaru", "text": "Subaru looked toward the door."}, '
                '{"speaker": "Narrator", "text": ' + "[" * 1500 + "0" + "]" * 1500 + "}]"
            )
            (self.scripts_dir / "deep_speaker_ctx.json").write_text(deep_ctx_payload, encoding="utf-8")
            (self.scripts_dir / "huge_int_repair.json").write_text("[1" + "0" * 5000 + "]", encoding="utf-8")
            for deep_name in ("deep_500", "deep_repair", "deep_speaker_ctx", "huge_int_repair"):
                for method, route, body in (
                    ("post", f"/api/scripts/{deep_name}/repair/deterministic/preview", {"source_filename": "valid.txt"}),
                    ("post", f"/api/scripts/{deep_name}/repair/deterministic/apply", {"source_filename": "valid.txt", "expected_sha256": "a" * 64}),
                    ("get", f"/api/scripts/{deep_name}/repair/speakers/preview", None),
                    ("post", f"/api/scripts/{deep_name}/repair/speakers/apply", {"expected_sha256": "a" * 64, "selections": []}),
                    ("get", f"/api/scripts/{deep_name}/repair/content/preview", None),
                    ("post", f"/api/scripts/{deep_name}/repair/content/apply", {"expected_sha256": "a" * 64, "front_matter_removals": [], "direction_changes": []}),
                ):
                    with self.subTest(unmocked_deep=route):
                        call = getattr(client, method)
                        resp = call(route) if body is None else call(route, json=body)
                        self.assertEqual(422, resp.status_code, resp.text)
                        self.assertEqual({"detail": "Saved script must contain a JSON array."}, resp.json())

            # Defense-in-depth: _call_repair_op maps RecursionError from repair ops to 422.
            book_sha = client.get("/api/scripts/book/repair/speakers/preview").json()["sha256"]
            with patch.object(scripts_library, "build_deterministic_repair", side_effect=RecursionError("deep")):
                r1 = client.post("/api/scripts/book/repair/deterministic/preview", json={"source_filename": "valid.txt"})
            with patch.object(scripts_library, "apply_speaker_selections", side_effect=RecursionError("deep")):
                r2 = client.post("/api/scripts/book/repair/speakers/apply", json={"expected_sha256": book_sha, "selections": []})
            with patch.object(scripts_library, "apply_content_selections", side_effect=RecursionError("deep")):
                r3 = client.post(
                    "/api/scripts/book/repair/content/apply",
                    json={"expected_sha256": book_sha, "front_matter_removals": [], "direction_changes": []},
                )
            for resp in (r1, r2, r3):
                self.assertEqual(422, resp.status_code, resp.text)
                self.assertEqual({"detail": "Saved script must contain a JSON array."}, resp.json())

            bad_utf8_rep = client.post(
                "/api/scripts/bad_utf8_str_repair/repair/deterministic/preview",
                json={"source_filename": "valid.txt"},
            )
            self.assertEqual(422, bad_utf8_rep.status_code, bad_utf8_rep.text)

            rep_hl = client.post(
                "/api/scripts/book/repair/deterministic/preview",
                json={"source_filename": "rep_hardlink.txt"},
            )
            self.assertEqual(409, rep_hl.status_code, rep_hl.text)
            self.assertEqual({"detail": "Source file identity requires inspection."}, rep_hl.json())

            ok = client.post(
                "/api/scripts/book/repair/deterministic/preview",
                json={"source_filename": "valid.txt"},
            )
            self.assertEqual(200, ok.status_code, ok.text)
            self.assertEqual(1, len(ok.json()["changes"]))

        with self._client(max_script_bytes=120) as client:
            rep_big = client.post(
                "/api/scripts/book/repair/deterministic/preview",
                json={"source_filename": "rep_big.txt"},
            )
            self.assertEqual(409, rep_big.status_code, rep_big.text)
            self.assertEqual({"detail": "Source file identity requires inspection."}, rep_big.json())

        sym_uploads = self.data_dir / "rep_sym_uploads"
        create_test_symlink_or_skip(sym_uploads, self.outside_dir)
        with self._client(uploads_dir=sym_uploads / "missing_child") as client:
            rep_sym_parent = client.post(
                "/api/scripts/book/repair/deterministic/preview",
                json={"source_filename": "valid.txt"},
            )
            self.assertEqual(409, rep_sym_parent.status_code, rep_sym_parent.text)
            self.assertEqual({"detail": "Source file identity requires inspection."}, rep_sym_parent.json())

    def test_load_script_refuses_unsafe_saved_metadata_without_hanging_or_mutating(self):
        self._write_saved_script("book", [_entry("Saved line.")])
        active_script = self.data_dir / "annotated_script.json"
        active_script.write_text(json.dumps([_entry("Active line.")]), encoding="utf-8")
        active_before = active_script.read_bytes()
        outside_meta = self.outside_dir / "outside.meta.json"
        outside_meta.write_text('{"book_id": "outside", "speech_date_order": "dmy"}', encoding="utf-8")

        def run_load(*, max_meta_bytes=None):
            with contextlib.ExitStack() as stack:
                for key, value in (
                    ("DATA_DIR", str(self.data_dir)),
                    ("SCRIPTS_DIR", str(self.scripts_dir)),
                    ("SCRIPT_PATH", str(active_script)),
                    ("VOICE_CONFIG_PATH", str(self.data_dir / "voice_config.json")),
                    ("CHUNKS_PATH", str(self.data_dir / "chunks.json")),
                    ("AUDIOBOOK_PATH", str(self.data_dir / "cloned_audiobook.mp3")),
                    ("M4B_PATH", str(self.data_dir / "audiobook.m4b")),
                ):
                    stack.enter_context(patch.object(scripts_library, key, value))
                if max_meta_bytes is not None:
                    stack.enter_context(
                        patch.object(scripts_library, "MAX_SCOPE_METADATA_BYTES", max_meta_bytes)
                    )
                stack.enter_context(patch.object(core, "DATA_DIR", str(self.data_dir)))
                stack.enter_context(patch.object(core, "SCRIPTS_DIR", str(self.scripts_dir)))
                stack.enter_context(
                    patch.object(
                        scripts_library,
                        "_saved_book_meta_path",
                        side_effect=lambda name: str(self.scripts_dir / f"{name}.meta.json"),
                    )
                )
                client = stack.enter_context(TestClient(self.api, raise_server_exceptions=False))
                return client.post("/api/scripts/load", json={"name": "book"})

        meta_path = self.scripts_dir / "book.meta.json"

        # Symlink outside SCRIPTS_DIR must never be opened via core.safe_load_json
        raw_meta_opens = []
        real_core_safe = core.safe_load_json

        def spy_core_safe(path, *args, **kwargs):
            if Path(path).name == "book.meta.json" and kwargs.get("content") is None:
                raw_meta_opens.append(str(path))
            return real_core_safe(path, *args, **kwargs)

        create_test_symlink_or_skip(meta_path, outside_meta)
        with patch.object(core, "safe_load_json", side_effect=spy_core_safe):
            resp = run_load()
        self.assertEqual([], raw_meta_opens)
        self.assertEqual(409, resp.status_code, resp.text)
        self.assertEqual(active_before, active_script.read_bytes())
        meta_path.unlink()

        # Dangling symlink and hardlink at .meta.json
        create_test_symlink_or_skip(meta_path, self.outside_dir / "absent.meta.json")
        resp = run_load()
        self.assertEqual(409, resp.status_code, resp.text)
        self.assertEqual(active_before, active_script.read_bytes())
        meta_path.unlink()

        os.link(outside_meta, meta_path)
        resp = run_load()
        self.assertEqual(409, resp.status_code, resp.text)
        self.assertEqual(active_before, active_script.read_bytes())
        meta_path.unlink()

        # Directory at .meta.json
        meta_path.mkdir()
        resp = run_load()
        self.assertEqual(409, resp.status_code, resp.text)
        self.assertEqual(active_before, active_script.read_bytes())
        meta_path.rmdir()

        # Oversized .meta.json beyond MAX_SCOPE_METADATA_BYTES
        meta_path.write_text(json.dumps({"book_id": "book", "note": "X" * 128}), encoding="utf-8")
        resp = run_load(max_meta_bytes=64)
        self.assertEqual(409, resp.status_code, resp.text)
        self.assertEqual(active_before, active_script.read_bytes())
        meta_path.unlink()

        # Deeply nested JSON (dict or non-dict list) inside .meta.json maps to 409 on all Pythons via _check_json_depth
        for deep_meta in (
            '{"book_id": "ok", "nested": ' + "[" * 100 + "0" + "]" * 100 + "}",
            "[" * 100 + "]" * 100,
            "[" * 2000 + "]" * 2000,
            '{"a":' * 100_000 + "0" + "}" * 100_000,
        ):
            with self.subTest(deep_meta_len=len(deep_meta)):
                meta_path.write_text(deep_meta, encoding="utf-8")
                resp = run_load()
                self.assertEqual(409, resp.status_code, resp.text)
                self.assertEqual(active_before, active_script.read_bytes())

        # Explicit RecursionError while parsing .meta.json maps to 409 on all Pythons
        meta_path.write_text('{"book_id": "ok"}', encoding="utf-8")
        with patch.object(scripts_library, "safe_load_json", side_effect=RecursionError("depth limit")):
            resp = run_load()
        self.assertEqual(409, resp.status_code, resp.text)
        self.assertEqual(active_before, active_script.read_bytes())

        # OSError while capturing .meta.json maps to 409 without leaking host paths or mutating active files
        real_capture = scripts_library.capture_scope_file

        def fail_meta_capture(root, rel, *args, **kwargs):
            if rel == "book.meta.json":
                raise PermissionError(errno.EACCES, "Permission denied", str(meta_path))
            return real_capture(root, rel, *args, **kwargs)

        with patch.object(scripts_library, "capture_scope_file", side_effect=fail_meta_capture):
            resp = run_load()
        self.assertEqual(409, resp.status_code, resp.text)
        self.assertEqual(active_before, active_script.read_bytes())
        self._assert_no_host_path(resp, "book.meta.json")
        meta_path.unlink()

        # FIFO at .meta.json must not deadlock _gpu_lock / book locks
        if hasattr(os, "mkfifo"):
            os.mkfifo(meta_path)
            outcome = {}

            def worker_call():
                outcome["response"] = run_load()

            worker = threading.Thread(target=worker_call, daemon=True)
            worker.start()
            worker.join(timeout=3.0)
            hung = worker.is_alive()
            _unblock_fifo_if_hung(meta_path, worker)
            self.assertFalse(hung, "load_script hung on .meta.json FIFO while holding locks")
            self.assertEqual(409, outcome["response"].status_code, outcome["response"].text)
            self.assertEqual(active_before, active_script.read_bytes())
            meta_path.unlink()

        # Valid .meta.json loads once via capture_scope_file and preserves book_id + date order.
        meta_path.write_text(json.dumps({"book_id": "saved-book-id", "speech_date_order": "dmy"}), encoding="utf-8")
        raw_valid_opens = []
        lib_raw_opens = []
        real_lib_safe = scripts_library.safe_load_json

        def spy_valid_safe(path, *args, **kwargs):
            if Path(path).name == "book.meta.json" and kwargs.get("content") is None:
                raw_valid_opens.append(str(path))
            return real_core_safe(path, *args, **kwargs)

        def spy_lib_safe(path, *args, **kwargs):
            if Path(path).name == "book.meta.json" and kwargs.get("content") is None:
                lib_raw_opens.append(str(path))
            return real_lib_safe(path, *args, **kwargs)

        with patch.object(core, "safe_load_json", side_effect=spy_valid_safe), \
             patch.object(scripts_library, "safe_load_json", side_effect=spy_lib_safe), \
             patch.object(scripts_library, "process_state", {}):
            resp = run_load()
        self.assertEqual(200, resp.status_code, resp.text)
        self.assertEqual([], raw_valid_opens)
        self.assertEqual([], lib_raw_opens)
        state = json.loads((self.data_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual("saved-book-id", state.get("active_book_id"))
        self.assertEqual("dmy", state.get("speech_date_order"))

        # Absent speech_date_order clears stale state.json entry, and non-dict / non-string / empty-sanitized book_id fall back to safe_name.
        for bad_meta in ("{", "[]", json.dumps({"book_id": 123}), json.dumps({"book_id": "..."})):
            with self.subTest(bad_meta=bad_meta):
                meta_path.write_text(bad_meta, encoding="utf-8")
                with patch.object(scripts_library, "process_state", {}):
                    resp = run_load()
                self.assertEqual(200, resp.status_code, resp.text)
                state = json.loads((self.data_dir / "state.json").read_text(encoding="utf-8"))
                self.assertNotIn("speech_date_order", state)
                self.assertEqual("book", state.get("active_book_id"))

        # Monkeypatching scripts_library._get_saved_book_id remains supported.
        meta_path.write_text('{"book_id": "ignored"}', encoding="utf-8")
        with patch.object(scripts_library, "_get_saved_book_id", return_value="patched-book-id"), \
             patch.object(scripts_library, "process_state", {}):
            resp = run_load()
        self.assertEqual(200, resp.status_code, resp.text)
        state = json.loads((self.data_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual("patched-book-id", state.get("active_book_id"))

    @given(outside_text=_OUTSIDE_TEXT)
    @example(outside_text="Outside secret prose that matches the saved script.")
    def test_property_source_symlink_never_leaks_outside_content(self, outside_text):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            scripts_dir = data_dir / "scripts"
            uploads_dir = data_dir / "uploads"
            outside_dir = root / "outside"
            for directory in (data_dir, scripts_dir, uploads_dir, outside_dir):
                directory.mkdir(parents=True, exist_ok=True)
            (scripts_dir / "book.json").write_text(
                json.dumps([_entry(outside_text)]), encoding="utf-8"
            )
            outside_file = outside_dir / "secret.txt"
            outside_file.write_text(outside_text, encoding="utf-8")
            create_test_symlink_or_skip(uploads_dir / "alias.txt", outside_file)

            with patch.object(scripts_library, "DATA_DIR", str(data_dir)), \
                 patch.object(scripts_library, "SCRIPTS_DIR", str(scripts_dir)), \
                 patch.object(scripts_library, "UPLOADS_DIR", str(uploads_dir)), \
                 TestClient(self.api, raise_server_exceptions=False) as client:
                response = client.post(
                    "/api/scripts/book/preflight",
                    json={"source_filename": "alias.txt"},
                )
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual({"detail": "Source file identity requires inspection."}, response.json())
            self.assertNotIn(str(outside_dir), response.text)

    @given(source_text=_VALID_SOURCE_TEXT)
    @example(source_text="The sage walked quietly.\r\nSecond line.")
    def test_property_valid_utf8_source_matches_audit_script_without_mutation(self, source_text):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            scripts_dir = data_dir / "scripts"
            uploads_dir = data_dir / "uploads"
            for directory in (data_dir, scripts_dir, uploads_dir):
                directory.mkdir(parents=True, exist_ok=True)
            entries = [_entry("The sage walked quietly.")]
            script_path = scripts_dir / "book.json"
            source_path = uploads_dir / "source.txt"
            script_bytes = json.dumps(entries).encode("utf-8")
            source_bytes = source_text.encode("utf-8")
            script_path.write_bytes(script_bytes)
            source_path.write_bytes(source_bytes)

            with patch.object(scripts_library, "DATA_DIR", str(data_dir)), \
                 patch.object(scripts_library, "SCRIPTS_DIR", str(scripts_dir)), \
                 patch.object(scripts_library, "UPLOADS_DIR", str(uploads_dir)), \
                 TestClient(self.api, raise_server_exceptions=False) as client:
                response = client.post(
                    "/api/scripts/book/preflight",
                    json={"source_filename": "source.txt"},
                )
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(audit_script(entries, source_text, is_generic_speaker), response.json())
            self.assertEqual(script_bytes, script_path.read_bytes())
            self.assertEqual(source_bytes, source_path.read_bytes())


if __name__ == "__main__":
    unittest.main()
