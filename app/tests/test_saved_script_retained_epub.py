"""A loaded saved script reaches the retained EPUB uploaded with its TXT (#2349).

The retained original EPUB is stored beside the extracted TXT in the upload
folder. Loading a saved script makes that script the selected source, so a
lookup that only checks beside the source misses the upload folder entirely
and read-aloud export wrongly reported the retained bytes as missing.

Also pins the shared verified lookup used by the build and both Editor sites
(#2355): the binding only supplies a candidate, the origin/receipt hash gates
its bytes, and the recovery text is accurate for both source kinds.
"""
import asyncio
import contextlib
import hashlib
import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI, HTTPException
from pydub import AudioSegment

import core
import epub_readaloud
import readalong_export
import talhand_export_builders
import talhand_retained_source
from tests.refactor_patch_helpers import patch_family
from project import ProjectManager
from routers import editor
from routers import script as script_router
from routers import scripts_library
from tests.test_readalong_r4 import _make_source_epub_nested
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.refactor_patch_helpers import get_editor_family, patch_family
from tests.refactor_patch_helpers import patch_target

CHAPTER_TEXTS = ["Chapter One", "Hello synthetic world.", "Second paragraph here.",
                 "Quoted line here.", "First list item."]


class SavedScriptRetainedEpubTests(unittest.TestCase):
    def test_loaded_saved_script_reaches_the_uploaded_retained_epub(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)
            self.assertTrue((root / "readaloud.epub").exists())
            receipt = json.loads((root / "readaloud.receipt.json").read_text())
            self.assertEqual(hashlib.sha256(epub_bytes).hexdigest(),
                             receipt["retained_epub_sha256"])

    def test_missing_retained_bytes_without_a_binding_offers_only_the_restore(self):
        """A save with no source binding cannot recover through a re-upload.

        `save` without an active root binding writes no
        `.selection_binding.json`; the upload route then refuses the same
        chain and leaves the selection pending (#2355 L1). The advice must be
        the restore that actually works, and following it must rebuild.
        """
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.assertEqual([], list((Path(core.SCRIPTS_DIR)).glob(
                "*.selection_binding.json")))
            retained = self.only_retained_upload(root)
            kept = retained.read_bytes()
            retained.unlink()
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("Retained EPUB bytes are missing", message)
            self.assertIn(".source.epub", message)
            self.assertIn("recorded EPUB origin", message)
            self.assertIn("source's folder or the upload folder", message)
            self.assertIn("The saved book has no original-source binding", message)
            self.assertIn("re-uploading the EPUB cannot reattach this saved book",
                          message)
            self.assertIn("Restore the original EPUB there as a matching "
                          "'.source.epub' file", message)
            self.assertNotIn("re-upload the byte-identical EPUB", message)
            self.assertNotIn("keeps rendered audio", message)
            # Follow the advice this message gives: restore the retained bytes.
            retained.write_bytes(kept)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)

    def test_missing_retained_bytes_with_a_verified_binding_offers_the_reupload(self):
        """A verified binding makes the byte-identical re-upload true (#2354).

        The re-upload behaviour (same book, all rendered rows kept) is pinned
        end to end in test_saved_book_source_reselection's reporter flow; here
        the restore half of the same message is followed to a green build.
        """
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            retained = self.only_retained_upload(root)
            kept = retained.read_bytes()
            retained.unlink()
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("Retained EPUB bytes are missing", message)
            self.assertIn("re-upload the byte-identical EPUB", message)
            self.assertIn("keeps rendered audio when the saved script is unchanged",
                          message)
            self.assertIn("becomes the selected source instead of the saved script",
                          message)
            self.assertIn("different edition starts a new book and resets rendered audio",
                          message)
            self.assertNotIn("Do not re-import the book", message)
            self.assertNotIn("retained-upload list", message)
            retained.write_bytes(kept)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)

    def test_different_retained_epub_is_not_mistaken_for_this_origin(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            uploads = Path(core.UPLOADS_DIR)
            for path in uploads.glob("*.source.epub"):
                path.unlink()
            (uploads / "other.source.epub").write_bytes(b"unrelated synthetic bytes")
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("Retained EPUB bytes are missing", message)

    def test_duplicate_identical_retained_epubs_still_refuse_ambiguity(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            uploads = Path(core.UPLOADS_DIR)
            for path in uploads.glob("*.source.epub"):
                path.unlink()
            (uploads / "one.source.epub").write_bytes(epub_bytes)
            (uploads / "two.source.epub").write_bytes(epub_bytes)
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("Multiple retained EPUB", message)

    def test_binding_named_canonical_epub_wins_over_an_identical_duplicate(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            uploads = Path(core.UPLOADS_DIR)
            canonical = self.only_retained_upload(root)
            self.assertEqual(epub_bytes, canonical.read_bytes())
            # Identical bytes that the old upload scan could not disambiguate.
            (uploads / "one.source.epub").write_bytes(epub_bytes)
            self.render_chunks(root)
            import project_scope_files
            from script_selection_binding import BINDING_NAME
            with patch.object(project_scope_files, "capture_scope_file",
                              wraps=project_scope_files.capture_scope_file) as capture, \
                    patch_family((readalong_export, talhand_retained_source),
                                 "get_retained_epub_candidate_path",
                                 side_effect=AssertionError(
                                     "a verified binding hit must not scan uploads")):
                ok, message = readalong_export.build_epub_export(
                    ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)
            self.assertEqual(1, sum(call.args[1] == BINDING_NAME for call in capture.call_args_list))
            receipt = json.loads((root / "readaloud.receipt.json").read_text())
            self.assertEqual(hashlib.sha256(epub_bytes).hexdigest(),
                             receipt["retained_epub_sha256"])

    def test_binding_canonical_with_wrong_bytes_still_scans_for_the_match(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            canonical = self.only_retained_upload(root)
            canonical.write_bytes(b"replaced canonical bytes")
            (Path(core.UPLOADS_DIR) / "renamed.source.epub").write_bytes(epub_bytes)
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)
            receipt = json.loads((root / "readaloud.receipt.json").read_text())
            self.assertEqual(hashlib.sha256(epub_bytes).hexdigest(),
                             receipt["retained_epub_sha256"])

    def test_stale_active_digest_keeps_the_canonical_retained_epub(self):
        """A stale active digest refuses reattachment, not the canonical build.

        Re-serialize the saved script and refresh its saved binding and
        publication companion, leaving only the root active binding stale. The
        saved chain verifies, so with a byte-identical duplicate retained file
        present the canonical EPUB must still be used and the receipt must hash
        the same bytes (#2419 review).
        """
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            self.refresh_saved_companions(root, saved)
            state, missing = talhand_retained_source._saved_book_reattachment_state(
                str(root), str(saved))
            self.assertEqual(("active_changed_source", False), (state, missing))
            uploads = Path(core.UPLOADS_DIR)
            canonical = self.only_retained_upload(root)
            (uploads / "duplicate.source.epub").write_bytes(epub_bytes)
            self.render_chunks(root)
            from script_selection_binding import resolve_saved_book_reattachment as real
            walks = []

            def counted(*args, **kwargs):
                walks.append((args, kwargs))
                return real(*args, **kwargs)

            import script_selection_binding as selection
            with patch.object(selection, "_read_active_selection_binding",
                              wraps=selection._read_active_selection_binding) as active_read, \
                    patch("script_selection_binding.resolve_saved_book_reattachment",
                          side_effect=counted), \
                    patch_family((readalong_export, talhand_retained_source),
                                 "get_retained_epub_candidate_path",
                                 side_effect=AssertionError(
                                     "a verified saved chain must not scan uploads")):
                ok, message = readalong_export.build_epub_export(
                    ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)
            active_read.assert_called_once()
            self.assertEqual(1, len(walks), "the shared chain walk must run once")
            receipt = json.loads((root / "readaloud.receipt.json").read_text())
            self.assertEqual(hashlib.sha256(epub_bytes).hexdigest(),
                             receipt["retained_epub_sha256"])
            self.assertTrue(canonical.exists())

    def test_uploads_fallback_still_works_without_a_binding(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.assertEqual([], list(Path(core.SCRIPTS_DIR).glob(
                "*.selection_binding.json")))
            canonical = self.only_retained_upload(root)
            canonical.rename(canonical.with_name("renamed.source.epub"))
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)
            receipt = json.loads((root / "readaloud.receipt.json").read_text())
            self.assertEqual(hashlib.sha256(epub_bytes).hexdigest(),
                             receipt["retained_epub_sha256"])

    def test_damaged_or_changed_chain_falls_back_without_matching_unrelated_bytes(self):
        for damage in ("binding", "source"):
            with self.subTest(damage=damage), self.fixture() as (root, api, epub_bytes):
                self.upload_and_load(api, root, epub_bytes)
                self.bind_saved_script(root)
                uploads = Path(core.UPLOADS_DIR)
                if damage == "binding":
                    (Path(core.SCRIPTS_DIR) / "Saved.selection_binding.json").write_bytes(
                        b"{not a valid binding")
                else:
                    next(uploads.glob("*.txt")).write_bytes(b"changed extracted text")
                (uploads / "unrelated.source.epub").write_bytes(b"unrelated bytes")
                self.render_chunks(root)
                ok, message = readalong_export.build_epub_export(
                    ProjectManager(str(root)), lambda: False)
                self.assertTrue(ok, message)
                receipt = json.loads((root / "readaloud.receipt.json").read_text())
                self.assertEqual(hashlib.sha256(epub_bytes).hexdigest(),
                                 receipt["retained_epub_sha256"])

    # --- shared reattachment walk (#2419) --------------------------------

    def test_message_builder_uses_the_active_script_digest_like_the_upload_route(self):
        """A stale active digest is refused by the message builder, not the bytes.

        The saved script is re-serialized and its saved binding and publication
        companion are refreshed, so the saved chain verifies. Only the root
        active binding still records the earlier bytes. The upload route refuses
        that reattachment; the message must name the active binding and offer no
        re-upload (#2419).
        """
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            self.refresh_saved_companions(root, saved)
            origin, state, missing = talhand_retained_source._saved_book_origin_state(
                str(root), str(saved))
            self.assertIsNotNone(origin)
            self.assertEqual(("active_changed_source", False), (state, missing))
            message = talhand_retained_source._retained_epub_missing_message(
                str(saved), str(core.UPLOADS_DIR), state, source_file_missing=missing)
            self.assertIn("The active book was loaded from an earlier copy of the "
                          "saved script", message)
            self.assertIn("re-uploading the EPUB cannot reattach this saved book", message)
            self.assertNotIn("re-upload the byte-identical EPUB", message)
            self.assertNotIn("keeps rendered audio", message)

    def test_stale_active_digest_without_retained_bytes_names_the_active_binding(self):
        """Retained-file availability is separate from reattachment advice.

        The saved chain verifies but the active digest is stale. While the
        retained file exists the build succeeds; once it is removed the refusal
        names the active binding and offers no re-upload. Restoring the file
        rebuilds, proving the two states are distinct (#2419 review).
        """
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            self.refresh_saved_companions(root, saved)
            retained = self.only_retained_upload(root)
            kept = retained.read_bytes()
            retained.unlink()
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("Retained EPUB bytes are missing", message)
            self.assertIn("The active book was loaded from an earlier copy of the "
                          "saved script", message)
            self.assertNotIn("re-upload the byte-identical EPUB", message)
            self.assertNotIn("keeps rendered audio", message)
            retained.write_bytes(kept)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)

    def test_unchanged_active_script_reattaches_and_keeps_rendered_audio(self):
        """Control: the unchanged script still earns the byte-identical re-upload.

        The recovery text offers the re-upload and the real upload route
        reattaches the saved book, restores the retained EPUB and keeps every
        rendered row. The final EPUB is rebuilt from the restored bytes and its
        receipt hashes the same file (#2529 control).
        """
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            before = json.loads((root / "state.json").read_text())
            chunks = json.loads((root / "chunks.json").read_text())
            retained = self.only_retained_upload(root)
            kept = retained.read_bytes()
            retained.unlink()
            state, missing = talhand_retained_source._saved_book_reattachment_state(
                str(root), before["input_file_path"])
            self.assertEqual(("verified", False), (state, missing))
            message = talhand_retained_source._retained_epub_missing_message(
                str(before["input_file_path"]), str(core.UPLOADS_DIR), state,
                source_file_missing=missing)
            self.assertIn("re-upload the byte-identical EPUB", message)
            self.assertIn("keeps rendered audio", message)
            response = self.post_upload(api, "Synthetic.epub", epub_bytes,
                                        select_active=True)
            self.assertEqual(200, response.status_code, response.text)
            self.assertTrue(response.json().get("reused"))
            after = json.loads((root / "state.json").read_text())
            self.assertNotIn("script_selection_pending", after)
            self.assertEqual(before["active_book_id"], after["active_book_id"])
            self.assertEqual(chunks, json.loads((root / "chunks.json").read_text()))
            self.assertEqual([], list(root.glob("chunks.json.stale-*")))
            self.assertEqual(kept, retained.read_bytes())
            ok, built = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, built)
            receipt = json.loads((root / "readaloud.receipt.json").read_text())
            self.assertEqual(hashlib.sha256(epub_bytes).hexdigest(),
                             receipt["retained_epub_sha256"])
            self.assertEqual(
                hashlib.sha256((root / "readaloud.epub").read_bytes()).hexdigest(),
                receipt["epub_sha256"])

    def test_unpublished_active_script_edit_withholds_the_reupload_like_the_route(self):
        """An edited active script is not offered a re-upload the route refuses.

        The Editor can leave ``annotated_script.json`` changed without
        publishing a new binding. The saved chain and the active binding's
        recorded source digest still verify, so the old recovery text offered
        the byte-identical re-upload and its audio guarantee. The upload route
        then refuses the rebind and retires the rendered rows. The message must
        name the active script instead and offer no re-upload (#2529).
        """
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            before = json.loads((root / "state.json").read_text())
            saved = Path(before["input_file_path"])
            self.edit_active_script(root)
            self.only_retained_upload(root).unlink()
            from script_selection_binding import resolve_saved_book_reattachment as real
            walks = []

            def counted(*args, **kwargs):
                walks.append((args, kwargs))
                return real(*args, **kwargs)

            with patch("script_selection_binding.resolve_saved_book_reattachment",
                       side_effect=counted):
                origin, state, missing = talhand_retained_source._saved_book_origin_state(
                    str(root), str(saved))
            self.assertIsNotNone(origin)
            self.assertEqual(("active_changed_script", False), (state, missing))
            self.assertEqual(1, len(walks), "the shared chain walk must run once")
            message = talhand_retained_source._retained_epub_missing_message(
                str(saved), str(core.UPLOADS_DIR), state, source_file_missing=missing)
            self.assertIn("script has unpublished changes", message)
            self.assertNotIn("re-upload the byte-identical EPUB", message)
            self.assertNotIn("keeps rendered audio", message)
            self.assertNotIn("The saved book's source binding", message)
            ok, built = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("script has unpublished changes", built)
            self.assertNotIn("re-upload the byte-identical EPUB", built)
            # The route makes the same decision: no rebind, rows retired.
            response = self.post_upload(api, "Synthetic.epub", epub_bytes,
                                        select_active=True)
            self.assertEqual(200, response.status_code, response.text)
            after = json.loads((root / "state.json").read_text())
            self.assertTrue(after.get("script_selection_pending"))
            self.assertNotEqual(before["input_file_path"], after["input_file_path"])
            self.assertFalse((root / "chunks.json").exists())
            self.assertEqual(1, len(list(root.glob("chunks.json.stale-*"))))

    def test_active_selection_drift_withholds_the_reupload_and_route_refuses(self):
        cases = (
            ("book_generation", "generation-drift", "active_changed_token",
             "earlier book generation"),
            ("script_selection_pending", True, "active_pending_selection",
             "The active book is waiting for a published script"),
        )
        for field, value, refusal, reason in cases:
            with self.subTest(field=field), self.fixture() as (root, api, epub_bytes):
                self.upload_and_load(api, root, epub_bytes)
                self.bind_saved_script(root)
                self.render_chunks(root)
                drifted = json.loads((root / "state.json").read_text())
                saved = drifted["input_file_path"]
                self.only_retained_upload(root).unlink()
                drifted[field] = value
                (root / "state.json").write_text(json.dumps(drifted))
                origin, state, missing = talhand_retained_source._saved_book_origin_state(
                    str(root), saved)
                self.assertIsNotNone(origin)
                self.assertEqual((refusal, False), (state, missing))
                message = talhand_retained_source._retained_epub_missing_message(
                    saved, str(core.UPLOADS_DIR), state, source_file_missing=missing)
                self.assertIn(reason, message)
                self.assertNotIn("re-upload the byte-identical EPUB", message)
                response = self.post_upload(api, "Synthetic.epub", epub_bytes,
                                            select_active=True)
                self.assertEqual(200, response.status_code, response.text)
                after = json.loads((root / "state.json").read_text())
                self.assertTrue(after.get("script_selection_pending"))
                self.assertFalse((root / "chunks.json").exists())
                self.assertEqual(1, len(list(root.glob("chunks.json.stale-*"))))

    def test_missing_or_malformed_active_state_withholds_reupload(self):
        for contents in (None, b"{"):
            with self.subTest(contents=contents), self.fixture() as (root, api, epub_bytes):
                self.upload_and_load(api, root, epub_bytes)
                self.bind_saved_script(root)
                self.render_chunks(root)
                state_file = root / "state.json"
                state_bytes = state_file.read_bytes()
                saved = json.loads(state_bytes)["input_file_path"]
                if contents is None:
                    state_file.unlink()
                else:
                    state_file.write_bytes(contents)
                retained = self.only_retained_upload(root)
                retained_bytes = retained.read_bytes()
                retained.unlink()

                origin, state, missing = talhand_retained_source._saved_book_origin_state(
                    str(root), saved)
                self.assertIsNotNone(origin)
                self.assertEqual(("active_unverifiable_state", False), (state, missing))
                message = talhand_retained_source._retained_epub_missing_message(
                    saved, str(core.UPLOADS_DIR), state, source_file_missing=missing)
                self.assertIn("selection state cannot be verified", message)
                self.assertIn("Restore the active book's 'state.json' "
                              "from a matching backup", message)
                self.assertNotIn("re-upload the byte-identical EPUB", message)
                retained.write_bytes(retained_bytes)
                ok, message = readalong_export.build_epub_export(
                    ProjectManager(str(root)), lambda: False)
                self.assertFalse(ok, message)
                self.assertIn("Restore the active book's 'state.json' "
                              "from a matching backup", message)
                self.assertNotIn("re-upload", message)
                self.assertFalse((root / "readaloud.epub").exists())
                self.assertFalse((root / "readaloud.receipt.json").exists())
                state_file.write_bytes(state_bytes)
                ok, message = readalong_export.build_epub_export(
                    ProjectManager(str(root)), lambda: False)
                self.assertTrue(ok, message)

    def test_editor_refuses_malformed_state_with_restore_advice(self):
        async def check_routes(api):
            transport = httpx.ASGITransport(app=api, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://fixture") as client:
                for response in (await client.get("/api/editor/integrity"),
                                 await client.post("/api/readaloud_epub")):
                    self.assertEqual(409, response.status_code, response.text)
                    detail = response.json()["detail"]
                    self.assertIn("Restore the active book's 'state.json' from a matching backup",
                                  detail)
                    self.assertNotIn("re-upload", detail)

        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            self.build_readaloud(root)
            api.include_router(editor.router)
            state = root / "state.json"
            files = [state, root / "chunks.json", self.only_retained_upload(root),
                     root / "readaloud.epub", root / "readaloud.receipt.json",
                     *root.rglob("*.wav")]
            with self.editor_data_dir(root), patch_family(get_editor_family(), "SCRIPT_PATH",
                                                        str(root / "annotated_script.json")):
                for contents in (b"{", b'{"active_book_id":"one","active_book_id":"two"}'):
                    with self.subTest(contents=contents):
                        state.write_bytes(contents)
                        before = [path.read_bytes() for path in files]
                        asyncio.run(check_routes(api))
                        self.assertEqual(before, [path.read_bytes() for path in files])

    def test_active_script_requires_both_published_proofs_to_reattach(self):
        from script_selection_binding import BINDING_NAME

        for changed in ("bytes", "entries"):
            with self.subTest(changed=changed), self.fixture() as (root, api, epub_bytes):
                self.upload_and_load(api, root, epub_bytes)
                self.bind_saved_script(root)
                self.render_chunks(root)
                state_file = root / "state.json"
                saved = json.loads(state_file.read_text())["input_file_path"]
                if changed == "bytes":
                    # Formatting changes the byte digest without changing entries.
                    script = root / "annotated_script.json"
                    script.write_bytes(script.read_bytes() + b"\n")
                else:
                    # Stale entry proof with the published script bytes untouched.
                    binding_file = root / BINDING_NAME
                    binding = json.loads(binding_file.read_text())
                    binding["published_entries_sha256"] = "0" * 64
                    binding_file.write_text(json.dumps(binding))
                self.only_retained_upload(root).unlink()

                self.assertEqual(
                    ("active_changed_script", False),
                    talhand_retained_source._saved_book_reattachment_state(str(root), saved))
                response = self.post_upload(api, "Synthetic.epub", epub_bytes,
                                            select_active=True)
                self.assertEqual(200, response.status_code, response.text)
                self.assertTrue(json.loads(state_file.read_text())["script_selection_pending"])
                self.assertFalse((root / "chunks.json").exists())

    def test_missing_or_damaged_active_script_names_the_script_in_guidance(self):
        cases = (
            (None, "active_missing_script", "has no published script"),
            (b"{", "active_damaged_script", "published script cannot be read or validated"),
        )
        for raw, refusal, reason in cases:
            with self.subTest(refusal=refusal), self.fixture() as (root, api, epub_bytes):
                self.upload_and_load(api, root, epub_bytes)
                self.bind_saved_script(root)
                self.render_chunks(root)
                state_file = root / "state.json"
                saved = json.loads(state_file.read_text())["input_file_path"]
                script = root / "annotated_script.json"
                if raw is None:
                    script.unlink()
                else:
                    script.write_bytes(raw)
                self.only_retained_upload(root).unlink()
                state, missing = talhand_retained_source._saved_book_reattachment_state(
                    str(root), saved)
                self.assertEqual((refusal, False), (state, missing))
                message = talhand_retained_source._retained_epub_missing_message(
                    saved, str(core.UPLOADS_DIR), state, source_file_missing=missing)
                self.assertIn(reason, message)
                self.assertNotIn("re-upload the byte-identical EPUB", message)
                response = self.post_upload(api, "Synthetic.epub", epub_bytes,
                                            select_active=True)
                self.assertEqual(200, response.status_code, response.text)
                self.assertTrue(json.loads(state_file.read_text()).get(
                    "script_selection_pending"))
                self.assertFalse((root / "chunks.json").exists())

    def test_active_script_io_error_stops_upload_before_changing_progress(self):
        import project_scope_files
        real_capture = project_scope_files.capture_scope_file

        def capture(capture_root, relative, **kwargs):
            if relative == "annotated_script.json":
                raise OSError("simulated active script read failure")
            return real_capture(capture_root, relative, **kwargs)

        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            state_file = root / "state.json"
            before = state_file.read_bytes()
            chunks = (root / "chunks.json").read_bytes()
            saved = json.loads(before)["input_file_path"]
            with patch.object(project_scope_files, "capture_scope_file", new=capture):
                self.assertEqual(("active_damaged_script", False),
                                 talhand_retained_source._saved_book_reattachment_state(str(root), saved))
                response = self.post_upload(api, "Synthetic.epub", epub_bytes,
                                            select_active=True)
                self.assertEqual(500, response.status_code, response.text)
            self.assertEqual(before, state_file.read_bytes())
            self.assertEqual(chunks, (root / "chunks.json").read_bytes())
            self.assertEqual([], list(root.glob("chunks.json.stale-*")))

    def test_active_binding_path_drift_withholds_the_reupload_and_route_refuses(self):
        """An active binding naming another saved book cannot rebind, so do not offer it."""
        from script_selection_binding import SavedSourceResolutionError, get_active_reattachment_digest
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            before = json.loads((root / "state.json").read_text())
            saved = Path(before["input_file_path"])
            binding_path = Path(core.SCRIPTS_DIR) / (saved.stem + ".selection_binding.json")
            other = Path(core.SCRIPTS_DIR) / "Other.json"
            other.write_bytes(saved.read_bytes())
            (Path(core.SCRIPTS_DIR) / "Other.selection_binding.json").write_bytes(
                binding_path.read_bytes())
            drifted = json.loads((root / "state.json").read_text())
            drifted["input_file_path"] = str(other)
            (root / "state.json").write_text(json.dumps(drifted))
            self.only_retained_upload(root).unlink()
            with self.assertRaisesRegex(SavedSourceResolutionError, "different saved script"):
                get_active_reattachment_digest(root, str(other))
            with self.assertLogs("script_selection_binding", level="DEBUG") as logs:
                origin, state, missing = talhand_retained_source._saved_book_origin_state(
                    str(root), str(other))
            self.assertTrue(any("different saved script" in line for line in logs.output))
            self.assertIsNotNone(origin)
            self.assertEqual(("active_damaged_binding", False), (state, missing))
            message = talhand_retained_source._retained_epub_missing_message(
                str(other), str(core.UPLOADS_DIR), state, source_file_missing=missing)
            self.assertIn("The active book's source binding is damaged", message)
            self.assertNotIn("re-upload the byte-identical EPUB", message)
            response = self.post_upload(api, "Synthetic.epub", epub_bytes,
                                        select_active=True)
            self.assertEqual(200, response.status_code, response.text)
            after = json.loads((root / "state.json").read_text())
            self.assertTrue(after.get("script_selection_pending"))
            self.assertFalse((root / "chunks.json").exists())
            self.assertEqual(1, len(list(root.glob("chunks.json.stale-*"))))

    def test_active_digest_accepts_the_chain_resolvers_path_inputs(self):
        from script_selection_binding import (get_active_reattachment_digest,
                                              get_active_saved_script_digest)
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            digest = hashlib.sha256(saved.read_bytes()).hexdigest()
            for reader in (get_active_reattachment_digest, get_active_saved_script_digest):
                with self.subTest(reader=reader.__name__):
                    self.assertEqual(digest, reader(root, saved))
                    self.assertEqual(digest, reader(str(root), str(saved)))

    def test_saved_chain_refusal_takes_precedence_over_active_target_drift(self):
        from script_selection_binding import SavedSourceResolutionError, get_active_saved_script_digest
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            other = saved.with_name("Other.json")
            other.write_bytes(saved.read_bytes())
            with self.assertRaisesRegex(SavedSourceResolutionError, "different saved script"):
                get_active_saved_script_digest(root, str(other))
            self.assertEqual((None, "missing_binding", False),
                             talhand_retained_source._saved_book_origin_state(str(root), str(other)))
            other.with_suffix(".selection_binding.json").write_bytes(b"{")
            self.assertEqual((None, "damaged_binding", False),
                             talhand_retained_source._saved_book_origin_state(str(root), str(other)))

    def test_active_selection_reads_poll_cancellation(self):
        """Cancellation during either active read aborts before any fallback."""
        import project_scope_files
        from audio_generation_owner import AudioGenerationCancelled
        real_capture = project_scope_files.capture_scope_file
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = json.loads((root / "state.json").read_text())["input_file_path"]
            for target in ("state.json", "annotated_script.json"):
                with self.subTest(target=target):
                    reads = []
                    target_polls = []

                    def capture(capture_root, relative, **kwargs):
                        reads.append(Path(relative).name)
                        return real_capture(capture_root, relative, **kwargs)

                    def cancel():
                        if reads and reads[-1] == target:
                            target_polls.append(target)
                            return len(target_polls) == 2
                        return False

                    with patch.object(project_scope_files, "capture_scope_file", new=capture):
                        with self.assertRaises(AudioGenerationCancelled):
                            talhand_retained_source._saved_book_origin_state(
                                str(root), saved, cancel_check=cancel)
                    self.assertEqual(target, reads[-1])
                    self.assertEqual([target, target], target_polls)

    def test_unreadable_reattachment_walk_stays_unverifiable_and_offers_no_reupload(self):
        """An unexpected read failure fails closed; a mutant to 'verified' dies."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            uploads = root / "uploads"
            uploads.mkdir()
            scripts = root / "scripts"
            scripts.mkdir()
            source = uploads / "book.txt"
            source.write_text("synthetic source text")
            saved = scripts / "Saved.json"
            saved.write_text(json.dumps(
                [{"speaker": "A", "text": "synthetic source text"}]))
            from book_state_transaction import get_book_operation_token
            from script_selection_binding import (BINDING_NAME,
                                                  make_script_selection_binding)
            token = get_book_operation_token(str(root))
            (scripts / "Saved.selection_binding.json").write_text(json.dumps(
                make_script_selection_binding(
                    token, hashlib.sha256(source.read_bytes()).hexdigest(),
                    saved.read_bytes(), source_path=str(source))))
            (root / BINDING_NAME).write_text(json.dumps(
                make_script_selection_binding(
                    token, hashlib.sha256(saved.read_bytes()).hexdigest(),
                    saved.read_bytes(), source_path=str(saved))))
            with patch("script_selection_binding.resolve_saved_book_reattachment",
                       side_effect=OSError("simulated EIO")):
                with self.assertLogs("readalong_export", level="DEBUG") as logs:
                    state, missing = talhand_retained_source._saved_book_reattachment_state(
                        str(root), str(saved))
            self.assertEqual(("unverifiable", False), (state, missing))
            self.assertIn("OSError", "\n".join(logs.output))
            message = talhand_retained_source._retained_epub_missing_message(
                str(saved), str(uploads), state, source_file_missing=missing)
            self.assertIn("cannot be verified", message)
            self.assertNotIn("re-upload the byte-identical", message)
            self.assertNotIn("keeps rendered audio", message)

    def test_fallback_walks_the_saved_chain_once(self):
        """A missing retained file resolves the shared chain once (#2419)."""
        from script_selection_binding import resolve_saved_book_reattachment as real
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            source = json.loads((root / "state.json").read_text())["input_file_path"]
            self.only_retained_upload(root).unlink()
            calls = []

            def counted(*args, **kwargs):
                calls.append((args, kwargs))
                return real(*args, **kwargs)

            with patch("script_selection_binding.resolve_saved_book_reattachment",
                       side_effect=counted):
                with self.assertRaises(ValueError):
                    readalong_export.get_verified_retained_epub(
                        source, {hashlib.sha256(epub_bytes).hexdigest()},
                        lambda: False, data_dir=str(root),
                        uploads_dir=str(core.UPLOADS_DIR))
            self.assertEqual(1, len(calls))

    def test_saved_script_check_accepts_path_and_string_alike(self):
        """One saved-script predicate serves the locator and the message builder."""
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            as_text = talhand_retained_source._saved_book_reattachment_state(
                str(root), str(saved))
            as_path = talhand_retained_source._saved_book_reattachment_state(
                str(root), saved)
            self.assertEqual(("verified", False), as_text)
            self.assertEqual(as_text, as_path)

    def test_missing_active_binding_keeps_the_route_refusal_but_still_locates(self):
        """The saved chain may locate bytes, but the route still refuses.

        Without the active binding the upload route cannot reattach the saved
        book, so the recovery text must not offer a re-upload even though the
        saved binding still finds the retained file for the build. The wording
        must name the active binding, not the intact saved companion (#2419).
        """
        from script_selection_binding import BINDING_NAME
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            (root / BINDING_NAME).unlink()
            origin, state, missing = talhand_retained_source._saved_book_origin_state(
                str(root), str(saved))
            self.assertIsNotNone(origin)
            self.assertEqual(("active_missing_binding", False), (state, missing))
            message = talhand_retained_source._retained_epub_missing_message(
                str(saved), str(core.UPLOADS_DIR), state, source_file_missing=missing)
            self.assertIn("The active book has no original-source binding", message)
            self.assertNotIn("The saved book has no original-source binding", message)
            self.assertNotIn("re-upload the byte-identical", message)
            path, content = readalong_export.get_verified_retained_epub(
                str(saved), {hashlib.sha256(epub_bytes).hexdigest()},
                lambda: False, data_dir=str(root),
                uploads_dir=str(core.UPLOADS_DIR), read_bytes=True)
            self.assertEqual(epub_bytes, content)
            self.assertTrue(path.endswith(".source.epub"))

    def test_malformed_active_binding_names_that_binding_and_still_locates(self):
        """A malformed root binding is the active one, not the saved companion."""
        from script_selection_binding import BINDING_NAME
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            (root / BINDING_NAME).write_bytes(b"{not a valid binding")
            origin, state, missing = talhand_retained_source._saved_book_origin_state(
                str(root), str(saved))
            self.assertIsNotNone(origin)
            self.assertEqual(("active_damaged_binding", False), (state, missing))
            message = talhand_retained_source._retained_epub_missing_message(
                str(saved), str(core.UPLOADS_DIR), state, source_file_missing=missing)
            self.assertIn("The active book's source binding is damaged", message)
            self.assertNotIn("The saved book's source binding is damaged", message)
            self.assertNotIn("re-upload the byte-identical", message)
            _path, content = readalong_export.get_verified_retained_epub(
                str(saved), {hashlib.sha256(epub_bytes).hexdigest()},
                lambda: False, data_dir=str(root),
                uploads_dir=str(core.UPLOADS_DIR), read_bytes=True)
            self.assertEqual(epub_bytes, content)

    def test_unreadable_active_binding_names_that_binding_and_still_locates(self):
        """An EIO reading the root binding is reported as that read, not the chain."""
        import project_scope_files
        from script_selection_binding import BINDING_NAME
        real_capture = project_scope_files.capture_scope_file

        def capture(capture_root, relative, **kwargs):
            if Path(relative).name == BINDING_NAME:
                raise OSError("simulated EIO reading the active binding")
            return real_capture(capture_root, relative, **kwargs)

        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            with patch.object(project_scope_files, "capture_scope_file", new=capture):
                origin, state, missing = talhand_retained_source._saved_book_origin_state(
                    str(root), str(saved))
            self.assertIsNotNone(origin)
            self.assertEqual(("active_damaged_binding", False), (state, missing))
            message = talhand_retained_source._retained_epub_missing_message(
                str(saved), str(core.UPLOADS_DIR), state, source_file_missing=missing)
            self.assertIn("The active book's source binding is damaged", message)
            self.assertNotIn("The saved book's source binding is damaged", message)
            self.assertNotIn("re-upload the byte-identical", message)
            _path, content = readalong_export.get_verified_retained_epub(
                str(saved), {hashlib.sha256(epub_bytes).hexdigest()},
                lambda: False, data_dir=str(root),
                uploads_dir=str(core.UPLOADS_DIR), read_bytes=True)
            self.assertEqual(epub_bytes, content)

    def test_saved_companion_failures_keep_the_saved_book_wording(self):
        """A broken saved binding is still named as the saved book's (#2419)."""
        from script_selection_binding import BINDING_NAME
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            self.only_retained_upload(root).unlink()
            saved_binding = Path(core.SCRIPTS_DIR) / (saved.stem + ".selection_binding.json")
            for damage, expected, wording in (
                    ("missing", "missing_binding",
                     "The saved book has no original-source binding"),
                    ("malformed", "damaged_binding",
                     "The saved book's source binding is damaged")):
                with self.subTest(damage=damage):
                    kept = saved_binding.read_bytes()
                    if damage == "missing":
                        saved_binding.unlink()
                    else:
                        saved_binding.write_bytes(b"{not a valid binding")
                    try:
                        origin, state, missing = talhand_retained_source._saved_book_origin_state(
                            str(root), str(saved))
                    finally:
                        saved_binding.write_bytes(kept)
                    self.assertIsNone(origin)
                    self.assertEqual((expected, False), (state, missing))
                    message = talhand_retained_source._retained_epub_missing_message(
                        str(saved), str(core.UPLOADS_DIR), state,
                        source_file_missing=missing)
                    self.assertIn(wording, message)
                    self.assertNotIn("The active book", message)
                    self.assertNotIn("re-upload the byte-identical", message)
            self.assertTrue((root / BINDING_NAME).exists())

    # --- messages (#2355 L1/L5) ------------------------------------------

    def test_direct_txt_missing_message_offers_the_identical_reupload(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_direct_txt(api, root, epub_bytes)
            for path in Path(core.UPLOADS_DIR).glob("*.source.epub"):
                path.unlink()
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("in the source's folder", message)
            self.assertNotIn("or the upload folder", message)
            self.assertIn("re-upload the byte-identical EPUB", message)
            self.assertIn("reattached under the same book", message)
            self.assertIn("Re-uploading a different edition resets rendered audio",
                          message)
            self.assertNotIn("Do not re-import the book", message)
            self.assertNotIn("retained-upload list", message)

    def test_byte_identical_reupload_restores_the_retained_epub(self):
        """Pins the direct-TXT message's advice: the upload route reattaches."""
        with self.fixture() as (root, api, epub_bytes):
            self.upload_direct_txt(api, root, epub_bytes)
            self.render_chunks(root)
            before = json.loads((root / "state.json").read_text())
            self.only_retained_upload(root).unlink()
            reuploaded = self.post_upload(api, "Synthetic.epub", epub_bytes)
            self.assertEqual(200, reuploaded.status_code, reuploaded.text)
            self.assertTrue(reuploaded.json().get("reused"))
            self.assertTrue(reuploaded.json().get("retained_epub"))
            after = json.loads((root / "state.json").read_text())
            self.assertEqual(before["active_book_id"], after["active_book_id"])
            self.only_retained_upload(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)

    def test_direct_txt_outside_uploads_scans_only_its_own_folder(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_direct_txt(api, root, epub_bytes)
            moved = self.move_source_to_batch_dir(root)
            (Path(core.UPLOADS_DIR) / "duplicate.source.epub").write_bytes(epub_bytes)
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)
            receipt = json.loads((root / "readaloud.receipt.json").read_text())
            self.assertEqual(hashlib.sha256(epub_bytes).hexdigest(),
                             receipt["retained_epub_sha256"])
            for path in moved.parent.glob("*.source.epub"):
                path.unlink()
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("imports a new book and does not restore this one", message)
            self.assertNotIn("re-upload the byte-identical EPUB", message)

    def test_scan_directory_aliases_are_deduped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "Uploads"
            primary.mkdir()
            extras = [str(primary), str(primary) + os.sep,
                      str(primary / ".." / "Uploads")]
            alias = root / "alias"
            try:
                alias.symlink_to(primary, target_is_directory=True)
            except OSError:
                pass
            else:
                extras += [str(alias), str(alias) + os.sep]
            directories = talhand_retained_source._dedupe_retained_scan_dirs(
                str(primary) + os.sep, extras)
            self.assertEqual([str(primary) + os.sep], directories)

    def test_scan_key_folds_case_and_realpath(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            upper = root / "Uploads"
            upper.mkdir()
            self.assertEqual(talhand_retained_source._retained_scan_key(str(upper)),
                             talhand_retained_source._retained_scan_key(str(upper) + os.sep))
            with patch.object(os.path, "normcase", side_effect=str.lower):
                self.assertEqual(os.path.realpath(str(upper)).lower(),
                                 talhand_retained_source._retained_scan_key(str(upper)))
            # The dedupe honors the folding key, so a case variant is one scan.
            lower = root / "uploads"
            lower.mkdir()
            with patch.object(talhand_retained_source, "_retained_scan_key",
                              side_effect=str.lower):
                directories = talhand_retained_source._dedupe_retained_scan_dirs(
                    str(upper), [str(lower)])
            self.assertEqual([str(upper)], directories)

    def test_saved_source_resolution_refusal_logs_the_code_and_falls_back(self):
        """The real missing-binding chain logs its code and the build falls back."""
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            saved = json.loads((root / "state.json").read_text())["input_file_path"]
            with self.assertLogs("readalong_export", level="DEBUG") as logs:
                origin, state, source_file_missing = talhand_retained_source._saved_book_origin_state(
                    str(root), saved)
                self.assertIsNone(origin)
                self.assertEqual("missing_binding", state)
                self.assertFalse(source_file_missing)
            self.assertIn("missing_binding", "\n".join(logs.output))
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)

    def test_shared_lookup_never_returns_unverified_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_bytes(b"source text")
            retained = root / "book.source.epub"
            retained.write_bytes(b"retained bytes")
            digest = hashlib.sha256(b"retained bytes").hexdigest()
            path, content = readalong_export.get_verified_retained_epub(
                str(source), digest, read_bytes=True, uploads_dir=str(root))
            self.assertEqual(str(retained), path)
            self.assertEqual(b"retained bytes", content)
            path, content = readalong_export.get_verified_retained_epub(
                str(source), digest, uploads_dir=str(root))
            self.assertEqual(str(retained), path)
            self.assertIsNone(content)
            with self.assertRaisesRegex(ValueError, "do not match"):
                readalong_export.get_verified_retained_epub(
                    str(source), hashlib.sha256(b"other").hexdigest(),
                    uploads_dir=str(root))
            with self.assertRaisesRegex(ValueError, "no retained EPUB provenance"):
                readalong_export.get_verified_retained_epub(
                    str(source), (), uploads_dir=str(root))

    def test_stale_provenance_message_is_consistent_with_the_recovery_advice(self):
        with self.fixture() as (root, api, epub_bytes):
            txt = self.upload_direct_txt(api, root, epub_bytes)
            txt.write_bytes(b"changed source text")
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("Source provenance is stale", message)
            self.assertIn("re-upload the byte-identical source file", message)
            self.assertIn("without creating a new book or resetting rendered audio",
                          message)
            self.assertNotIn("re-upload the source book", message)
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            original = saved.read_bytes()
            saved.write_bytes(original + b"\n")
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("Source provenance is stale", message)
            self.assertIn("'.publication.json' companion no longer matches the saved "
                          "script", message)
            self.assertIn("Restore the saved script's original bytes", message)
            self.assertNotIn("missing '.publication.json' companion", message)
            self.assertNotIn("re-upload the byte-identical source book", message)
            # Follow the advice: restoring the script's original bytes rebuilds.
            saved.write_bytes(original)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)

    def test_old_save_without_companions_offers_only_the_restore(self):
        """A pre-companion save has no automatic recovery (#2355 L1 limits)."""
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.assertEqual([], list((Path(core.SCRIPTS_DIR)).glob(
                "*.selection_binding.json")))
            saved = Path(json.loads((root / "state.json").read_text())["input_file_path"])
            companion = saved.with_name(saved.name + ".publication.json")
            kept = companion.read_bytes()
            companion.unlink()
            self.render_chunks(root)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("Source provenance is stale", message)
            self.assertIn("the saved book has no '.publication.json' companion",
                          message)
            self.assertIn("The saved book has no original-source binding", message)
            self.assertIn("Restore the saved book's '.publication.json' companion "
                          "if you have a copy", message)
            self.assertIn("re-uploading the source cannot reattach this saved book",
                          message)
            self.assertNotIn("re-upload the byte-identical source book", message)
            self.assertNotIn("keeps rendered audio", message)
            # Follow the advice: restoring the companion (a backup here) rebuilds.
            companion.write_bytes(kept)
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(root)), lambda: False)
            self.assertTrue(ok, message)

    def test_uploads_folder_wording_uses_the_scanned_directory(self):
        """Message and scan share one uploads dir, never a re-imported global."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            uploads = root / "uploads"; uploads.mkdir()
            other = root / "other"; other.mkdir()
            txt = uploads / "book.txt"; txt.write_bytes(b"synthetic source text")
            digest = hashlib.sha256(b"an unrelated retained file").hexdigest()
            # The global points elsewhere; only the scanned dir may decide the
            # wording (Rule 15).
            with patch.object(core, "UPLOADS_DIR", str(other)):
                with self.assertRaises(ValueError) as caught:
                    readalong_export.get_retained_epub_candidate_path(
                        str(txt), origin_hashes={digest},
                        uploads_dir=str(uploads))
                self.assertIn("re-upload the byte-identical EPUB",
                              str(caught.exception))
                self.assertNotIn("imports a new book", str(caught.exception))
                self.assertTrue(talhand_retained_source._source_folder_is_uploads(
                    str(txt), uploads_dir=str(uploads)))
                self.assertFalse(talhand_retained_source._source_folder_is_uploads(
                    str(txt), uploads_dir=str(other)))

    def test_uploads_dir_is_required_at_every_entry_point(self):
        """A caller that forgets the scanned folder fails loudly (#2355 N-a)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_bytes(b"synthetic source text")
            digest = hashlib.sha256(b"retained bytes").hexdigest()
            with self.assertRaises(TypeError):
                talhand_retained_source._source_folder_is_uploads(str(source), None)
            with self.assertRaises(TypeError):
                readalong_export.get_verified_retained_epub(str(source), digest)
            with self.assertRaises(TypeError):
                readalong_export.get_retained_epub_candidate_path(
                    str(source), origin_hashes={digest})
            with self.assertRaises(TypeError):
                talhand_retained_source._locate_retained_epub(
                    None, lambda: False, source_txt=str(source))

    def test_saved_source_resolver_reads_poll_cancellation(self):
        """Cancelling during the active-binding read aborts before the walk.

        The active selection state is read before the root binding. No
        script or saved-chain reads should follow a cancellation there.
        """
        import project_scope_files
        from audio_generation_owner import AudioGenerationCancelled
        from script_selection_binding import BINDING_NAME
        real_capture = project_scope_files.capture_scope_file
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            saved = json.loads((root / "state.json").read_text())["input_file_path"]
            reads = []
            polls = []

            def capture(capture_root, relative, **kwargs):
                reads.append(os.path.normpath(relative))
                return real_capture(capture_root, relative, **kwargs)

            def cancel():
                polls.append(None)
                return bool(reads) and reads[-1] == BINDING_NAME

            with patch.object(project_scope_files, "capture_scope_file", new=capture):
                with self.assertRaises(AudioGenerationCancelled):
                    talhand_retained_source._saved_book_origin_state(
                        str(root), saved, cancel_check=cancel)
            self.assertEqual(["state.json", BINDING_NAME], reads,
                             "cancellation must stop reads in the active binding")
            self.assertGreaterEqual(len(polls), 1,
                                    "cancellation must be polled inside the read")

    def test_every_saved_source_hop_read_polls_cancellation(self):
        """Cancelling during the script, binding or terminal read aborts the walk.

        The poll-every-read behaviour is per call site (#2355 N1): dropping
        ``cancel_check`` from any one of the three reads must fail this test.
        """
        import project_scope_files
        from audio_generation_owner import AudioGenerationCancelled
        from script_selection_binding import resolve_saved_book_origin
        real_capture = project_scope_files.capture_scope_file
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            state = json.loads((root / "state.json").read_text())
            saved = Path(state["input_file_path"])
            terminal = next(Path(core.UPLOADS_DIR).glob("*.txt"))
            hops = {
                "script": saved,
                "binding": Path(core.SCRIPTS_DIR) / "Saved.selection_binding.json",
                "terminal": terminal,
            }

            def active_capture(target):
                active = {"relative": None}

                def capture(capture_root, relative, **kwargs):
                    previous = active["relative"]
                    active["relative"] = os.path.normpath(relative)
                    try:
                        return real_capture(capture_root, relative, **kwargs)
                    finally:
                        active["relative"] = previous

                def cancel():
                    return active["relative"] == os.path.normpath(
                        os.path.relpath(str(target), str(root)))

                return capture, cancel

            for name, target in hops.items():
                with self.subTest(hop=name):
                    capture, cancel = active_capture(target)
                    with patch.object(project_scope_files, "capture_scope_file",
                                      new=capture):
                        with self.assertRaises(AudioGenerationCancelled):
                            resolve_saved_book_origin(
                                str(root), str(saved), cancel_check=cancel)

    # --- Editor call sites (#2355 L2/L5) ---------------------------------

    def test_download_site_uses_the_binding_and_gates_on_the_receipt(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            receipt = self.build_readaloud(root)
            uploads = Path(core.UPLOADS_DIR)
            canonical = self.only_retained_upload(root)
            duplicate = uploads / "one.source.epub"
            duplicate.write_bytes(epub_bytes)
            with self.editor_data_dir(root), \
                    patch_family((readalong_export, talhand_retained_source),
                                 "get_retained_epub_candidate_path",
                                 side_effect=AssertionError(
                                     "a verified binding hit must not scan uploads")):
                checked, raw = editor._validated_epub_bytes()
            self.assertEqual(receipt["retained_epub_sha256"],
                             checked["retained_epub_sha256"])
            self.assertEqual(receipt["epub_sha256"], hashlib.sha256(raw).hexdigest())
            duplicate.unlink()
            with self.editor_data_dir(root):
                # A wrong canonical falls through to the renamed match.
                canonical.write_bytes(b"replaced canonical bytes")
                (uploads / "renamed.source.epub").write_bytes(epub_bytes)
                checked, _raw = editor._validated_epub_bytes()
                self.assertEqual(receipt["retained_epub_sha256"],
                                 checked["retained_epub_sha256"])
                # A wrong canonical with no matching copy is refused, never
                # accepted on the binding's word.
                (uploads / "renamed.source.epub").unlink()
                with self.assertRaises(HTTPException) as caught:
                    editor._validated_epub_bytes()
                self.assertEqual(409, caught.exception.status_code)
                self.assertIn("retained source is unavailable", caught.exception.detail)

    def test_download_refuses_unreadable_or_non_finite_state_and_keeps_the_artifact(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            self.build_readaloud(root)
            state_path = root / "state.json"
            original = state_path.read_text(encoding="utf-8")
            artifact = root / "readaloud.epub"
            original_artifact = artifact.read_bytes()
            with self.editor_data_dir(root):
                receipt, raw = editor._validated_epub_bytes()
            self.assertEqual(receipt["epub_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(original_artifact, raw)
            for label, payload, needle in (
                    ("malformed", "{", "malformed"),
                    ("nan", original.rstrip()[:-1] + ', "active_book_id": NaN}',
                     "non-finite"),
                    ("overflow", original.rstrip()[:-1] + ', "book_generation": 1e999}',
                     "non-finite")):
                with self.subTest(state=label):
                    state_path.write_text(payload, encoding="utf-8")
                    before_state = state_path.read_bytes()
                    with self.editor_data_dir(root):
                        with self.assertRaises(HTTPException) as caught:
                            editor._validated_epub_bytes()
                    self.assertEqual(409, caught.exception.status_code)
                    self.assertIn(needle, caught.exception.detail)
                    self.assertIn("Repair state.json", caught.exception.detail)
                    self.assertEqual(before_state, state_path.read_bytes())
                    self.assertEqual(original_artifact, artifact.read_bytes())
            state_path.write_text(original, encoding="utf-8")
            with self.editor_data_dir(root):
                restored_receipt, restored_raw = editor._validated_epub_bytes()
            self.assertEqual(receipt, restored_receipt)
            self.assertEqual(raw, restored_raw)

    def test_timing_site_hash_gates_the_binding_candidate(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            receipt = dict(self.build_readaloud(root), timing_mode="qwen",
                           timing_device="cpu", timing_language="English")
            capability = {"devices": [{"device": "cpu"}], "device": "cpu",
                          "dtype": "float16", "languages": ["English"]}
            policy = {"timing_mode": "qwen", "device": "cpu"}
            reads = []
            real_language = epub_readaloud.get_epub_language_from_path

            def record(source, *args, **kwargs):
                # The language is parsed from the verified bytes (#2679).
                reads.append(hashlib.sha256(source.getvalue()).hexdigest())
                return real_language(source, *args, **kwargs)

            uploads = Path(core.UPLOADS_DIR)
            canonical = self.only_retained_upload(root)
            with self.editor_data_dir(root), \
                    patch_family(get_editor_family(), "_get_readaloud_timing_preference",
                                 return_value={"timing_mode": "auto",
                                               "timing_device": "auto",
                                               "timing_language": None}), \
                    patch("qwen_runtime.get_qwen_capability",
                          return_value=capability), \
                    patch("qwen_runtime.get_qwen_device_policy",
                          return_value=policy), \
                    patch("qwen_runtime.get_qwen_model_candidates",
                          return_value=[]), \
                    patch("epub_readaloud.get_epub_language_from_path",
                          side_effect=record):
                (uploads / "one.source.epub").write_bytes(epub_bytes)
                with patch_family((readalong_export, talhand_retained_source),
                                  "get_retained_epub_candidate_path",
                                  side_effect=AssertionError(
                                      "a verified binding hit must not scan uploads")):
                    with self.assertRaises(HTTPException) as caught:
                        editor._require_readaloud_timing_current(receipt)
                self.assertNotIn("malformed", caught.exception.detail)
                self.assertEqual([hashlib.sha256(canonical.read_bytes()).hexdigest()], reads)
                # Wrong canonical bytes fall back to the renamed good copy;
                # trusting the binding would read the wrong language.
                (uploads / "one.source.epub").unlink()
                canonical.write_bytes(b"replaced canonical bytes")
                (uploads / "renamed.source.epub").write_bytes(epub_bytes)
                reads.clear()
                with self.assertRaises(HTTPException) as caught:
                    editor._require_readaloud_timing_current(receipt)
                self.assertNotIn("malformed", caught.exception.detail)
                self.assertEqual([hashlib.sha256(epub_bytes).hexdigest()], reads)

    def test_timing_language_reads_the_hashed_bytes_not_a_later_swap(self):
        """A retained EPUB replaced after its hash cannot steer the language (#2679)."""
        import io
        import zipfile

        def with_opf(epub_bytes, *, language=None, corrupt=False):
            output = io.BytesIO()
            with zipfile.ZipFile(io.BytesIO(epub_bytes)) as source, \
                    zipfile.ZipFile(output, "w") as target:
                for info in source.infolist():
                    payload = source.read(info)
                    if info.filename == "OEBPS/content.opf" and language:
                        payload = payload.replace(b"<dc:language>en<",
                                                  b"<dc:language>%s<" % language.encode())
                    target.writestr(info, payload, compress_type=(
                        zipfile.ZIP_DEFLATED if info.filename == "OEBPS/content.opf"
                        else info.compress_type))
            changed = bytearray(output.getvalue())
            if corrupt:
                with zipfile.ZipFile(io.BytesIO(bytes(changed))) as archive:
                    info = archive.getinfo("OEBPS/content.opf")
                start = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
                changed[start:start + info.compress_size] = b"\xff" * info.compress_size
            return bytes(changed)

        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            receipt = dict(self.build_readaloud(root), timing_mode="qwen",
                           timing_device="cpu", timing_language="English")
            capability = {"devices": [{"device": "cpu"}], "device": "cpu",
                          "dtype": "float16", "languages": ["English", "French"]}
            policy = {"timing_mode": "qwen", "device": "cpu"}
            canonical = self.only_retained_upload(root)
            real_verify = readalong_export.get_verified_retained_epub
            for label, replacement in (
                    ("corrupt deflate", with_opf(epub_bytes, corrupt=True)),
                    ("other language", with_opf(epub_bytes, language="fr"))):
                with self.subTest(label):
                    def verify_then_swap(*args, **kwargs):
                        verified = real_verify(*args, **kwargs)
                        staged = canonical.with_name(canonical.name + ".swap")
                        staged.write_bytes(replacement)
                        os.replace(staged, canonical)
                        return verified

                    with self.editor_data_dir(root), \
                            patch_family(get_editor_family(), "_get_readaloud_timing_preference",
                                         return_value={"timing_mode": "auto",
                                                       "timing_device": "auto",
                                                       "timing_language": None}), \
                            patch("qwen_runtime.get_qwen_capability",
                                  return_value=capability), \
                            patch("qwen_runtime.get_qwen_device_policy",
                                  return_value=policy), \
                            patch("qwen_runtime.get_qwen_model_candidates",
                                  return_value=[]), \
                            patch_family((readalong_export, talhand_retained_source, talhand_export_builders),
                                         "get_verified_retained_epub",
                                         side_effect=verify_then_swap):
                        with self.assertRaises(HTTPException) as caught:
                            editor._require_readaloud_timing_current(receipt)
                    # The language gate passed on the verified English bytes;
                    # the next gate (no model in this fixture) is what refuses.
                    self.assertEqual(409, caught.exception.status_code)
                    self.assertIn("Qwen model is unavailable", caught.exception.detail)
                    canonical.write_bytes(epub_bytes)

    def test_download_refuses_nonregular_artifacts_at_the_route(self):
        """Nonregular read-aloud artifacts are refused at the route, never served or hung on."""
        import shutil
        import sys
        import project_scope_exports as scope
        from export_quality import get_export_file_version
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            download = FastAPI()
            download.include_router(editor.router)

            def get():
                async def go():
                    transport = httpx.ASGITransport(app=download, raise_app_exceptions=False)
                    async with httpx.AsyncClient(transport=transport,
                                                 base_url="http://fixture") as client:
                        return await asyncio.wait_for(client.get("/api/readaloud_epub"), 30)
                with self.editor_data_dir(root):
                    return asyncio.run(go())

            def make(kind, path, kept):
                if kind == "symlink":
                    os.symlink(kept, path)
                elif kind == "fifo":
                    os.mkfifo(path)
                elif kind == "directory":
                    path.mkdir()
                elif kind == "replacement":
                    os.link(kept, path)

            kinds = ["directory", "replacement"]
            if hasattr(os, "mkfifo"):
                kinds.append("fifo")
            if sys.platform != "win32":
                kinds.append("symlink")
            for name in ("readaloud.epub", "readaloud.receipt.json", "cloned_audiobook.mp3"):
                # Any replacement also drifts the artifact's bound identity, so
                # each artifact starts from a fresh build that is served.
                self.build_readaloud(root)
                served = get()
                self.assertEqual(200, served.status_code, served.text)
                path = root / name
                self.assertTrue(path.is_file(), name)
                kept = root / (name + ".kept")
                # A backup link keeps the inode but may change ctime. Test
                # publication drift separately from the readers' link policy.
                with self.subTest(artifact=name, kind="hardlink"):
                    before = get_export_file_version(path)
                    os.link(path, kept)
                    try:
                        linked = get_export_file_version(path)
                        self.assertEqual(before[:4], linked[:4])
                        self.assertEqual(2, path.stat().st_nlink)
                        response = get()
                        if name != "cloned_audiobook.mp3" and linked != before:
                            self.assertEqual(409, response.status_code, response.text[:200])
                            # Model a filesystem with unchanged version fields.
                            records = scope.read_publication_receipts(root)
                            self.assertEqual(before, records[name]["file_version"])
                            records[name]["file_version"] = linked
                            import geese_export_journals
                            import geese_export_ledger
                            import geese_export_publish
                            from tests.refactor_patch_helpers import patch_family
                            with patch_family((geese_export_ledger, geese_export_journals, geese_export_publish, scope),
                                              "read_publication_receipts", return_value=records):
                                response = get()
                        self.assertEqual(200, response.status_code, response.text[:200])
                        self.assertEqual(served.content, response.content)
                    finally:
                        kept.unlink()
                # Keep the separate replacement check with a different inode.
                shutil.copy2(path, kept)
                path.unlink()
                for kind in kinds:
                    with self.subTest(artifact=name, kind=kind):
                        make(kind, path, kept)
                        try:
                            response = get()
                        finally:
                            if path.is_dir() and not path.is_symlink():
                                path.rmdir()
                            else:
                                path.unlink()
                        if (name, kind) == ("cloned_audiobook.mp3", "replacement"):
                            self.assertEqual(200, response.status_code, response.text[:200])
                            self.assertEqual(served.content, response.content)
                        else:
                            self.assertEqual(409, response.status_code, response.text[:200])
                            self.assertNotEqual(served.content, response.content)
                os.replace(kept, path)

    def test_timing_missing_receipt_digest_does_not_repeat_rebuild(self):
        """A receipt without the digest gets one rebuild instruction, not two."""
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            receipt = dict(self.build_readaloud(root), timing_mode="qwen",
                           timing_device="cpu", timing_language="English")
            receipt.pop("retained_epub_sha256", None)
            capability = {"devices": [{"device": "cpu"}], "device": "cpu",
                          "dtype": "float16", "languages": ["English"]}
            policy = {"timing_mode": "qwen", "device": "cpu"}
            with self.editor_data_dir(root), \
                    patch_family(get_editor_family(), "_get_readaloud_timing_preference",
                                 return_value={"timing_mode": "auto",
                                               "timing_device": "auto",
                                               "timing_language": None}), \
                    patch("qwen_runtime.get_qwen_capability",
                          return_value=capability), \
                    patch("qwen_runtime.get_qwen_device_policy",
                          return_value=policy), \
                    patch("qwen_runtime.get_qwen_model_candidates",
                          return_value=[]):
                with self.assertRaises(HTTPException) as caught:
                    editor._require_readaloud_timing_current(receipt)
            self.assertEqual(409, caught.exception.status_code)
            detail = caught.exception.detail
            self.assertIn("has no retained EPUB digest", detail)
            self.assertEqual(1, detail.lower().count("rebuild it."), detail)

    def test_download_missing_message_names_a_usable_recovery(self):
        with self.fixture() as (root, api, epub_bytes):
            self.upload_and_load(api, root, epub_bytes)
            self.bind_saved_script(root)
            self.render_chunks(root)
            self.build_readaloud(root)
            for path in Path(core.UPLOADS_DIR).glob("*.source.epub"):
                path.unlink()
            with self.editor_data_dir(root):
                with self.assertRaises(HTTPException) as caught:
                    editor._validated_epub_bytes()
            self.assertEqual(409, caught.exception.status_code)
            self.assertIn("Retained EPUB bytes are missing", caught.exception.detail)
            self.assertIn("re-upload the byte-identical EPUB",
                          caught.exception.detail)
            self.assertIn("starts a new book and resets rendered audio",
                          caught.exception.detail)
            self.assertNotIn("Do not re-import the book", caught.exception.detail)
            self.assertNotIn("retained-upload list", caught.exception.detail)
            self.assertNotIn("Re-upload the EPUB and rebuild", caught.exception.detail)

    # --- fixture ---------------------------------------------------------

    @contextlib.contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            uploads = root / "uploads"; uploads.mkdir()
            scripts = root / "scripts"; scripts.mkdir()
            active = root / "annotated_script.json"
            voice = root / "voice_config.json"
            active.write_text(json.dumps([{"speaker": "A", "text": CHAPTER_TEXTS[1]}]))
            voice.write_text(json.dumps({"A": {"voice": "voice"}}))
            (root / "state.json").write_text(json.dumps({"active_book_id": "book"}))
            api = FastAPI()
            api.include_router(script_router.router)
            api.include_router(scripts_library.router)
            for module in (*SCRIPT_ROUTER_FAMILY, scripts_library, core):
                for key, value in (("DATA_DIR", root), ("UPLOADS_DIR", uploads),
                                   ("SCRIPTS_DIR", scripts), ("SCRIPT_PATH", active),
                                   ("VOICE_CONFIG_PATH", voice)):
                    if hasattr(module, key):
                        stack.enter_context(patch_target(module, key, str(value)))
            for module in (scripts_library, core):
                stack.enter_context(patch_target(module, "process_state", {}))
                for key, name in (("AUDIOBOOK_PATH", "book.mp3"), ("M4B_PATH", "book.m4b"),
                                  ("CHUNKS_PATH", "chunks.json")):
                    if hasattr(module, key):
                        stack.enter_context(patch_target(module, key, str(root / name)))
            yield root, api, _make_source_epub_nested()

    def edit_active_script(self, root):
        """Change the active script without publishing a replacement binding."""
        path = Path(root) / "annotated_script.json"
        entries = json.loads(path.read_text())
        entries[0]["text"] = entries[0]["text"] + " (edited, unpublished)"
        path.write_text(json.dumps(entries, ensure_ascii=False, indent=2))

    def only_retained_upload(self, root):
        retained = list((Path(core.UPLOADS_DIR)).glob("*.source.epub"))
        self.assertEqual(1, len(retained))
        return retained[0]

    def post_upload(self, api, name, epub_bytes, *, select_active=False):
        async def go():
            transport = httpx.ASGITransport(app=api, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport,
                                         base_url="http://fixture") as client:
                return await client.post(
                    "/api/upload",
                    params={"select_active": "true" if select_active else "false"},
                    files={"file": (name, epub_bytes, "application/epub+zip")})
        return asyncio.run(go())

    def upload_direct_txt(self, api, root, epub_bytes):
        """Upload without save/load: the selected source stays the TXT."""
        uploaded = self.post_upload(api, "Synthetic.epub", epub_bytes)
        self.assertEqual(200, uploaded.status_code, uploaded.text)
        txt = Path(uploaded.json()["path"])
        self.assertEqual(txt.parent, Path(core.UPLOADS_DIR))
        (root / "state.json").write_text(json.dumps({
            "active_book_id": "book", "input_file_path": str(txt),
            "book_generation": "generation-a"}))
        return txt

    def move_source_to_batch_dir(self, root):
        uploads = Path(core.UPLOADS_DIR)
        txt = next(uploads.glob("*.txt"))
        retained = self.only_retained_upload(root)
        batch = root / "batch"
        batch.mkdir()
        moved = batch / txt.name
        txt.rename(moved)
        (uploads / (txt.name + ".publication.json")).rename(
            batch / (txt.name + ".publication.json"))
        retained.rename(batch / "renamed.source.epub")
        (root / "state.json").write_text(json.dumps({
            "active_book_id": "book", "input_file_path": str(moved),
            "book_generation": "generation-a"}))
        return moved

    def build_readaloud(self, root):
        ok, message = readalong_export.build_epub_export(
            ProjectManager(str(root)), lambda: False)
        self.assertTrue(ok, message)
        return json.loads((root / "readaloud.receipt.json").read_text())

    @contextlib.contextmanager
    def editor_data_dir(self, root):
        root = Path(root)
        with patch_family(get_editor_family(), "DATA_DIR", str(root)), \
                patch_family(get_editor_family(), "UPLOADS_DIR", str(root / "uploads")), \
                patch_family(get_editor_family(), "SCRIPTS_DIR", str(root / "scripts")), \
                patch_family(get_editor_family(), "ROOT_DIR", str(root)), \
                patch_family(get_editor_family(), "AUDIOBOOK_PATH",
                             str(root / "cloned_audiobook.mp3")), \
                patch_family(get_editor_family(), "project_manager",
                             ProjectManager(str(root))), \
                patch_family(get_editor_family(), "process_state", {}):
            yield

    def bind_saved_script(self, root):
        """Write the saved-book and active bindings the resolver walks (#2356).

        A real save copies the active binding beside the saved script and a
        real load installs the active binding for the loaded script. Both are
        written here so the upload route's identical-source rebind is
        exercised exactly as the routes leave it.
        """
        from book_state_transaction import get_book_operation_token
        from script_selection_binding import (BINDING_NAME,
                                              make_script_selection_binding)

        state = json.loads((root / "state.json").read_text())
        saved = Path(state["input_file_path"])
        extracted = next((Path(core.UPLOADS_DIR)).glob("*.txt"))
        token = get_book_operation_token(str(root))
        binding = make_script_selection_binding(
            token, hashlib.sha256(extracted.read_bytes()).hexdigest(),
            saved.read_bytes(), source_path=str(extracted))
        (Path(core.SCRIPTS_DIR) / "Saved.selection_binding.json").write_text(
            json.dumps(binding))
        active = make_script_selection_binding(
            token, hashlib.sha256(saved.read_bytes()).hexdigest(),
            saved.read_bytes(), source_path=str(saved))
        (Path(root) / BINDING_NAME).write_text(json.dumps(active))

    def refresh_saved_companions(self, root, saved):
        """Re-serialize a saved script and rebind its saved companions.

        The saved selection binding and publication companion are regenerated
        against the new bytes and the same EPUB origin. The root active binding
        is deliberately left at the earlier digest, which is the stale-active
        state the recovery text and the canonical locator must handle (#2419).
        """
        from book_state_transaction import get_book_operation_token
        from publication_source import get_publication_source_path
        from script_selection_binding import make_script_selection_binding

        script_bytes = json.dumps(json.loads(saved.read_text()), indent=2).encode("utf-8")
        self.assertNotEqual(saved.read_bytes(), script_bytes)
        saved.write_bytes(script_bytes)
        extracted = next((Path(core.UPLOADS_DIR)).glob("*.txt"))
        token = get_book_operation_token(str(root))
        binding = make_script_selection_binding(
            token, hashlib.sha256(extracted.read_bytes()).hexdigest(),
            script_bytes, source_path=str(extracted))
        (Path(core.SCRIPTS_DIR) / (saved.stem + ".selection_binding.json")).write_text(
            json.dumps(binding))
        companion = Path(get_publication_source_path(str(saved)))
        document = json.loads(companion.read_text())
        document["binding"] = {"kind": "script",
                               "sha256": hashlib.sha256(script_bytes).hexdigest()}
        companion.write_text(json.dumps(document, ensure_ascii=False, indent=2))
        return script_bytes

    def upload_and_load(self, api, root, epub_bytes):
        async def go():
            transport = httpx.ASGITransport(app=api, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://fixture") as client:
                uploaded = await client.post(
                    "/api/upload", params={"select_active": "false"},
                    files={"file": ("book.epub", epub_bytes, "application/epub+zip")})
                self.assertEqual(200, uploaded.status_code, uploaded.text)
                txt = Path(uploaded.json()["path"])
                self.assertEqual(txt.parent, Path(core.UPLOADS_DIR))
                (root / "state.json").write_text(json.dumps({
                    "active_book_id": "book", "input_file_path": str(txt),
                    "book_generation": "generation-a"}))
                saved = await client.post("/api/scripts/save", json={"name": "Saved"})
                self.assertEqual(200, saved.status_code, saved.text)
                loaded = await client.post("/api/scripts/load", json={"name": "Saved"})
                self.assertEqual(200, loaded.status_code, loaded.text)
            state = json.loads((root / "state.json").read_text())
            self.assertEqual(str(Path(core.SCRIPTS_DIR) / "Saved.json"),
                             state["input_file_path"])
        asyncio.run(go())

    def render_chunks(self, root):
        rows = []
        for index, text in enumerate(CHAPTER_TEXTS):
            name = f"clip{index}.wav"
            segment = AudioSegment(data=b"\x00\x20" * 24000, sample_width=2,
                                   frame_rate=24000, channels=1)
            with segment.export(str(root / name), format="wav"):
                pass
            rows.append({"id": index, "uid": f"u{index}", "speaker": "A", "text": text,
                         "audio_path": name, "audio_revision": f"r{index}", "status": "done"})
        (root / "chunks.json").write_text(json.dumps(rows))
