"""Service-level tests for app/calibre_import.py (issue #1734, slice 3).

Real HTTP (raw-socket servers from test_calibre_opds) + real catalog service
with a synthetic injected keyring; the real upload authority is invoked for
the happy path (only its DATA_DIR/UPLOADS_DIR are pointed at a tmp dir).
No live catalog, no private books.
"""
import asyncio
import errno
import hashlib
import io
import os
import stat
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from hypothesis import example, given, strategies as st

import calibre_import as importer
import calibre_catalog as cat
import calibre_opds as opds
from tests import hypothesis_profile  # noqa: F401
from tests.test_calibre_opds import feed_xml, start_server, stop_server
from tests.test_calibre_catalog import FakeKeyring
from tests.test_support import create_test_symlink_or_skip
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY

USER, PW = "synthetic-user", "synthetic-pass"


def any_case(text):
    """Every mix of upper and lower case of ``text``."""
    return st.tuples(*(st.sampled_from([c.lower(), c.upper()]) for c in text)).map("".join)


def build_epub(body_text="Synthetic chapter sentence. " * 50, extra_members=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml",
                   '<?xml version="1.0"?>'
                   '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("book.opf",
                   '<?xml version="1.0"?>'
                   '<package version="3.0" xmlns="http://www.idpf.org/2007/opf" unique-identifier="BookID">'
                   '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                   '<dc:title>Injected OPF Title</dc:title><dc:creator>Injected OPF Author</dc:creator>'
                   '<dc:language>en</dc:language>'
                   '<dc:identifier id="BookID">urn:synthetic:opf-1</dc:identifier></metadata>'
                   '<manifest><item id="body" href="body.xhtml" media-type="application/xhtml+xml"/></manifest>'
                   '<spine><itemref idref="body"/></spine></package>')
        z.writestr("body.xhtml",
                   '<?xml version="1.0"?>'
                   '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>' + body_text + '</p></body></html>')
        for name, data in (extra_members or {}).items():
            z.writestr(name, data)
    return buf.getvalue()


EPUB_SMALL = build_epub()
_FILLER = b"".join(hashlib.sha256(f"filler-{i}".encode()).digest() for i in range(3000))
EPUB_BIG = build_epub(extra_members={"filler.bin": _FILLER})  # > 64 KiB, incompressible
EPUB_HEADERS = {"Content-Type": "application/epub+zip"}


class ImportMixin(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.data_dir = self._td.name
        self.server = start_server()
        self.addCleanup(stop_server, self.server)
        self.origin = self.server.origin
        self.vault = FakeKeyring()
        self.catalog = cat.CalibreCatalogService(
            self.data_dir, limit=opds.Limits(timeout_seconds=10),
            keyring_factory=lambda: self.vault)
        self.service = importer.CalibreImportService(
            self.data_dir, catalog=self.catalog, max_upload_bytes=512 * 1024 ** 2)
        self.server.route("/opds", feed_xml(
            "F", [("1", "One", "Synthetic Author", "S", "1", "1.epub",
                   "application/epub+zip")]))
        self.server.route("/1.epub", EPUB_BIG, headers=dict(EPUB_HEADERS))

    def browse_preview(self):
        self.catalog.save_config(f"{self.origin}/opds", username=USER, password=PW)
        page = self.catalog.browse_root_page()
        return page["entries"][0]["preview_token"]

    def wait_captured(self, job_token, timeout=15.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self.service.get_capture_status(job_token)
            if status["status"] in ("captured", "failed", "cancelled",
                                    "discarded", "stale", "review_required"):
                return status
            time.sleep(0.05)
        raise AssertionError(f"capture did not finish: {status}")

    def staging_files(self):
        staging = Path(self.data_dir) / "calibre_staging"
        return [p.name for p in staging.iterdir()] if staging.is_dir() else []


class CaptureValidateTests(ImportMixin):
    def test_big_epub_byte_identity_and_real_authority_import(self):
        import routers.script as script
        uploads = Path(self.data_dir) / "uploads"
        uploads.mkdir()
        self.assertGreater(len(EPUB_BIG), 64 * 1024)
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        self.assertEqual(status["status"], "captured")
        self.assertEqual(status["sha256"], hashlib.sha256(EPUB_BIG).hexdigest())
        self.assertEqual(status["size_bytes"], len(EPUB_BIG))
        self.assertEqual(status["provider"]["title"], "One")
        self.assertEqual(status["provider"]["authors"], ["Synthetic Author"])
        self.assertEqual(status["source_identity"]["stable_id"], "urn:synthetic:1")

        def uploader(raw_bytes, synthetic):
            async def run():
                from fastapi import UploadFile
                handle = io.BytesIO(raw_bytes)
                try:
                    return await script.upload_file(
                        file=UploadFile(file=handle, filename=synthetic),
                        select_active=False, include_extraction_report=True,
                        docx_preview=False, docx_confirmed=False,
                        docx_preview_digest=None)
                finally:
                    handle.close()
            return asyncio.run(run())

        with patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(uploads)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", self.data_dir):
            result = self.service.import_confirmed(
                status["confirmation_token"], status["sha256"], uploader)
        upload = result["upload"]
        self.assertTrue(upload["stored_filename"].endswith(".txt"))
        self.assertIn("extraction_report", upload)
        txt = (uploads / upload["stored_filename"]).read_text(encoding="utf-8")
        self.assertIn("Synthetic chapter sentence.", txt)
        # Provenance companion records the exact captured archive digest.
        companions = [p for p in uploads.iterdir()
                      if p.name != upload["stored_filename"]]
        self.assertTrue(companions)
        self.assertIn(hashlib.sha256(EPUB_BIG).hexdigest(),
                      b"".join(p.read_bytes() for p in companions).decode("utf-8", "replace"))
        self.assertEqual(result["source_identity"]["final_url"],
                         f"{self.origin}/1.epub")
        self.assertEqual(self.staging_files(), [])  # staged original consumed

    def test_a_file_error_in_a_capture_names_no_folder(self):
        failure = PermissionError(13, "Permission denied", "/srv/PrivateShelf/capture.part")
        token = self.browse_preview()
        with mock.patch.object(opds, "capture_epub", side_effect=failure):
            status = self.wait_captured(self.service.start_capture(token))
        self.assertEqual("failed", status["status"])
        self.assertEqual("PermissionError (Permission denied)", status["error"])

    def test_malformed_pk_download_fails_cleanly(self):
        self.server.route("/1.epub", b"PK\x03\x04" + b"not a zip" * 200,
                          headers=dict(EPUB_HEADERS))
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        self.assertEqual(status["status"], "failed")
        self.assertIsNone(status["confirmation_token"])
        self.assertEqual(self.staging_files(), [])

    def test_validate_rejects_pk_only_and_missing_package(self):
        for raw in (b"PK\x03\x04" + b"x" * 100,
                    build_epub(extra_members={})[:-10]):
            with self.assertRaises(importer.ImportRefused):
                importer._validate_epub_bytes(raw)

    def test_validate_rejects_encryption_xml_and_encrypted_members(self):
        with self.assertRaises(importer.ImportRefused):
            importer._validate_epub_bytes(build_epub(
                extra_members={"META-INF/encryption.xml": "<encryption/>"}))
        # Set the encryption flag on every member header (local + central).
        raw = bytearray(EPUB_SMALL)
        for marker in (b"PK\x03\x04", b"PK\x01\x02"):
            start = 0
            while True:
                idx = raw.find(marker, start)
                if idx < 0:
                    break
                raw[idx + (6 if marker == b"PK\x03\x04" else 8)] |= 0x01
                start = idx + 4
        with self.assertRaises(importer.ImportRefused):
            importer._validate_epub_bytes(bytes(raw))

    def test_validate_rejects_zipbomb_ratio(self):
        raw = build_epub(extra_members={"filler.bin": b"A" * (3 * 1024 * 1024)})
        with self.assertRaises(importer.ImportRefused):
            importer._validate_epub_bytes(raw)

    def test_validate_rejects_normalized_encryption_xml_variants(self):
        drm_variants = (
            "META-INF/ENCRYPTION.XML",
            "meta-inf/encryption.xml",
            "Meta-Inf/Encryption.Xml",
            "META-INF/./encryption.xml",
            "META-INF/foo/../encryption.xml",
            "/META-INF/encryption.xml",
            "./META-INF/encryption.xml",
            "META-INF\\encryption.xml",
            "\\META-INF\\foo\\..\\ENCRYPTION.XML",
            "../META-INF/encryption.xml",
        )
        for member in drm_variants:
            with self.subTest(member=member):
                raw = build_epub(extra_members={member: "<encryption/>"})
                with self.assertRaises(importer.ImportRefused) as ctx:
                    importer._validate_epub_bytes(raw)
                self.assertEqual(ctx.exception.status, 400)
                self.assertIn("encrypted", str(ctx.exception).lower())
        # Valid non-DRM EPUBs with unrelated extra paths remain accepted.
        for benign in ("OEBPS/META-INF/encryption.xml", "META-INF/encryption.xml.bak",
                       ".META-INF/encryption.xml"):
            with self.subTest(benign=benign):
                importer._validate_epub_bytes(build_epub(extra_members={benign: "<note/>"}))
        importer._validate_epub_bytes(EPUB_SMALL)
        importer._validate_epub_bytes(EPUB_BIG)

    @example(raw_folder="META-INF", raw_name="ENCRYPTION.XML", lead="", middle="")
    @example(raw_folder="META-INF", raw_name="encryption.xml", lead="", middle="./")
    @given(raw_folder=any_case("meta-inf"), raw_name=any_case("encryption.xml"),
           lead=st.sampled_from(["", "/", "./", "../", "\\", "x/../"]),
           middle=st.sampled_from(["", "./", "/", "y/../", ".\\"]))
    def test_every_spelling_of_the_drm_file_is_refused(self, raw_folder, raw_name, lead, middle):
        for slash in ("/", "\\"):
            member = f"{lead}{raw_folder}{slash}{middle}{raw_name}"
            with self.assertRaises(importer.ImportRefused, msg=member) as ctx:
                importer._validate_epub_bytes(build_epub(extra_members={member: "<encryption/>"}))
            self.assertIn("encrypted", str(ctx.exception).lower())

    def test_capture_rejects_case_variant_encryption_xml_end_to_end(self):
        drm_epub = build_epub(extra_members={"META-INF/./ENCRYPTION.XML": "<encryption/>"})
        self.server.route("/1.epub", drm_epub, headers=dict(EPUB_HEADERS))
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        self.assertEqual(status["status"], "failed")
        self.assertIsNone(status["confirmation_token"])
        self.assertIn("encrypted", status["error"].lower())
        self.assertEqual(self.staging_files(), [])

    def test_fd_sha256_and_bytes_refuses_symlink_and_non_regular_files(self):
        outside = Path(self.data_dir) / "outside.bin"
        payload = b"SYNTHETIC-REGULAR-CONTENT"
        outside.write_bytes(payload)
        digest, raw = importer._fd_sha256_and_bytes(str(outside), len(payload), 1024)
        self.assertEqual(raw, payload)
        self.assertEqual(digest, hashlib.sha256(payload).hexdigest())

        subdir = Path(self.data_dir) / "not-a-file"
        subdir.mkdir()
        with self.assertRaises(importer.ImportRefused) as ctx:
            importer._fd_sha256_and_bytes(str(subdir), subdir.stat().st_size, 1024)
        self.assertEqual(ctx.exception.status, 409)

        real_fstat = os.fstat
        def non_regular_fstat(fd):
            st = real_fstat(fd)
            return os.stat_result((stat.S_IFIFO | 0o600,) + tuple(st[1:]))

        with mock.patch("calibre_import.os.fstat", side_effect=non_regular_fstat):
            with self.assertRaises(importer.ImportRefused) as ctx:
                importer._fd_sha256_and_bytes(str(outside), len(payload), 1024)
            self.assertEqual(ctx.exception.status, 409)

        link = Path(self.data_dir) / "opds-link.epub"
        create_test_symlink_or_skip(link, outside)
        with self.assertRaises(importer.ImportRefused) as ctx:
            importer._fd_sha256_and_bytes(str(link), len(payload), 1024)
        self.assertEqual(ctx.exception.status, 409)

        # Even if a symlink appears between lstat and os.open, O_NOFOLLOW refuses it.
        if hasattr(os, "O_NOFOLLOW"):
            outside_stat = os.stat(outside)
            with mock.patch("calibre_import.os.lstat", return_value=outside_stat):
                with self.assertRaises(importer.ImportRefused) as ctx:
                    importer._fd_sha256_and_bytes(str(link), len(payload), 1024)
                self.assertEqual(ctx.exception.status, 409)

        # Dangling symlink fails cleanly via pre-open lstat instead of FileNotFoundError.
        dangling = Path(self.data_dir) / "opds-dangling.epub"
        create_test_symlink_or_skip(dangling, Path(self.data_dir) / "missing-target.bin")
        with self.assertRaises(importer.ImportRefused) as ctx:
            importer._fd_sha256_and_bytes(str(dangling), 0, 1024)
        self.assertEqual(ctx.exception.status, 409)

        # Real FIFO and FIFO swapped after lstat never block and fail with 409.
        if hasattr(os, "mkfifo"):
            fifo = Path(self.data_dir) / "opds-pipe.epub"
            os.mkfifo(fifo)
            with self.assertRaises(importer.ImportRefused) as ctx:
                importer._fd_sha256_and_bytes(str(fifo), 0, 1024)
            self.assertEqual(ctx.exception.status, 409)
            outside_stat = os.lstat(outside)
            with mock.patch("calibre_import.os.lstat", return_value=outside_stat):
                with self.assertRaises(importer.ImportRefused) as ctx:
                    importer._fd_sha256_and_bytes(str(fifo), 0, 1024)
                self.assertEqual(ctx.exception.status, 409)

        # FreeBSD O_NOFOLLOW (EMLINK) and directory races (EISDIR) convert to 409 too.
        for err_no, err_msg in ((errno.EMLINK, "Too many links"),
                                (errno.EISDIR, "Is a directory")):
            with self.subTest(errno=err_no):
                with mock.patch("calibre_import.os.open",
                                side_effect=OSError(err_no, err_msg)):
                    with self.assertRaises(importer.ImportRefused) as ctx:
                        importer._fd_sha256_and_bytes(str(outside), len(payload), 1024)
                    self.assertEqual(ctx.exception.status, 409)

        # Even without O_NOFOLLOW (e.g. Windows), dangling symlink, inode swap, or half-zero st_ino is refused.
        other = Path(self.data_dir) / "other.bin"
        other.write_bytes(payload)
        other_stat = os.lstat(other)
        with (mock.patch.object(importer.os, "O_NOFOLLOW", create=True),
              mock.patch.object(importer.os, "O_NONBLOCK", create=True)):
            delattr(importer.os, "O_NOFOLLOW")
            delattr(importer.os, "O_NONBLOCK")
            with self.assertRaises(importer.ImportRefused) as ctx:
                importer._fd_sha256_and_bytes(str(dangling), 0, 1024)
            self.assertEqual(ctx.exception.status, 409)
            with mock.patch("calibre_import.os.lstat", return_value=other_stat):
                with self.assertRaises(importer.ImportRefused) as ctx:
                    importer._fd_sha256_and_bytes(str(outside), len(payload), 1024)
                self.assertEqual(ctx.exception.status, 409)
        zero_ino = os.stat_result((other_stat.st_mode, 0) + tuple(other_stat[2:]))
        with mock.patch("calibre_import.os.lstat", return_value=zero_ino):
            with self.assertRaises(importer.ImportRefused) as ctx:
                importer._fd_sha256_and_bytes(str(outside), len(payload), 1024)
            self.assertEqual(ctx.exception.status, 409)


class EvictionAndBoundsTests(ImportMixin):
    def _seed_job(self, service, token, *, status, created_at, updated_at=None,
                  path=None, confirmation_token=None):
        service._jobs[token] = {
            "token": token,
            "status": status,
            "revision": 1,
            "created_at": created_at,
            "updated_at": created_at if updated_at is None else updated_at,
            "cancel": threading.Event(),
            "path": path,
            "error": "",
            "confirmation_token": confirmation_token,
            "preview_token": None,
            "review_token": None,
            "review_destination_url": None,
            "review_operation": None,
        }

    def _seed_conf(self, service, token, *, job_token, created_at,
                   path=None, import_started=False):
        service._confirmations[token] = {
            "token": token,
            "job_token": job_token,
            "revision": 1,
            "stable_id": "urn:synthetic:1",
            "acquisition_href": f"{self.origin}/1.epub",
            "final_url": f"{self.origin}/1.epub",
            "sha256": "0" * 64,
            "size_bytes": 16,
            "path": path,
            "provider": {"title": "One", "authors": ["Synthetic Author"]},
            "created_at": created_at,
            "import_started": import_started,
        }

    def test_eviction_prefers_terminal_and_preserves_captured_and_importing_jobs(self):
        token = self.browse_preview()
        for status, import_started in (("captured", False), ("importing", True)):
            with self.subTest(status=status):
                sub = Path(self.data_dir) / f"evict-{status}"
                sub.mkdir()
                now = time.monotonic()
                service = importer.CalibreImportService(
                    str(sub), catalog=self.catalog,
                    max_upload_bytes=512 * 1024 ** 2, max_jobs=2)
                os.makedirs(service._staging_dir, exist_ok=True)
                staged = Path(service._staging_dir) / "opds-one.epub"
                staged.write_bytes(b"PK\x03\x04synthetic")
                self._seed_job(service, "j1", status=status, created_at=now - 20,
                               path=str(staged), confirmation_token="c1")
                self._seed_conf(service, "c1", job_token="j1", created_at=now - 20,
                                path=str(staged), import_started=import_started)
                self._seed_job(service, "j2", status="failed", created_at=now - 10)

                with mock.patch.object(service, "_run_capture", lambda *args: None):
                    new_job = service.start_capture(token)

                self.assertIn("j1", service._jobs)
                self.assertIn("c1", service._confirmations)
                self.assertTrue(staged.exists())
                self.assertNotIn("j2", service._jobs)
                self.assertIn(new_job, service._jobs)
                self.assertLessEqual(len(service._jobs), 2)

    def test_eviction_never_evicts_active_jobs_and_refuses_when_full(self):
        token = self.browse_preview()
        for active_pair in (("importing", "capturing"), ("pending", "importing")):
            with self.subTest(active_pair=active_pair):
                sub = Path(self.data_dir) / f"full-{active_pair[0]}-{active_pair[1]}"
                sub.mkdir()
                now = time.monotonic()
                service = importer.CalibreImportService(
                    str(sub), catalog=self.catalog,
                    max_upload_bytes=512 * 1024 ** 2, max_jobs=2)
                os.makedirs(service._staging_dir, exist_ok=True)
                staged = Path(service._staging_dir) / "opds-active.epub"
                staged.write_bytes(b"PK\x03\x04synthetic")
                self._seed_job(service, "j1", status=active_pair[0], created_at=now - 20,
                               path=str(staged), confirmation_token="c1")
                self._seed_conf(service, "c1", job_token="j1", created_at=now - 20,
                                path=str(staged), import_started=(active_pair[0] == "importing"))
                self._seed_job(service, "j2", status=active_pair[1], created_at=now - 10)

                with self.assertRaises(importer.ImportRefused) as ctx:
                    service.start_capture(token)
                self.assertEqual(ctx.exception.status, 409)
                self.assertEqual(set(service._jobs), {"j1", "j2"})
                self.assertIn("c1", service._confirmations)
                self.assertTrue(staged.exists())
                self.assertIsNone(service._live_job)

        # Active import_started confirmation without a free confirmation slot refuses atomically.
        sub = Path(self.data_dir) / "full-conf-only"
        sub.mkdir()
        now = time.monotonic()
        service = importer.CalibreImportService(
            str(sub), catalog=self.catalog,
            max_upload_bytes=512 * 1024 ** 2, max_jobs=1)
        self._seed_job(service, "j_failed", status="failed", created_at=now - 20)
        self._seed_conf(service, "c_imp", job_token="j_gone", created_at=now - 15,
                        import_started=True)
        with self.assertRaises(importer.ImportRefused) as ctx:
            service.start_capture(token)
        self.assertEqual(ctx.exception.status, 409)
        self.assertIn("j_failed", service._jobs)
        self.assertIn("c_imp", service._confirmations)

    def test_eviction_and_purge_drop_matching_confirmations_and_bound_confirmations(self):
        token = self.browse_preview()

        # 1. Evicting a captured job drops its confirmation and deletes its staged file.
        sub1 = Path(self.data_dir) / "evict-drop-conf"
        sub1.mkdir()
        now = time.monotonic()
        svc1 = importer.CalibreImportService(
            str(sub1), catalog=self.catalog,
            max_upload_bytes=512 * 1024 ** 2, max_jobs=1)
        os.makedirs(svc1._staging_dir, exist_ok=True)
        staged1 = Path(svc1._staging_dir) / "opds-evict.epub"
        staged1.write_bytes(b"PK\x03\x04synthetic")
        self._seed_job(svc1, "j1", status="captured", created_at=now - 20,
                       path=str(staged1), confirmation_token="c1")
        self._seed_conf(svc1, "c1", job_token="j1", created_at=now - 20,
                        path=str(staged1), import_started=False)
        with mock.patch.object(svc1, "_run_capture", lambda *args: None):
            j_new = svc1.start_capture(token)
        self.assertNotIn("j1", svc1._jobs)
        self.assertNotIn("c1", svc1._confirmations)
        self.assertFalse(staged1.exists())
        self.assertIn(j_new, svc1._jobs)

        # 2. TTL purge of an expired job drops its confirmation even if confirmation is newer.
        sub2 = Path(self.data_dir) / "purge-drop-conf"
        sub2.mkdir()
        clock_now = [100.0]
        svc2 = importer.CalibreImportService(
            str(sub2), catalog=self.catalog,
            max_upload_bytes=512 * 1024 ** 2, ttl=5.0, clock=lambda: clock_now[0])
        os.makedirs(svc2._staging_dir, exist_ok=True)
        staged2 = Path(svc2._staging_dir) / "opds-purge.epub"
        staged2.write_bytes(b"PK\x03\x04synthetic")
        self._seed_job(svc2, "j_old", status="captured", created_at=90.0, updated_at=90.0,
                       path=str(staged2), confirmation_token="c_newer")
        self._seed_conf(svc2, "c_newer", job_token="j_old", created_at=99.0,
                        path=str(staged2), import_started=False)
        svc2.purge_expired()
        self.assertNotIn("j_old", svc2._jobs)
        self.assertNotIn("c_newer", svc2._confirmations)
        self.assertFalse(staged2.exists())

        # 3. Orphaned confirmations are bounded to max_jobs while preserving active imports.
        sub3 = Path(self.data_dir) / "bound-confs"
        sub3.mkdir()
        now = time.monotonic()
        svc3 = importer.CalibreImportService(
            str(sub3), catalog=self.catalog,
            max_upload_bytes=512 * 1024 ** 2, max_jobs=2)
        self._seed_job(svc3, "j_imp", status="importing", created_at=now - 30,
                       confirmation_token="c_active")
        self._seed_conf(svc3, "c_active", job_token="j_imp", created_at=now - 30,
                        import_started=True)
        for idx in range(5):
            self._seed_conf(svc3, f"c_orphan_{idx}", job_token=f"j_missing_{idx}",
                            created_at=now - 25 + idx, import_started=False)
        allow_capture = threading.Event()
        abort_capture = threading.Event()
        worker_done = threading.Event()
        real_run_capture = svc3._run_capture

        def gated_run_capture(*args):
            try:
                if allow_capture.wait(timeout=15.0) and not abort_capture.is_set():
                    real_run_capture(*args)
            finally:
                worker_done.set()

        job_live = None
        try:
            with mock.patch.object(svc3, "_run_capture", gated_run_capture):
                job_live = svc3.start_capture(token)
            self.assertLessEqual(len(svc3._confirmations), 1)
            self.assertEqual(set(svc3._confirmations), {"c_active"})
            self.assertIn("c_active", svc3._confirmations)
        except BaseException:
            abort_capture.set()
            raise
        finally:
            allow_capture.set()
            if job_live is not None and abort_capture.is_set():
                worker_done.wait(timeout=5.0)
        deadline = time.monotonic() + 15.0
        st = None
        while time.monotonic() < deadline:
            st = svc3.get_capture_status(job_live)
            if st["status"] != "capturing":
                break
            time.sleep(0.05)
        self.assertEqual(st["status"], "captured")
        self.assertLessEqual(len(svc3._confirmations), 2)
        self.assertEqual(set(svc3._confirmations), {"c_active", st["confirmation_token"]})
        self.assertIn("c_active", svc3._confirmations)
        self.assertIn(st["confirmation_token"], svc3._confirmations)
        svc3.discard_capture(st["confirmation_token"])
        self.assertTrue(worker_done.wait(timeout=5.0))

    def test_eviction_priority_and_max_jobs_validation_and_failed_unlink(self):
        for bad_max in (0, -1, True):
            with self.subTest(bad_max=bad_max):
                with self.assertRaises(ValueError):
                    importer.CalibreImportService(
                        self.data_dir, catalog=self.catalog,
                        max_upload_bytes=512 * 1024 ** 2, max_jobs=bad_max)

        token = self.browse_preview()
        # Priority order: terminal ("imported") evicted before "review_required" before "captured".
        sub = Path(self.data_dir) / "evict-priority"
        sub.mkdir()
        now = time.monotonic()
        svc = importer.CalibreImportService(
            str(sub), catalog=self.catalog,
            max_upload_bytes=512 * 1024 ** 2, max_jobs=3)
        self._seed_job(svc, "j_cap", status="captured", created_at=now - 30)
        self._seed_job(svc, "j_rev", status="review_required", created_at=now - 20)
        self._seed_job(svc, "j_imp", status="imported", created_at=now - 10)
        with mock.patch.object(svc, "_run_capture", lambda *args: None):
            j_new = svc.start_capture(token)
        self.assertNotIn("j_imp", svc._jobs)
        self.assertIn("j_rev", svc._jobs)
        self.assertIn("j_cap", svc._jobs)
        svc._jobs[j_new]["status"] = "cancelled"
        svc._live_job = None
        # Next eviction drops the oldest terminal job ("cancelled"), still keeping review_required + captured.
        with mock.patch.object(svc, "_run_capture", lambda *args: None):
            j_new2 = svc.start_capture(token)
        self.assertNotIn(j_new, svc._jobs)
        self.assertIn("j_rev", svc._jobs)
        self.assertIn("j_cap", svc._jobs)
        svc._jobs[j_new2]["status"] = "captured"
        svc._live_job = None
        # With no terminal jobs left, "review_required" is evicted before "captured".
        with mock.patch.object(svc, "_run_capture", lambda *args: None):
            svc.start_capture(token)
        self.assertNotIn("j_rev", svc._jobs)
        self.assertIn("j_cap", svc._jobs)

        # Failed unlink during eviction refuses with 409 without registering a new live job.
        sub_fail = Path(self.data_dir) / "evict-unlink-fail"
        sub_fail.mkdir()
        svc_fail = importer.CalibreImportService(
            str(sub_fail), catalog=self.catalog,
            max_upload_bytes=512 * 1024 ** 2, max_jobs=1)
        os.makedirs(svc_fail._staging_dir, exist_ok=True)
        staged = Path(svc_fail._staging_dir) / "opds-stuck.epub"
        staged.write_bytes(b"PK\x03\x04synthetic")
        self._seed_job(svc_fail, "j_cap", status="captured", created_at=now - 20,
                       path=str(staged), confirmation_token="c_cap")
        self._seed_conf(svc_fail, "c_cap", job_token="j_cap", created_at=now - 20,
                        path=str(staged), import_started=False)
        with mock.patch("os.unlink", side_effect=OSError("locked")):
            with self.assertRaises(importer.ImportRefused) as ctx:
                svc_fail.start_capture(token)
        self.assertEqual(ctx.exception.status, 409)
        self.assertIsNone(svc_fail._live_job)
        self.assertEqual(svc_fail._jobs, {})
        self.assertEqual(svc_fail._confirmations, {})
        self.assertTrue(staged.exists())

    def test_ttl_expiry_of_confirmation_releases_live_job_without_extending_ttl(self):
        token = self.browse_preview()
        clock_now = [100.0]
        svc = importer.CalibreImportService(
            self.data_dir, catalog=self.catalog,
            max_upload_bytes=512 * 1024 ** 2, ttl=5.0, clock=lambda: clock_now[0])
        os.makedirs(svc._staging_dir, exist_ok=True)
        staged = Path(svc._staging_dir) / "opds-skew.epub"
        staged.write_bytes(b"PK\x03\x04synthetic")
        self._seed_job(svc, "j1", status="captured", created_at=99.0, updated_at=100.5,
                       path=str(staged), confirmation_token="c1")
        self._seed_conf(svc, "c1", job_token="j1", created_at=100.0,
                        path=str(staged), import_started=False)
        svc._live_job = "j1"
        clock_now[0] = 105.2
        svc.purge_expired()
        self.assertEqual(svc._jobs["j1"]["status"], "stale")
        self.assertEqual(svc._jobs["j1"]["updated_at"], 100.5)
        self.assertNotIn("c1", svc._confirmations)
        self.assertIsNone(svc._live_job)
        self.assertFalse(staged.exists())
        with mock.patch.object(svc, "_run_capture", lambda *args: None):
            j2 = svc.start_capture(token)
        self.assertIn(j2, svc._jobs)
        clock_now[0] = 105.7
        svc.purge_expired()
        self.assertNotIn("j1", svc._jobs)
        self.assertIn(j2, svc._jobs)

    def test_a_finished_import_can_still_be_asked_for_after_the_time_limit(self):
        # The page asks for the job after a lost import answer (#4093): "imported"
        # is the only proof that the book was published, so TTL must not drop it.
        clock_now = [100.0]
        self.service._clock = lambda: clock_now[0]
        job = self.service.start_capture(self.browse_preview())
        status = self.wait_captured(job)
        self.service.import_confirmed(status["confirmation_token"], status["sha256"],
                                      lambda raw, name: {"stored_filename": name})
        clock_now[0] += 10 * self.service._ttl
        self.service.purge_expired()
        self.assertEqual(self.service.get_capture_status(job)["status"], "imported")
        self.assertEqual(self.staging_files(), [])
        # The job cap still drops it, before any job that a user can act on.
        self.service._max_jobs = 1
        with mock.patch.object(self.service, "_run_capture", lambda *args: None):
            self.service.start_capture(self.browse_preview())
        with self.assertRaises(importer.ImportRefused):
            self.service.get_capture_status(job)

    def test_purge_and_eviction_guards_for_active_imports_shared_paths_and_review_expiry(self):
        # 1. TTL purge preserves a job linked to an import_started confirmation,
        # drops expired review_required jobs, and never unlinks a path still tracked
        # by another active record.
        sub = Path(self.data_dir) / "purge-guards"
        sub.mkdir()
        clock_now = [100.0]
        svc = importer.CalibreImportService(
            str(sub), catalog=self.catalog,
            max_upload_bytes=512 * 1024 ** 2, ttl=5.0, clock=lambda: clock_now[0])
        os.makedirs(svc._staging_dir, exist_ok=True)
        imp_file = Path(svc._staging_dir) / "opds-imp-guard.epub"
        imp_file.write_bytes(b"PK\x03\x04synthetic")
        shared_file = Path(svc._staging_dir) / "opds-shared-guard.epub"
        shared_file.write_bytes(b"PK\x03\x04synthetic")

        self._seed_job(svc, "j_imp_link", status="captured", created_at=90.0, updated_at=90.0,
                       path=str(imp_file), confirmation_token="c_imp_link")
        self._seed_conf(svc, "c_imp_link", job_token="j_imp_link", created_at=90.0,
                        path=str(imp_file), import_started=True)
        self._seed_job(svc, "j_review", status="review_required", created_at=90.0, updated_at=90.0)
        self._seed_job(svc, "j_expired_shared", status="captured", created_at=90.0, updated_at=90.0,
                       path=str(shared_file))
        self._seed_job(svc, "j_active_shared", status="importing", created_at=99.0, updated_at=99.0,
                       path=str(shared_file), confirmation_token="c_active_shared")
        self._seed_conf(svc, "c_active_shared", job_token="j_active_shared", created_at=99.0,
                        path=str(shared_file), import_started=True)

        svc.purge_expired()

        self.assertIn("j_imp_link", svc._jobs)
        self.assertIn("c_imp_link", svc._confirmations)
        self.assertTrue(imp_file.exists())
        self.assertNotIn("j_review", svc._jobs)
        with self.assertRaises(importer.ImportRefused) as ctx:
            svc.get_capture_status("j_review")
        self.assertEqual(ctx.exception.status, 410)
        self.assertNotIn("j_expired_shared", svc._jobs)
        self.assertIn("j_active_shared", svc._jobs)
        self.assertTrue(shared_file.exists())

        # 2. _get_evictable_jobs_locked never selects _live_job even if its status is captured.
        self._seed_job(svc, "j_live_cap", status="captured", created_at=99.0, updated_at=99.0)
        with svc._lock:
            svc._live_job = "j_live_cap"
            evictable = svc._get_evictable_jobs_locked()
        self.assertNotIn("j_live_cap", evictable)

    def test_mismatched_active_conf_and_run_capture_cap_and_unlink_atomicity(self):
        token = self.browse_preview()
        now = time.monotonic()
        # A terminal-status job linked to an import_started confirmation is never evicted.
        sub1 = Path(self.data_dir) / "mismatched-active-conf"
        sub1.mkdir()
        svc1 = importer.CalibreImportService(
            str(sub1), catalog=self.catalog,
            max_upload_bytes=512 * 1024 ** 2, max_jobs=1)
        self._seed_job(svc1, "j1", status="failed", created_at=now - 10,
                       confirmation_token="c1")
        self._seed_conf(svc1, "c1", job_token="j1", created_at=now - 10,
                        import_started=True)
        with self.assertRaises(importer.ImportRefused) as ctx:
            svc1.start_capture(token)
        self.assertEqual(ctx.exception.status, 409)
        self.assertIn("j1", svc1._jobs)
        self.assertIn("c1", svc1._confirmations)

        # _run_capture enforces max_jobs on _confirmations when an active conf appears mid-capture.
        sub2 = Path(self.data_dir) / "rc-conf-cap"
        sub2.mkdir()
        svc2 = importer.CalibreImportService(
            str(sub2), catalog=self.catalog,
            max_upload_bytes=512 * 1024 ** 2, max_jobs=1)
        os.makedirs(svc2._staging_dir, exist_ok=True)
        with mock.patch.object(svc2, "_run_capture", lambda *args: None):
            j_rc = svc2.start_capture(token)
        cap_file = Path(svc2._staging_dir) / "opds-rc-new.epub"

        def racing_capture(*args, **kwargs):
            cap_file.write_bytes(EPUB_SMALL)
            with svc2._lock:
                self._seed_conf(svc2, "c_race", job_token="j_other", created_at=now - 5,
                                import_started=True)
            return mock.Mock(
                path=str(cap_file), size_bytes=len(EPUB_SMALL),
                sha256=hashlib.sha256(EPUB_SMALL).hexdigest(),
                final_url=f"{self.origin}/1.epub")

        with mock.patch("calibre_opds.capture_epub", side_effect=racing_capture):
            svc2._run_capture(j_rc, self.catalog.get_capture_binding(token))
        self.assertEqual(svc2.get_capture_status(j_rc)["status"], "failed")
        self.assertEqual(set(svc2._confirmations), {"c_race"})
        self.assertIsNone(svc2._live_job)
        self.assertFalse(cap_file.exists())

        # _run_capture unlinks evicted confirmation files under the lock (no residue 409 window).
        sub3 = Path(self.data_dir) / "rc-evict-atomic"
        sub3.mkdir()
        svc3 = importer.CalibreImportService(
            str(sub3), catalog=self.catalog,
            max_upload_bytes=512 * 1024 ** 2, max_jobs=1)
        os.makedirs(svc3._staging_dir, exist_ok=True)
        with mock.patch.object(svc3, "_run_capture", lambda *args: None):
            j_atomic = svc3.start_capture(token)
        old_file = Path(svc3._staging_dir) / "opds-old.epub"
        new_file = Path(svc3._staging_dir) / "opds-new.epub"
        deleted_while_locked = []
        real_del = svc3._delete_owned

        def capture_with_old(*args, **kwargs):
            old_file.write_bytes(EPUB_SMALL)
            new_file.write_bytes(EPUB_SMALL)
            with svc3._lock:
                self._seed_conf(svc3, "c_old", job_token="j_old", created_at=now - 5,
                                path=str(old_file), import_started=False)
            return mock.Mock(
                path=str(new_file), size_bytes=len(EPUB_SMALL),
                sha256=hashlib.sha256(EPUB_SMALL).hexdigest(),
                final_url=f"{self.origin}/1.epub")

        def track_del(path):
            if path == str(old_file):
                result = []
                probe_t = threading.Thread(
                    target=lambda: result.append(svc3._lock.acquire(blocking=False)))
                probe_t.start()
                probe_t.join()
                if result[0]:
                    svc3._lock.release()
                deleted_while_locked.append(not result[0])
            return real_del(path)

        with (mock.patch("calibre_opds.capture_epub", side_effect=capture_with_old),
              mock.patch.object(svc3, "_delete_owned", side_effect=track_del)):
            svc3._run_capture(j_atomic, self.catalog.get_capture_binding(token))
        self.assertEqual(deleted_while_locked, [True])
        self.assertFalse(old_file.exists())
        st_atomic = svc3.get_capture_status(j_atomic)
        svc3.discard_capture(st_atomic["confirmation_token"])
        with mock.patch.object(svc3, "_run_capture", lambda *args: None):
            svc3.start_capture(token)


class TamperLifecycleTests(ImportMixin):
    def test_tampered_staged_file_refused_before_authority(self):
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        staged = self.staging_files()[0]
        (Path(self.data_dir) / "calibre_staging" / staged).write_bytes(
            b"PK\x03\x04" + b"replaced" * 500)
        uploaded = []
        with self.assertRaises(importer.ImportRefused):
            self.service.import_confirmed(
                status["confirmation_token"], status["sha256"],
                lambda raw, name: uploaded.append(name))
        self.assertEqual(uploaded, [])

    def test_wrong_digest_then_duplicate_import_refused(self):
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        with self.assertRaises(importer.ImportRefused):
            self.service.import_confirmed(
                status["confirmation_token"], "0" * 64,
                lambda raw, name: {"stored_filename": "x.txt"})
        result = self.service.import_confirmed(
            status["confirmation_token"], status["sha256"],
            lambda raw, name: {"stored_filename": "x.txt"})
        self.assertEqual(result["upload"]["stored_filename"], "x.txt")
        with self.assertRaises(importer.ImportRefused):
            self.service.import_confirmed(
                status["confirmation_token"], status["sha256"],
                lambda raw, name: {"stored_filename": "y.txt"})

    def test_concurrent_capture_refused_while_live(self):
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        with self.assertRaises(importer.ImportRefused):
            self.service.start_capture(token)
        self.service.discard_capture(status["confirmation_token"])
        job2 = self.service.start_capture(token)
        self.assertEqual(self.wait_captured(job2)["status"], "captured")
        self.service.discard_capture(
            self.service.get_capture_status(job2)["confirmation_token"])

    def test_cancel_during_dribble_cleans_up(self):
        self.server.route_dribble(
            "/1.epub", total=2 * 1024 * 1024, interval=0.02,
            content_type="application/epub+zip",
            prefix=b"PK\x03\x04" + b"s" * 60)
        token = self.browse_preview()
        job = self.service.start_capture(token)
        self.service.cancel_capture(job)
        status = self.wait_captured(job, timeout=20.0)
        self.assertEqual(status["status"], "cancelled")
        self.assertIsNone(status["confirmation_token"])
        self.assertEqual(self.staging_files(), [])

    def test_missing_password_refused(self):
        token = self.browse_preview()  # preview valid while password exists
        self.vault.store.clear()  # vault entry removed out from under us
        with self.assertRaises(cat.CatalogError) as ctx:
            self.catalog.get_capture_binding(token)
        self.assertIn("password", str(ctx.exception))
        with self.assertRaises(cat.CatalogError):
            self.service.start_capture(token)

    def test_config_change_stales_pending_capture(self):
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        self.assertEqual(status["status"], "captured")
        self.catalog.save_config(f"{self.origin}/opds2", username="")
        self.service.on_config_changed()
        with self.assertRaises(importer.ImportRefused):
            self.service.import_confirmed(
                status["confirmation_token"], status["sha256"],
                lambda raw, name: {"stored_filename": "x.txt"})
        self.assertEqual(self.staging_files(), [])

    def test_ttl_expires_unconfirmed_capture(self):
        now = [time.monotonic()]
        service = importer.CalibreImportService(
            self.data_dir, catalog=self.catalog, max_upload_bytes=512 * 1024 ** 2,
            ttl=5.0, clock=lambda: now[0])
        self.service = service
        token = self.browse_preview()
        job = service.start_capture(token)
        status = self.wait_captured(job)
        self.assertEqual(status["status"], "captured")
        now[0] += 10.0  # advance past TTL without waiting
        with self.assertRaises(importer.ImportRefused):
            service.discard_capture(status["confirmation_token"])
        self.assertEqual(self.staging_files(), [])


class CrossOriginTests(ImportMixin):
    def test_exact_approval_credentials_stay_on_origin_a(self):
        other = start_server()
        self.addCleanup(stop_server, other)
        self.server.route("/opds", feed_xml(
            "F", [("1", "One", "Synthetic Author", "S", "1",
                   f"{other.origin}/book.epub", "application/epub+zip")]))
        other.route("/book.epub", EPUB_BIG, headers=dict(EPUB_HEADERS))
        token = self.browse_preview()
        review = self.catalog.request_capture_review(token)
        self.assertTrue(review["review_required"])
        self.assertNotIn("origin_b", str(review))  # opaque token only
        approved = self.catalog.approve_capture_review(review["review_token"])
        self.assertTrue(approved["approved"])
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        self.assertEqual(status["status"], "captured")
        self.assertEqual(other.seen_auth, [("/book.epub", None)])
        self.assertEqual(self.server.seen_auth[0][0], "/opds")
        self.assertEqual(self.server.seen_auth[0][1],
                         opds.OpdsAuth(USER, PW).header_value())
        self.service.discard_capture(status["confirmation_token"])



class SnapshotTests(ImportMixin):
    def test_path_swap_after_verify_publishes_confirmed_snapshot(self):
        import routers.script as script
        uploads = Path(self.data_dir) / "uploads"
        uploads.mkdir()
        prior = uploads / "prior.txt"
        prior.write_text("Prior synthetic book text.", encoding="utf-8")
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        self.assertEqual(status["status"], "captured")
        sha_a = status["sha256"]
        staged = Path(self.data_dir) / "calibre_staging" / self.staging_files()[0]
        epub_b = build_epub(body_text="COMPLETELY DIFFERENT BODY " * 200)
        sha_b = hashlib.sha256(epub_b).hexdigest()
        self.assertNotEqual(sha_a, sha_b)
        seen_raw = []

        def uploader(raw_bytes, synthetic):
            seen_raw.append(raw_bytes)
            staged.write_bytes(epub_b)

            async def run():
                from fastapi import UploadFile
                handle = io.BytesIO(raw_bytes)
                try:
                    return await script.upload_file(
                        file=UploadFile(file=handle, filename=synthetic),
                        select_active=False, include_extraction_report=True,
                        docx_preview=False, docx_confirmed=False,
                        docx_preview_digest=None)
                finally:
                    handle.close()
            return asyncio.run(run())

        with patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(uploads)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", self.data_dir):
            result = self.service.import_confirmed(
                status["confirmation_token"], sha_a, uploader)
        self.assertEqual(hashlib.sha256(seen_raw[0]).hexdigest(), sha_a)
        self.assertEqual(result["sha256"], sha_a)
        self.assertEqual(result["provider"]["title"], "One")
        txt = (uploads / result["upload"]["stored_filename"]).read_text(encoding="utf-8")
        self.assertIn("Synthetic chapter sentence.", txt)
        self.assertNotIn("COMPLETELY DIFFERENT BODY", txt)
        companions = [p for p in uploads.iterdir()
                      if p.name != result["upload"]["stored_filename"]]
        combined = b"".join(p.read_bytes() for p in companions).decode("utf-8", "replace")
        self.assertIn(sha_a, combined)
        self.assertNotIn(sha_b, combined)
        self.assertEqual(prior.read_text(encoding="utf-8"), "Prior synthetic book text.")
        self.assertEqual(self.staging_files(), [])


class PreviewPurityTests(ImportMixin):
    def test_preview_is_pure_opds_metadata_zero_requests(self):
        token = self.browse_preview()
        before = list(self.server.seen_paths)
        preview = self.catalog.get_metadata_preview(token)
        self.assertEqual(preview["provider"]["title"], "One")
        self.assertEqual(preview["provider"]["authors"], ["Synthetic Author"])
        self.assertEqual(preview["provider"]["series"], "S")
        self.assertEqual(preview["stable_id"], "urn:synthetic:1")
        self.assertEqual(preview["user_editable"]["title"], "One")
        preview["user_editable"]["title"] = "Edited"
        again = self.catalog.get_metadata_preview(token)
        self.assertEqual(again["provider"]["title"], "One")
        self.assertEqual(again["user_editable"]["title"], "One")
        self.assertEqual(self.server.seen_paths, before)
        self.assertNotIn("/1.epub", self.server.seen_paths)
        self.assertEqual(self.staging_files(), [])

    def test_import_provenance_preserves_opds_origin(self):
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        self.assertEqual(status["status"], "captured")
        self.assertEqual(status["provider"]["title"], "One")
        self.assertEqual(status["provider"]["authors"], ["Synthetic Author"])
        self.assertEqual(status["source_identity"]["stable_id"], "urn:synthetic:1")
        self.assertNotEqual(status["provider"]["title"], "Injected OPF Title")
        self.assertNotEqual(status["source_identity"]["stable_id"], "urn:synthetic:opf-1")
        self.service.discard_capture(status["confirmation_token"])


class RedirectReviewTests(ImportMixin):
    def test_redirect_chain_a_b_c_reviews_and_credential_scoping(self):
        other_b = start_server()
        self.addCleanup(stop_server, other_b)
        other_c = start_server()
        self.addCleanup(stop_server, other_c)
        self.server.route("/opds", feed_xml(
            "F", [("1", "One", "Synthetic Author", "S", "1", "1.epub",
                   "application/epub+zip")]))
        self.server.route("/1.epub", b"", status=302,
                          headers={"Location": f"{other_b.origin}/book.epub"})
        other_b.route("/book.epub", b"", status=302,
                      headers={"Location": f"{other_c.origin}/book.epub"})
        other_c.route("/book.epub", EPUB_BIG, headers=dict(EPUB_HEADERS))
        token = self.browse_preview()
        self.assertFalse(self.catalog.request_capture_review(token)["review_required"])
        job = self.service.start_capture(token)
        st = self.wait_captured(job)
        self.assertEqual(st["status"], "review_required")
        self.assertTrue(st["review_token"])
        self.assertEqual(st["review_operation"], "capture")
        self.assertIn(other_b.origin, st["review_destination_url"])
        self.assertEqual(other_b.seen_paths, [])
        self.assertEqual(other_c.seen_paths, [])
        approved = self.catalog.approve_review(st["review_token"])
        self.assertTrue(approved["approved"])
        job2 = self.service.start_capture(token)
        st2 = self.wait_captured(job2)
        self.assertEqual(st2["status"], "review_required")
        self.assertTrue(st2["review_token"])
        self.assertIn(other_c.origin, st2["review_destination_url"])
        self.assertEqual(other_b.seen_paths, ["/book.epub"])
        self.assertEqual(other_b.seen_auth, [("/book.epub", None)])
        self.assertEqual(other_c.seen_paths, [])
        self.catalog.approve_review(st2["review_token"])
        job3 = self.service.start_capture(token)
        st3 = self.wait_captured(job3)
        self.assertEqual(st3["status"], "captured")
        self.assertEqual(st3["sha256"], hashlib.sha256(EPUB_BIG).hexdigest())
        self.assertEqual(other_c.seen_auth, [("/book.epub", None)])
        self.assertTrue(any(auth is not None for _p, auth in self.server.seen_auth))
        self.assertTrue(all(auth is None for _p, auth in other_b.seen_auth + other_c.seen_auth))
        self.service.discard_capture(st3["confirmation_token"])

    def test_cancel_review_required_is_terminal_and_new_capture_possible(self):
        other = start_server()
        self.addCleanup(stop_server, other)
        self.server.route("/opds", feed_xml(
            "F", [("1", "One", "Synthetic Author", "S", "1", "1.epub",
                   "application/epub+zip")]))
        self.server.route("/1.epub", b"", status=302,
                          headers={"Location": f"{other.origin}/book.epub"})
        other.route("/book.epub", EPUB_BIG, headers=dict(EPUB_HEADERS))
        token = self.browse_preview()
        job = self.service.start_capture(token)
        st = self.wait_captured(job)
        self.assertEqual(st["status"], "review_required")
        cancelled = self.service.cancel_capture(job)
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertFalse(cancelled["cancelling"])
        self.assertEqual(self.service.get_capture_status(job)["status"],
                         "cancelled")
        self.catalog.approve_review(st["review_token"])
        job2 = self.service.start_capture(token)
        st2 = self.wait_captured(job2)
        self.assertEqual(st2["status"], "captured")
        self.assertEqual(st2["sha256"], hashlib.sha256(EPUB_BIG).hexdigest())
        self.service.discard_capture(st2["confirmation_token"])

    def test_changed_redirect_target_requires_fresh_review(self):
        other = start_server()
        self.addCleanup(stop_server, other)
        self.server.route("/opds", feed_xml(
            "F", [("1", "One", "Synthetic Author", "S", "1", "1.epub",
                   "application/epub+zip")]))
        self.server.route("/1.epub", b"", status=302,
                          headers={"Location": f"{other.origin}/first.epub"})
        other.route("/first.epub", b"", status=302,
                    headers={"Location": f"{other.origin}/second.epub"})
        other.route("/second.epub", EPUB_BIG, headers=dict(EPUB_HEADERS))
        token = self.browse_preview()
        job = self.service.start_capture(token)
        st = self.wait_captured(job)
        self.assertEqual(st["status"], "review_required")
        self.assertIn("first.epub", st["review_destination_url"])
        self.catalog.approve_review(st["review_token"])
        job2 = self.service.start_capture(token)
        st2 = self.wait_captured(job2)
        self.assertEqual(st2["status"], "review_required")
        self.assertIn("second.epub", st2["review_destination_url"])
        self.assertEqual(other.seen_paths, ["/first.epub"])
        self.catalog.approve_review(st2["review_token"])
        job3 = self.service.start_capture(token)
        st3 = self.wait_captured(job3)
        self.assertEqual(st3["status"], "captured")
        self.service.discard_capture(st3["confirmation_token"])


class TruthfulStatusTests(ImportMixin):
    def test_capture_masks_credentials_in_download_and_file_errors(self):
        for error, state, expected in (
                (opds.OpdsError("Download refused: api_key=DummyFirst/DummyLast"),
                 "failed", "Download refused: api_key=[REDACTED]"),
                (OSError(5, "Remote failure%0Apassword=DummyFirst/DummyLast", "/srv/data/book.epub"),
                 "failed", "OSError (Remote failure%0Apassword=[REDACTED])")):
            with self.subTest(state=state, kind=type(error)), \
                    mock.patch.object(opds, "capture_epub", side_effect=error):
                status = self.wait_captured(self.service.start_capture(self.browse_preview()))
                self.assertEqual((state, expected), (status["status"], status["error"]))
                self.assertIsNone(status["confirmation_token"])

    def test_redirect_status_masks_the_key_but_approval_keeps_the_exact_destination(self):
        token = self.browse_preview()
        origin = "https://books.example"
        destination = origin + "/sk-Synthetic0123456789"
        error = opds.CrossOriginReviewRequired(origin, destination)
        with mock.patch.object(opds, "capture_epub", side_effect=error):
            status = self.wait_captured(self.service.start_capture(token))
        self.assertEqual("review_required", status["status"])
        self.assertEqual(f"cross-origin destination requires explicit review: {origin} ({origin}/[REDACTED])",
                         status["error"])
        self.assertEqual(origin + "/[REDACTED]", status["review_destination_url"])
        self.catalog.approve_review(status["review_token"])
        self.assertEqual({destination}, self.catalog.get_capture_binding(token)["approved_urls"])

    def test_capture_masks_archive_refusals_and_keeps_package_guidance(self):
        for reason, expected in (
                ("Invalid member: access_token=DummyFirst/DummyLast", "Invalid member: access_token=[REDACTED]"),
                ("Missing META-INF/container.xml", "Missing META-INF/container.xml")):
            with self.subTest(reason=reason), mock.patch(
                    "alexandria_alignment.validate_epub_archive", side_effect=ValueError(reason)):
                status = self.wait_captured(self.service.start_capture(self.browse_preview()))
                self.assertEqual("failed", status["status"])
                self.assertEqual("EPUB archive refused: " + expected, status["error"])

    def test_import_masks_upload_errors_and_keeps_the_refusal_status(self):
        for error, expected in (
                (RuntimeError("Upload denied: Bearer DummyToken123456789"),
                 "Import failed: RuntimeError: Upload denied: Bearer [REDACTED]"),
                (importer.ImportRefused(r"Upload denied\napi_key=DummyFirst/DummyLast", 409),
                 r"Upload denied\napi_key=[REDACTED]")):
            with self.subTest(kind=type(error)):
                job = self.service.start_capture(self.browse_preview())
                ready = self.wait_captured(job)
                with self.assertRaises(type(error)) as raised:
                    self.service.import_confirmed(ready["confirmation_token"], ready["sha256"],
                                                  mock.Mock(side_effect=error))
                status = self.service.get_capture_status(job)
                self.assertEqual(("failed", expected), (status["status"], status["error"]))
                if isinstance(error, importer.ImportRefused):
                    self.assertEqual((409, expected), (raised.exception.status, str(raised.exception)))
                self.assertEqual([], self.staging_files())

    def test_a_refused_file_of_an_import_is_named_without_its_folder(self):
        for error, expected in ((PermissionError(errno.EACCES, "Permission denied", "/synthetic/data/uploads/book.epub"),
                                 "PermissionError"),
                                (OSError(errno.ENAMETOOLONG, "File name too long", "/synthetic/data/" + "n" * 300),
                                 "Use a shorter name")):
            with self.subTest(expected=expected):
                job = self.service.start_capture(self.browse_preview())
                status = self.wait_captured(job)
                with self.assertRaises(OSError):
                    self.service.import_confirmed(status["confirmation_token"], status["sha256"],
                                                  mock.Mock(side_effect=error))
                shown = self.service.get_capture_status(job)["error"]
                self.assertIn(expected, shown)
                self.assertNotIn("Error: ", shown)   # The type is there once, or not at all.
                self.assertNotIn("/synthetic", shown)

    def test_uploader_failure_marks_failed_not_imported(self):
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        conf = status["confirmation_token"]

        def failing(raw, name):
            raise RuntimeError("authority boom")

        with self.assertRaises(RuntimeError):
            self.service.import_confirmed(conf, status["sha256"], failing)
        st2 = self.service.get_capture_status(job)
        self.assertEqual(st2["status"], "failed")
        self.assertIn("RuntimeError", st2["error"])
        self.assertEqual(self.staging_files(), [])
        with self.assertRaises(importer.ImportRefused):
            self.service.import_confirmed(conf, status["sha256"], failing)

    def test_success_importing_then_imported(self):
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        observed = []

        def ok(raw, name):
            observed.append(self.service.get_capture_status(job)["status"])
            return {"stored_filename": "x.txt"}

        result = self.service.import_confirmed(
            status["confirmation_token"], status["sha256"], ok)
        self.assertEqual(observed, ["importing"])
        self.assertEqual(result["upload"]["stored_filename"], "x.txt")
        self.assertEqual(self.service.get_capture_status(job)["status"], "imported")

    def test_discard_race_does_not_pop_importing_confirmation(self):
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        conf = status["confirmation_token"]

        def probing(raw, name):
            with self.assertRaises(importer.ImportRefused):
                self.service.discard_capture(conf)
            return {"stored_filename": "x.txt"}

        result = self.service.import_confirmed(conf, status["sha256"], probing)
        self.assertEqual(result["upload"]["stored_filename"], "x.txt")
        self.assertEqual(self.service.get_capture_status(job)["status"], "imported")

    def test_tamper_marks_failed_not_imported(self):
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        staged = self.staging_files()[0]
        (Path(self.data_dir) / "calibre_staging" / staged).write_bytes(
            b"PK\x03\x04" + b"replaced" * 500)
        with self.assertRaises(importer.ImportRefused):
            self.service.import_confirmed(
                status["confirmation_token"], status["sha256"],
                lambda raw, name: {"stored_filename": "x.txt"})
        self.assertEqual(self.service.get_capture_status(job)["status"], "failed")


class ConfigChangeTests(ImportMixin):
    def test_config_change_before_confirmation_prevents_mint(self):
        original = importer._validate_epub_bytes

        def validating_and_changing(raw):
            original(raw)
            self.catalog.save_config(f"{self.origin}/opds2", username="")
            self.service.on_config_changed()

        token = self.browse_preview()
        with mock.patch.object(importer, "_validate_epub_bytes",
                               side_effect=validating_and_changing):
            job = self.service.start_capture(token)
            st = self.wait_captured(job)
        self.assertNotEqual(st["status"], "captured")
        self.assertIsNone(st["confirmation_token"])
        self.assertIn(st["status"], ("failed", "cancelled", "stale"))
        self.assertEqual(self.staging_files(), [])

    def test_config_change_during_import_preserves_snapshot(self):
        import routers.script as script
        uploads = Path(self.data_dir) / "uploads"
        uploads.mkdir()
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        sha = status["sha256"]

        def changing_uploader(raw, synthetic):
            self.catalog.save_config(f"{self.origin}/opds2", username="")
            self.service.on_config_changed()

            async def run():
                from fastapi import UploadFile
                handle = io.BytesIO(raw)
                try:
                    return await script.upload_file(
                        file=UploadFile(file=handle, filename=synthetic),
                        select_active=False, include_extraction_report=True,
                        docx_preview=False, docx_confirmed=False,
                        docx_preview_digest=None)
                finally:
                    handle.close()
            return asyncio.run(run())

        with patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(uploads)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", self.data_dir):
            result = self.service.import_confirmed(
                status["confirmation_token"], sha, changing_uploader)
        self.assertEqual(result["sha256"], sha)
        self.assertEqual(self.service.get_capture_status(job)["status"], "imported")
        txt = (uploads / result["upload"]["stored_filename"]).read_text(encoding="utf-8")
        self.assertIn("Synthetic chapter sentence.", txt)
        self.assertEqual(self.staging_files(), [])

    def test_config_change_does_not_clear_capturing_slot(self):
        self.server.route_dribble(
            "/1.epub", total=2 * 1024 * 1024, interval=0.02,
            content_type="application/epub+zip",
            prefix=b"PK\x03\x04" + b"s" * 60)
        token = self.browse_preview()
        job = self.service.start_capture(token)
        time.sleep(0.15)
        self.service.on_config_changed()
        with self.assertRaises(importer.ImportRefused):
            self.service.start_capture(token)
        st = self.wait_captured(job, timeout=20.0)
        self.assertIn(st["status"], ("cancelled", "failed"))
        self.assertEqual(self.staging_files(), [])


class ResidueTests(ImportMixin):
    def test_injected_hash_error_cleans_up(self):
        token = self.browse_preview()
        with mock.patch.object(importer, "_fd_sha256_and_bytes",
                               side_effect=OSError("boom")):
            job = self.service.start_capture(token)
            st = self.wait_captured(job)
        self.assertEqual(st["status"], "failed")
        self.assertEqual(self.staging_files(), [])

    def test_validation_error_orphans_no_file(self):
        self.server.route("/1.epub", b"PK\x03\x04" + b"x" * 200,
                          headers=dict(EPUB_HEADERS))
        token = self.browse_preview()
        job = self.service.start_capture(token)
        st = self.wait_captured(job)
        self.assertEqual(st["status"], "failed")
        self.assertEqual(self.staging_files(), [])

    def test_restart_residue_blocks_new_capture(self):
        staging = Path(self.data_dir) / "calibre_staging"
        staging.mkdir(exist_ok=True)
        residue = staging / "opds-residue.epub"
        residue.write_bytes(EPUB_SMALL)
        service2 = importer.CalibreImportService(
            self.data_dir, catalog=self.catalog, max_upload_bytes=512 * 1024 ** 2)
        token = self.browse_preview()
        with self.assertRaises(importer.ImportRefused):
            service2.start_capture(token)
        self.assertTrue(residue.exists())
        self.assertEqual(self.staging_files(), ["opds-residue.epub"])
        residue.unlink()
        job = service2.start_capture(token)
        deadline = time.monotonic() + 15.0
        status = None
        while time.monotonic() < deadline:
            status = service2.get_capture_status(job)
            if status["status"] in ("captured", "failed", "cancelled", "stale",
                                    "review_required"):
                break
            time.sleep(0.05)
        self.assertEqual(status["status"], "captured")
        service2.discard_capture(status["confirmation_token"])

    def test_cleanup_failure_retains_residue_quota(self):
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        staged_path = Path(self.data_dir) / "calibre_staging" / self.staging_files()[0]
        with mock.patch("os.unlink", side_effect=OSError("cannot delete")):
            self.service.discard_capture(status["confirmation_token"])
        self.assertTrue(staged_path.exists())
        with self.assertRaises(importer.ImportRefused):
            self.service.start_capture(token)
        staged_path.unlink()
        job2 = self.service.start_capture(token)
        self.assertEqual(self.wait_captured(job2)["status"], "captured")
        self.service.discard_capture(
            self.service.get_capture_status(job2)["confirmation_token"])

    def test_overlapping_instance_blocked_by_residue(self):
        token = self.browse_preview()
        job = self.service.start_capture(token)
        status = self.wait_captured(job)
        service2 = importer.CalibreImportService(
            self.data_dir, catalog=self.catalog, max_upload_bytes=512 * 1024 ** 2)
        with self.assertRaises(importer.ImportRefused):
            service2.start_capture(token)
        self.service.discard_capture(status["confirmation_token"])
        job2 = service2.start_capture(token)
        deadline = time.monotonic() + 15.0
        status2 = None
        while time.monotonic() < deadline:
            status2 = service2.get_capture_status(job2)
            if status2["status"] in ("captured", "failed", "cancelled", "stale",
                                     "review_required"):
                break
            time.sleep(0.05)
        self.assertEqual(status2["status"], "captured")
        service2.discard_capture(status2["confirmation_token"])

    def test_ttl_purge_is_explicit_not_via_get(self):
        now = [time.monotonic()]
        service = importer.CalibreImportService(
            self.data_dir, catalog=self.catalog, max_upload_bytes=512 * 1024 ** 2,
            ttl=5.0, clock=lambda: now[0])
        self.service = service
        token = self.browse_preview()
        job = service.start_capture(token)
        status = self.wait_captured(job)
        self.assertEqual(status["status"], "captured")
        self.assertEqual(len(self.staging_files()), 1)
        now[0] += 10.0
        service.get_capture_status(job)
        self.assertEqual(len(self.staging_files()), 1)
        service.purge_expired()
        self.assertEqual(self.staging_files(), [])
        with self.assertRaises(importer.ImportRefused):
            service.get_capture_status(job)



class CleanupBeforeReleaseTests(ImportMixin):
    """No one may see a capture end, or take its slot, while its file is still staged (#4891)."""

    def assert_cleanup_comes_first(self, token, expected_status):
        """Hold the worker inside its cleanup and look at the service from outside."""
        cleaning, proceed = threading.Event(), threading.Event()
        self.addCleanup(proceed.set)
        real_discard = opds.discard_capture

        def held_discard(captured):
            cleaning.set()
            self.assertTrue(proceed.wait(15))
            real_discard(captured)

        with mock.patch.object(opds, "discard_capture", side_effect=held_discard) as discard:
            job = self.service.start_capture(token)
            self.assertTrue(cleaning.wait(15))
            held = self.service.get_capture_status(job)
            self.assertEqual(len(self.staging_files()), 1)
            self.assertEqual((held["status"], held["error"]), ("capturing", ""))
            with self.assertRaises(importer.ImportRefused) as refused:
                self.service.start_capture(token)
            self.assertEqual(refused.exception.status, 409)
            self.assertIn("already in progress", str(refused.exception))
            proceed.set()
            status = self.wait_captured(job)
            self.assertEqual(self.staging_files(), [])
            self.assertEqual(discard.call_count, 1)
        self.assertEqual(status["status"], expected_status)
        self.assertIsNone(status["confirmation_token"])
        return status

    def assert_next_capture_works(self, token):
        """Start at once; a leftover file or a slot still held would refuse this with a 409."""
        status = self.wait_captured(self.service.start_capture(token))
        self.assertEqual(status["status"], "captured")
        self.service.discard_capture(status["confirmation_token"])
        self.assertEqual(self.staging_files(), [])

    def test_a_refused_capture_deletes_its_file_before_it_reports_failed(self):
        token = self.browse_preview()
        with mock.patch.object(importer, "_validate_epub_bytes",
                               side_effect=importer.ImportRefused("EPUB archive refused: synthetic")):
            status = self.assert_cleanup_comes_first(token, "failed")
        self.assertEqual(status["error"], "EPUB archive refused: synthetic")
        self.assert_next_capture_works(token)

    def test_an_unexpected_error_deletes_the_file_before_it_reports_failed(self):
        token = self.browse_preview()
        with mock.patch.object(importer, "_fd_sha256_and_bytes", side_effect=OSError("boom")):
            status = self.assert_cleanup_comes_first(token, "failed")
        self.assertEqual(status["error"], "Capture failed: OSError")
        self.assert_next_capture_works(token)

    def test_a_cancelled_capture_deletes_its_file_before_it_reports_cancelled(self):
        token = self.browse_preview()
        with mock.patch.object(
                importer, "_validate_epub_bytes",
                side_effect=lambda raw: self.service.cancel_capture(self.service._live_job)):
            status = self.assert_cleanup_comes_first(token, "cancelled")
        self.assertEqual(status["error"], "Capture cancelled.")
        self.assert_next_capture_works(token)

    def test_a_cleanup_error_keeps_the_first_error_and_frees_the_slot(self):
        token = self.browse_preview()
        endings = (
            ("failed", "EPUB archive refused: synthetic",
             importer.ImportRefused("EPUB archive refused: synthetic")),
            ("failed", "Capture failed: RuntimeError", RuntimeError("synthetic")),
            ("cancelled", "Capture cancelled.", opds.CancelledError("cancelled")),
        )
        for cleanup_error in (PermissionError(13, "Permission denied"), RuntimeError("cleanup")):
            for expected_status, expected_error, failure in endings:
                with self.subTest(cleanup=type(cleanup_error).__name__, error=expected_error):
                    seen = []

                    def failing_discard(_captured, cleanup_error=cleanup_error, seen=seen):
                        live = self.service._live_job
                        seen.append(live and self.service.get_capture_status(live)["status"])
                        raise cleanup_error

                    with (mock.patch.object(importer, "_validate_epub_bytes", side_effect=failure),
                          mock.patch.object(opds, "discard_capture", side_effect=failing_discard)):
                        job = self.service.start_capture(token)
                        status = self.wait_captured(job)
                    self.assertEqual(seen, ["capturing"])
                    self.assertEqual((status["status"], status["error"]),
                                     (expected_status, expected_error))
                    # The file that could not be deleted still blocks the next capture.
                    self.assertEqual(len(self.staging_files()), 1)
                    with self.assertRaises(importer.ImportRefused) as refused:
                        self.service.start_capture(token)
                    self.assertEqual(refused.exception.status, 409)
                    self.assertIn("residue", str(refused.exception))
                    for name in self.staging_files():
                        (Path(self.data_dir) / "calibre_staging" / name).unlink()
        self.assert_next_capture_works(token)

    def test_a_new_capture_can_start_as_soon_as_the_last_one_shows_its_end(self):
        token = self.browse_preview()
        review = opds.CrossOriginReviewRequired("https://other.example")
        endings = (
            ("failed", "capture_epub", opds.OpdsError("synthetic")),
            ("cancelled", "capture_epub", opds.CancelledError("cancelled")),
            ("review_required", "capture_epub", review),
            ("failed", "discard_capture", OSError("synthetic")),
        )
        real_release = self.service._release_live
        for expected_status, name, failure in endings:
            with self.subTest(status=expected_status, where=name):
                seen = []

                def look_from_outside(job, seen=seen):
                    # A held lock hides the job; without it, others see it now.
                    if self.service._lock.acquire(blocking=False):
                        seen.append(self.service.get_capture_status(job)["status"])
                        self.service._lock.release()

                def release_with_rival(job, look_from_outside=look_from_outside):
                    rival = threading.Thread(target=look_from_outside, args=(job,))
                    rival.start()
                    rival.join(15)
                    real_release(job)

                with (mock.patch.object(opds, name, side_effect=failure),
                      mock.patch.object(importer, "_validate_epub_bytes",
                                        side_effect=importer.ImportRefused("synthetic")),
                      mock.patch.object(self.service, "_release_live",
                                        side_effect=release_with_rival) as release):
                    status = self.wait_captured(self.service.start_capture(token))
                self.assertEqual(status["status"], expected_status)
                self.assertEqual(release.call_count, 1)
                self.assertEqual(seen, [])
                for leftover in self.staging_files():
                    (Path(self.data_dir) / "calibre_staging" / leftover).unlink()
        self.assert_next_capture_works(token)

    def test_no_other_path_frees_the_slot_while_the_file_is_still_there(self):
        def import_ok(status):
            self.service.import_confirmed(
                status["confirmation_token"], status["sha256"], lambda raw, name: {})

        def import_failing(status):
            with self.assertRaisesRegex(RuntimeError, "synthetic"):
                self.service.import_confirmed(
                    status["confirmation_token"], status["sha256"],
                    mock.Mock(side_effect=RuntimeError("synthetic")))

        def expire(_status):
            with mock.patch.object(self.service, "_ttl", -1.0):
                self.service.purge_expired()

        token = self.browse_preview()
        endings = {
            "discard": lambda status: self.service.discard_capture(status["confirmation_token"]),
            "import": import_ok,
            "failed import": import_failing,
            "config change": lambda status: self.service.on_config_changed(),
            "expiry": expire,
        }
        real_delete = self.service._delete_owned
        for name, end_capture in endings.items():
            with self.subTest(name):
                status = self.wait_captured(self.service.start_capture(token))
                self.assertEqual(status["status"], "captured")
                refusals = []

                def try_new_capture(refusals=refusals):
                    # A held lock makes a new capture wait for the delete. Without
                    # it, the new capture runs now and must not meet the old file.
                    if self.service._lock.acquire(blocking=False):
                        self.service._lock.release()
                        try:
                            self.service.start_capture(token)
                        except importer.ImportRefused as exc:
                            refusals.append(str(exc))

                def delete_with_rival(path, try_new_capture=try_new_capture):
                    rival = threading.Thread(target=try_new_capture)
                    rival.start()
                    rival.join(15)
                    self.assertFalse(rival.is_alive())
                    return real_delete(path)

                with mock.patch.object(self.service, "_delete_owned",
                                       side_effect=delete_with_rival) as delete:
                    end_capture(status)
                self.assertEqual(delete.call_count, 1)
                self.assertEqual(refusals, [])
                self.assertEqual(self.staging_files(), [])
        self.assert_next_capture_works(token)


if __name__ == "__main__":
    unittest.main()
