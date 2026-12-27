"""Safety regression and property tests for external TTS client and capabilities (#4143)."""
import concurrent.futures
import errno
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from tests import hypothesis_profile
from hypothesis import example, given, strategies as st

import external_tts_capabilities as capabilities
import external_tts_client as client_mod
from tests.test_support import can_symlink


class _StopWorker(BaseException):
    """Sentinel raised from mocked atomic_json_write to capture one worker iteration."""


def _call_without_blocking_on_fifo(fifo_path, fn):
    """Run fn() expecting an immediate return/error; unblock and fail if it hangs on a FIFO."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn)
        try:
            return future.result(timeout=2.0)
        except concurrent.futures.TimeoutError as error:
            try:
                writer_fd = os.open(fifo_path, os.O_WRONLY | os.O_NONBLOCK)
                os.close(writer_fd)
            except OSError:
                pass
            raise AssertionError("Operation blocked while opening FIFO") from error


def _run_worker_once(root, request_doc, fake_sdk):
    """Run one request through run_client_worker and return the written response dict."""
    req_id = request_doc.get("id", "0" * 32)
    workspace = root / f"request-{req_id}"
    workspace.mkdir(parents=True, exist_ok=True)
    (root / "request.json").write_text(json.dumps(request_doc), encoding="utf-8")
    written = {}

    def capture_write(data, _path, **_kwargs):
        written.update(data)
        raise _StopWorker()

    with mock.patch.dict(sys.modules, {"gradio_client": fake_sdk}), \
            mock.patch.object(client_mod, "atomic_json_write", side_effect=capture_write):
        try:
            client_mod.run_client_worker(str(root))
        except _StopWorker:
            pass
    return written


class ExternalTTSUrlValidationTests(unittest.TestCase):
    def test_valid_localhost_lan_and_remote_gradio_urls_still_work(self):
        valid_urls = [
            "http://127.0.0.1:7860",
            "http://127.0.0.1:7860/",
            "http://localhost:7860",
            "http://0.0.0.0:7860",  # What Gradio prints for a server bound to every interface.
            "http://[::1]:7860",
            "http://[::ffff:127.0.0.1]:7860",
            "http://192.168.1.5:7860",
            "http://10.0.0.5:7860",
            "http://172.16.0.5:7860",
            "https://tts.example.com:8443/app/",
            "http://fixture/ok",
            "http://one:7860",
        ]
        self.assertEqual(
            valid_urls,
            client_mod.get_external_tts_urls({"mode": "external", "url": valid_urls[0], "external_urls": valid_urls}),
        )
        for url in valid_urls:
            with self.subTest(url=url):
                self.assertEqual([url], client_mod.get_external_tts_urls({"mode": "external", "url": url}))
                self.assertEqual(url, client_mod.validate_external_tts_url(url))
                client = client_mod.ExternalTTSClient(url, timeout=5)
                try:
                    self.assertEqual(url, client.url)
                finally:
                    client.close()
        # Uppercase scheme stays preserved in settings (matching Setup's exact
        # snapshot check) while get_external_tts_urls normalizes it for gradio_client.
        self.assertEqual(
            "HTTP://127.0.0.1:7860",
            client_mod.get_external_tts_settings({"mode": "external", "url": "  HTTP://127.0.0.1:7860  "})["url"],
        )
        self.assertEqual(
            ["http://127.0.0.1:7860"],
            client_mod.get_external_tts_urls({"mode": "external", "url": "  HTTP://127.0.0.1:7860  "}),
        )
        self.assertEqual(
            ["HTTPS://192.168.1.5:7860"],
            client_mod.get_external_tts_settings({"mode": "external", "external_urls": ["  HTTPS://192.168.1.5:7860  "]})["external_urls"],
        )
        self.assertEqual(
            ["https://192.168.1.5:7860"],
            client_mod.get_external_tts_urls({"mode": "external", "url": "HTTPS://192.168.1.5:7860"}),
        )

    def test_unsafe_schemes_userinfo_malformed_and_metadata_urls_are_rejected(self):
        unsafe_urls = [
            "",
            "   ",
            "file:///etc/passwd",
            "ftp://127.0.0.1:7860",
            "data:text/plain,hello",
            "gopher://127.0.0.1:7860",
            "http:127.0.0.1:7860",
            "owner/gradio-space",
            "http://user:pass@127.0.0.1:7860",
            "http://user@127.0.0.1:7860",
            "http://@127.0.0.1:7860",
            "http://[::1",
            "http://[127.0.0.1]:7860",
            "http://[not-ipv6]:7860",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:0",
            "http://127.0.0.1:abc",
            "http://127.0.0.1:7860/a\r\nb",
            "http://127.0.0.1:7860\x00",
            "http://127.0.0.1\\path",
            "http://127.0.0.1\\@169.254.169.254/",
            "http://169.254.169.254/latest/meta-data/",
            "http://169.254.0.1:7860",
            "http://169.254.169.254./latest/meta-data/",
            "http://2852039166/latest/meta-data/",
            "http://0xa9fea9fe/",
            "http://0xa9.0xfe.0xa9.0xfe/",
            "http://0251.0376.0251.0376/",
            "http://169.254.43518/",
            "http://[fe80::1]:7860/",
            "http://[fe80::1%25eth0]:7860/",
            "http://[fe80::1%eth0]:7860/",
            "http://[::ffff:169.254.169.254]/",
            "http://[::ffff:a9fe:a9fe]/",
            "http://[::ffff:0.0.0.0]/",
            "http://[::ffff:100.100.100.200]/",
            "http://[::169.254.169.254]/",
            "http://[2002:a9fe:a9fe::]/",
            "http://[2001:0:4136:e378:8000:63bf:5601:5601]/",
            "http://[64:ff9b::169.254.169.254]/",
            "http://[::ffff:0:169.254.169.254]/",
            "http://[fd00:ec2::254]/",
            "http://100.100.100.200/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://METADATA.GOOGLE.INTERNAL./",
            "http://[::]:7860",
            "http://0:7860",
            "http://224.0.0.1:7860",
            "http://169\u3002254\u3002169\u3002254/",
            "http://\uff11\uff16\uff19\uff0e\uff12\uff15\uff14\uff0e\uff11\uff16\uff19\uff0e\uff12\uff15\uff14/",
            "http://[64:ff9b:1::a9fe:a9fe]:7860/",
            "http://[64:ff9b:1::169.254.169.254]:7860/",
            "http://0.1.2.3:7860",
            "http://[::ffff:0.1.2.3]:7860",
            "http://[fd20:ce::254]/",
            "http://[fd00:c1::a9fe:a9fe]/",
            "http://sub.metadata.google.internal/",
            "http://metadata.azure.internal/",
            "http://metadata.aws.internal/",
            "http://metadata.goog/",
            "http://instance-data/",
            "http://instance-data.ec2.internal/",
            "http://a..b:7860",
            "http://.example.com:7860",
            "http://0x7f000001",
            "http://2130706433",
            "http://0177.0.0.1",
            "http://127.1",
            "http://127.0.0.1:",
            "http://[::1]:",
            "http://127.0.0.1:7860\n",
            "http://127.0.0.1:7860\r",
            "http://127.0.0.1:7860\t",
            "http://127.0.0.1:7860\xa0",
        ]
        for bad in unsafe_urls:
            with self.subTest(url=bad):
                with self.assertRaises(ValueError):
                    client_mod.validate_external_tts_url(bad)
                with self.assertRaises(ValueError):
                    client_mod.get_external_tts_urls({"mode": "external", "url": bad})
                if bad.strip():
                    with self.assertRaises(ValueError):
                        client_mod.get_external_tts_urls({"mode": "external", "url": "http://127.0.0.1:7860", "external_urls": [bad]})
                with self.assertRaises(ValueError):
                    client_mod.ExternalTTSClient(bad, timeout=5)

    def test_dispatch_and_worker_recheck_unsafe_urls_before_sdk_construction(self):
        client = client_mod.ExternalTTSClient("http://127.0.0.1:7860", timeout=5)
        self.addCleanup(client.close)
        client.url = "http://169.254.169.254/latest/meta-data/"
        with mock.patch.object(client, "_start", side_effect=AssertionError("must not start worker")):
            with self.assertRaises(ValueError):
                client._dispatch("predict", (), {}, retire_worker=False)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdk_calls = []

            class RecordingClient:
                def __init__(self, url):
                    sdk_calls.append(url)

            fake_sdk = SimpleNamespace(Client=RecordingClient)
            for bad in ("file:///etc/passwd", "http://169.254.169.254/latest/meta-data/", "http://[::1"):
                req = {
                    "version": client_mod.PROTOCOL_VERSION,
                    "id": "a" * 32,
                    "operation": "predict",
                    "url": bad,
                    "args": [],
                    "kwargs": {},
                }
                written = _run_worker_once(root, req, fake_sdk)
                self.assertEqual("ValueError", written.get("type"), bad)
                self.assertEqual([], sdk_calls, f"SDK must never open unsafe URL {bad!r}")

    @given(
        third=st.integers(min_value=0, max_value=255),
        fourth=st.integers(min_value=0, max_value=255),
        port=st.integers(min_value=1, max_value=65535),
    )
    @example(third=169, fourth=254, port=80)
    def test_property_all_ipv4_link_local_and_mapped_addresses_are_rejected(self, third, fourth, port):
        for url in (
            f"http://169.254.{third}.{fourth}:{port}/",
            f"http://[::ffff:169.254.{third}.{fourth}]:{port}/",
        ):
            with self.assertRaises(ValueError):
                client_mod.get_external_tts_urls({"mode": "external", "url": url})

    @given(
        host=st.sampled_from(["127.0.0.1", "localhost", "[::1]", "192.168.1.5", "10.0.0.5"]),
        port=st.integers(min_value=1, max_value=65535),
    )
    @example(host="127.0.0.1", port=7860)
    @example(host="localhost", port=7860)
    @example(host="192.168.1.5", port=7860)
    def test_property_valid_localhost_and_lan_urls_round_trip(self, host, port):
        url = f"http://{host}:{port}"
        self.assertEqual([url], client_mod.get_external_tts_urls({"mode": "external", "url": url}))

    @given(
        scheme=st.sampled_from(["file", "ftp", "gopher", "data", "ws", "wss"]),
        tail=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789.-_/", min_size=1, max_size=24),
    )
    @example(scheme="file", tail="/etc/passwd")
    def test_property_non_http_schemes_are_rejected(self, scheme, tail):
        with self.assertRaises(ValueError):
            client_mod.get_external_tts_urls({"mode": "external", "url": f"{scheme}://{tail}"})

    def test_local_and_mlx_modes_preserve_main_lenience_while_external_stays_strict(self):
        from fastapi import HTTPException
        from routers import system
        import julie_config_validation
        from tests.refactor_patch_helpers import patch_family
        import tts

        # (a) Local and MLX TTSEngine init and settings keep origin/main lenience.
        lenient_configs = [
            {"mode": "local", "url": ""},
            {"url": ""},
            {"mode": "local", "url": "file:///stale", "external_urls": ["http://169.254.169.254/"], "external_timeout_seconds": 0},
            {"mode": "mlx", "url": "", "external_urls": ["http://[::1"], "external_timeout_seconds": 0},
        ]
        for cfg in lenient_configs:
            with self.subTest(lenient=cfg):
                engine = tts.TTSEngine({"tts": cfg})
                self.assertEqual(300, engine._external_timeout)
                settings = client_mod.get_external_tts_settings(cfg)
                self.assertEqual(300, settings["external_timeout_seconds"])
                urls = client_mod.get_external_tts_urls(cfg)
                self.assertTrue(isinstance(urls, list) and len(urls) >= 1)

        # Local/MLX still rejects non-dict settings and non-list/non-str external_urls.
        with self.assertRaises(ValueError):
            client_mod.get_external_tts_settings(None)
        with self.assertRaises(ValueError):
            client_mod.get_external_tts_settings({"mode": "local", "external_urls": [42]})

        # A pool replaces the single URL, so an unused odd URL must not stop the pool.
        for unused in ("127.0.0.1:7860", "file:///stale", ""):
            with self.subTest(unused=unused):
                cfg = {"mode": "external", "url": unused, "external_urls": ["http://127.0.0.1:7860"]}
                self.assertEqual(["http://127.0.0.1:7860"], client_mod.get_external_tts_urls(cfg))
                self.assertEqual(["http://127.0.0.1:7860"], tts.TTSEngine({"tts": cfg})._external_urls)

        # (b) External mode strictly rejects blank/unsafe URLs and bad timeouts.
        strict_configs = [
            {"mode": "external", "url": ""},
            {"mode": "EXTERNAL", "url": "http://169.254.169.254/latest/meta-data/"},
            {"mode": "external", "url": "http://127.0.0.1:7860", "external_urls": ["file:///etc/passwd"]},
            {"mode": "external", "url": "http://127.0.0.1:7860", "external_timeout_seconds": 0},
            {"mode": "external", "url": 123},
            {"mode": "external", "url": "http://127.0.0.1:7860", "external_urls": ""},
        ]
        for cfg in strict_configs:
            with self.subTest(strict=cfg):
                with self.assertRaises(ValueError):
                    client_mod.get_external_tts_urls(cfg)
                with self.assertRaises(ValueError):
                    tts.TTSEngine({"tts": cfg})

        # Router checks: external-capabilities returns 400 on unsafe external config;
        # external-clone-delivery keeps returning {"mode": "local"} in local mode with blank url.
        req = system.ExternalCapabilitiesRequest(server_index=0)
        for bad_tts in (
            {"mode": "external", "url": "http://169.254.169.254/latest/meta-data/", "external_urls": [], "external_timeout_seconds": 300},
            {"mode": "external", "url": "http://127.0.0.1:7860", "external_urls": [], "external_timeout_seconds": 0},
        ):
            loaded = SimpleNamespace(warnings=[], data={"tts": bad_tts})
            with patch_family((system, julie_config_validation), "load_app_config_result", return_value=loaded):
                with self.assertRaises(HTTPException) as raised:
                    system.get_tts_external_capabilities(req)
            self.assertEqual(400, raised.exception.status_code)

        blank_local = SimpleNamespace(
            warnings=[],
            data={"tts": {"mode": "local", "url": "", "external_urls": [], "external_timeout_seconds": 0}},
        )
        with patch_family((system, julie_config_validation), "load_app_config_result", return_value=blank_local):
            self.assertEqual({"mode": "local"}, system.get_tts_external_clone_delivery())

        # (c) ExternalTTSClient always rejects invalid URLs and timeouts unconditionally.
        with self.assertRaises(ValueError):
            client_mod.ExternalTTSClient("http://169.254.169.254/latest/meta-data/", timeout=5)
        with self.assertRaises(ValueError):
            client_mod.ExternalTTSClient("http://127.0.0.1:7860", timeout=0)


class ExternalTTSCopyInputsSafetyTests(unittest.TestCase):
    def test_refuses_symlinks_without_copying_target_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            dst.mkdir()
            secret = src / "synthetic_secret.txt"
            secret.write_bytes(b"SYNTHETIC_SECRET_DATA")
            if can_symlink():
                link = src / "link.wav"
                link.symlink_to(secret)
                payload = {"meta": {"_type": "gradio.FileData"}, "path": str(link)}
                with self.assertRaises(ValueError):
                    client_mod.copy_external_inputs(payload, dst)
                self.assertEqual([], list(dst.iterdir()))

            # Cross-platform TOCTOU check: ELOOP from os.open(..., O_NOFOLLOW) is also refused.
            regular = src / "regular.wav"
            regular.write_bytes(b"WAV")
            payload = {"meta": {"_type": "gradio.FileData"}, "path": str(regular)}
            with mock.patch.object(client_mod.os, "open", side_effect=OSError(errno.ELOOP, "Too many levels of symbolic links")):
                with self.assertRaises(ValueError):
                    client_mod.copy_external_inputs(payload, dst)
            self.assertEqual([], list(dst.iterdir()))

    def test_refuses_fifos_and_non_regular_files_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            dst.mkdir()
            # Directory is non-regular.
            with self.assertRaises(ValueError):
                client_mod.copy_external_inputs({"meta": {"_type": "gradio.FileData"}, "path": str(src)}, dst)
            self.assertEqual([], list(dst.iterdir()))

            # Real FIFO on POSIX must fail immediately without blocking.
            if hasattr(os, "mkfifo"):
                fifo = src / "pipe.wav"
                os.mkfifo(fifo)
                with self.assertRaises(ValueError):
                    _call_without_blocking_on_fifo(
                        fifo,
                        lambda: client_mod.copy_external_inputs(
                            {"meta": {"_type": "gradio.FileData"}, "path": str(fifo)}, dst
                        ),
                    )
                self.assertEqual([], list(dst.iterdir()))

            # Cross-platform TOCTOU check: swapped to FIFO between lstat and fstat.
            regular = src / "swap.wav"
            regular.write_bytes(b"WAV")
            real_lstat = os.lstat(regular)
            fifo_stat = SimpleNamespace(
                st_mode=stat.S_IFIFO | 0o600,
                st_size=0,
                st_dev=real_lstat.st_dev,
                st_ino=real_lstat.st_ino,
            )
            with mock.patch.object(client_mod.os, "fstat", return_value=fifo_stat):
                with self.assertRaises(ValueError):
                    client_mod.copy_external_inputs({"meta": {"_type": "gradio.FileData"}, "path": str(regular)}, dst)
            self.assertEqual([], list(dst.iterdir()))

            # Cross-platform TOCTOU check: swapped to another regular inode between lstat and fstat.
            other_inode_stat = SimpleNamespace(
                st_mode=real_lstat.st_mode,
                st_size=real_lstat.st_size,
                st_dev=real_lstat.st_dev,
                st_ino=real_lstat.st_ino + 1,
            )
            with mock.patch.object(client_mod.os, "fstat", return_value=other_inode_stat):
                with self.assertRaisesRegex(ValueError, "changed during open"):
                    client_mod.copy_external_inputs({"meta": {"_type": "gradio.FileData"}, "path": str(regular)}, dst)
            self.assertEqual([], list(dst.iterdir()))

            # fstat size check rejects a file that grew between lstat and fstat before opening destination.
            grown_fstat = SimpleNamespace(
                st_mode=real_lstat.st_mode,
                st_size=33,
                st_dev=real_lstat.st_dev,
                st_ino=real_lstat.st_ino,
            )
            opened_paths = []
            real_open = os.open

            def track_open(path, flags, *args):
                opened_paths.append(Path(path))
                return real_open(path, flags, *args)

            with mock.patch.object(client_mod.os, "fstat", return_value=grown_fstat), \
                    mock.patch.object(client_mod.os, "open", side_effect=track_open):
                with self.assertRaisesRegex(ValueError, "byte limit"):
                    client_mod.copy_external_inputs(
                        {"meta": {"_type": "gradio.FileData"}, "path": str(regular)}, dst, max_file_bytes=32
                    )
            self.assertEqual([regular], opened_paths)
            self.assertEqual([], list(dst.iterdir()))

            # Verify POSIX O_NOFOLLOW and O_NONBLOCK flags are requested when available.
            if hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_NONBLOCK"):
                seen_flags = []
                real_open = os.open

                def record_open(path, flags, *args):
                    if Path(path) == regular:
                        seen_flags.append(flags)
                    return real_open(path, flags, *args)

                with mock.patch.object(client_mod.os, "open", side_effect=record_open):
                    copied = client_mod.copy_external_inputs(
                        {"meta": {"_type": "gradio.FileData"}, "path": str(regular)}, dst
                    )
                Path(copied["path"]).unlink()
                self.assertTrue(seen_flags)
                self.assertTrue(seen_flags[0] & os.O_NOFOLLOW)
                self.assertTrue(seen_flags[0] & os.O_NONBLOCK)

            # Pre-existing destination file is never overwritten (O_EXCL).
            existing = dst / "input-0.wav"
            existing.write_bytes(b"KEEP_ME")
            with self.assertRaises(FileExistsError):
                client_mod.copy_external_inputs(
                    {"meta": {"_type": "gradio.FileData"}, "path": str(regular)}, dst
                )
            self.assertEqual(b"KEEP_ME", existing.read_bytes())
            existing.unlink()

    def test_enforces_byte_cap_on_precheck_and_streamed_copy_with_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            dst.mkdir()
            exact = src / "exact.wav"
            exact.write_bytes(b"A" * 32)
            over = src / "over.wav"
            over.write_bytes(b"B" * 33)

            # Exact limit succeeds.
            copied = client_mod.copy_external_inputs(
                {"meta": {"_type": "gradio.FileData"}, "path": str(exact)},
                dst,
                max_file_bytes=32,
            )
            staged = Path(copied["path"])
            self.assertEqual(b"A" * 32, staged.read_bytes())
            staged.unlink()

            # One byte over limit fails and leaves no staged files.
            with self.assertRaisesRegex(ValueError, "byte limit"):
                client_mod.copy_external_inputs(
                    {"meta": {"_type": "gradio.FileData"}, "path": str(over)},
                    dst,
                    max_file_bytes=32,
                )
            self.assertEqual([], list(dst.iterdir()))

            # File growing past limit after lstat/fstat (st_size underreports) is caught during streaming and cleaned up.
            real_stat = os.lstat(over)
            underreported = SimpleNamespace(
                st_mode=real_stat.st_mode,
                st_size=16,
                st_dev=real_stat.st_dev,
                st_ino=real_stat.st_ino,
            )
            with mock.patch.object(client_mod.os, "lstat", return_value=underreported), \
                    mock.patch.object(client_mod.os, "fstat", return_value=underreported):
                with self.assertRaisesRegex(ValueError, "byte limit"):
                    client_mod.copy_external_inputs(
                        {"meta": {"_type": "gradio.FileData"}, "path": str(over)},
                        dst,
                        max_file_bytes=32,
                    )
            self.assertEqual([], list(dst.iterdir()))

            # Multi-input payload cleans up earlier staged files if a later input fails.
            payload = [
                {"meta": {"_type": "gradio.FileData"}, "path": str(exact)},
                {"meta": {"_type": "gradio.FileData"}, "path": str(src / "missing.wav")},
            ]
            with self.assertRaises(FileNotFoundError):
                client_mod.copy_external_inputs(payload, dst, max_file_bytes=64)
            self.assertEqual([], list(dst.iterdir()))

            # Multi-input cumulative byte cap rejects combined payload over limit and cleans up.
            cum_payload = [
                {"meta": {"_type": "gradio.FileData"}, "path": str(exact)},
                {"meta": {"_type": "gradio.FileData"}, "path": str(exact)},
            ]
            with self.assertRaisesRegex(ValueError, "byte limit"):
                client_mod.copy_external_inputs(cum_payload, dst, max_file_bytes=48)
            self.assertEqual([], list(dst.iterdir()))

    def test_252_byte_filename_copies_safely_with_bounded_staged_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            dst.mkdir()
            long_file = src / ("a." + "x" * 250)
            long_file.write_bytes(b"hello long suffix")
            copied = client_mod.copy_external_inputs(
                {"meta": {"_type": "gradio.FileData"}, "path": str(long_file)},
                dst,
            )
            staged = Path(copied["path"])
            self.assertTrue(staged.is_file())
            self.assertLessEqual(len(staged.name.encode("utf-8")), 64)
            self.assertEqual(b"hello long suffix", staged.read_bytes())

    def test_filedata_rejects_url_schemes_and_nul_in_client_and_capabilities(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            bad_paths = [
                "",
                "   ",
                "http://169.254.169.254/latest/meta-data/",
                "  https://invalid.example/ref.wav",
                "file:///etc/passwd",
                "ftp://127.0.0.1/ref.wav",
                "data:audio/wav;base64,AAAA",
                "ref\x00.wav",
            ]
            for bad in bad_paths:
                payload = {"meta": {"_type": "gradio.FileData"}, "path": bad}
                with self.subTest(path=bad):
                    with self.assertRaises(ValueError):
                        client_mod.copy_external_inputs(payload, dst)
                    with self.assertRaises(ValueError):
                        capabilities._validate_value(payload, {"kind": "file", "enum": None, "name": "ref_audio"})
            # Single-letter Windows drive paths stay valid in capabilities._validate_value.
            capabilities._validate_value(
                {"meta": {"_type": "gradio.FileData"}, "path": "C:\\voices\\ref.wav"},
                {"kind": "file", "enum": None, "name": "ref_audio"},
            )

    @given(
        ext=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=240),
    )
    @example(ext="x" * 240)
    @example(ext="wav")
    def test_property_staged_suffix_is_always_bounded_and_ascii_safe(self, ext):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src"
            dst_dir = root / "dst"
            src_dir.mkdir()
            dst_dir.mkdir()
            source = src_dir / f"a.{ext}"
            source.write_bytes(b"RIFF")
            copied = client_mod.copy_external_inputs(
                {"meta": {"_type": "gradio.FileData"}, "path": str(source)},
                dst_dir,
            )
            staged = Path(copied["path"])
            self.assertTrue(staged.is_file())
            self.assertEqual(b"RIFF", staged.read_bytes())
            self.assertLessEqual(len(staged.name.encode("utf-8")), 32)


class ExternalTTSWorkerResultSafetyTests(unittest.TestCase):
    def test_worker_rejects_malformed_and_int_predict_results_before_isfile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with tempfile.NamedTemporaryFile() as open_file:
                fd = open_file.fileno()
                bad_results = [
                    ("none", None),
                    ("empty_tuple", ()),
                    ("empty_list", []),
                    ("empty_dict", {}),
                    ("dict_with_zero", {0: "/tmp/ignored.wav"}),
                    ("int_fd", fd),
                    ("tuple_int_fd", (fd,)),
                    ("list_int_fd", [fd]),
                    ("bool_true", True),
                    ("tuple_bool_true", (True,)),
                    ("nul_path", ("bad\x00.wav",)),
                ]
                for label, bad_result in bad_results:
                    with self.subTest(case=label):
                        fake_client = SimpleNamespace(predict=lambda *_a, _r=bad_result, **_kw: _r)
                        fake_sdk = SimpleNamespace(Client=lambda _u, _c=fake_client: _c)
                        req = {
                            "version": client_mod.PROTOCOL_VERSION,
                            "id": "1" * 32,
                            "operation": "predict",
                            "url": "http://127.0.0.1:7860",
                            "args": [],
                            "kwargs": {},
                        }
                        with mock.patch.object(
                            client_mod.os.path,
                            "isfile",
                            side_effect=AssertionError("os.path.isfile must not be called on predict results"),
                        ):
                            written = _run_worker_once(root, req, fake_sdk)
                        self.assertEqual("ValueError", written.get("type"), written)
                        self.assertNotIn("audio", written)

    def test_worker_copies_regular_audio_and_refuses_symlink_or_fifo_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "provider.wav"
            audio.write_bytes(b"RIFF_SYNTHETIC")
            req_id = "2" * 32
            req = {
                "version": client_mod.PROTOCOL_VERSION,
                "id": req_id,
                "operation": "predict",
                "url": "http://127.0.0.1:7860",
                "args": [],
                "kwargs": {},
            }
            for result in (str(audio), (str(audio), "ok"), [str(audio)]):
                workspace = root / f"request-{req_id}"
                if (workspace / "audio.wav").exists():
                    (workspace / "audio.wav").unlink()
                fake_sdk = SimpleNamespace(Client=lambda _u, _r=result: SimpleNamespace(predict=lambda *_a, **_kw: _r))
                written = _run_worker_once(root, req, fake_sdk)
                self.assertEqual("audio.wav", written.get("audio"))
                self.assertEqual(b"RIFF_SYNTHETIC", (workspace / "audio.wav").read_bytes())

            # A server's (None, "Error: ...") reply, an empty string, a missing file, and a
            # >255-byte missing path return audio=None cleanly.
            for missing_result in ((None, "Error: synthetic"), [None, "Error: synthetic"], (None,), "", ("",), str(root / "does_not_exist.wav"), str(root / ("a" * 300 + ".wav"))):
                workspace = root / f"request-{req_id}"
                if (workspace / "audio.wav").exists():
                    (workspace / "audio.wav").unlink()
                fake_sdk = SimpleNamespace(Client=lambda _u, _r=missing_result: SimpleNamespace(predict=lambda *_a, **_kw: _r))
                written = _run_worker_once(root, req, fake_sdk)
                self.assertIsNone(written.get("audio"))
                self.assertNotIn("error", written)

            # Output over the byte cap is refused and leaves no partial copy.
            fake_sdk = SimpleNamespace(Client=lambda _u: SimpleNamespace(predict=lambda *_a, **_kw: (str(audio),)))
            with mock.patch.object(client_mod, "MAX_INPUT_FILE_BYTES", 4):
                written = _run_worker_once(root, req, fake_sdk)
            self.assertEqual("ValueError", written.get("type"))
            self.assertFalse((root / f"request-{req_id}" / "audio.wav").exists())

            # Symlink output is refused.
            if can_symlink():
                workspace = root / f"request-{req_id}"
                if (workspace / "audio.wav").exists():
                    (workspace / "audio.wav").unlink()
                link = root / "out_link.wav"
                link.symlink_to(audio)
                fake_sdk = SimpleNamespace(Client=lambda _u: SimpleNamespace(predict=lambda *_a, **_kw: (str(link),)))
                written = _run_worker_once(root, req, fake_sdk)
                self.assertEqual("ValueError", written.get("type"))
                self.assertFalse((workspace / "audio.wav").exists())

            # FIFO output is refused without blocking.
            if hasattr(os, "mkfifo"):
                workspace = root / f"request-{req_id}"
                if (workspace / "audio.wav").exists():
                    (workspace / "audio.wav").unlink()
                fifo = root / "out_fifo.wav"
                os.mkfifo(fifo)
                fake_sdk = SimpleNamespace(Client=lambda _u: SimpleNamespace(predict=lambda *_a, **_kw: (str(fifo),)))
                written = _call_without_blocking_on_fifo(fifo, lambda: _run_worker_once(root, req, fake_sdk))
                self.assertEqual("ValueError", written.get("type"))
                self.assertFalse((workspace / "audio.wav").exists())

    @given(
        bad_value=st.one_of(
            st.none(),
            st.booleans(),
            st.integers(min_value=-10, max_value=1024),
            st.floats(allow_nan=True, allow_infinity=True),
            st.dictionaries(st.integers(0, 2), st.text(max_size=8), max_size=2),
            st.just(()),
            st.just([]),
            st.tuples(st.one_of(st.booleans(), st.integers(0, 1024))),
        )
    )
    @example(bad_value=None)
    @example(bad_value=())
    @example(bad_value={})
    @example(bad_value=(3,))
    @example(bad_value=(True,))
    def test_property_non_string_predict_shapes_raise_value_error(self, bad_value):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_client = SimpleNamespace(predict=lambda *_a, _r=bad_value, **_kw: _r)
            fake_sdk = SimpleNamespace(Client=lambda _u, _c=fake_client: _c)
            req = {
                "version": client_mod.PROTOCOL_VERSION,
                "id": "4" * 32,
                "operation": "predict",
                "url": "http://127.0.0.1:7860",
                "args": [],
                "kwargs": {},
            }
            with mock.patch.object(
                client_mod.os.path,
                "isfile",
                side_effect=AssertionError("os.path.isfile must not be called on predict results"),
            ):
                written = _run_worker_once(root, req, fake_sdk)
            self.assertEqual("ValueError", written.get("type"), written)
            self.assertNotIn("audio", written)


class ExternalTTSStrictTypingTests(unittest.TestCase):
    def test_timeout_rejects_bool_nonpositive_nan_and_inf(self):
        for bad in (
            True, False, 0, -1, -5, float("nan"), float("inf"), float("-inf"),
            1.5, 10**400, 1e308, client_mod.MAX_EXTERNAL_TIMEOUT_SECONDS + 1,
            "1_0", "\u0661\u0660", "9" * 10000, "abc", [],
        ):
            with self.subTest(timeout=bad):
                with self.assertRaises(ValueError):
                    client_mod.get_external_tts_settings({"mode": "external", "external_timeout_seconds": bad})
        for bad_client_timeout in (
            True, False, 0, -1, float("nan"), float("inf"), float("-inf"),
            10**400, 1e308, client_mod.MAX_EXTERNAL_TIMEOUT_SECONDS + 1, "5",
        ):
            with self.subTest(client_timeout=bad_client_timeout):
                with self.assertRaises(ValueError):
                    client_mod.ExternalTTSClient("http://127.0.0.1:7860", timeout=bad_client_timeout)
        self.assertEqual(300, client_mod.get_external_tts_settings({"mode": "external"})["external_timeout_seconds"])
        self.assertEqual(300, client_mod.get_external_tts_settings({"mode": "external", "external_timeout_seconds": None})["external_timeout_seconds"])
        self.assertEqual(1, client_mod.get_external_tts_settings({"mode": "external", "external_timeout_seconds": 1})["external_timeout_seconds"])
        self.assertEqual(45, client_mod.get_external_tts_settings({"mode": "external", "external_timeout_seconds": "45"})["external_timeout_seconds"])
        self.assertEqual(300, client_mod.get_external_tts_settings({"mode": "external", "external_timeout_seconds": 300.0})["external_timeout_seconds"])
        self.assertEqual(
            client_mod.MAX_EXTERNAL_TIMEOUT_SECONDS,
            client_mod.get_external_tts_settings({"mode": "external", "external_timeout_seconds": client_mod.MAX_EXTERNAL_TIMEOUT_SECONDS})["external_timeout_seconds"],
        )

    def test_protocol_version_rejects_bool_and_float_in_worker_and_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_version in (True, False, 1.0, "1", 0, 2):
                with self.subTest(worker_version=bad_version):
                    req = {
                        "version": bad_version,
                        "id": "3" * 32,
                        "operation": "predict",
                        "url": "http://127.0.0.1:7860",
                        "args": [],
                        "kwargs": {},
                    }
                    (root / "request.json").write_text(json.dumps(req), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "protocol version"):
                        client_mod.run_client_worker(str(root))

        client = client_mod.ExternalTTSClient("http://127.0.0.1:7860", timeout=5)
        self.addCleanup(client.close)
        for bad_version in (True, False, 1.0, "1", 0):
            with self.subTest(client_version=bad_version), tempfile.TemporaryDirectory() as folder:
                class _FakeDir:
                    name = folder

                class _FakeProc:
                    def poll(self):
                        return None

                def write_fake_response(doc, _path, _version=bad_version, **_kwargs):
                    req_dir = Path(folder) / ("request-" + doc["id"])
                    (req_dir / "response.json").write_text(
                        json.dumps({"version": _version, "id": doc["id"], "audio": None}),
                        encoding="utf-8",
                    )

                client._resources.directory = _FakeDir()
                client._resources.process = _FakeProc()
                try:
                    with mock.patch.object(client, "_start", return_value=None), \
                            mock.patch.object(client._resources, "stop", return_value=None), \
                            mock.patch.object(client_mod, "atomic_json_write", side_effect=write_fake_response):
                        with self.assertRaisesRegex(ValueError, "protocol version"):
                            client._dispatch("predict", (), {}, retire_worker=False)
                finally:
                    client._resources.directory = None
                    client._resources.process = None

    def test_enum_validation_distinguishes_bool_from_int(self):
        with self.assertRaisesRegex(ValueError, "allowed value"):
            capabilities._validate_value(True, {"kind": "bool", "enum": [1], "name": "flag"})
        with self.assertRaisesRegex(ValueError, "allowed value"):
            capabilities._validate_value(False, {"kind": "bool", "enum": [0], "name": "flag"})
        with self.assertRaisesRegex(ValueError, "allowed value"):
            capabilities._validate_value(1, {"kind": "int", "enum": [True], "name": "seed"})
        with self.assertRaisesRegex(ValueError, "allowed value"):
            capabilities._validate_value(0, {"kind": "int", "enum": [False], "name": "seed"})
        capabilities._validate_value(True, {"kind": "bool", "enum": [True, False], "name": "flag"})
        capabilities._validate_value(1, {"kind": "int", "enum": [1, 2], "name": "seed"})
        capabilities._validate_value(1, {"kind": "number", "enum": [1.0, 2.0], "name": "seed"})

    def test_hypothesis_tests_use_shared_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(configured), 5)
        for name, setting in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, setting, name)


if __name__ == "__main__":
    unittest.main()
