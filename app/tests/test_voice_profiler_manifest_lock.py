"""Locked manifest updates, recovery fencing, safe reads, and F13 guards for voice_profiler (#4182)."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import csv
import errno
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adapter_naming_transaction import apply_adapter_naming_locked, lock_adapter_naming
from adapter_publication import (
    CHECKPOINT_GENERATION_PREFIX,
    CHECKPOINT_SWAP_JOURNAL,
    CLI_PUBLICATION_JOURNAL,
    NAMING_PUBLICATION_JOURNAL,
)
from tests.test_support import (
    assert_file_lock_released,
    create_test_symlink_or_skip,
    write_test_adapter,
)
from tests.test_voicelab_pipeline_scripts import voice_profiler
from voice_manifest import ADAPTER_ID_ALIASES_FILE

SAMPLE_FEATURES = {
    "pitch_status": "measured",
    "voiced_frame_count": 32,
    "mean_f0": 135.4,
    "std_f0": 19.2,
    "mean_rms": 0.0412,
    "speaking_rate": 3.52,
    "mean_centroid": 1920.0,
    "mean_rolloff": 3100.0,
    "smoothness": 0.425,
    "flatness": 0.0285,
    "duration": 3.0,
}

EXPECTED_ROUNDED_FEATURES = {
    "pitch_status": "measured",
    "mean_f0": 135.4,
    "std_f0": 19.2,
    "mean_rms": 0.0412,
    "speaking_rate": 3.52,
    "mean_centroid": 1920.0,
    "smoothness": 0.425,
    "flatness": 0.0285,
}


def _run_profiler_main(
    root: Path,
    manifest_rows: list[dict],
    *,
    llm_side_effect=None,
    llm_return_value="Warm baritone — steady narrator",
    features=None,
    extra_args=None,
    analyze_side_effect=None,
    manifest_name="manifest.json",
):
    manifest_path = root / manifest_name
    manifest_path.write_text(json.dumps(manifest_rows), encoding="utf-8")
    model_path = root / "model.gguf"
    model_path.write_bytes(b"gguf fixture")
    csv_path = root / "profiles.csv"
    argv = [
        "voice_profiler.py",
        "--manifest", str(manifest_path),
        "--model", str(model_path),
        "--output_csv", str(csv_path),
        "--device", "cpu",
    ]
    if extra_args:
        argv.extend(extra_args)

    analyze_kwargs = (
        {"side_effect": analyze_side_effect}
        if analyze_side_effect is not None
        else {"return_value": copy.deepcopy(features or SAMPLE_FEATURES)}
    )
    llm_kwargs = (
        {"side_effect": llm_side_effect}
        if llm_side_effect is not None
        else {"return_value": llm_return_value}
    )

    with patch.object(sys, "argv", argv), \
         patch.dict(sys.modules, {"llama_cpp": SimpleNamespace(Llama=lambda **_kw: object())}), \
         patch.object(voice_profiler, "DEPENDENCY_ERROR", None), \
         patch.object(voice_profiler, "get_ref_wav", return_value=b"wav-fixture"), \
         patch.object(voice_profiler, "get_ref_text", return_value="Reference words."), \
         patch.object(voice_profiler, "analyze_ref_wav", **analyze_kwargs), \
         patch.object(voice_profiler, "find_epub", return_value=None), \
         patch.object(voice_profiler, "llm_describe", **llm_kwargs), \
         contextlib.redirect_stdout(io.StringIO()) as stdout:
        rc = voice_profiler.main()
    return rc, manifest_path, csv_path, stdout.getvalue()


class VoiceProfilerConcurrentManifestTests(unittest.TestCase):
    def test_concurrent_registration_during_llm_is_preserved_in_manifest_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"id": "v1", "dataset_id": "narrator_jane_doe_book", "zip_source": "v1.zip"}]

            def register_concurrently(*_args, **_kwargs):
                manifest_path = root / "manifest.json"
                # Lock must NOT be held during llm_describe.
                assert_file_lock_released(str(manifest_path))
                with lock_adapter_naming(str(root), str(manifest_path)):
                    current = json.loads(manifest_path.read_text(encoding="utf-8"))
                    current.append({
                        "id": "concurrent_voice",
                        "dataset_id": "narrator_sam_lee_tale",
                        "voice_profile": "Crisp tenor — sci-fi leads",
                        "voice_features": {"mean_f0": 150.0, "std_f0": 15.0, "speaking_rate": 4.0},
                    })
                    manifest_path.write_text(json.dumps(current), encoding="utf-8")
                return "Warm baritone — steady narrator"

            rc, manifest_path, csv_path, logs = _run_profiler_main(
                root, rows, llm_side_effect=register_concurrently
            )
            self.assertEqual(0, rc, logs)
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(["v1", "concurrent_voice"], [r["id"] for r in saved])
            self.assertEqual("Warm baritone — steady narrator", saved[0]["voice_profile"])
            self.assertEqual(EXPECTED_ROUNDED_FEATURES, saved[0]["voice_features"])
            self.assertEqual("Crisp tenor — sci-fi leads", saved[1]["voice_profile"])
            with csv_path.open(newline="", encoding="utf-8") as handle:
                csv_ids = [r["id"] for r in csv.DictReader(handle)]
            self.assertEqual(["v1", "concurrent_voice"], csv_ids)
            assert_file_lock_released(str(manifest_path))

    def test_concurrent_rename_via_naming_transaction_is_preserved_and_updated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_test_adapter(root / "v1")
            write_test_adapter(root / "v2")
            rows = [
                {"id": "v1", "name": "v1", "dataset_id": "narrator_a_book", "zip_source": "v1.zip"},
                {
                    "id": "v2", "name": "v2", "dataset_id": "narrator_b_book",
                    "zip_source": "v2.zip", "voice_profile": "Existing profile",
                    "voice_features": {"mean_f0": 180.0, "std_f0": 20.0, "speaking_rate": 3.5},
                },
            ]

            def rename_during_llm(*_args, **_kwargs):
                manifest_path = root / "manifest.json"
                assert_file_lock_released(str(manifest_path))
                with lock_adapter_naming(str(root), str(manifest_path)):
                    current = json.loads(manifest_path.read_text(encoding="utf-8"))
                    renamed = copy.deepcopy(current)
                    renamed[0]["id"] = "warm_baritone_40s_m"
                    renamed[0]["name"] = "warm_baritone_40s_m"
                    renamed[1]["id"] = "silky_alto_30s_f"
                    renamed[1]["name"] = "silky_alto_30s_f"
                    apply_adapter_naming_locked(
                        str(root),
                        str(manifest_path),
                        renamed,
                        [("v1", "warm_baritone_40s_m"), ("v2", "silky_alto_30s_f")],
                    )
                return "Warm baritone — fantasy commanders"

            with patch.object(voice_profiler, "get_profile_reference", return_value=(b"wav", "Ref.")):
                rc, manifest_path, csv_path, logs = _run_profiler_main(
                    root, rows, llm_side_effect=rename_during_llm
                )
            self.assertEqual(0, rc, logs)
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(["warm_baritone_40s_m", "silky_alto_30s_f"], [r["id"] for r in saved])
            self.assertEqual(["v1"], saved[0]["previous_ids"])
            self.assertEqual("Warm baritone — fantasy commanders", saved[0]["voice_profile"])
            self.assertEqual(EXPECTED_ROUNDED_FEATURES, saved[0]["voice_features"])
            self.assertEqual(["v2"], saved[1]["previous_ids"])
            self.assertEqual("Existing profile", saved[1]["voice_profile"])
            with csv_path.open(newline="", encoding="utf-8") as handle:
                csv_ids = [r["id"] for r in csv.DictReader(handle)]
            self.assertEqual(["warm_baritone_40s_m", "silky_alto_30s_f"], csv_ids)

    def test_concurrent_rename_with_previous_ids_only_without_alias_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            original_entry = {"id": "old_id", "dataset_id": "ds1", "zip_source": "a.zip"}
            manifest_path.write_text(
                json.dumps([{"id": "new_id", "previous_ids": ["old_id"], "dataset_id": "ds1", "custom": 9}]),
                encoding="utf-8",
            )
            updated = voice_profiler.apply_profile_manifest_update(
                str(manifest_path),
                original_entry,
                EXPECTED_ROUNDED_FEATURES,
                "Measured voice",
            )
            self.assertTrue(updated)
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual("new_id", saved[0]["id"])
            self.assertEqual(["old_id"], saved[0]["previous_ids"])
            self.assertEqual(9, saved[0]["custom"])
            self.assertEqual("Measured voice", saved[0]["voice_profile"])

    def test_concurrent_rename_across_separate_adapter_dir_alias_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            separate_models = root / "separate_models"
            separate_models.mkdir()
            (separate_models / ADAPTER_ID_ALIASES_FILE).write_text(
                json.dumps({"version": 1, "aliases": {"old_ext": "new_ext"}}),
                encoding="utf-8",
            )
            manifest_path = root / "manifest.json"
            target_entry = {
                "id": "old_ext",
                "adapter_path": str(separate_models / "old_ext"),
                "zip_source": "ext.zip",
            }
            manifest_path.write_text(
                json.dumps([{"id": "new_ext", "adapter_path": str(separate_models / "new_ext"), "custom": 3}]),
                encoding="utf-8",
            )
            updated = voice_profiler.apply_profile_manifest_update(
                str(manifest_path),
                target_entry,
                EXPECTED_ROUNDED_FEATURES,
                "External renamed voice",
            )
            self.assertTrue(updated)
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual("new_ext", saved[0]["id"])
            self.assertEqual(3, saved[0]["custom"])
            self.assertEqual("External renamed voice", saved[0]["voice_profile"])

    def test_concurrent_deletion_of_target_and_other_row_skips_cleanly_without_resurrection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {"id": "v1", "dataset_id": "narrator_one_book", "zip_source": "v1.zip"},
                {"id": "v2", "dataset_id": "narrator_two_book", "zip_source": "v2.zip"},
                {
                    "id": "v_keep", "dataset_id": "narrator_keep_book", "zip_source": "k.zip",
                    "voice_profile": "Kept profile", "voice_features": {"mean_f0": 140.0},
                },
            ]
            llm_calls = []

            def delete_both_pending(*_args, **_kwargs):
                llm_calls.append(1)
                manifest_path = root / "manifest.json"
                with lock_adapter_naming(str(root), str(manifest_path)):
                    current = json.loads(manifest_path.read_text(encoding="utf-8"))
                    current = [r for r in current if r.get("id") not in ("v1", "v2")]
                    manifest_path.write_text(json.dumps(current), encoding="utf-8")
                return "Should not resurrect"

            rc, manifest_path, csv_path, logs = _run_profiler_main(
                root, rows, llm_side_effect=delete_both_pending
            )
            self.assertEqual(0, rc, logs)
            # Item 1 skipped at commit; item 2 skipped BEFORE wasting LLM inference.
            self.assertEqual(1, len(llm_calls))
            self.assertIn("removed from manifest before commit", logs)
            self.assertIn("SKIP — adapter removed from manifest", logs)
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(["v_keep"], [r["id"] for r in saved])
            with csv_path.open(newline="", encoding="utf-8") as handle:
                self.assertEqual(["v_keep"], [r["id"] for r in csv.DictReader(handle)])

    def test_concurrent_field_mutation_on_target_row_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"id": "v1", "dataset_id": "narrator_one_book", "zip_source": "v1.zip", "custom": {"rev": 1}}]

            def update_row_metadata(*_args, **_kwargs):
                manifest_path = root / "manifest.json"
                with lock_adapter_naming(str(root), str(manifest_path)):
                    current = json.loads(manifest_path.read_text(encoding="utf-8"))
                    current[0]["custom"] = {"rev": 2}
                    current[0]["gate_ecapa"] = 0.61
                    manifest_path.write_text(json.dumps(current), encoding="utf-8")
                return "Updated profile"

            rc, manifest_path, _, logs = _run_profiler_main(
                root, rows, llm_side_effect=update_row_metadata
            )
            self.assertEqual(0, rc, logs)
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual({"rev": 2}, saved[0]["custom"])
            self.assertEqual(0.61, saved[0]["gate_ecapa"])
            self.assertEqual("Updated profile", saved[0]["voice_profile"])
            self.assertEqual(EXPECTED_ROUNDED_FEATURES, saved[0]["voice_features"])

    def test_commit_serializes_with_concurrent_lock_holder_and_does_not_hold_lock_during_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps([{"id": "v1", "dataset_id": "narrator_a_book", "zip_source": "v1.zip"}]),
                encoding="utf-8",
            )
            writer_acquired = threading.Event()
            release_writer = threading.Event()
            commit_finished = threading.Event()

            def hold_lock_and_append():
                with lock_adapter_naming(str(root), str(manifest_path)):
                    writer_acquired.set()
                    release_writer.wait(timeout=5.0)
                    current = json.loads(manifest_path.read_text(encoding="utf-8"))
                    current.append({"id": "threaded_voice", "dataset_id": "threaded_ds"})
                    manifest_path.write_text(json.dumps(current), encoding="utf-8")

            target = {"id": "v1", "dataset_id": "narrator_a_book", "zip_source": "v1.zip"}

            def run_commit():
                try:
                    return voice_profiler.apply_profile_manifest_update(
                        str(manifest_path),
                        target,
                        EXPECTED_ROUNDED_FEATURES,
                        "Serialized profile",
                    )
                finally:
                    commit_finished.set()

            with ThreadPoolExecutor(max_workers=2) as pool:
                holder = pool.submit(hold_lock_and_append)
                self.assertTrue(writer_acquired.wait(timeout=5.0))
                committer = pool.submit(run_commit)
                # While the competing lock is held, commit MUST block rather than clobbering.
                self.assertFalse(commit_finished.wait(timeout=0.15))
                release_writer.set()
                holder.result(timeout=5.0)
                self.assertTrue(committer.result(timeout=5.0))
            self.assertTrue(commit_finished.is_set())
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(["v1", "threaded_voice"], [r["id"] for r in saved])
            self.assertEqual("Serialized profile", saved[0]["voice_profile"])

    def test_legacy_row_without_id_survives_concurrent_insert_and_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {"dataset_id": "narrator_legacy_one_book", "zip_source": "leg1.zip", "custom": {"k": 1}},
                {"dataset_id": "narrator_legacy_two_book", "zip_source": "leg2.zip", "custom": {"k": 2}},
            ]
            step = [0]

            def mutate_during_legacy(*_args, **_kwargs):
                manifest_path = root / "manifest.json"
                step[0] += 1
                with lock_adapter_naming(str(root), str(manifest_path)):
                    current = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if step[0] == 1:
                        # Prepend an identified row so every index shifts, and edit legacy row 1's custom field.
                        current[0]["custom"] = {"k": 10}
                        current.insert(0, {"id": "prepended", "dataset_id": "narrator_p_book"})
                    else:
                        # Delete legacy row 2 concurrently before its commit.
                        current = [r for r in current if r.get("zip_source") != "leg2.zip"]
                    manifest_path.write_text(json.dumps(current), encoding="utf-8")
                return f"Profile {step[0]}"

            rc, manifest_path, _, logs = _run_profiler_main(
                root, rows, llm_side_effect=mutate_during_legacy
            )
            self.assertEqual(0, rc, logs)
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(2, len(saved))
            self.assertEqual("prepended", saved[0]["id"])
            self.assertEqual({"k": 10}, saved[1]["custom"])
            self.assertEqual("Profile 1", saved[1]["voice_profile"])

    def test_custom_manifest_filename_locks_both_root_and_custom_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"id": "v1", "dataset_id": "narrator_a_book", "zip_source": "v1.zip"}]
            seen_locks = []
            real_lock = voice_profiler.lock_adapter_naming

            @contextlib.contextmanager
            def spy_lock(models_dir, manifest_path):
                seen_locks.append((os.path.abspath(models_dir), os.path.abspath(manifest_path)))
                with real_lock(models_dir, manifest_path):
                    yield

            with patch.object(voice_profiler, "lock_adapter_naming", side_effect=spy_lock):
                rc, custom_path, _, logs = _run_profiler_main(
                    root, rows, manifest_name="custom_manifest.json"
                )
            self.assertEqual(0, rc, logs)
            self.assertGreaterEqual(len(seen_locks), 2)
            for models_dir, locked_manifest in seen_locks:
                self.assertEqual(str(root.resolve()), str(Path(models_dir).resolve()))
                self.assertEqual(str(custom_path.resolve()), str(Path(locked_manifest).resolve()))


class VoiceProfilerRecoveryFencingTests(unittest.TestCase):
    def test_pending_publication_naming_and_checkpoint_journals_block_preflight_and_commit(self):
        journal_cases = (
            ("promotion", CLI_PUBLICATION_JOURNAL, '{"phase": "publish"}'),
            ("naming", NAMING_PUBLICATION_JOURNAL, '{"phase": "publish"}'),
            ("checkpoint_gen", CHECKPOINT_GENERATION_PREFIX + "deadbeef.json", '{"adapter": "v1"}'),
        )
        for label, journal_name, body in journal_cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                manifest_path = root / "manifest.json"
                original = json.dumps([{"id": "v1", "dataset_id": "ds1", "zip_source": "v1.zip"}])
                manifest_path.write_text(original, encoding="utf-8")
                (root / journal_name).write_text(body, encoding="utf-8")
                model_path = root / "model.gguf"
                model_path.write_bytes(b"gguf")
                csv_path = root / "out.csv"

                with patch.object(voice_profiler, "DEPENDENCY_ERROR", None), \
                     patch.dict(sys.modules, {"llama_cpp": SimpleNamespace(Llama=object())}):
                    report = voice_profiler.run_preflight(str(manifest_path), str(model_path), str(csv_path), [])
                self.assertEqual("failed", report["status"], report)
                self.assertTrue(any("recovery is required" in err for err in report["errors"]), report["errors"])

                with self.assertRaisesRegex(ValueError, "recovery is required"):
                    voice_profiler.apply_profile_manifest_update(
                        str(manifest_path),
                        {"id": "v1", "dataset_id": "ds1", "zip_source": "v1.zip"},
                        EXPECTED_ROUNDED_FEATURES,
                        "Blocked profile",
                    )
                self.assertEqual(original, manifest_path.read_text(encoding="utf-8"))

    def test_pending_adapter_checkpoint_swap_journal_blocks_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_dir = root / "v1"
            adapter_dir.mkdir()
            (adapter_dir / CHECKPOINT_SWAP_JOURNAL).write_text('{"operation": "promote"}', encoding="utf-8")
            manifest_path = root / "manifest.json"
            original = json.dumps([{"id": "v1", "dataset_id": "ds1", "zip_source": "v1.zip"}])
            manifest_path.write_text(original, encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "checkpoint recovery is required"):
                voice_profiler.apply_profile_manifest_update(
                    str(manifest_path),
                    {"id": "v1", "dataset_id": "ds1", "zip_source": "v1.zip"},
                    EXPECTED_ROUNDED_FEATURES,
                    "Blocked profile",
                )
            self.assertEqual(original, manifest_path.read_text(encoding="utf-8"))


class VoiceProfilerSafeRegularFileJsonTests(unittest.TestCase):
    def test_symlink_and_dangling_symlink_manifest_rejected_without_follow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret = root / "outside.json"
            secret.write_text('[{"id": "secret"}]', encoding="utf-8")
            missing = root / "missing.json"

            for kind, target in (("existing", secret), ("dangling", missing)):
                with self.subTest(kind=kind):
                    link = root / f"manifest_{kind}.json"
                    create_test_symlink_or_skip(link, target)
                    with self.assertRaisesRegex(ValueError, "must be a regular file"):
                        voice_profiler.get_safe_voice_manifest(str(link))

    def test_symlink_alias_registry_rejected_during_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            original = json.dumps([{"id": "v1", "dataset_id": "ds1"}])
            manifest_path.write_text(original, encoding="utf-8")
            outside = root / "outside_aliases.json"
            outside.write_text('{"version": 1, "aliases": {}}', encoding="utf-8")
            create_test_symlink_or_skip(root / ADAPTER_ID_ALIASES_FILE, outside)

            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                voice_profiler.apply_profile_manifest_update(
                    str(manifest_path),
                    {"id": "v1"},
                    EXPECTED_ROUNDED_FEATURES,
                    "Blocked",
                )
            self.assertEqual(original, manifest_path.read_text(encoding="utf-8"))

    def test_fifo_and_directory_rejected_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subdir = root / "dir_manifest.json"
            subdir.mkdir()
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                voice_profiler.get_safe_voice_manifest(str(subdir))

            if hasattr(os, "mkfifo"):
                fifo = root / "fifo_manifest.json"
                os.mkfifo(fifo)
                started = time.monotonic()
                with self.assertRaisesRegex(ValueError, "must be a regular file"):
                    voice_profiler.get_safe_voice_manifest(str(fifo))
                self.assertLess(time.monotonic() - started, 1.0)

            # Exercise non-regular lstat AND fstat checks on every OS including Windows.
            regular = root / "real.json"
            regular.write_text("[]", encoding="utf-8")
            real_stat = regular.lstat()
            fifo_stat = SimpleNamespace(
                st_mode=stat.S_IFIFO | 0o644,
                st_ino=real_stat.st_ino,
                st_dev=real_stat.st_dev,
                st_size=0,
                st_mtime_ns=real_stat.st_mtime_ns,
                st_reparse_tag=0,
            )
            with patch.object(voice_profiler.os, "lstat", return_value=fifo_stat):
                with self.assertRaisesRegex(ValueError, "must be a regular file"):
                    voice_profiler.get_safe_voice_manifest(str(regular))
            with patch.object(voice_profiler.os, "fstat", return_value=fifo_stat):
                with self.assertRaisesRegex(ValueError, "must be a regular file"):
                    voice_profiler.get_safe_voice_manifest(str(regular))

    def test_open_race_errnos_and_fd_cleanup_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.json"
            path.write_text("[]", encoding="utf-8")
            real_open = voice_profiler.os.open
            real_close = voice_profiler.os.close

            for err_no in (
                errno.ELOOP,
                errno.EISDIR,
                getattr(errno, "EMLINK", errno.ELOOP),
                getattr(errno, "ENXIO", errno.ELOOP),
            ):
                with self.subTest(err_no=err_no), \
                     patch.object(voice_profiler.os, "open", side_effect=OSError(err_no, os.strerror(err_no))):
                    with self.assertRaisesRegex(ValueError, "must be a regular file"):
                        voice_profiler.get_safe_voice_manifest(str(path))

            opened_fds, closed_fds = [], []

            def track_open(p, flags, *args, **kwargs):
                fd = real_open(p, flags, *args, **kwargs)
                opened_fds.append(fd)
                return fd

            def track_close(fd):
                closed_fds.append(fd)
                return real_close(fd)

            with patch.object(voice_profiler.os, "open", side_effect=track_open), \
                 patch.object(voice_profiler.os, "close", side_effect=track_close), \
                 patch.object(voice_profiler.os, "fdopen", side_effect=RuntimeError("fdopen boom")):
                with self.assertRaises(RuntimeError):
                    voice_profiler.get_safe_voice_manifest(str(path))
            self.assertEqual(1, len(opened_fds))
            self.assertEqual(opened_fds, closed_fds)

            # Verify POSIX O_NOFOLLOW and O_NONBLOCK flags are passed to os.open when available.
            seen_flags = []

            def record_flags(p, flags, *args, **kwargs):
                seen_flags.append(flags)
                return real_open(p, flags, *args, **kwargs)

            with patch.object(voice_profiler.os, "open", side_effect=record_flags):
                self.assertEqual([], voice_profiler.get_safe_voice_manifest(str(path)))
            self.assertEqual(1, len(seen_flags))
            if hasattr(os, "O_NOFOLLOW"):
                self.assertTrue(seen_flags[0] & os.O_NOFOLLOW)
            if hasattr(os, "O_NONBLOCK"):
                self.assertTrue(seen_flags[0] & os.O_NONBLOCK)

    def test_commit_refuses_nonatomic_exdev_fallback(self):
        import utils
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.json"
            original = json.dumps([{"id": "v1", "dataset_id": "ds1"}])
            path.write_text(original, encoding="utf-8")
            with patch.object(utils.os, "replace", side_effect=OSError(errno.EXDEV, "cross-device link")):
                with self.assertRaises(OSError) as raised:
                    voice_profiler.apply_profile_manifest_update(
                        str(path), {"id": "v1"}, EXPECTED_ROUNDED_FEATURES, "Profile"
                    )
            self.assertEqual(errno.EXDEV, raised.exception.errno)
            self.assertEqual(original, path.read_text(encoding="utf-8"))

    def test_windows_reparse_point_and_st_ino_zero_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.json"
            path.write_text('[{"id": "ok"}]', encoding="utf-8")
            real_st = path.lstat()

            reparse_st = SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=real_st.st_ino,
                st_dev=real_st.st_dev,
                st_size=real_st.st_size,
                st_mtime_ns=real_st.st_mtime_ns,
                st_reparse_tag=0xA000000C,  # IO_REPARSE_TAG_SYMLINK (name surrogate bit set)
            )
            with patch.object(voice_profiler.os, "lstat", return_value=reparse_st):
                with self.assertRaisesRegex(ValueError, "must be a regular file"):
                    voice_profiler.get_safe_voice_manifest(str(path))

            # Equal (dev, 0) on Windows FAT32/WebDAV/virtual volume succeeds when size/mtime match.
            zero_dev7 = SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=0,
                st_dev=7,
                st_size=real_st.st_size,
                st_mtime_ns=real_st.st_mtime_ns,
                st_reparse_tag=0,
            )
            zero_dev8 = SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=0,
                st_dev=8,
                st_size=real_st.st_size,
                st_mtime_ns=real_st.st_mtime_ns,
                st_reparse_tag=0,
            )
            mixed_dev7_101 = SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=101,
                st_dev=7,
                st_size=real_st.st_size,
                st_mtime_ns=real_st.st_mtime_ns,
                st_reparse_tag=0,
            )
            with patch.object(voice_profiler.os, "lstat", return_value=zero_dev7), \
                 patch.object(voice_profiler.os, "fstat", return_value=zero_dev7):
                self.assertEqual([{"id": "ok"}], voice_profiler.get_safe_voice_manifest(str(path)))

            # Cross-device (7, 0) vs (8, 0) and mixed (7, 0) vs (7, 101) MUST be refused.
            for label, before_st, opened_st in (
                ("cross_device", zero_dev7, zero_dev8),
                ("mixed_zero_to_nonzero", zero_dev7, mixed_dev7_101),
                ("mixed_nonzero_to_zero", mixed_dev7_101, zero_dev7),
            ):
                with self.subTest(label=label), \
                     patch.object(voice_profiler.os, "lstat", return_value=before_st), \
                     patch.object(voice_profiler.os, "fstat", return_value=opened_st):
                    with self.assertRaisesRegex(ValueError, "changed while opening"):
                        voice_profiler.get_safe_voice_manifest(str(path))

            # Modified mtime with st_ino == 0 is still detected and refused.
            zero_ino_changed = SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=0,
                st_dev=7,
                st_size=real_st.st_size,
                st_mtime_ns=real_st.st_mtime_ns + 1_000_000_000,
                st_reparse_tag=0,
            )
            with patch.object(voice_profiler.os, "lstat", return_value=zero_dev7), \
                 patch.object(voice_profiler.os, "fstat", return_value=zero_ino_changed):
                with self.assertRaisesRegex(ValueError, "changed while opening"):
                    voice_profiler.get_safe_voice_manifest(str(path))

            # After-read fd size/mtime changes are refused even if bytes read match opened size.
            after_mtime_changed = SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=real_st.st_ino,
                st_dev=real_st.st_dev,
                st_size=real_st.st_size,
                st_mtime_ns=real_st.st_mtime_ns + 1_000_000,
                st_reparse_tag=0,
            )
            after_size_changed = SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=real_st.st_ino,
                st_dev=real_st.st_dev,
                st_size=real_st.st_size + 1,
                st_mtime_ns=real_st.st_mtime_ns,
                st_reparse_tag=0,
            )
            for label, after_st in (("after_mtime", after_mtime_changed), ("after_size", after_size_changed)):
                with self.subTest(label=label), \
                     patch.object(voice_profiler.os, "fstat", side_effect=[real_st, after_st]):
                    with self.assertRaisesRegex(ValueError, "changed while reading"):
                        voice_profiler.get_safe_voice_manifest(str(path))

            # Non-zero inode swap with identical size and mtime is refused.
            swapped_ino = SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=real_st.st_ino + 1,
                st_dev=real_st.st_dev,
                st_size=real_st.st_size,
                st_mtime_ns=real_st.st_mtime_ns,
                st_reparse_tag=0,
            )
            with patch.object(voice_profiler.os, "fstat", return_value=swapped_ino):
                with self.assertRaisesRegex(ValueError, "changed while opening"):
                    voice_profiler.get_safe_voice_manifest(str(path))

    def test_windows_no_nofollow_post_read_lstat_recheck(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.json"
            path.write_text('[{"id": "win"}]', encoding="utf-8")
            real_st = path.lstat()

            class _NoFollowOs:
                def __init__(self, lstat_seq):
                    self._lstat_iter = iter(lstat_seq)

                def lstat(self, _p):
                    return next(self._lstat_iter)

                def __getattr__(self, name):
                    if name == "O_NOFOLLOW":
                        raise AttributeError(name)
                    return getattr(os, name)

            # Unchanged post-read lstat succeeds.
            with patch.object(voice_profiler, "os", _NoFollowOs([real_st, real_st])):
                self.assertEqual([{"id": "win"}], voice_profiler.get_safe_voice_manifest(str(path)))

            # Post-read symlink swap is refused on platforms without O_NOFOLLOW.
            sym_st = SimpleNamespace(
                st_mode=stat.S_IFLNK | 0o777,
                st_ino=real_st.st_ino,
                st_dev=real_st.st_dev,
                st_size=real_st.st_size,
                st_mtime_ns=real_st.st_mtime_ns,
                st_reparse_tag=0,
            )
            with patch.object(voice_profiler, "os", _NoFollowOs([real_st, sym_st])):
                with self.assertRaisesRegex(ValueError, "must be a regular file"):
                    voice_profiler.get_safe_voice_manifest(str(path))

            # Post-read inode swap with same size/mtime is refused.
            swapped_after = SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=real_st.st_ino + 99,
                st_dev=real_st.st_dev,
                st_size=real_st.st_size,
                st_mtime_ns=real_st.st_mtime_ns,
                st_reparse_tag=0,
            )
            with patch.object(voice_profiler, "os", _NoFollowOs([real_st, swapped_after])):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    voice_profiler.get_safe_voice_manifest(str(path))

            # Post-read Windows st_ino == 0 cross-device and mixed identity swaps are refused.
            class _NoFollowOsWithFstat(_NoFollowOs):
                def __init__(self, lstat_seq, opened_st):
                    super().__init__(lstat_seq)
                    self._opened_st = opened_st

                def fstat(self, _fd):
                    return self._opened_st

            def _mk_st(dev, ino):
                return SimpleNamespace(
                    st_mode=real_st.st_mode,
                    st_ino=ino,
                    st_dev=dev,
                    st_size=real_st.st_size,
                    st_mtime_ns=real_st.st_mtime_ns,
                    st_reparse_tag=0,
                )

            with patch.object(voice_profiler, "os", _NoFollowOsWithFstat([_mk_st(7, 0), _mk_st(7, 0)], _mk_st(7, 0))):
                self.assertEqual([{"id": "win"}], voice_profiler.get_safe_voice_manifest(str(path)))
            for label, opened_st, after_st in (
                ("post_cross_device", _mk_st(7, 0), _mk_st(8, 0)),
                ("post_mixed_zero_to_nonzero", _mk_st(7, 0), _mk_st(7, 101)),
                ("post_mixed_nonzero_to_zero", _mk_st(7, 101), _mk_st(7, 0)),
            ):
                with self.subTest(label=label), \
                     patch.object(voice_profiler, "os", _NoFollowOsWithFstat([opened_st, after_st], opened_st)):
                    with self.assertRaisesRegex(ValueError, "changed while reading"):
                        voice_profiler.get_safe_voice_manifest(str(path))

    def test_retry_policy_retries_unlocked_atomic_replace_but_not_locked_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.json"
            path.write_text('[{"id": "ok"}]', encoding="utf-8")
            real_st = path.lstat()
            changed_st = SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=real_st.st_ino + 1,
                st_dev=real_st.st_dev,
                st_size=real_st.st_size,
                st_mtime_ns=real_st.st_mtime_ns,
                st_reparse_tag=0,
            )

            # Locked read (allow_retry=False) fails immediately on first mismatch.
            real_fstat = os.fstat
            calls = [0]

            def flip_once(fd):
                calls[0] += 1
                if calls[0] == 1:
                    return changed_st
                return real_fstat(fd)

            with patch.object(voice_profiler.os, "fstat", side_effect=flip_once):
                with self.assertRaisesRegex(ValueError, "changed while opening"):
                    voice_profiler.get_safe_voice_manifest(str(path), allow_retry=False)
            self.assertEqual(1, calls[0])

            # Unlocked read (allow_retry=True) retries a transient atomic replace and succeeds.
            calls[0] = 0
            with patch.object(voice_profiler.os, "fstat", side_effect=flip_once):
                self.assertEqual(
                    [{"id": "ok"}],
                    voice_profiler.get_safe_voice_manifest(str(path), allow_retry=True),
                )
            self.assertGreaterEqual(calls[0], 2)

    def test_duplicate_or_ambiguous_ids_fail_loudly_without_corrupting_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.json"

            dup_doc = json.dumps([{"id": "dup"}, {"id": "dup"}])
            path.write_text(dup_doc, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate adapter ID"):
                voice_profiler.apply_profile_manifest_update(
                    str(path), {"id": "dup"}, EXPECTED_ROUNDED_FEATURES, "Profile"
                )
            self.assertEqual(dup_doc, path.read_text(encoding="utf-8"))

            ambig_hist = json.dumps([
                {"id": "a", "previous_ids": ["shared_old"]},
                {"id": "b", "previous_ids": ["shared_old"]},
            ])
            path.write_text(ambig_hist, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ambiguous historical adapter ID"):
                voice_profiler.apply_profile_manifest_update(
                    str(path), {"id": "shared_old"}, EXPECTED_ROUNDED_FEATURES, "Profile"
                )
            self.assertEqual(ambig_hist, path.read_text(encoding="utf-8"))

            conflict_doc = json.dumps([
                {"id": "v1"},
                {"id": "v2", "previous_ids": ["v1"]},
            ])
            path.write_text(conflict_doc, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ambiguous historical adapter ID"):
                voice_profiler.apply_profile_manifest_update(
                    str(path), {"id": "v1"}, EXPECTED_ROUNDED_FEATURES, "Profile"
                )
            self.assertEqual(conflict_doc, path.read_text(encoding="utf-8"))

            # Alias mapping old -> new when BOTH old and new still exist in live_manifest is ambiguous.
            (root / ADAPTER_ID_ALIASES_FILE).write_text(
                json.dumps({"version": 1, "aliases": {"v_old": "v_new"}}), encoding="utf-8"
            )
            split_alias_doc = json.dumps([{"id": "v_new"}, {"id": "v_old"}])
            path.write_text(split_alias_doc, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ambiguous historical adapter ID"):
                voice_profiler.apply_profile_manifest_update(
                    str(path), {"id": "v_old"}, EXPECTED_ROUNDED_FEATURES, "Profile"
                )
            self.assertEqual(split_alias_doc, path.read_text(encoding="utf-8"))
            (root / ADAPTER_ID_ALIASES_FILE).unlink()

            casefold_dup = json.dumps([{"id": "Foo"}, {"id": "foo"}])
            path.write_text(casefold_dup, encoding="utf-8")
            with patch.object(voice_profiler.os.path, "normcase", side_effect=lambda s: s.lower()):
                with self.assertRaisesRegex(ValueError, "duplicate adapter ID"):
                    voice_profiler.apply_profile_manifest_update(
                        str(path), {"id": "foo"}, EXPECTED_ROUNDED_FEATURES, "Profile"
                    )
            self.assertEqual(casefold_dup, path.read_text(encoding="utf-8"))

            # by_history fallback without alias file still rejects duplicate current ID.
            hist_dup = json.dumps([
                {"id": "v2", "previous_ids": ["v1"]},
                {"id": "v2"},
            ])
            path.write_text(hist_dup, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate adapter ID"):
                voice_profiler.apply_profile_manifest_update(
                    str(path), {"id": "v1"}, EXPECTED_ROUNDED_FEATURES, "Profile"
                )
            self.assertEqual(hist_dup, path.read_text(encoding="utf-8"))

            path.write_text(json.dumps([{"id": "Foo"}]), encoding="utf-8")
            with patch.object(voice_profiler.os.path, "normcase", side_effect=lambda s: s.lower()):
                self.assertTrue(
                    voice_profiler.apply_profile_manifest_update(
                        str(path), {"id": "foo"}, EXPECTED_ROUNDED_FEATURES, "Casefold"
                    )
                )

    def test_lone_surrogates_and_huge_int_features_rejected_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.json"
            # Valid astral UTF-16 surrogate pair decodes cleanly to a scalar code point.
            path.write_bytes(b'[{"id": "v1", "voice_profile": "Warm \\ud83d\\ude00"}]')
            self.assertEqual([{"id": "v1", "voice_profile": "Warm \U0001f600"}],
                             voice_profiler.get_safe_voice_manifest(str(path)))

            for bad_bytes in (
                b'[{"id": "\\ud800"}]',
                b'[{"id": "v1", "voice_profile": "a\\ud800b", "voice_features": {"mean_f0": 130.0}}]',
                b'[{"a\\ud800b": 1}]',
            ):
                with self.subTest(bad_bytes=bad_bytes):
                    path.write_bytes(bad_bytes)
                    with self.assertRaisesRegex(ValueError, "lone surrogates"):
                        voice_profiler.get_safe_voice_manifest(str(path))

            # main() with a lone-surrogate manifest fails cleanly (rc=1, no unhandled UnicodeEncodeError).
            path.write_bytes(b'[{"id": "v1", "voice_profile": "a\\ud800b", "voice_features": {"mean_f0": 130.0}}]')
            out_csv = root / "profiles.csv"
            out_log = io.StringIO()
            with patch.object(sys, "argv", [
                "voice_profiler.py", "--manifest", str(path), "--output_csv", str(out_csv),
            ]), contextlib.redirect_stdout(out_log):
                self.assertEqual(1, voice_profiler.main())
            self.assertIn("manifest unreadable", out_log.getvalue())
            self.assertFalse(out_csv.exists())

            path.write_text(json.dumps([{"id": "v1"}]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "valid Unicode string"):
                voice_profiler.apply_profile_manifest_update(
                    str(path), {"id": "v1"}, EXPECTED_ROUNDED_FEATURES, "bad\ud800"
                )
            with self.assertRaisesRegex(ValueError, "valid Unicode string"):
                voice_profiler.apply_profile_manifest_update(
                    str(path),
                    {"id": "v1"},
                    {**EXPECTED_ROUNDED_FEATURES, "pitch_status": "bad\ud800"},
                    "Profile",
                )
            with self.assertRaisesRegex(ValueError, "valid Unicode string"):
                voice_profiler.apply_profile_manifest_update(
                    str(path),
                    {"id": "v1"},
                    {**EXPECTED_ROUNDED_FEATURES, "k\ud800": 1.0},
                    "Profile",
                )
            with self.assertRaisesRegex(ValueError, "finite number"):
                voice_profiler.apply_profile_manifest_update(
                    str(path), {"id": "v1"}, {**EXPECTED_ROUNDED_FEATURES, "mean_f0": 10**400}, "Profile"
                )

    def test_renamed_adapter_path_checkpoint_swap_and_external_split_alias_are_fenced(self):
        # Real batch_train_lora + name_voices rename leaves adapter_path at the pre-rename dir.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_test_adapter(root / "narrator_a_1700000000")
            manifest_path = root / "manifest.json"
            orig_row = {
                "id": "narrator_a_1700000000",
                "name": "narrator_a",
                "dataset_id": "narrator_a",
                "zip_source": "a.zip",
                "adapter_path": str((root / "narrator_a_1700000000").resolve()),
            }
            manifest_path.write_text(json.dumps([orig_row]), encoding="utf-8")
            with lock_adapter_naming(str(root), str(manifest_path)):
                renamed = copy.deepcopy([orig_row])
                renamed[0]["id"] = "warm_baritone_40s_m"
                renamed[0]["name"] = "warm_baritone_40s_m"
                apply_adapter_naming_locked(
                    str(root),
                    str(manifest_path),
                    renamed,
                    [("narrator_a_1700000000", "warm_baritone_40s_m")],
                )
            before_bytes = manifest_path.read_bytes()
            (root / "warm_baritone_40s_m" / CHECKPOINT_SWAP_JOURNAL).write_text(
                '{"operation": "promote"}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "checkpoint recovery is required"):
                voice_profiler._get_live_target_entry(str(root), str(manifest_path), orig_row)
            with self.assertRaisesRegex(ValueError, "checkpoint recovery is required"):
                voice_profiler.apply_profile_manifest_update(
                    str(manifest_path), orig_row, EXPECTED_ROUNDED_FEATURES, "Blocked"
                )
            self.assertEqual(before_bytes, manifest_path.read_bytes())

        # External adapter_path alias resolves before checking .checkpoint_swap.json and split aliases.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext = root / "ext_models"
            ext.mkdir()
            write_test_adapter(ext / "new_ext")
            (ext / "new_ext" / CHECKPOINT_SWAP_JOURNAL).write_text(
                '{"operation": "promote"}', encoding="utf-8"
            )
            (ext / ADAPTER_ID_ALIASES_FILE).write_text(
                json.dumps({"version": 1, "aliases": {"old_ext": "new_ext"}}), encoding="utf-8"
            )
            manifest_path = root / "manifest.json"
            row = {"id": "old_ext", "adapter_path": str(ext / "old_ext"), "zip_source": "e.zip"}
            original = json.dumps([row])
            manifest_path.write_text(original, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checkpoint recovery is required"):
                voice_profiler._get_live_target_entry(str(root), str(manifest_path), row)
            with self.assertRaisesRegex(ValueError, "checkpoint recovery is required"):
                voice_profiler.apply_profile_manifest_update(
                    str(manifest_path), row, EXPECTED_ROUNDED_FEATURES, "Blocked"
                )
            self.assertEqual(original, manifest_path.read_text(encoding="utf-8"))

            # Also when row id differs from adapter_path basename, adapter_path alias still fences.
            labeled_row = {"id": "custom_label", "adapter_path": str(ext / "old_ext"), "zip_source": "e.zip"}
            manifest_path.write_text(json.dumps([labeled_row]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checkpoint recovery is required"):
                voice_profiler.apply_profile_manifest_update(
                    str(manifest_path), labeled_row, EXPECTED_ROUNDED_FEATURES, "Blocked"
                )

            # Remove checkpoint swap, add split alias rows in manifest: must fail loudly.
            (ext / "new_ext" / CHECKPOINT_SWAP_JOURNAL).unlink()
            split_doc = json.dumps([
                row,
                {"id": "new_ext", "adapter_path": str(ext / "new_ext")},
            ])
            manifest_path.write_text(split_doc, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ambiguous historical adapter ID"):
                voice_profiler.apply_profile_manifest_update(
                    str(manifest_path), row, EXPECTED_ROUNDED_FEATURES, "Blocked"
                )
            self.assertEqual(split_doc, manifest_path.read_text(encoding="utf-8"))

            # Conflicting root vs external alias targets for the same old ID must fail loudly.
            (root / ADAPTER_ID_ALIASES_FILE).write_text(
                json.dumps({"version": 1, "aliases": {"old_ext": "different_root_target"}}),
                encoding="utf-8",
            )
            single_doc = json.dumps([row])
            manifest_path.write_text(single_doc, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ambiguous historical adapter ID"):
                voice_profiler.apply_profile_manifest_update(
                    str(manifest_path), row, EXPECTED_ROUNDED_FEATURES, "Blocked"
                )
            self.assertEqual(single_doc, manifest_path.read_text(encoding="utf-8"))

    def test_external_adapter_pending_journal_blocks_get_live_target_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext = root / "ext_models"
            ext.mkdir()
            (ext / NAMING_PUBLICATION_JOURNAL).write_text('{"phase": "publish"}', encoding="utf-8")
            (ext / ADAPTER_ID_ALIASES_FILE).write_text(
                json.dumps({"version": 1, "aliases": {"old_ext": "new_ext"}}), encoding="utf-8"
            )
            manifest_path = root / "manifest.json"
            for live_id in ("old_ext", "new_ext"):
                with self.subTest(live_id=live_id):
                    manifest_path.write_text(
                        json.dumps([{"id": live_id, "adapter_path": str(ext / live_id)}]),
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, "recovery is required"):
                        voice_profiler._get_live_target_entry(
                            str(root), str(manifest_path), {"id": "old_ext", "adapter_path": str(ext / "old_ext")}
                        )

            # Even if external alias file is corrupt/symlinked, pending journal is raised first.
            manifest_path.write_text(
                json.dumps([{"id": "new_ext", "adapter_path": str(ext / "new_ext")}]),
                encoding="utf-8",
            )
            (ext / ADAPTER_ID_ALIASES_FILE).write_text("not-json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "recovery is required"):
                voice_profiler._get_live_target_entry(
                    str(root), str(manifest_path), {"id": "old_ext", "adapter_path": str(ext / "old_ext")}
                )

    def test_concurrent_profile_completion_skips_llm_and_end_csv_uses_locked_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {"id": "v1", "dataset_id": "narrator_one_book", "zip_source": "v1.zip"},
                {"id": "v2", "dataset_id": "narrator_two_book", "zip_source": "v2.zip"},
            ]
            llm_calls = []

            def profile_v2_during_v1(*_args, **_kwargs):
                llm_calls.append(1)
                manifest_path = root / "manifest.json"
                with lock_adapter_naming(str(root), str(manifest_path)):
                    current = json.loads(manifest_path.read_text(encoding="utf-8"))
                    current[1]["voice_profile"] = "Already profiled concurrently"
                    current[1]["voice_features"] = EXPECTED_ROUNDED_FEATURES
                    manifest_path.write_text(json.dumps(current), encoding="utf-8")
                return "Profile v1"

            rc, manifest_path, _, logs = _run_profiler_main(
                root, rows, llm_side_effect=profile_v2_during_v1
            )
            self.assertEqual(0, rc, logs)
            self.assertEqual(1, len(llm_calls))
            self.assertIn("already profiled", logs)
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual("Already profiled concurrently", saved[1]["voice_profile"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"id": "v1", "dataset_id": "narrator_one_book", "zip_source": "v1.zip"}]
            real_commit = voice_profiler.apply_profile_manifest_update

            def commit_then_plant_journal(*args, **kwargs):
                res = real_commit(*args, **kwargs)
                (root / NAMING_PUBLICATION_JOURNAL).write_text('{"phase": "publish"}', encoding="utf-8")
                return res

            with patch.object(voice_profiler, "apply_profile_manifest_update", side_effect=commit_then_plant_journal):
                rc, _, csv_path, logs = _run_profiler_main(root, rows)
            self.assertEqual(1, rc, logs)
            self.assertIn("recovery is required", logs)
            self.assertFalse(csv_path.exists())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"id": "v1", "dataset_id": "narrator_one_book", "zip_source": "v1.zip"}]
            with patch.object(
                voice_profiler,
                "atomic_csv_write",
                side_effect=UnicodeEncodeError("utf-8", "\ud800", 0, 1, "surrogates not allowed"),
            ):
                rc, _, csv_path, logs = _run_profiler_main(root, rows)
            self.assertEqual(1, rc, logs)
            self.assertIn("unable to write profile CSV", logs)
            self.assertFalse(csv_path.exists())

    def test_cli_dangling_symlink_and_no_todo_pending_recovery_fail_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            link = root / "manifest.json"
            create_test_symlink_or_skip(link, root / "missing.json")
            out = io.StringIO()
            with patch.object(sys, "argv", ["voice_profiler.py", "--manifest", str(link)]), \
                 contextlib.redirect_stdout(out):
                rc = voice_profiler.main()
            self.assertEqual(1, rc)
            self.assertIn("manifest unreadable", out.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps([{
                    "id": "done", "dataset_id": "narrator_a_book", "zip_source": "a.zip",
                    "voice_profile": "Already done", "voice_features": {"mean_f0": 130.0},
                }]),
                encoding="utf-8",
            )
            (root / NAMING_PUBLICATION_JOURNAL).write_text('{"phase": "publish"}', encoding="utf-8")
            csv_path = root / "profiles.csv"
            out = io.StringIO()
            with patch.object(sys, "argv", [
                "voice_profiler.py", "--manifest", str(manifest_path), "--output_csv", str(csv_path),
            ]), contextlib.redirect_stdout(out):
                rc = voice_profiler.main()
            self.assertEqual(1, rc)
            self.assertIn("recovery is required", out.getvalue())
            self.assertFalse(csv_path.exists())

    def test_oversize_manifest_rejected_by_stat_and_stream_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.json"
            path.write_text('[{"id": "' + ("a" * 200) + '"}]', encoding="utf-8")
            with patch.object(voice_profiler, "MAX_MANIFEST_BYTES", 64):
                with self.assertRaisesRegex(ValueError, "exceeds 64-byte limit"):
                    voice_profiler.get_safe_voice_manifest(str(path))

            # Even if stat claims size <= limit, streaming read stops at limit + 1.
            real_st = path.lstat()
            small_st = SimpleNamespace(
                st_mode=real_st.st_mode,
                st_ino=real_st.st_ino,
                st_dev=real_st.st_dev,
                st_size=10,
                st_mtime_ns=real_st.st_mtime_ns,
                st_reparse_tag=0,
            )
            with patch.object(voice_profiler, "MAX_MANIFEST_BYTES", 64), \
                 patch.object(voice_profiler.os, "lstat", return_value=small_st), \
                 patch.object(voice_profiler.os, "fstat", return_value=small_st):
                with self.assertRaisesRegex(ValueError, "exceeds 64-byte limit"):
                    voice_profiler.get_safe_voice_manifest(str(path))

    def test_non_finite_json_rejected_on_read_and_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.json"
            for bad_doc in (
                '[{"id": "v1", "loss": NaN}]',
                '[{"id": "v1", "loss": Infinity}]',
                '[{"id": "v1", "loss": -Infinity}]',
                '[{"id": "v1", "loss": 1e500}]',
            ):
                with self.subTest(bad_doc=bad_doc):
                    path.write_text(bad_doc, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "finite"):
                        voice_profiler.get_safe_voice_manifest(str(path))

            original = json.dumps([{"id": "v1", "dataset_id": "ds1"}])
            path.write_text(original, encoding="utf-8")
            for bad_value in (float("nan"), float("inf"), float("-inf"), True):
                with self.subTest(bad_value=bad_value):
                    bad_features = {**EXPECTED_ROUNDED_FEATURES, "mean_rms": bad_value}
                    with self.assertRaises(ValueError):
                        voice_profiler.apply_profile_manifest_update(
                            str(path), {"id": "v1"}, bad_features, "Warm"
                        )
                    self.assertEqual(original, path.read_text(encoding="utf-8"))

            # Direct _StrictJSONEncoder check guarantees allow_nan=False even if live_manifest contains NaN.
            with self.assertRaises(ValueError):
                json.dumps([{"x": float("nan")}], cls=voice_profiler._StrictJSONEncoder)

    def test_deep_nested_manifest_rejected_identically_without_recursion_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.gguf"
            model.write_bytes(b"gguf")
            out_csv = root / "out.csv"

            # Depth 100 (list -> dict -> 98 nested lists) is accepted; depth 101 and 1500 are rejected as ValueError.
            ok_nested = "[]"
            for _ in range(97):
                ok_nested = f"[{ok_nested}]"
            ok_path = root / "ok_depth.json"
            ok_path.write_text(f'[{{"id": "ok", "nested": {ok_nested}}}]', encoding="utf-8")
            loaded = voice_profiler.get_safe_voice_manifest(str(ok_path))
            self.assertEqual("ok", loaded[0]["id"])

            for depth in (101, 1500):
                with self.subTest(depth=depth):
                    deep_path = root / f"deep_{depth}.json"
                    deep_path.write_text("[" * depth + "]" * depth, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "nesting depth"):
                        voice_profiler.get_safe_voice_manifest(str(deep_path))
                    with patch.object(voice_profiler, "DEPENDENCY_ERROR", None), \
                         patch.dict(sys.modules, {"llama_cpp": SimpleNamespace(Llama=object())}):
                        report = voice_profiler.run_preflight(str(deep_path), str(model), str(out_csv), [])
                    self.assertEqual("failed", report["status"])
                    self.assertTrue(any("nesting depth" in err for err in report["errors"]), report["errors"])


class VoiceProfilerF13AndMalformedFieldsTests(unittest.TestCase):
    def test_non_string_dataset_id_handled_safely_across_helpers_and_cli(self):
        for bad_id in (123, None, ["a"], {"k": "v"}, True, 3.14):
            with self.subTest(bad_id=bad_id):
                self.assertEqual(("", "", None), voice_profiler.get_dataset_identity(bad_id))
                self.assertEqual("", voice_profiler.parse_narrator_name(bad_id))
                self.assertEqual("", voice_profiler.parse_book_title(bad_id))
                self.assertIsNone(voice_profiler.find_epub(bad_id, []))
                row = voice_profiler.profile_csv_row({
                    "id": "v1",
                    "dataset_id": bad_id,
                    "voice_profile": "Warm baritone",
                    "voice_features": {"mean_f0": 135.0, "std_f0": 12.0, "speaking_rate": 3.5},
                })
                self.assertIsNotNone(row)
                self.assertEqual("", row["narrator"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rc, manifest_path, csv_path, logs = _run_profiler_main(
                root,
                [{"id": "v1", "dataset_id": 123, "zip_source": "v1.zip"}],
            )
            self.assertEqual(0, rc, logs)
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual("Warm baritone — steady narrator", saved[0]["voice_profile"])
            with csv_path.open(newline="", encoding="utf-8") as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual([""], [r["narrator"] for r in csv_rows])

    def test_profile_csv_row_handles_huge_pitch_and_malformed_entry_types(self):
        self.assertIsNone(voice_profiler.profile_csv_row("not a dict"))
        self.assertIsNone(voice_profiler.profile_csv_row({"id": "x", "voice_profile": ["list"], "voice_features": {}}))
        row = voice_profiler.profile_csv_row({
            "id": "huge",
            "dataset_id": "narrator_jane_doe_book",
            "voice_profile": "Warm baritone",
            "voice_features": {"mean_f0": 10**400, "std_f0": 10.0, "speaking_rate": 3.0},
        })
        self.assertIsNotNone(row)
        self.assertEqual("unknown", row["gender_est"])

    def test_non_string_zip_source_is_not_treated_as_valid_batch_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rc, manifest_path, _, logs = _run_profiler_main(
                root,
                [{"id": "bad_zip", "dataset_id": "narrator_a_book", "zip_source": 123}],
            )
            self.assertEqual(0, rc, logs)
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertNotIn("voice_profile", saved[0])


if __name__ == "__main__":
    unittest.main()
