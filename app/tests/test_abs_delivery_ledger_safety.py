"""Fail-first unit tests for #4095 and #4096 in app/audiobookshelf_delivery.py.

Pure stdlib + app modules only (zero top-level hypothesis imports; bare-Python CI safe).
"""
import concurrent.futures
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import audiobookshelf_delivery as delivery


def _valid_entry(entry_id="entry-1", status="in_flight", **overrides):
    row = {
        "id": entry_id,
        "status": status,
        "created_at": 1.0,
        "book_token": "a" * 64,
        "sha256": "b" * 64,
        "library_id": "lib_1",
        "folder_id": "fol_1",
        "output_bytes": 1024,
    }
    row.update(overrides)
    return row


def _write_raw_ledger(data_dir, payload):
    Path(delivery._ledger_path(data_dir)).write_text(json.dumps(payload), encoding="utf-8")


def _reset_recovery_state(*dirs):
    """Clear recovery tracking for test directories (supports pre- and post-fix)."""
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


class AbsLedgerValidationSafetyTests(unittest.TestCase):
    def test_null_and_malformed_created_at_rejected_without_crashing_get_ledger(self):
        bad_values = [
            None,
            True,
            False,
            "1234",
            "",
            [],
            {},
            float("nan"),
            float("inf"),
            float("-inf"),
            10 ** 400,
        ]
        for bad in bad_values:
            with self.subTest(created_at=repr(bad)):
                bad_row = _valid_entry("bad-row", status="in_flight", created_at=bad)
                self.assertIsNone(delivery._validate_ledger_entry(bad_row))

        # Exact #4095 repro: corrupt in_flight row with created_at=null on disk
        # alongside a valid row must not raise TypeError in get_ledger / discard.
        with tempfile.TemporaryDirectory() as td:
            _reset_recovery_state(td)
            self.addCleanup(_reset_recovery_state, td)
            corrupt = _valid_entry("null-ts", status="in_flight", created_at=None)
            valid_stale = _valid_entry("good-stale", status="in_flight", created_at=1.0)
            _write_raw_ledger(td, [corrupt, valid_stale])

            ledger = delivery.get_ledger(td)
            self.assertEqual([row["id"] for row in ledger], ["good-stale"])
            self.assertEqual(ledger[0]["status"], "unknown")
            self.assertEqual(
                [row["id"] for row in sorted(ledger, key=lambda r: r.get("created_at", 0))],
                ["good-stale"],
            )

            # Sibling discard path also works cleanly without crashing.
            discarded = delivery.discard_unknown_delivery(td, "good-stale", True)
            self.assertEqual(discarded["status"], "failed")

    def test_nan_and_infinity_created_at_in_raw_json_file_are_dropped(self):
        with tempfile.TemporaryDirectory() as td:
            _reset_recovery_state(td)
            self.addCleanup(_reset_recovery_state, td)
            raw_json = (
                '[{"id": "nan-row", "status": "in_flight", "created_at": NaN, '
                '"book_token": "' + "a" * 64 + '", "sha256": "' + "b" * 64 + '", '
                '"library_id": "lib_1", "folder_id": "fol_1", "output_bytes": 10}, '
                '{"id": "inf-row", "status": "in_flight", "created_at": Infinity, '
                '"book_token": "' + "a" * 64 + '", "sha256": "' + "b" * 64 + '", '
                '"library_id": "lib_1", "folder_id": "fol_1", "output_bytes": 10}, '
                '{"id": "huge-row", "status": "in_flight", "created_at": 1' + "0" * 400 + ', '
                '"book_token": "' + "a" * 64 + '", "sha256": "' + "b" * 64 + '", '
                '"library_id": "lib_1", "folder_id": "fol_1", "output_bytes": 10}, '
                '{"id": "ok-row", "status": "unknown", "created_at": 5.5, '
                '"book_token": "' + "a" * 64 + '", "sha256": "' + "b" * 64 + '", '
                '"library_id": "lib_1", "folder_id": "fol_1", "output_bytes": 10}]'
            )
            Path(delivery._ledger_path(td)).write_text(raw_json, encoding="utf-8")
            ledger = delivery.get_ledger(td)
            self.assertEqual([row["id"] for row in ledger], ["ok-row"])

    def test_sibling_timestamp_and_boolean_byte_invariants(self):
        for ts_field in ("upload_accepted_at", "reconciled_at", "reconciled_verified_at", "discarded_at"):
            for bad in (None, True, False, "2026-01-01", float("nan"), float("inf"), 10 ** 400):
                with self.subTest(field=ts_field, value=repr(bad)):
                    row = _valid_entry("bad-ts", status="unknown", **{ts_field: bad})
                    self.assertIsNone(delivery._validate_ledger_entry(row))
            for good in (0, 1, 1700000000.5):
                with self.subTest(field=ts_field, value=good):
                    row = _valid_entry("good-ts", status="unknown", **{ts_field: good})
                    self.assertIsNotNone(delivery._validate_ledger_entry(row))

        for bad_bytes in (True, False, -1, 2 ** 31 + 1, 1.5, "10", None):
            with self.subTest(output_bytes=repr(bad_bytes)):
                row = _valid_entry("bad-bytes", status="unknown", output_bytes=bad_bytes)
                self.assertIsNone(delivery._validate_ledger_entry(row))
            with self.subTest(reconciled_bytes=repr(bad_bytes)):
                row = _valid_entry("bad-rec-bytes", status="sent", reconciled_bytes=bad_bytes)
                self.assertIsNone(delivery._validate_ledger_entry(row))

    def test_valid_entries_with_omitted_or_numeric_created_at_preserved(self):
        omitted = _valid_entry("omitted", status="unknown")
        omitted.pop("created_at")
        self.assertIsNotNone(delivery._validate_ledger_entry(omitted))
        for val in (0, 1, -1.5, time.time()):
            row = _valid_entry("ok", status="unknown", created_at=val)
            self.assertIsNotNone(delivery._validate_ledger_entry(row))

    def test_demote_interrupted_deliveries_guards_unvalidated_malformed_created_at(self):
        # Defense in depth: even if _read_ledger_raw returns an unvalidated row,
        # demote_interrupted_deliveries must never crash and must fail-closed to unknown.
        for bad in (None, "not-a-number", True, float("nan"), float("inf"), 10 ** 400):
            with self.subTest(created_at=repr(bad)), tempfile.TemporaryDirectory() as td:
                _reset_recovery_state(td)
                self.addCleanup(_reset_recovery_state, td)
                row = _valid_entry("injected", status="in_flight", created_at=bad)
                with patch.object(delivery, "_read_ledger_raw", return_value=[row]), \
                        patch.object(delivery, "_write_ledger") as mock_write:
                    result = delivery.demote_interrupted_deliveries(td)
                self.assertEqual(len(result), 1)
                self.assertEqual(result[0]["status"], "unknown")
                self.assertIn("Interrupted by restart", result[0]["error"])
                mock_write.assert_called_once()

    def test_has_byte_proof_rejects_boolean_and_non_finite_fields(self):
        base = _valid_entry(
            "proof",
            status="sent",
            output_bytes=1,
            reconciled_sha256="b" * 64,
            reconciled_bytes=1,
            reconciled_item_id="item_1",
            reconciled_file_id="file_1",
            reconciled_verified_at=123.0,
        )
        self.assertTrue(delivery._has_byte_proof(base))
        self.assertFalse(delivery._has_byte_proof(dict(base, reconciled_bytes=True)))
        self.assertFalse(delivery._has_byte_proof(dict(base, output_bytes=True)))
        self.assertFalse(delivery._has_byte_proof(dict(base, reconciled_verified_at=True)))
        self.assertFalse(delivery._has_byte_proof(dict(base, reconciled_verified_at=0)))
        self.assertFalse(delivery._has_byte_proof(dict(base, reconciled_verified_at=-1.0)))
        self.assertFalse(delivery._has_byte_proof(dict(base, reconciled_verified_at=float("nan"))))
        self.assertFalse(delivery._has_byte_proof(dict(base, reconciled_verified_at=None)))

    def test_reconcile_delivery_refuses_boolean_output_bytes_without_network(self):
        with tempfile.TemporaryDirectory() as td:
            _reset_recovery_state(td)
            self.addCleanup(_reset_recovery_state, td)
            corrupt = _valid_entry(
                "bool-bytes",
                status="unknown",
                output_bytes=True,
                server="http://127.0.0.1:13378",
                base_url="http://127.0.0.1:13378",
                title="Synthetic",
            )
            with patch.object(delivery, "get_ledger", return_value=[corrupt]), \
                    patch.object(delivery, "get_library_items", side_effect=AssertionError("network must not run")), \
                    patch.object(delivery, "_update_reconciled_entry", side_effect=lambda _d, e: e):
                result = delivery.reconcile_delivery(
                    td, "bool-bytes", "http://127.0.0.1:13378", "fake-token"
                )
            self.assertEqual(result["status"], "unknown")
            self.assertIn("malformed", result["reconciliation"])


class AbsPerDirRecoveryTrackingTests(unittest.TestCase):
    def test_multiple_data_dirs_each_recover_stale_in_flight_and_legacy_sent(self):
        # Exact #4096 repro: two temp data_dirs in the same process must BOTH
        # demote stale in_flight and unverified legacy sent rows.
        with tempfile.TemporaryDirectory() as dir1, tempfile.TemporaryDirectory() as dir2:
            _reset_recovery_state(dir1, dir2)
            self.addCleanup(_reset_recovery_state, dir1, dir2)

            for idx, td in enumerate((dir1, dir2), 1):
                _write_raw_ledger(td, [
                    _valid_entry(f"stale-{idx}", status="in_flight", created_at=1.0),
                    _valid_entry(f"legacy-sent-{idx}", status="sent", created_at=1.0),
                ])

            ledger1 = {row["id"]: row for row in delivery.get_ledger(dir1)}
            ledger2 = {row["id"]: row for row in delivery.get_ledger(dir2)}

            self.assertEqual(ledger1["stale-1"]["status"], "unknown")
            self.assertEqual(ledger1["legacy-sent-1"]["status"], "unknown")
            self.assertEqual(ledger2["stale-2"]["status"], "unknown")
            self.assertEqual(ledger2["legacy-sent-2"]["status"], "unknown")

    def test_discard_on_second_dir_recovers_stale_in_flight_after_first_dir(self):
        with tempfile.TemporaryDirectory() as dir1, tempfile.TemporaryDirectory() as dir2:
            _reset_recovery_state(dir1, dir2)
            self.addCleanup(_reset_recovery_state, dir1, dir2)

            _write_raw_ledger(dir1, [_valid_entry("stale-1", status="in_flight", created_at=1.0)])
            _write_raw_ledger(dir2, [_valid_entry("stale-2", status="in_flight", created_at=1.0)])

            delivery.get_ledger(dir1)
            discarded = delivery.discard_unknown_delivery(dir2, "stale-2", True)
            self.assertEqual(discarded["status"], "failed")
            self.assertIn("Interrupted by restart", discarded["error"])

    def test_path_aliases_and_symlink_share_one_canonical_recovery_slot(self):
        with tempfile.TemporaryDirectory() as root:
            real_dir = Path(root) / "real_data"
            real_dir.mkdir()
            (real_dir / "sub").mkdir()
            link_dir = Path(root) / "link_data"
            os.symlink(real_dir, link_dir)
            _reset_recovery_state(real_dir)
            self.addCleanup(_reset_recovery_state, real_dir)

            # First access recovers real_dir.
            self.assertEqual(delivery.get_ledger(str(real_dir)), [])

            # Seed an unverified sent row after startup recovery. Accessing via
            # equivalent aliases must NOT re-run startup recovery on real_dir.
            delivery.save_ledger_entry(
                str(real_dir),
                _valid_entry("post-recovery-sent", status="sent", created_at=1.0),
            )
            aliases = [
                str(real_dir) + os.sep,
                os.path.join(str(real_dir), "."),
                os.path.join(str(real_dir), "sub", ".."),
                real_dir,
                str(link_dir),
                link_dir,
            ]
            for alias in aliases:
                with self.subTest(alias=alias):
                    rows = delivery.get_ledger(alias)
                    self.assertEqual(rows[0]["status"], "sent")
                    self.assertEqual(delivery.demote_interrupted_deliveries(alias), [])
                    self.assertEqual(delivery.get_ledger(alias)[0]["status"], "sent")

    def test_relocated_symlink_target_triggers_recovery_for_new_target(self):
        with tempfile.TemporaryDirectory() as root:
            dir_a = Path(root) / "dir_a"
            dir_b = Path(root) / "dir_b"
            dir_a.mkdir()
            dir_b.mkdir()
            link = Path(root) / "active_data"
            os.symlink(dir_a, link)
            _reset_recovery_state(dir_a, dir_b)
            self.addCleanup(_reset_recovery_state, dir_a, dir_b)

            _write_raw_ledger(dir_a, [_valid_entry("a-stale", status="in_flight", created_at=1.0)])
            _write_raw_ledger(dir_b, [_valid_entry("b-stale", status="in_flight", created_at=1.0)])

            rows_a = delivery.get_ledger(link)
            self.assertEqual(rows_a[0]["status"], "unknown")

            # Relocate the symlink to dir_b in the same process.
            link.unlink()
            os.symlink(dir_b, link)
            rows_b = delivery.get_ledger(link)
            self.assertEqual(rows_b[0]["status"], "unknown")

    def test_failed_recovery_does_not_mark_dir_as_recovered(self):
        with tempfile.TemporaryDirectory() as td:
            _reset_recovery_state(td)
            self.addCleanup(_reset_recovery_state, td)
            _write_raw_ledger(td, [_valid_entry("retry-stale", status="in_flight", created_at=1.0)])

            with patch.object(delivery, "_write_ledger", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    delivery.get_ledger(td)

            # Next call must still recover td because the prior write failed.
            rows = delivery.get_ledger(td)
            self.assertEqual(rows[0]["status"], "unknown")

    def test_concurrent_recovery_across_multiple_dirs_and_same_dir_is_thread_safe(self):
        with tempfile.TemporaryDirectory() as root:
            dirs = [Path(root) / f"d{i}" for i in range(6)]
            for idx, d in enumerate(dirs):
                d.mkdir()
                _write_raw_ledger(d, [_valid_entry(f"stale-{idx}", status="in_flight", created_at=1.0)])
            _reset_recovery_state(*dirs)
            self.addCleanup(_reset_recovery_state, *dirs)

            # Part 1: 6 threads racing on 6 distinct dirs simultaneously.
            barrier = threading.Barrier(len(dirs))

            def recover_one(path):
                barrier.wait(timeout=5)
                return delivery.get_ledger(path)

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(dirs)) as pool:
                futures = [pool.submit(recover_one, d) for d in dirs]
                results = [fut.result(timeout=10) for fut in futures]
            for rows in results:
                self.assertEqual(rows[0]["status"], "unknown")

            # Part 2: 8 threads racing on ONE fresh dir; _write_ledger runs exactly once.
            shared = Path(root) / "shared"
            shared.mkdir()
            _write_raw_ledger(shared, [_valid_entry("shared-stale", status="in_flight", created_at=1.0)])
            _reset_recovery_state(shared)
            self.addCleanup(_reset_recovery_state, shared)

            write_count = 0
            real_write = delivery._write_ledger

            def counting_write(d, ledger):
                nonlocal write_count
                write_count += 1
                return real_write(d, ledger)

            barrier2 = threading.Barrier(8)

            def race_same():
                barrier2.wait(timeout=5)
                delivery.demote_interrupted_deliveries(shared)

            with patch.object(delivery, "_write_ledger", side_effect=counting_write):
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    futures2 = [pool.submit(race_same) for _ in range(8)]
                    for fut in futures2:
                        fut.result(timeout=10)

            self.assertEqual(write_count, 1)
            self.assertEqual(delivery.get_ledger(shared)[0]["status"], "unknown")


if __name__ == "__main__":
    unittest.main()
