"""Native concurrent queue writers, retention, and active status after rotation."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from tests.test_support import requires_linux_queue_tools

REPO = Path(__file__).resolve().parents[2]
HELPER = Path(os.environ.get("QUEUE_ROTATION_HELPER", REPO / "run_chains/lib/gpu_queue_log.sh"))
LIMIT = 8388608


@requires_linux_queue_tools
class QueueRotationTests(unittest.TestCase):
    def test_status_words_in_names_do_not_clear_start_but_terminal_fields_do(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("LOCK_FAILED_retry", "PENDING_FAILED_retry", "KILLED_retry", "ordinary"):
                with self.subTest(name=name):
                    start = f"2026-10-01T00:00:00Z START    {name}"
                    (root / "q.log").write_text(start + "\nstamp QUEUED   LOCK_FAILED_retry\n")
                    result = self.run_shell(root, "get_logged_queue_job")
                    self.assertEqual(0, result.returncode, result.stderr)
                    self.assertEqual(name, result.stdout.strip())
                    for status in ("OK", "FAILED", "REFUSED", "NO_VRAM", "NO_LLM", "KILLED",
                                   "LOCK_FAILED", "PENDING_FAILED", "INTERRUPTED", "STOPPED"):
                        (root / "q.log").write_text(start + f"\nstamp {status:<9} {name}\n")
                        result = self.run_shell(root, "get_logged_queue_job")
                        self.assertEqual(0, result.returncode, result.stderr)
                        self.assertEqual("", result.stdout)

    def test_unrelated_terminal_preserves_active_owner_and_real_completion_clears_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("active", "active job", "active (queued)"):
                start = f"stamp START    {name} owner_pid=123"
                for status in ("FAILED", "LOCK_FAILED", "PENDING_FAILED"):
                    (root / "q.log").write_text(start + f"\nstamp {status} {name} owner_pid=456\n")
                    result = self.run_shell(root, "get_logged_queue_job")
                    self.assertEqual(name, result.stdout.strip(), result.stderr)
                (root / "q.log").write_text(start + f"\nstamp FAILED {name} rc=2 owner_pid=123\n")
                self.assertEqual("", self.run_shell(root, "get_logged_queue_job").stdout)
            (root / "q.log").write_text("stamp START    active job\nstamp PENDING_FAILED other job\n")
            self.assertEqual("active job", self.run_shell(root, "get_logged_queue_job").stdout.strip())
            with open(root / "q.log", "a") as stream:
                stream.write("stamp FAILED active job rc=2\n")
            self.assertEqual("", self.run_shell(root, "get_logged_queue_job").stdout)

    def run_shell(self, root, body, *args):
        return subprocess.run(["bash", "-c", 'source "$1"; QLOG="$2"; ' + body,
                               "fixture", str(HELPER), str(root / "q.log"), *args],
                              capture_output=True, text=True, timeout=30)

    def test_retention_preserves_active_start_beyond_all_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qlog = root / "q.log"
            start = "2026-10-01T00:00:00Z START    日本語 job"
            for index in range(6):
                previous = qlog.read_text() if qlog.exists() else start + "\n"
                qlog.write_text(previous + "x" * (LIMIT - len(previous.encode()) - 1) + "\n")
                result = self.run_shell(root, 'append_queue_log "stamp QUEUED   event$3"; get_logged_queue_job', str(index))
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual("日本語 job", result.stdout.strip())
                self.assertLessEqual(qlog.stat().st_size, LIMIT)
                self.assertTrue((root / "q.log.1").exists())
            self.assertEqual(3, len(list(root.glob("q.log.[0-9]"))))
            result = self.run_shell(root, 'append_queue_log "stamp OK       日本語 job"; get_logged_queue_job')
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual("", result.stdout)

    def test_concurrent_writers_rotate_without_losing_or_splitting_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # > one log, < total retention; every record must survive exactly once.
            processes = []
            body = 'source "$1"; QLOG="$2"; printf -v padding "%65500s" ""; for ((i=0;i<40;i++)); do append_queue_log "$3:$i:$padding" || exit; done'
            for index in range(6):
                processes.append(subprocess.Popen(["bash", "-c", body, "fixture", str(HELPER), str(root / "q.log"), str(index)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            try:
                for process in processes:
                    out, err = process.communicate(timeout=30)
                    self.assertEqual(0, process.returncode, err)
                records = []
                for p in [root / "q.log.3", root / "q.log.2", root / "q.log.1", root / "q.log"]:
                    if p.exists():
                        self.assertLessEqual(p.stat().st_size, LIMIT)
                        records.extend(p.read_text().splitlines())
                self.assertEqual(240, len(records))
                self.assertEqual({f"{j}:{i}" for j in range(6) for i in range(40)}, {r.rsplit(":", 1)[0] for r in records})
                self.assertTrue(all(len(r.rsplit(":", 1)[1]) == 65500 for r in records))
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=5)

    def test_pause_and_resume_use_rotation_and_fail_loud_on_bad_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qlog = root / "q.log"
            qlog.write_bytes(b"x" * (LIMIT - 1) + b"\n")
            env = {**os.environ, "GPU_QLOG": str(qlog), "GPU_PAUSE_FLAG": str(root / "paused")}
            for action in ("on", "off"):
                result = subprocess.run(["bash", str(REPO / "gpu_pause.sh"), action], env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(0, result.returncode, result.stderr)
            self.assertTrue((root / "q.log.1").exists())
            self.assertIn("PAUSED", qlog.read_text())
            self.assertIn("RESUMED", qlog.read_text())
            qlog.unlink()
            qlog.mkdir()
            result = subprocess.run(["bash", str(REPO / "gpu_pause.sh"), "off"], env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(8, result.returncode, result.stderr)
            self.assertNotIn("queue released", result.stdout)

    def test_actual_status_retains_live_job_across_rotation(self):
        from tests import test_gpu_pause_status_batch as status_tests
        with status_tests.PauseStatusBatchTests.fixture(self) as (root, env, child):
            qlog = root / "q.log"
            start = qlog.read_bytes()
            qlog.write_bytes(start + b"x" * (LIMIT - len(start) - 1) + b"\n")
            result = self.run_shell(root, 'append_queue_log "stamp QUEUED   waiting"')
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("running job: long job\n", status_tests.PauseStatusBatchTests.status(self, env))
            result = self.run_shell(root, 'append_queue_log "stamp OK       long job"')
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("running job: none\n", status_tests.PauseStatusBatchTests.status(self, env))

    def test_bad_archive_destination_refuses_record_and_releases_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qlog = root / "q.log"
            original = b"x" * (LIMIT - 1) + b"\n"
            qlog.write_bytes(original)
            archive = root / "q.log.1"
            archive.mkdir()
            result = self.run_shell(root, 'append_queue_log "stamp QUEUED   refused"')
            self.assertEqual(8, result.returncode, result.stderr)
            self.assertIn("queue log update failed", result.stderr)
            self.assertEqual(original, qlog.read_bytes())
            self.assertEqual([], list(archive.iterdir()))
            archive.rmdir()
            result = self.run_shell(root, 'append_queue_log "stamp QUEUED   next"')
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("next", qlog.read_text())

    def _run_gpu_pause(self, root, qlog, flag, *args, stub_smi=False, cwd=None, extra_env=None, preexec_fn=None):
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("GPU_")
        }
        env.update(
            GPU_QLOG=str(qlog),
            GPU_PAUSE_FLAG=str(flag),
            GPU_PENDING_DIR=str(root / "pending"),
            GPU_PROGRESS_DIR=str(root / "progress"),
        )
        if stub_smi:
            bin_dir = root / "bin"
            bin_dir.mkdir(exist_ok=True)
            for name in ("rocm-smi", "nvidia-smi"):
                stub = bin_dir / name
                if not stub.exists():
                    stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                    stub.chmod(0o755)
            env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(REPO / "gpu_pause.sh"), *args],
            env=env,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            preexec_fn=preexec_fn,
        )

    def test_pause_resume_and_status_happy_path_and_idempotent_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qlog = root / "q.log"
            flag = root / "nested" / "flags" / "gpu_paused"

            before = self._run_gpu_pause(root, qlog, flag, "status", stub_smi=True)
            self.assertEqual(0, before.returncode, before.stderr)
            self.assertIn("queue: running", before.stdout)

            paused = self._run_gpu_pause(root, qlog, flag, "on")
            self.assertEqual(0, paused.returncode, paused.stderr)
            self.assertIn("queue paused", paused.stdout)
            self.assertTrue(flag.is_file())
            stamp = flag.read_text(encoding="utf-8").strip()
            self.assertRegex(stamp, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
            self.assertIn("PAUSED   queue held by gpu_pause", qlog.read_text(encoding="utf-8"))

            while_paused = self._run_gpu_pause(root, qlog, flag, "status", stub_smi=True)
            self.assertEqual(0, while_paused.returncode, while_paused.stderr)
            self.assertIn(f"queue: PAUSED since {stamp}", while_paused.stdout)

            resumed = self._run_gpu_pause(root, qlog, flag, "off")
            self.assertEqual(0, resumed.returncode, resumed.stderr)
            self.assertIn("queue released", resumed.stdout)
            self.assertFalse(flag.exists())
            self.assertIn("RESUMED  queue released by gpu_pause", qlog.read_text(encoding="utf-8"))

            after = self._run_gpu_pause(root, qlog, flag, "status", stub_smi=True)
            self.assertEqual(0, after.returncode, after.stderr)
            self.assertIn("queue: running", after.stdout)

            # Removing an already-absent flag stays a clean idempotent resume.
            again = self._run_gpu_pause(root, qlog, flag, "off")
            self.assertEqual(0, again.returncode, again.stderr)
            self.assertIn("queue released", again.stdout)
            self.assertEqual(2, qlog.read_text(encoding="utf-8").count("RESUMED  queue released by gpu_pause"))

            # Leading-dash flag directories and names must be handled as paths, not options.
            dash_flag = "-dir/gpu_paused"
            dash_on = self._run_gpu_pause(root, qlog, dash_flag, "on", cwd=root)
            self.assertEqual(0, dash_on.returncode, dash_on.stderr)
            self.assertTrue((root / dash_flag).is_file())
            dash_off = self._run_gpu_pause(root, qlog, dash_flag, "off", cwd=root)
            self.assertEqual(0, dash_off.returncode, dash_off.stderr)
            self.assertFalse((root / dash_flag).exists())

    def test_pause_on_fails_without_logging_when_flag_dir_or_file_cannot_be_written(self):
        import resource
        import signal
        import time

        sentinel = "2026-10-01T00:00:00Z QUEUED   sentinel\n"
        cases = (
            "parent_is_file",
            "readonly_dir_mkdir",
            "readonly_dir_write",
            "readonly_flag_file",
            "flag_is_directory",
            "flag_is_dev_null",
            "flag_is_symlink_to_regular",
            "flag_is_dangling_symlink",
            "flag_is_fifo",
            "write_error_no_empty_flag",
            "date_fails",
        )
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                qlog = root / "q.log"
                qlog.write_text(sentinel, encoding="utf-8")
                restore_modes = []
                symlink_target = None
                extra_env = None
                preexec_fn = None
                try:
                    if case == "parent_is_file":
                        blocker = root / "notadir"
                        blocker.write_text("x", encoding="utf-8")
                        flag = blocker / "gpu_paused"
                    elif case == "readonly_dir_mkdir":
                        ro_dir = root / "ro_mkdir"
                        ro_dir.mkdir()
                        ro_dir.chmod(0o555)
                        restore_modes.append((ro_dir, 0o755))
                        flag = ro_dir / "sub" / "gpu_paused"
                    elif case == "readonly_dir_write":
                        ro_dir = root / "ro_write"
                        ro_dir.mkdir()
                        ro_dir.chmod(0o555)
                        restore_modes.append((ro_dir, 0o755))
                        flag = ro_dir / "gpu_paused"
                    elif case == "readonly_flag_file":
                        flag = root / "ro_paused"
                        flag.write_text("original\n", encoding="utf-8")
                        flag.chmod(0o444)
                        restore_modes.append((flag, 0o644))
                    elif case == "flag_is_directory":
                        flag = root / "flag_dir"
                        flag.mkdir()
                    elif case == "flag_is_dev_null":
                        flag = Path("/dev/null")
                    elif case == "flag_is_symlink_to_regular":
                        symlink_target = root / "target.txt"
                        symlink_target.write_text("keep-me\n", encoding="utf-8")
                        flag = root / "flag_link"
                        flag.symlink_to(symlink_target)
                    elif case == "flag_is_dangling_symlink":
                        symlink_target = root / "missing_target.txt"
                        flag = root / "dangling_link"
                        flag.symlink_to(symlink_target)
                    elif case == "flag_is_fifo":
                        flag = root / "flag_fifo"
                        os.mkfifo(flag)
                    elif case == "write_error_no_empty_flag":
                        flag = root / "fsize_paused"

                        def limit_fsize():
                            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
                            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)

                        preexec_fn = limit_fsize
                    elif case == "date_fails":
                        bin_dir = root / "bin"
                        bin_dir.mkdir()
                        fake_date = bin_dir / "date"
                        fake_date.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                        fake_date.chmod(0o755)
                        extra_env = {"PATH": str(bin_dir) + os.pathsep + os.environ.get("PATH", "")}
                        flag = root / "date_fail_paused"

                    result = self._run_gpu_pause(
                        root, qlog, flag, "on", extra_env=extra_env, preexec_fn=preexec_fn
                    )
                    self.assertEqual(1, result.returncode, f"expected rc=1 for {case}: stdout={result.stdout!r} stderr={result.stderr!r}")
                    self.assertTrue(result.stderr.strip(), f"expected stderr diagnostic for {case}")
                    if case in ("parent_is_file", "readonly_dir_mkdir"):
                        self.assertIn("cannot create pause flag directory", result.stderr)
                    elif case == "date_fails":
                        self.assertIn("cannot determine pause timestamp", result.stderr)
                    else:
                        self.assertIn("cannot write pause flag", result.stderr)
                    self.assertNotIn("queue paused", result.stdout)
                    self.assertEqual(sentinel, qlog.read_text(encoding="utf-8"))
                    if case in ("parent_is_file", "readonly_dir_mkdir", "readonly_dir_write", "write_error_no_empty_flag", "date_fails"):
                        self.assertFalse(flag.exists())
                    elif case == "readonly_flag_file":
                        self.assertEqual("original\n", flag.read_text(encoding="utf-8"))
                    elif case == "flag_is_directory":
                        self.assertTrue(flag.is_dir())
                    elif case == "flag_is_symlink_to_regular":
                        self.assertEqual("keep-me\n", symlink_target.read_text(encoding="utf-8"))
                        self.assertTrue(flag.is_symlink())
                    elif case == "flag_is_dangling_symlink":
                        self.assertFalse(symlink_target.exists())
                        self.assertTrue(flag.is_symlink())
                    absent_qlog = root / "absent.log"
                    absent_result = self._run_gpu_pause(
                        root, absent_qlog, flag, "on", extra_env=extra_env, preexec_fn=preexec_fn
                    )
                    self.assertEqual(1, absent_result.returncode)
                    self.assertFalse(absent_qlog.exists())
                finally:
                    for path, mode in reversed(restore_modes):
                        path.chmod(mode)

        # Failed `on --now` flag creation must not signal the running job.
        with self.subTest(case="on_now_flag_write_fails"), tempfile.TemporaryDirectory() as tmp:
            import shlex
            root = Path(tmp)
            wrapper = root / "gpu_job.sh"
            got_term = root / "got_term"
            ready = root / "ready"
            wrapper.write_text(
                "#!/bin/bash\n"
                f"trap 'echo TERM > {shlex.quote(str(got_term))}; exit 0' TERM\n"
                f"echo ready > {shlex.quote(str(ready))}\n"
                "while :; do sleep 0.1; done\n",
                encoding="utf-8",
            )
            wrapper.chmod(0o755)
            child = subprocess.Popen([str(wrapper), "now_victim"], start_new_session=True)
            try:
                deadline = time.monotonic() + 3
                while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(ready.exists())
                qlog = root / "q.log"
                start_line = "2026-10-01T00:00:00Z START    now_victim\n"
                qlog.write_text(start_line, encoding="utf-8")
                blocker = root / "notadir"
                blocker.write_text("x", encoding="utf-8")
                result = self._run_gpu_pause(root, qlog, blocker / "gpu_paused", "on", "--now")
                time.sleep(0.2)
                self.assertEqual(1, result.returncode, result.stderr)
                self.assertIsNone(child.poll())
                self.assertFalse(got_term.exists())
                self.assertEqual(start_line, qlog.read_text(encoding="utf-8"))
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=5)

    def test_pause_off_fails_without_logging_when_flag_cannot_be_removed(self):
        sentinel = "2026-10-01T00:00:00Z PAUSED   queue held by gpu_pause\n"
        for case in ("flag_is_directory", "readonly_dir_existing_flag", "unsearchable_parent_dir", "broken_symlink_readonly_dir", "date_fails"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                qlog = root / "q.log"
                qlog.write_text(sentinel, encoding="utf-8")
                restore_modes = []
                extra_env = None
                try:
                    if case == "flag_is_directory":
                        flag = root / "flag_dir"
                        flag.mkdir()
                    elif case == "readonly_dir_existing_flag":
                        ro_dir = root / "ro_dir"
                        ro_dir.mkdir()
                        flag = ro_dir / "gpu_paused"
                        flag.write_text("2026-10-01T00:00:00Z\n", encoding="utf-8")
                        ro_dir.chmod(0o555)
                        restore_modes.append((ro_dir, 0o755))
                    elif case == "unsearchable_parent_dir":
                        locked_dir = root / "no_access"
                        locked_dir.mkdir()
                        flag = locked_dir / "gpu_paused"
                        flag.write_text("2026-10-01T00:00:00Z\n", encoding="utf-8")
                        locked_dir.chmod(0o000)
                        restore_modes.append((locked_dir, 0o755))
                    elif case == "broken_symlink_readonly_dir":
                        ro_dir = root / "ro_broken"
                        ro_dir.mkdir()
                        flag = ro_dir / "broken_paused"
                        flag.symlink_to(root / "no_such_target")
                        ro_dir.chmod(0o555)
                        restore_modes.append((ro_dir, 0o755))
                    elif case == "date_fails":
                        bin_dir = root / "bin"
                        bin_dir.mkdir()
                        fake_date = bin_dir / "date"
                        fake_date.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                        fake_date.chmod(0o755)
                        extra_env = {"PATH": str(bin_dir) + os.pathsep + os.environ.get("PATH", "")}
                        flag = root / "date_fail_paused"
                        flag.write_text("2026-10-01T00:00:00Z\n", encoding="utf-8")

                    result = self._run_gpu_pause(root, qlog, flag, "off", extra_env=extra_env)
                    self.assertEqual(1, result.returncode, f"expected rc=1 for {case}: stdout={result.stdout!r} stderr={result.stderr!r}")
                    self.assertTrue(result.stderr.strip(), f"expected stderr diagnostic for {case}")
                    if case == "date_fails":
                        self.assertIn("cannot determine resume timestamp", result.stderr)
                    else:
                        self.assertIn("cannot remove pause flag", result.stderr)
                    self.assertNotIn("queue released", result.stdout)
                    self.assertEqual(sentinel, qlog.read_text(encoding="utf-8"))
                    absent_qlog = root / "absent.log"
                    absent_result = self._run_gpu_pause(root, absent_qlog, flag, "off", extra_env=extra_env)
                    self.assertEqual(1, absent_result.returncode)
                    self.assertFalse(absent_qlog.exists())
                finally:
                    for path, mode in reversed(restore_modes):
                        path.chmod(mode)
                if case == "flag_is_directory":
                    self.assertTrue(flag.is_dir())
                elif case == "broken_symlink_readonly_dir":
                    self.assertTrue(flag.is_symlink())
                elif case == "date_fails":
                    self.assertFalse(flag.exists())
                else:
                    self.assertTrue(flag.is_file())

    def test_pause_off_with_absent_flag_in_readonly_dir_succeeds_idempotently(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qlog = root / "q.log"
            ro_dir = root / "ro_empty"
            ro_dir.mkdir()
            ro_dir.chmod(0o555)
            try:
                result = self._run_gpu_pause(root, qlog, ro_dir / "gpu_paused", "off")
            finally:
                ro_dir.chmod(0o755)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("queue released", result.stdout)
            self.assertIn("RESUMED  queue released by gpu_pause", qlog.read_text(encoding="utf-8"))
