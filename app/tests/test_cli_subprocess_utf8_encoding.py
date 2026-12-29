"""CLI tools must decode text subprocess output as UTF-8 with replacement (#4051).

Windows before Python 3.15 defaults text-mode subprocess pipes to the host ANSI
code page (for example cp1252), and POSIX C locales default to ASCII. Calling
subprocess.run(..., text=True) without encoding="utf-8", errors="replace"
crashes with UnicodeDecodeError (or silently drops data) when a child emits
non-ASCII text or raw invalid bytes.

All strings and fixtures are synthetic.
"""
import ast
import functools
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401 - register bounded CI profile

APP = Path(__file__).resolve().parent.parent
ROOT = APP.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import env_doctor
import gpu_stats
from tools import triage_label_audit

CHILD_MARK = "ALEXANDRIA_CLI_UTF8_CHILD"
# Closing curly quote contains UTF-8 byte 0x9d (undefined in cp1252); arrow and
# CJK fail ASCII and cp1252; 0x81 and 0xff fail ASCII, cp1252, and strict UTF-8.
SAMPLE_UTF8 = "caf\u00e9 \u201cquote\u201d \u2192 \u7530\u4e2d\u2122"
INVALID_UTF8 = b"\x81\xff"

GPU_PROBES = (
    "run_chains/cloud_adapter_eval_remaining3_20260824.sh",
    "run_chains/cloud_balanced_eval_20260824.sh",
    "run_chains/cloud_tts_chatterbox_compare_20260824.sh",
    "run_chains/cloud_tts_indextts_compare_20260824.sh",
    "run_chains/cloud_tts_qwen_compare_20260824.py",
    "alexandria_colab.ipynb",
)

TEXT_CALL_COUNTS = {
    "env_doctor.py": 1,
    "gpu_stats.py": 4,
    "tools/triage_label_audit.py": 1,
    "tools/build_whisper.py": 1,
    "tools/windows_export_staging_qualification.py": 5,
    "tools/deptry/test_deptry_config.py": 3,
    "tools/diagnostics/windows_import_checks.py": 6,
}
SUBPROCESS_TEXT_FUNCS = frozenset({
    "subprocess.run",
    "subprocess.check_output",
    "subprocess.Popen",
    "run_owned_capture",
})
_legacy_classes = []


@functools.lru_cache(maxsize=None)
def _load_module(name, path, extra_sys_path=None):
    added = []
    if extra_sys_path is not None and str(extra_sys_path) not in sys.path:
        sys.path.insert(0, str(extra_sys_path))
        added.append(str(extra_sys_path))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for entry in added:
            if entry in sys.path:
                sys.path.remove(entry)


def _iter_text_subprocess_calls(rel_path):
    """Yield the callee, call and keywords for each text subprocess."""
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = ast.unparse(node.func)
        if callee not in SUBPROCESS_TEXT_FUNCS:
            continue
        kws = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
        if ("encoding" in kws or any(isinstance(kws.get(name), ast.Constant) and kws[name].value is True
                                     for name in ("text", "universal_newlines"))):
            yield callee, node, kws


def _constant_str(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _decode_as_legacy_pipe(raw_bytes, kwargs):
    """Decode raw bytes using the caller's subprocess text kwargs under a C locale."""
    encoding = kwargs.get("encoding")
    errors = kwargs.get("errors")
    if encoding is None:
        encoding = "ascii"
    if errors is None:
        errors = "strict"
    stream = io.TextIOWrapper(io.BytesIO(raw_bytes), encoding=encoding, errors=errors)
    return stream.read()


def _answer_subprocess(target_module, attr, get_answer):
    """Replace target_module.<attr> so it runs a real child emitting raw bytes."""
    real_fn = getattr(target_module, attr)

    def wrapped(command, *args, **options):
        stdout, stderr, code = get_answer(command, options)
        source = (
            f"import sys; sys.stdout.buffer.write({stdout!r}); "
            f"sys.stderr.buffer.write({stderr!r}); sys.exit({code})"
        )
        return real_fn([sys.executable, "-I", "-S", "-c", source], *args, **options)

    return patch.object(target_module, attr, side_effect=wrapped)


def _get_gpu_probe(rel_path):
    """Find the single nvidia-smi call without running any model or notebook setup."""
    source = (ROOT / rel_path).read_text(encoding="utf-8")
    if rel_path.endswith(".ipynb"):
        programs = ["".join(cell["source"]) for cell in json.loads(source)["cells"]
                    if cell["cell_type"] == "code"]
    elif rel_path.endswith(".sh"):
        programs = [part.split("\nPY", 1)[0] for part in source.split("<<'PY'\n")[1:]]
    else:
        programs = [source]
    calls = [
        node for program in programs if "nvidia-smi" in program
        for node in ast.walk(ast.parse(program, filename=rel_path))
        if isinstance(node, ast.Call) and ast.unparse(node.func) in ("subprocess.check_output", "subprocess.run")
        and node.args and isinstance(node.args[0], ast.List) and node.args[0].elts
        and _constant_str(node.args[0].elts[0]) == "nvidia-smi"
    ]
    if len(calls) != 1:
        raise AssertionError(f"{rel_path}: expected one nvidia-smi call, found {len(calls)}")
    return calls[0]


def _run_gpu_probe(rel_path, payload):
    call = _get_gpu_probe(rel_path)
    with _answer_subprocess(subprocess, call.func.attr, lambda _cmd, _opts: (payload, b"", 0)):
        result = eval(compile(ast.Expression(call), rel_path, "eval"), {"subprocess": subprocess})
    return result.stdout if isinstance(result, subprocess.CompletedProcess) else result


def run_legacy_classes(report_path):
    """Child entry point: run marked classes under LC_ALL=C PYTHONUTF8=0."""
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(
        test for cls in _legacy_classes for test in loader.loadTestsFromTestCase(cls)
    )
    report = {test.id(): "" for test in suite}
    result = unittest.TestResult()
    suite.run(result)
    for test, details in result.failures + result.errors:
        report[test.id().split(" ")[0]] += details
    Path(report_path).write_text(json.dumps(report), encoding="ascii")


@functools.lru_cache(maxsize=1)
def get_child_report():
    environment = {
        **os.environ,
        CHILD_MARK: "1",
        "LC_ALL": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
        "PYTHONPATH": os.pathsep.join((str(APP), str(ROOT))),
    }
    environment.pop("PYTHONIOENCODING", None)
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder, "report.json")
        code = (
            "import sys; from tests import test_cli_subprocess_utf8_encoding as t; "
            "t.run_legacy_classes(sys.argv[1])"
        )
        child = subprocess.run(
            [sys.executable, "-c", code, str(report)],
            cwd=APP,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        if not report.is_file():
            raise AssertionError("Legacy-locale child stopped early:\n" + child.stdout)
        return json.loads(report.read_text(encoding="ascii"))


def in_legacy_child(cls):
    """Execute each test method inside the shared C-locale child process."""
    def make_wrapper(method):
        @functools.wraps(method)
        def run(self):
            if os.environ.get(CHILD_MARK):
                return method(self)
            problem = get_child_report()[self.id()]
            if problem:
                self.fail(problem)
        return run

    for name in [n for n in vars(cls) if n.startswith("test_")]:
        setattr(cls, name, make_wrapper(vars(cls)[name]))
    _legacy_classes.append(cls)
    return cls


@in_legacy_child
class LegacyLocaleSubprocessTests(unittest.TestCase):
    """Real OS subprocess checks under LC_ALL=C PYTHONUTF8=0."""

    def test_gpu_probes_keep_utf8_and_replace_invalid_bytes(self):
        for rel_path in GPU_PROBES:
            for label, expected in ((b"GPU \xff", "GPU \ufffd"), ("GPU \u03b1".encode(), "GPU \u03b1")):
                with self.subTest(file=rel_path, label=label):
                    output = _run_gpu_probe(rel_path, label + b", 16384 MiB\n")
                    self.assertEqual(expected + ", 16384 MiB\n", output)

    def test_control_unencoded_text_subprocess_fails_on_utf8_and_invalid_bytes(self):
        payload = SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b"\n"
        source = f"import sys; sys.stdout.buffer.write({payload!r})"
        with self.assertRaises(UnicodeDecodeError):
            subprocess.run([sys.executable, "-I", "-S", "-c", source],
                           capture_output=True, text=True, timeout=15)

    def test_env_doctor_probe_interpreter_handles_utf8_invalid_bytes_and_child_prints(self):
        stdout = SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b'\n{"fixture": "1.2.3"}\n'
        stderr = b"warn: " + SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b"\n"
        with _answer_subprocess(env_doctor.subprocess, "run", lambda _cmd, _opts: (stdout, stderr, 0)):
            result = env_doctor.probe_interpreter(sys.executable, ["fixture"])
        self.assertEqual({"fixture": "1.2.3"}, result)

        # Real PROBE_SCRIPT execution: package import prints non-ASCII text under LC_ALL=C.
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "fixture_utf8_pkg"
            pkg.mkdir()
            (pkg / "__init__.py").write_text(
                f"print({SAMPLE_UTF8!r})\n__version__ = '2.0'\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"PYTHONPATH": tmp, "PYTHONDONTWRITEBYTECODE": "1"}):
                real_result = env_doctor.probe_interpreter(sys.executable, ["fixture_utf8_pkg"])
            surr = Path(tmp) / "fixture_surrogate_pkg"
            surr.mkdir()
            (surr / "__init__.py").write_text(
                "print(chr(0xdcff))\n__version__ = '3.0'\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {
                "PYTHONPATH": tmp,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUTF8": "0",
                "PYTHONIOENCODING": "utf-8:replace",
            }):
                surr_result = env_doctor.probe_interpreter(sys.executable, ["fixture_surrogate_pkg"])
        self.assertEqual({"fixture_utf8_pkg": "2.0"}, real_result)
        self.assertEqual({"fixture_surrogate_pkg": "3.0"}, surr_result)

    def test_gpu_stats_non_take_identity_helpers_decode_utf8_and_invalid_bytes(self):
        nv_stdout = b"42\n" + SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b"\n"
        nv_stderr = b"note: " + SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b"\n"
        with _answer_subprocess(gpu_stats.subprocess, "run", lambda _cmd, _opts: (nv_stdout, nv_stderr, 0)):
            self.assertEqual(42.0, gpu_stats.nvidia_smi_utilization(timeout=10))

        card = {"card0": {"GPU use (%)": "19", "Card series": SAMPLE_UTF8}}
        rocm_stdout = (
            b"warn: " + SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b"\n"
            + json.dumps(card, ensure_ascii=False).encode("utf-8") + b"\n"
        )
        with _answer_subprocess(gpu_stats.subprocess, "run", lambda _cmd, _opts: (rocm_stdout, nv_stderr, 0)):
            self.assertEqual(card, gpu_stats.run_rocm_smi_json(["--showuse"], timeout=10))

    def test_lmstudio_keeps_nvidia_info_despite_invalid_stderr(self):
        import lmstudio_settings
        import sylvaril_gpu_probe

        def answer(command, options):
            return b"Synthetic, 16000, 15800\n", b"\x81 corrupt warning\n", 0

        with patch.object(sylvaril_gpu_probe, "run_rocm_smi_json", return_value=None), \
                _answer_subprocess(subprocess, "run", answer) as run:
            self.assertEqual({"name": "Synthetic", "backend": "cuda",
                              "used": 15800 * 1024**2, "total": 16000 * 1024**2},
                             lmstudio_settings.get_local_gpu_info())
        run.assert_called_once_with(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5)

    def test_review_refuses_full_nvidia_gpu_despite_invalid_stderr(self):
        import review_script

        def answer(command, options):
            return b"15800, 16000\n", b"\x81 corrupt warning\n", 0

        with patch.object(review_script, "run_rocm_smi_json", return_value=None), \
                _answer_subprocess(subprocess, "run", answer) as run:
            self.assertFalse(review_script.wait_for_vram_headroom(fail_fast=True))
        run.assert_called_once_with(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5)

    def test_system_has_gpu_falls_back_after_non_ascii_nvidia_error(self):
        payload = SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8

        def answer(command, options):
            self.assertEqual(5, options["timeout"])
            if command == ["nvidia-smi", "-L"]:
                return b"", payload, 1
            self.assertEqual([sys.executable, "--showproductname"], command)
            return payload, b"", 0

        with patch.object(gpu_stats.platform, "system", return_value="Windows"), \
                patch.object(gpu_stats.shutil, "which", return_value=sys.executable), \
                _answer_subprocess(gpu_stats.subprocess, "run", answer) as run:
            self.assertEqual((True, "AMD/ROCm"), gpu_stats.system_has_gpu())
            self.assertEqual(2, run.call_count)

    def test_triage_label_audit_gh_open_items_decodes_utf8_titles_and_error_stderr(self):
        item = {"number": 4051, "title": SAMPLE_UTF8, "labels": []}
        stdout = json.dumps([[item]], ensure_ascii=False).encode("utf-8") + b"\n"
        stderr = b"notice: " + SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b"\n"
        with _answer_subprocess(triage_label_audit.subprocess, "run", lambda _cmd, _opts: (stdout, stderr, 0)):
            self.assertEqual([item], triage_label_audit._gh_open_items("owner/repo"))

        err_stderr = b"denied: " + SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b"\n"
        with _answer_subprocess(triage_label_audit.subprocess, "run", lambda _cmd, _opts: (b"", err_stderr, 1)):
            with self.assertRaises(SystemExit) as raised:
                triage_label_audit._gh_open_items("owner/repo")
        self.assertIn(SAMPLE_UTF8, str(raised.exception))
        self.assertIn("\ufffd", str(raised.exception))

    def test_build_whisper_hip_rocminfo_decodes_utf8_and_invalid_bytes(self):
        build_whisper = _load_module(
            "build_whisper_utf8_test", ROOT / "tools/build_whisper.py", ROOT / "tools"
        )
        rocminfo_out = (
            b"Marketing Name: AMD Radeon\xe2\x84\xa2 " + SAMPLE_UTF8.encode("utf-8")
            + INVALID_UTF8 + b"\n  Name:                    gfx1201\n"
        )
        rocminfo_err = b"notice: " + INVALID_UTF8 + b"\n"
        real_capture = build_whisper.run_owned_capture
        real_python = sys.executable

        def wrapped_capture(command, **kwargs):
            self.assertEqual(["rocminfo"], command)
            source = (
                f"import sys; sys.stdout.buffer.write({rocminfo_out!r}); "
                f"sys.stderr.buffer.write({rocminfo_err!r})"
            )
            with patch.object(sys, "executable", real_python):
                return real_capture([real_python, "-I", "-S", "-c", source], **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "venv" / "bin"
            bin_dir.mkdir(parents=True)
            (bin_dir / ("cmake.exe" if os.name == "nt" else "cmake")).write_text("stub", encoding="utf-8")
            fake_py = bin_dir / "python"
            marker = root / ".marker"
            with patch.object(build_whisper, "verify_whisper_assets"), \
                    patch.object(build_whisper.importlib.metadata, "version", return_value=build_whisper.CMAKE_VERSION), \
                    patch.object(build_whisper.sys, "executable", str(fake_py)), \
                    patch.object(build_whisper, "run_owned_capture", side_effect=wrapped_capture), \
                    patch.object(build_whisper, "run_build_command") as run_build:
                with self.assertRaisesRegex(RuntimeError, "without an executable"):
                    build_whisper.build("hip", root, marker)
        self.assertIn("-DAMDGPU_TARGETS=gfx1201", run_build.call_args_list[0].args[0])

    def test_windows_export_staging_qualification_git_state_decodes_utf8_and_invalid_bytes(self):
        qualification = _load_module(
            "windows_export_staging_qual_utf8_test",
            ROOT / "tools/windows_export_staging_qualification.py",
        )
        head_bytes = b"0123456789abcdef " + SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b"\n"
        status_bytes = b"?? " + SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b".txt\n"

        def answer(command, _options):
            if "rev-parse" in command:
                return head_bytes, b"", 0
            if "status" in command:
                return status_bytes, b"", 0
            raise AssertionError(f"Unexpected command: {command!r}")

        with _answer_subprocess(qualification.subprocess, "check_output", answer):
            state = qualification._git_state()
        self.assertTrue(state["dirty"])
        self.assertIn(SAMPLE_UTF8, state["head"])
        self.assertIn("\ufffd", state["head"])

    def test_deptry_config_test_helpers_decode_utf8_and_invalid_bytes(self):
        deptry_tests = _load_module(
            "test_deptry_config_utf8_test",
            ROOT / "tools/deptry/test_deptry_config.py",
            ROOT / "tools/deptry",
        )
        payload = SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b"\n"
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "emit.py"
            script.write_text(
                f"import sys\nsys.stdout.buffer.write({payload!r})\nsys.stderr.buffer.write({payload!r})\n",
                encoding="utf-8",
            )
            completed = deptry_tests._run_check(script)
        self.assertEqual(0, completed.returncode)
        self.assertIn(SAMPLE_UTF8, completed.stdout)
        self.assertIn("\ufffd", completed.stdout)
        self.assertIn(SAMPLE_UTF8, completed.stderr)
        self.assertIn("\ufffd", completed.stderr)

        usage_err = payload + b"full (exit 2)\nproduction (exit 2)\n"
        with _answer_subprocess(deptry_tests.subprocess, "run", lambda _cmd, _opts: (payload, usage_err, 1)):
            case = deptry_tests.DeptryExitCodeTests("test_check_fails_when_deptry_exits_with_usage_error")
            case.test_check_fails_when_deptry_exits_with_usage_error()

    def test_text_call_sites_decode_non_utf8_bytes_at_runtime(self):
        """Exercise the exact literal text-decoding kwargs of every fixed call site across all 7 files."""
        payload = SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8 + b"\n"
        source = f"import sys; sys.stdout.buffer.write({payload!r}); sys.stderr.buffer.write({payload!r})"
        checked = 0
        for rel_path in TEXT_CALL_COUNTS:
            for callee, node, kws in _iter_text_subprocess_calls(rel_path):
                if callee == "subprocess.Popen":
                    continue
                call_kwargs = {}
                for name in ("text", "encoding", "errors", "check"):
                    if name in kws and isinstance(kws[name], ast.Constant):
                        call_kwargs[name] = kws[name].value
                with self.subTest(file=rel_path, line=node.lineno, callee=callee):
                    if callee == "subprocess.check_output":
                        out = subprocess.check_output(
                            [sys.executable, "-I", "-S", "-c", source],
                            stderr=subprocess.DEVNULL,
                            **call_kwargs,
                        )
                        self.assertIn(SAMPLE_UTF8, out)
                        self.assertIn("\ufffd", out)
                    else:
                        completed = subprocess.run(
                            [sys.executable, "-I", "-S", "-c", source],
                            capture_output=True,
                            **call_kwargs,
                        )
                        self.assertIn(SAMPLE_UTF8, completed.stdout)
                        self.assertIn("\ufffd", completed.stdout)
                        self.assertIn(SAMPLE_UTF8, completed.stderr)
                        self.assertIn("\ufffd", completed.stderr)
                checked += 1
        # The interactive Popen in the Windows export check is covered by the AST contract only.
        self.assertEqual(sum(TEXT_CALL_COUNTS.values()) - 1, checked)


class SubprocessEncodingContractTests(unittest.TestCase):
    """AST contract for CLI tools and GPU probes."""

    def test_gpu_probes_declare_utf8_replace(self):
        for rel_path in GPU_PROBES:
            with self.subTest(file=rel_path):
                keywords = {kw.arg: _constant_str(kw.value) for kw in _get_gpu_probe(rel_path).keywords}
                self.assertEqual("utf-8", keywords.get("encoding"))
                self.assertEqual("replace", keywords.get("errors"))

    def test_every_text_subprocess_call_declares_utf8_replace(self):
        for rel_path, expected in TEXT_CALL_COUNTS.items():
            calls = list(_iter_text_subprocess_calls(rel_path))
            self.assertEqual(expected, len(calls), rel_path)
            for callee, node, kws in calls:
                with self.subTest(file=rel_path, line=node.lineno, callee=callee):
                    self.assertEqual(
                        "utf-8",
                        _constant_str(kws.get("encoding")),
                        f"{rel_path}:{node.lineno} {callee} must pass encoding='utf-8'",
                    )
                    self.assertEqual(
                        "replace",
                        _constant_str(kws.get("errors")),
                        f"{rel_path}:{node.lineno} {callee} must pass errors='replace'",
                    )

    def test_python_child_invocations_configure_utf8_environment(self):
        captured_env = {}

        def spy_run(_cmd, **kwargs):
            captured_env.update(kwargs.get("env") or {})
            return subprocess.CompletedProcess([], 0, '{"pkg": "1.0"}\n', "")

        with patch.dict(os.environ, {"PYTHONUTF8": "0", "PYTHONIOENCODING": "ascii"}):
            with patch.object(env_doctor.subprocess, "run", side_effect=spy_run):
                self.assertEqual({"pkg": "1.0"}, env_doctor.probe_interpreter(sys.executable, ["pkg"]))
            self.assertEqual("0", os.environ.get("PYTHONUTF8"))
            self.assertEqual("ascii", os.environ.get("PYTHONIOENCODING"))
        self.assertEqual("1", captured_env.get("PYTHONUTF8"))
        self.assertEqual("utf-8:surrogateescape", captured_env.get("PYTHONIOENCODING"))

        checks_tree = ast.parse(
            (ROOT / "tools/diagnostics/windows_import_checks.py").read_text(encoding="utf-8"),
            filename="tools/diagnostics/windows_import_checks.py",
        )
        main_fn = next(
            node for node in checks_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        env_lines = {}
        first_call_line = None
        for node in ast.walk(main_fn):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if (isinstance(target, ast.Subscript)
                        and ast.unparse(target.value) == "os.environ"
                        and _constant_str(target.slice) in ("PYTHONUTF8", "PYTHONIOENCODING")):
                    env_lines[_constant_str(target.slice)] = (node.lineno, _constant_str(node.value))
            elif isinstance(node, ast.Call):
                callee = ast.unparse(node.func)
                if callee in SUBPROCESS_TEXT_FUNCS or callee == "run_phase_with_lock":
                    if first_call_line is None or node.lineno < first_call_line:
                        first_call_line = node.lineno
        self.assertIsNotNone(first_call_line)
        self.assertIn("PYTHONUTF8", env_lines)
        self.assertIn("PYTHONIOENCODING", env_lines)
        self.assertEqual("1", env_lines["PYTHONUTF8"][1])
        self.assertEqual("utf-8:surrogateescape", env_lines["PYTHONIOENCODING"][1])
        self.assertLess(env_lines["PYTHONUTF8"][0], first_call_line)
        self.assertLess(env_lines["PYTHONIOENCODING"][0], first_call_line)


UNICODE_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)),
    min_size=1,
    max_size=40,
)
RAW_NOISE = st.binary(max_size=48)


class SubprocessEncodingPropertyTests(unittest.TestCase):
    """Property checks: arbitrary UTF-8 and raw invalid bytes never crash decoding."""

    @given(rel_path=st.sampled_from(GPU_PROBES), noise=RAW_NOISE)
    @example(rel_path="alexandria_colab.ipynb", noise=b"\xff")
    def test_gpu_probe_decodes_arbitrary_bytes(self, rel_path, noise):
        payload = b"GPU " + noise + b", 16384 MiB\n"
        expected = payload.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        self.assertEqual(expected, _run_gpu_probe(rel_path, payload))

    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        cls.whisper_root = Path(cls._temp.name)
        bin_dir = cls.whisper_root / "venv" / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / ("cmake.exe" if os.name == "nt" else "cmake")).write_text("stub", encoding="utf-8")
        cls.fake_python = str(bin_dir / "python")
        cls.build_whisper = _load_module(
            "build_whisper_prop_test", ROOT / "tools/build_whisper.py", ROOT / "tools"
        )
        cls.qualification = _load_module(
            "windows_export_staging_qual_prop_test",
            ROOT / "tools/windows_export_staging_qualification.py",
        )

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    @given(prefix=RAW_NOISE, version=UNICODE_TEXT)
    @example(prefix=b"warn: " + SAMPLE_UTF8.encode("utf-8") + INVALID_UTF8, version="1.2.3")
    def test_probe_interpreter_survives_arbitrary_prefix_bytes_and_unicode(self, prefix, version):
        raw_out = prefix + b"\n" + json.dumps({"pkg": version}).encode("utf-8") + b"\n"
        raw_err = prefix

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, 0, _decode_as_legacy_pipe(raw_out, kwargs), _decode_as_legacy_pipe(raw_err, kwargs)
            )

        with patch.object(env_doctor.subprocess, "run", side_effect=fake_run):
            self.assertEqual({"pkg": version}, env_doctor.probe_interpreter(sys.executable, ["pkg"]))

    @given(stdout=RAW_NOISE, stderr=RAW_NOISE, code=st.sampled_from([0, 1]))
    @example(stdout=SAMPLE_UTF8.encode("utf-8"), stderr=INVALID_UTF8, code=0)
    @example(stdout=b"\xe3\x80\x80", stderr=INVALID_UTF8, code=0)  # Ideographic space.
    @example(stdout=INVALID_UTF8, stderr=b"", code=0)
    @example(stdout=INVALID_UTF8, stderr=b"", code=1)
    def test_system_has_gpu_requires_success_and_nonblank_output(self, stdout, stderr, code):
        def fake_run(command, **options):
            return subprocess.CompletedProcess(
                command, code, _decode_as_legacy_pipe(stdout, options), _decode_as_legacy_pipe(stderr, options)
            )

        present = code == 0 and bool(stdout.decode("utf-8", "replace").strip())
        with patch.object(gpu_stats.platform, "system", return_value="Windows"), \
                patch.object(gpu_stats.shutil, "which", return_value=sys.executable) as which, \
                patch.object(gpu_stats.subprocess, "run", side_effect=fake_run) as run:
            self.assertEqual((True, "NVIDIA") if present else (False, None), gpu_stats.system_has_gpu())
            self.assertEqual(1 if present else 2, run.call_count)
            which.side_effect = lambda name: sys.executable if name == "rocm-smi" else None
            self.assertEqual((True, "AMD/ROCm") if present else (False, None), gpu_stats.system_has_gpu())

    @given(noise=RAW_NOISE, used=st.integers(min_value=0, max_value=16000))
    @example(noise=b"\x81 corrupt warning\n", used=15800)
    def test_nvidia_stderr_cannot_change_vram_readings(self, noise, used):
        import lmstudio_settings
        import review_script
        import sylvaril_gpu_probe

        def fake_run(command, **options):
            stdout = (f"Synthetic, 16000, {used}\n" if "=name," in command[1]
                      else f"{used}, 16000\n").encode("ascii")
            return subprocess.CompletedProcess(
                command, 0, _decode_as_legacy_pipe(stdout, options), _decode_as_legacy_pipe(noise, options)
            )

        with patch.object(sylvaril_gpu_probe, "run_rocm_smi_json", return_value=None), \
                patch.object(review_script, "run_rocm_smi_json", return_value=None), \
                patch.object(subprocess, "run", side_effect=fake_run):
            self.assertEqual((16000 * 1024**2, used * 1024**2), lmstudio_settings.get_local_vram_bytes())
            self.assertEqual((used * 1024**2, 16000 * 1024**2), review_script.get_vram_usage())

    @given(noise=RAW_NOISE, label=UNICODE_TEXT, util=st.integers(min_value=0, max_value=100))
    @example(noise=INVALID_UTF8, label=SAMPLE_UTF8, util=37)
    def test_gpu_stats_non_take_identity_helpers_survive_arbitrary_bytes(self, noise, label, util):
        single_line_noise = noise.replace(b"\n", b" ").replace(b"\r", b" ")
        nv_out = f"{util}\n".encode("utf-8") + single_line_noise
        nv_err = noise

        def fake_nv(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, 0, _decode_as_legacy_pipe(nv_out, kwargs), _decode_as_legacy_pipe(nv_err, kwargs)
            )

        with patch.object(gpu_stats.subprocess, "run", side_effect=fake_nv):
            self.assertEqual(float(util), gpu_stats.nvidia_smi_utilization(timeout=5))

        card = {"card0": {"GPU use (%)": str(util), "Card": label}}
        rocm_out = (
            b"WARN: " + single_line_noise + b"\n"
            + json.dumps(card, ensure_ascii=False).encode("utf-8") + b"\n"
        )

        def fake_rocm(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, 0, _decode_as_legacy_pipe(rocm_out, kwargs), _decode_as_legacy_pipe(nv_err, kwargs)
            )

        with patch.object(gpu_stats.subprocess, "run", side_effect=fake_rocm):
            self.assertEqual(card, gpu_stats.run_rocm_smi_json(["--showuse"], timeout=5))

    @given(
        title=UNICODE_TEXT,
        noise=RAW_NOISE,
        arch=st.from_regex(r"gfx[0-9a-f]{3,4}", fullmatch=True),
    )
    @example(title=SAMPLE_UTF8, noise=INVALID_UTF8, arch="gfx1201")
    def test_triage_build_whisper_and_git_state_survive_arbitrary_unicode_and_bytes(
        self, title, noise, arch
    ):
        single_line_noise = noise.replace(b"\n", b" ").replace(b"\r", b" ")

        # 1. triage_label_audit._gh_open_items
        item = {"number": 1, "title": title, "labels": []}
        gh_out = json.dumps([[item]], ensure_ascii=False).encode("utf-8")

        def fake_gh(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, 0, _decode_as_legacy_pipe(gh_out, kwargs), _decode_as_legacy_pipe(noise, kwargs)
            )

        with patch.object(triage_label_audit.subprocess, "run", side_effect=fake_gh):
            self.assertEqual([item], triage_label_audit._gh_open_items("owner/repo"))

        # 2. build_whisper.build('hip') rocminfo capture
        build_whisper = self.build_whisper
        rocm_out = (
            b"Marketing Name: " + title.replace("\n", " ").replace("\r", " ").encode("utf-8")
            + single_line_noise + b"\n  Name: " + arch.encode("ascii") + b"\n"
        )

        def fake_capture(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, 0, _decode_as_legacy_pipe(rocm_out, kwargs), _decode_as_legacy_pipe(noise, kwargs)
            )

        with patch.object(build_whisper, "verify_whisper_assets"), \
                patch.object(build_whisper.importlib.metadata, "version", return_value=build_whisper.CMAKE_VERSION), \
                patch.object(build_whisper.sys, "executable", self.fake_python), \
                patch.object(build_whisper, "run_owned_capture", side_effect=fake_capture), \
                patch.object(build_whisper, "run_build_command") as run_build:
            with self.assertRaisesRegex(RuntimeError, "without an executable"):
                build_whisper.build("hip", self.whisper_root, self.whisper_root / ".marker")
        self.assertIn("-DAMDGPU_TARGETS=" + arch, run_build.call_args_list[0].args[0])

        # 3. windows_export_staging_qualification._git_state
        qualification = self.qualification
        head_raw = b"0123456789abcdef" + single_line_noise + b"\n"
        status_raw = b"?? " + title.encode("utf-8") + single_line_noise + b"\n"

        def fake_check_output(cmd, **kwargs):
            raw = head_raw if "rev-parse" in cmd else status_raw
            return _decode_as_legacy_pipe(raw, kwargs)

        with patch.object(qualification.subprocess, "check_output", side_effect=fake_check_output):
            state = qualification._git_state()
        self.assertTrue(state["dirty"])
        self.assertTrue(state["head"].startswith("0123456789abcdef"))

    def test_hypothesis_properties_use_shared_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(6, len(found))
        for name, configured in found.items():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, configured, name)


if __name__ == "__main__":
    unittest.main()
