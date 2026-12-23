"""The language packages that only experiments use stay out of the app's install.

A person who runs an experiment without one must read which package to install,
before the run costs GPU time, and never get a result without its package name.
"""
import contextlib
import importlib.metadata
import io
import json
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from experiments import (aligned_japanese_accent, asr_backends, asr_reading_rescore, cjk_chunk_quality,
                         contextual_tone_model, discover_foreign_terms, expected_prosody,
                         expected_prosody_fusion, japanese_text_boundary, language_packages,
                         measure_respellings)

APP = Path(__file__).parent.parent
MODULES = ("pykakasi", "pypinyin", "pyopenjtalk", "sudachipy", "romkan2", "spellchecker")
PACKAGES = {"pykakasi", "pypinyin", "pyopenjtalk", "pyopenjtalk-plus", "sudachipy",
            "sudachidict-core", "romkan2", "pyspellchecker"}


def get_pins(name):
    """-> {normalized package: version} for the `==` lines of one requirements file."""
    pins = {}
    for line in (APP / name).read_text(encoding="utf-8").splitlines():
        match = re.match(r"([A-Za-z0-9._-]+)==([^\s;#]+)", line)
        if match:
            pins[re.sub(r"[-_.]+", "-", match[1]).lower()] = match[2]
    return pins


def without_language_packages():
    """Make every import of the packages fail, whatever this environment has."""
    return patch.dict(sys.modules, dict.fromkeys(MODULES))


class RequirementFilesTest(unittest.TestCase):
    def test_the_app_does_not_install_them(self):
        names = {re.sub(r"[-_.]+", "-", re.split(r"[\s=<>~!\[;@#]", line, maxsplit=1)[0]).lower()
                 for line in (APP / "requirements.txt").read_text(encoding="utf-8").splitlines()}
        self.assertIn("fastapi", names)
        self.assertEqual(set(), names & PACKAGES)

    def test_the_tests_use_the_versions_the_experiments_use(self):
        experiments, tests = get_pins("requirements-experiments.txt"), get_pins("requirements-test.txt")
        shared = experiments.keys() & tests.keys()
        self.assertLessEqual({"pykakasi", "romkan2", "pyopenjtalk-plus", "sudachipy", "sudachidict-core"}, shared)
        self.assertEqual({name: experiments[name] for name in shared}, {name: tests[name] for name in shared})

    def test_every_package_an_experiment_asks_for_has_a_pin(self):
        pins, asked = get_pins("requirements-experiments.txt"), set()
        for path in (APP / "experiments").glob("*.py"):
            for names in re.findall(r'get_install_hint\("([^"]+)"\)', path.read_text(encoding="utf-8")):
                asked.update(re.sub(r"[-_.]+", "-", name).lower() for name in names.split())
        self.assertEqual(PACKAGES - {"pyopenjtalk"}, asked)
        self.assertEqual(set(), asked - pins.keys())

    def test_experiments_and_preparer_pins_support_python_314_and_stay_aligned(self):
        from packaging.requirements import Requirement
        root = APP.parent

        def resolved(path, python):
            env = {"python_version": python, "python_full_version": f"{python}.0",
                   "sys_platform": "linux", "platform_system": "Linux",
                   "platform_machine": "x86_64", "os_name": "posix"}
            out = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                text = line.partition(" #")[0].strip()
                if not text or text.startswith(("#", "-")):
                    continue
                req = Requirement(text)
                if not req.marker or req.marker.evaluate(env):
                    out[re.sub(r"[-_.]+", "-", req.name).lower()] = str(req.specifier)
            return out

        for python, scipy_v, sklearn_v in (("3.10", "==1.15.3", "==1.7.2"),
                                           ("3.12", "==1.15.3", "==1.7.2"),
                                           ("3.13", "==1.15.3", "==1.7.2"),
                                           ("3.14", "==1.18.1", "==1.10.0")):
            with self.subTest(python=python):
                exp = resolved(APP / "requirements-experiments.txt", python)
                prep = resolved(root / "requirements-preparer.txt", python)
                self.assertEqual(scipy_v, exp["scipy"])
                self.assertEqual(sklearn_v, exp["scikit-learn"])
                self.assertEqual("==6.3", exp["silero-vad"])
                self.assertEqual("==6.3", prep["silero-vad"])
                self.assertEqual("==0.14.0", prep["soundfile"])
                self.assertEqual("==4.15.0", prep["beautifulsoup4"])
                self.assertEqual("==3.2.1", prep["intervaltree"])


class MissingPackageTest(unittest.TestCase):
    def assert_names_the_install(self, text, package):
        self.assertIn("uv pip install", text)
        self.assertIn(sys.executable, text)
        self.assertIn(package, text)
        self.assertIn(f'-c "{(APP / "requirements-experiments.txt").as_uri()}"', text)

    def test_each_experiment_says_what_to_install(self):
        cases = {
            "pyopenjtalk-plus": lambda: aligned_japanese_accent.mora_units("橋"),
            "pypinyin": lambda: contextual_tone_model.get_tones("你好"),
            "romkan2": lambda: measure_respellings.rows_for_terms([], ["tanaka"], {}, "ja"),
        }
        with without_language_packages():
            for package, call in cases.items():
                with self.subTest(package=package), self.assertRaises(SystemExit) as caught:
                    call()
                self.assert_names_the_install(str(caught.exception), package)
            self.assert_names_the_install(expected_prosody.describe("橋", "ja")["error"], "pyopenjtalk-plus")
            self.assert_names_the_install(expected_prosody.describe("你好", "zh")["error"], "pypinyin")
            detector, reason = discover_foreign_terms.build_detector()
        self.assertIsNone(detector)
        self.assert_names_the_install(reason, "sudachidict_core")

    def test_a_gpu_run_stops_before_it_loads_a_model(self):
        """Both loops would go on without readings: one records an error per term
        and the other leaves the reading score out."""
        engine = Mock(side_effect=AssertionError("the model must not load"))
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, "candidates.json")
            source.write_text(json.dumps({"candidates": [
                {"term": "tanaka", "kana": "タナカ", "books": 99, "series": 1, "verdict": "ja"}]}), encoding="utf-8")
            runs = {
                "measure_respellings": (measure_respellings.main, ["--candidates", str(source),
                                        "--work", folder, "--out", str(Path(folder, "out.json"))]),
                "cjk_chunk_quality": (cjk_chunk_quality.main, [part for name in (
                                      "config", "zh", "ja", "rates", "whisper-bin", "whisper-model", "work", "out")
                                      for part in (f"--{name}", str(source))]),
            }
            for name, (main, arguments) in runs.items():
                with self.subTest(name), without_language_packages(), \
                        patch.dict(sys.modules, {"tts": types.SimpleNamespace(TTSEngine=engine)}), \
                        patch.object(sys, "argv", [name, *arguments]), \
                        contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    main()
                self.assert_names_the_install(str(caught.exception), "pykakasi")
            self.assertFalse(Path(folder, "out.json").exists())

    def test_a_missing_package_stops_the_run_before_its_model_loads(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, "generated.json")
            source.write_text(json.dumps({"rows": []}), encoding="utf-8")
            for module, loader, package in ((aligned_japanese_accent, "Aligner", "pyopenjtalk-plus"),
                                            (contextual_tone_model, "extract_rows", "pypinyin")):
                with self.subTest(package), without_language_packages(), patch.object(module, loader) as load, \
                        patch.object(sys, "argv", [package, "--generated", str(source), "--out", str(Path(folder, "out.json"))]), \
                        self.assertRaises(SystemExit) as caught:
                    module.main()
                self.assert_names_the_install(str(caught.exception), package)
                load.assert_not_called()
            with without_language_packages(), patch.object(asr_backends, "get_asr_rows") as load, \
                    patch.object(sys, "argv", ["asr_backends", "--score-readings", "--lang", "ja"]), \
                    self.assertRaises(SystemExit) as caught:
                asr_backends.main()
            self.assert_names_the_install(str(caught.exception), "pykakasi")
            load.assert_not_called()
            with without_language_packages(), patch.object(japanese_text_boundary, "build_alignment_probe") as load, \
                    patch.object(sys, "argv", ["boundary", "--build", str(source), "--out", str(Path(folder, "out.json"))]), \
                    self.assertRaises(RuntimeError) as caught:
                japanese_text_boundary.main()
            self.assert_names_the_install(str(caught.exception), "pykakasi")
            load.assert_not_called()

    def test_a_reading_rescore_without_pykakasi_says_what_to_install(self):
        with tempfile.TemporaryDirectory() as folder, without_language_packages():
            source = Path(folder, "asr.json")
            source.write_text(json.dumps({"results": {"whisper_cpp": {"hypotheses": [
                {"id": "a", "reference": "橋", "hypothesis": "橋", "wer": 0.0}]}}}), encoding="utf-8")
            with self.assertRaises(SystemExit) as caught:
                asr_reading_rescore.rescore([str(source)])
        self.assert_names_the_install(str(caught.exception), "pykakasi")


class OpenJTalkVersionsTest(unittest.TestCase):
    def get_versions(self, installed):
        def version(name):
            if name not in installed:
                raise importlib.metadata.PackageNotFoundError(name)
            return installed[name]
        with patch.object(language_packages.importlib.metadata, "version", side_effect=version):
            return language_packages.get_openjtalk_versions()

    def test_a_result_names_the_package_that_made_it(self):
        self.assertEqual({"pyopenjtalk": "0.4.1"}, self.get_versions({"pyopenjtalk": "0.4.1", "numpy": "2.2.6"}))
        plus = {"pyopenjtalk-plus": "0.4.1.post11", "sudachipy": "0.6.11"}
        self.assertEqual(plus, self.get_versions(plus))

    def test_every_japanese_result_names_its_package(self):
        with tempfile.TemporaryDirectory() as folder:
            def run(module, *arguments):
                out = Path(folder, f"{module.__name__}.json")
                with patch.object(sys, "argv", [module.__name__, *arguments, "--out", str(out)]), \
                        contextlib.redirect_stdout(io.StringIO()):
                    module.main()
                self.assertIn("pyopenjtalk-plus", json.loads(out.read_text(encoding="utf-8"))["openjtalk"])
                return str(out)
            source = Path(folder, "generated.json")
            source.write_text(json.dumps({"rows": [{"id": "a", "text": "橋"}]}), encoding="utf-8")
            expected = run(expected_prosody, "--generated", str(source), "--language", "ja")
            run(expected_prosody_fusion, "--generated", str(source), "--expected", expected)
            with patch.object(aligned_japanese_accent, "Aligner"):
                run(aligned_japanese_accent, "--generated", str(source), "--arms")

    def test_two_packages_in_one_folder_are_refused(self):
        with self.assertRaisesRegex(SystemExit, "(?s)both installed.*uv pip uninstall.*pyopenjtalk pyopenjtalk-plus"):
            self.get_versions({"pyopenjtalk": "0.4.1", "pyopenjtalk-plus": "0.4.1.post11"})


if __name__ == "__main__":
    unittest.main()
