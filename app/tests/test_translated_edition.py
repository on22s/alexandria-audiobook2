"""Unit tests for the translation preview builder; synthetic text only."""
import concurrent.futures
import errno
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import translated_edition
from tests import hypothesis_profile
from tests.test_support import create_test_symlink_or_skip

PAIR = {"from_code": "en", "to_code": "fr", "from_name": "English",
        "to_name": "French", "package_version": "1.0"}


def get_book(root, rows, source_lines=None):
    (root / "state.json").write_text(json.dumps(
        {"active_book_id": "fixture", "book_generation": "one",
         "input_file_path": str(root / "source.txt")}), encoding="utf-8")
    (root / "annotated_script.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "voice_config.json").write_text(
        json.dumps({"ALICE": {"voice": "Aiden"}}), encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps({"tts_language": "english"}), encoding="utf-8")
    (root / "source.txt").write_text(
        "\n".join(source_lines if source_lines is not None
                  else [row["text"] for row in rows]), encoding="utf-8")


def get_bytes(root, names=("annotated_script.json", "source.txt", "state.json",
                           "voice_config.json", "config.json")):
    return {name: (root / name).read_bytes() for name in names}


def get_fake_argos(packages):
    """A fake argostranslate that records any index/download access."""
    calls = []
    package = ModuleType("argostranslate.package")
    package.get_installed_packages = lambda: list(packages)
    package.update_package_index = lambda: calls.append("index")
    package.get_available_packages = lambda: calls.append("index") or []
    package.download = lambda *args: calls.append("download")
    parent = ModuleType("argostranslate")
    parent.package = package
    return parent, package, calls


def get_fake_sbd(cache_dir, *, bundled_model=None, stanza=None, broken=False):
    """A fake argostranslate.sbd that guards MiniSBD's downloading function.

    ``get_model_file`` both records and raises: the preview must prove the
    splitter model is local by reading the file, never by calling the
    function that would download it.
    """
    downloads = []

    def get_model_file(name, progress_callback=None):
        downloads.append(name)
        raise AssertionError("get_model_file (the downloader) must not be called")

    class FakeMiniSbdSentencizer:
        # Mirrors upstream: a package-bundled model path wins, else the
        # language code that MiniSBD maps to <code>.onnx.
        def __init__(self, pkg):
            if broken:
                raise RuntimeError("splitter cannot be resolved")
            self.lang = (str(bundled_model) if bundled_model is not None
                         else pkg.from_code)

    sbd_module = ModuleType("argostranslate.sbd")
    sbd_module.MiniSBDSentencizer = FakeMiniSbdSentencizer
    sbd_module.minisbd_models = SimpleNamespace(
        MODELS={"en": "en.onnx", "fr": "fr.onnx"},
        cache_dir=str(cache_dir),
        get_model_file=get_model_file)
    sbd_module.stanza = stanza
    sbd_module.downloads = downloads
    return sbd_module


class FakePackage:
    def __init__(self, from_code, to_code, package_type="translate", version="9.9",
                 package_path=None, packaged_sbd_path=None):
        self.from_code = from_code
        self.to_code = to_code
        self.from_name = from_code.upper()
        self.to_name = to_code.upper()
        self.package_version = version
        self.type = package_type
        self.package_path = Path(package_path) if package_path else None
        self.packaged_sbd_path = packaged_sbd_path


class InstalledPairsTests(unittest.TestCase):
    def test_unavailable_without_package(self):
        with patch.dict(sys.modules, {"argostranslate": None,
                                      "argostranslate.package": None}):
            result = translated_edition.get_installed_pairs()
        self.assertFalse(result["available"])
        self.assertEqual("unavailable", result["reason"])
        self.assertEqual([], result["pairs"])

    def test_reports_only_direct_translate_packages(self):
        fake, package, calls = get_fake_argos([
            FakePackage("en", "fr"), FakePackage("fr", "en"),
            FakePackage("en", "fr", package_type="sbd"), FakePackage("de", "de")])
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package}):
            result = translated_edition.get_installed_pairs()
        self.assertTrue(result["available"])
        pairs = [(p["from_code"], p["to_code"]) for p in result["pairs"]]
        self.assertEqual([("en", "fr"), ("fr", "en")], pairs)
        self.assertEqual([], calls)

    def test_argos_translator_refuses_without_download(self):
        fake, package, calls = get_fake_argos([FakePackage("en", "fr")])
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package}):
            with self.assertRaisesRegex(ValueError, "not installed"):
                translated_edition.build_argos_translator("en", "de")
        self.assertEqual([], calls)

    def test_argos_translator_runtime_without_translate_is_unavailable(self):
        fake, package, translate_module, settings_module, calls = \
            self._fake_argos_with_device([FakePackage("en", "fr")], "cpu")
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package,
                                      "argostranslate.translate": None,
                                      "argostranslate.settings": settings_module}):
            with self.assertRaisesRegex(ValueError, "runtime is unavailable"):
                translated_edition.build_argos_translator("en", "fr")
        self.assertEqual([], calls)

    def _fake_argos_with_device(self, packages, device, *, chunk_type="ARGOSTRANSLATE",
                                splitter=None, splitter_model=True):
        fake, package, calls = get_fake_argos(packages)
        translate_module = ModuleType("argostranslate.translate")
        translate_module.translate = lambda text, from_code, to_code: "FR: " + text
        fake.translate = translate_module
        settings_module = ModuleType("argostranslate.settings")
        settings_module.device = device
        settings_module.model_provider = SimpleNamespace(name="OPENNMT")
        settings_module.chunk_type = SimpleNamespace(name=chunk_type)
        fake.settings = settings_module
        if splitter is None:
            # Default: a splitter model already on disk, so the preflight
            # proves locality without touching the downloader.
            splitter_dir = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, splitter_dir, True)
            for pkg in packages:
                if splitter_model:
                    (splitter_dir / f"{pkg.from_code}.onnx").write_bytes(b"stub")
            splitter = get_fake_sbd(splitter_dir)
        fake.sbd = splitter
        return fake, package, translate_module, settings_module, calls

    def test_argos_translator_refuses_non_cpu_device(self):
        # Upstream settings.device defaults to "cpu" but a user can set
        # ARGOS_DEVICE_TYPE=cuda, which would run GPU inference outside the
        # GPU lock. The builder must refuse it before any translate call.
        fake, package, translate_module, settings_module, calls = \
            self._fake_argos_with_device([FakePackage("en", "fr")], "cuda")
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package,
                                      "argostranslate.translate": translate_module,
                                      "argostranslate.settings": settings_module}):
            with self.assertRaisesRegex(ValueError, "device is not CPU"):
                translated_edition.build_argos_translator("en", "fr")
        self.assertEqual([], calls)

    def test_argos_translator_refuses_a_cloud_model_provider(self):
        # model_provider other than the local OpenNMT provider sends text to
        # a remote API (LibreTranslate/OpenAI), which the preview must never
        # do: refuse before the translate module is even imported.
        for provider in ("OPENAI", "LIBRETRANSLATE"):
            with self.subTest(provider=provider):
                fake, package, translate_module, settings_module, calls = \
                    self._fake_argos_with_device([FakePackage("en", "fr")], "cpu")
                translate_module.translate = lambda *args: calls.append("translate")
                settings_module.model_provider = SimpleNamespace(name=provider)
                with patch.dict(sys.modules, {"argostranslate": fake,
                                              "argostranslate.package": package,
                                              "argostranslate.translate": translate_module,
                                              "argostranslate.settings": settings_module}):
                    with self.assertRaisesRegex(ValueError, "cloud translation is refused"):
                        translated_edition.build_argos_translator("en", "fr")
                self.assertEqual([], calls)

    def test_argos_translator_refuses_a_missing_model_provider(self):
        # Fail closed: without a proven local OpenNMT provider the builder
        # must not hand text to the translate module, exactly as an unknown
        # device is refused.
        fake, package, translate_module, settings_module, calls = \
            self._fake_argos_with_device([FakePackage("en", "fr")], "cpu")
        translate_module.translate = lambda *args: calls.append("translate")
        del settings_module.model_provider
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package,
                                      "argostranslate.translate": translate_module,
                                      "argostranslate.settings": settings_module}):
            with self.assertRaisesRegex(ValueError, "cloud translation is refused"):
                translated_edition.build_argos_translator("en", "fr")
        self.assertEqual([], calls)

    def test_argos_translator_refuses_a_spacy_sentence_splitter(self):
        # Upstream sbd.py calls cache_spacy() at import time when the chunk
        # type is SPACY, and that downloads the spaCy model. The check runs
        # after reading settings and before the translate module (which
        # imports sbd) is touched, so nothing is fetched to build it.
        fake, package, translate_module, settings_module, calls = \
            self._fake_argos_with_device([FakePackage("en", "fr")], "cpu")
        translate_module.translate = lambda *args: calls.append("translate")
        settings_module.chunk_type = SimpleNamespace(name="SPACY")
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package,
                                      "argostranslate.translate": translate_module,
                                      "argostranslate.settings": settings_module}):
            with self.assertRaisesRegex(ValueError, "sentence splitter is spaCy"):
                translated_edition.build_argos_translator("en", "fr")
        self.assertEqual([], calls)

    def test_argos_translator_refuses_a_missing_splitter_model_without_downloading(self):
        # MiniSBD's SBDetect calls minisbd.models.get_model_file, which
        # downloads <lang>.onnx on first use. A pair whose splitter model is
        # not already on disk must be refused, and the file must be checked
        # without calling the function that downloads.
        fake, package, translate_module, settings_module, calls = \
            self._fake_argos_with_device(
                [FakePackage("en", "fr")], "cpu", splitter_model=False)
        translate_module.translate = lambda *args: calls.append("translate")
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package,
                                      "argostranslate.translate": translate_module,
                                      "argostranslate.settings": settings_module}):
            with self.assertRaisesRegex(
                    ValueError, r"sentence-splitter model is not installed locally"):
                translated_edition.build_argos_translator("en", "fr")
            with self.assertRaises(ValueError) as refusal:
                translated_edition.require_local_sentence_splitter(
                    "en", "fr", SimpleNamespace(name="ARGOSTRANSLATE"))
            # The refusal names the missing file and promises no download.
            self.assertIn("en.onnx", str(refusal.exception))
            self.assertIn("nothing was downloaded", str(refusal.exception))
        self.assertEqual([], calls)
        self.assertEqual([], fake.sbd.downloads)

    def test_argos_translator_uses_a_splitter_model_already_on_disk(self):
        fake, package, translate_module, settings_module, calls = \
            self._fake_argos_with_device([FakePackage("en", "fr")], "cpu")
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package,
                                      "argostranslate.translate": translate_module,
                                      "argostranslate.settings": settings_module}):
            translate = translated_edition.build_argos_translator("en", "fr")
        self.assertEqual("FR: Synthetic line.", translate("Synthetic line."))
        self.assertEqual([], fake.sbd.downloads)

    def test_argos_translator_accepts_a_package_bundled_splitter_model(self):
        # Upstream uses a model shipped inside the package
        # (<package>/minisbd/*.onnx) instead of the cache; that path is a
        # local file, so no download is needed and the pair must work.
        bundled_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, bundled_dir, True)
        bundled = bundled_dir / "en.onnx"
        bundled.write_bytes(b"stub")
        empty_cache = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, empty_cache, True)
        splitter = get_fake_sbd(empty_cache, bundled_model=bundled)
        fake, package, translate_module, settings_module, calls = \
            self._fake_argos_with_device(
                [FakePackage("en", "fr", packaged_sbd_path="minisbd")], "cpu",
                splitter=splitter)
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package,
                                      "argostranslate.translate": translate_module,
                                      "argostranslate.settings": settings_module}):
            translate = translated_edition.build_argos_translator("en", "fr")
        self.assertEqual("FR: Synthetic line.", translate("Synthetic line."))
        self.assertEqual([], splitter.downloads)

    def test_argos_translator_refuses_a_stanza_sentence_splitter(self):
        # StanzaSentencizer builds a stanza.Pipeline whose resources are
        # fetched when they are not already in the package directory. That
        # cannot be proven local here, so both routes to Stanza are refused.
        cases = (("STANZA", None), ("ARGOSTRANSLATE", "stanza"))
        for chunk_type, packaged in cases:
            with self.subTest(chunk_type=chunk_type, packaged=packaged):
                cache = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, cache, True)
                splitter = get_fake_sbd(cache, stanza=SimpleNamespace())
                fake, package, translate_module, settings_module, calls = \
                    self._fake_argos_with_device(
                        [FakePackage("en", "fr", packaged_sbd_path=packaged)], "cpu",
                        chunk_type=chunk_type, splitter=splitter)
                translate_module.translate = lambda *args: calls.append("translate")
                with patch.dict(sys.modules, {"argostranslate": fake,
                                              "argostranslate.package": package,
                                              "argostranslate.translate": translate_module,
                                              "argostranslate.settings": settings_module}):
                    with self.assertRaisesRegex(ValueError, "Stanza"):
                        translated_edition.build_argos_translator("en", "fr")
                self.assertEqual([], calls)
                self.assertEqual([], splitter.downloads)

    def test_argos_translator_fails_closed_on_an_unknown_splitter(self):
        # An unknown or unset chunk type has no proven local splitter: fail
        # closed rather than hand text to an upstream path we cannot check.
        for name in ("NONE", None):
            with self.subTest(chunk_type=name):
                fake, package, translate_module, settings_module, calls = \
                    self._fake_argos_with_device([FakePackage("en", "fr")], "cpu")
                settings_module.chunk_type = SimpleNamespace(name=name)
                translate_module.translate = lambda *args: calls.append("translate")
                with patch.dict(sys.modules, {"argostranslate": fake,
                                              "argostranslate.package": package,
                                              "argostranslate.translate": translate_module,
                                              "argostranslate.settings": settings_module}):
                    with self.assertRaisesRegex(ValueError, "not supported by this preview"):
                        translated_edition.build_argos_translator("en", "fr")
                self.assertEqual([], calls)

    def test_argos_translator_fails_closed_when_the_splitter_cannot_be_resolved(self):
        cache = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, cache, True)
        splitter = get_fake_sbd(cache, broken=True)
        fake, package, translate_module, settings_module, calls = \
            self._fake_argos_with_device(
                [FakePackage("en", "fr")], "cpu", splitter=splitter)
        translate_module.translate = lambda *args: calls.append("translate")
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package,
                                      "argostranslate.translate": translate_module,
                                      "argostranslate.settings": settings_module}):
            with self.assertRaisesRegex(ValueError, "Cannot confirm"):
                translated_edition.build_argos_translator("en", "fr")
        self.assertEqual([], calls)
        self.assertEqual([], splitter.downloads)

    def test_argos_translator_runs_on_cpu_device(self):
        fake, package, translate_module, settings_module, calls = \
            self._fake_argos_with_device([FakePackage("en", "fr")], "cpu")
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package,
                                      "argostranslate.translate": translate_module,
                                      "argostranslate.settings": settings_module}):
            translate = translated_edition.build_argos_translator("en", "fr")
        self.assertEqual("FR: Synthetic line.", translate("Synthetic line."))

    def test_argos_translator_fails_closed_when_the_device_is_ambiguous(self):
        # Absent, differently cased, or "auto" must refuse: anything that is
        # not exactly "cpu" could let CTranslate2 pick a GPU, and it must be
        # refused before any translation is attempted.
        for device in (None, "CPU", "auto", "cuda:0", 0):
            with self.subTest(device=device):
                fake, package, translate_module, settings_module, calls = \
                    self._fake_argos_with_device([FakePackage("en", "fr")], "cpu")
                translate_module.translate = lambda *args: calls.append("translate")
                if device is None:
                    del settings_module.device
                else:
                    settings_module.device = device
                with patch.dict(sys.modules, {"argostranslate": fake,
                                              "argostranslate.package": package,
                                              "argostranslate.translate": translate_module,
                                              "argostranslate.settings": settings_module}):
                    with self.assertRaisesRegex(ValueError, "device is not CPU"):
                        translated_edition.build_argos_translator("en", "fr")
                self.assertEqual([], calls)

    def test_argos_translator_refuses_when_settings_cannot_be_imported(self):
        fake, package, translate_module, settings_module, calls = \
            self._fake_argos_with_device([FakePackage("en", "fr")], "cpu")
        with patch.dict(sys.modules, {"argostranslate": fake,
                                      "argostranslate.package": package,
                                      "argostranslate.translate": translate_module,
                                      "argostranslate.settings": None}):
            with self.assertRaisesRegex(ValueError, "runtime is unavailable"):
                translated_edition.build_argos_translator("en", "fr")
        self.assertEqual([], calls)


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def build(self, rows, translate_fn, **kwargs):
        get_book(self.root, rows)
        return translated_edition.build_proposal(
            str(self.root), source_language="en", target_language="fr",
            translate_fn=translate_fn, installed_pairs=[PAIR], **kwargs)

    def test_complete_proposal_saved_and_bytes_unchanged(self):
        rows = [{"speaker": "ALICE", "text": "The small town woke slowly."},
                {"speaker": "BOB", "text": "The baker opened the wooden door."}]
        get_book(self.root, rows)
        before = get_bytes(self.root)
        proposal = translated_edition.build_proposal(
            str(self.root), source_language="en", target_language="fr",
            translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR],
            runtime_version="2.5.0")
        self.assertEqual("complete", proposal["status"])
        self.assertEqual("proposal, not approved", proposal["label"])
        self.assertEqual("en", proposal["source_language"])
        self.assertEqual("fr", proposal["target_language"])
        self.assertEqual(64, len(proposal["source_script_sha256"]))
        self.assertEqual(2, proposal["excerpt"]["row_count"])
        self.assertEqual(["ALICE", "BOB"], [r["speaker"] for r in proposal["rows"]])
        saved = (self.root / "translation_proposals" / (proposal["proposal_id"] + ".json"))
        self.assertTrue(saved.is_file())
        saved_proposal = json.loads(saved.read_text())
        self.assertEqual(proposal["proposal_id"], saved_proposal["proposal_id"])
        # Provenance is in the saved artifact, not only in the HTTP response.
        self.assertEqual("1.0", saved_proposal["package_version"])
        self.assertEqual("2.5.0", saved_proposal["runtime_version"])
        self.assertEqual(before, get_bytes(self.root))

    def test_unsupported_pair_refused(self):
        get_book(self.root, [{"speaker": "ALICE", "text": "Synthetic line."}])
        with self.assertRaisesRegex(ValueError, "not installed"):
            translated_edition.build_proposal(
                str(self.root), source_language="en", target_language="de",
                translate_fn=lambda text: text, installed_pairs=[PAIR])

    def test_argos_translator_unavailable_refused(self):
        get_book(self.root, [{"speaker": "ALICE", "text": "Synthetic line."}])
        with patch.dict(sys.modules, {"argostranslate": None,
                                      "argostranslate.package": None}):
            with self.assertRaisesRegex(ValueError, "unavailable"):
                translated_edition.build_argos_translator("en", "fr")

    def test_partial_failure_is_never_complete(self):
        rows = [{"speaker": "ALICE", "text": "Synthetic line one."},
                {"speaker": "BOB", "text": "Synthetic line two."},
                {"speaker": "ALICE", "text": "Synthetic line three."}]
        calls = []

        def flaky(text):
            calls.append(text)
            if "two" in text:
                raise RuntimeError("synthetic translator failure")
            return "FR: " + text

        proposal = self.build(rows, flaky)
        self.assertEqual("partial", proposal["status"])
        self.assertEqual("failed", proposal["rows"][1]["status"])
        self.assertIn("synthetic translator failure", proposal["rows"][1]["error"])
        self.assertEqual("translated", proposal["rows"][0]["status"])
        self.assertEqual("translated", proposal["rows"][2]["status"])

    def test_cancellation_marks_remaining_rows(self):
        rows = [{"speaker": "ALICE", "text": f"Synthetic line {index}."} for index in range(5)]
        seen = []

        def cancel_after_two():
            seen.append(1)
            return len(seen) > 2

        proposal = self.build(rows, lambda text: "FR: " + text,
                              cancel_check=cancel_after_two)
        self.assertEqual("cancelled", proposal["status"])
        self.assertEqual(["translated", "translated", "cancelled", "cancelled", "cancelled"],
                         [row["status"] for row in proposal["rows"]])

    def test_control_tags_and_markup_unsupported(self):
        rows = [{"speaker": "ALICE", "text": "The door creaked [pause] softly."},
                {"speaker": "BOB", "text": "A <b>light</b> flickered."},
                {"speaker": "ALICE", "text": "The window stayed shut."}]
        called = []
        proposal = self.build(rows, lambda text: called.append(text) or "FR: " + text)
        self.assertEqual("partial", proposal["status"])
        self.assertEqual("unsupported", proposal["rows"][0]["status"])
        self.assertEqual("unsupported", proposal["rows"][1]["status"])
        self.assertEqual(rows[0]["text"], proposal["rows"][0]["translated_text"])
        self.assertEqual(rows[1]["text"], proposal["rows"][1]["translated_text"])
        self.assertEqual(["The window stayed shut."], called)

    def test_empty_source_row_skipped(self):
        rows = [{"speaker": "ALICE", "text": "Synthetic line."},
                {"speaker": "BOB", "text": "   "}]
        called = []
        proposal = self.build(rows, lambda text: called.append(text) or "FR: " + text)
        self.assertEqual("partial", proposal["status"])
        self.assertEqual("skipped", proposal["rows"][1]["status"])
        self.assertEqual(["Synthetic line."], called)

    def test_known_bad_translations_are_flagged(self):
        rows = [{"speaker": "ALICE", "text": "The train arrived at 42 minutes."},
                {"speaker": "BOB", "text": "The bridge lights were bright."},
                {"speaker": "ALICE", "text": "The garden gate was locked."}]

        def known_bad(text):
            if "42" in text:
                return "Le train est arrive."
            if "bridge" in text:
                return ""
            return text

        proposal = self.build(rows, known_bad)
        self.assertEqual("partial", proposal["status"])
        self.assertEqual(["number_changed"], proposal["rows"][0]["flags"])
        self.assertEqual(["empty_translation"], proposal["rows"][1]["flags"])
        self.assertEqual(["copied_source"], proposal["rows"][2]["flags"])
        self.assertTrue(all(row["status"] == "translated" for row in proposal["rows"]))

    def test_number_punctuation_is_not_a_number_change(self):
        # "He had 5." must not flag number_changed against "Er hatte 5":
        # the old pattern swallowed the sentence period into the number.
        rows = [{"speaker": "ALICE", "text": "He had 5."},
                {"speaker": "BOB", "text": "Er hatte 5"}]
        mapping = {"He had 5.": "Er hatte 5", "Er hatte 5": "He had 5."}
        proposal = self.build(rows, lambda text: mapping[text])
        self.assertEqual("complete", proposal["status"])
        self.assertEqual([], proposal["rows"][0]["flags"])
        self.assertEqual([], proposal["rows"][1]["flags"])

    def test_changed_number_still_flagged_with_punctuation(self):
        rows = [{"speaker": "ALICE", "text": "He had 5."},
                {"speaker": "BOB", "text": "The fare was 1,000 coins."}]
        mapping = {"He had 5.": "Er hatte 6.", "The fare was 1,000 coins.": "Die Fahrt kostete 1,000 Muenzen."}
        proposal = self.build(rows, lambda text: mapping[text])
        self.assertEqual("partial", proposal["status"])
        self.assertEqual(["number_changed"], proposal["rows"][0]["flags"])
        self.assertEqual([], proposal["rows"][1]["flags"])

    def test_stale_source_detected(self):
        rows = [{"speaker": "ALICE", "text": "Synthetic line."}]
        proposal = self.build(rows, lambda text: "FR: " + text)
        self.assertFalse(translated_edition.is_proposal_stale(str(self.root), proposal))
        (self.root / "annotated_script.json").write_text(
            json.dumps([{"speaker": "ALICE", "text": "Synthetic line changed."}]),
            encoding="utf-8")
        self.assertTrue(translated_edition.is_proposal_stale(str(self.root), proposal))

    def test_excerpt_bound(self):
        rows = [{"speaker": "ALICE", "text": f"Synthetic line {index}."} for index in range(40)]
        proposal = self.build(rows, lambda text: "FR: " + text)
        self.assertEqual(25, proposal["excerpt"]["row_count"])
        self.assertEqual(40, proposal["excerpt"]["total_rows"])
        self.assertEqual(25, len(proposal["rows"]))
        self.assertEqual(25, proposal["row_limit"])
        # A translated prefix of a longer Script is not a complete edition.
        self.assertEqual("excerpt_complete", proposal["status"])

    def test_missing_script_fails_loud(self):
        (self.root / "state.json").write_text(json.dumps(
            {"active_book_id": "fixture"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            translated_edition.build_proposal(
                str(self.root), source_language="en", target_language="fr",
                translate_fn=lambda text: text, installed_pairs=[PAIR])

    def test_script_changed_mid_build_is_not_saved(self):
        rows = [{"speaker": "ALICE", "text": "Synthetic line one."},
                {"speaker": "BOB", "text": "Synthetic line two."}]
        get_book(self.root, rows)

        def mutate(text):
            if text == "Synthetic line two.":
                (self.root / "annotated_script.json").write_text(
                    json.dumps([{"speaker": "ALICE", "text": "Changed synthetic line."}]),
                    encoding="utf-8")
            return "FR: " + text

        with self.assertRaisesRegex(ValueError, "changed"):
            translated_edition.build_proposal(
                str(self.root), source_language="en", target_language="fr",
                translate_fn=mutate, installed_pairs=[PAIR])
        self.assertFalse((self.root / "translation_proposals").exists())

    def test_book_switch_mid_build_is_not_saved(self):
        rows = [{"speaker": "ALICE", "text": "Synthetic line one."},
                {"speaker": "BOB", "text": "Synthetic line two."}]
        get_book(self.root, rows)

        def switch_book(text):
            # Same script bytes, different book identity: the SHA check alone
            # cannot see this, the book operation token must.
            (self.root / "state.json").write_text(json.dumps(
                {"active_book_id": "other", "book_generation": "two",
                 "input_file_path": str(self.root / "source.txt")}), encoding="utf-8")
            return "FR: " + text

        with self.assertRaisesRegex(ValueError, "changed"):
            translated_edition.build_proposal(
                str(self.root), source_language="en", target_language="fr",
                translate_fn=switch_book, installed_pairs=[PAIR])
        self.assertFalse((self.root / "translation_proposals").exists())

    def test_non_text_row_is_refused_without_saving(self):
        rows = [{"speaker": "ALICE", "text": "Synthetic line."},
                {"speaker": "BOB", "text": None}]
        get_book(self.root, rows, source_lines=["Synthetic line.", "placeholder"])
        with self.assertRaisesRegex(ValueError, "need inspection"):
            translated_edition.build_proposal(
                str(self.root), source_language="en", target_language="fr",
                translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR])
        self.assertFalse((self.root / "translation_proposals").exists())

    def test_non_text_row_beyond_the_excerpt_is_still_refused(self):
        # The whole-Script refusal is deliberate (see _get_script_rows): a
        # bad row outside the 25-row excerpt still means a corrupt Script.
        rows = [{"speaker": "ALICE", "text": f"Synthetic line {index}."}
                for index in range(26)]
        rows.append({"speaker": "BOB", "text": None})
        get_book(self.root, rows,
                 source_lines=[row["text"] or "placeholder" for row in rows])
        with self.assertRaisesRegex(ValueError, "need inspection"):
            translated_edition.build_proposal(
                str(self.root), source_language="en", target_language="fr",
                translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR])
        self.assertFalse((self.root / "translation_proposals").exists())

    def test_latest_proposal_returns_most_recent_for_current_book(self):
        first = self.build([{"speaker": "ALICE", "text": "Synthetic line one."}],
                           lambda text: "FR: " + text)
        second = self.build([{"speaker": "ALICE", "text": "Synthetic line two."}],
                            lambda text: "FR: " + text)
        result = translated_edition.get_latest_proposal(str(self.root))
        self.assertEqual([], result["malformed_proposals"])
        self.assertEqual(second["proposal_id"], result["proposal"]["proposal_id"])
        self.assertNotEqual(first["proposal_id"], result["proposal"]["proposal_id"])

    def test_latest_proposal_empty_when_none_saved(self):
        get_book(self.root, [{"speaker": "ALICE", "text": "Synthetic line."}])
        result = translated_edition.get_latest_proposal(str(self.root))
        self.assertIsNone(result["proposal"])
        self.assertEqual([], result["malformed_proposals"])

    def test_latest_proposal_never_returns_another_books_proposal(self):
        proposal = self.build([{"speaker": "ALICE", "text": "Synthetic line."}],
                              lambda text: "FR: " + text)
        (self.root / "state.json").write_text(json.dumps(
            {"active_book_id": "other", "book_generation": "two",
             "input_file_path": str(self.root / "source.txt")}), encoding="utf-8")
        result = translated_edition.get_latest_proposal(str(self.root))
        self.assertIsNone(result["proposal"])
        self.assertEqual([], result["malformed_proposals"])
        # The file is still on disk, refused like get_proposal refuses it.
        self.assertTrue((self.root / "translation_proposals"
                         / (proposal["proposal_id"] + ".json")).is_file())

    def test_latest_proposal_reports_malformed_without_hiding_a_good_one(self):
        good = self.build([{"speaker": "ALICE", "text": "Synthetic line."}],
                          lambda text: "FR: " + text)
        proposals_dir = self.root / "translation_proposals"
        (proposals_dir / ("f" * 32 + ".json")).write_text("not json", encoding="utf-8")
        (proposals_dir / ("e" * 32 + ".json")).write_text(
            json.dumps({"kind": "something_else"}), encoding="utf-8")
        # A .json file whose name is not a proposal id is named; a directory
        # that merely looks like one is not a file and is ignored.
        (proposals_dir / "notes.json").write_text("{}", encoding="utf-8")
        (proposals_dir / ("a" * 32 + ".json")).mkdir()
        result = translated_edition.get_latest_proposal(str(self.root))
        self.assertEqual(good["proposal_id"], result["proposal"]["proposal_id"])
        self.assertEqual(sorted(["f" * 32 + ".json", "e" * 32 + ".json",
                                 "notes.json"]),
                         sorted(result["malformed_proposals"]))

    def test_damaged_but_valid_json_proposal_is_reported_not_returned(self):
        # A hand-damaged file can still parse as JSON, carry the right kind,
        # id and book, and be the newest. Every field the panel dereferences
        # must be checked, or the view raises while rendering and the panel
        # goes blank (review pane empty, raw TypeError in feedback).
        good = self.build([{"speaker": "ALICE", "text": "Synthetic line."}],
                          lambda text: "FR: " + text)
        proposals_dir = self.root / "translation_proposals"
        damaged_id = "c" * 32

        def damaged(mutate):
            payload = dict(good, proposal_id=damaged_id,
                           created_at="2099-01-01T00:00:00+00:00")
            payload["rows"] = [dict(row) for row in good["rows"]]
            mutate(payload)
            (proposals_dir / f"{damaged_id}.json").write_text(
                json.dumps(payload), encoding="utf-8")

        cases = {
            "missing excerpt": lambda payload: payload.pop("excerpt"),
            "counts without values": lambda payload: payload.update(counts={}),
            "missing sha": lambda payload: payload.pop("source_script_sha256"),
            "row without flags": lambda payload: payload["rows"][0].pop("flags"),
            "row with non-text source": lambda payload: payload["rows"][0].update(
                source_text=None),
        }
        for label, mutate in cases.items():
            with self.subTest(label):
                damaged(mutate)
                result = translated_edition.get_latest_proposal(str(self.root))
                self.assertEqual(good["proposal_id"], result["proposal"]["proposal_id"])
                self.assertEqual([f"{damaged_id}.json"], result["malformed_proposals"])
                with self.assertRaisesRegex(ValueError, "needs inspection"):
                    translated_edition.get_proposal(str(self.root), damaged_id)

    def test_latest_proposal_orders_by_created_at_then_mtime_without_crashing(self):
        # Non-string created_at must not crash the sort; it sorts oldest.
        good = self.build([{"speaker": "ALICE", "text": "Synthetic line."}],
                          lambda text: "FR: " + text)
        proposals_dir = self.root / "translation_proposals"
        ids = {"first": "1" * 32, "second": "2" * 32, "undated": "3" * 32}
        for name, proposal_id in ids.items():
            payload = dict(good, proposal_id=proposal_id,
                           created_at="2030-01-01T00:00:00+00:00")
            if name == "undated":
                payload["created_at"] = 12345
            path = proposals_dir / f"{proposal_id}.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            # Same created_at: the later file mtime must win the tie.
            stamp = 1_800_000_000 + (10 if name == "second" else 0)
            os.utime(path, (stamp, stamp))
        result = translated_edition.get_latest_proposal(str(self.root))
        self.assertEqual(ids["second"], result["proposal"]["proposal_id"])
        self.assertEqual([], result["malformed_proposals"])

    def test_latest_proposal_survives_a_candidate_vanishing_mid_scan(self):
        # A file removed between listing and reading must never turn the whole
        # lookup (with a good proposal beside it) into a refusal.
        good = self.build([{"speaker": "ALICE", "text": "Synthetic line."}],
                          lambda text: "FR: " + text)
        proposals_dir = self.root / "translation_proposals"
        ghost_id = "d" * 32
        ghost = dict(good, proposal_id=ghost_id,
                     created_at="2000-01-01T00:00:00+00:00")
        ghost_path = proposals_dir / f"{ghost_id}.json"
        ghost_path.write_text(json.dumps(ghost), encoding="utf-8")
        real_loads = json.loads

        def loads_that_loses_the_file(raw, *args, **kwargs):
            value = real_loads(raw, *args, **kwargs)
            if isinstance(value, dict) and value.get("proposal_id") == ghost_id:
                ghost_path.unlink()
            return value

        with patch.object(translated_edition.json, "loads", loads_that_loses_the_file):
            result = translated_edition.get_latest_proposal(str(self.root))
        self.assertEqual(good["proposal_id"], result["proposal"]["proposal_id"])
        self.assertEqual([], result["malformed_proposals"])

    def test_number_separator_and_digit_script_change_is_flagged(self):
        # Documented policy: numbers are compared as written, so a locale
        # separator swap and a digit-script swap are review flags, not noise
        # to be normalised away. Pins the decision in _check_translated_row.
        rows = [{"speaker": "ALICE", "text": "The fare was 1,000 coins."},
                {"speaker": "BOB", "text": "Room 3 was quiet."}]
        mapping = {"The fare was 1,000 coins.": "Die Fahrt kostete 1.000 Muenzen.",
                   "Room 3 was quiet.": "Raum ٣ war still."}
        proposal = self.build(rows, lambda text: mapping[text])
        self.assertEqual(["number_changed"], proposal["rows"][0]["flags"])
        self.assertEqual(["number_changed"], proposal["rows"][1]["flags"])
        self.assertEqual("partial", proposal["status"])

    def test_get_proposal_rejects_bad_or_traversing_ids(self):
        proposal = self.build([{"speaker": "ALICE", "text": "Synthetic line."}],
                              lambda text: "FR: " + text)
        for bad in ("../../state", "../" + proposal["proposal_id"], "A" * 32,
                    "g" * 32, proposal["proposal_id"][:-1], ""):
            with self.assertRaisesRegex(ValueError, "Invalid proposal id"):
                translated_edition.get_proposal(str(self.root), bad)
        self.assertEqual(proposal["proposal_id"], translated_edition.get_proposal(
            str(self.root), proposal["proposal_id"])["proposal_id"])

    def test_proposal_from_another_book_is_refused(self):
        proposal = self.build([{"speaker": "ALICE", "text": "Synthetic line."}],
                              lambda text: "FR: " + text)
        (self.root / "state.json").write_text(json.dumps(
            {"active_book_id": "other", "book_generation": "two",
             "input_file_path": str(self.root / "source.txt")}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different book"):
            translated_edition.get_proposal(str(self.root), proposal["proposal_id"])

    def test_proposal_with_no_book_id_is_never_the_current_book(self):
        # None must never compare equal to a real book id.
        proposal = self.build([{"speaker": "ALICE", "text": "Synthetic line."}],
                              lambda text: "FR: " + text)
        saved = self.root / "translation_proposals" / (proposal["proposal_id"] + ".json")
        payload = json.loads(saved.read_text())
        payload["book_id"] = None
        saved.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different book"):
            translated_edition.get_proposal(str(self.root), proposal["proposal_id"])

    def test_busy_book_during_stale_recheck_is_a_refusal_not_stale(self):
        proposal = self.build([{"speaker": "ALICE", "text": "Synthetic line."}],
                              lambda text: "FR: " + text)
        with patch.object(translated_edition, "ensure_book_state",
                          side_effect=TimeoutError("fixture lock busy")):
            with self.assertRaisesRegex(ValueError, "busy"):
                translated_edition.is_proposal_stale(str(self.root), proposal)

    def test_busy_book_is_reported_as_a_refusal(self):
        get_book(self.root, [{"speaker": "ALICE", "text": "Synthetic line."}])
        with patch.object(translated_edition, "ensure_book_state",
                          side_effect=TimeoutError("fixture lock busy")):
            with self.assertRaisesRegex(ValueError, "busy"):
                translated_edition.build_proposal(
                    str(self.root), source_language="en", target_language="fr",
                    translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR])
        self.assertFalse((self.root / "translation_proposals").exists())

    def test_script_deleted_mid_build_is_a_refusal_not_a_crash(self):
        rows = [{"speaker": "ALICE", "text": "Synthetic line one."},
                {"speaker": "BOB", "text": "Synthetic line two."}]
        get_book(self.root, rows)

        def delete_script(text):
            (self.root / "annotated_script.json").unlink()
            return "FR: " + text

        with self.assertRaisesRegex(ValueError, "changed during preview"):
            translated_edition.build_proposal(
                str(self.root), source_language="en", target_language="fr",
                translate_fn=delete_script, installed_pairs=[PAIR])
        self.assertFalse((self.root / "translation_proposals").exists())

    def test_late_cancel_is_saved_as_cancelled_never_complete(self):
        cancelled = []

        def translate_last_row_then_cancel(text):
            if "two" in text:
                cancelled.append(True)
            return "FR: " + text

        proposal = self.build(
            [{"speaker": "ALICE", "text": "Synthetic line one."},
             {"speaker": "BOB", "text": "Synthetic line two."}],
            translate_last_row_then_cancel,
            cancel_check=lambda: bool(cancelled))
        # Every row translated, but the cancel arrived before publication:
        # the saved status must be cancelled, not complete.
        self.assertEqual("cancelled", proposal["status"])
        self.assertEqual(2, proposal["counts"]["translated"])
        saved = (self.root / "translation_proposals"
                 / (proposal["proposal_id"] + ".json"))
        self.assertEqual("cancelled", json.loads(saved.read_text())["status"])

    def test_every_row_status_the_builder_writes_is_accepted_on_read(self):
        # _ROW_STATUSES was tightened to exactly the five statuses
        # build_proposal writes; a real proposal using all of them must still
        # read back (only a hand-edited "flagged" row is refused).
        rows = [{"speaker": "ALICE", "text": "Translated row."},
                {"speaker": "BOB", "text": "[pause] carried control row."},
                {"speaker": "CAROL", "text": "   "},
                {"speaker": "DAVE", "text": "Translator fails here."},
                {"speaker": "EVE", "text": "Cancelled row."}]

        def translate(text):
            if text == "Translator fails here.":
                raise RuntimeError("synthetic failure")
            return "FR: " + text

        checks = []
        def cancel_before_the_last_row():
            checks.append(True)
            return len(checks) == 5

        proposal = self.build(rows, translate,
                              cancel_check=cancel_before_the_last_row)
        self.assertEqual(
            ["translated", "unsupported", "skipped", "failed", "cancelled"],
            [row["status"] for row in proposal["rows"]])
        read_back = translated_edition.get_proposal(
            str(self.root), proposal["proposal_id"])
        self.assertEqual(proposal["rows"], read_back["rows"])

    def test_saved_proposal_with_flagged_row_status_is_refused(self):
        # "flagged" is a count key, never a row status the builder writes:
        # a file carrying it must be refused, not rendered as a real row.
        proposal = self.build([{"speaker": "ALICE", "text": "Synthetic line."}],
                              lambda text: "FR: " + text)
        saved = self.root / "translation_proposals" / (proposal["proposal_id"] + ".json")
        payload = json.loads(saved.read_text())
        payload["rows"][0]["status"] = "flagged"
        saved.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "needs inspection"):
            translated_edition.get_proposal(str(self.root), proposal["proposal_id"])
        self.assertIsNotNone(translated_edition._saved_proposal_problem(payload))

    def test_snapshot_without_script_never_reads_it(self):
        # The saved-book load only needs the previous book_id: with no
        # Script on disk at all, an identity-only snapshot must still
        # answer (no read, no hash), while the full snapshot refuses.
        from book_state_transaction import get_book_snapshot
        get_book(self.root, [{"speaker": "ALICE", "text": "Synthetic line."}])
        (self.root / "annotated_script.json").unlink()
        snapshot = get_book_snapshot(str(self.root), allow_missing_script=False,
                                     include_voices=False, include_script=False)
        self.assertEqual("fixture", snapshot["book_id"])
        self.assertIsNone(snapshot["script_bytes"])
        with self.assertRaises(FileNotFoundError):
            get_book_snapshot(str(self.root), allow_missing_script=False,
                              include_voices=False)

    def test_translation_proposals_folder_is_gitignored(self):
        # Book text must never be committed by accident (Rule 27): the
        # proposals folder holding saved translations has to be ignored.
        gitignore = Path(translated_edition.__file__).resolve().parents[1] / ".gitignore"
        lines = {line.strip() for line in gitignore.read_text(encoding="utf-8").splitlines()}
        self.assertIn("translation_proposals/", lines)


class TranslatedEditionSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def build(self, rows=None, **kwargs):
        rows = rows or [{"speaker": "ALICE", "text": "Synthetic line."}]
        get_book(self.root, rows)
        return translated_edition.build_proposal(
            str(self.root), source_language="en", target_language="fr",
            translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR], **kwargs)

    def _proposal_payload(self, proposal_id, *, book_id="fixture", extra=None):
        payload = {
            "kind": translated_edition.PROPOSAL_KIND,
            "label": translated_edition.PROPOSAL_LABEL,
            "proposal_id": proposal_id,
            "status": "complete",
            "source_language": "en",
            "target_language": "fr",
            "source_script_sha256": "0" * 64,
            "book_id": book_id,
            "row_limit": 25,
            "excerpt": {"start": 0, "row_count": 1, "total_rows": 1},
            "package_version": "1.0",
            "runtime_version": None,
            "created_at": "2099-01-01T00:00:00+00:00",
            "counts": {
                "translated": 1, "unsupported": 0, "failed": 0,
                "skipped": 0, "cancelled": 0, "flagged": 0,
            },
            "rows": [{
                "index": 0, "speaker": "ALICE",
                "source_text": "Synthetic line.", "translated_text": "FR: Synthetic line.",
                "status": "translated", "flags": [], "error": None,
            }],
        }
        if extra is not None:
            payload["extra"] = extra
        return payload

    def test_deep_json_rejected_cleanly_in_script_and_proposals(self):
        # Depth-1500 JSON must raise ValueError (never RecursionError) on both
        # Python 3.10 and Python 3.14, both at root and nested inside an object.
        deep_arr = "[" * 1500 + "]" * 1500
        deep_row_script = ('[{"speaker": "ALICE", "text": "ok", "extra": '
                           + deep_arr + "}]")
        for raw in (deep_arr, deep_row_script):
            with self.subTest(kind="script", prefix=raw[:16]):
                with self.assertRaisesRegex(ValueError, "not valid JSON"):
                    translated_edition._get_script_rows(raw.encode("utf-8"))

        good = self.build()
        proposals_dir = self.root / translated_edition.PROPOSALS_DIR
        deep_root_id = "1" * 32
        (proposals_dir / f"{deep_root_id}.json").write_text(
            '{"a":' * 1500 + "1" + "}" * 1500, encoding="utf-8")

        deep_extra_id = "2" * 32
        base_json = json.dumps(self._proposal_payload(deep_extra_id))
        deep_extra_json = base_json[:-1] + ',"extra":' + deep_arr + "}"
        (proposals_dir / f"{deep_extra_id}.json").write_text(
            deep_extra_json, encoding="utf-8")

        for pid in (deep_root_id, deep_extra_id):
            with self.subTest(kind="get_proposal", pid=pid):
                with self.assertRaisesRegex(ValueError, "cannot be read"):
                    translated_edition.get_proposal(str(self.root), pid)

        result = translated_edition.get_latest_proposal(str(self.root))
        self.assertEqual(good["proposal_id"], result["proposal"]["proposal_id"])
        self.assertEqual(
            sorted([f"{deep_root_id}.json", f"{deep_extra_id}.json"]),
            sorted(result["malformed_proposals"]),
        )

    def test_nonfinite_json_rejected_in_script_and_proposals(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e400"):
            script_raw = f'[{{"text": "Synthetic line.", "score": {token}}}]'.encode("utf-8")
            with self.subTest(scope="script", token=token):
                with self.assertRaisesRegex(ValueError, "not valid JSON"):
                    translated_edition._get_script_rows(script_raw)

        good = self.build()
        proposals_dir = self.root / translated_edition.PROPOSALS_DIR
        bad_ids = []
        for idx, token in enumerate(("NaN", "Infinity", "-Infinity", "1e400"), start=1):
            pid = f"{idx:032x}"
            bad_ids.append(pid)
            base_json = json.dumps(self._proposal_payload(pid))
            (proposals_dir / f"{pid}.json").write_text(
                base_json[:-1] + f',"extra":{token}}}', encoding="utf-8")
            with self.subTest(scope="get_proposal", token=token):
                with self.assertRaisesRegex(ValueError, "cannot be read"):
                    translated_edition.get_proposal(str(self.root), pid)

        result = translated_edition.get_latest_proposal(str(self.root))
        self.assertEqual(good["proposal_id"], result["proposal"]["proposal_id"])
        self.assertEqual(
            sorted(f"{pid}.json" for pid in bad_ids),
            sorted(result["malformed_proposals"]),
        )

    def test_trailing_newlines_rejected_for_language_codes_and_proposal_ids(self):
        for bad_code in ("en\n", "fr\r\n", "\nen", "zh-CN\n"):
            with self.subTest(bad_code=bad_code):
                self.assertIsNone(translated_edition._LANGUAGE_CODE_PATTERN.fullmatch(bad_code))
                self.assertIsNone(translated_edition._LANGUAGE_CODE_PATTERN.match(bad_code))
                with self.assertRaisesRegex(ValueError, "Invalid source_language"):
                    translated_edition.validate_language_code(bad_code, "source_language")
                self.assertFalse(translated_edition.is_pair_supported(
                    [{"from_code": bad_code, "to_code": "fr"}], bad_code, "fr"))
                self.assertFalse(translated_edition.is_pair_supported(
                    [{"from_code": "en", "to_code": bad_code}], "en", bad_code))

        good = self.build()
        for bad_id in ("a" * 32 + "\n", good["proposal_id"] + "\n", "b" * 64 + "\n"):
            with self.subTest(bad_id=bad_id):
                self.assertIsNone(translated_edition._PROPOSAL_ID_PATTERN.fullmatch(bad_id))
                self.assertIsNone(translated_edition._PROPOSAL_ID_PATTERN.match(bad_id))
                with self.assertRaisesRegex(ValueError, "Invalid proposal id"):
                    translated_edition.get_proposal(str(self.root), bad_id)
                payload = self._proposal_payload(bad_id)
                self.assertEqual(
                    "invalid proposal id",
                    translated_edition._saved_proposal_problem(payload),
                )

        if os.name != "nt":
            newline_name = "a" * 32 + "\n.json"
            proposals_dir = self.root / translated_edition.PROPOSALS_DIR
            (proposals_dir / newline_name).write_text(
                json.dumps(self._proposal_payload("a" * 32 + "\n")), encoding="utf-8")
            result = translated_edition.get_latest_proposal(str(self.root))
            self.assertEqual(good["proposal_id"], result["proposal"]["proposal_id"])
            self.assertEqual([newline_name], result["malformed_proposals"])

    def test_symlinked_proposal_files_are_refused(self):
        good = self.build()
        proposals_dir = self.root / translated_edition.PROPOSALS_DIR
        outside_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside_dir, True)

        valid_link_id = "4" * 32
        outside_valid = outside_dir / "outside_valid.json"
        outside_valid.write_text(
            json.dumps(self._proposal_payload(valid_link_id)), encoding="utf-8")
        create_test_symlink_or_skip(proposals_dir / f"{valid_link_id}.json", outside_valid)

        deep_link_id = "5" * 32
        outside_deep = outside_dir / "outside_deep.json"
        outside_deep.write_text('{"a":' * 1500 + "1" + "}" * 1500, encoding="utf-8")
        create_test_symlink_or_skip(proposals_dir / f"{deep_link_id}.json", outside_deep)

        broken_link_id = "6" * 32
        create_test_symlink_or_skip(
            proposals_dir / f"{broken_link_id}.json", outside_dir / "missing.json")

        for pid in (valid_link_id, deep_link_id, broken_link_id):
            with self.subTest(pid=pid):
                with self.assertRaisesRegex(ValueError, "cannot be read"):
                    translated_edition.get_proposal(str(self.root), pid)

        result = translated_edition.get_latest_proposal(str(self.root))
        self.assertEqual(good["proposal_id"], result["proposal"]["proposal_id"])
        self.assertEqual(
            sorted([f"{valid_link_id}.json", f"{deep_link_id}.json", f"{broken_link_id}.json"]),
            sorted(result["malformed_proposals"]),
        )

    def test_symlinked_proposals_directory_is_refused_for_read_and_write(self):
        get_book(self.root, [{"speaker": "ALICE", "text": "Synthetic line."}])
        outside_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside_dir, True)
        pid = "7" * 32
        (outside_dir / f"{pid}.json").write_text(
            json.dumps(self._proposal_payload(pid)), encoding="utf-8")
        create_test_symlink_or_skip(
            self.root / translated_edition.PROPOSALS_DIR,
            outside_dir,
            target_is_directory=True,
        )

        with self.assertRaisesRegex(ValueError, "cannot be read"):
            translated_edition.get_proposal(str(self.root), pid)
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            translated_edition.get_latest_proposal(str(self.root))
        with self.assertRaisesRegex(ValueError, "must not be a link"):
            translated_edition.build_proposal(
                str(self.root), source_language="en", target_language="fr",
                translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR])
        self.assertEqual([f"{pid}.json"], sorted(p.name for p in outside_dir.iterdir()))

        # Non-dir_fd fallback path (Windows-style) also refuses the symlinked directory.
        with patch.object(translated_edition, "_supports_dir_fd_reads", return_value=False):
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                translated_edition.get_proposal(str(self.root), pid)
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                translated_edition.get_latest_proposal(str(self.root))

        # A regular file at translation_proposals/ is also refused cleanly on read and write.
        (self.root / translated_edition.PROPOSALS_DIR).unlink()
        (self.root / translated_edition.PROPOSALS_DIR).write_text("not a dir", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            translated_edition.get_proposal(str(self.root), pid)
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            translated_edition.get_latest_proposal(str(self.root))
        with self.assertRaisesRegex(ValueError, "must be a directory"):
            translated_edition.build_proposal(
                str(self.root), source_language="en", target_language="fr",
                translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR])

    def test_non_dir_fd_fallback_reads_valid_and_rejects_symlink_and_oversized(self):
        good = self.build()
        proposals_dir = self.root / translated_edition.PROPOSALS_DIR
        outside_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside_dir, True)
        link_id = "d" * 32
        outside_file = outside_dir / "outside.json"
        outside_file.write_text(json.dumps(self._proposal_payload(link_id)), encoding="utf-8")
        create_test_symlink_or_skip(proposals_dir / f"{link_id}.json", outside_file)

        with patch.object(translated_edition, "_supports_dir_fd_reads", return_value=False):
            loaded = translated_edition.get_proposal(str(self.root), good["proposal_id"])
            self.assertEqual(good["proposal_id"], loaded["proposal_id"])
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                translated_edition.get_proposal(str(self.root), link_id)
            latest = translated_edition.get_latest_proposal(str(self.root))
            self.assertEqual(good["proposal_id"], latest["proposal"]["proposal_id"])
            self.assertEqual([f"{link_id}.json"], latest["malformed_proposals"])

        # Simulating Windows (os.name == "nt") or missing O_DIRECTORY must
        # dynamically disable dir_fd without patching _supports_dir_fd_reads.
        with patch.object(os, "name", "nt"):
            self.assertFalse(translated_edition._supports_dir_fd_reads())
        if hasattr(os, "O_DIRECTORY"):
            saved_o_dir = os.O_DIRECTORY
            delattr(os, "O_DIRECTORY")
            try:
                self.assertFalse(translated_edition._supports_dir_fd_reads())
                loaded_win = translated_edition.get_proposal(str(self.root), good["proposal_id"])
                self.assertEqual(good["proposal_id"], loaded_win["proposal_id"])
                latest_win = translated_edition.get_latest_proposal(str(self.root))
                self.assertEqual(good["proposal_id"], latest_win["proposal"]["proposal_id"])
            finally:
                os.O_DIRECTORY = saved_o_dir

    def test_fifo_proposal_refused_without_blocking(self):
        good = self.build()
        proposals_dir = self.root / translated_edition.PROPOSALS_DIR
        fifo_id = "8" * 32
        fifo_path = proposals_dir / f"{fifo_id}.json"

        if hasattr(os, "mkfifo"):
            os.mkfifo(fifo_path)

            def run_reads():
                with self.assertRaisesRegex(ValueError, "cannot be read"):
                    translated_edition.get_proposal(str(self.root), fifo_id)
                return translated_edition.get_latest_proposal(str(self.root))

            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                future = executor.submit(run_reads)
                latest = future.result(timeout=5)
            finally:
                executor.shutdown(wait=False)
            self.assertEqual(good["proposal_id"], latest["proposal"]["proposal_id"])
            self.assertEqual([f"{fifo_id}.json"], latest["malformed_proposals"])
            fifo_path.unlink()

        # Cross-platform check: non-regular fstat after open (TOCTOU FIFO swap)
        # must also be refused without reading and must close the descriptor.
        regular_id = "9" * 32
        regular_path = proposals_dir / f"{regular_id}.json"
        regular_path.write_text(json.dumps(self._proposal_payload(regular_id)), encoding="utf-8")
        real_fstat = os.fstat
        real_open = os.open
        real_close = os.close
        opened_flags = []
        closed_fds = []
        opened_fds = []

        def spy_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if str(path).endswith(f"{regular_id}.json"):
                opened_flags.append(flags)
                opened_fds.append(fd)
            return fd

        def spy_close(fd):
            closed_fds.append(fd)
            return real_close(fd)

        def fstat_as_fifo(fd):
            info = real_fstat(fd)
            if fd in opened_fds:
                return SimpleNamespace(
                    st_mode=stat.S_IFIFO | 0o600,
                    st_ino=info.st_ino,
                    st_dev=info.st_dev,
                    st_size=info.st_size,
                    st_mtime=info.st_mtime,
                )
            return info

        with patch.object(os, "open", side_effect=spy_open), \
                patch.object(os, "close", side_effect=spy_close), \
                patch.object(os, "fstat", side_effect=fstat_as_fifo):
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                translated_edition.get_proposal(str(self.root), regular_id)

        self.assertEqual(1, len(opened_flags))
        if hasattr(os, "O_NOFOLLOW"):
            self.assertTrue(opened_flags[0] & os.O_NOFOLLOW)
        if hasattr(os, "O_NONBLOCK"):
            self.assertTrue(opened_flags[0] & os.O_NONBLOCK)
        self.assertIn(opened_fds[0], closed_fds)

    def test_oversized_proposal_and_invalid_utf8_refused(self):
        good = self.build()
        proposals_dir = self.root / translated_edition.PROPOSALS_DIR
        good_path = proposals_dir / f"{good['proposal_id']}.json"
        exact_size = len(good_path.read_bytes())

        # A real file over the default 8 MiB cap is refused without patching.
        huge_id = "c" * 32
        huge_bytes = json.dumps(self._proposal_payload(huge_id)).encode("utf-8")
        huge_path = proposals_dir / f"{huge_id}.json"
        huge_path.write_bytes(huge_bytes + b" " * (8 * 1024 * 1024 + 1 - len(huge_bytes)))
        try:
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                translated_edition.get_proposal(str(self.root), huge_id)
            huge_latest = translated_edition.get_latest_proposal(str(self.root))
            self.assertEqual(good["proposal_id"], huge_latest["proposal"]["proposal_id"])
            self.assertEqual([f"{huge_id}.json"], huge_latest["malformed_proposals"])
        finally:
            huge_path.unlink()

        # Exact byte limit succeeds; one byte over fails cleanly.
        with patch.object(translated_edition, "MAX_PROPOSAL_BYTES", exact_size):
            loaded = translated_edition.get_proposal(str(self.root), good["proposal_id"])
            self.assertEqual(good["proposal_id"], loaded["proposal_id"])

        oversized_id = "a" * 32
        oversized_payload = self._proposal_payload(oversized_id)
        oversized_bytes = json.dumps(oversized_payload).encode("utf-8")
        # Pad with trailing spaces so size exceeds MAX_PROPOSAL_BYTES by 1 byte
        # while remaining syntactically valid JSON if the cap were missing.
        cap = max(exact_size, len(oversized_bytes))
        (proposals_dir / f"{oversized_id}.json").write_bytes(
            oversized_bytes + b" " * (cap - len(oversized_bytes) + 1)
        )

        bad_utf8_id = "b" * 32
        (proposals_dir / f"{bad_utf8_id}.json").write_bytes(b"\xff\xfeinvalid")

        with patch.object(translated_edition, "MAX_PROPOSAL_BYTES", cap):
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                translated_edition.get_proposal(str(self.root), oversized_id)
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                translated_edition.get_proposal(str(self.root), bad_utf8_id)
            result = translated_edition.get_latest_proposal(str(self.root))
            self.assertEqual(good["proposal_id"], result["proposal"]["proposal_id"])
            self.assertEqual(
                sorted([f"{oversized_id}.json", f"{bad_utf8_id}.json"]),
                sorted(result["malformed_proposals"]),
            )

        # Even if lstat/stat/fstat reports size 0, streaming read must still stop past cap.
        real_lstat = os.lstat
        real_stat = os.stat
        real_fstat = os.fstat
        real_open = os.open
        real_close = os.close
        proposal_fds = set()

        def track_oversized_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if os.fspath(path).endswith(f"{oversized_id}.json"):
                proposal_fds.add(fd)
            return fd

        def track_oversized_close(fd):
            proposal_fds.discard(fd)
            return real_close(fd)

        def zero_size_lstat(path, *args, **kwargs):
            info = real_lstat(path, *args, **kwargs)
            if str(path).endswith(f"{oversized_id}.json"):
                return SimpleNamespace(
                    st_mode=info.st_mode, st_ino=info.st_ino, st_dev=info.st_dev,
                    st_size=0, st_mtime=info.st_mtime,
                    st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
                )
            return info

        def zero_size_stat(path, *args, **kwargs):
            info = real_stat(path, *args, **kwargs)
            if (kwargs.get("follow_symlinks") is False
                    and str(path).endswith(f"{oversized_id}.json")):
                return SimpleNamespace(
                    st_mode=info.st_mode, st_ino=info.st_ino, st_dev=info.st_dev,
                    st_size=0, st_mtime=info.st_mtime,
                    st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
                )
            return info

        def zero_size_fstat(fd):
            info = real_fstat(fd)
            if fd in proposal_fds and stat.S_ISREG(info.st_mode):
                return SimpleNamespace(
                    st_mode=info.st_mode, st_ino=info.st_ino, st_dev=info.st_dev,
                    st_size=0, st_mtime=info.st_mtime,
                    st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
                )
            return info

        with patch.object(translated_edition, "MAX_PROPOSAL_BYTES", cap), \
                patch.object(os, "open", side_effect=track_oversized_open), \
                patch.object(os, "close", side_effect=track_oversized_close), \
                patch.object(os, "lstat", side_effect=zero_size_lstat), \
                patch.object(os, "stat", side_effect=zero_size_stat), \
                patch.object(os, "fstat", side_effect=zero_size_fstat):
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                translated_edition.get_proposal(str(self.root), oversized_id)

        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            translated_edition._get_script_rows(b"\xff\xfe")

    def test_json_depth_exact_boundary_and_non_bytes_input(self):
        # Exact depth limit (100) must pass for both dicts and lists; depth 101 must fail.
        def nested_dict(levels):
            val = 1
            for _ in range(levels):
                val = {"a": val}
            return val

        def nested_list(levels):
            val = 1
            for _ in range(levels):
                val = [val]
            return val

        # Outer list (1) + row dict (1) + 98 inner containers = depth 100 (allowed).
        for kind, make_inner in (("dict", nested_dict), ("list", nested_list)):
            with self.subTest(kind=kind, depth=100):
                payload_ok = json.dumps(
                    [{"text": "Synthetic line.", "extra": make_inner(98)}]
                ).encode("utf-8")
                rows = translated_edition._get_script_rows(payload_ok)
                self.assertEqual("Synthetic line.", rows[0]["text"])
            with self.subTest(kind=kind, depth=101):
                payload_bad = json.dumps(
                    [{"text": "Synthetic line.", "extra": make_inner(99)}]
                ).encode("utf-8")
                with self.assertRaisesRegex(ValueError, "not valid JSON"):
                    translated_edition._get_script_rows(payload_bad)

        for non_bytes in (None, "[]", 123):
            with self.subTest(non_bytes=non_bytes):
                with self.assertRaisesRegex(ValueError, "not valid JSON"):
                    translated_edition._get_script_rows(non_bytes)

    def test_dir_fd_pinning_flags_listdir_and_fstat_errors(self):
        good = self.build()
        if (os.name != "nt"
                and hasattr(os, "O_DIRECTORY")
                and hasattr(os, "O_NOFOLLOW")
                and os.open in os.supports_dir_fd
                and os.stat in os.supports_dir_fd
                and os.stat in os.supports_follow_symlinks):
            self.assertTrue(translated_edition._supports_dir_fd_reads())

        real_open = os.open
        real_listdir = os.listdir
        real_fstat = os.fstat
        real_close = os.close
        dir_opens = []
        file_opens = []
        listdir_args = []

        def spy_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            name = os.fspath(path)
            if name.endswith(translated_edition.PROPOSALS_DIR):
                dir_opens.append((flags, fd))
            elif name.endswith(f"{good['proposal_id']}.json"):
                file_opens.append((flags, kwargs.get("dir_fd"), fd))
            return fd

        def spy_listdir(target):
            listdir_args.append(target)
            return real_listdir(target)

        with patch.object(os, "open", side_effect=spy_open), \
                patch.object(os, "listdir", side_effect=spy_listdir):
            loaded = translated_edition.get_proposal(str(self.root), good["proposal_id"])
            self.assertEqual(good["proposal_id"], loaded["proposal_id"])
            latest = translated_edition.get_latest_proposal(str(self.root))
            self.assertEqual(good["proposal_id"], latest["proposal"]["proposal_id"])

        if translated_edition._supports_dir_fd_reads():
            self.assertGreaterEqual(len(dir_opens), 2)
            self.assertGreaterEqual(len(file_opens), 2)
            for flags, _fd in dir_opens:
                self.assertTrue(flags & os.O_DIRECTORY)
                self.assertTrue(flags & os.O_NOFOLLOW)
                if hasattr(os, "O_NONBLOCK"):
                    self.assertTrue(flags & os.O_NONBLOCK)
            for idx, (flags, used_dir_fd, _fd) in enumerate(file_opens):
                self.assertTrue(flags & os.O_NOFOLLOW)
                if hasattr(os, "O_NONBLOCK"):
                    self.assertTrue(flags & os.O_NONBLOCK)
                self.assertEqual(dir_opens[idx][1], used_dir_fd)
            if os.listdir in os.supports_fd:
                self.assertTrue(any(isinstance(arg, int) for arg in listdir_args))

            # Non-directory fstat on dir_fd and OSError from fstat(dir_fd) both
            # raise ValueError and close dir_fd without leaking.
            for mode_label, fail_kind in (("non_dir", "reg"), ("oserror", "eio")):
                with self.subTest(dir_fstat=mode_label):
                    captured_dir_fds = []
                    open_dir_fds = set()
                    closed_fds = []

                    def track_dir_open(path, flags, *args, _fds=captured_dir_fds, _open=open_dir_fds, **kwargs):
                        fd = real_open(path, flags, *args, **kwargs)
                        if os.fspath(path).endswith(translated_edition.PROPOSALS_DIR):
                            _fds.append(fd)
                            _open.add(fd)
                        return fd

                    def track_close(fd, _closed=closed_fds, _open=open_dir_fds):
                        _closed.append(fd)
                        _open.discard(fd)
                        return real_close(fd)

                    def bad_dir_fstat(fd, kind=fail_kind, _open=open_dir_fds):
                        if fd in _open:
                            if kind == "eio":
                                raise OSError(errno.EIO, "simulated dir fstat error")
                            info = real_fstat(fd)
                            return SimpleNamespace(
                                st_mode=stat.S_IFREG | 0o600,
                                st_ino=info.st_ino, st_dev=info.st_dev,
                                st_size=info.st_size, st_mtime=info.st_mtime,
                                st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
                            )
                        return real_fstat(fd)

                    with patch.object(os, "open", side_effect=track_dir_open), \
                            patch.object(os, "close", side_effect=track_close), \
                            patch.object(os, "fstat", side_effect=bad_dir_fstat):
                        with self.assertRaisesRegex(ValueError, "cannot be read"):
                            translated_edition.get_proposal(str(self.root), good["proposal_id"])
                        with self.assertRaisesRegex(ValueError, "cannot be read"):
                            translated_edition.get_latest_proposal(str(self.root))
                    self.assertEqual(2, len(captured_dir_fds))
                    for dfd in captured_dir_fds:
                        self.assertIn(dfd, closed_fds)

    def test_toctou_identity_swaps_and_pre_or_post_open_size_guards(self):
        good = self.build()
        pid = good["proposal_id"]
        proposals_dir = self.root / translated_edition.PROPOSALS_DIR
        exact_size = len((proposals_dir / f"{pid}.json").read_bytes())
        real_open = os.open
        real_fstat = os.fstat
        real_close = os.close
        real_stat_nf = translated_edition._stat_no_follow

        # Pre-open size guard must refuse BEFORE os.open is called on the file.
        def forbid_file_open(path, flags, *args, **kwargs):
            if os.fspath(path).endswith(f"{pid}.json"):
                raise AssertionError("must reject oversized file before os.open")
            return real_open(path, flags, *args, **kwargs)

        with patch.object(translated_edition, "MAX_PROPOSAL_BYTES", exact_size - 1), \
                patch.object(os, "open", side_effect=forbid_file_open):
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                translated_edition.get_proposal(str(self.root), pid)

        # Post-open fstat size guard must refuse BEFORE os.fdopen and close fd.
        opened_file_fds = []
        active_file_fds = set()
        closed_fds = []
        real_fdopen = os.fdopen

        def spy_file_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if os.fspath(path).endswith(f"{pid}.json"):
                opened_file_fds.append(fd)
                active_file_fds.add(fd)
            return fd

        def spy_close(fd):
            closed_fds.append(fd)
            active_file_fds.discard(fd)
            return real_close(fd)

        def small_pre_stat(target, dir_fd=None):
            info = real_stat_nf(target, dir_fd=dir_fd)
            if os.fspath(target).endswith(f"{pid}.json"):
                return SimpleNamespace(
                    st_mode=info.st_mode, st_dev=info.st_dev, st_ino=info.st_ino,
                    st_size=10, st_mtime=info.st_mtime,
                    st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
                )
            return info

        def oversized_fstat(fd):
            info = real_fstat(fd)
            if fd in active_file_fds:
                return SimpleNamespace(
                    st_mode=info.st_mode, st_dev=info.st_dev, st_ino=info.st_ino,
                    st_size=exact_size + 1, st_mtime=info.st_mtime,
                    st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
                )
            return info

        def guard_fdopen(fd, *args, **kwargs):
            if fd in active_file_fds:
                raise AssertionError("must not fdopen")
            return real_fdopen(fd, *args, **kwargs)

        with patch.object(translated_edition, "MAX_PROPOSAL_BYTES", exact_size), \
                patch.object(translated_edition, "_stat_no_follow", side_effect=small_pre_stat), \
                patch.object(os, "open", side_effect=spy_file_open), \
                patch.object(os, "close", side_effect=spy_close), \
                patch.object(os, "fstat", side_effect=oversized_fstat), \
                patch.object(os, "fdopen", side_effect=guard_fdopen):
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                translated_edition.get_proposal(str(self.root), pid)
        self.assertEqual(1, len(opened_file_fds))
        self.assertIn(opened_file_fds[0], closed_fds)

        # All (st_dev, st_ino) TOCTOU swaps, including half-zero and both-zero
        # inode cases, must be rejected before os.fdopen and close fd.
        swap_cases = (
            ("ino_changed", (10, 100), (10, 200)),
            ("dev_changed_nonzero_ino", (10, 100), (11, 100)),
            ("half_zero_ino", (10, 0), (10, 200)),
            ("both_zero_ino_dev_changed", (10, 0), (11, 0)),
        )
        for label, before_id, opened_id in swap_cases:
            with self.subTest(swap=label):
                file_fds = []
                active_swap_fds = set()
                closed = []

                def open_spy(path, flags, *args, _fds=file_fds, _active=active_swap_fds, **kwargs):
                    fd = real_open(path, flags, *args, **kwargs)
                    if os.fspath(path).endswith(f"{pid}.json"):
                        _fds.append(fd)
                        _active.add(fd)
                    return fd

                def close_spy(fd, _closed=closed, _active=active_swap_fds):
                    _closed.append(fd)
                    _active.discard(fd)
                    return real_close(fd)

                def swap_pre_stat(target, dir_fd=None, _id=before_id):
                    info = real_stat_nf(target, dir_fd=dir_fd)
                    if os.fspath(target).endswith(f"{pid}.json"):
                        return SimpleNamespace(
                            st_mode=info.st_mode, st_dev=_id[0], st_ino=_id[1],
                            st_size=info.st_size, st_mtime=info.st_mtime,
                            st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
                        )
                    return info

                def swap_fstat(fd, _active=active_swap_fds, _id=opened_id):
                    info = real_fstat(fd)
                    if fd in _active:
                        return SimpleNamespace(
                            st_mode=info.st_mode, st_dev=_id[0], st_ino=_id[1],
                            st_size=info.st_size, st_mtime=info.st_mtime,
                            st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
                        )
                    return info

                def guard_swap_fdopen(fd, *args, _active=active_swap_fds, **kwargs):
                    if fd in _active:
                        raise AssertionError("must not fdopen")
                    return real_fdopen(fd, *args, **kwargs)

                with patch.object(translated_edition, "_stat_no_follow", side_effect=swap_pre_stat), \
                        patch.object(os, "open", side_effect=open_spy), \
                        patch.object(os, "close", side_effect=close_spy), \
                        patch.object(os, "fstat", side_effect=swap_fstat), \
                        patch.object(os, "fdopen", side_effect=guard_swap_fdopen):
                    with self.assertRaisesRegex(ValueError, "cannot be read"):
                        translated_edition.get_proposal(str(self.root), pid)
                self.assertEqual(1, len(file_fds))
                self.assertIn(file_fds[0], closed)

    def test_windows_reparse_tags_junctions_and_post_mkdir_link_race(self):
        good = self.build()
        proposals_dir = self.root / translated_edition.PROPOSALS_DIR
        reparse_id = "e" * 32
        (proposals_dir / f"{reparse_id}.json").write_text(
            json.dumps(self._proposal_payload(reparse_id)), encoding="utf-8")
        real_stat_nf = translated_edition._stat_no_follow

        # Surrogate reparse bit (Windows symlink/junction) on a regular-mode file
        # must be rejected; non-surrogate reparse bit (cloud placeholder) allowed.
        def surrogate_file_stat(target, dir_fd=None):
            info = real_stat_nf(target, dir_fd=dir_fd)
            if os.fspath(target).endswith(f"{reparse_id}.json"):
                return SimpleNamespace(
                    st_mode=info.st_mode, st_dev=info.st_dev, st_ino=info.st_ino,
                    st_size=info.st_size, st_mtime=info.st_mtime,
                    st_reparse_tag=0xA0000003,
                )
            return info

        with patch.object(translated_edition, "_stat_no_follow", side_effect=surrogate_file_stat):
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                translated_edition.get_proposal(str(self.root), reparse_id)
            latest = translated_edition.get_latest_proposal(str(self.root))
            self.assertEqual(good["proposal_id"], latest["proposal"]["proposal_id"])
            self.assertEqual([f"{reparse_id}.json"], latest["malformed_proposals"])

        def cloud_reparse_stat(target, dir_fd=None):
            info = real_stat_nf(target, dir_fd=dir_fd)
            if os.fspath(target).endswith(f"{reparse_id}.json"):
                return SimpleNamespace(
                    st_mode=info.st_mode, st_dev=info.st_dev, st_ino=info.st_ino,
                    st_size=info.st_size, st_mtime=info.st_mtime,
                    st_reparse_tag=0x80000017,
                )
            return info

        with patch.object(translated_edition, "_stat_no_follow", side_effect=cloud_reparse_stat):
            loaded = translated_edition.get_proposal(str(self.root), reparse_id)
            self.assertEqual(reparse_id, loaded["proposal_id"])

        # Windows directory junction (S_IFDIR + surrogate reparse tag) in
        # get_latest_proposal must NOT be skipped as a plain directory.
        junction_id = "f" * 32
        (proposals_dir / f"{junction_id}.json").mkdir()

        def junction_dir_stat(target, dir_fd=None):
            info = real_stat_nf(target, dir_fd=dir_fd)
            if os.fspath(target).endswith(f"{junction_id}.json"):
                return SimpleNamespace(
                    st_mode=stat.S_IFDIR | 0o755, st_dev=info.st_dev, st_ino=info.st_ino,
                    st_size=0, st_mtime=info.st_mtime,
                    st_reparse_tag=0xA0000003,
                )
            return info

        with patch.object(translated_edition, "_stat_no_follow", side_effect=junction_dir_stat):
            latest = translated_edition.get_latest_proposal(str(self.root))
            self.assertIn(f"{junction_id}.json", latest["malformed_proposals"])

        # Post-mkdir link check in _ensure_proposals_dir catches a dir turned
        # into a link right during mkdir.
        shutil.rmtree(proposals_dir)
        link_calls = []

        def link_on_second_call(_path):
            link_calls.append(1)
            return len(link_calls) >= 2

        with patch.object(translated_edition, "is_link_or_junction", side_effect=link_on_second_call):
            with self.assertRaisesRegex(ValueError, "must not be a link"):
                translated_edition._ensure_proposals_dir(self.root)
        self.assertEqual(2, len(link_calls))

    def test_build_proposal_pinned_dir_fd_write_and_swap_toctou(self):
        get_book(self.root, [{"speaker": "ALICE", "text": "Synthetic line."}])
        outside_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside_dir, True)

        # Case 1: Swapping translation_proposals to a symlink right after
        # _ensure_proposals_dir returns must refuse and write nothing outside.
        real_ensure = translated_edition._ensure_proposals_dir
        proposals_path = self.root / translated_edition.PROPOSALS_DIR

        def ensure_then_swap_to_symlink(root):
            target = real_ensure(root)
            shutil.rmtree(target)
            create_test_symlink_or_skip(target, outside_dir, target_is_directory=True)
            return target

        if translated_edition._supports_dir_fd_reads():
            with patch.object(translated_edition, "_ensure_proposals_dir",
                              side_effect=ensure_then_swap_to_symlink):
                with self.assertRaisesRegex(ValueError, "must not be a link"):
                    translated_edition.build_proposal(
                        str(self.root), source_language="en", target_language="fr",
                        translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR])
            self.assertEqual([], list(outside_dir.iterdir()))
            proposals_path.unlink()

            # Case 2: Swapping translation_proposals AFTER dir_fd is opened
            # must write only into the original pinned directory, never outside.
            real_open = os.open
            real_replace = os.replace
            real_fstat = os.fstat
            real_close = os.close
            parked_dir = self.root / "parked_proposals"
            write_events = {}

            def open_then_swap(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                name = os.fspath(path)
                if name.endswith(translated_edition.PROPOSALS_DIR):
                    write_events["dir_flags"] = flags
                    write_events["dir_fd"] = fd
                    proposals_path.rename(parked_dir)
                    create_test_symlink_or_skip(
                        proposals_path, outside_dir, target_is_directory=True)
                elif name.startswith(".tmp_") and kwargs.get("dir_fd") == write_events.get("dir_fd"):
                    write_events["tmp_flags"] = flags
                    write_events["tmp_dir_fd"] = kwargs.get("dir_fd")
                return fd

            def spy_replace(src, dst, **kwargs):
                write_events["replace_fds"] = (
                    kwargs.get("src_dir_fd"), kwargs.get("dst_dir_fd"))
                return real_replace(src, dst, **kwargs)

            with patch.object(os, "open", side_effect=open_then_swap), \
                    patch.object(os, "replace", side_effect=spy_replace):
                saved = translated_edition.build_proposal(
                    str(self.root), source_language="en", target_language="fr",
                    translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR])
            self.assertEqual([], list(outside_dir.iterdir()))
            self.assertTrue((parked_dir / f"{saved['proposal_id']}.json").is_file())
            self.assertTrue(write_events["dir_flags"] & os.O_DIRECTORY)
            self.assertTrue(write_events["dir_flags"] & os.O_NOFOLLOW)
            if hasattr(os, "O_NONBLOCK"):
                self.assertTrue(write_events["dir_flags"] & os.O_NONBLOCK)
            self.assertTrue(write_events["tmp_flags"] & os.O_CREAT)
            self.assertTrue(write_events["tmp_flags"] & os.O_EXCL)
            self.assertTrue(write_events["tmp_flags"] & os.O_NOFOLLOW)
            self.assertEqual(
                (write_events["dir_fd"], write_events["dir_fd"]),
                write_events["replace_fds"],
            )
            proposals_path.unlink()
            shutil.rmtree(parked_dir)

            # Case 3: os.replace failure cleans up temp file via dir_fd and closes dir_fd.
            closed_fds = []
            opened_dir_fds = []

            def track_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if os.fspath(path).endswith(translated_edition.PROPOSALS_DIR):
                    opened_dir_fds.append(fd)
                return fd

            def track_close(fd):
                closed_fds.append(fd)
                return real_close(fd)

            with patch.object(os, "open", side_effect=track_open), \
                    patch.object(os, "close", side_effect=track_close), \
                    patch.object(os, "replace", side_effect=OSError(errno.EIO, "replace failed")):
                with self.assertRaises(OSError):
                    translated_edition.build_proposal(
                        str(self.root), source_language="en", target_language="fr",
                        translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR])
            self.assertEqual([], list(proposals_path.iterdir()))
            self.assertIn(opened_dir_fds[0], closed_fds)

            # Case 4: os.fstat failure or non-dir mode on dir_fd raises ValueError and closes fd.
            for kind in ("eio", "reg"):
                with self.subTest(write_fstat=kind):
                    w_fds = []
                    w_closed = []

                    def w_open(path, flags, *args, _fds=w_fds, **kwargs):
                        fd = real_open(path, flags, *args, **kwargs)
                        if os.fspath(path).endswith(translated_edition.PROPOSALS_DIR):
                            _fds.append(fd)
                        return fd

                    def w_close(fd, _closed=w_closed):
                        _closed.append(fd)
                        return real_close(fd)

                    def w_fstat(fd, _fds=w_fds, _kind=kind):
                        if fd in _fds:
                            if _kind == "eio":
                                raise OSError(errno.EIO, "fstat failed")
                            info = real_fstat(fd)
                            return SimpleNamespace(
                                st_mode=stat.S_IFREG | 0o600,
                                st_ino=info.st_ino, st_dev=info.st_dev,
                                st_size=info.st_size, st_mtime=info.st_mtime,
                            )
                        return real_fstat(fd)

                    with patch.object(os, "open", side_effect=w_open), \
                            patch.object(os, "close", side_effect=w_close), \
                            patch.object(os, "fstat", side_effect=w_fstat):
                        with self.assertRaises(ValueError):
                            translated_edition.build_proposal(
                                str(self.root), source_language="en", target_language="fr",
                                translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR])
                    self.assertEqual(1, len(w_fds))
                    self.assertIn(w_fds[0], w_closed)

        # Case 5: Non-dir_fd write fallback still saves valid proposal atomically.
        with patch.object(translated_edition, "_supports_dir_fd_reads", return_value=False):
            fallback_saved = translated_edition.build_proposal(
                str(self.root), source_language="en", target_language="fr",
                translate_fn=lambda text: "FR: " + text, installed_pairs=[PAIR])
        loaded = translated_edition.get_proposal(str(self.root), fallback_saved["proposal_id"])
        self.assertEqual(fallback_saved["proposal_id"], loaded["proposal_id"])


class TranslatedEditionSafetyPropertyTests(unittest.TestCase):
    def test_hypothesis_profile_bound(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(configured), 3)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @example(code="en", suffix="\n")
    @given(
        code=st.from_regex(r"\A[A-Za-z][A-Za-z0-9_-]{0,19}\Z", fullmatch=True),
        suffix=st.sampled_from(["\n", "\r\n", "\n ", " ", "\t"]),
    )
    def test_language_code_with_trailing_newline_or_space_always_rejected(self, code, suffix):
        self.assertEqual(code, translated_edition.validate_language_code(code, "source_language"))
        bad = code + suffix
        with self.assertRaises(ValueError):
            translated_edition.validate_language_code(bad, "source_language")
        self.assertFalse(translated_edition.is_pair_supported(
            [{"from_code": bad, "to_code": "fr"}], bad, "fr"))

    @example(pid="a" * 32, suffix="\n")
    @given(
        pid=st.from_regex(r"\A[0-9a-f]{32,64}\Z", fullmatch=True),
        suffix=st.sampled_from(["\n", "\r\n", " ", "\t", "z"]),
    )
    def test_proposal_id_with_trailing_suffix_always_rejected(self, pid, suffix):
        bad = pid + suffix
        self.assertIsNotNone(translated_edition._PROPOSAL_ID_PATTERN.fullmatch(pid))
        self.assertIsNone(translated_edition._PROPOSAL_ID_PATTERN.fullmatch(bad))
        self.assertIsNone(translated_edition._PROPOSAL_ID_PATTERN.match(bad))
        with self.assertRaisesRegex(ValueError, "Invalid proposal id"):
            translated_edition.get_proposal("/nonexistent", bad)

    @example(depth=1500)
    @given(depth=st.integers(min_value=101, max_value=1600))
    def test_deep_script_json_always_raises_value_error(self, depth):
        root_deep = ("[" * depth + "]" * depth).encode("utf-8")
        row_deep = ('[{"text": "ok", "extra": ' + "[" * depth + "]" * depth + "}]").encode("utf-8")
        for raw in (root_deep, row_deep):
            with self.assertRaisesRegex(ValueError, "not valid JSON"):
                translated_edition._get_script_rows(raw)


if __name__ == "__main__":
    unittest.main()
