"""Single rules behind the language table: spellings, shares, wrong labels, merged and finished voices (#3857)."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from hypothesis import example, given, strategies as st

import core
import lora_evidence
from routers import lora as lora_router
from routers import voicelab as voicelab_router
import pursena_lora_promotion
import pursena_lora_serving
import train_lora
import voicelab_language as vl
from voicelab_settings import get_deduped_zip_name
from tests import hypothesis_profile  # noqa: F401  # registers repo Hypothesis profile
from tests.refactor_patch_helpers import patch_family
from tests.test_support import use_private_cpu_fixture_lock, write_test_serving_adapter
from tests.voicelab_language_support import (CAN_RESUME, ENGLISH, GERMAN, JAPANESE, POLISH, UNCLEAR, LanguageLab,
                                             get_rows, write_dataset_zip)

SPANISH = "Cuando llegamos a la pequeña plaza, todos estaban esperando porque la tarde era muy tranquila."
FINNISH = "Vanha mies istui pitkään ikkunan ääressä ja katseli, kuinka lumi peitti hiljaisen pihan."


def resolve(*lines, **options):
    return vl.resolve_dataset_language(get_rows(*lines), **options)


class RecordedLanguageTests(unittest.TestCase):
    def test_names_people_write_are_known(self):
        for spelling, language in {"jp": "japanese", "kr": "korean", "cn": "chinese", "Deutsch": "german",
                                   "español": "spanish", "Español": "spanish", "日本語": "japanese", "zh_TW": "chinese",
                                   "cmn-Hant": "chinese", "eng": "english", "en_US": "english", "nb-NO": "no",
                                   "Cantonese": "yue", "zh-yue": "yue", "polski": "pl", "ua": "uk"}.items():
            with self.subTest(spelling=spelling):
                self.assertEqual(language, vl.normalize_language_code(spelling))
                answer = resolve((UNCLEAR, spelling))
                self.assertEqual(("recorded", language), (answer.source, answer.dataset_language))

    @given(st.text(max_size=12))
    @example("klingon")
    @example("foo")
    @example("und")
    @example("n/a")
    @example("<|ja|>")
    @example("English (US)")
    def test_a_word_nobody_knows_is_asked_and_never_becomes_auto(self, word):
        if vl.normalize_language_code(word) is not None or not word.strip():
            return
        answer = resolve((ENGLISH, word))
        self.assertEqual(("unknown_name", None, None), (answer.source, answer.training_language, answer.dataset_language))
        self.assertEqual((word.strip()[:40],), answer.candidates)

    def test_auto_in_the_dataset_means_that_nobody_knew(self):
        self.assertEqual(("detected", "german"), (resolve((GERMAN, "auto")).source, resolve((GERMAN, "auto")).dataset_language))
        self.assertEqual("uncertain", resolve((UNCLEAR, "auto")).source)

    @given(st.integers(20, 1000), st.integers(0, 60), st.booleans())
    @example(1000, 1, True)  # one German line in a thousand used to stop the dataset
    @example(100, 5, False)
    @example(100, 6, False)
    def test_a_small_share_of_other_lines_is_normal_in_a_book(self, total, foreign, leaves_some_open):
        foreign = min(foreign, total // 2 - 1)
        rows = [{"text": ENGLISH, "language": "en"}] * (total - foreign) + [{"text": GERMAN, "language": "de"}] * foreign
        if leaves_some_open:
            rows.append({"text": ENGLISH})
        answer = vl.resolve_dataset_language(rows)
        if foreign / total <= 0.05:
            self.assertEqual(("recorded", "english"), (answer.source, answer.training_language))
        else:
            self.assertEqual(("conflict", None), (answer.source, answer.training_language))
            self.assertEqual({"english", "german"}, set(answer.candidates))

    def test_a_label_the_text_clearly_contradicts_is_asked(self):
        for text, label, looks_like in ((GERMAN, "en", ("english", "german")), (SPANISH, "en", ("english", "spanish")),
                                        (JAPANESE, "en", ("english", "japanese")), (ENGLISH, "ja", ("japanese", "english")),
                                        (POLISH, "en", ("english",)), (FINNISH * 10, "en", ("english",)),
                                        (GERMAN, "pl", ("pl", "german"))):
            with self.subTest(label=label, text=text[:20]):
                answer = resolve(*[(text, label)] * 3)
                self.assertEqual(("contradicted", None), (answer.source, answer.training_language))
                self.assertEqual(looks_like, answer.candidates)

    def test_weak_evidence_never_contradicts_a_label(self):
        numbers = "One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve."
        catalan = "El vell mariner mirava la mar cada matí i no deia res als seus companys de la barca."
        for text, label in ((UNCLEAR, "en"), ("Bonjour, monsieur!", "en"), (numbers, "en"), (catalan, "ca"),
                            ("Dragă Maria, mâine plecăm la mare cu toții și ne întoarcem duminică seara.", "ro"),
                            ("東京都立中央図書館", "ja"), (JAPANESE, "ja"), ("Привет, как дела у вас сегодня утром?", "ru"),
                            ("Stari ribar je dugo gledao more i ništa nije rekao svojim prijateljima.", "sr")):
            with self.subTest(label=label, text=text[:20]):
                answer = resolve((text, label))
                self.assertEqual(("recorded", vl.normalize_language_code(label)), (answer.source, answer.dataset_language))

    def test_detection_reads_the_whole_dataset_and_wants_real_evidence(self):
        chapter_titles = [("Kapitel 1", None)] * 3
        self.assertEqual("german", resolve(*chapter_titles, *[(GERMAN, None)] * 5).training_language)
        # A German preface of 200 clips before an English book: the sample is spread over the book.
        self.assertIsNone(resolve(*[(GERMAN, None)] * 200, *[(ENGLISH, None)] * 200).training_language)
        names = ("Elizabeth Fitzwilliam, Margaret Winterbourne, Theodore Ashworth, Josephine Blackwood, Nathaniel "
                 "Hawksley, Rosalind Everhart, Sebastian Whitlock, Arabella Kingsley, Montgomery Fairfax, Genevieve "
                 "Loxley, Augustus Bellamy, Cordelia Ravenscroft, Bartholomew Finch, Philippa Hargreaves, Leopold "
                 "Thornfield, Katherine Pemberton, Ignatius Merriweather, Seraphina Blythe")
        for small_words in ("over", "with the Duke and the Earl"):
            self.assertEqual("uncertain", resolve((f"{names} {small_words}", None)).source)
        spanish_or_portuguese = "todos esta desde sobre entre nada antes nunca todas"
        self.assertEqual("uncertain", resolve((spanish_or_portuguese, None)).source)
        self.assertEqual("uncertain", resolve(("Він був там, і вона його бачила, але не сказала ні слова.", None)).source)
        belarusian = "Гэта быў вельмі ціхі вечар, і мы не хацелі ісці дадому, таму што яна ўсё яшчэ чакала."
        self.assertEqual("uncertain", resolve((belarusian, None)).source)
        self.assertEqual("russian", resolve(("Он был там, и она его видела, но не сказала ни слова. Мы ждали её.", None)).dataset_language)

    def test_a_dataset_in_one_wrapping_folder_is_read_like_the_trainer_reads_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_dataset_zip(Path(folder, "voice.zip"), get_rows((JAPANESE, "ja")), wrapper="reader/")
            self.assertEqual("japanese", vl.resolve_dataset_language(path).training_language)
            train = Path(folder, "extracted", "train")
            train.mkdir(parents=True)
            (train.parent / "metadata.jsonl").write_text(json.dumps({"text": ENGLISH, "language": "en"}))
            (train / "metadata.jsonl").write_text(json.dumps({"text": GERMAN, "language": "de"}))
            self.assertEqual("german", vl.resolve_dataset_language(train.parent).training_language)


    def test_neighbours_the_detector_mistakes_for_each_other_are_never_guessed(self):
        catalan = "Tots els homes del poble treballaven a les mines des que eren molt joves."
        self.assertEqual("uncertain", resolve(*[(catalan, None)] * 4).source)
        french_looking = "Les dones que vivien a les cases del port cantaven les cançons que havien après de les àvies."
        self.assertEqual("french", vl._detect_language("\n".join([french_looking] * 4))[0])
        for text in (catalan, french_looking):
            answer = resolve(*[(text, "ca")] * 4)
            self.assertEqual(("recorded", "ca", "auto"),
                             (answer.source, answer.dataset_language, answer.training_language), "a right label")
        cantonese = "佢哋話這個地方冇人嚟，我哋唔知點解。"
        self.assertEqual("uncertain", resolve((cantonese, None)).source)

    def test_an_archive_nobody_can_read_does_not_break_the_page(self):
        lab = LanguageLab(self)
        write_dataset_zip(lab.zips / "good" / "book.zip", get_rows((GERMAN, "de")))
        path = write_dataset_zip(lab.zips / "locked" / "book.zip", get_rows((GERMAN, "de")))
        data = bytearray(path.read_bytes())
        for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):  # the flag of an encrypted member
            start = data.find(signature)
            while start != -1:
                data[start + offset] |= 1
                start = data.find(signature, start + 4)
        path.write_bytes(data)
        with self.assertRaises(ValueError):
            vl.resolve_dataset_language(path)
        self.assertEqual(["good/book.zip"], [row["dataset"] for row in lab.inspect(dedup=True)["datasets"]])
        self.assertEqual({"german": 1}, lab.get_preflight(stages=["dedup", "train"])["languages"]["summary"])


class ChoiceTests(unittest.TestCase):
    @given(dataset=st.sampled_from(["german", "missing", "unsure", "wrong"]),
           choice=st.sampled_from([None, "japanese", "auto"]), override=st.sampled_from([None, "french", "auto"]),
           fallback=st.sampled_from([None, "korean", "auto"]))
    @example(dataset="german", choice=None, override=None, fallback="korean")  # High 1: hit every narrator
    @example(dataset="unsure", choice="japanese", override="french", fallback="korean")
    def test_the_nearest_choice_wins_and_a_fallback_never_changes_a_known_language(self, dataset, choice, override, fallback):
        text, label, own = {"german": (GERMAN, "de", "german"), "missing": (GERMAN, None, "german"),
                            "unsure": (UNCLEAR, None, None), "wrong": (GERMAN, "en", None)}[dataset]
        with tempfile.TemporaryDirectory() as folder:
            path = write_dataset_zip(Path(folder, "voice.zip"), get_rows((text, label)))
            choices = {"other.zip": "russian", **({"voice.zip": choice} if choice else {})}
            answer = vl.resolve_dataset_language(path, choices=choices, override=override, fallback=fallback)
        wanted = choice or override or (None if own else fallback)
        if wanted is None:
            self.assertEqual(own, answer.training_language)
        else:
            self.assertEqual((wanted, own if wanted == "auto" else wanted),
                             (answer.training_language, answer.dataset_language))

    def test_command_line_choices_are_checked_before_anything_is_trained(self):
        lab = LanguageLab(self)
        write_dataset_zip(lab.zips / "reader" / "book.zip", get_rows((GERMAN, "de")))
        lab.dedup()
        for option, message in (("--language_for=reader/other.zip=ja", "names no dataset in --zips_dir: reader/other.zip"),
                                ("--language_for=book.zip", "needs NAME=LANGUAGE"),
                                ("--language_for=reader/book.zip=klingon", "Unsupported training language"),
                                ("--language=klingon", "Unsupported training language")):
            with self.subTest(option=option):
                self.assertEqual(1, lab.run_batch(option))
                self.assertIn(message, lab.output)
                self.assertFalse(lab.manifest.exists())
        name = get_deduped_zip_name("reader", "book.zip")
        self.assertEqual(0, lab.run_batch(f"--language_for={name}=ja", "--dry_run"))
        self.assertIn("(language: japanese)", lab.output)
        self.assertEqual(0, lab.run_batch(f"--language_for={name}=ja"))
        voice, = lab.get_voices().values()
        self.assertEqual("japanese", voice["language"])
        # The voice exists now. Another language needs a new training, and the log says how to get it.
        self.assertEqual(0, lab.run_batch(f"--language_for={name}=fr"))
        self.assertIn("trained as japanese. Delete it first to train it as french", lab.output)
        self.assertEqual(0, lab.run_batch("--fallback_language=fr"))
        self.assertNotIn("Delete it first", lab.output)

    def test_the_page_cannot_send_a_choice_that_would_do_nothing(self):
        lab = LanguageLab(self)
        for name in ("done", "fresh"):
            write_dataset_zip(lab.zips / name / "book.zip", get_rows((GERMAN, "de")))
        lab.dedup()
        lab.add_finished_voice("done/book.zip", language="english")
        report = lab.get_preflight(stages=["dedup", "train"], dataset_languages={"done/book.zip": "german", "gone/book.zip": "german"})
        self.assertEqual(["language_choice_unknown", "language_choice_trained"], [item["code"] for item in report["blockers"]])
        self.assertIn("gone/book.zip", report["blockers"][0]["message"])
        self.assertIn("done/book.zip already has a voice, trained as english", report["blockers"][1]["message"])
        same = lab.get_preflight(stages=["dedup", "train"], dataset_languages={"done/book.zip": "english"})
        self.assertTrue(same["ready"], same["blockers"])
        refused = lab.client.post("/api/voicelab/preflight", json={"stages": ["train"], "dataset_languages": {"fresh/book.zip": "klingon"}})
        self.assertEqual(422, refused.status_code)

    def test_a_dataset_that_changed_after_the_check_is_checked_again(self):
        lab = LanguageLab(self)
        path = write_dataset_zip(lab.zips / "reader" / "book.zip", get_rows((POLISH, "pl")))
        lab.dedup()
        before = lab.get_preflight()
        self.assertEqual(before["preflight_id"], lab.get_preflight()["preflight_id"])
        with patch.object(voicelab_router, "resolve_dataset_language",
                          return_value=vl.DatasetLanguageResolution("cs", "auto", "recorded")):
            self.assertNotEqual(before["preflight_id"], lab.get_preflight()["preflight_id"])
        self.assertTrue(path.exists())

    def test_the_run_history_keeps_counts_and_no_dataset_names(self):
        lab = LanguageLab(self)
        write_dataset_zip(lab.zips / "Secret Reader" / "book.zip", get_rows((UNCLEAR, None)))
        body = {"stages": ["dedup", "train"], "device": "cpu", "dataset_languages": {"Secret Reader/book.zip": "german"}}
        report = lab.get_preflight(**body)
        saved = []
        with patch.object(voicelab_router, "check_global_gpu_lock"), \
             patch_family((core, voicelab_router), "claim_gpu_task") as claim, \
             patch.object(voicelab_router, "schedule_claimed_background_task",
                          lambda tasks, _name, _run, _task, work, **_options: tasks.add_task(work)), \
             patch.object(voicelab_router, "_revalidate_voicelab_runtime", return_value=None), \
             patch.object(voicelab_router, "_init_task_log", return_value=None), \
             patch.object(voicelab_router, "_stream_subprocess_to_logs", return_value=(0, [])), \
             patch.object(voicelab_router, "_persist_voicelab_run", side_effect=lambda _run, update: saved.append(json.dumps(update))):
            started = lab.client.post("/api/voicelab/start", json={**body, "preflight_id": report["preflight_id"]})
        self.assertEqual(200, started.status_code, started.text)
        claim.assert_not_called()
        self.assertIn('"languages": {"german": 1}', "".join(saved))
        self.assertNotIn("Secret", "".join(saved))


class MergedVoiceTests(unittest.TestCase):
    """Dedup merges volumes of one speaker. Each volume had its own row on the page."""

    def merge(self, *volumes):
        lab = LanguageLab(self)
        for index, lines in enumerate(volumes, 1):
            write_dataset_zip(lab.zips / "reader" / f"vol{index}.zip", get_rows(*lines), level=index / 10)
        lab.dedup(clusters=[list(range(len(volumes)))])
        merged, = (lab.zips / "_deduped").glob("*.zip")
        self.assertEqual([f"reader/vol{index}.zip" for index in range(1, len(volumes) + 1)],
                         sorted(vl.get_merged_source_labels(merged)))
        return lab, merged

    def test_a_short_volume_follows_the_others(self):
        _lab, merged = self.merge([(GERMAN, "de")] * 4, [(UNCLEAR, None)])
        self.assertEqual(("german", "german"), self.get_pair(merged))

    @staticmethod
    def get_pair(merged, **options):
        answer = vl.resolve_dataset_language(merged, **options)
        return (answer.dataset_language, answer.training_language) if answer.is_resolved else answer.source

    def test_a_choice_for_a_volume_counts_and_never_changes_the_others(self):
        lab, merged = self.merge([(GERMAN, "de")] * 4, [(ENGLISH, "ja")] * 2)
        self.assertEqual("contradicted", self.get_pair(merged))
        self.assertIn("reader/vol2.zip", vl.resolve_dataset_language(merged).reason)
        self.assertEqual(("german", "german"), self.get_pair(merged, choices={"reader/vol2.zip": "german"}))
        self.assertEqual(("german", "german"), self.get_pair(merged, fallback="german"))
        # One voice cannot be trained in two languages: ask, and name both volumes.
        self.assertEqual("conflict", self.get_pair(merged, choices={"reader/vol2.zip": "english"}))
        reason = vl.resolve_dataset_language(merged, choices={"reader/vol2.zip": "english"}).reason
        self.assertIn("reader/vol1.zip (german), reader/vol2.zip (english)", reason)
        both = {"reader/vol1.zip": "auto", "reader/vol2.zip": "auto"}
        self.assertEqual((None, "auto"), self.get_pair(merged, choices=both), "no token for either is an answer")
        self.assertEqual((None, "auto"), self.get_pair(merged, override="auto"))
        self.assertEqual(1, lab.run_batch("--language_for=reader/vol2.zip=english"))
        self.assertIn("reader/vol1.zip (german)", lab.output)
        self.assertEqual({}, lab.get_voices())
        self.assertEqual(0, lab.run_batch("--language_for=reader/vol2.zip=german"))
        self.assertEqual(["german"], [voice["language"] for voice in lab.get_voices().values()])
        # The page lists the volumes. Both belong to the finished voice now.
        self.assertEqual({"reader/vol1.zip": ("trained", "german"), "reader/vol2.zip": ("trained", "german")},
                         {row["dataset"]: (row["source"], row["training_language"])
                          for row in lab.inspect(dedup=True)["datasets"]})

    def test_a_volume_too_small_to_change_the_voice_is_named(self):
        lab, merged = self.merge([(GERMAN, "de")] * 40, [(UNCLEAR, None)])
        answer = vl.resolve_dataset_language(merged, choices={"reader/vol2.zip": "french"})
        self.assertEqual(("german", "german"), (answer.dataset_language, answer.training_language))
        self.assertIn("reader/vol2.zip (french)", answer.reason)
        self.assertEqual(0, lab.run_batch("--language_for=reader/vol2.zip=french"))
        self.assertIn("reader/vol2.zip (french) is too small", lab.output)

    def test_a_choice_for_the_merged_file_itself_beats_its_volumes(self):
        _lab, merged = self.merge([(GERMAN, "de")], [(ENGLISH, "en")])
        self.assertEqual("conflict", self.get_pair(merged))
        self.assertEqual(("french", "french"), self.get_pair(merged, choices={merged.name: "french"}))

    def test_volumes_from_windows_have_the_name_the_page_shows(self):
        manifest = {"sources": [{"path": r"D:\Voices\Reader\vol 1.zip"}, {"path": r"\\nas\voices\Reader\vol 2.zip"},
                                {"path": "/srv/zips/Reader/vol 3.zip"}, {"path": 7}, "damaged"]}
        self.assertEqual(["Reader/vol 1.zip", "Reader/vol 2.zip", "Reader/vol 3.zip"], vl._get_merged_sources(manifest))


class FinishedVoiceTests(unittest.TestCase):
    def test_a_finished_voice_keeps_the_language_it_was_trained_in(self):
        with tempfile.TemporaryDirectory() as folder:
            meta = Path(folder, "training_meta.json")
            for recorded, entry, expected in (
                (None, None, ("english", "english")),  # before April 2026 the trainer knew only English
                ({}, {"language": "japanese"}, ("japanese", "japanese")),
                ({"language": "german"}, {"language": "japanese"}, ("german", "german")),
                ({"language": "auto", "dataset_language": "pl"}, None, ("pl", "auto")),
                ({"language": "auto"}, None, (None, "auto")),
                ({"language": "English", "ref_sample_text": JAPANESE}, None, ("english", "english")),
                ("damaged", {"language": "korean"}, ("korean", "korean")),
            ):
                with self.subTest(recorded=recorded, entry=entry):
                    meta.write_text(recorded if isinstance(recorded, str) else json.dumps(recorded), encoding="utf-8")
                    voice = vl.resolve_adapter_language(folder, entry)
                    self.assertEqual((*expected, "trained"), (voice.dataset_language, voice.training_language, voice.source))

    def test_a_voice_that_is_not_registered_yet_counts_as_trained(self):
        if not CAN_RESUME:
            self.skipTest("batch_train_lora.py recovers registrations on Linux and macOS")
        lab = LanguageLab(self)
        write_dataset_zip(lab.zips / "reader" / "book.zip", get_rows((POLISH, "pl")))
        lab.dedup()
        with patch.object(lab.batch, "save_batch_registration_entry", side_effect=KeyboardInterrupt):
            self.assertEqual("interrupted", lab.run_batch())
        self.assertFalse(lab.manifest.exists() and json.loads(lab.manifest.read_text(encoding="utf-8")))
        row, = lab.inspect(dedup=True)["datasets"]
        self.assertEqual(("trained", "pl", "auto"), (row["source"], row["dataset_language"], row["training_language"]))
        self.assertEqual(0, lab.run_batch("--language=german"))
        self.assertIn("RECOVER registration", lab.output)
        self.assertIn("trained as auto. Delete it first to train it as german", lab.output)
        for voice in (*lab.get_voices().values(), *json.loads(lab.manifest.read_text(encoding="utf-8"))):
            self.assertEqual(("pl", "auto"), (voice["dataset_language"], voice["language"]))

    def test_an_interrupted_training_follows_the_choice_of_the_new_run(self):
        if not CAN_RESUME:
            self.skipTest("batch_train_lora.py retries interrupted runs on Linux and macOS")
        lab = LanguageLab(self)
        for name, line in (("first", (UNCLEAR, None)), ("second", (GERMAN, "de"))):
            write_dataset_zip(lab.zips / name / "book.zip", get_rows(line))
        lab.dedup()
        lab.crash = {lab.get_dataset_id("first/book.zip")}
        self.assertEqual("interrupted", lab.run_batch("--fallback_language=english"))
        self.assertEqual(["uncertain", "recorded"], [row["source"] for row in lab.inspect(dedup=True)["datasets"]])
        lab.crash.clear()
        report, code = lab.run_page(stages=["dedup", "train"], dataset_languages={"first/book.zip": "japanese"})
        self.assertEqual((True, 0), (report["ready"], code), lab.output)
        self.assertIn("RETRY incomplete training", lab.output)
        self.assertEqual({"japanese", "german"}, {voice["language"] for voice in lab.get_voices().values()})

    @use_private_cpu_fixture_lock()
    def test_previews_and_tests_leave_the_loaded_engine_alone(self):
        lab = LanguageLab(self)
        for name, language in (("english", "english"), ("japanese", "japanese")):
            lab.add_finished_voice(f"{name}/book.zip", language=language)
        japanese = lab.get_voices()[lab.get_dataset_id("japanese/book.zip")]["id"]
        old = lab.models / japanese / "preview_sample.wav"  # main made it: English words
        old.write_bytes(b"RIFF old preview")
        engine = lab._build_engine()
        with patch.object(lora_router.project_manager, "get_engine", lambda: engine):
            self.assertIsNone(lab.get_voices()[lab.get_dataset_id("japanese/book.zip")]["preview_audio_url"])
            self.assertEqual(("Japanese", vl.PROBES_BY_LANGUAGE["japanese"][0][1]), lab.preview(japanese))
            self.assertEqual("cached", lab.preview(japanese))
            listed = lab.get_voices()[lab.get_dataset_id("japanese/book.zip")]["preview_audio_url"]
            self.assertTrue(listed.endswith("/preview_sample_japanese.wav"), listed)
            self.assertEqual("English", engine._language)
            # "Test voice" speaks the user's own sentence with the language from Setup, as a book does.
            lab.spoken.clear()
            with patch_family((core, lora_router, pursena_lora_serving), "claim_gpu_task",
                              wraps=core.claim_gpu_task) as claim:
                tested = lab.client.post("/api/lora/test", json={"adapter_id": japanese, "text": "Hello."})
            self.assertEqual(200, tested.status_code, tested.text)
            claim.assert_called_once_with("lora_test")
            self.assertEqual([(japanese, "English", "Hello.")], lab.spoken)
        self.assertEqual(b"RIFF old preview", old.read_bytes())

    def test_an_engine_in_another_language_shares_the_loaded_model(self):
        class Engine:
            def __init__(self):
                self._language, self._model = "English", None

            def load(self):
                self._model = object()
                return self._language

        engine = Engine()
        spoken = pursena_lora_serving._get_engine_in_language(engine, "Japanese")
        self.assertEqual("Japanese", spoken.load())
        self.assertIsNotNone(engine._model)
        self.assertIs(engine._model, spoken._model)
        self.assertEqual("English", engine._language)
        self.assertIs(engine, pursena_lora_serving._get_engine_in_language(engine, "English"))
        engine.__dict__["_language"] = "German"  # Setup changed meanwhile
        self.assertEqual("Japanese", spoken._language)


class EvaluationTests(unittest.TestCase):
    def test_each_language_loads_the_model_once(self):
        lab = LanguageLab(self)
        for index, language in enumerate(("japanese", "english", "german", "japanese", "english", "german")):
            lab.add_finished_voice(f"voice{index}/book.zip", language=language)
        lab.evaluate()
        self.assertEqual(["English", "German", "Japanese"], lab.engines)
        self.assertEqual(12, len(lab.spoken))
        order = [row["id"] for row in json.loads(lab.manifest.read_text(encoding="utf-8"))]
        self.assertEqual(sorted(order), order, "the list of voices keeps its order")

    def test_the_old_model_is_gone_before_the_next_language_loads(self):
        lab = LanguageLab(self)
        for language in ("english", "german", "japanese"):
            lab.add_finished_voice(f"{language}/book.zip", language=language)
        built, still_loaded, build = [], [], lab._build_engine

        def build_with_a_cycle(config=None):
            still_loaded.append(sum(engine() is not None for engine in built))
            engine = build(config)
            engine.itself = engine  # real models hold such cycles, so losing the last name is not enough
            built.append(weakref.ref(engine))
            return engine

        with patch.object(lab, "_build_engine", build_with_a_cycle):
            lab.evaluate()
        self.assertEqual([0, 0, 0], still_loaded)

    @use_private_cpu_fixture_lock()
    def test_a_better_checkpoint_is_tested_in_the_voices_language_and_can_be_promoted(self):
        for language, setup in (("japanese", "English"), ("japanese", "Auto"), ("english", "Japanese")):
            with self.subTest(language=language, setup=setup):
                lab = LanguageLab(self, setup_language=setup)
                adapter_id = lab.add_finished_voice("reader/book.zip", language=language)
                candidate = lab.models / adapter_id / "candidates" / "epoch_002"
                write_test_serving_adapter(candidate, 2.0)
                for folder in (candidate, lab.models / adapter_id):
                    (folder / "README.md").write_text("fixture", encoding="utf-8")
                rows = json.loads(lab.manifest.read_text(encoding="utf-8"))
                rows[0]["evaluation_candidates"] = [{"id": "epoch_002"}]
                lab.manifest.write_text(json.dumps(rows), encoding="utf-8")
                with patch.object(lab.evaluation, "get_speaker_similarity", side_effect=[.8, .8, .95, .95]):
                    lab.evaluate()
                sentences = [text for _name, text in vl.PROBES_BY_LANGUAGE[language]]
                self.assertEqual([(language.capitalize(), text) for text in [*sentences, *sentences]],
                                 [(engine, text) for _voice, engine, text in lab.spoken])
                lora_router.project_manager.engine = lab._build_engine()
                summary = lab.get_voices()[lab.get_dataset_id("reader/book.zip")]["candidate_summary"]
                self.assertEqual("mode_matched", summary["evidence_state"], summary)
                compared = lab.client.get(f"/api/lora/models/{adapter_id}/comparison")
                self.assertEqual(200, compared.status_code, compared.text)
                with patch_family((core, lora_router, pursena_lora_serving), "claim_gpu_task",
                                  wraps=core.claim_gpu_task) as claim:
                    promoted = lab.client.post(f"/api/lora/models/{adapter_id}/promote",
                                               json={"expected_candidate_id": "epoch_002"})
                self.assertEqual(200, promoted.status_code, promoted.text)
                claim.assert_called_once_with("lora_training")

    def test_earlier_english_results_stay_and_other_changes_are_explained(self):
        lab = LanguageLab(self, setup_language="Auto")
        lab.add_finished_voice("old/book.zip")  # no record of a language
        voice, = lab.get_voices().values()
        first, = lab.evaluate().values()
        self.assertEqual("Auto", first["synthesis_settings"]["language"], "main tested it like this")
        self.assertEqual([], next(iter(lab.evaluate().values()))["spoken"], "an earlier result is not made again")
        self.assertTrue(first["score_comparability"]["comparable_with_prior_english_evaluations"])

        def summarize(language):
            settings = lora_evidence.get_tts_model_settings({"tts": {"language": language}})
            return pursena_lora_promotion._get_candidate_summary(
                voice, str(lab.models / voice["id"]), settings, dict(first["evidence"].get("serving_identity") or {}))

        for setup, reason in (("Auto", None), ("Japanese", "evaluated with TTS Language Auto. It is now tested in English")):
            with self.subTest(setup=setup):
                lab.set_setup_language(setup)
                text = str(summarize(setup)["evidence_reason"])
                self.assertEqual(reason is not None, "now tested in" in text, text)
                self.assertIn(reason or "", text)

    def test_the_reason_for_an_old_result_names_the_setting_that_changed_it(self):
        lab = LanguageLab(self, setup_language="Auto")
        earlier = {"synthesis_settings": {"language": "English"}}
        settings = lora_evidence.get_tts_model_settings(json.loads(lab.config.read_text(encoding="utf-8")))
        reason = vl.get_changed_language_reason(earlier, settings)
        self.assertIn("now tested with TTS Language Auto.", reason)
        self.assertNotIn("trained in", reason, "the voice was trained in English, not in Auto")

    def test_a_not_tested_voice_is_looked_at_again_after_new_training(self):
        lab = LanguageLab(self)
        adapter_id = lab.add_finished_voice("polish/book.zip", language="auto", dataset_language="pl")
        first = lab.evaluate()[adapter_id]
        self.assertEqual(first["evaluated_at"], lab.evaluate()[adapter_id]["evaluated_at"])
        meta = json.loads((lab.models / adapter_id / "training_meta.json").read_text(encoding="utf-8"))
        write_test_serving_adapter(lab.models / adapter_id, 2.0)
        new = json.loads((lab.models / adapter_id / "training_meta.json").read_text(encoding="utf-8"))
        (lab.models / adapter_id / "training_meta.json").write_text(json.dumps({**meta, **new}), encoding="utf-8")
        self.assertNotEqual(first["evaluated_at"], lab.evaluate()[adapter_id]["evaluated_at"])


class TrainerTests(unittest.TestCase):
    def get_arguments(self, *options, rows):
        with patch.object(sys, "argv", ["train_lora.py", "--data_dir", "data", "--output_dir", "out", *options]):
            return train_lora.get_language_arguments(train_lora.parse_args(), rows)

    def test_the_trainer_started_by_hand_reads_the_dataset_or_stops(self):
        for lines, options, expected in (
            ([(GERMAN, "de")], (), ("german", "german")), ([(POLISH, "pl")], (), ("auto", "pl")),
            ([(POLISH, "pl")], ("--language", "auto"), ("auto", "pl")),
            ([(UNCLEAR, None)], ("--language", "ja"), ("japanese", "japanese")),
            ([(UNCLEAR, None)], ("--language", "auto", "--dataset_language", "pl"), ("auto", "pl")),
        ):
            with self.subTest(lines=lines, options=options):
                args = self.get_arguments(*options, rows=get_rows(*lines))
                self.assertEqual(expected, (args.language, args.dataset_language))
        with patch("builtins.print") as printed, self.assertRaises(SystemExit) as stopped:
            self.get_arguments(rows=get_rows((UNCLEAR, None)))
        self.assertEqual(1, stopped.exception.code)
        self.assertIn("--language", printed.call_args.args[0])

    def test_the_training_tab_registers_a_voice_with_its_language(self):
        lab = LanguageLab(self)
        for name, line in (("polish", (POLISH, "pl")), ("german", (GERMAN, "de"))):
            folder = lab.datasets / name
            folder.mkdir()
            (folder / "metadata.jsonl").write_text(
                "\n".join(json.dumps(row) for row in get_rows(line)), encoding="utf-8")
            lab.train_on_training_tab(name)
        rows = json.loads(lab.manifest.read_text(encoding="utf-8"))
        self.assertEqual([("auto", "pl"), ("german", None)],
                         [(row["language"], row.get("dataset_language")) for row in rows])

    def test_unreadable_metadata_needs_a_choice_and_keeps_it(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "metadata.jsonl").write_text("{broken", encoding="utf-8")
            request = SimpleNamespace(dataset_id="voice", language="german")
            self.assertEqual("german", lora_router._get_training_language(request, folder))
            request.language = None
            with self.assertRaises(lora_router.AppError):
                lora_router._get_training_language(request, folder)


if __name__ == "__main__":
    unittest.main()
