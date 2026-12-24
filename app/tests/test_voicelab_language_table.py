"""One table: dataset x choice x place -> the language trained, tested, previewed and shown (#3857)."""

import unittest

import core
from routers import lora as lora_router
import voicelab_language as vl
from voicelab_settings import get_deduped_zip_name
from tests.voicelab_language_support import (CAN_RESUME, ENGLISH, GERMAN, JAPANESE, POLISH, UNCLEAR, LanguageLab,
                                             get_rows, write_dataset_zip)

# A language is written as (language of the voice, language the model is told).
EN, DE, JA, PL = ("english", "english"), ("german", "german"), ("japanese", "japanese"), ("pl", "auto")
UNKNOWN = (None, "auto")

# dataset -> (metadata, its own language or the kind of question, its language when only the token is left out)
DATASETS = {
    "english": (get_rows((ENGLISH, "en"), (ENGLISH, "en")), EN, ("english", "auto")),
    "german": (get_rows((GERMAN, "de"), (GERMAN, "de")), DE, ("german", "auto")),
    "polish": (get_rows((POLISH, "pl"), (POLISH, "pl")), PL, PL),
    "missing": (get_rows((GERMAN, None), (GERMAN, None)), DE, ("german", "auto")),
    "foreign_line": (get_rows(*[(ENGLISH, "en")] * 40, (JAPANESE, "ja")), EN, ("english", "auto")),
    "unsure": (get_rows((UNCLEAR, None)), "uncertain", UNKNOWN),
    "different": (get_rows((ENGLISH, "en"), (JAPANESE, "ja")), "conflict", UNKNOWN),
    "unknown_name": (get_rows((ENGLISH, "klingon")), "unknown_name", UNKNOWN),
    "contradicted": (get_rows((GERMAN, "en"), (GERMAN, "en")), "contradicted", UNKNOWN),
}
# What an earlier run left behind. A retry starts from zero, so it follows the dataset like a new run.
STATES = {
    "new": DATASETS,
    "trained": ("german", "unsure", "contradicted"),
    **({"half_main": ("german", "polish", "unsure"), "half_here": ("german", "unsure")} if CAN_RESUME else {}),
}
SOURCES = {f"{state}_{name}/book.zip": (state, name) for state, names in STATES.items() for name in names}
ASKED = {source for source, (state, name) in SOURCES.items()
         if state != "trained" and isinstance(DATASETS[name][1], str)}
# Datasets the user picks out one by one; every other dataset has to stay as it is.
PICKED = {source for source, (state, name) in SOURCES.items()
          if state != "trained" and name in ("german", "polish", "unsure", "contradicted")}


def get_deduped_name(source):
    return get_deduped_zip_name(*source.split("/"))


def get_expected(source, choice, language):
    """Return the voice the table promises, or the kind of question the user is asked."""
    state, name = SOURCES[source]
    _rows, own, without_token = DATASETS[name]
    if state == "trained":
        return EN  # main trained every voice in English; it stays that until the user deletes it
    is_chosen = {"none": False, "unknown": isinstance(own, str), "one": source in PICKED or isinstance(own, str),
                 "all": True}[choice]
    if not is_chosen:
        return own
    return without_token if language == "auto" else (language, language)


class LanguageTableTests(unittest.TestCase):
    maxDiff = None

    def build_lab(self, setup_language):
        lab = LanguageLab(self, setup_language=setup_language)
        for source, (_state, name) in SOURCES.items():
            write_dataset_zip(lab.zips / source, DATASETS[name][0])
        return lab

    def add_history(self, lab):
        for source, (state, _name) in SOURCES.items():
            if state == "trained":
                lab.add_finished_voice(source, language="english")
            elif state == "half_main":
                lab.add_interrupted_run(source)
            elif state == "half_here":
                lab.add_interrupted_run(source, language="english")  # an early version of this change

    def check_voice(self, lab, adapter_id, expected, evaluation, setup_language):
        """A finished voice is tested and previewed in the language it was trained in."""
        spoken, token = expected
        engine_language = "Auto" if expected == EN and setup_language == "Auto" else token.capitalize()
        probes = vl.PROBES_BY_LANGUAGE.get(spoken)
        tested = [(engine_language, text) for _name, text in probes or ()]
        self.assertEqual(tested, evaluation["spoken"], adapter_id)
        self.assertEqual("pass" if probes else "not_tested", evaluation["status"], adapter_id)
        self.assertEqual(spoken or "unknown", evaluation["language"], adapter_id)
        preview_language, sentence = lab.preview(adapter_id)
        self.assertEqual(engine_language, preview_language, adapter_id)
        if spoken == "english":
            self.assertEqual(lora_router.LORA_PREVIEW_TEXT, sentence)
        elif probes:
            self.assertEqual(probes[0][1], sentence)
        else:  # no sentence of our own: what the narrator says in the voice's sample
            self.assertIn(sentence, {row["text"] for rows, *_rest in DATASETS.values() for row in rows})

    def check_run(self, lab, choice, language, setup_language, *, asked=()):
        """Compare every voice of a finished run with the table."""
        voices = lab.get_voices()
        self.assertEqual({lab.get_dataset_id(source) for source in set(SOURCES) - set(asked)}, set(voices))
        results = lab.evaluate()
        for source in set(SOURCES) - set(asked):
            with self.subTest(dataset=source, choice=choice, language=language):
                expected = get_expected(source, choice, language)
                voice = voices[lab.get_dataset_id(source)]
                self.assertEqual(expected, (voice["dataset_language"], voice["language"]))
                self.check_voice(lab, voice["id"], expected, results[voice["id"]], setup_language)

    def check_page(self, languages, choice, language, name_of):
        """The page's list says for each dataset what the run is going to do."""
        shown = {item["dataset"]: item for item in languages["datasets"]}
        self.assertEqual({name_of(source) for source in SOURCES}, set(shown))
        for source in SOURCES:
            item, expected = shown[name_of(source)], get_expected(source, choice, language)
            with self.subTest(dataset=source, choice=choice, language=language):
                if isinstance(expected, str):
                    self.assertEqual((None, None, expected),
                                     (item["dataset_language"], item["training_language"], item["source"]))
                else:
                    self.assertEqual(expected, (item["dataset_language"], item["training_language"]))
        self.assertEqual({name_of(source) for source in ASKED} if choice == "none" else set(),
                         {item["dataset"] for item in languages["uncertain"]})

    def run_voice_lab(self, stages, choice, language, setup_language):
        lab = self.build_lab(setup_language)
        name_of = str if "dedup" in stages else get_deduped_name
        lab.dedup()  # by the earlier run that left the voices and the interrupted trainings
        self.add_history(lab)
        self.check_page(lab.inspect(dedup="dedup" in stages), "none", None, name_of)
        body = {}
        if choice in ("unknown", "one"):
            body["language"] = language
        if choice == "one":
            body["dataset_languages"] = {name_of(source): language for source in PICKED}
        report, code = lab.run_page(stages=stages, **body)
        self.check_page(report["languages"], choice, language, name_of)
        if choice == "none":
            self.assertFalse(report["ready"])
            self.assertEqual(["language_uncertain"], [item["code"] for item in report["blockers"]])
            self.assertIsNone(code, "nothing may be trained while a question is open")
            return
        self.assertEqual(0, code, lab.output)
        self.check_run(lab, choice, language, setup_language)

    def test_whole_run_without_a_choice_asks_and_trains_nothing(self):
        self.run_voice_lab(["dedup", "train"], "none", None, "English")

    def test_whole_run_with_a_language_for_the_unknown_ones(self):
        self.run_voice_lab(["dedup", "train"], "unknown", "japanese", "Auto")

    def test_whole_run_with_auto_for_single_datasets(self):
        self.run_voice_lab(["dedup", "train"], "one", "auto", "English")

    def test_train_stage_without_a_choice_asks_and_trains_nothing(self):
        self.run_voice_lab(["train"], "none", None, "English")

    def test_train_stage_with_auto_for_the_unknown_ones(self):
        self.run_voice_lab(["train"], "unknown", "auto", "English")

    def test_train_stage_with_a_language_for_single_datasets(self):
        self.run_voice_lab(["train"], "one", "japanese", "Japanese")

    def run_command_line(self, choice, language, *options):
        lab = self.build_lab("English")
        lab.dedup()
        self.add_history(lab)
        code = lab.run_batch(*options)
        asked = ASKED if choice == "none" else set()
        self.assertEqual(1 if asked else 0, code, lab.output)
        for source in asked:  # not trained, and the message says which one and what to do
            self.assertIn(f'--language_for "{get_deduped_name(source)}=', lab.output)
        self.check_run(lab, choice, language, "English", asked=asked)

    def test_command_line_without_a_choice(self):
        self.run_command_line("none", None)

    def test_command_line_with_a_language_for_the_unknown_ones(self):
        self.run_command_line("unknown", "japanese", "--fallback_language", "Japanese")

    def test_command_line_with_a_language_for_single_datasets(self):
        self.run_command_line("one", "japanese", "--fallback_language", "ja",
                              *(f"--language_for={source}=ja" for source in PICKED))

    def test_command_line_with_one_language_for_every_dataset(self):
        self.run_command_line("all", "japanese", "--language", "japanese")

    def test_command_line_with_auto_for_every_dataset(self):
        self.run_command_line("all", "auto", "--language", "auto")

    def test_training_tab_and_api(self):
        for language in (None, "japanese", "auto"):
            lab = LanguageLab(self)
            trained = {}
            for name, (rows, own, without_token) in DATASETS.items():
                archive = write_dataset_zip(lab.root / f"{name}.zip", rows)
                uploaded = lab.client.post("/api/lora/upload_dataset",
                                           files={"file": (archive.name, archive.read_bytes(), "application/zip")})
                self.assertEqual(200, uploaded.status_code, uploaded.text)
                listed = next(item for item in lab.client.get("/api/lora/datasets").json() if item["dataset_id"] == name)
                with self.subTest(dataset=name, language=language):
                    shown = (own, None, None) if isinstance(own, str) else (listed["language_source"], *own)
                    for item in (uploaded.json(), listed):
                        self.assertEqual(shown, (item["language_source"], item["language"], item["training_language"]))
                    body = {} if language is None else {"language": language}
                    expected = own if language is None else without_token if language == "auto" else JA
                    if isinstance(expected, str):  # the API refuses without a word of English
                        with self.assertRaises(core.AppError) as refused:
                            lab.train_on_training_tab(name, **body)
                        self.assertEqual((400, "error.lora.language_needed", {"dataset": name}),
                                         (refused.exception.status_code, refused.exception.message_key,
                                          refused.exception.message_values))
                        self.assertNotIn(name, lab.get_voices())
                        continue
                    adapter_id = lab.train_on_training_tab(name, **body)
                    voice = lab.get_voices()[name]
                    self.assertEqual(expected, (voice["dataset_language"], voice["language"]))
                    trained[adapter_id] = expected
            results = lab.evaluate()
            for adapter_id, expected in trained.items():
                with self.subTest(voice=adapter_id, language=language):
                    self.check_voice(lab, adapter_id, expected, results[adapter_id], "English")


if __name__ == "__main__":
    unittest.main()
