"""#3413: saved names that differ only by case or accent are one person.

Owner's rule (2026-12-17). One voice under both names is fine. Two voices are
refused with an error that names both entries, before any paid or long work, and
the app never picks one of them. Every path test runs the real route or the real
persona script; only the LLM, the TTS engine and the process start are replaced.
All names are synthetic.
"""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
from contextlib import ExitStack
from tests.refactor_patch_helpers import patch_target
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

import core
from core import AppError, handle_app_error
from delivery_clips import get_delivery_clip_problems, get_delivery_clip_views
import elinalise_advanced_personas
import elinalise_persona_llm
import generate_personas as personas
from tests.refactor_patch_helpers import patch_family
from project import ProjectManager
from routers import editor, pronunciation_panel, scripts_library, voice_library, voices as voice_routes
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from speaker_traits import get_persona_state_targets, get_state_version_identity
from tests.test_batch_style_timeline import get_engine, get_torch
from tests.test_delivery_clips import NEUTRAL, SHOUT, WHISPER, alice, bind_clips, line
from tests.test_state_personas import state_script
from tests.test_support import apply_test_module_providers, get_deep_json_array
from timeline_anchors import resolve_timeline_anchors
import tts
from utils import atomic_json_write
from voice_collisions import require_one_voice_per_person


def custom(voice, **extra):
    return {"type": "custom", "voice": voice, "seed": -1, **extra}


def clone(audio, text="A plain sample.", **extra):
    return {"type": "clone", "ref_audio": audio, "ref_text": text, **extra}


def lora(adapter, **extra):
    return {"type": "lora", "adapter_id": adapter, "adapter_path": f"lora_models/{adapter}", **extra}


def ensemble(*members):
    return {"type": "ensemble", "members": list(members)}


def tied_to_second_row(line):
    """A change saved while the row `u1` was on `line`. Rows inserted since then can have moved it."""
    entry = changed_at(ERIC, line, "Ryan")
    entry["version_timeline"][0]["from_uid"] = "u1"
    return entry


def changed_at(entry, line, voice):
    """The entry speaks with another of its saved versions from `line` on."""
    return {**entry, "versions": {"older": {"type": "custom", "voice": voice}},
            "version_timeline": [{"from_index": line, "version_id": "older"}]}


RYAN, ERIC = custom("Ryan"), custom("Eric")
PAIR = {"Jose": RYAN, "JOSE": ERIC}
SAME = {"Jose": ERIC, "JOSE": ERIC}
VOICES_DIFFER = "error.voice.person_voices_differ"
CHOOSE_ONE = "error.voice.spelling_needs_voice"
CAST_SPLITS = "error.voice.cast_splits_person"


def script_rows(speakers):
    return [speaker if isinstance(speaker, dict) else {"speaker": speaker, "text": f"Yes, I know {i}."}
            for i, speaker in enumerate(speakers)]


def english(key, **values):
    catalog = json.loads((Path(core.__file__).parent / "static/i18n/ui.en.json").read_text(encoding="utf-8"))
    return catalog[key].format(**values)


def api_client(router):
    app = FastAPI()
    app.include_router(router)
    app.add_exception_handler(AppError, handle_app_error)
    return TestClient(app, raise_server_exceptions=False)


class SamePersonTests(unittest.TestCase):
    def test_only_case_and_accents_are_ignored(self):
        from voice_collisions import get_person_key
        for first, second in (
                ("Jose", "JOSE"), ("JOSÉ", "josé"), ("JOSE", "JOSÉ"), ("JOSE\u0301", "JOS\u00c9"),
                ("JOSÉ GARCÍA", "Jose Garcia"), ("IŞIK", "ışık"), ("ΝΊΚΟΣ", "Νικος"), ("ИВАН", "Ива\u0301н"),
                ("STRASSE", "Straße"), ("NARRATOR", "Narrator"), ("ANA & JOSÉ", "Ana & Jose"),
                # Nobody can see this difference, so it cannot mean a second person.
                ("JOSE", "Jo\u200bse")):
            with self.subTest(first=first, second=second):
                self.assertEqual(get_person_key(first), get_person_key(second))

    def test_every_other_difference_makes_two_people(self):
        from voice_collisions import get_person_key
        for first, second in (
                ("JOSÉ GARCIA", "JOSE LOPEZ"), ("ANNA BELL", "ANN ABELL"), ("ANNA BELL", "ANNABELL"),
                ("Mrs Harville", "Mrs. Harville"), ("O'Brien", "O\u2019Brien"), ("MAN 1", "MAN 2"),
                ("カナ", "ガナ"), ("???", "!!!")):
            with self.subTest(first=first, second=second):
                self.assertNotEqual(get_person_key(first), get_person_key(second))

    def test_a_blank_label_names_nobody(self):
        from voice_collisions import get_person_key, get_saved_spellings
        for blank in ("", "  ", None, "\u200b", "\ufe0f \ufe0f"):
            with self.subTest(blank=blank):
                self.assertFalse(get_person_key(blank))
                self.assertEqual([], get_saved_spellings({"": RYAN, "\u200b": ERIC}, blank))


class SameVoiceTests(unittest.TestCase):
    def test_only_the_setting_a_voice_renders_from_counts(self):
        from voice_collisions import is_one_voice
        design = {"type": "design", "description": "a low voice"}
        later = changed_at(ERIC, 5, "Ryan")
        for label, first, second, expected in (
                ("preset", RYAN, ERIC, False),
                ("same preset, own style and seed", custom("Ryan", seed=1, character_style="calm"),
                 custom("Ryan", seed=2, default_style="brisk", description="unused"), True),
                ("no preset name means Ryan", {"type": "custom"}, RYAN, True),
                ("no type means a preset", {"voice": "Eric"}, ERIC, True),
                ("recording", clone("a.wav"), clone("b.wav"), False),
                ("two recordings whose names differ by case", clone("a.wav"), clone("A.wav"), False),
                ("one recording, two transcripts", clone("a.wav", "One."), clone("a.wav", "Two."), True),
                ("adapter", lora("tenor"), lora("alto"), False),
                ("one adapter, unused fields differ", lora("tenor", voice="Ryan"), lora("tenor", voice=None), True),
                ("one adapter, saved by path only", lora("tenor"),
                 {"type": "lora", "adapter_path": "lora_models/tenor"}, True),
                ("one adapter, saved by id only", lora("tenor"), {"type": "lora", "adapter_id": "tenor"}, True),
                ("adapter against preset", lora("tenor"), RYAN, False),
                ("adapter with the name of a preset", lora("Ryan"), RYAN, False),
                ("design", design, {**design, "description": "a high voice"}, False),
                ("one design", design, {**design, "seed": 7}, True),
                ("choir", ensemble("ANNA", "BOB"), ensemble("ANNA", "EVE"), False),
                ("one choir in another order", ensemble("ANNA", "BOB"), ensemble("BOB", "ANNA"), True),
                ("a later version differs", ERIC, later, False),
                ("the later versions agree", later, later, True),
                ("the versions start apart", later, changed_at(ERIC, 6, "Ryan"), False),
                ("only line 0 differs", ERIC, changed_at(RYAN, 1, "Eric"), False),
                ("a version after a point the renderer skips", ERIC,
                 {**later, "version_timeline": ["x", *later["version_timeline"]]}, False),
                ("only the second change differs", ERIC,
                 {**later, "versions": {"same": ERIC, "older": RYAN},
                  "version_timeline": [{"from_index": 2, "version_id": "same"}, {"from_index": 7, "version_id": "older"}]},
                 False),
                ("damaged entry", "broken", ERIC, True),
                ("empty entry", {}, ERIC, True)):
            with self.subTest(label):
                voices = {"Jose": first, "JOSE": second}
                self.assertIs(expected, is_one_voice(voices, ["Jose", "JOSE"]))
                self.assertIs(expected, is_one_voice(voices, ["JOSE", "Jose"]))

    def test_aliases_count_as_the_voice_they_lead_to(self):
        from voice_collisions import is_one_voice
        for label, entry, expected in (
                ("to the other name", {**RYAN, "alias_of": "JOSE"}, True),
                ("to a third name with that voice", {"alias_of": "ANNA"}, True),
                ("to a third name with another voice", {"alias_of": "BOB"}, False),
                ("to a name with no entry", {"alias_of": "GHOST"}, True)):
            with self.subTest(label):
                voices = {"Jose": entry, "JOSE": ERIC, "ANNA": ERIC, "BOB": RYAN}
                self.assertIs(expected, is_one_voice(voices, ["Jose", "JOSE"]))
        # A change in the entry that the alias leads to counts too.
        changed = {"Jose": {"alias_of": "ANNA"}, "JOSE": ERIC, "ANNA": changed_at(ERIC, 5, "Ryan")}
        self.assertFalse(is_one_voice(changed, ["Jose", "JOSE"]))
        cycle = {"Jose": {"alias_of": "JOSE"}, "JOSE": {"alias_of": "Jose"}}
        self.assertTrue(is_one_voice(cycle, list(cycle)))

    def test_narrator_spellings_follow_the_renderer(self):
        # The renderer sends `Narrator` to the voice `NARRATOR` is aliased to.
        from voice_collisions import is_one_voice
        voices = {"NARRATOR": {"alias_of": "ANNA"}, "Narrator": RYAN, "ANNA": ERIC}
        self.assertTrue(is_one_voice(voices, ["NARRATOR", "Narrator"]))
        self.assertFalse(is_one_voice({"NARRATOR": ERIC, "Narrator": RYAN}, ["NARRATOR", "Narrator"]))

    def test_a_renamed_adapter_is_still_one_voice(self):
        import voice_collisions
        voices = {"Jose": lora("old_tenor"), "JOSE": lora("new_tenor")}
        with tempfile.TemporaryDirectory() as models, \
                patch.object(voice_collisions, "LORA_MODELS_DIR", models):
            manifest = Path(models, "manifest.json")
            manifest.write_text(json.dumps([{"id": "new_tenor", "previous_ids": ["old_tenor"]}]))
            self.assertTrue(voice_collisions.is_one_voice(voices, list(voices)))
            for unusable in (json.dumps([{"id": "new_tenor"}]), "{"):
                manifest.write_text(unusable)
                self.assertFalse(voice_collisions.is_one_voice(voices, list(voices)))

    def test_damage_in_another_entry_changes_nothing(self):
        from voice_collisions import is_one_voice
        for damaged in (None, "broken", [], {"version_timeline": "x"}, {"version_timeline": ["x"]},
                        {"version_timeline": [{"from_index": "x"}]}):
            with self.subTest(damaged=damaged):
                self.assertTrue(is_one_voice({**SAME, "ANNA": damaged}, ["Jose", "JOSE"]))
                self.assertFalse(is_one_voice({**PAIR, "ANNA": damaged}, ["Jose", "JOSE"]))
                later = {"ANNA": damaged, "Jose": ERIC, "JOSE": changed_at(ERIC, 5, "Ryan")}
                self.assertFalse(is_one_voice(later, ["Jose", "JOSE"]))


class MessageTests(unittest.TestCase):
    def test_labels_that_name_nobody_are_not_one_person(self):
        from voice_collisions import get_split_people
        labels = {"": RYAN, "\u200b": ERIC}
        self.assertEqual([], get_split_people(labels, labels, labels))

    def test_every_step_uses_the_words_on_the_screen(self):
        def bare(label):
            return re.split(r"[(（]", label)[0].strip(" -:：").casefold()
        for locale in ("en", "es-419", "ja", "zh-CN"):
            catalog = json.loads((Path(core.__file__).parent / f"static/i18n/ui.{locale}.json").read_text(encoding="utf-8"))
            tab = catalog["shell.nav.voices"].split(". ", 1)[1].casefold()
            cast_voice = re.sub(r" (for|para) |[の的]", "", catalog["voice.cast.target-aria"].replace("{character}", ""), count=1)
            alias, none, changes = (bare(catalog[key]) for key in (
                "voice.card.alias-label", "voice.card.alias-none", "voice.card.voice-changes.many"))
            for key, words in ((VOICES_DIFFER, (tab, alias, none, changes)), (CHOOSE_ONE, (tab,)),
                               (CAST_SPLITS, (bare(cast_voice),))):
                for word in words:
                    with self.subTest(locale=locale, key=key, word=word):
                        self.assertIn(word, catalog[key].casefold())
            # The cast alone decides whether it applies, so its message asks for nothing on that tab.
            for word in (alias, changes):
                with self.subTest(locale=locale, key=CAST_SPLITS, word=word):
                    self.assertNotIn(word, catalog[CAST_SPLITS].casefold())


class PersonaScriptTests(unittest.TestCase):
    def run_script(self, voices, speakers, *argv, llm_aliases=None, chunks=()):
        """Run the real `main()` -> its exit code, output, started engines, designs and saved voices."""
        started, designed, output = [], [], io.StringIO()

        def start(name, value):
            return lambda *_args, **_kwargs: started.append(name) or value

        def preview(_root, _engine, config, speaker, description, ref_text, **_kwargs):
            config[speaker] = {"type": "design", "description": description, "ref_text": ref_text, "seed": -1}
            designed.append(speaker)
            return True

        def chosen_line(config, speaker, *_args, **_kwargs):
            designed.append(speaker)
            return copy.deepcopy(config)

        def advanced(**kwargs):
            designed.extend(kwargs["selected_speakers"])
            return [], copy.deepcopy(kwargs["voice_config"])

        with tempfile.TemporaryDirectory(prefix="aa2-collision-") as root, contextlib.ExitStack() as stack:
            Path(root, "annotated_script.json").write_text(json.dumps(script_rows(speakers)), encoding="utf-8")
            Path(root, "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
            saved = Path(root, "voice_config.json")
            saved.write_text(json.dumps(voices), encoding="utf-8")
            before = saved.read_bytes()
            for name, value in (
                    ("get_runtime_data_dir", lambda *_args: root), ("load_app_config", lambda *_args, **_kwargs: {}),
                    ("get_active_llm_config", lambda *_args: {"model_name": "fixture", "base_url": "http://unused.invalid"}),
                    ("ensure_ideal_settings", start("LM Studio", (False, {"context_length": 4096}, "stub"))),
                    ("make_run_client", start("LLM", object())), ("llm_timeout_seconds", lambda: 30),
                    ("TTSEngine", start("TTS", object())),
                    ("_resolve_aliases_batch", lambda *_args, **_kwargs: dict(llm_aliases or {})),
                    ("design_from_chosen_line", chosen_line),
                    ("run_advanced_persona_generation", advanced)):
                stack.enter_context(patch.object(personas, name, value))
            stack.enter_context(patch_family((elinalise_persona_llm, elinalise_advanced_personas), "request_persona_with_evidence",
                side_effect=lambda *_args, **_kwargs: {"description": "A warm, steady voice.", "ref_text": "Yes, I know."}))
            stack.enter_context(patch_family((personas, elinalise_advanced_personas), "_save_generated_preview", side_effect=preview))
            stack.enter_context(patch.object(sys, "argv", ["generate_personas.py", *argv]))
            stack.enter_context(contextlib.redirect_stdout(output))
            code = 0
            try:
                personas.main()
            except SystemExit as stop:
                code = stop.code
            except ValueError as error:
                code = str(error)
            return {"exit": code, "output": output.getvalue(), "started": started, "designed": designed,
                    "unchanged": saved.read_bytes() == before, "voices": json.loads(saved.read_text(encoding="utf-8"))}

    def assert_refused(self, result, key, **values):
        self.assertEqual((1, [], [], True),
                         tuple(result[name] for name in ("exit", "started", "designed", "unchanged")), result)
        self.assertEqual([english(key, **values)], result["output"].strip().splitlines()[-1:])

    def test_a_change_point_counts_from_the_line_it_is_anchored_to(self):
        voices = {"Jose": tied_to_second_row(1), "JOSE": tied_to_second_row(0)}
        result = self.run_script(voices, ["Jose", "JOSE", "Jose"], chunks=[{"uid": f"u{i}"} for i in range(3)])
        self.assertEqual(0, result["exit"], result["output"])

    def test_two_voices_stop_every_run_that_covers_the_person(self):
        for argv in ((), ("--speaker", "Jose"), ("--speakers", "ANNA,JOSE"), ("--new-only",), ("--alias-check",),
                     ("--advanced",), ("--speaker", "Jose", "--ref-text=Yes, I know 0.")):
            with self.subTest(argv=argv):
                self.assert_refused(self.run_script(PAIR, ["Jose", "JOSE", "ANNA"], *argv),
                                    VOICES_DIFFER, people='"Jose", "JOSE"')

    def test_a_spelling_without_a_voice_is_not_given_one_of_two(self):
        for voices, speaker, members in (
                (PAIR, "JOSÉ", '"Jose", "JOSE"'),
                ({"JOSE": ERIC, "Jose": RYAN}, "JOSÉ", '"JOSE", "Jose"'),
                ({"JOSÉ": RYAN, "josé": ERIC}, "JOSE", '"JOSÉ", "josé"')):
            for argv in ((), ("--new-only",), ("--alias-check",)):
                with self.subTest(voices=list(voices), argv=argv):
                    self.assert_refused(self.run_script(voices, [speaker], *argv), CHOOSE_ONE,
                                        speaker=json.dumps(speaker, ensure_ascii=False), members=members)

    def test_the_message_names_everyone_who_is_split(self):
        voices = {**PAIR, "JOSÉ": clone("a.wav"), "Ana": RYAN, "ANA": ERIC, "NARRATOR": RYAN, "Narrator": ERIC}
        result = self.run_script(voices, ["NARRATOR", "Jose", "JOSÉ", "JOSE", "Ana", "ANA", "Narrator"])
        self.assert_refused(result, VOICES_DIFFER,
                            people='"NARRATOR", "Narrator"; "Jose", "JOSÉ", "JOSE"; "Ana", "ANA"')

    def test_a_third_spelling_takes_the_one_voice_the_person_has(self):
        """A preset is not a voice yet, and the user who names JOSÉ wants a new one. The two cards have no lines."""
        with_voice = {"Jose": clone("a.wav"), "JOSE": clone("a.wav")}
        for voices, argv, designed in (
                *((with_voice, argv, []) for argv in ((), ("--new-only",), ("--alias-check",))),
                (with_voice, ("--speaker", "JOSÉ"), ["JOSÉ"]),
                *((SAME, argv, ["JOSÉ"]) for argv in ((), ("--new-only",), ("--alias-check",), ("--speaker", "JOSÉ")))):
            with self.subTest(voices=voices, argv=argv):
                result = self.run_script(voices, ["JOSÉ"], *argv)
                self.assertEqual((0, designed), (result["exit"], result["designed"]))
                self.assertEqual("JOSÉ" if designed else "JOSE", tts.get_resolved_speaker("JOSÉ", result["voices"]))
                self.assertEqual(voices, {name: result["voices"][name] for name in voices})
                require_one_voice_per_person(result["voices"], ["JOSÉ"], ["JOSÉ"])

    def test_a_spelling_the_script_no_longer_uses_neither_blocks_nor_lends_its_voice(self):
        for argv, llm_aliases in (((), None), (("--alias-check",), {"Jose": "JOSE"})):
            with self.subTest(argv=argv):
                result = self.run_script(PAIR, ["Jose"], *argv, llm_aliases=llm_aliases)
                self.assertEqual((0, ["Jose"]), (result["exit"], result["designed"]))
                self.assertEqual("design", result["voices"]["Jose"]["type"])
                self.assertNotIn("alias_of", result["voices"]["Jose"])
                self.assertEqual(ERIC, result["voices"]["JOSE"])
                self.assertIn('the saved voices differ: "Jose", "JOSE"', result["output"])

    def test_a_name_without_its_full_stop_is_not_given_one_of_two_voices(self):
        voices = {"Mrs. Webb": RYAN, "MRS. WEBB": ERIC}
        result = self.run_script(voices, ["Mrs Webb"])
        self.assertEqual((0, ["Mrs Webb"]), (result["exit"], result["designed"]))
        self.assertNotIn("alias_of", result["voices"]["Mrs Webb"])

    def test_the_alias_check_does_not_choose_between_two_voices(self):
        result = self.run_script(PAIR, ["PEPE"], "--alias-check", llm_aliases={"PEPE": "JOSÉ"})
        self.assertEqual((0, ["PEPE"]), (result["exit"], result["designed"]))
        self.assertNotIn("alias_of", result["voices"]["PEPE"])
        self.assertIn('PEPE is not linked to JOSE, because the saved voices differ: "Jose", "JOSE"', result["output"])
        # With one voice under both names, the same answer links as before.
        result = self.run_script(SAME, ["PEPE"], "--alias-check", llm_aliases={"PEPE": "JOSE"})
        self.assertEqual((0, []), (result["exit"], result["designed"]))
        self.assertEqual("JOSE", result["voices"]["PEPE"]["alias_of"])
        self.assertIn("Batch LLM alias detected: PEPE -> JOSE", result["output"].splitlines())

    def test_other_answers_of_the_alias_check_are_handled_as_before(self):
        for label, voices, speakers, answers, designed, line in (
                ("an accent sibling with the same preset", {"JOSÉ": ERIC, "JOSE": ERIC}, ["JOSÉ", "JOSE"], {},
                 ["JOSE"], "Exact-name alias detected: JOSÉ -> JOSE"),  # as the Voices tab saves them (#3728)
                ("the speaker under another spelling", {"JOSÉ": ERIC}, ["JOSÉ", "JOSE"], {"JOSÉ": "JOSE"},
                 ["JOSÉ"], "Batch LLM mapped 'JOSÉ' to \"JOSE\" but couldn't resolve canonical spelling. Treating as new."),
                ("a name without an entry", {"BOB": {"alias_of": "GHOST"}}, ["PEPE"], {"PEPE": "GHOST"},
                 ["PEPE"], "Batch LLM mapped 'PEPE' to \"GHOST\" but couldn't resolve canonical spelling. Treating as new.")):
            with self.subTest(label):
                result = self.run_script(voices, speakers, "--alias-check", llm_aliases=answers)
                self.assertEqual((0, designed), (result["exit"], result["designed"]))
                self.assertIn(line, result["output"].splitlines())
                self.assertNotIn("Batch LLM alias detected", result["output"])

    def test_books_without_a_collision_run_as_before(self):
        surnames = {"JOSÉ GARCIA": RYAN, "JOSE LOPEZ": ERIC}
        untouched = {**PAIR, "ANNA": RYAN}
        merged = {"Jose": {"alias_of": "JOSE", "seed": -1}, "JOSE": ERIC}
        for label, voices, speakers, argv, designed, aliases in (
                ("different last names", surnames, list(surnames), (), list(surnames), {}),
                ("one voice", SAME, ["Jose", "JOSE"], (), ["JOSE"], {"Jose": "JOSE"}),
                ("already merged", merged, ["Jose", "JOSE"], (), ["JOSE"], {"Jose": "JOSE"}),  # JOSE has only a preset (#3846)
                ("already merged, with a voice", {**merged, "JOSE": clone("b.wav")}, ["Jose", "JOSE"], (), [], {"Jose": "JOSE"}),
                ("another speaker selected", untouched, list(untouched), ("--speaker", "ANNA"), ["ANNA"], {}),
                ("the pair already has voices", {"Jose": clone("a.wav"), "JOSE": clone("b.wav")},
                 ["Jose", "JOSE", "ANNA"], ("--new-only",), ["ANNA"], {}),
                ("nothing saved", {}, ["MARIA", "Maria"], (), ["MARIA"], {"Maria": "MARIA"}),
                ("one saved spelling", {"JOSÉ": clone("a.wav")}, ["JOSE"], (), [], {"JOSE": "JOSÉ"}),
                ("one saved spelling with a preset", {"JOSÉ": ERIC}, ["JOSE"], (), ["JOSE"], {}),
                ("one fold, two people", {"ANNA BELL": RYAN, "ANN ABELL": ERIC}, ["ÁNNA BELL"], (), ["ÁNNA BELL"], {}),
                ("one fold, two people, one voice", {"ANNA BELL": RYAN, "ANN ABELL": RYAN}, ["ÁNNA BELL"], (),
                 ["ÁNNA BELL"], {}),
                ("a line without a speaker", {}, ["", "ANNA"], (), ["ANNA"], {}),
                ("the alias check answers with the same name", {}, ["PEPE"], ("--alias-check",), ["PEPE"], {}),
                ("nobody selected", PAIR, ["ANNA"], ("--speaker", "BOB"), [], {})):
            with self.subTest(label):
                result = self.run_script(voices, speakers, *argv, llm_aliases={"PEPE": "PEPE"})
                self.assertEqual((0, designed), (result["exit"], result["designed"]))
                self.assertNotIn("the saved voices differ", result["output"])
                self.assertNotIn("alias detected: PEPE", result["output"])
                self.assertEqual(aliases, {name: entry["alias_of"] for name, entry in result["voices"].items()
                                           if entry.get("alias_of")})


class RouteCase(unittest.TestCase):
    """A private book folder and task registry for one route test."""
    ROUTES = (("/api/generate_batch", True), ("/api/generate_batch_fast", True), ("/api/chunks/{}/generate", False))

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="aa2-collision-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.script, self.config = self.root / "annotated_script.json", self.root / "voice_config.json"
        (self.root / "state.json").write_text('{"active_book_id":"book","book_generation":"one"}')
        self.states = copy.deepcopy(core.process_state)
        for state in self.states.values():
            state["running"] = False
        self.replace(core, _task_claims={}, _gpu_leases={}, DATA_DIR=str(self.root),
                     acquire_gpu_lock=lambda *_args, **_kwargs: None, llm_is_on_this_gpu=lambda *_args: True)
        for module in (core, editor, pronunciation_panel, voice_routes):
            self.replace(module, process_state=self.states)
        for module in (editor, pronunciation_panel, voice_library):
            self.replace(module, SCRIPT_PATH=str(self.script))
        self.replace(voice_library, VOICE_CONFIG_PATH=str(self.config))
        for name, value in (("SCRIPT_PATH", str(self.script)), ("VOICE_CONFIG_PATH", str(self.config))):
            context = patch_family(VOICE_ROUTE_MODULES, name, value)
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)
        self.addCleanup(self.release_claims)

    def replace(self, owner, **values):
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name, value in values.items():
            stack.enter_context(patch_target(owner, name, value))

    def release_claims(self):
        for name, claim in list(core._task_claims.items()):
            core.release_gpu_task_claim(name, claim["id"])

    def write_book(self, voices, speakers):
        self.script.write_text(json.dumps(script_rows(speakers)), encoding="utf-8")
        self.config.write_text(voices if isinstance(voices, str) else json.dumps(voices), encoding="utf-8")
        return self.config.read_bytes()

    def open_book(self, voices, speakers):
        self.write_book(voices, speakers)
        manager = ProjectManager(str(self.root))
        manager.save_chunks([{"id": i, "uid": f"u{i}", "speaker": speaker, "text": f"Yes, I know {i}.",
                              "instruct": "", "status": "pending"} for i, speaker in enumerate(speakers)])
        self.scheduled = []

        def register(_tasks, name, claim, _task, *_args):
            self.scheduled.append(name)
            editor.release_gpu_task_claim(name, claim, pending_only=True)
        self.replace(editor, project_manager=manager, load_app_config=lambda *_args, **_kwargs: {},
                     register_claimed_background_task=register)
        self.replace(pronunciation_panel, project_manager=manager)
        return manager

    def start(self, indices):
        """Post to every audio start -> [(route, response, whether it was scheduled)]."""
        results = []
        with api_client(editor.router) as client:
            for route, is_batch in self.ROUTES:
                self.scheduled.clear()
                response = client.post(route.format(indices[0]), json={"indices": indices} if is_batch else None)
                results.append((route, response, bool(self.scheduled)))
        return results

    def assert_audio_refused(self, indices, key, **values):
        for route, response, scheduled in self.start(indices):
            with self.subTest(route=route):
                self.assert_refused(response, key, **values)
                self.assertFalse(scheduled)
        self.assertEqual({}, core._task_claims)

    def assert_audio_starts(self, indices):
        for route, response, scheduled in self.start(indices):
            with self.subTest(route=route):
                self.assertEqual((200, True), (response.status_code, scheduled), response.text)

    def save_cards(self, cards):
        """Save cards of the Voices tab. A card for a new spelling starts with the page's default voice."""
        with api_client(voice_routes.router) as client:
            page = client.get("/api/voice_config/snapshot").json()
            new = {row["name"]: custom("Aiden", seed="-1", alias_of=None) for row in page["voices"] if not row["config"]}
            response = client.post("/api/voice_config/save", json={
                "revision": page["revision"], "book_token": page["book_token"],
                "voices": {**new, **{name: {**new.get(name, {}), **card} for name, card in cards.items()}}})
        self.assertEqual(200, response.status_code, response.text)

    def clear_voice_changes(self, *names):
        """The Clear button of each card's Voice changes panel."""
        with api_client(voice_routes.router) as client:
            for name in names:
                panel = client.get(f"/api/voices/{name}/state_timeline").json()
                response = client.delete(f"/api/voices/{name}/version_timeline", params={
                    "expected_timeline_revision": panel["timeline_revision"]})
                self.assertEqual(200, response.status_code, response.text)

    def keep_spelling(self, kept, *others):
        """The first choice of the audio message."""
        self.save_cards({kept: {"alias_of": None}, **{name: {"alias_of": kept} for name in others}})
        self.clear_voice_changes(*others)

    def choose_same_voice(self, *names):
        """The second choice of the audio message."""
        self.save_cards({name: custom("Dylan", seed="-1", alias_of=None) for name in names})
        self.clear_voice_changes(*names)

    def assert_refused(self, response, key, **values):
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual({"detail": english(key, **values), "message_key": key, "message_values": values},
                         response.json())


class PersonaRouteTests(RouteCase):
    def setUp(self):
        super().setUp()
        self.commands = []
        self.replace(voice_routes, run_process=lambda command, _task: self.commands.append(command[2:]))

    def post(self, body, route="/api/generate_personas"):
        self.commands.clear()
        with api_client(voice_routes.router) as client:
            return client.post(route, json=body)

    def test_a_split_person_is_refused_before_the_gpu_is_taken(self):
        described = {name: {**entry, "description": "A steady voice."} for name, entry in PAIR.items()}
        trained = {"Anastasia": lora("tenor"), "ANASTASIA": RYAN}
        for voices, speakers, body in (
                (PAIR, ["Jose", "JOSE", "ANNA"], {}), (PAIR, ["Jose", "JOSE"], {"speaker": "JOSE"}),
                (PAIR, ["Jose", "JOSE"], {"advanced": True}), (trained, list(trained), {"new_only": True}),
                (described, ["Jose", "JOSE"], {"speaker": "Jose", "ref_text": "Yes, I know 0."})):
            with self.subTest(body=body), \
                    patch.object(voice_routes, "check_global_gpu_lock", side_effect=AssertionError("GPU taken")):
                before = self.write_book(voices, speakers)
                people = ", ".join(json.dumps(name) for name in voices)
                self.assert_refused(self.post(body), VOICES_DIFFER, people=people)
                self.assertEqual(([], before), (self.commands, self.config.read_bytes()))
                self.assertEqual({}, core._task_claims)

    def test_a_spelling_without_a_voice_is_told_to_choose_one(self):
        before = self.write_book(PAIR, ["JOSÉ"])
        for route, body in (("/api/generate_personas", {}), ("/api/generate_personas", {"new_only": True}),
                            ("/api/persona/recover", self.recovery("JOSÉ"))):
            with self.subTest(route=route, body=body):
                self.assert_refused(self.post(body, route), CHOOSE_ONE, speaker='"JOSÉ"', members='"Jose", "JOSE"')
                self.assertEqual(([], before), (self.commands, self.config.read_bytes()))
                self.assertEqual({}, core._task_claims)

    @staticmethod
    def recovery(speaker, resume=True):
        return {"speaker": speaker, "resume": resume,
                "persona_json": '{"description":"warm and measured","ref_text":"Hello there."}'}

    def test_recovery_saves_nothing_when_it_could_not_resume(self):
        before = self.write_book(PAIR, ["Jose", "JOSE"])
        self.assert_refused(self.post(self.recovery("Jose"), "/api/persona/recover"),
                            VOICES_DIFFER, people='"Jose", "JOSE"')
        self.assertEqual(([], before), (self.commands, self.config.read_bytes()))
        self.assertEqual({}, core._task_claims)
        # Saving the text alone starts nothing, so it stays possible.
        response = self.post(self.recovery("Jose", resume=False), "/api/persona/recover")
        self.assertEqual({"status": "saved", "speaker": "Jose"}, response.json())
        self.assertEqual("warm and measured", json.loads(self.config.read_text())["Jose"]["description"])

    def test_a_request_for_one_character_state_is_refused_too(self):
        script = [*state_script(), *script_rows(["Arthur"])]
        self.write_book({"ARTHUR": RYAN, "Arthur": ERIC}, script)
        state = {"speaker": "ARTHUR", "state_version": get_persona_state_targets(script)["ARTHUR"][1]["version_id"],
                 "book_token": voice_routes.get_book_snapshot_token(
                     voice_routes.get_book_snapshot(str(self.root), include_voices=False))}
        for route, body in (("/api/generate_personas", state),
                            ("/api/persona/recover", {**self.recovery("ARTHUR"), **state})):
            with self.subTest(route=route):
                self.assert_refused(self.post(body, route), VOICES_DIFFER, people='"ARTHUR", "Arthur"')
                self.assertEqual([], self.commands)
        # "Only new speakers" covers ARTHUR while the voices of his four ages are missing.
        self.write_book({"ARTHUR": clone("a.wav"), "Arthur": clone("b.wav")}, script)
        self.assert_refused(self.post({**state, "new_only": True}), VOICES_DIFFER, people='"ARTHUR", "Arthur"')

    def test_runs_that_do_not_cover_a_split_person_start_as_before(self):
        designed = {"Jose": clone("a.wav"), "JOSE": clone("b.wav")}
        for label, voices, speakers, body in (
                ("one voice", SAME, ["Jose", "JOSE"], {}),
                ("another speaker", {**PAIR, "ANNA": RYAN}, ["Jose", "JOSE", "ANNA"], {"speaker": "ANNA"}),
                ("only new speakers", designed, ["Jose", "JOSE", "ANNA"], {"new_only": True}),
                ("spelling not in the script", PAIR, ["Jose"], {})):
            with self.subTest(label):
                self.write_book(voices, speakers)
                self.assert_started(self.post(body))
        self.write_book({**PAIR, "ANNA": RYAN}, ["Jose", "JOSE", "ANNA"])
        self.assert_started(self.post(self.recovery("ANNA"), "/api/persona/recover"), status="resuming")

    def assert_started(self, response, status="started"):
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(status, response.json()["status"])
        self.assertEqual(1, len(self.commands))
        self.release_claims()

    def test_a_busy_or_damaged_book_is_left_to_the_run(self):
        # The route reads the book only for the early answer. The run opens it again and reports the damage.
        no_age = [{"speaker": "Jose", "text": "Yes.", "speaker_gender": "male"}] * 12
        for label, voices, script, body in (
                ("voices are not JSON", "{", ["Jose", "JOSE"], {}),
                ("voices are a list", "[]", ["Jose", "JOSE"], {}),
                ("an entry is text", {"Jose": "broken", "JOSE": ERIC}, ["Jose", "JOSE"], {"new_only": True}),
                ("no age beside the gender", PAIR, no_age, {"advanced": True}),
                ("the script is a number", PAIR, "5", {}),
                ("the script is too deep", PAIR, "[" * 100_000 + "]" * 100_000, {})):
            with self.subTest(label):
                self.write_book(voices, [] if isinstance(script, str) else script)
                if isinstance(script, str):
                    self.script.write_text(script, encoding="utf-8")
                self.assert_started(self.post(body))
        self.write_book(PAIR, ["Jose", "JOSE"])
        with patch_family(VOICE_ROUTE_MODULES, "ensure_book_state", side_effect=TimeoutError("busy")):
            self.assert_started(self.post({}))

    def test_the_route_asks_about_the_speakers_the_run_covers(self):
        # The command the route starts goes to the real script, and both record whom they check.
        script = [*state_script(), *script_rows(["BOB", "ANNA"])]
        ages = {target["version_id"]: {**clone("a.wav"), **get_state_version_identity(target)}
                for target in get_persona_state_targets(script)["ARTHUR"]}
        base = {"ARTHUR": clone("a.wav"), "BOB": clone("b.wav")}
        complete = {**base, "ARTHUR": clone("a.wav", versions=ages)}
        everyone, new_ages = ["NARRATOR", "ARTHUR", "BOB", "ANNA"], {"new_only": True, "advanced": True}
        for voices, body, covered in (
                (base, {}, everyone), (base, {"advanced": True}, everyone),
                (base, {"new_only": True}, ["NARRATOR", "ANNA"]),
                # ARTHUR has a voice, but the voices of his four ages are still missing.
                (base, new_ages, ["NARRATOR", "ARTHUR", "ANNA"]), (complete, new_ages, ["NARRATOR", "ANNA"]),
                (base, {"speaker": "BOB"}, ["BOB"]), (base, {"speaker": "BOB", "new_only": True}, [])):
            with self.subTest(body=body, ages=len(voices["ARTHUR"].get("versions", ()))):
                self.write_book(voices, script)
                with patch_family(VOICE_ROUTE_MODULES, "require_one_voice_per_person", create=True) as early:
                    self.assert_started(self.post(body))
                with patch.object(personas, "require_one_voice_per_person", create=True) as late:
                    PersonaScriptTests().run_script(voices, script, *self.commands[0][1:])
                asked = [call.args[2] for call in (*early.call_args_list, *late.call_args_list)]
                # A run with nobody to cover stops before it asks.
                self.assertEqual([covered, covered] if covered else [[]], asked)


class CastCase(RouteCase):
    """A library with one cast, an open book and saved books."""
    def setUp(self):
        super().setUp()
        self.books = self.root / "scripts"
        self.books.mkdir()
        self.library = self.root / "library.json"
        for module in (core, voice_library):
            self.replace(module, SCRIPTS_DIR=str(self.books), VOICE_LIBRARY_PATH=str(self.library),
                         LORA_MODELS_DIR=str(self.root / "lora_models"))
        self.replace(voice_library, CHARACTER_ALIASES_PATH=str(self.root / "aliases.json"))
        counts = core._script_line_counts
        self.replace(voice_library, _script_line_counts=lambda path=None: counts(path or str(self.script)))

    def write_library(self, **members):
        atomic_json_write({"shared": {}, "favorites": [], "casts": {"series": {"members": {
            key: {"name": key, "config": value} for key, value in members.items()}}}}, str(self.library))

    def save_book(self, name, voices, speakers):
        atomic_json_write(script_rows(speakers), str(self.books / f"{name}.json"))
        path = self.books / f"{name}.voice_config.json"
        atomic_json_write(voices, str(path))
        return path.read_bytes()

    def load_book(self, name):
        self.replace(scripts_library, DATA_DIR=str(self.root), SCRIPT_PATH=str(self.script),
                     VOICE_CONFIG_PATH=str(self.config), SCRIPTS_DIR=str(self.books),
                     CHUNKS_PATH=str(self.root / "chunks.json"), AUDIOBOOK_PATH=str(self.root / "audiobook.mp3"),
                     M4B_PATH=str(self.root / "audiobook.m4b"))
        with api_client(scripts_library.router) as client:
            response = client.post("/api/scripts/load", json={"name": name})
        self.assertEqual(200, response.status_code, response.text)

    def apply(self, mapping, books=None):
        with api_client(voice_library.router) as client:
            if books is not None:
                return client.post("/api/voice_library/apply_bulk", json={
                    "cast": "series", "mapping": mapping, "script_names": books})
            token = client.post("/api/voice_library/match", json={"name": "series"}).json()["book_token"]
            return client.post("/api/voice_library/apply", json={
                "cast": "series", "mapping": mapping, "book_token": token})


class CastTests(CastCase):
    def test_applying_a_cast_preserves_voices_when_book_metadata_is_too_deep(self):
        self.write_library(hero=RYAN)
        before = self.save_book("one", {"Other": ERIC}, ["Hero"])
        nested = get_deep_json_array()
        (self.books / "one.meta.json").write_bytes(b'{"book_id":"original","extra":' + nested + b'}')
        response = self.apply({"Hero": "hero"}, books=["one"])
        self.assertEqual(409, response.status_code)
        self.assertEqual(before, (self.books / "one.voice_config.json").read_bytes())

    def test_saving_a_cast_requires_a_readable_active_book_identity(self):
        self.write_book({"Hero": ERIC}, ["Hero"])
        self.write_library(hero=RYAN)
        before = self.library.read_bytes()
        nested = get_deep_json_array()
        (self.root / "state.json").write_bytes(b'{"active_book_id":"original","extra":' + nested + b'}')
        with api_client(voice_library.router) as client:
            response = client.post("/api/voice_library/save", json={"cast": "series", "characters": ["Hero"]})
        self.assertEqual(409, response.status_code)
        self.assertEqual(before, self.library.read_bytes())

    def test_matching_refuses_when_the_aliases_are_too_deep(self):
        self.write_library(Elizabeth=RYAN)
        self.write_book({}, ["LIZZY"])
        aliases = self.root / "aliases.json"
        for raw, status in ((b'{"LIZZY":"Elizabeth"}', 200),
                            (b'{"LIZZY":"Elizabeth","extra":' + get_deep_json_array() + b'}', 409)):
            aliases.write_bytes(raw)
            with self.subTest(status=status), api_client(voice_library.router) as client:
                response = client.post("/api/voice_library/match", json={"name": "series"})
                self.assertEqual(status, response.status_code)
                if status == 200:
                    self.assertEqual(["Elizabeth"], [row["match"]["key"] for row in response.json()["proposals"]])

    def test_a_cast_cannot_give_one_person_two_voices(self):
        self.write_library(hero=RYAN, other=ERIC)
        pair, two = ["Jose", "JOSE"], {"Jose": "hero", "JOSE": "other"}
        for label, voices, speakers, mapping, people in (
                ("two members", {}, ["JOSÉ", "JOSE"], {"JOSÉ": "hero", "JOSE": "other"}, '"JOSÉ", "JOSE"'),
                ("the second person of the cast", {}, ["ANNA", "JOSÉ", "JOSE"],
                 {"ANNA": "hero", "JOSÉ": "hero", "JOSE": "other"}, '"JOSÉ", "JOSE"'),
                ("two people", {}, [*pair, "Ana", "ANA"], {**two, "Ana": "other", "ANA": "hero"},
                 '"Jose", "JOSE"; "Ana", "ANA"'),
                # The book would hide the second voice, but the cast still gives it.
                ("the names share a voice by alias", {"Jose": ERIC, "JOSE": {**ERIC, "alias_of": "Jose"}}, pair, two,
                 '"Jose", "JOSE"')):
            with self.subTest(label):
                before = self.write_book(voices, speakers)
                response = self.apply(mapping)
                self.assert_refused(response, CAST_SPLITS, people=people)
                self.assertTrue(response.json()["detail"].endswith(
                    f"{people}. Choose the same cast voice for every spelling, then apply the cast again."))
                self.assertEqual(before, self.config.read_bytes())
                self.assertEqual(200, self.apply(dict.fromkeys(mapping, "hero")).status_code)

    def test_what_a_cast_leaves_behind_is_refused_when_audio_starts(self):
        # The cast did not decide these, so it applies. Audio and personas then name the pair before any work.
        aged = {**RYAN, "versions": {"old": {**clone("old.wav"), "persona_state": {"n": 2}}},
                "version_timeline": [{"from_index": 1, "version_id": "old"}]}
        both, one = {"Jose": "hero", "JOSE": "hero"}, {"Jose": "hero"}
        self.write_library(hero=lora("tenor"))
        for label, voices, mapping, settle in (
                ("an age voice", {"Jose": aged, "JOSE": RYAN, "PEPE": RYAN}, both,
                 lambda: self.keep_spelling("Jose", "JOSE")),
                ("a spelling the cast leaves out", {**SAME, "PEPE": RYAN}, one,
                 lambda: self.choose_same_voice("Jose", "JOSE"))):
            for saved_book in (False, True):
                with self.subTest(label, saved_book=saved_book):
                    speakers = ["Jose", "JOSE", "PEPE", "Jose"]
                    if saved_book:
                        self.open_book({"PEPE": RYAN}, ["PEPE"])
                        self.save_book("later", voices, speakers)
                        self.assertEqual(list(mapping), self.apply(mapping, ["later"]).json()["results"][0]["applied"])
                        self.load_book("later")
                    else:
                        self.open_book(voices, speakers)
                        self.assertEqual(list(mapping), self.apply(mapping).json()["applied"])
                    self.assertEqual("lora", json.loads(self.config.read_text(encoding="utf-8"))["Jose"]["type"])
                    self.assert_audio_refused([0, 1, 2, 3], VOICES_DIFFER, people='"Jose", "JOSE"')
                    with api_client(voice_routes.router) as client:
                        self.assert_refused(client.post("/api/generate_personas", json={}), VOICES_DIFFER,
                                            people='"Jose", "JOSE"')
                    settle()
                    self.assert_audio_starts([0, 1, 2, 3])

    def test_a_cast_that_fits_is_applied_as_before(self):
        self.write_library(hero=RYAN, other=ERIC, guest=clone("h.wav"))
        aliased = {"Jose": {"alias_of": "JOSE", "seed": -1}, "JOSE": ERIC}
        for label, voices, speakers, mapping in (
                ("both names take one member", PAIR, ["Jose", "JOSE"], {"Jose": "hero", "JOSE": "hero"}),
                ("one name settles the pair", PAIR, ["Jose", "JOSE"], {"Jose": "other"}),
                ("one name keeps its voice", SAME, ["Jose", "JOSE"], {"Jose": "hero"}),
                ("two members, but the script uses one name", {}, ["Jose"], {"Jose": "hero", "JOSE": "other"}),
                ("two members, and the script uses one of them", {}, ["Jose", "JOSÉ"], {"Jose": "hero", "JOSE": "other"}),
                ("the other name follows by alias", aliased, ["Jose", "JOSE"], {"JOSE": "guest"}),
                ("the alias is kept", aliased, ["Jose", "JOSE"], {"Jose": "guest"}),
                ("another character", {**PAIR, "ANNA": RYAN}, ["Jose", "JOSE", "ANNA"], {"ANNA": "guest"}),
                ("different last names", {}, ["JOSÉ GARCIA", "JOSE LOPEZ"],
                 {"JOSÉ GARCIA": "hero", "JOSE LOPEZ": "other"}),
                ("the other spelling has no voice", {}, ["Jose", "JOSE"], {"Jose": "hero"}),
                ("the other spelling is not in the script", PAIR, ["Jose"], {"Jose": "guest"}),
                ("a third spelling waits for its own voice", PAIR, ["JOSÉ", "Jose"], {"Jose": "guest"})):
            with self.subTest(label):
                self.write_book(voices, speakers)
                response = self.apply(mapping)
                self.assertEqual((200, list(mapping)), (response.status_code, response.json().get("applied")),
                                 response.text)
                saved = json.loads(self.config.read_text(encoding="utf-8"))
                self.assertEqual(set(voices) | set(mapping), set(saved))

    def test_many_books_refuse_only_the_book_that_would_split(self):
        self.write_library(hero=RYAN, other=ERIC)
        self.write_book({}, ["ANNA"])
        split = {"Jose": "hero", "JOSE": "other"}
        # The alias is not the cast's, so it neither hides the two members nor stops the second try.
        before = self.save_book("one", {**SAME, "Jose": {**ERIC, "alias_of": "PEPE"}, "PEPE": ERIC}, ["Jose", "JOSE", "PEPE"])
        self.save_book("two", {}, ["Jose"])
        response = self.apply(split, ["one", "two"])
        self.assertEqual(200, response.status_code, response.text)
        refused, applied = response.json()["results"]
        self.assertEqual(before, (self.books / "one.voice_config.json").read_bytes())
        values = {"people": '"Jose", "JOSE"'}
        self.assertEqual({"name": "one", "applied": [], "count": 0, "error": english(CAST_SPLITS, **values),
                          "status_code": 409, "message_key": CAST_SPLITS, "message_values": values}, refused)
        self.assertEqual(["Jose"], applied["applied"])
        # One refused book is not a storage failure, so it never becomes the whole request's error.
        response = self.apply(split, ["one"])
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual([refused], response.json()["results"])
        # One member for every spelling, as the message says, applies in both books.
        response = self.apply({"Jose": "hero", "JOSE": "hero"}, ["one", "two"])
        self.assertEqual([["Jose", "JOSE"], ["Jose"]], [row["applied"] for row in response.json()["results"]])


class AudioStartTests(RouteCase):
    def test_no_line_of_a_split_person_is_scheduled(self):
        def differ(people='"Jose", "JOSE"'):
            return VOICES_DIFFER, {"people": people}
        for label, voices, speakers, indices, (key, values) in (
                ("the whole book", PAIR, ["Jose", "JOSE"], [0, 1], differ()),
                ("one line", PAIR, ["ANNA", "Jose", "JOSE"], [2], differ()),
                ("the voices part later in the book", {"Jose": ERIC, "JOSE": changed_at(ERIC, 1, "Ryan")},
                 ["Jose", "JOSE"], [0], differ()),
                # The Editor can still give a later line to either spelling.
                ("the voices part after the last line", {"Jose": ERIC, "JOSE": changed_at(ERIC, 5, "Ryan")},
                 ["Jose", "JOSE"], [0], differ()),
                ("a spelling without a voice", PAIR, ["JOSÉ"], [0],
                 (CHOOSE_ONE, {"speaker": '"JOSÉ"', "members": '"Jose", "JOSE"'})),
                # A voice for one of them would leave the other one, so the message names both. The Voices tab
                # has no card for a saved spelling that the script does not use, so the message leaves it out.
                ("two spellings without a voice", PAIR, ["JOSÉ", "josé"], [1], differ('"JOSÉ", "josé"')),
                ("the unused entry is one of the two", PAIR, ["JOSÉ", "Jose"], [1], differ('"JOSÉ", "Jose"')),
                ("a third spelling has no voice", PAIR, ["Jose", "JOSE", "JOSÉ"], [0], differ('"Jose", "JOSE", "JOSÉ"'))):
            with self.subTest(label):
                self.open_book(voices, speakers)
                self.assert_audio_refused(indices, key, **values)

    def test_every_selected_line_counts(self):
        self.open_book({**PAIR, "ANNA": RYAN}, ["ANNA", "Jose", "JOSE"])
        for route, response, scheduled in self.start([0, 2])[:2]:
            with self.subTest(route=route):
                self.assert_refused(response, VOICES_DIFFER, people='"Jose", "JOSE"')
                self.assertFalse(scheduled)

    def test_every_choice_that_a_message_offers_is_enough(self):
        self.assertEqual(
            "Names that differ only by capital letters or accents are one person, but these do not have the same saved "
            'voice: X. On the Voices tab, keep one spelling and set its "Alias of" to None. On the others, set "Alias of" '
            "to that spelling and clear their saved voice changes. Or choose the same voice for every spelling, set "
            '"Alias of" to None, and clear all their saved voice changes. Then try again.', english(VOICES_DIFFER, people="X"))
        # A saved version can still hold an explicit empty-string `alias_of` that ends the alias (#3701 ignores None).
        def aged(entry, alias):
            return {**changed_at(entry, 2, "Serena"), "alias_of": alias,
                    "versions": {"older": {**custom("Serena"), "alias_of": ""}}}
        people = {"PEPE": RYAN, "ANNA": ERIC}
        for label, voices, speakers in (
                # Any voice for the one new spelling is enough, so it gets the short message.
                ("one new spelling", PAIR, ["JOSÉ"]),
                ("two voices", PAIR, ["Jose", "JOSE"]),
                ("an alias of someone else", {**SAME, "Jose": {**ERIC, "alias_of": "PEPE"}}, ["Jose", "JOSE"]),
                ("a later voice", {"Jose": aged(ERIC, None), "JOSE": ERIC}, ["Jose", "JOSE"]),
                # Without the first step, the save would refuse these as a loop.
                ("an alias of the other spelling", {"Jose": aged(ERIC, "JOSE"), "JOSE": ERIC}, ["Jose", "JOSE"]),
                ("an alias that leads back", {"Jose": {**ERIC, "alias_of": "PEPE"}, "JOSE": ERIC,
                                              "PEPE": aged(RYAN, "JOSE")}, ["Jose", "JOSE"]),
                ("a new spelling beside one voice in use", PAIR, ["Jose", "JOSÉ"]),
                ("two new spellings", PAIR, ["JOSÉ", "josé"]),
                ("a new spelling beside two voices in use", PAIR, ["Jose", "JOSE", "JOSÉ"])):
            rows, last = [*speakers, *speakers, "PEPE", "ANNA"], 2 * len(speakers) + 1
            message = VOICES_DIFFER if len(speakers) > 1 else CHOOSE_ONE
            choices = [("same voice", self.choose_same_voice, speakers)]
            choices += [(f"keep {kept}", self.keep_spelling, [kept, *(name for name in speakers if name != kept)])
                        for kept in speakers]
            for choice, settle, names in choices:
                with self.subTest(label, choice=choice):
                    self.open_book({**people, **voices}, rows)
                    self.assertEqual({message}, {response.json()["message_key"] for _route, response, _ in self.start([0])})
                    changes = [voices.get(name, {}).get("version_timeline", []) for name in speakers]
                    settle(*names)
                    self.assert_audio_starts(list(range(last + 1)))
                    # The spelling that is kept also keeps its later voices.
                    saved = json.loads(self.config.read_text(encoding="utf-8"))
                    self.assertEqual([before if choice == f"keep {name}" else [] for name, before in zip(speakers, changes, strict=True)],
                                     [saved[name].get("version_timeline") or [] for name in speakers])

    def test_one_message_is_enough_for_several_people(self):
        voices = {**PAIR, "Ana": RYAN, "ANA": ERIC, "Eve": RYAN}
        for groups, people in (
                # One voice for `JOSÉ` would settle only the first of these two people. The saved spellings have
                # no card, but without them the message would not say why `JOSÉ` alone needs a voice.
                ([["JOSÉ"], ["ANÁ"]], '"Jose", "JOSE", "JOSÉ"; "Ana", "ANA", "ANÁ"'),
                # Eve has one voice, but the Voices tab saves another one for `EVÉ` as soon as it opens.
                ([["Eve", "EVÉ"], ["Jose", "JOSE"]], '"Jose", "JOSE"; "Eve", "EVÉ"'),
                ([["JOSÉ"], ["Eve", "EVÉ", "EVE"]], '"Jose", "JOSE", "JOSÉ"; "Eve", "EVÉ", "EVE"'),
                # Without a line of `Eve`, the voice that `EVÉ` gets is her only one.
                ([["Jose", "JOSE"], ["EVÉ", "EVE"]], '"Jose", "JOSE"')):
            speakers = [name for group in groups for name in group]
            lines = list(range(len(speakers)))
            for steps in ([(self.choose_same_voice, speakers)], [(self.keep_spelling, group) for group in groups]):
                self.open_book(voices, speakers)
                for route, response, scheduled in self.start(lines)[:2]:
                    with self.subTest(route=route, speakers=speakers):
                        self.assert_refused(response, VOICES_DIFFER, people=people)
                        self.assertFalse(scheduled)
                for settle, names in steps:
                    settle(*names)
                self.assert_audio_starts(lines)

    def test_other_books_start_as_before(self):
        # A run reports damage on the lines it stops, so the start does not guess what a damaged entry sounds like.
        damaged = [(f"another entry is {entry}", {**SAME, "ANNA": entry}, ["Jose", "JOSE", "ANNA"], [0, 1])
                   for entry in (None, "broken", [], {**RYAN, "version_timeline": 5}, {**RYAN, "version_timeline": ["x"]},
                                 {**RYAN, "version_timeline": [{"from_index": "x"}]})]
        damaged += [(f"one of the two entries is {entry}", {"Jose": entry, "JOSE": ERIC}, ["Jose", "JOSE"], [0, 1])
                    for entry in (None, "broken", {**changed_at(RYAN, 0, "Eric"),
                                                   "version_timeline": [{"from_index": 0, "version_id": ["older"]}]})]
        for label, voices, speakers, indices in (
                *damaged,
                ("a speaker is not text", SAME, ["Jose", "JOSE", ["x"]], [0, 1, 2]),
                ("one voice", {"Jose": custom("Eric", seed=1), "JOSE": custom("Eric", seed=2)}, ["Jose", "JOSE"], [0, 1]),
                ("lines of another character", {**PAIR, "ANNA": RYAN}, ["Jose", "JOSE", "ANNA"], [2]),
                ("different last names", {"JOSÉ GARCIA": RYAN, "JOSE LOPEZ": ERIC}, ["JOSÉ GARCIA", "JOSE LOPEZ"], [0, 1]),
                ("the other spelling has no line", PAIR, ["Jose"], [0]),
                ("one saved spelling", {"JOSÉ": ERIC}, ["JOSE"], [0]),
                ("one of two spellings in use is saved", {"JOSÉ": ERIC}, ["JOSE", "JOSÉ"], [0, 1]),
                ("other characters have no voice", PAIR, ["Jose", "ANNA", "ZOE"], [0]),
                ("the names alias each other", {"Jose": {"alias_of": "JOSE"}, "JOSE": {"alias_of": "Jose"}},
                 ["Jose", "JOSE"], [0, 1]),
                ("damaged voices", "{", ["Jose", "JOSE"], [0, 1])):
            self.open_book(voices, speakers)
            for route, response, scheduled in self.start(indices):
                with self.subTest(label, route=route):
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertTrue(scheduled)

    def test_a_renamed_adapter_is_one_voice_only_if_the_rename_can_be_read(self):
        import voice_collisions
        models = self.root / "lora_models"
        models.mkdir()
        self.replace(voice_collisions, LORA_MODELS_DIR=str(models))
        renamed = json.dumps([{"id": "new_tenor", "previous_ids": ["old_tenor"]}])
        self.open_book({"Jose": lora("old_tenor"), "JOSE": lora("new_tenor")}, ["Jose", "JOSE"])
        for label, manifest, busy, status in (
                ("renamed", renamed, None, 200), ("damaged", "{", None, 409),
                ("busy", renamed, TimeoutError("the adapter list is locked"), 409)):
            (models / "manifest.json").write_text(manifest)
            with patch.object(voice_collisions, "get_resolved_adapter_ids", side_effect=busy,
                              wraps=voice_collisions.get_resolved_adapter_ids):
                results = self.start([0, 1])
            for route, response, scheduled in results:
                with self.subTest(label, route=route):
                    self.assertEqual((status, status == 200), (response.status_code, scheduled), response.text)

    def test_a_whispered_line_is_not_a_second_voice(self):
        # ALICE whispers line 0 from a clip of the voice that both names have.
        for name in (NEUTRAL, WHISPER, SHOUT):
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(name.encode())
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(self.root)}):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(0, uid="u0")]), "Alice": alice()})
            manager = self.open_book(voices, ["ALICE", "Alice"])
            rendered = resolve_timeline_anchors(voices, manager.load_chunks())
            self.assertEqual("whisper", tts.get_materialized_voice_entry(rendered, "ALICE", 0)["delivery_clip"])
            for route, response, scheduled in self.start([0, 1]):
                with self.subTest(route=route):
                    self.assertEqual((200, True), (response.status_code, scheduled), response.text)

    def test_a_change_point_counts_from_the_line_it_is_anchored_to(self):
        # Both names change at the line `u1`. Only the recorded positions differ.
        self.open_book({"Jose": tied_to_second_row(1), "JOSE": tied_to_second_row(0)}, ["Jose", "JOSE", "Jose"])
        self.assert_audio_starts([0, 1, 2])
        self.replace(voice_routes, run_process=lambda *_args: None)
        with api_client(voice_routes.router) as client:
            response = client.post("/api/generate_personas", json={})
        self.assertEqual(200, response.status_code, response.text)

    def test_the_pronunciation_audition_refuses_the_same_lines(self):
        manager = self.open_book({**PAIR, "ANNA": RYAN}, ["ANNA", "Jose", "JOSE"])
        (self.root / "pronunciation.json").write_text('{"names":{}}')
        self.replace(manager, get_engine=lambda *_args, **_kwargs: self.fail("the engine started"))
        token = editor.get_snapshot_digest(editor.get_editor_book_identity(str(self.root)))
        with api_client(pronunciation_panel.router) as client, \
                patch("pronunciation.get_pronunciation_path", return_value=str(self.root / "pronunciation.json")):
            response = client.post("/api/pronunciation/audition", json={
                "expected_book_token": token, "index": 2, "expected_uid": "u2", "text": "Yes"})
        self.assert_refused(response, VOICES_DIFFER, people='"Jose", "JOSE"')


class ThirdSpellingTests(RouteCase):
    """#3698: two spellings have a card with one voice, and the script uses a third one."""
    CARDS = {"Jose": {**ERIC, "character_style": "calm"}, "JOSE": {**ERIC, "seed": 7}}

    def setUp(self):
        super().setUp()
        self.rendered = []
        self.engine = SimpleNamespace(generate_voice=self.generate_voice)

    def generate_voice(self, text, _instruct, speaker, voices, output):
        self.rendered.append((text, speaker, tts.get_custom_voice_request(voices, speaker, "").voice))
        sf.write(output, np.full(2400, .5), 24000)
        return True

    def render(self, voices, speakers):
        """Start audio as the page does, then render every line -> the manager."""
        manager = self.open_book(voices, speakers)
        self.replace(manager, engine=self.engine)
        self.assert_audio_starts(list(range(len(speakers))))
        self.rendered.clear()
        with contextlib.redirect_stdout(io.StringIO()), \
                patch("project._export_audio_segment", side_effect=RuntimeError("keep the WAV")):
            for index in range(len(speakers)):
                self.assertEqual((True, None), (manager.generate_chunk_audio(index)[0], manager.load_chunks()[index].get("error")))
        return manager

    def test_every_line_that_audio_starts_with_is_rendered(self):
        for label, voices, speakers, expected in (
                ("case", self.CARDS, ["Jose", "jose", "JOSE", "jose"], ["Jose", "JOSE", "JOSE", "JOSE"]),
                ("accent", self.CARDS, ["JOSÉ", "José"], ["JOSE", "JOSE"]),
                ("cards in the other order", dict(reversed(self.CARDS.items())), ["jose", "José"], ["JOSE", "JOSE"]),
                ("linked spellings", {"ANNA": ERIC, "Jose": {"alias_of": "ANNA"}, "JOSE": {"alias_of": "Jose"}}, ["jose"], ["ANNA"]),
                ("narrator", {"NARRATOR": ERIC, "Narrator": ERIC}, ["narrator"], ["NARRATOR"])):
            with self.subTest(label):
                manager = self.render(voices, speakers)
                self.assertEqual([(name, "Eric") for name in expected], [(name, voice) for _, name, voice in self.rendered])
                self.assertEqual(voices, json.loads(self.config.read_text(encoding="utf-8")))
                self.assertTrue(all((self.root / row["audio_path"]).is_file() for row in manager.load_chunks()))

    def test_each_part_of_the_book_uses_its_own_version(self):
        cards = {name: changed_at(card, 2, "Ryan") for name, card in self.CARDS.items()}
        manager = self.render(cards, ["jose", "José", "jose", "JOSE"])
        self.assertEqual(["Eric", "Eric", "Ryan", "Ryan"], [voice for *_, voice in self.rendered])

        requests = []
        engine = get_engine()
        engine._init_local_custom = lambda: SimpleNamespace(generate_custom_voice=lambda **request: (
            requests.extend(zip(request["text"], request["speaker"], strict=True)) or [np.full(4000, .1, dtype="float32")] * len(request["text"]), 16000))
        manager.save_chunks([{**row, "status": "pending"} for row in manager.load_chunks()])
        self.replace(manager, engine=engine)
        with apply_test_module_providers({"torch": get_torch()}), contextlib.redirect_stdout(io.StringIO()):
            result = manager.generate_chunks_batch([0, 1, 2, 3], batch_size=2)
        self.assertEqual(([], [0, 1, 2, 3]), (result["failed"], sorted(result["completed"])))
        self.assertEqual(["Eric", "Eric", "Ryan", "Ryan"], [voice for _, voice in sorted(requests)])

    def test_a_whispered_line_is_no_second_voice(self):
        """A delivery clip is another take of the same voice, for one line of one card."""
        for name in (NEUTRAL, WHISPER, SHOUT):
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(name.encode())
        rows = [{"uid": f"u{index}", "speaker": "alice", "text": "Yes."} for index in range(4)]
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(self.root)}):
            older = {"versions": {"older": {"type": "custom", "voice": "Ryan"}}}
            for label, changes, expected, refused in (
                    ("whispered lines", ({}, {}), "ALICE", []),
                    ("the voice of both changes on a whispered line", (
                        {**older, "version_timeline": [{"from_index": 2, "version_id": "older"}]},) * 2, "ALICE", [2]),
                    ("one voice changes after a whispered line", (
                        {**older, "version_timeline": [{"from_index": 3, "version_id": "older"}]}, {}), "alice", [0, 1, 2])):
                with self.subTest(label):
                    lines = [line(0, uid="u0"), line(1, uid="u1"), line(2, uid="u2")]
                    voices = bind_clips({"Alice": {**alice(), **changes[0]}, "ALICE": {**alice(delivery_lines=lines), **changes[1]}})
                    rendered = resolve_timeline_anchors(voices, rows)
                    self.assertEqual("whisper", tts.get_materialized_voice_entry(rendered, "ALICE", 1).get("delivery_clip"))
                    self.assertEqual(expected, tts.get_voice_config_key("alice", rendered))
                    self.assertEqual([0] + [point["from_index"] for change in changes[:1] for point in change.get("version_timeline", [])],
                                     tts.get_voice_change_lines(rendered))
                    self.assertEqual(refused, sorted(get_delivery_clip_problems(voices, rows)))

    def test_two_voices_are_still_refused(self):
        manager = self.open_book(PAIR, ["jose"])
        self.assert_audio_refused([0], CHOOSE_ONE, speaker='"jose"', members='"Jose", "JOSE"')
        self.replace(manager, engine=self.engine)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(manager.generate_chunk_audio(0)[0])
        self.assertEqual([], self.rendered)

    def test_the_page_shows_the_voice_that_the_line_gets(self):
        clip = clone("designed_voices/jose.wav")
        manager = self.open_book({"Jose": clip, "JOSE": clip}, ["jose", "ANNA"])
        views = editor._EditorDeliveryCast(json.loads(self.config.read_text())).ensure_chunk_views(manager.load_chunks())
        self.assertEqual([True, False], ["clone_ignores_delivery" in view for view in views])
        for damage in ({"version_timeline": 5}, {"alias_of": 5, "versions": "x"},
                       {"versions": {"older": {}}, "version_timeline": [{"from_index": 0, "version_id": ["older"]}]},
                       {"versions": {"delivery:old": {}}, "version_timeline": [{"from_index": 0, "version_id": "delivery:old"}]}):
            with self.subTest(damage=damage):
                cast = editor._EditorDeliveryCast({"Jose": clip, "JOSE": {**clip, **damage}, "x": None})
                try:
                    view = cast.ensure_chunk_views(manager.load_chunks())[0]
                except (AttributeError, IndexError, TypeError) as error:
                    self.fail(f"The damaged card stopped the page: {error!r}")
                self.assertIn("clone_ignores_delivery", view)

    def test_a_clip_belongs_to_the_line_when_a_saved_position_is_old(self):
        """The voices change at the row `u1`. One card still has the position from before a row was added."""
        rows = [{"uid": f"u{index}", "speaker": "alice", "text": "Yes."} for index in range(3)]
        cards = {name: {**alice(**extra), "versions": {"older": {"ref_audio": "designed_voices/older.wav"}},
                        "version_timeline": [{"from_index": at, "from_uid": "u1", "version_id": "older"}]}
                 for name, at, extra in (("ALICE", 0, {"delivery_lines": [line(0, uid="u0")]}), ("Alice", 1, {}))}
        self.assertNotEqual("ALICE", tts.get_voice_config_key("alice", cards))
        for path in (NEUTRAL, WHISPER, SHOUT):
            (self.root / path).parent.mkdir(exist_ok=True)
            (self.root / path).write_bytes(path.encode())
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(self.root)}):
            cards = bind_clips(cards)
            self.assertEqual({}, get_delivery_clip_problems(cards, rows))
            rows[0]["instruct"] = "in a whisper"
            for card in cards.values():
                card.pop("delivery_lines", None)
            self.assertEqual({0: {"delivery_clip_suggestion": "whisper"}}, get_delivery_clip_views(cards, rows))

    def test_the_pronunciation_audition_speaks(self):
        manager = self.open_book(self.CARDS, ["jose"])
        (self.root / "pronunciation.json").write_text('{"names":{}}')
        self.replace(manager, engine=self.engine)
        token = editor.get_snapshot_digest(editor.get_editor_book_identity(str(self.root)))
        with api_client(pronunciation_panel.router) as client, \
                patch("pronunciation.get_pronunciation_path", return_value=str(self.root / "pronunciation.json")):
            response = client.post("/api/pronunciation/audition", json={
                "expected_book_token": token, "index": 0, "expected_uid": "u0", "text": "Yes"})
        self.assertEqual((200, [("Yes", "JOSE", "Eric")]), (response.status_code, self.rendered), response.text[:200])

    def test_a_save_that_changes_no_voice_of_the_line_keeps_its_audio(self):
        manager = self.render(self.CARDS, ["jose", "Jose"])
        first = manager.load_chunks()
        for label, cards, reset in (
                ("another order", dict(reversed(self.CARDS.items())), []),
                ("a card of somebody else", {**self.CARDS, "ANNA": RYAN}, []),
                ("a change of the card that does not speak", {**self.CARDS, "Jose": {**ERIC, "character_style": "angry"}}, [1]),
                ("a new voice for both", {name: RYAN for name in self.CARDS}, [0, 1])):
            with self.subTest(label):
                manager.save_chunks(copy.deepcopy(first))
                manager._apply_voice_timeline_audio_invalidation_locked(self.CARDS, cards)
                self.assertEqual(reset, [index for index, row in enumerate(manager.load_chunks()) if row["status"] != "done"])


if __name__ == "__main__":
    unittest.main()
