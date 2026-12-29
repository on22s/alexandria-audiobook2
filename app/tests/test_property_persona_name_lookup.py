"""Property tests for the lookup of a voice by a spelling of the name, for links, and for one persona run.

1. Opening Voices, saving it unedited, or recovering a state never changes the voice of a person who has
   one under any spelling; reading never writes (#3729, #3752, #3772).
2. Only links that contradict each other are refused; an old `alias` link never traps a new voice, and a run closes no
   loop (#3841, #3846).
3. A persona run gives at most one new voice per person (get_person_key), refuses already-split books
   without writing, and never joins separately configured space-split people (#3699, #3728).

`test_property_voice_workflow.py` takes random steps over random books.

Synthetic names only. Deterministic and bounded via `tests/hypothesis_profile.py`.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import book_state_transaction as bst
from core import AppError
import generate_personas as gp
from project import ProjectManager
from replaced_voice_lines import get_speaking_card
from routers import voices as rv
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from tests import hypothesis_profile
from tests.test_property_voice_workflow import may_links_stop_a_run
from tests.test_voice_design_text_range import FakeEngine, run_main
import tts
from voice_collisions import get_person_key, require_one_voice_per_person

SPELLINGS = (
    "Jose",
    "JOSE",
    "JOSÉ",
    "José",
    "Jose\u0301",
    "Maria",
    "MARIA",
    "María",
    "Narrator",
    "NARRATOR",
    "Pip",
    "PIP",
    "ANNA BELL",
    "Anna Bell",
    "ANN ABELL",
)
VOICES = (
    {"type": "custom", "voice": "Ryan"},
    {"type": "custom", "voice": "Vivian"},
    {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": 7},
    {"type": "lora", "adapter_id": "dark_alto", "adapter_path": "lora_models/dark_alto", "seed": 7},
)
LINES = [
    "Bring the second lantern before the wind rises.",
    "The tide is late again tonight.",
    "Leave the gate open for the carter.",
]
def _is_book_split(voices: dict, speakers: list[str]) -> bool:
    try:
        require_one_voice_per_person(voices, speakers, speakers)
        return False
    except (AppError, ValueError):
        return True


@st.composite
def saved_casts(draw):
    names = draw(st.lists(st.sampled_from(SPELLINGS), min_size=1, max_size=4, unique=True))
    voices = {name: dict(draw(st.sampled_from(VOICES))) for name in names}
    speaker = draw(st.sampled_from(SPELLINGS))
    return voices, speaker


@st.composite
def alias_graphs(draw):
    names = draw(st.lists(st.sampled_from(SPELLINGS[:8]), min_size=1, max_size=4, unique=True))
    voices = {}
    for name in names:
        kind = draw(st.sampled_from(("voice", "alias_of", "alias")))
        match kind:
            case "voice":
                voices[name] = dict(draw(st.sampled_from(VOICES)))
            case "alias_of":
                voices[name] = {"alias_of": draw(st.sampled_from(names))}
            case "alias":
                voices[name] = {"alias": draw(st.sampled_from(names))}
    target = draw(st.sampled_from(names))
    return voices, target


class PersonaNameLookupPropertyTests(unittest.TestCase):
    @example(data=({"Jose": {"type": "custom", "voice": "Ryan"}}, "JOSÉ"))
    @example(data=({"NARRATOR": VOICES[2]}, "Narrator"))
    @example(data=({"PIP": VOICES[2]}, "Pip"))
    @example(data=({"José": VOICES[2]}, "Jose\u0301"))
    @example(data=({"ANNA BELL": VOICES[1], "ANN ABELL": VOICES[0]}, "ANNA BELL"))
    @example(data=({"Jose": VOICES[0], "JOSE": VOICES[1]}, "JOSÉ"))
    @given(data=saved_casts())
    def test_opening_page_or_recovering_state_preserves_saved_voice(self, data):
        voices, speaker = data
        expected_card = get_speaking_card(speaker, voices)
        expected_sound = tts.get_voice_sound(voices, speaker, 0)
        rows = rv.get_voice_rows([{"speaker": speaker, "text": "Hello."}], voices)
        row = rows[0]

        if not expected_card or expected_sound is None:
            # No resolved card (unconfigured or split person): row stays empty and pending, never picks one.
            self.assertEqual({}, row["config"])
            self.assertTrue(row["persona_pending"])
            return

        # Opening Voices shows a non-empty config with the same voice as the renderer.
        self.assertTrue(row["config"])
        self.assertEqual(expected_sound, tts.get_voice_sound({speaker: row["config"]}, speaker, 0))

        # An unedited Voices page save never changes the speaker's resolved voice or writes a duplicate card.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "annotated_script.json").write_text(
                json.dumps([{"speaker": speaker, "text": "Hello."}]), encoding="utf-8"
            )
            (root / "voice_config.json").write_text(json.dumps(voices), encoding="utf-8")
            pm = ProjectManager(td)
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "project_manager", pm):
                before_bytes = (root / "voice_config.json").read_bytes()
                snap = rv._ensure_voice_snapshot()
                self.assertEqual(before_bytes, (root / "voice_config.json").read_bytes())
                echo = {speaker: rv.VoiceConfigItem.model_validate({"voice_presentation": "", "alias_of": None, "ready": False})}
                rv._apply_voice_save(echo, snap["revision"], snap["book_token"])
            after_save = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))
            self.assertEqual(expected_sound, tts.get_voice_sound(after_save, speaker, 0))

        # Recovering a state persona keeps the person's base voice.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = (
                [{"speaker": speaker, "text": f"Young line {i}.", "speaker_gender": "male", "speaker_age_group": "teen"} for i in range(15)]
                + [{"speaker": speaker, "text": f"Old line {i}.", "speaker_gender": "male", "speaker_age_group": "adult"} for i in range(15)]
            )
            (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
            (root / "voice_config.json").write_text(json.dumps(voices), encoding="utf-8")
            pm = ProjectManager(td)
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "project_manager", pm):
                tok = bst.get_book_snapshot_token(
                    bst.get_book_snapshot(td, allow_missing_script=True, include_voices=False)
                )
                vid = [t["version_id"] for t in rv.get_persona_state_targets(script)[speaker] if t["age_group"] == "adult"][0]
                req = rv.PersonaRecoveryRequest(
                    speaker=speaker,
                    state_version=vid,
                    book_token=tok,
                    persona_json=json.dumps({"description": "Warm adult voice.", "ref_text": "Hello friend."}),
                    resume=False,
                )
                asyncio.run(rv.recover_persona(rv.BackgroundTasks(), req))
            after_recover = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))
            self.assertEqual(expected_sound, tts.get_voice_sound(after_recover, speaker, 0))

    def check_first_publication(self, source, kept):
        name, other = "Amelie", "AMELIE\u0301"
        new = {"persona_state": {"speaker": other, "version_id": "new"}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "voice_config.json")
            path.write_text(json.dumps({name: source}))
            publisher = gp.StatePublisher(str(path), {name: source}, book_snapshot=None)
            publisher.publish({other: {"versions": {"new": new}}}, other, "new")
            saved = json.loads(path.read_text())
        self.assertEqual({name: source, other: {**source, "versions": {**kept, "new": new}}}, saved)

    @example(active=None, timeline=[])
    @example(active="a", timeline=[("b", True), ("c", False)])
    @given(active=st.sampled_from([None, "a", "b", "c"]),
           timeline=st.lists(st.tuples(st.sampled_from("abc"), st.booleans()), max_size=6))
    def test_first_publication_inherits_only_manual_and_referenced_versions(self, active, timeline):
        states = {key: {"persona_state": {"speaker": "Amelie", "version_id": key}} for key in "abc"}
        versions = {"manual": VOICES[1], **states}
        source = {**VOICES[2], "versions": versions, "active_version": active,
                  "version_timeline": [{"from_index": i, "version_id": "delivery:whisper:" + key if clip else key}
                                       for i, (key, clip) in enumerate(timeline)]}
        kept = {"manual", active, *(key for key, _ in timeline)}
        self.check_first_publication(source, {key: value for key, value in versions.items() if key in kept})

    def test_first_publication_tolerates_damaged_versions_and_timeline_points(self):
        self.check_first_publication({**VOICES[2], "versions": 7}, {})
        versions = {"old": {"persona_state": {"speaker": "Amelie"}}, "manual": None, "new": VOICES[1]}
        for timeline in (7, [None, {}, {"version_id": ["bad"]}]):
            with self.subTest(timeline=timeline):
                self.check_first_publication({**VOICES[2], "versions": versions, "version_timeline": timeline}, {"manual": None})

    @example(data=({"JOSÉ": {"alias": "José"}}, "José"))
    @example(data=({"TOM": VOICES[0], "PIP": {"alias": "TOM"}}, "PIP"))
    @example(data=({"Jose": {"alias_of": "JOSE"}, "JOSE": {"alias_of": "Jose"}}, "Jose"))
    @given(data=alias_graphs())
    def test_links_are_refused_only_if_they_contradict_each_other(self, data):
        voices, target = data
        try:
            gp.get_validated_voice_alias_map(voices)
        except ValueError:
            self.assertTrue(may_links_stop_a_run(voices), voices)
        else:
            # Saving a newly generated voice onto `target` clears legacy `alias` so `target` uses it.
            if target in voices and tts.get_voice_alias(voices[target]) and "alias" in voices[target] and "alias_of" not in voices[target]:
                with tempfile.TemporaryDirectory() as td:
                    path = Path(td) / "voice_config.json"
                    path.write_text(json.dumps(voices), encoding="utf-8")
                    generated = {target: {**voices[target], "type": "clone", "ref_audio": "new.wav", "ref_text": "Hi."}}
                    gp.save_generated_voice_config(str(path), generated, voices, list(voices), {})
                    after = json.loads(path.read_text(encoding="utf-8"))
                    self.assertEqual(target, tts.get_resolved_speaker(target, after))

        # Whether or not the initial graph was valid, an exact-alias proposal never closes a loop back to target.
        proposal = gp.get_exact_alias_proposal(target, voices)
        if proposal is not None:
            combined = {name: dict(card) for name, card in voices.items()}
            combined[target] = {**combined.get(target, {}), "alias_of": proposal}
            try:
                tts.get_resolved_speaker(target, combined, match_script_spelling=False)
            except tts.VoiceAliasResolutionError:
                self.fail(f"Proposal {target!r} -> {proposal!r} created an alias cycle in {voices!r}")

    @example(
        initial={"ANNA BELL": VOICES[1], "ANN ABELL": VOICES[0]},
        speakers=["ANNA BELL", "ANN ABELL"],
    )
    @example(initial={}, speakers=["Maria", "MARIA"])
    @example(initial={"Maria": VOICES[0], "MARIA": VOICES[0]}, speakers=["Maria", "MARIA", "María"])
    @example(initial={"Jose": VOICES[0], "JOSE": VOICES[1]}, speakers=["Jose", "JOSE"])
    @example(initial={}, speakers=["Maria", "MARIA", "María"])
    @example(initial={}, speakers=["Jose", "JOSÉ", "Jose\u0301"])
    @given(
        initial=st.dictionaries(st.sampled_from(SPELLINGS[:10]), st.sampled_from(VOICES[:2]), max_size=2),
        speakers=st.lists(st.sampled_from(SPELLINGS), min_size=1, max_size=4, unique=True),
    )
    def test_persona_run_gives_at_most_one_new_voice_per_person(self, initial, speakers):
        initially_split = _is_book_split(initial, speakers)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = [{"speaker": s, "text": line} for s in speakers for line in LINES]
            (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
            (root / "voice_config.json").write_text(json.dumps(initial), encoding="utf-8")
            (root / "state.json").write_text(
                json.dumps({"active_book_id": "book", "book_generation": "one"}), encoding="utf-8"
            )
            (root / "config.json").write_text("{}", encoding="utf-8")
            before_bytes = (root / "voice_config.json").read_bytes()
            engine = FakeEngine(td)
            designed_by_person: dict[tuple, list[str]] = {}

            def fake_reply(_client, _model, _system, _build_prompt, _evidence, _params, label):
                name = label.removeprefix("PERSONA ")
                designed_by_person.setdefault(get_person_key(name), []).append(name)
                return {"description": "Bright clear voice.", "ref_text": LINES[0]}

            if initially_split:
                # Already-split books must be refused upfront with zero writes and zero designs.
                with self.assertRaises(SystemExit) as ex, contextlib.redirect_stdout(io.StringIO()):
                    run_main(td, [], engine=engine, reply=fake_reply)
                self.assertEqual(1, ex.exception.code)
                self.assertEqual({}, designed_by_person)
                self.assertEqual(before_bytes, (root / "voice_config.json").read_bytes())
                return

            with contextlib.redirect_stdout(io.StringIO()):
                run_main(td, [], engine=engine, reply=fake_reply)
            saved = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))

            for person, designed in designed_by_person.items():
                self.assertLessEqual(len(designed), 1, f"Designed multiple voices for {person!r}: {designed}")

            # Separately configured space-split people never get aliased onto each other.
            if "ANNA BELL" in initial and "ANN ABELL" in initial:
                self.assertNotEqual(
                    tts.get_resolved_speaker("ANNA BELL", saved),
                    tts.get_resolved_speaker("ANN ABELL", saved),
                )

            # A clean run never leaves a split person that audio would refuse.
            require_one_voice_per_person(saved, speakers, speakers)

    def test_the_shared_profile_is_in_force(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(4, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
