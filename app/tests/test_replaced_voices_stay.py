"""A voice that somebody chose stays, and it sounds the same when they go back to it (#3745, #3746, #3680).

Every test sends the real request. All names and voices are synthetic.
"""
import json
from unittest.mock import patch

import core
import perugius_cast_library
from book_state_transaction import get_book_snapshot, get_book_snapshot_token
from core import AppError, get_trait_assignment_metadata
from routers import voices as voice_routes
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from speaker_traits import get_persona_state_targets, get_state_version_identity
from tests import test_voice_collisions as collisions
from tests.test_cast_apply_keeps_voices import BASS, ERIC, TENOR, saved
from tests.test_state_personas import state_script
from tests.test_voice_collisions import clone, custom, lora
from tts import get_chunk_voice_inputs, get_voice_config_for_version, voice_config_for_chunk
from utils import atomic_json_write, character_voice_seed
from voice_candidates import SUGGESTION_NOTES

ALTO, NEW_SEED = lora("alto"), str(character_voice_seed("ANNA"))
FROM_LINE_2 = [{"from_index": 1, "version_id": "old"}]


def get_design(description, **extra):
    return {"type": "design", "description": description, "ref_text": "Hello.", **extra}


def get_voice(card):
    """The parts of a voice that these tests compare, without those that its type does not use."""
    asset = {"custom": "voice", "clone": "ref_audio", "lora": "adapter_id"}[card["type"]]
    return {key: card[key] for key in ("type", asset, "character_style") if card.get(key)} | {"seed": int(card.get("seed", -1))}


class VoiceCase(collisions.CastCase):
    def send(self, path, **body):
        with collisions.api_client(voice_routes.router) as client:
            return client.post(path, json=body)

    def suggest(self, adapter="new", name="ANNA", notes=None, **extra):
        catalog = [{"adapter_id": item, "type": "lora", "name": item} for item in ("new", "tenor")]
        suggestion = {"adapter_id": adapter, "book_id": "open", "character_style": "calm", "reason": "It fits.", **(notes or {})}
        with patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=catalog), \
                patch_family(VOICE_ROUTE_MODULES, "get_active_book_id", return_value="open"), \
                patch_family(VOICE_ROUTE_MODULES, "VOICE_LIBRARY_PATH", str(self.library)), \
                patch_family(VOICE_ROUTE_MODULES, "_script_line_counts", return_value={"ANNA": 3, "NARRATOR": 3}):
            if isinstance(name, list):
                return self.send("/api/suggest_voices/apply_bulk", suggestions=dict.fromkeys(name, suggestion), **extra)
            return self.send("/api/suggest_voices/apply", character=name, suggestion=suggestion, **extra)

    def use(self, candidate_id, name="ANNA", **extra):
        response = self.send(f"/api/voices/{name}/candidates/{candidate_id}/select", **extra)
        self.assertEqual(200, response.status_code, response.text)
        return self.read_card(name)

    def read_card(self, name="ANNA"):
        return json.loads(self.config.read_text(encoding="utf-8"))[name]

    def read_done_lines(self):
        return [row["status"] == "done" for row in json.loads((self.root / "chunks.json").read_text(encoding="utf-8"))]

    def open_card(self, card, name="ANNA"):
        self.open_book({name: card}, [name] * 3)
        rows = json.loads((self.root / "chunks.json").read_text(encoding="utf-8"))
        for number, row in enumerate(rows):
            audio = self.root / "voicelines" / f"{number}.wav"
            audio.parent.mkdir(exist_ok=True)
            audio.write_bytes(b"audio")
            row.update(status="done", audio_path=f"voicelines/{number}.wav")
        atomic_json_write(rows, str(self.root / "chunks.json"))


class SuggestionTests(VoiceCase):
    def apply_over(self, card, **extra):
        self.open_card(card)
        response = self.suggest(**extra)
        self.assertEqual(200, response.status_code, response.text)
        return self.read_card()

    def test_the_voice_in_use_joins_the_saved_voices(self):
        used = {**BASS, "seed": 5}
        for label, card, before in (
                ("no saved voice", used, []), ("a clone", clone("used.wav", seed=5), []),
                ("another saved voice", used, [saved("one", clone("one.wav", seed=1))]),
                ("a preset with a style", {**ERIC, "character_style": "soft", "seed": 5}, []),
                ("a preset with a persona", {**ERIC, "description": "Warm.", "seed": 5}, [])):
            with self.subTest(label):
                after = self.apply_over({**card, "candidates": before})
                self.assertEqual({"type": "lora", "adapter_id": "new", "character_style": "calm", "seed": int(NEW_SEED)}, get_voice(after))
                self.assertEqual([*map(get_voice, before), get_voice(card)], [get_voice(item) for item in after["candidates"]])
                self.assertNotIn("active_candidate", after)
                self.assertEqual(get_voice(card), get_voice(self.use(after["candidates"][-1]["candidate_id"])))

    def test_a_voice_that_is_saved_already_is_not_saved_twice(self):
        after = self.apply_over({**BASS, "seed": 5, "active_candidate": "mine", "candidates": [saved("mine", {**BASS, "seed": 5})]})
        self.assertEqual(["mine"], [item["candidate_id"] for item in after["candidates"]])

    def test_the_same_voice_with_another_reason_is_no_second_voice(self):
        """Each run of the suggestions words its reasons in another way."""
        self.assertLessEqual(get_trait_assignment_metadata({}).keys(), SUGGESTION_NOTES)
        self.open_card({**BASS, "seed": 5, "candidates": None})
        sizes = []
        for number in range(4):
            self.assertEqual(200, self.suggest(notes={
                "reason": f"Reason {number}.", "trait_evidence": f"Line {number}.",
                "gender_confidence": ("high", "low")[number % 2]}).status_code)
            sizes.append(len(self.read_card()["candidates"]))
        self.assertEqual([1, 2, 2, 2], sizes)

    def test_a_cast_is_checked_once_for_all_suggestions(self):
        """The check reads every member, so one check for each character is slow with a large cast."""
        checks = {}
        for names, reused in ((["ANNA"], {"anna": 1}), (["ANNA", "NARRATOR"], {"anna": 1, "narrator": 2}),
                              (["NARRATOR", "ANNA"], {"anna": 1, "narrator": 1})):
            with self.subTest(names):
                self.open_book({name: BASS for name in names}, names)
                self.library.write_text(json.dumps({"shared": {"narrator": {"name": "NARRATOR", "config": lora("new")}}, "casts": {
                    "series": {"members": {"ben": {"name": "Ben", "config": TENOR}}}}}), encoding="utf-8")
                with patch.object(perugius_cast_library, "_is_readable_member", wraps=perugius_cast_library._is_readable_member) as check:
                    self.assertEqual(200, self.suggest(name=names, cast="series").status_code)
                checks[tuple(names)] = sum(call.args[0]["name"] == "Ben" for call in check.call_args_list)
                library = json.loads(self.library.read_text(encoding="utf-8"))
                members = {**library["shared"], **library["casts"]["series"]["members"]}
                self.assertEqual(reused, {key: row["reuse_count_when_assigned"] for key, member in members.items()
                                          for row in member.get("assignments", {}).values()})
        self.assertEqual(1, len(set(checks.values())), checks)

    def test_nothing_is_saved_when_no_voice_was_chosen(self):
        for card in ({}, {**ERIC, "seed": 5}):
            with self.subTest(card):
                self.assertNotIn("candidates", self.apply_over(card))

    def test_the_other_saved_voices_and_versions_keep_their_seed(self):
        after = self.apply_over({**BASS, "seed": 5, "versions": {"old": ALTO, "own": {**ALTO, "seed": 8}},
                                 "candidates": [saved("tenor", TENOR), saved("cello", lora("cello", seed=3))]})
        self.assertEqual({"old": 5, "own": 8}, {key: item.get("seed") for key, item in after["versions"].items()})
        self.assertEqual([5, 3, 5], [item.get("seed") for item in after["candidates"]])

    def test_a_cleared_voice_change_leaves_its_version_as_it_was_heard(self):
        card = {**BASS, "seed": 5, "versions": {"old": ALTO}, "version_timeline": FROM_LINE_2}
        self.open_card(card)
        before = self.config.read_bytes()
        self.assertEqual((409, before), (self.suggest().status_code, self.config.read_bytes()))
        after = self.apply_over(card, clear_overrides=True)
        self.assertEqual((5, None), (after["versions"]["old"].get("seed"), after.get("version_timeline")))
        self.assertEqual(["bass"], [item["adapter_id"] for item in after.get("candidates", [])])

    def test_every_card_that_keeps_another_voice_is_named(self):
        self.open_book({name: {**BASS, "versions": {"old": ALTO}, "version_timeline": FROM_LINE_2} for name in ("ANNA", "NARRATOR")},
                       ["ANNA", "NARRATOR"])
        response = self.suggest(name=["ANNA", "NARRATOR"])
        self.assertEqual((409, ["ANNA", "NARRATOR"]), (response.status_code, [row["character"] for row in response.json()["detail"]["overrides"]]))

    def test_a_narrator_version_that_plays_without_the_card_gets_no_seed(self):
        man = {**ALTO, "gender": "male"}
        self.open_card({**BASS, "seed": 5, "narrator_strategy": "gender", "versions": {"man": man}}, "NARRATOR")
        self.assertEqual(200, self.suggest(name="NARRATOR", clear_overrides=True).status_code)
        self.assertEqual(man, self.read_card("NARRATOR")["versions"]["man"])

    def test_a_voice_with_damaged_parts_is_saved_as_it_is(self):
        for damaged in ({"description": ["Low."]}, {"description": ["Low."], "character_style": ""}, {"character_style": 5},
                        {"versions": "x"}, {"versions": [5]}, {"candidates": [5, {**TENOR, "candidate_id": [None]}]}):
            with self.subTest(damaged):
                card = {**ERIC, "seed": 5, "character_style": "soft", **damaged}
                self.assertEqual({key: value for key, value in card.items() if key not in ("candidates", "versions")}, {
                    key: value for key, value in self.apply_over(card)["candidates"][-1].items() if key not in ("candidate_id", "saved_at")})

    def test_a_voice_that_cannot_be_saved_is_not_replaced(self):
        for damaged in (*({"candidates": value} for value in (5, {"one": BASS}, "text", True)),
                        {"character_style": "\ud800"}, {"seed": float("inf")}, {"candidates": [{**ALTO, "ref_text": "\ud800"}]}):
            with self.subTest(damaged):
                self.open_card(BASS)
                self.config.write_text(json.dumps({"ANNA": {**BASS, **damaged}}), encoding="utf-8")
                before = self.config.read_bytes(), self.read_done_lines()
                self.assert_refused(self.suggest(), "error.voice.candidates_damaged", character="ANNA", file="voice_config.json")
                self.assertEqual(before, (self.config.read_bytes(), self.read_done_lines()))

    def test_one_damaged_card_does_not_stop_the_others(self):
        self.open_book({"ANNA": {**BASS, "candidates": 5}, "NARRATOR": BASS}, ["ANNA", "NARRATOR"])
        response = self.suggest(name=["ANNA", "NARRATOR"])
        self.assertEqual((200, ["NARRATOR"]), (response.status_code, response.json()["applied"]))
        self.assertIn('"ANNA"', *response.json()["warnings"])
        self.assertEqual(({**BASS, "candidates": 5}, "new"), (self.read_card(), self.read_card("NARRATOR")["adapter_id"]))

    def test_a_card_that_no_file_can_hold_is_named_in_apply_all_too(self):
        for extra in ({"character_style": "\ud800"}, {"seed": float("inf")}):
            with self.subTest(extra=ascii(extra)):
                self.open_book({"ANNA": BASS, "NARRATOR": BASS}, ["ANNA", "NARRATOR"])
                self.config.write_text(json.dumps({"ANNA": BASS, "NARRATOR": {**BASS, **extra}}), encoding="utf-8")
                before = self.config.read_bytes()
                self.assert_refused(self.suggest(name=["ANNA", "NARRATOR"]), "error.voice.candidates_damaged",
                                    character="NARRATOR", file="voice_config.json")
                self.assertEqual(before, self.config.read_bytes())

    def test_a_damaged_cast_gets_no_suggestion(self):
        self.open_card(BASS)
        self.library.write_text('{"casts": {"series": {"members": [1]}}}', encoding="utf-8")
        before = self.config.read_bytes(), self.library.read_bytes()
        self.assert_refused(self.suggest(cast="series"), "error.voice.cast_settings_damaged", cast="series")
        self.assertEqual(before, (self.config.read_bytes(), self.library.read_bytes()))
        with patch_family(VOICE_ROUTE_MODULES, "VOICE_LIBRARY_PATH", str(self.library)), self.assertRaises(AppError) as refused, \
                patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=[{"adapter_id": "new", "type": "lora", "name": "new"}]):
            voice_routes._suggest_voices_impl(voice_routes.SuggestVoicesRequest(cast="series"))
        self.assertEqual("error.voice.cast_settings_damaged", refused.exception.message_key)

    def test_the_cast_gets_the_saved_voice_too(self):
        self.write_library()
        self.apply_over({**BASS, "seed": 5}, cast="series")
        member, = json.loads(self.library.read_text(encoding="utf-8"))["casts"]["series"]["members"].values()
        self.assertEqual(["bass"], [item["adapter_id"] for item in member["config"]["candidates"]])


class UseTests(VoiceCase):
    TENOR_7 = saved("tenor", {**TENOR, "seed": 7})

    def test_a_saved_voice_without_a_seed_keeps_the_one_of_the_card(self):
        for seed in (5, "5", 0, None):
            with self.subTest(seed=seed):
                own = {**BASS, **({} if seed is None else {"seed": seed})}
                self.open_card({**own, "candidates": [saved("bass", BASS), self.TENOR_7, saved("alto", ALTO)]})
                self.assertEqual(7, self.use("tenor")["seed"])
                for name in ("alto", "bass"):
                    self.assertEqual({"type": "lora", "adapter_id": name, "seed": -1 if seed is None else int(seed)}, get_voice(self.use(name)))
                    self.use("tenor")

    def test_the_replaced_voice_comes_back_with_its_random_seed(self):
        self.open_card({**BASS, "candidates": [self.TENOR_7]})
        mine, = (item for item in self.use("tenor")["candidates"] if item["candidate_id"] != "tenor")
        self.assertEqual({"type": "lora", "adapter_id": "bass", "seed": -1}, get_voice(self.use(mine["candidate_id"])))

    def test_a_voice_change_keeps_its_seed_and_its_audio(self):
        card = {**BASS, "seed": 5, "versions": {"old": ALTO, "own": {**ALTO, "seed": 8}}, "version_timeline": FROM_LINE_2,
                "candidates": [self.TENOR_7]}
        self.open_card(card)
        after = self.use("tenor")
        self.assertEqual({"type": "lora", "adapter_id": "alto", "seed": 5}, get_voice(get_voice_config_for_version(after, "old")))
        self.assertEqual({**ALTO, "seed": 8}, after["versions"]["own"])
        self.assertEqual([False, True, True], self.read_done_lines())

    def test_nothing_is_written_when_the_seed_stays(self):
        for label, chosen in (("the same seed", {**TENOR, "seed": "5"}), ("no seed", TENOR)):
            with self.subTest(label):
                others = {"candidates": [saved("chosen", chosen), saved("alto", ALTO)], "versions": {"old": ALTO}}
                self.open_card({**ERIC, "seed": 5, **others})
                after = self.use("chosen")
                self.assertEqual(others, {key: after[key] for key in others})
                self.assertEqual(5, int(after["seed"]))

    def test_a_preset_with_a_style_is_saved_and_a_bare_one_is_not(self):
        for style, count in (("soft", 2), ("", 1), ("  ", 1)):
            with self.subTest(style=style):
                self.open_card({**ERIC, "character_style": style, "candidates": [self.TENOR_7]})
                self.assertEqual(count, len(self.use("tenor")["candidates"]))

    def test_a_version_that_narration_chooses_stays_without_a_seed(self):
        man = {**ALTO, "gender": "male"}
        for seed in ({"seed": 5}, {"seed": "-1"}, {}):
            with self.subTest(seed):
                self.open_card({**BASS, **seed, "narrator_strategy": "gender", "versions": {"man": man}, "candidates": [self.TENOR_7]}, "NARRATOR")
                self.assertEqual(man, self.use("tenor", "NARRATOR")["versions"]["man"])
                self.assertEqual([True] * 3, self.read_done_lines())

    def test_damaged_parts_of_a_card_do_not_stop_use(self):
        """A route that worked with them before still works, and it leaves them as they are."""
        for damaged in ({"version_timeline": [None, 5, {"from_index": "x", "version_id": "old"}]},
                        {"version_timeline": "x"}, {"version_timeline": {"a": 5}}, {"versions": {"old": 5, "new": None}}, {"seed": "loud"}):
            with self.subTest(damaged):
                card = {**BASS, "seed": 5, "candidates": [self.TENOR_7, 5], **damaged}
                self.config.write_text(json.dumps({"ANNA": card}), encoding="utf-8")
                atomic_json_write(collisions.script_rows(["ANNA"]), str(self.script))
                after = self.use("tenor")
                self.assertEqual("tenor", after["adapter_id"])
                self.assertEqual({key: value for key, value in damaged.items() if key != "seed"},
                                 {key: after[key] for key in damaged if key != "seed"})


class NoteTests(VoiceCase):
    def write_note(self, text):
        self.assertEqual(200, self.send("/api/voices/ANNA/persona-voice-audit", suggestion_reason=text).status_code)

    def test_a_note_of_the_user_comes_back_with_its_voice(self):
        self.open_card({**BASS, "seed": 5, "active_candidate": "mine", "candidates": [
            saved("mine", {**BASS, "seed": 5, "persona_voice_audit": {"suggestion_reason": "It fits.", "persona_ref": "p"}}),
            saved("tenor", {**TENOR, "seed": 6})]})
        self.write_note("My own words.")
        for candidate, note in (("mine", "My own words."), ("tenor", None), ("mine", "My own words.")):
            with self.subTest(candidate):
                self.assertEqual(note, self.use(candidate).get("persona_voice_audit", {}).get("suggestion_reason"))
        self.assertEqual(["mine", "tenor"], [item["candidate_id"] for item in self.read_card()["candidates"]])
        self.assertEqual([True, False], ["persona_voice_audit" in item for item in self.read_card()["candidates"]])

    def test_a_note_can_be_written_beside_a_damaged_list(self):
        for damaged in (5, "text", {"one": BASS}, None, ["text", None]):
            with self.subTest(damaged):
                self.open_card({**BASS, "candidates": damaged})
                self.write_note("My own words.")
                self.assertEqual((damaged, "My own words."), (self.read_card()["candidates"], self.read_card()["persona_voice_audit"]["suggestion_reason"]))


class StateTests(VoiceCase):
    """The script of these tests gives ARTHUR several ages. The first one is the state that they change."""
    LOW, HIGH = get_design("Low, slow voice."), get_design("High, bright voice.")

    def open_state(self, state, card=None, stale=False):
        script = state_script()
        target = get_persona_state_targets(script)["ARTHUR"][0]
        key = target["version_id"]
        atomic_json_write(script, str(self.script))
        identity = get_state_version_identity(target)
        if "seed" not in state:  # a state that was saved before each state had its own seed
            del identity["seed"]
        if stale:
            identity["persona_state"] = {**identity["persona_state"], "segment_end": 1}
        card = {**BASS, "seed": 5, "version_timeline": [{"from_index": 0, "version_id": key}], **(card or {}), "versions": {key: {**identity, **state}}}
        atomic_json_write({"ARTHUR": card, "NARRATOR": ERIC}, str(self.config))
        token = get_book_snapshot_token(get_book_snapshot(str(self.root), include_voices=False))
        return {"name": "ARTHUR", "version_id": key, "book_token": token}

    def use_on_state(self, candidate_id, scope):
        return self.use(candidate_id, **scope)["versions"][scope["version_id"]]

    def get_heard(self):
        voices = json.loads(self.config.read_text(encoding="utf-8"))
        return voice_config_for_chunk(voices, "ARTHUR", 0)["ARTHUR"]

    def test_use_on_a_described_voice_plays_that_voice(self):
        scope = self.open_state({**self.LOW, "candidates": [saved("low", self.LOW), saved("high", self.HIGH)], "active_candidate": "low"})
        for name, voice in (("high", self.HIGH), ("low", self.LOW), ("high", self.HIGH)):
            state = self.use_on_state(name, scope)
            self.assertEqual((name, voice["description"]), (state["active_candidate"], self.get_heard()["description"]))
            self.assertEqual(voice["description"], next(iter(get_chunk_voice_inputs(
                json.loads(self.config.read_text(encoding="utf-8")), {"speaker": "ARTHUR"}, 0).values()))["description"])

    def test_the_text_of_the_state_comes_back_with_its_own_voice(self):
        own = clone("teen.wav", description="A teen voice.", gender="male")
        scope = self.open_state({**own, "candidates": [saved("high", {**self.HIGH, "gender": "female"})]})
        state = self.use_on_state("high", scope)
        self.assertEqual(("High, bright voice.", "male"), (state["description"], state["gender"]))
        mine, = (item["candidate_id"] for item in state["candidates"] if item["candidate_id"] != "high")
        state = self.use_on_state(mine, scope)
        self.assertEqual(("clone", "A teen voice.", "male"), (state["type"], state["description"], state["gender"]))

    def test_the_state_keeps_its_text_with_every_other_voice(self):
        for label, own, chosen in (
                ("an adapter over a clone", clone("teen.wav", description="A teen voice."), {**TENOR, "description": "Another text."}),
                ("a described voice without a text", clone("teen.wav", description="A teen voice."), {"type": "design", "ref_text": "Hello."}),
                ("an adapter without a text over a described voice", get_design("A teen voice."), TENOR)):
            with self.subTest(label):
                scope = self.open_state({**own, "candidates": [saved("chosen", chosen)]})
                self.assertEqual("A teen voice.", self.use_on_state("chosen", scope).get("description"))

    def test_adding_a_described_voice_to_a_state_checks_its_own_text(self):
        scope = self.open_state(self.LOW)
        body = {key: value for key, value in scope.items() if key != "name"}
        for text, status in (("High, bright voice.", 200), (5, 422)):
            response = self.send("/api/voices/ARTHUR/candidates", candidate_id="new", config=get_design(text), **body)
            self.assertEqual(status, response.status_code, response.text)

    def test_a_state_without_a_seed_keeps_the_one_of_the_card(self):
        for label, own, extra, seed in (
                ("the card", {}, {}, 5), ("its own", {"seed": 3}, {}, 3),
                ("a narrator selection on a character", {}, {"narrator_strategy": "gender", "version_timeline": []}, 5)):
            with self.subTest(label):
                scope = self.open_state({**ALTO, **own, "candidates": [saved("tenor", {**TENOR, "seed": 7}), saved("cello", lora("cello"))]}, extra)
                state = self.use_on_state("tenor", scope)
                self.assertEqual(7, state["seed"])
                mine, = (item["candidate_id"] for item in state["candidates"] if item["candidate_id"] not in ("tenor", "cello"))
                for name, adapter in ((mine, "alto"), ("cello", "cello")):
                    self.assertEqual({"type": "lora", "adapter_id": adapter, "seed": seed}, get_voice(self.use_on_state(name, scope)))
                    self.use_on_state("tenor", scope)

    def test_a_version_that_narration_plays_without_the_card_keeps_its_random_seed(self):
        for strategy, seed in (("gender", -1), ("global", 5)):
            with self.subTest(strategy):
                versions = {"man": {**ALTO, "gender": "male", "candidates": [saved("tenor", {**TENOR, "seed": 7})]}}
                self.open_card({**BASS, "seed": 5, "narrator_strategy": strategy, "versions": versions}, "NARRATOR")
                token = get_book_snapshot_token(get_book_snapshot(str(self.root), include_voices=False))
                version = self.use("tenor", "NARRATOR", version_id="man", book_token=token)["versions"]["man"]
                self.assertEqual({"tenor": 7, "alto": seed}, {item["adapter_id"]: item["seed"] for item in version["candidates"]})

    def test_a_voice_without_a_seed_gives_the_state_none(self):
        scope = self.open_state({**ALTO, "candidates": [saved("cello", lora("cello"))]})
        self.assertNotIn("seed", self.use_on_state("cello", scope))

    def test_a_state_of_an_earlier_script_does_not_stop_use_on_the_card(self):
        self.open_state(ALTO, {"candidates": [saved("tenor", {**TENOR, "seed": 7})]}, stale=True)
        after = self.use("tenor", "ARTHUR")
        self.assertEqual([5], [version["seed"] for version in after["versions"].values()])
