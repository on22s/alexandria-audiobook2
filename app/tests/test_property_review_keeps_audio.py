"""Property test: what a review that joins names does to voices and finished audio (#3753).

Random books go through the real publish. The judge is the real dispatch with stand-in models: it records
what each line asks the voice engine for, before and after the review. All text and voices are synthetic.
"""
import contextlib
import copy
from functools import partial
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import event, example, given, strategies as st
import numpy as np
import torch

from adapter_checkpoint_transaction import ensure_adapter_generation_snapshot
from lora_evidence import GENERATION_FILES, get_tts_model_settings
from project import ProjectManager
from pronunciation import ensure_occurrence_pronunciation_context, get_occurrence_pronunciation_candidates
import review_script
import script_selection_binding as binding
from speaker_identity import get_joined_names
from speech_verification_receipt import get_speech_verification_chunk_digest
from take_retention import make_retained_take
from tests import hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from tests.test_generation_model_binding import config as gen_config
from tests.test_support import can_symlink
from timeline_anchors import resolve_timeline_anchors
import tts
from voice_manifest import get_adapter_asset_snapshot

REFUSED = "refused"
SEPARATOR = "NarratorSep"  # speaks between the lines, so that each one is a chunk of its own
NAMES = ("Alice", "Al", "Ally", "Bob", "Carol", "Dora")
MAPPINGS = ({"Al": "Alice"}, {"Al": "Alice", "Ally": "Alice"}, {"Ally": "Al", "Al": "Alice"}, {"Bob": "Carol"}, {})
RYAN = {"type": "custom", "voice": "Ryan", "seed": 42}
SERENA = {"type": "custom", "voice": "Serena", "seed": 5}
CLONE = {"type": "clone", "ref_audio": "designed_voices/a.wav", "ref_text": "Sample.", "seed": 7}
UNSET = {"type": "custom", "voice": "Aiden", "seed": "-1", "character_style": "", "alias_of": None, "voice_status": "unassigned"}
NEVER_SET = (UNSET, {}, {"description": "A note."})
VOICES = (RYAN, SERENA, CLONE, {**UNSET, "voice": "Ryan"}, {**RYAN, "seed": "42", "character_style": "", "ref_text": "old"}, {"voice": "Ryan", "seed": 42, "description": "A note."},
          {**SERENA, "character_style": "stern"}, {**CLONE, "ref_audio": "designed_voices/b.wav"}, {"type": "design", "description": "Low.", "seed": 3},
          {"type": "lora", "adapter_id": "a", "adapter_path": "lora_models/a", "seed": 3}, {"type": "builtin_lora", "adapter_id": "b", "adapter_path": "lora_models/a", "seed": 3})


class StandInModel:
    def __init__(self, calls):
        self.calls = calls

    def generate_custom_voice(self, **request):
        return self._speak("custom", request, "speaker", "instruct")

    def generate_voice_clone(self, **request):
        return self._speak("clone", request, "voice_clone_prompt", "instruct_ids")

    def _speak(self, kind, request, *fields):
        self.calls.append((kind, request["text"], *(repr(request.get(field)) for field in fields)))
        return [np.zeros(10, dtype=np.float32)], 24000

    def _tokenize_texts(self, texts):
        return texts


class RecordingEngine(tts.TTSEngine):
    """The real dispatch. Only the models, the files and the mixer are replaced."""
    def __init__(self):
        super().__init__({"tts": {"mode": "local"}})
        self._synthesis_windows, self.calls = None, []

    def _init_local_custom(self):
        return StandInModel(self.calls)

    def _init_local_clone(self):
        return StandInModel(self.calls)

    def _ensure_local_lora_generation(self, path, generation=None):
        return StandInModel(self.calls), ("lora", path, generation)

    def _get_clone_prompt(self, speaker, voices):
        return voices[speaker]["ref_audio"], voices[speaker]["ref_text"]

    def generate_voice_design(self, description, sample_text, language=None, seed=-1, preview_path=None):
        self.calls.append(("design", sample_text, description, seed))
        handle, path = tempfile.mkstemp()
        os.close(handle)
        return path, 24000

    @staticmethod
    def _save_wav(audio, rate, path):
        Path(path).write_bytes(b"x")

    def get_requests(self, manager, voices, rows):
        """-> what each row asks the models for, or REFUSED. The voices of a group come in no special order."""
        answers = []
        settings = get_tts_model_settings(manager._read_config())
        for index, row in enumerate(rows):
            self.calls.clear()
            with (tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()),
                  patch.object(torch, "manual_seed", lambda seed: self.calls.append(("seed", seed))),
                  patch.object(tts, "publish_audio_output", return_value=True),
                  patch.object(tts, "mix_to_unison", lambda *args, **options: self.calls.append(("mix",)) or True)):
                try:
                    context = tts.get_pronunciation_render_context(voices, row, index, settings) if row.get("pronunciation_rules") else None
                    effective = manager.get_chunk_render_voice_config(voices, row["speaker"], row, index)
                    speaker = tts.get_render_speaker(row["speaker"], voices, effective)
                    line = {**row, "_pronunciation_context": context} if context else row
                    with ensure_occurrence_pronunciation_context(line, context):
                        spoken = self.generate_voice(row["text"], row.get("instruct", ""), speaker, effective, str(Path(folder, "line.wav")))
                except ValueError:
                    spoken = False
            requests, seed = [], None
            for call in self.calls:
                if call[0] == "seed":
                    seed = call
                else:
                    requests.append((seed, call))
                    seed = None
            answers.append(sorted(requests, key=repr) if spoken else REFUSED)
        return answers


def get_link_path(cards, name):
    """Every name from `name` over its links. A name is there twice if the links lead round in a circle."""
    path = [name]
    while len(path) == len(set(path)) and (link := tts.get_voice_alias(cards.get(path[-1]))) is not None:
        path.append(link)
    return path


def get_reached_names(cards, name):
    """Every name whose card decides how `name` sounds: over links, groups and the links of states."""
    reached, pending = set(), [name]
    while pending:
        name = pending.pop()
        if name not in reached:
            reached.add(name)
            card = cards.get(name) or {}
            states = card.get("versions")
            for part in (card, *(states.values() if isinstance(states, dict) else ())):
                link = tts.get_voice_alias(part)
                pending += [link] if link else part.get("members") or []
    return reached


def is_in_circle(cards, rows, index):
    """Whether the links of the line lead round in a circle. Then it has no voice that could be compared."""
    try:
        tts.get_chunk_voice_inputs(resolve_timeline_anchors(cards, rows), rows[index], index)
    except tts.VoiceAliasResolutionError:
        return True
    return False


@st.composite
def get_card(draw, name):
    others = st.sampled_from([other for other in NAMES if other != name])
    kind = draw(st.sampled_from(("voice", "voice", "voice", "never set", "link", "group", "state", "odd", "none")))
    voice = dict(draw(st.sampled_from(VOICES)))
    if kind == "never set":
        return dict(draw(st.sampled_from(NEVER_SET)))
    if kind == "link":
        return draw(st.sampled_from(({"alias": draw(others)}, {**UNSET, "alias_of": draw(others)}, {**voice, "alias_of": draw(others)})))
    if kind == "group":
        return {"type": "ensemble", "members": draw(st.lists(others, min_size=1, max_size=3)), "seed": 3}
    if kind == "state":
        state = draw(st.sampled_from((SERENA, CLONE, {"alias_of": draw(others)})))
        return {**voice, "versions": {"old": dict(state)}, "version_timeline": [{"from_index": 1, "from_uid": "@1", "version_id": "old"}]}
    if kind == "odd":
        return draw(st.sampled_from(({"type": "ensemble", "members": ["Nobody"]}, {**SERENA, "ref_text": 5}, {**SERENA, "style_timeline": {}},
                                     {**SERENA, "versions": 5}, {"alias_of": "Nobody"})))
    return voice if kind == "voice" else None


@st.composite
def get_book(draw):
    lines = [(draw(st.sampled_from(NAMES)), draw(st.sampled_from((f"The train number {i} came.",) * 3 + ("The train left.",))),
              draw(st.sampled_from(("", "quietly"))), draw(st.sampled_from(("keep",) * 4 + ("text", "instruct"))))
             for i in range(draw(st.integers(2, 5)))]
    cards = {name: draw(get_card(name)) for name in NAMES}
    if draw(st.booleans()):  # the usual case: one voice under two spellings
        cards["Al"] = copy.deepcopy(cards["Alice"]) if "Al" not in get_reached_names(cards, "Alice") else cards["Al"]
    scope = draw(st.sampled_from((None, None, (), ("speaker",), ("voice_sha256",))))
    return lines, draw(st.sampled_from(MAPPINGS)), {name: card for name, card in cards.items() if card is not None}, scope


def get_example(cards, scope=None):
    """Alice, Al and Carol speak one line each, and Al is joined into Alice."""
    return ([(name, f"The train number {name} came.", "", "keep") for name in ("Alice", "Al", "Carol")],
            {"Al": "Alice"}, {"Alice": dict(RYAN), "Al": dict(RYAN), "Carol": dict(SERENA), "Bob": dict(SERENA), **cards}, scope)


def get_change(state):
    """The fields of a card that speaks as `state` from the second line on."""
    return {"versions": {"old": state}, "version_timeline": [{"from_index": 1, "from_uid": "@1", "version_id": "old"}]}


def get_looping_example(cards, mapping=None):
    """Nobody chose a voice for Alice or Al. Ally, who joins them, speaks on the first line only."""
    lines = [(name, f"The train number {i} came.", "", "keep") for i, name in enumerate(("Ally", "Alice", "Al", "Ally"))]
    return lines, mapping or {"Al": "Alice", "Ally": "Alice"}, {"Alice": dict(UNSET), "Al": dict(UNSET), "Carol": dict(SERENA), **cards}, None


@st.composite
def get_timed_book(draw):
    """Alice's voice changes on two or three lines. Some lines were deleted in the Editor, and the review edits others."""
    names = draw(st.lists(st.sampled_from(("Alice", "Al", "Bob")), min_size=3, max_size=6))
    count = 2 * len(names)  # each line has a separator behind it
    deleted = draw(st.sets(st.integers(0, count - 1), max_size=3))
    starts = draw(st.lists(st.sampled_from([i for i in range(count) if i not in deleted]), min_size=2, max_size=3, unique=True))
    points = [(start, draw(st.integers(0, count)), draw(st.sampled_from(("group", "solo", "other")))) for start in starts]
    edits = draw(st.dictionaries(st.integers(0, len(names) - 1), st.sampled_from(("edit", "remove")), max_size=2))
    return names, deleted, points, edits


class ReviewKeepsAudioPropertyTests(unittest.TestCase):
    engine = RecordingEngine()

    def write_book(self, root, entries, cards, scope):
        """A finished book. Each line has a recording and a speech check, and may have a rule for one word."""
        def encode(value):
            return json.dumps(value).encode("utf-8")
        source, script = root / "source.txt", root / "annotated_script.json"
        source.write_text(" ".join(entry["text"] for entry in entries), encoding="utf-8")
        script.write_bytes(encode(entries))
        (root / "config.json").write_bytes(encode(gen_config()))
        (root / "state.json").write_bytes(encode({
            "active_book_id": "prop", "book_generation": "g1", "input_file_path": str(source), "script_generation_run_id": "f" * 32,
            "script_generation_base_sha256": hashlib.sha256(script.read_bytes()).hexdigest()}))
        selection = binding.capture_generation_selection(str(root), str(source))
        (root / binding.BINDING_NAME).write_bytes(encode(binding.make_script_selection_binding(
            selection["book_token"], selection["source_sha256"], script.read_bytes(), source_path=str(source))))
        manager = ProjectManager(str(root))
        Path(manager.voice_config_path).write_bytes(encode(cards))
        rows = manager.load_chunks()
        for card in cards.values():
            for point in card.get("version_timeline", ()):
                point["from_uid"] = rows[point["from_index"]]["uid"]
        Path(manager.voice_config_path).write_bytes(encode(cards))
        voices, settings = resolve_timeline_anchors(cards, rows), get_tts_model_settings(manager._read_config())
        for index, row in enumerate(rows):
            if scope is not None and "train" in row["text"]:
                context = {}
                if scope:
                    with contextlib.suppress(ValueError):  # a loop of links: there is no voice to bind the rule to
                        context = tts.get_pronunciation_render_context(voices, row, index, settings)
                rule = get_occurrence_pronunciation_candidates(row["text"], row["uid"], row["text"], "train")["candidates"][0]
                row["pronunciation_rules"] = [{**{key: value for key, value in rule.items() if key not in ("before", "after")}, "id": "r1",
                                               "state": "approved", "replacement": "trayn",
                                               "restrictions": {key: context[key] for key in scope if key in context}}]
            path = f"voicelines/{row['uid']}.wav"
            (root / path).write_bytes(row["uid"].encode())
            row.update(status="done", audio_path=path, audio_revision=f"{index + 1:032x}", take=1)
            row["_retained_take"] = make_retained_take(root, row)
            row["speech_verification"] = {"found": row["uid"], "input_digest": get_speech_verification_chunk_digest(row)}
        manager.save_chunks(rows)
        return manager, script

    def get_requests(self, manager, cards, rows):
        """-> (the requests of the rows, the requests of every name at the start of the book)"""
        voices = resolve_timeline_anchors(cards, rows)
        starts = [self.engine.get_requests(manager, voices, [{"speaker": name, "text": "Probe.", "uid": "probe"}])[0] for name in NAMES]
        return self.engine.get_requests(manager, voices, rows), dict(zip(NAMES, starts, strict=True))

    # #4230: the group starts at Alice's first line. The other change is on Al's line, which gets a new UID.
    @example((["Bob", "Alice", "Al", "Alice"], {0, 1}, [(2, 2, "group"), (4, 2, "solo")], {}))
    @example((["Bob", "Alice", "Al", "Alice"], {0, 1}, [(4, 2, "solo"), (2, 2, "group")], {2: "edit"}))
    @example((["Al", "Alice", "Al", "Alice"], {1}, [(0, 0, "group"), (4, 0, "other")], {2: "remove"}))
    @given(get_timed_book())
    def test_a_join_leaves_every_voice_change_at_its_line(self, book):
        names, deleted, points, edits = book
        before, after = [], []
        for index, name in enumerate(names):
            line = {"speaker": name, "text": f"The train number {index} came.", "instruct": ""}
            pause = {"speaker": SEPARATOR, "text": f"Pause {index}.", "instruct": ""}
            before += [line, pause]
            text = line["text"] + " Late." * (edits.get(index) == "edit")
            after += [{**line, "speaker": "Alice" if name == "Al" else name, "text": text}] * (edits.get(index) != "remove") + [pause]
        cards = {"Alice": CLONE, "Al": RYAN, "Bob": SERENA, SEPARATOR: {**RYAN, "seed": 1}}
        with tempfile.TemporaryDirectory() as folder, patch.object(os, "fsync"):
            root = Path(folder)
            manager, script = self.write_book(root, before, cards, None)
            rows = manager.load_chunks()
            cards["Alice"] = {**CLONE, "versions": {"group": {"type": "ensemble", "members": ["Al", "Bob"]}, "solo": CLONE, "other": SERENA},
                              "version_timeline": [{"from_index": recorded, "from_uid": rows[start]["uid"], "version_id": version}
                                                   for start, recorded, version in points]}
            Path(manager.voice_config_path).write_text(json.dumps(cards), encoding="utf-8")
            rows = [{**row, "id": index} for index, row in enumerate(row for row in rows if row["id"] not in deleted)]
            manager.save_chunks(rows)
            binding.publish_controlled_script_edit(
                folder, script.read_bytes(), json.dumps(after).encode("utf-8"), voice_config_path=manager.voice_config_path,
                voice_mapping={"Al": "Alice"}, remap_voice_config=review_script._remapped_voice_config)
            saved = json.loads(Path(manager.voice_config_path).read_text(encoding="utf-8"))
            new_rows = ProjectManager(folder).load_chunks()
        self.assertEqual(RYAN, saved.get("Al", RYAN))
        self.assertEqual(sorted(version for _, _, version in points),
                         sorted(point["version_id"] for point in saved["Alice"]["version_timeline"]))
        new_uids = {row["uid"] for row in new_rows}
        if any(row["status"] == "done" for row in new_rows):
            for point in saved["Alice"]["version_timeline"]:
                if point["from_index"] < len(new_rows):
                    self.assertIn(point["from_uid"], new_uids)
        places = {row["uid"]: index for index, row in enumerate(new_rows) if row["status"] == "done"}
        old_card, new_card = (resolve_timeline_anchors(voices, lines)["Alice"] for voices, lines in ((cards, rows), (saved, new_rows)))
        for index, row in enumerate(rows):
            if row["speaker"] == "Alice" and not edits.get(int(row["text"].split()[3])):
                self.assertIn(row["uid"], places)
                self.assertEqual(tts.active_version_id(old_card, index), tts.active_version_id(new_card, places[row["uid"]]))

    def test_a_join_with_no_previous_card_still_speaks_after_the_change(self):
        point = {"from_index": 1, "from_uid": "@1", "version_id": "old"}
        al = {**RYAN, "versions": {"old": {"alias_of": "Alice"}}, "version_timeline": [point]}
        saved, _ = review_script._remapped_voice_config({"Al": al}, {"Al": "Alice"})
        rows = [{"speaker": "Alice", "text": f"Line {i}.", "uid": f"@{i}"} for i in range(5)]
        with tempfile.TemporaryDirectory() as folder:
            manager = ProjectManager(folder)
            expected = self.engine.get_requests(manager, {"Alice": RYAN}, rows)
            self.assertNotIn(REFUSED, expected)
            self.assertEqual(expected, self.engine.get_requests(manager, resolve_timeline_anchors(saved, rows), rows))
        self.assertEqual([point], saved["Alice"]["version_timeline"])
        self.assertIsNone(tts.get_voice_alias(saved["Alice"]["versions"]["old"]))

    def test_a_review_join_keeps_delivery_versions_out_of_the_saved_card(self):
        from delivery_clips import is_delivery_version_id

        anchor = 2
        source_version = {"alias_of": "Reader", "label": "Old"}
        source = {
            **CLONE,
            "versions": {"old": source_version},
            "version_timeline": [{"from_index": anchor, "version_id": "old"}],
            "delivery_clips": {"whisper": {
                "ref_audio": "designed_voices/whisper.wav", "ref_text": "Whisper.",
                "for_ref_audio": CLONE["ref_audio"], "sha256": "a" * 64,
            }},
        }
        reader = {**SERENA, "versions": {"old": {"alias_of": "Alice"}},
                  "version_timeline": [{"from_index": anchor, "version_id": "old"}]}
        before = [
            {"speaker": name, "text": f"Line {i}.", "instruct": ""}
            for i, name in enumerate(("Al", SEPARATOR, "Al", SEPARATOR, "Al"))
        ]
        after = [{**row, "speaker": "Alice"} if row["speaker"] == "Al" else row for row in before]
        for clip_line in (0, anchor):
            with self.subTest(clip_line=clip_line), tempfile.TemporaryDirectory() as folder, patch.object(os, "fsync"):
                root = Path(folder)
                cards = {"Al": copy.deepcopy(source), "Reader": copy.deepcopy(reader), SEPARATOR: RYAN}
                cards["Al"]["delivery_lines"] = [{"from_index": clip_line, "clip": "whisper"}]
                manager, script = self.write_book(root, before, cards, None)
                binding.publish_controlled_script_edit(
                    folder, script.read_bytes(), json.dumps(after).encode(),
                    voice_config_path=manager.voice_config_path, voice_mapping={"Al": "Alice"},
                    remap_voice_config=review_script._remapped_voice_config)
                saved = json.loads(Path(manager.voice_config_path).read_text())
                card = saved["Alice"]
                self.assertFalse(any(is_delivery_version_id(key) for key in card["versions"]))
                self.assertEqual({"old": {"label": "Old"}}, card["versions"])
                self.assertEqual(cards["Al"]["version_timeline"], card["version_timeline"])
                self.assertEqual(cards["Al"]["delivery_lines"], card["delivery_lines"])
                rows = manager.load_chunks()
                requests, _ = self.get_requests(manager, saved, rows)
                self.assertNotIn(REFUSED, requests)
                self.assertIn("whisper.wav", repr(requests[clip_line]))
                self.assertIn("a.wav", repr(requests[anchor if clip_line == 0 else 0]))

    # The bug that this feature repairs: one voice, stored in two forms.
    @example(get_example({"Al": VOICES[4]}))
    # Five faults of the first version. 1: the card is linked to the joined name, as the Voices page saves it.
    @example(get_example({"Alice": {**UNSET, "alias_of": "Al"}, "Al": dict(CLONE)}))
    # 2: a rule for one voice stops applying, because the voice has another name now.
    @example(get_example({"Carol": {"alias_of": "Al"}}, ("voice_sha256",)))
    @example(get_example({"Carol": {"type": "ensemble", "members": ["Al", "Bob"]}}, ("voice_sha256",)))
    # 3: what a speech check found is lost (every book). 4: an odd card of a line that no join reaches.
    @example(get_example({"Carol": {"type": "ensemble", "members": ["Nobody"]}}))
    @example(get_example({"Carol": {**SERENA, "ref_text": 5}}))
    # 5: the older name of a link.
    @example(get_example({"Al": {"alias": "Bob"}}))
    @example(get_example({"Al": {"alias": "Alice"}, "Carol": {"alias": "Al"}}))
    @example(get_example({"Alice": {**RYAN, "alias_of": "Bob"}, "Bob": {"alias_of": "Alice"},
                          "Dora": {"alias_of": "Al"}}))
    @example(get_example({"Alice": {"alias_of": "Bob"}, "Al": SERENA,
                          "Bob": {"alias_of": "Bob", "versions": {"solo": {**RYAN, "alias_of": ""}},
                                  "version_timeline": [{"from_index": 0, "version_id": "solo"}]}}))
    @example(get_example({"Alice": {"type": "ensemble", "members": ["Al"], "seed": 3}, "Dora": {"alias": "Al"}}))
    @example(get_example({"Alice": {"type": "ensemble", "members": ["Al", "Ally"], "seed": 3},
                          "Ally": {}, "Bob": {"alias": "Al"}}))
    @example(get_example({"Al": {**RYAN, "versions": {"old": SERENA},
                                 "version_timeline": [{"from_index": 1, "version_id": "old"}]},
                          "Alice": SERENA, "Carol": {"alias_of": "Al"}}))
    # Nobody chose a voice for Alice. A note on her card is no voice.
    @example(get_example({"Alice": dict(UNSET), "Al": dict(CLONE)}))
    @example(get_example({"Alice": {"description": "A note."}, "Al": dict(CLONE)}))
    @example(get_example({"Carol": {"type": "ensemble", "members": ["Bob", "Al", "Bob"]}}))
    # #4248: Al borrows Alice on later lines. Ally supplies an independent voice.
    @example(([
        ("Alice", f"The train number {i} came.", "", "keep") for i in range(5)
    ], {"Al": "Alice", "Ally": "Alice"}, {
        "Alice": UNSET, "Ally": SERENA, "Bob": RYAN, "Carol": RYAN, "Dora": RYAN,
        "Al": {**RYAN, "versions": {"old": {"alias_of": "Alice"}},
               "version_timeline": [{"from_index": 1, "from_uid": "@1", "version_id": "old"}]},
    }, None))
    # #4438: Ally's voice works on the first line. Then a change of the card that she is linked to leads back to her.
    @example(get_looping_example({"Ally": {**RYAN, "alias_of": "Dora"}, "Dora": {**RYAN, **get_change({"alias_of": "Ally"})}}))
    @example(get_looping_example({"Ally": {**SERENA, "alias_of": "Bob"}, "Bob": {"alias": "Dora"},
                                  "Dora": {**CLONE, **get_change({"alias_of": "Bob"})}}))
    @example(get_looping_example({"Ally": {**RYAN, **get_change({"alias_of": "Dora"})}, "Dora": {"alias_of": "Ally"}}))
    @example(get_looping_example({"Ally": {**RYAN, "alias_of": "Dora"}, "Dora": {**RYAN, **get_change({"alias_of": "Ally"})}},
                                 {"Ally": "Al", "Al": "Alice"}))
    # #4485 + #4233: joining a group into a member of another group must not nest groups.
    @example(([("Alice", "The train number 0 came.", "", "keep"), ("Alice", "The train number 1 came.", "", "keep")],
              {"Bob": "Carol"},
              {"Alice": dict(RYAN), "Al": dict(RYAN), "Ally": {"type": "ensemble", "members": ["Carol"], "seed": 3},
               "Bob": {"type": "ensemble", "members": ["Alice"], "seed": 3}, "Carol": dict(UNSET), "Dora": dict(RYAN)}, None))
    @example(([("Alice", "The train number 0 came.", "", "keep"), ("Alice", "The train number 1 came.", "", "keep")],
              {"Bob": "Carol", "Al": "Carol"},
              {"Alice": dict(RYAN), "Al": dict(SERENA), "Ally": {"type": "ensemble", "members": ["Carol"], "seed": 3},
               "Bob": {"type": "ensemble", "members": ["Alice"], "seed": 3}, "Carol": dict(UNSET), "Dora": dict(RYAN)}, None))
    @example(get_example({"Alice": {"type": "ensemble", "members": ["Bob"], "seed": 3},
                          "Carol": {"type": "ensemble", "members": ["Dora"], "seed": 3},
                          "Dora": {"alias_of": "Al"}}))
    @example(get_example({"Alice": {"type": "ensemble", "members": ["Bob"], "seed": 3},
                          "Carol": {"type": "ensemble", "members": ["Al", "Bob"], "seed": 3},
                          "Dora": {"alias_of": "Al"}}))
    @given(get_book())
    def test_a_join_keeps_chosen_voices_and_the_audio_of_every_line_that_sounds_the_same(self, book):
        lines, mapping, cards, scope = copy.deepcopy(book)
        joined = get_joined_names(mapping)
        before, after = [], []
        for index, (name, text, instruct, edit) in enumerate(lines):
            before += [{"speaker": name, "text": text, "instruct": instruct}, {"speaker": SEPARATOR, "text": f"Pause {index}.", "instruct": ""}]
            after += [{"speaker": joined.get(name, name), "text": text + " Late." * (edit == "text"),
                       "instruct": "loudly" if edit == "instruct" else instruct}, dict(before[-1])]
        cards[SEPARATOR] = {**RYAN, "seed": 1}
        with tempfile.TemporaryDirectory() as folder, patch.object(os, "fsync"):  # the wait for the disk is most of the time
            root = Path(folder)
            manager, script = self.write_book(root, before, cards, scope)
            old_rows = manager.load_chunks()
            old_requests, old_voices = self.get_requests(manager, cards, old_rows)
            binding.publish_controlled_script_edit(
                str(root), script.read_bytes(), json.dumps(after).encode("utf-8"), voice_config_path=manager.voice_config_path,
                voice_mapping=mapping, remap_voice_config=review_script._remapped_voice_config)
            new_cards = json.loads(Path(manager.voice_config_path).read_text(encoding="utf-8"))
            rows = ProjectManager(folder).load_chunks()
            new_requests, new_voices = self.get_requests(manager, new_cards, rows)
            recordings = {row["uid"]: (root / row["audio_path"]).read_bytes().decode() for row in rows if row["status"] == "done"}

        self.assertEqual(len(old_rows), len(rows))
        in_join = {*joined, *joined.values()}
        in_circle = {index for index in range(len(old_rows)) if is_in_circle(cards, old_rows, index)}
        for index, (old, row, entry) in enumerate(zip(old_rows, rows, after, strict=True)):
            kept = row["status"] == "done"
            same_request = old_requests[index] == new_requests[index]
            edited = (before[index]["text"], before[index]["instruct"]) != (entry["text"], entry["instruct"])
            unique = all([item["text"] for item in items].count(entry["text"]) == 1 for items in (before, after))
            reached = bool(in_join & get_reached_names(cards, old["speaker"]))
            event(f"kept={kept} reached={reached} edited={edited} same={same_request}")
            if kept:
                origin = next(i for i, item in enumerate(old_rows) if item["uid"] == row["uid"])
                self.assertEqual((entry["speaker"], entry["text"], row["uid"]), (row["speaker"], row["text"], recordings[row["uid"]]))
                # As before this repair: a finished line stays when its group had Al in it and nobody chose a voice for him.
                unset_member = any(set((cards.get(item) or {}).get("members", ())) & {item for item in joined if cards.get(item) in NEVER_SET}
                                   for item in get_reached_names(cards, old["speaker"]))
                if not (unset_member and new_requests[index] == REFUSED and old["speaker"] == row["speaker"]):
                    self.assertIn(old_requests[origin], (new_requests[index], REFUSED), "old audio on a line that sounds different now")
                self.assertEqual({"found": row["uid"], "input_digest": get_speech_verification_chunk_digest(row)}, row["speech_verification"])
            elif unique and not edited:
                self.assertTrue(reached or index in in_circle, "a line that no join reaches lost its audio")
                self.assertFalse(same_request and old_requests[index] != REFUSED, "the line sounds the same but lost its audio")

        def leads_to_group(card_map, speaker):
            return any((card_map.get(item) or {}).get("type") == "ensemble"
                       or any(isinstance(st_card, dict) and st_card.get("type") == "ensemble"
                              for st_card in ((card_map.get(item) or {}).get("versions") or {}).values()
                              if isinstance((card_map.get(item) or {}).get("versions"), dict))
                       for item in get_reached_names(card_map, speaker))

        def containing_groups(card_map, speaker):
            return [owner for owner, card in card_map.items()
                    if owner != speaker and (card or {}).get("type") == "ensemble"
                    and speaker in get_reached_names(card_map, owner)]

        for name in set(NAMES) - set(joined):
            old, new = old_voices[name], new_voices[name]
            sources = [source for source, root in joined.items() if root == name and source in cards]
            # The voices of a group change with the join: one voice less, or a group in the group, which generation refuses.
            through_group = any((cards.get(item) or {}).get("type") == "ensemble" and in_join & get_reached_names(cards, item)
                                for item in get_reached_names(cards, name))
            # A link to a joined name that has no card leads nowhere, before and after.
            path = get_link_path(cards, name)
            link = next((item for item in path[1:] if item in cards.keys() & joined.keys() | set(joined.values())), None)
            if through_group:
                continue
            if link is not None and name not in in_join:
                target = joined.get(link, link)
                self_group_member = (link in joined and (cards.get(target) or {}).get("type") == "ensemble"
                                     and link in get_reached_names(cards, target))
                group_member_link = (bool(containing_groups(cards, name))
                                     and (leads_to_group(cards, target) or leads_to_group(new_cards, target)))
                if self_group_member or group_member_link:
                    # Redirecting a member into its own group (loop) or another group (nesting) is refused (#4233, #4485).
                    self.assertEqual(cards[link], new_cards.get(link))
                    self.assertEqual(old, new)
                else:
                    self.assertEqual(new_voices[target], new, f"{name} does not follow the link to {link}")
            elif not sources or (cards.get(name, {}) not in NEVER_SET and (old != REFUSED or len(path) == len(set(path)))):
                self.assertEqual(old, new, f"{name} speaks with another voice")
            else:
                # A loop cannot supply a chosen voice. A working source can repair it.
                # The first joined card that somebody chose, that can speak, does not lead back to this character,
                # and does not nest a group inside a surviving working group (#4233, #4485).
                working_parents = [owner for owner in containing_groups(cards, name)
                                   if owner not in joined and old_voices[owner] != REFUSED]
                candidates = [source for source in sources if cards[source] not in NEVER_SET and old_voices[source] != REFUSED
                              and not in_join & (get_reached_names(cards, source) - {source})]
                chosen = [old_voices[source] for source in candidates
                          if not (working_parents and leads_to_group(cards, source))]
                for parent in working_parents:
                    self.assertNotEqual(REFUSED, new_voices[parent], f"working group {parent} broke after join into {name}")
                if candidates and not chosen:
                    self.assertEqual(old, new, f"{name} should keep its voice instead of nesting a group")
                else:
                    self.assertIn(new, chosen[:1] or [old, *(old_voices[source] for source in sources)], f"{name} does not get a chosen voice")


class FileReadingEngine(RecordingEngine):
    """The dispatch with the real readers of the recording, the adapter folder and the TTS mode. Nothing is heard or sent."""
    def __init__(self, mode):
        super().__init__()
        self._mode = mode

    def _get_clone_prompt(self, speaker, voices):
        card = voices[speaker]
        path, recording = get_adapter_asset_snapshot(tts._resolve_asset_path(card["ref_audio"] or ""), recording=True)
        if not card["ref_text"] or not recording:
            raise ValueError("no reference")
        return path, card["ref_text"]

    def _ensure_local_lora_generation(self, path, generation=None):
        with ensure_adapter_generation_snapshot(path):
            return super()._ensure_local_lora_generation(path, generation)

    def _external_single(self, generate, output_path):
        return generate(output_path, None)

    def _external_generate_custom(self, *args, **options):
        return True

    def _external_generate_clone(self, text, speaker, voices, *args, **options):
        return bool(self._get_clone_prompt(speaker, voices))

    def speaks(self, cards, name, line):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(tts, "publish_audio_output", return_value=True), patch.object(tts, "mix_to_unison", return_value=True):
            try:
                speaker, effective, _ = tts.get_chunk_render_voice_selection(cards, name, {}, line)
                return bool(self.generate_voice("It rained.", "", speaker, effective, str(Path(folder, "line.wav"))))
            except (OSError, RuntimeError, ValueError):
                return False


class JoinAgreesWithDispatchTests(unittest.TestCase):
    """The join has its own list of what a voice needs. The dispatch decides whether that list is right."""
    def test_al_gives_his_voice_exactly_if_the_dispatch_speaks_all_his_lines(self):
        clone = {**CLONE, "ref_audio": "designed_voices/a.wav"}
        lora = {"type": "lora", "adapter_id": "a", "adapter_path": "lora_models/a", "seed": 3}
        design = {"type": "design", "description": "Low.", "seed": 3}
        voices = {
            "preset": SERENA, "clone": clone, "clone without text": {**clone, "ref_text": ""}, "clone without recording": {**clone, "ref_audio": ""},
            "recording gone": {**clone, "ref_audio": "designed_voices/gone.wav"}, "recording empty": {**clone, "ref_audio": "designed_voices/empty.wav"},
            "recording is a folder": {**clone, "ref_audio": "designed_voices"}, "recording in a renamed adapter": {**clone, "ref_audio": "lora_models/before/ref_sample.wav"},
            "path outside the book": {**clone, "ref_audio": "../a.wav"}, "adapter": lora, "adapter renamed": {**lora, "adapter_path": "lora_models/before"},
            "adapter gone": {**lora, "adapter_path": "lora_models/gone"}, "adapter half there": {**lora, "adapter_path": "lora_models/half"},
            "adapter not picked": {**lora, "adapter_path": ""}, "design": design,
            "recording too large": {**clone, "ref_audio": "designed_voices/large.wav"},
            "large renamed recording": {**clone, "ref_audio": "lora_models/before/large.bin"}}
        if can_symlink():
            voices["recording is a link"] = {**clone, "ref_audio": "designed_voices/linked.wav"}
            voices["recording in a linked bundle folder"] = {
                **clone, "ref_audio": "lora_models/a/linked/ref_sample.wav"}
            voices["recording in a real bundle folder"] = {
                **clone, "ref_audio": "lora_models/a/real/ref_sample.wav"}
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": folder}), \
                patch("voice_manifest.MAX_VOICE_ASSET_BYTES", 8):
            for name in ("designed_voices", "lora_models/a", "lora_models/half"):
                Path(folder, name).mkdir(parents=True)
            for name in ("designed_voices/a.wav", "lora_models/half/adapter_config.json", *(f"lora_models/a/{name}" for name in GENERATION_FILES)):
                Path(folder, name).write_bytes(b"RIFF")
            Path(folder, "designed_voices/empty.wav").write_bytes(b"")
            Path(folder, "designed_voices/large.wav").write_bytes(b"RIFF large")
            Path(folder, "lora_models/a/large.bin").write_bytes(b"RIFF large")
            if "recording is a link" in voices:
                Path(folder, "designed_voices/linked.wav").symlink_to(Path(folder, "designed_voices/a.wav"))
                bundle = Path(folder, "lora_models/a")
                (bundle / "real").mkdir()
                (bundle / "real/ref_sample.wav").write_bytes(b"RIFF")
                (bundle / "linked").symlink_to(bundle / "real", target_is_directory=True)
                Path(folder, "lora_models/adapter_id_aliases.json").write_text(
                    json.dumps({"version": 1, "aliases": {"before": "a"}}), encoding="utf-8")
            Path(folder, "lora_models/manifest.json").write_text(json.dumps([{"id": "a", "previous_ids": ["before"]}]), encoding="utf-8")
            seen = set()
            for mode in ("local", "external"):
                engine, is_usable = FileReadingEngine(mode), partial(review_script._is_voice_usable, config={"tts": {"mode": mode}})
                for label, voice in voices.items():
                    change = {"versions": {"v": voice}, "version_timeline": [{"from_index": 2, "version_id": "v"}]}
                    for shape, al in (("card", voice), ("link", {"alias_of": "Dora"}), ("group", {"type": "ensemble", "members": ["Bob", "Dora"]}),
                                      ("change", {**SERENA, **change}), ("change of the target", {"alias_of": "Eve"})):
                        cards = {"Alice": UNSET, "Al": al, "Bob": RYAN, "Dora": voice, "Eve": {**SERENA, **change}}
                        with self.subTest(label, shape=shape, mode=mode):
                            speaks = all(engine.speaks(cards, "Al", line) for line in (0, 2))
                            joined = review_script._remapped_voice_config(copy.deepcopy(cards), {"Al": "Alice"}, is_usable=is_usable)[0]["Alice"]
                            self.assertEqual(speaks, any(joined.get(field) != UNSET.get(field) for field in ("type", "voice", "alias_of", "members", "versions")))
                            seen.add(speaks)
            self.assertEqual({True, False}, seen)


if __name__ == "__main__":
    unittest.main()
