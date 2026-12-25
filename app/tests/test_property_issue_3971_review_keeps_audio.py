"""Property tests for #3971: review speaker joins with alternate voice-card spellings keep chosen voices and matching audio.

Random books store voice cards under alternate spellings (case, accents, punctuation) and go through the real
`publish_controlled_script_edit` pipeline. `RecordingEngine` judges what each line asks the engine for before and
after the review. All text and voices are synthetic.
"""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import event, example, given, settings, strategies as st

from project import ProjectManager
import review_script
import script_selection_binding as binding
from speaker_identity import get_joined_names
from speech_verification_receipt import get_speech_verification_chunk_digest
from take_retention import make_retained_take
from tests import hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from tests.test_generation_model_binding import config as gen_config
from tests.test_property_review_keeps_audio import CLONE, RecordingEngine, REFUSED, RYAN, SEPARATOR, SERENA, UNSET
import tts

ALICE_SPELLINGS = ("Alice", "ALICE", "alice", "Alice.")
AL_SPELLINGS = ("Al", "AL", "al", "Al.")
JOSE_SPELLINGS = ("Jose", "JOS\u00c9", "Jos\u00e9", "jose.")
CHOSEN_VOICES = (
    RYAN,
    SERENA,
    CLONE,
    {**SERENA, "character_style": "stern"},
    {**CLONE, "ref_audio": "designed_voices/b.wav"},
)
OPTIONAL_VOICES = (None, UNSET, {}, {"description": "A note."}, *CHOSEN_VOICES)


@st.composite
def get_spelling_book(draw):
    pair = draw(st.sampled_from((("Al", "Alice", AL_SPELLINGS, ALICE_SPELLINGS), ("Joe", "Jose", ("Joe", "JOE"), JOSE_SPELLINGS))))
    src_script, dst_script, src_spellings, dst_spellings = pair
    dst_card_key = draw(st.sampled_from(dst_spellings))
    src_card_key = draw(st.sampled_from(src_spellings))
    dst_card = draw(st.sampled_from(OPTIONAL_VOICES))
    src_card = draw(st.sampled_from(OPTIONAL_VOICES))
    carol_links = draw(st.sampled_from(("none", "dst", "src")))
    include_edit = draw(st.booleans())
    cards = {"Bob": dict(RYAN)}
    if dst_card is not None:
        cards[dst_card_key] = dict(dst_card)
    if src_card is not None:
        cards[src_card_key] = dict(src_card)
    if carol_links == "dst" and dst_card_key in cards:
        cards["Carol"] = {"alias_of": dst_card_key, "seed": -1}
    elif carol_links == "src" and src_card_key in cards:
        cards["Carol"] = {"alias_of": src_card_key, "seed": -1}
    else:
        cards["Carol"] = dict(SERENA)
    return src_script, dst_script, cards, include_edit


class ReviewVoiceSpellingPropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        self.assertEqual(hypothesis_profile.PROFILE_NAME, settings._current_profile)

    def _write_book(self, root, script, cards):
        Path(root, "state.json").write_text(json.dumps({"input_file_path": str(root / "source.txt")}), encoding="utf-8")
        Path(root, "source.txt").write_text(" ".join(entry["text"] for entry in script), encoding="utf-8")
        Path(root, "config.json").write_text(json.dumps(gen_config()), encoding="utf-8")
        Path(root, "voice_config.json").write_text(json.dumps(cards), encoding="utf-8")
        script_path = Path(root, "annotated_script.json")
        script_bytes = json.dumps(script).encode("utf-8")
        script_path.write_bytes(script_bytes)
        selection = binding.capture_generation_selection(str(root), str(root / "source.txt"))
        Path(root, binding.BINDING_NAME).write_bytes(json.dumps(binding.make_script_selection_binding(
            selection["book_token"], selection["source_sha256"], script_bytes, source_path=str(root / "source.txt"),
        )).encode("utf-8"))
        manager = ProjectManager(str(root))
        rows = manager.load_chunks()
        for index, row in enumerate(rows):
            rel = f"audio_chunks/chunk_{index:04d}.wav"
            Path(root, rel).parent.mkdir(parents=True, exist_ok=True)
            Path(root, rel).write_bytes(row["uid"].encode("utf-8"))
            row.update(
                status="done",
                audio_path=rel,
                speech_verification={"found": row["uid"], "input_digest": get_speech_verification_chunk_digest(row)},
            )
            row["_retained_take"] = make_retained_take(str(root), row)
        manager.save_chunks(rows)
        return manager, script_path

    # Pin the exact #3971 bug: Alice saved under ALICE (CLONE), Al saved under Al (SERENA), join Al -> Alice.
    @example(("Al", "Alice", {"ALICE": dict(CLONE), "Al": dict(SERENA), "Bob": dict(RYAN), "Carol": {"alias_of": "ALICE", "seed": -1}}, False))
    @example(("Al", "Alice", {"ALICE": dict(UNSET), "Al": dict(CLONE), "Bob": dict(RYAN), "Carol": dict(SERENA)}, False))
    @example(("Joe", "Jose", {"JOS\u00c9": dict(CLONE), "JOE": dict(SERENA), "Bob": dict(RYAN), "Carol": {"alias_of": "JOS\u00c9", "seed": -1}}, False))
    @given(get_spelling_book())
    def test_alternate_spelling_join_keeps_chosen_voices_and_matching_audio(self, scenario):
        src_script, dst_script, cards, include_edit = copy.deepcopy(scenario)
        mapping = {src_script: dst_script}
        joined = get_joined_names(mapping)
        lines = [
            (dst_script, "Morning at the station."),
            ("Bob", "A brief pause."),
            (src_script, "The train arrived on time."),
            ("Carol", "It left again."),
        ]
        before, after = [], []
        for index, (speaker, text) in enumerate(lines):
            before += [{"speaker": speaker, "text": text, "instruct": ""}, {"speaker": SEPARATOR, "text": f"Pause {index}.", "instruct": ""}]
            new_text = text + " Late." if (include_edit and index == 2) else text
            after += [{"speaker": joined.get(speaker, speaker), "text": new_text, "instruct": ""}, dict(before[-1])]
        cards[SEPARATOR] = {**RYAN, "seed": 1}

        engine = RecordingEngine()
        with tempfile.TemporaryDirectory() as folder, patch.object(os, "fsync"):
            root = Path(folder)
            manager, script_path = self._write_book(root, before, cards)
            old_rows = manager.load_chunks()
            old_requests = engine.get_requests(manager, cards, old_rows)
            binding.publish_controlled_script_edit(
                str(root),
                script_path.read_bytes(),
                json.dumps(after).encode("utf-8"),
                voice_config_path=manager.voice_config_path,
                voice_mapping=mapping,
                remap_voice_config=review_script._remapped_voice_config,
            )
            new_cards = json.loads(Path(manager.voice_config_path).read_text(encoding="utf-8"))
            rows = ProjectManager(folder).load_chunks()
            new_requests = engine.get_requests(manager, new_cards, rows)
            recordings = {row["uid"]: (root / row["audio_path"]).read_bytes().decode("utf-8") for row in rows if row["status"] == "done"}

        self.assertEqual(len(old_rows), len(rows))
        dst_old_key = tts.get_voice_config_key(dst_script, cards)
        dst_had_chosen = dst_old_key in cards and review_script._has_own_voice(dst_old_key, cards[dst_old_key])
        if dst_had_chosen:
            # Target had a chosen voice under any spelling -> must never be hijacked by the joined source.
            self.assertEqual(old_requests[0], new_requests[0], f"{dst_script} lost chosen voice from {dst_old_key}")

        for index, (row, entry) in enumerate(zip(rows, after, strict=True)):
            kept = row["status"] == "done"
            same_request = old_requests[index] == new_requests[index]
            edited = before[index]["text"] != entry["text"]
            event(f"kept={kept} same={same_request} edited={edited} dst_chosen={dst_had_chosen}")
            if kept:
                self.assertEqual((entry["speaker"], entry["text"], row["uid"]), (row["speaker"], row["text"], recordings[row["uid"]]))
                self.assertIn(old_requests[index], (new_requests[index], REFUSED), "kept audio on a line that sounds different now")
                self.assertEqual({"found": row["uid"], "input_digest": get_speech_verification_chunk_digest(row)}, row["speech_verification"])
            elif not edited:
                self.assertFalse(same_request and old_requests[index] != REFUSED, f"line {index} sounds identical but lost its audio")


if __name__ == "__main__":
    unittest.main()
