"""Property test: review speaker merges keep audio iff sound, text, and settings match (#3753).

Fails on unchanged origin/main and when either half of the repair
(`_remapped_voice_config` or `get_publication_plan`) is undone.
All text and voices are synthetic.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from hypothesis import example, given, strategies as st

from project import ProjectManager
import review_script
import script_selection_binding as binding
from take_retention import make_retained_take
from tests import hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from tests.test_generation_model_binding import config as gen_config
from tts import voice_category
from voice_candidates import BLANK_WHEN_ABSENT, USED_BY_CATEGORY, get_voice_identity


SPEAKER_POOL = ("Alice", "Al", "Ally", "Bob", "Carol")
SEP_SPEAKER = "NarratorSep"


def _encode(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")


@st.composite
def voice_card_strategy(draw):
    kind = draw(st.sampled_from(("custom", "clone", "design", "lora")))
    seed_val = draw(st.sampled_from((-1, 7, 42, "42")))
    style = draw(st.sampled_from((None, "", "whispering")))
    if kind == "custom":
        card = {"voice": draw(st.sampled_from(("Ryan", "Serena"))), "seed": seed_val}
        if draw(st.booleans()):
            card["type"] = "custom"
    elif kind == "clone":
        card = {
            "type": "clone",
            "ref_audio": draw(st.sampled_from(("designed_voices/a.wav", "designed_voices/b.wav"))),
            "ref_text": draw(st.sampled_from(("Ref one.", "Ref two."))),
            "seed": seed_val,
        }
    elif kind == "design":
        card = {
            "type": "design",
            "description": draw(st.sampled_from(("Warm voice.", "Low voice."))),
            "seed": seed_val,
        }
    else:
        card = {
            "type": draw(st.sampled_from(("lora", "builtin_lora"))),
            "adapter_id": draw(st.sampled_from(("label_a", "label_b"))),
            "adapter_path": draw(st.sampled_from(("lora_models/a", "lora_models/b"))),
            "seed": seed_val,
        }
    if style is not None:
        card["character_style"] = style
    # Optionally add stale leftover fields from an earlier voice category or blank boxes.
    if draw(st.booleans()) and kind != "clone":
        card["ref_text"] = draw(st.sampled_from(("stale ref", "")))
    if draw(st.booleans()) and kind != "design":
        card["description"] = "unused persona note"
    if draw(st.booleans()):
        card["default_style"] = ""
    return card


def _oracle_sound(card):
    """Independent reference oracle for what a single non-ensemble card sounds like."""
    kind = voice_category(card)
    used = {
        k: v for k, v in (card or {}).items()
        if v is not None and USED_BY_CATEGORY.get(k, kind) == kind
    }
    if kind != "design":
        used.pop("description", None)
    if used.get("adapter_path"):
        used.pop("adapter_id", None)
    ident = get_voice_identity({"voice": "Ryan", **used, "type": kind})
    return {k: v for k, v in ident.items() if k not in BLANK_WHEN_ABSENT or v not in (None, "")}


@st.composite
def merge_scenario_strategy(draw):
    # Pick 2-4 character lines separated by NarratorSep so chunks stay 1-to-1 with entries.
    n_lines = draw(st.integers(min_value=2, max_value=4))
    speakers = [draw(st.sampled_from(SPEAKER_POOL)) for _ in range(n_lines)]
    texts = [draw(st.sampled_from((f"Line {i} text.", "Shared line."))) for i in range(n_lines)]
    instructs = [draw(st.sampled_from(("", "quietly"))) for _ in range(n_lines)]
    edit_flags = [draw(st.sampled_from(("none", "text", "instruct"))) for _ in range(n_lines)]
    # Build an acyclic merge mapping (including possible 2-hop chains Ally -> Al -> Alice).
    mapping_choice = draw(st.sampled_from((
        {"Al": "Alice"},
        {"Al": "Alice", "Ally": "Alice"},
        {"Ally": "Al", "Al": "Alice"},
        {"Bob": "Carol"},
        {},
    )))
    cards = {SEP_SPEAKER: {"type": "custom", "voice": "Ryan", "seed": 1}}
    present = set(speakers) | set(mapping_choice.keys()) | set(mapping_choice.values())
    for sp in sorted(present):
        cards[sp] = draw(voice_card_strategy())
    return speakers, texts, instructs, edit_flags, mapping_choice, cards


def _flatten_map(mapping):
    resolved = {}
    for variant in mapping:
        cur = variant
        while mapping.get(cur) not in (None, cur):
            cur = mapping[cur]
        if cur != variant:
            resolved[variant] = cur
    return resolved


class ReviewKeepsAudioPropertyTests(unittest.TestCase):
    @example((
        ["Alice", "Al"],
        ["Line 0 text.", "Line 1 text."],
        ["", ""],
        ["none", "none"],
        {"Al": "Alice"},
        {
            SEP_SPEAKER: {"type": "custom", "voice": "Ryan", "seed": 1},
            "Alice": {"type": "custom", "voice": "Ryan", "seed": 42},
            "Al": {"type": "custom", "voice": "Ryan", "seed": 42, "ref_text": "old ref", "character_style": ""},
        },
    ))
    @example((
        ["Alice", "Al"],
        ["Line 0 text.", "Line 1 text."],
        ["", ""],
        ["none", "none"],
        {"Al": "Alice"},
        {
            SEP_SPEAKER: {"type": "custom", "voice": "Ryan", "seed": 1},
            "Alice": {"type": "custom", "voice": "Ryan", "seed": 42},
            "Al": {"type": "custom", "voice": "Ryan", "seed": 42, "character_style": "whispering"},
        },
    ))
    @given(scenario=merge_scenario_strategy())
    def test_line_keeps_audio_iff_unique_origin_and_same_sound_text_and_settings(self, scenario):
        speakers, texts, instructs, edit_flags, mapping, voices = scenario
        resolved = _flatten_map(mapping)
        before_entries, after_entries = [], []
        for i, (sp, txt, inst, edit) in enumerate(zip(speakers, texts, instructs, edit_flags, strict=True)):
            before_row = {"speaker": sp, "text": txt}
            if inst:
                before_row["instruct"] = inst
            before_entries.append(before_row)
            new_sp = resolved.get(sp, sp)
            new_txt = (txt + " edited") if edit == "text" else txt
            new_inst = ("loudly" if inst != "loudly" else "softly") if edit == "instruct" else inst
            after_row = {"speaker": new_sp, "text": new_txt}
            if new_inst:
                after_row["instruct"] = new_inst
            after_entries.append(after_row)
            if i < len(speakers) - 1:
                sep = {"speaker": SEP_SPEAKER, "text": f"Separator {i}."}
                before_entries.append(sep)
                after_entries.append(dict(sep))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.txt"
            source.write_bytes(" ".join(e["text"] for e in before_entries).encode("utf-8"))
            script_path = root / "annotated_script.json"
            script_path.write_bytes(_encode(before_entries))
            (root / "config.json").write_bytes(_encode(gen_config()))
            (root / "state.json").write_bytes(_encode({
                "active_book_id": "prop",
                "book_generation": "g1",
                "input_file_path": str(source),
                "script_generation_run_id": "f" * 32,
                "script_generation_base_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
            }))
            sel = binding.capture_generation_selection(str(root), str(source))
            (root / binding.BINDING_NAME).write_bytes(_encode(binding.make_script_selection_binding(
                sel["book_token"], sel["source_sha256"], script_path.read_bytes(), source_path=str(source),
            )))
            manager = ProjectManager(str(root))
            vpath = Path(manager.voice_config_path)
            vpath.write_bytes(_encode(voices))
            rows = manager.load_chunks()
            old_audio = {}
            for idx, row in enumerate(rows):
                rel = f"voicelines/{row['uid']}.wav"
                blob = f"WAV-{idx}-{row['uid']}".encode("utf-8")
                (root / rel).write_bytes(blob)
                old_audio[rel] = blob
                row.update(status="done", audio_path=rel, audio_revision=f"{idx + 1:032x}", take=1)
                row["_retained_take"] = make_retained_take(root, row)
            manager.save_chunks(rows)
            old_rows = manager.load_chunks()

            kwargs = {}
            if mapping:
                kwargs = {
                    "voice_config_path": str(vpath),
                    "voice_mapping": mapping,
                    "remap_voice_config": review_script._remapped_voice_config,
                }
            binding.publish_controlled_script_edit(
                str(root), script_path.read_bytes(), _encode(after_entries), **kwargs,
            )
            after_rows = ProjectManager(str(root)).load_chunks()
            after_voices = json.loads(vpath.read_text(encoding="utf-8"))

            # Preimage / postimage uniqueness counts for each character line.
            sources_by_target = {}
            for v, r in resolved.items():
                sources_by_target.setdefault(r, set()).add(v)
            prev_keys = [(e["speaker"], e["text"]) for e in before_entries]
            after_keys = [(e["speaker"], e["text"]) for e in after_entries]

            for pos in range(0, len(after_entries), 2):
                old_row = old_rows[pos]
                new_row = after_rows[pos]
                old_e = before_entries[pos]
                new_e = after_entries[pos]
                g_sp, g_txt = new_e["speaker"], new_e["text"]
                src_set = {g_sp, *sources_by_target.get(g_sp, ())}
                prev_n = sum(1 for sp, t in prev_keys if sp in src_set and t == g_txt)
                after_n = sum(1 for sp, t in after_keys if sp == g_sp and t == g_txt)
                same_text_and_settings = (
                    old_e["text"] == new_e["text"]
                    and old_e.get("instruct", "") == new_e.get("instruct", "")
                )
                # Merging a variant into an existing canonical card must preserve the canonical card's sound.
                self.assertEqual(_oracle_sound(voices[g_sp]), _oracle_sound(after_voices[g_sp]))
                same_sound = _oracle_sound(voices[old_e["speaker"]]) == _oracle_sound(voices[g_sp])
                expected_keep = (prev_n == 1 and after_n == 1 and same_text_and_settings and same_sound)

                actual_keep = (new_row["status"] == "done" and new_row["uid"] == old_row["uid"])
                self.assertEqual(
                    expected_keep, actual_keep,
                    f"pos={pos} old={old_e} new={new_e} mapping={mapping} "
                    f"old_card={voices[old_e['speaker']]} new_card={after_voices[g_sp]}",
                )
                if actual_keep:
                    self.assertEqual(old_audio[old_row["audio_path"]], (root / new_row["audio_path"]).read_bytes())


if __name__ == "__main__":
    unittest.main()
