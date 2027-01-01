"""Regression and property tests for Drain Mode lane DR-Voices-Review-Followups (#4723, #4755, #4756, #4803)."""
from contextlib import redirect_stdout
import copy
from functools import partial
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import badigadi_llm
import cliff_review_source_order as crso
import cliff_speaker_dedupe as csd
from dialogue_spans import _normalize, mark_entries
import elinalise_voice_config as evc
from generate_script import LLMGenParams
from literal_policy import bind_literal_policy
from project import ProjectManager
import project_scope_files
import review_script
import script_selection_binding as binding
from take_retention import make_retained_take
from tests import hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from tests.test_generation_model_binding import config as gen_config
from tests.test_pass_boundary_retry_regressions import client_for
from tests.test_support import get_cpu_seconds
from timeline_anchors import resolve_timeline_anchors
import tts
from tts import get_chunk_render_voice_selection
import voice_config_store as store


RYAN = {"type": "custom", "voice": "Ryan", "seed": 42}
SERENA = {"type": "custom", "voice": "Serena", "seed": 5}
VIVIAN = {"type": "custom", "voice": "Vivian", "seed": 9}
EMPTY_CLONE = {"type": "clone", "ref_audio": "", "ref_text": "", "seed": 1}


def _encode(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")


def _row(text, speaker="ALICE", **metadata):
    return {"speaker": speaker, "text": text, "instruct": "", **metadata}


class VoiceConfigStoreFollowupTests(unittest.TestCase):
    """#4723: voice_config_store NaN persona save, size wording, and mutation coverage."""

    def test_preexisting_nan_and_infinity_do_not_block_persona_save(self):
        for raw_token, check in (("NaN", math.isnan), ("Infinity", math.isinf), ("-Infinity", math.isinf)):
            with self.subTest(token=raw_token), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, "voice_config.json")
                path.write_text('{"OTHER": {"score": ' + raw_token + "}}", encoding="utf-8")
                initial = json.loads(path.read_text(encoding="utf-8"))
                generated = {"ALICE": {"type": "design", "description": "Warm voice.", "seed": 7}}
                merged = evc.save_generated_voice_config(
                    str(path), generated, initial, ["ALICE", "OTHER"], {},
                )
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual("Warm voice.", saved["ALICE"]["description"])
                self.assertEqual("Warm voice.", merged["ALICE"]["description"])
                self.assertTrue(check(saved["OTHER"]["score"]))

    def test_strict_validators_and_byte_encoder_still_reject_nonfinite_floats(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            cards = {"ALICE": {"score": bad}}
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "finite JSON values"):
                    store.ensure_voice_config_storable(cards)
                with self.assertRaises(ValueError):
                    store.get_voice_config_bytes(cards)

    def test_get_voice_config_write_options_enforces_size_limit_with_preexisting_nan(self):
        cards = {"OTHER": {"score": float("nan")}, "ALICE": {"notes": "n" * 60}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(store, "MAX_VOICE_CONFIG_BYTES", 40):
            path = Path(tmp, "voice_config.json")
            path.write_text('{"OTHER": {"score": NaN}}', encoding="utf-8")
            with self.assertRaises(store.VoiceConfigTooLargeError):
                store.get_voice_config_write_options(cards, str(path))

    def test_size_refusal_wording_matches_active_limit_across_all_size_regions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "voice_config.json")
            # Under 16 MiB on disk: both normal and needs_indents refuse naming 16 MiB.
            path.write_bytes(b"{}")
            with patch.object(store, "_get_encoded_voices", return_value=None):
                for needs_indents in (False, True):
                    with self.subTest(region="under_16", needs_indents=needs_indents):
                        with self.assertRaisesRegex(store.VoiceConfigTooLargeError, "larger than 16 MiB"):
                            store.get_voice_config_write_options({}, str(path), needs_indents=needs_indents)
            # Already over 16 MiB on disk: between 16 and 64 MiB succeeds (even with needs_indents=True),
            # while exceeding 64 MiB refuses naming 64 MiB.
            with patch.object(store.os.path, "getsize", return_value=store.MAX_VOICE_CONFIG_BYTES + 1):
                with patch.object(store, "_get_encoded_voices", side_effect=[None, b"{}"]):
                    self.assertEqual({}, store.get_voice_config_write_options({}, str(path), needs_indents=True))
                with patch.object(store, "_get_encoded_voices", side_effect=[None, b"{}"]):
                    self.assertEqual(
                        {"encoder": store._CompactJSONEncoder},
                        store.get_voice_config_write_options({}, str(path), needs_indents=False),
                    )
                with patch.object(store, "_get_encoded_voices", return_value=None):
                    for needs_indents in (False, True):
                        with self.subTest(region="over_64", needs_indents=needs_indents):
                            with self.assertRaisesRegex(store.VoiceConfigTooLargeError, "larger than 64 MiB"):
                                store.get_voice_config_write_options({}, str(path), needs_indents=needs_indents)
            # Exact 16 MiB on disk is NOT already too large: refusal names 16 MiB.
            with patch.object(store.os.path, "getsize", return_value=store.MAX_VOICE_CONFIG_BYTES), \
                    patch.object(store, "_get_encoded_voices", return_value=None):
                with self.assertRaisesRegex(store.VoiceConfigTooLargeError, "larger than 16 MiB"):
                    store.get_voice_config_write_options({}, str(path))

    def test_get_voice_config_bytes_chooses_indented_then_compact_then_refuses(self):
        cards = {"ALICE": [1, 2, 3]}
        indented = json.dumps(cards, ensure_ascii=False, indent=2).encode("utf-8")
        compact = json.dumps(cards, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.assertGreater(len(indented), len(compact))
        self.assertEqual(indented, store.get_voice_config_bytes(cards, limit=len(indented)))
        self.assertEqual(compact, store.get_voice_config_bytes(cards, limit=len(indented) - 1))
        self.assertEqual(compact, store.get_voice_config_bytes(cards, limit=len(compact)))
        with self.assertRaisesRegex(store.VoiceConfigTooLargeError, f"larger than {len(compact) - 1} bytes"):
            store.get_voice_config_bytes(cards, limit=len(compact) - 1)


class SpeakerDedupePerformanceAndEdgeCaseTests(unittest.TestCase):
    """#4723 (30-join retry slowdown + mutation gaps) and #4756 (non-object cards + moved count)."""

    def test_30_join_retry_slowdown_stays_bounded_by_op_count_and_cpu_time(self):
        # Case A: 30 joined names into one broken target where retries cannot help.
        cards_a = {
            "Target": dict(EMPTY_CLONE),
            **{
                f"J{i}": {
                    **EMPTY_CLONE,
                    "versions": {"late": {"alias_of": "Missing"}},
                    "version_timeline": [{"from_index": i + 1, "version_id": "late"}],
                }
                for i in range(30)
            },
        }
        cards_a["J0"] = {
            **SERENA,
            "versions": {"late": {"alias_of": "Missing"}},
            "version_timeline": [{"from_index": 31, "version_id": "late"}],
        }
        mapping_a = {f"J{i}": "Target" for i in range(30)}

        plan_calls = [0]
        selection_calls = [0]
        real_plan = csd._get_voice_remap_plan
        real_select = tts.get_chunk_render_voice_selection

        def count_plan(*args, **kwargs):
            plan_calls[0] += 1
            return real_plan(*args, **kwargs)

        def count_select(*args, **kwargs):
            selection_calls[0] += 1
            return real_select(*args, **kwargs)

        out_a = []
        with patch.object(csd, "_get_voice_remap_plan", new=count_plan), \
                patch.object(tts, "get_chunk_render_voice_selection", new=count_select):
            cpu_a = get_cpu_seconds(lambda: out_a.append(csd._remapped_voice_config(
                copy.deepcopy(cards_a), mapping_a,
                original_speakers=set(cards_a), remaining_speakers={"Target"},
            )))
        saved_a, moved_a = out_a[0]
        self.assertEqual(cards_a, saved_a)
        self.assertEqual(0, moved_a)
        self.assertLessEqual(plan_calls[0], 3, f"too many remap plans on unfixable 30->1 join: {plan_calls[0]}")
        self.assertLessEqual(selection_calls[0], 500, f"too many voice selections: {selection_calls[0]}")
        self.assertLess(cpu_a, 10.0, f"30->1 join used too much CPU: {cpu_a:.3f}s")

        # Case B: 30 independent pairs where each target aliases a late-broken source plus an unused donor.
        cards_b, mapping_b, rem_b = {}, {}, set()
        for i in range(30):
            cards_b[f"S{i}"] = {
                **SERENA,
                "versions": {"late": {"alias_of": "Missing"}},
                "version_timeline": [{"from_index": i + 1, "version_id": "late"}],
            }
            cards_b[f"T{i}"] = {"alias_of": f"S{i}"}
            cards_b[f"U{i}"] = dict(RYAN)
            mapping_b[f"S{i}"] = f"T{i}"
            mapping_b[f"U{i}"] = f"T{i}"
            rem_b.add(f"T{i}")

        plan_calls[0] = 0
        selection_calls[0] = 0
        out_b = []
        with patch.object(csd, "_get_voice_remap_plan", new=count_plan), \
                patch.object(tts, "get_chunk_render_voice_selection", new=count_select):
            cpu_b = get_cpu_seconds(lambda: out_b.append(csd._remapped_voice_config(
                copy.deepcopy(cards_b), mapping_b,
                original_speakers=set(cards_b), remaining_speakers=rem_b,
            )))
        saved_b, moved_b = out_b[0]
        self.assertEqual(60, moved_b)
        for i in range(30):
            key, active, _ = get_chunk_render_voice_selection(saved_b, f"T{i}", {}, 0)
            self.assertEqual("Serena", active[key]["voice"])
        # Unused U_i donors must not trigger retries; at most 1 initial + 30 S_i probes.
        self.assertLessEqual(plan_calls[0], 31, f"too many remap plans on 30 pairs: {plan_calls[0]}")
        self.assertLessEqual(selection_calls[0], 15000, f"too many voice selections on 30 pairs: {selection_calls[0]}")
        self.assertLess(cpu_b, 15.0, f"30-pair join used too much CPU: {cpu_b:.3f}s")

        # Case C: mixed cast of 10 fixable groups + 10 unfixable pairs must scale linearly, not quadratically.
        cards_c, mapping_c, rem_c = {}, {}, set()
        for i in range(10):
            cards_c[f"S{i}"] = {
                **SERENA,
                "versions": {"late": {"alias_of": "Missing"}},
                "version_timeline": [{"from_index": i + 1, "version_id": "late"}],
            }
            cards_c[f"T{i}"] = {"alias_of": f"S{i}"}
            cards_c[f"U{i}"] = dict(RYAN)
            mapping_c[f"S{i}"] = f"T{i}"
            mapping_c[f"U{i}"] = f"T{i}"
            rem_c.add(f"T{i}")
        for i in range(10):
            cards_c[f"Crew{i}"] = dict(EMPTY_CLONE)
            cards_c[f"Dora{i}"] = {"alias_of": f"Crew{i}"}
            cards_c[f"Alice{i}"] = {
                **SERENA,
                "versions": {"late": {"alias_of": "Missing"}},
                "version_timeline": [{"from_index": 25, "version_id": "late"}],
            }
            mapping_c[f"Crew{i}"] = f"Rob{i}"
            mapping_c[f"Alice{i}"] = f"Rob{i}"
            rem_c.update((f"Rob{i}", f"Dora{i}"))

        plan_calls[0] = 0
        selection_calls[0] = 0
        out_c = []
        with patch.object(csd, "_get_voice_remap_plan", new=count_plan), \
                patch.object(tts, "get_chunk_render_voice_selection", new=count_select):
            cpu_c = get_cpu_seconds(lambda: out_c.append(csd._remapped_voice_config(
                copy.deepcopy(cards_c), mapping_c,
                original_speakers=set(cards_c), remaining_speakers=rem_c,
            )))
        saved_c, moved_c = out_c[0]
        # Without component failure memory, 10 fixable x 10 unfixable takes >110 calls.
        self.assertLessEqual(plan_calls[0], 25, f"mixed cast retried disjoint failed components: {plan_calls[0]}")
        self.assertLessEqual(selection_calls[0], 9000, f"too many voice selections on mixed cast: {selection_calls[0]}")
        self.assertLess(cpu_c, 15.0, f"mixed cast used too much CPU: {cpu_c:.3f}s")
        for i in range(10):
            key, active, _ = get_chunk_render_voice_selection(saved_c, f"Rob{i}", {}, 0)
            self.assertEqual("Serena", active[key]["voice"])
            self.assertIn(f"Crew{i}", saved_c)
        # 20 moves from S/U->T + 10 moves from Alice->Rob (Crew stays untouched).
        self.assertEqual(30, moved_c)

    def test_retry_component_finder_unifies_punctuation_variants_without_false_skip(self):
        # Rob1 and Rob1. share a speaker identity key (punctuation variant) so keeping A_bad
        # on Rob1 must invalidate Rob1.'s earlier failed candidate B_bad on the next iteration.
        only0 = {
            **SERENA,
            "versions": {"mid": dict(EMPTY_CLONE), "end": dict(EMPTY_CLONE)},
            "version_timeline": [
                {"from_index": 5, "version_id": "mid"},
                {"from_index": 25, "version_id": "end"},
            ],
        }
        both05 = {
            **SERENA,
            "versions": {"end": dict(EMPTY_CLONE)},
            "version_timeline": [{"from_index": 25, "version_id": "end"}],
        }
        b5 = {
            "alias_of": "B_bad",
            "versions": {"mid": {**RYAN, "alias_of": ""}, "end": dict(EMPTY_CLONE)},
            "version_timeline": [
                {"from_index": 5, "version_id": "mid"},
                {"from_index": 25, "version_id": "end"},
            ],
        }
        cards = {
            "Rob1": dict(EMPTY_CLONE),
            "A_bad": copy.deepcopy(only0),
            "M_src": copy.deepcopy(both05),
            "B_bad": copy.deepcopy(only0),
            "B_5": copy.deepcopy(b5),
        }
        mapping = {"B_bad": "Rob1.", "B_5": "Rob1.", "A_bad": "Rob1", "M_src": "Rob1"}
        rem = {"Rob1", "Rob1."}
        reviewed = [{"speaker": f"S{i}", "text": f"L{i}."} for i in range(5)] + [
            {"speaker": "Rob1", "text": "R1."},
            {"speaker": "Rob1.", "text": "Rdot."},
        ]
        saved, _ = csd._remapped_voice_config(
            copy.deepcopy(cards), mapping,
            original_speakers=set(cards), remaining_speakers=rem,
            reviewed_entries=reviewed,
            is_usable=partial(csd._is_voice_usable, config={}),
        )
        for sp in ("Rob1", "Rob1."):
            key, active, _ = get_chunk_render_voice_selection(saved, sp, {}, 5)
            self.assertEqual("custom", active[key]["type"])
            self.assertEqual("Serena", active[key]["voice"])

    def test_non_object_voice_cards_never_raise_attribute_error_during_remapping(self):
        # #4756 item 1a: joined speaker card is non-object and referenced by a saved version.
        for bad in ("Ryan", 5, ["Ryan"], True, None):
            with self.subTest(case="saved_version_to_non_object", bad=bad):
                self.assertFalse(csd._is_voice_finished(bad))
                self.assertFalse(csd._is_voice_missing(bad, None))
                cards = {
                    "Al": bad,
                    "Alice": dict(SERENA),
                    "Bob": {**RYAN, "versions": {"v1": {"alias_of": "Al"}}},
                }
                saved, _ = csd._remapped_voice_config(
                    copy.deepcopy(cards), {"Al": "Alice"},
                    original_speakers=set(cards), remaining_speakers={"Alice", "Bob"},
                )
                self.assertEqual(SERENA, saved["Alice"])
                self.assertIn("Al", saved)
                self.assertEqual(bad, saved["Al"])

        # #4756 item 1b: later timeline entry links to a non-object card that is also joined.
        for bad in ("not-a-dict", 5, ["Ryan"]):
            with self.subTest(case="later_timeline_to_joined_non_object", bad=bad):
                cards = {
                    "Al": {
                        **SERENA,
                        "versions": {"late": {"alias_of": "Bad"}},
                        "version_timeline": [{"from_index": 2, "version_id": "late"}],
                    },
                    "Bad": bad,
                    "Good": dict(RYAN),
                }
                saved, _ = csd._remapped_voice_config(
                    copy.deepcopy(cards), {"Bad": "Good", "Al": "Alice"},
                    original_speakers=set(cards), remaining_speakers={"Alice", "Good"},
                )
                self.assertEqual(RYAN, saved["Good"])
                self.assertIn("Bad", saved)
                key, active, _ = get_chunk_render_voice_selection(saved, "Alice", {}, 0)
                self.assertEqual("Serena", active[key]["voice"])

        # #4756 item 1c: unrelated card linking to a non-object card from a later timeline entry
        # must not abort retry harm checks and rob another joined speaker of their voice.
        cards = {
            "The Crew": dict(EMPTY_CLONE),
            "Dora": {"alias_of": "The Crew"},
            "Alice": {
                **SERENA,
                "versions": {"late": {"alias_of": "Missing"}},
                "version_timeline": [{"from_index": 5, "version_id": "late"}],
            },
            "Other": {
                **RYAN,
                "versions": {"late": {"alias_of": "Bad"}},
                "version_timeline": [{"from_index": 2, "version_id": "late"}],
            },
            "Bad": "not-a-dict",
        }
        saved, moved = csd._remapped_voice_config(
            copy.deepcopy(cards), {"The Crew": "Robert", "Alice": "Robert"},
            original_speakers=set(cards), remaining_speakers={"Robert", "Dora", "Other", "Bad"},
        )
        key, active, _ = get_chunk_render_voice_selection(saved, "Robert", {}, 0)
        self.assertEqual("Serena", active[key]["voice"])
        self.assertEqual(cards["The Crew"], saved["The Crew"])
        self.assertEqual(1, moved)

        # #4756 item 1d: empty-dict card never acts as a working voice (cannot resolve a cycle).
        cards_empty = {
            "Empty": {},
            "Al": {"alias_of": "Alice"},
            "Alice": {"alias_of": "Al"},
        }
        saved_empty, _ = csd._remapped_voice_config(
            copy.deepcopy(cards_empty), {"Empty": "Alice", "Al": "Alice"},
            original_speakers=set(cards_empty), remaining_speakers={"Alice"},
        )
        self.assertEqual({"alias_of": "Al"}, saved_empty["Alice"])
        self.assertNotIn("Empty", saved_empty)

        # #4756 item 1e: non-dict card is never treated as a working voice in get_line_voices/get_lost_voices.
        cards_nondict_loss = {
            "Dora": {"alias_of": "Al"},
            "Al": {"alias_of": "Bad"},
            "Bad": "not-a-dict",
            "Alice": {"type": "ensemble", "members": ["Missing"]},
        }
        saved_nd, moved_nd = csd._remapped_voice_config(
            copy.deepcopy(cards_nondict_loss), {"Al": "Alice"},
            original_speakers=set(cards_nondict_loss), remaining_speakers={"Dora", "Alice", "Bad"},
        )
        self.assertEqual("Alice", saved_nd["Dora"]["alias_of"])
        self.assertNotIn("Al", saved_nd)
        self.assertEqual(1, moved_nd)

        # #4756 item 1e: retry harm check on a modified speaker whose late version links to a non-object card
        # must still rescue another speaker instead of failing with AttributeError inside get_line_sound.
        cards_harm = {
            "The Crew": dict(EMPTY_CLONE),
            "Dora": {"alias_of": "The Crew"},
            "Alice": {
                **SERENA,
                "versions": {"late": {"alias_of": "Missing"}},
                "version_timeline": [{"from_index": 5, "version_id": "late"}],
            },
            "AliasBad": {
                **RYAN,
                "versions": {"late": {"alias_of": "Bad"}},
                "version_timeline": [{"from_index": 2, "version_id": "late"}],
            },
            "Bad": "not-a-dict",
        }
        saved_harm, _ = csd._remapped_voice_config(
            copy.deepcopy(cards_harm), {"The Crew": "Robert", "Alice": "Robert", "AliasBad": "RenamedBad"},
            original_speakers=set(cards_harm), remaining_speakers={"Robert", "Dora", "RenamedBad", "Bad"},
        )
        key_h, active_h, _ = get_chunk_render_voice_selection(saved_harm, "Robert", {}, 0)
        self.assertEqual("Serena", active_h[key_h]["voice"])
        self.assertEqual(cards_harm["The Crew"], saved_harm["The Crew"])

    def test_moved_count_is_accurate_across_chained_and_partial_joins(self):
        # #4756 item 2a: chained join A -> B -> C where B stays via keep_sources or retry and only A moves.
        saved, moved = csd._remapped_voice_config(
            {"A": dict(SERENA), "B": dict(RYAN)},
            {"A": "B", "B": "C"},
            keep_sources=("B",), original_speakers={"A", "B"}, remaining_speakers={"C"},
        )
        self.assertEqual({"B": RYAN, "C": SERENA}, saved)
        self.assertEqual(1, moved)

        # #4756 item 2b: chained join A -> B -> C where retry keeps A (for borrower D) and only B moves to C.
        cards = {
            "A": dict(EMPTY_CLONE),
            "D": {"alias_of": "A"},
            "B": {
                **SERENA,
                "versions": {"late": {"alias_of": "Missing"}},
                "version_timeline": [{"from_index": 5, "version_id": "late"}],
            },
        }
        saved, moved = csd._remapped_voice_config(
            copy.deepcopy(cards), {"A": "B", "B": "C"},
            original_speakers={"A", "B", "D"}, remaining_speakers={"C", "D"},
        )
        self.assertNotIn("B", saved)
        self.assertEqual(cards["A"], saved["A"])
        self.assertEqual(cards["D"], saved["D"])
        self.assertIn("C", saved)
        self.assertEqual(1, moved)

        # #4756 item 2c: two retry-protected groups move 2 cards total (Alice->Robert, Bob->Eve), not 4.
        def group_cards(clone, borrower, chosen):
            return {
                clone: dict(EMPTY_CLONE),
                borrower: {"alias_of": clone},
                chosen: {
                    **SERENA,
                    "versions": {"late": {"alias_of": "Missing"}},
                    "version_timeline": [{"from_index": 5, "version_id": "late"}],
                },
            }

        cards_two = {**group_cards("The Crew", "Dora", "Alice"), **group_cards("Zed", "Carol", "Bob")}
        saved_two, moved_two = csd._remapped_voice_config(
            copy.deepcopy(cards_two),
            {"The Crew": "Robert", "Alice": "Robert", "Zed": "Eve", "Bob": "Eve"},
            original_speakers=set(cards_two), remaining_speakers={"Robert", "Dora", "Eve", "Carol"},
        )
        self.assertEqual(2, moved_two)
        self.assertEqual({"The Crew", "Dora", "Robert", "Zed", "Carol", "Eve"}, set(saved_two))

        # #4756 item 2d: two versioned sources stay while two borrowers redirect -> count both redirected cards.
        timed = {
            **RYAN,
            "versions": {"old": dict(VIVIAN)},
            "version_timeline": [{"from_index": 1, "version_id": "old"}],
        }
        cards_redirs = {
            "Bob": copy.deepcopy(timed), "Carol": dict(SERENA), "Ally": {"alias_of": "Bob"},
            "Bob2": copy.deepcopy(timed), "Carol2": dict(SERENA), "Ally2": {"alias_of": "Bob2"},
        }
        saved_redirs, moved_redirs = csd._remapped_voice_config(
            copy.deepcopy(cards_redirs), {"Bob": "Carol", "Bob2": "Carol2"},
        )
        self.assertEqual("Carol", saved_redirs["Ally"]["alias_of"])
        self.assertEqual("Carol2", saved_redirs["Ally2"]["alias_of"])
        self.assertEqual(2, moved_redirs)

    def test_remap_voice_config_oversize_handling_strict_vs_non_strict(self):
        cards = {"Al": {**SERENA, "notes": "x" * 120}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "voice_config.json")
            path.write_text(json.dumps(cards), encoding="utf-8")
            before = path.read_bytes()
            with patch.object(store, "MAX_VOICE_CONFIG_BYTES", 200), \
                    patch.object(project_scope_files, "MAX_SCOPE_METADATA_BYTES", 200):
                # Force VoiceConfigTooLargeError via patched write options
                with patch.object(
                    csd, "get_voice_config_write_options",
                    side_effect=store.VoiceConfigTooLargeError("too large"),
                ):
                    with self.assertRaises(store.VoiceConfigTooLargeError):
                        csd._remap_voice_config(str(path), {"Al": "Alice"}, strict=True)
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        moved = csd._remap_voice_config(str(path), {"Al": "Alice"}, strict=False)
                    self.assertEqual(0, moved)
                    self.assertIn("Warning:", buf.getvalue())
                    self.assertEqual(before, path.read_bytes())

    @example({"Al": "bad", "Alice": SERENA, "Bob": {**RYAN, "versions": {"v": {"alias_of": "Al"}}}}, {"Al": "Alice"})
    @given(
        st.dictionaries(
            st.sampled_from(["Al", "Alice", "Bob", "Carol"]),
            st.sampled_from([
                "bad", 5, ["x"], None, True,
                SERENA, RYAN, EMPTY_CLONE,
                {"alias_of": "Al"}, {"alias_of": "Alice"},
                {**SERENA, "versions": {"v": {"alias_of": "Al"}}, "version_timeline": [{"from_index": 2, "version_id": "v"}]},
            ]),
            min_size=1, max_size=4,
        ),
        st.sampled_from([{"Al": "Alice"}, {"Al": "Bob", "Bob": "Carol"}, {"Al": "Carol", "Bob": "Carol"}]),
    )
    def test_property_non_object_cards_never_crash_and_moved_matches_change_state(self, cards, mapping):
        before = copy.deepcopy(cards)
        rem = (set(cards) - set(mapping)) | set(mapping.values())
        saved, moved = csd._remapped_voice_config(
            cards, mapping, original_speakers=set(cards), remaining_speakers=rem,
            is_usable=partial(csd._is_voice_usable, config={}),
        )
        self.assertEqual(before, cards)
        self.assertEqual(saved != before, bool(moved))
        self.assertGreaterEqual(moved, 0)


class WholeBookSpeakerSwapPublicationTests(unittest.TestCase):
    """#4755: whole-book speaker swap on equal-text lines keeps original line positions."""

    def _seed_book(self, entries, voices):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source = root / "source.txt"
        source.write_bytes(" ".join(row["text"] for row in entries).encode("utf-8"))
        script_path = root / "annotated_script.json"
        script_path.write_bytes(_encode(entries))
        (root / "config.json").write_bytes(_encode(gen_config()))
        (root / "state.json").write_bytes(_encode({
            "active_book_id": "swap-fixture",
            "book_generation": "gen-1",
            "input_file_path": str(source),
            "script_generation_run_id": "a" * 32,
            "script_generation_base_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
        }))
        selection = binding.capture_generation_selection(str(root), str(source))
        (root / binding.BINDING_NAME).write_bytes(_encode(binding.make_script_selection_binding(
            selection["book_token"], selection["source_sha256"],
            script_path.read_bytes(), source_path=str(source),
        )))
        manager = ProjectManager(str(root))
        voices_path = Path(manager.voice_config_path)
        voices_path.write_bytes(_encode(voices))
        rows = manager.load_chunks()
        for index, row in enumerate(rows):
            rel = f"voicelines/{row['uid']}.wav"
            (root / rel).write_bytes(f"RIFF-{index}-{row['speaker']}-{row['uid']}".encode("utf-8"))
            row.update(status="done", audio_path=rel, audio_revision=f"{index + 1:032x}", take=1)
            row["_retained_take"] = make_retained_take(root, row)
        manager.save_chunks(rows)
        return root, script_path, voices_path, manager, manager.load_chunks()

    def test_whole_book_speaker_swap_on_equal_lines_does_not_swap_uids_or_timeline_anchors(self):
        cases = (
            (
                "separated_by_anchors",
                [
                    {"speaker": "NARRATOR", "text": "Chapter one begins."},
                    {"speaker": "Alice", "text": "No."},
                    {"speaker": "NARRATOR", "text": "A long pause followed."},
                    {"speaker": "Bob", "text": "No."},
                    {"speaker": "NARRATOR", "text": "Chapter one ends."},
                ],
                1, 3,
            ),
            (
                "adjacent_between_anchors",
                [
                    {"speaker": "NARRATOR", "text": "Opening line."},
                    {"speaker": "Alice", "text": "No."},
                    {"speaker": "Bob", "text": "No."},
                    {"speaker": "NARRATOR", "text": "Closing line."},
                ],
                1, 2,
            ),
            (
                "two_lines_only",
                [
                    {"speaker": "Alice", "text": "No."},
                    {"speaker": "Bob", "text": "No."},
                ],
                0, 1,
            ),
        )
        for name, before, idx_a, idx_b in cases:
            with self.subTest(case=name):
                after = copy.deepcopy(before)
                after[idx_a]["speaker"], after[idx_b]["speaker"] = "Bob", "Alice"
                voices = {"NARRATOR": dict(RYAN), "Alice": dict(SERENA), "Bob": dict(VIVIAN), "Carol": dict(RYAN)}
                root, script_path, voices_path, manager, old_rows = self._seed_book(before, voices)
                # Attach two timeline changes to Carol at idx_a and idx_b so we can see if they trade places.
                voices["Carol"] = {
                    **RYAN,
                    "versions": {"first": dict(SERENA), "second": dict(VIVIAN)},
                    "version_timeline": [
                        {"from_index": idx_a, "from_uid": old_rows[idx_a]["uid"], "version_id": "first"},
                        {"from_index": idx_b, "from_uid": old_rows[idx_b]["uid"], "version_id": "second"},
                    ],
                }
                voices_path.write_bytes(_encode(voices))
                binding.publish_controlled_script_edit(
                    str(root), script_path.read_bytes(), _encode(after),
                )
                new_rows = ProjectManager(str(root)).load_chunks()
                saved_voices = json.loads(voices_path.read_bytes())
                # Swapped lines must NOT steal each other's UID or audio take!
                old_uids = {row["uid"] for row in old_rows}
                for swapped_idx in (idx_a, idx_b):
                    self.assertEqual("pending", new_rows[swapped_idx]["status"])
                    self.assertIsNone(new_rows[swapped_idx]["audio_path"])
                    self.assertNotIn(new_rows[swapped_idx]["uid"], old_uids)
                # Unchanged anchor lines must keep their takes.
                for idx in range(len(before)):
                    if idx not in (idx_a, idx_b):
                        self.assertEqual("done", new_rows[idx]["status"])
                        self.assertEqual(old_rows[idx]["uid"], new_rows[idx]["uid"])
                # Voice changes attached to idx_a ("first") and idx_b ("second") must stay at idx_a and idx_b!
                resolved = resolve_timeline_anchors(saved_voices, new_rows)
                self.assertEqual("first", tts.active_version_id(resolved["Carol"], idx_a))
                self.assertEqual("second", tts.active_version_id(resolved["Carol"], idx_b))

    def test_unswapped_equal_text_lines_in_separate_anchor_gaps_still_keep_audio(self):
        before = [
            {"speaker": "NARRATOR", "text": "Chapter one begins."},
            {"speaker": "Alice", "text": "No."},
            {"speaker": "NARRATOR", "text": "A long pause followed."},
            {"speaker": "Bob", "text": "No."},
            {"speaker": "NARRATOR", "text": "Chapter one ends."},
        ]
        after = copy.deepcopy(before)
        after[4]["text"] = "Chapter one finally ends."
        voices = {"NARRATOR": dict(RYAN), "Alice": dict(SERENA), "Bob": dict(VIVIAN)}
        root, script_path, _voices_path, _manager, old_rows = self._seed_book(before, voices)
        binding.publish_controlled_script_edit(str(root), script_path.read_bytes(), _encode(after))
        new_rows = ProjectManager(str(root)).load_chunks()
        for idx in (0, 1, 2, 3):
            self.assertEqual("done", new_rows[idx]["status"])
            self.assertEqual(old_rows[idx]["uid"], new_rows[idx]["uid"])
        self.assertEqual("pending", new_rows[4]["status"])

    def test_speaker_change_plus_edit_on_other_equal_line_does_not_steal_take(self):
        before = [
            {"speaker": "NARRATOR", "text": "Start."},
            {"speaker": "Alice", "text": "Yes."},
            {"speaker": "NARRATOR", "text": "Middle."},
            {"speaker": "Bob", "text": "Yes."},
            {"speaker": "NARRATOR", "text": "End."},
        ]
        after = copy.deepcopy(before)
        after[1]["speaker"] = "Bob"
        after[3]["text"] = "Yeah."
        voices = {"NARRATOR": dict(RYAN), "Alice": dict(SERENA), "Bob": dict(VIVIAN)}
        root, script_path, _voices_path, _manager, old_rows = self._seed_book(before, voices)
        binding.publish_controlled_script_edit(str(root), script_path.read_bytes(), _encode(after))
        new_rows = ProjectManager(str(root)).load_chunks()
        self.assertEqual("pending", new_rows[1]["status"])
        self.assertNotEqual(old_rows[3]["uid"], new_rows[1]["uid"])
        self.assertEqual("pending", new_rows[3]["status"])
        for idx in (0, 2, 4):
            self.assertEqual("done", new_rows[idx]["status"])

    def test_editor_deleted_or_edited_equal_line_still_blocks_ambiguous_take_reuse(self):
        # Editor deleted Alice's "No." while review turned Alice's line into Bob: "No." and edited Bob's line.
        # `local_rows` alone sees one "No." in the gap, so `local_prev` must still block stealing Bob's old take.
        before = [
            {"speaker": "NARRATOR", "text": "Start."},
            {"speaker": "Alice", "text": "No."},
            {"speaker": "Bob", "text": "No."},
            {"speaker": "NARRATOR", "text": "End."},
        ]
        after = [
            {"speaker": "NARRATOR", "text": "Start."},
            {"speaker": "Bob", "text": "No."},
            {"speaker": "Carol", "text": "Nope."},
            {"speaker": "NARRATOR", "text": "End."},
        ]
        voices = {"NARRATOR": dict(RYAN), "Alice": dict(SERENA), "Bob": dict(VIVIAN), "Carol": dict(RYAN)}
        root, script_path, _voices_path, manager, old_rows = self._seed_book(before, voices)
        # Simulate Editor deleting row 1 (Alice: "No.") before the review publishes.
        manager.save_chunks([old_rows[0], {**old_rows[2], "id": 1}, {**old_rows[3], "id": 2}])
        binding.publish_controlled_script_edit(str(root), script_path.read_bytes(), _encode(after))
        new_rows = ProjectManager(str(root)).load_chunks()
        self.assertEqual("pending", new_rows[1]["status"])
        self.assertNotEqual(old_rows[2]["uid"], new_rows[1]["uid"])
        self.assertEqual("pending", new_rows[2]["status"])
        self.assertEqual("done", new_rows[0]["status"])
        self.assertEqual("done", new_rows[3]["status"])

        # Mirror: Editor edited Bob's "Wait." into "No." inside the gap, making "No." ambiguous in `rows`
        # even though `previous` had only one "No." (`local_rows` must block keeping Alice's ambiguous row).
        before2 = [
            {"speaker": "NARRATOR", "text": "Start."},
            {"speaker": "Alice", "text": "No."},
            {"speaker": "Bob", "text": "Wait."},
            {"speaker": "NARRATOR", "text": "End."},
        ]
        after2 = [
            {"speaker": "NARRATOR", "text": "Start."},
            {"speaker": "Alice", "text": "No."},
            {"speaker": "Bob", "text": "Wait."},
            {"speaker": "NARRATOR", "text": "Finally done."},
        ]
        root2, script_path2, _voices_path2, manager2, old_rows2 = self._seed_book(before2, voices)
        edited_rows2 = copy.deepcopy(old_rows2)
        edited_rows2[2]["text"] = "No."
        manager2.save_chunks(edited_rows2)
        binding.publish_controlled_script_edit(str(root2), script_path2.read_bytes(), _encode(after2))
        new_rows2 = ProjectManager(str(root2)).load_chunks()
        self.assertEqual("pending", new_rows2[1]["status"])
        self.assertEqual("done", new_rows2[0]["status"])


class CjkReviewSourceBindingTests(unittest.TestCase):
    """#4803: rejoin split unspaced CJK review entries without injecting ASCII spaces."""

    def test_unspaced_japanese_and_chinese_splits_recombine_cleanly_with_metadata_and_source_spans(self):
        cases = (
            (
                "japanese_two_way",
                "雨が降っていた。誰も話さなかった。",
                [
                    _row("雨が降っていた。", speaker="NARRATOR"),
                    _row("誰も話さなかった。", speaker="ALICE"),
                ],
            ),
            (
                "japanese_three_way_with_brackets",
                "彼女は静かに「こんにちは。」と言った。",
                [
                    _row("彼女は静かに", speaker="NARRATOR"),
                    _row("「こんにちは。」", speaker="ALICE"),
                    _row("と言った。", speaker="NARRATOR"),
                ],
            ),
            (
                "chinese_curly_quotes_and_narration",
                "雨下在码头上，“别走。”他低声说。",
                [
                    _row("雨下在码头上，", speaker="NARRATOR"),
                    _row("“别走。”", speaker="BOB"),
                    _row("他低声说。", speaker="NARRATOR"),
                ],
            ),
            (
                "chinese_adjacent_quoted_turns",
                "“别走。”“好的。”",
                [
                    _row("“别走。”", speaker="ALICE"),
                    _row("“好的。”", speaker="BOB"),
                ],
            ),
            (
                "mixed_cjk_and_digits",
                "第3章。彼はHPが100残っていた。",
                [
                    _row("第3章。", speaker="NARRATOR"),
                    _row("彼はHPが", speaker="NARRATOR"),
                    _row("100残っていた。", speaker="ALICE"),
                ],
            ),
        )
        for name, raw_text, reply in cases:
            for with_source_span in (False, True):
                with self.subTest(case=name, with_source_span=with_source_span):
                    source = [_row(raw_text, speaker="NARRATOR", pause_after=700, provenance={"ch": 1})]
                    if with_source_span:
                        source = mark_entries(source, raw_text)
                    bound, quality = crso.get_review_source_binding(
                        source, reply, source_text=raw_text if with_source_span else None,
                    )
                    self.assertTrue(quality["passed"], quality)
                    self.assertEqual([r["text"] for r in reply], [r["text"] for r in bound])
                    self.assertEqual([r["speaker"] for r in reply], [r["speaker"] for r in bound])
                    self.assertEqual([None] * (len(reply) - 1) + [700], [r.get("pause_after") for r in bound])
                    for entry in bound:
                        self.assertEqual({"ch": 1}, entry["provenance"])
                        if with_source_span:
                            start, end = entry["source_span"]
                            self.assertEqual(_normalize(entry["text"]), _normalize(raw_text[start:end]))

    def test_unspaced_cjk_literal_mode_and_adaptive_split_recombination(self):
        half_a = "雨下在码头上，没有人说话。" * 18  # 234 chars
        half_b = "远处的灯塔闪着微弱的光。" * 18  # 216 chars
        full = half_a + half_b
        halves = badigadi_llm.split_failed_chunk(full, minimum_chars=200)
        self.assertEqual(2, len(halves))
        self.assertEqual(full, "".join(halves))
        source = [bind_literal_policy(full, [_row(full, speaker="NARRATOR", pause_after=900, provenance={"p": 1})])[0]]
        client, calls = client_for([
            (source, "length"),
            ([_row(halves[0], speaker="NARRATOR")], "stop"),
            ([_row(halves[1], speaker="NARRATOR")], "stop"),
        ])
        client.switched = True
        with redirect_stdout(io.StringIO()):
            output = review_script.review_batch(
                client, "fixture", source, 1, 1,
                LLMGenParams(literal_source_preserving=True, max_tokens=100, hard_max_tokens=100),
                max_retries=0,
            )
        self.assertIsNotNone(output)
        self.assertEqual(3, len(calls))
        self.assertEqual(halves, [entry["text"] for entry in output])
        self.assertEqual([None, 900], [entry.get("pause_after") for entry in output])
        self.assertEqual([{"p": 1}, {"p": 1}], [entry["provenance"] for entry in output])

    def test_unspaced_cjk_merge_and_cross_boundary_reassignment(self):
        # Compatible merge (2 -> 1)
        source_merge = [
            _row("雨が降っていた。", speaker="NARRATOR", provenance={"s": 1}),
            _row("誰も話さなかった。", speaker="NARRATOR", provenance={"s": 1}, pause_after=500),
        ]
        bound, quality = crso.get_review_source_binding(
            source_merge, [_row("雨が降っていた。誰も話さなかった。", speaker="NARRATOR")],
        )
        self.assertTrue(quality["passed"], quality)
        self.assertEqual(["雨が降っていた。誰も話さなかった。"], [r["text"] for r in bound])
        self.assertEqual(500, bound[0]["pause_after"])

        # Conflicting metadata across CJK cross-boundary reassignment partitions cleanly at original boundary
        raw = "雨が降っていた。鍵を開けて。青い杯を取って。"
        source_cross = mark_entries([
            _row("雨が降っていた。鍵を開けて。", speaker="NARRATOR", provenance={"s": 1}, pause_after=700),
            _row("青い杯を取って。", speaker="ALICE", provenance={"s": 2}, pause_after=0),
        ], raw)
        reply_cross = [
            _row("雨が降っていた。", speaker="NARRATOR"),
            _row("鍵を開けて。青い杯を取って。", speaker="ALICE"),
        ]
        bound_cross, quality_cross = crso.get_review_source_binding(source_cross, reply_cross, source_text=raw)
        self.assertTrue(quality_cross["passed"], quality_cross)
        self.assertEqual(["雨が降っていた。", "鍵を開けて。", "青い杯を取って。"], [r["text"] for r in bound_cross])
        self.assertEqual(["NARRATOR", "ALICE", "ALICE"], [r["speaker"] for r in bound_cross])
        self.assertEqual([None, 700, 0], [r.get("pause_after") for r in bound_cross])
        for entry in bound_cross:
            self.assertEqual(entry["text"], raw[slice(*entry["source_span"])])

        # Mixed CJK + spaced Latin in the same review batch (split consumes orig space, merge consumes rev space).
        bound_mix_split, q_mix_split = crso.get_review_source_binding(
            [_row("雨が降っていた。誰も話さなかった。 Hello world.", speaker="NARRATOR", pause_after=300)],
            [
                _row("雨が降っていた。", speaker="NARRATOR"),
                _row("誰も話さなかった。", speaker="NARRATOR"),
                _row("Hello", speaker="ALICE"),
                _row("world.", speaker="BOB"),
            ],
        )
        self.assertTrue(q_mix_split["passed"], q_mix_split)
        self.assertEqual(["雨が降っていた。", "誰も話さなかった。", "Hello", "world."], [r["text"] for r in bound_mix_split])
        self.assertEqual([None, None, None, 300], [r.get("pause_after") for r in bound_mix_split])

        bound_mix_merge, q_mix_merge = crso.get_review_source_binding(
            [_row("雨が降っていた。", speaker="NARRATOR"), _row("Hello", speaker="NARRATOR"), _row("world.", speaker="NARRATOR", pause_after=400)],
            [_row("雨が降っていた。Hello world.", speaker="NARRATOR")],
        )
        self.assertTrue(q_mix_merge["passed"], q_mix_merge)
        self.assertEqual(["雨が降っていた。Hello world."], [r["text"] for r in bound_mix_merge])
        self.assertEqual(400, bound_mix_merge[0]["pause_after"])

    def test_non_cjk_unspaced_splits_merges_and_cjk_edits_are_still_rejected(self):
        rejected_cases = (
            ("latin_mid_word_split", [_row("Hello world.")], [_row("Hel"), _row("lo world.")]),
            ("latin_space_deleted", [_row("Hello"), _row("world.")], [_row("Helloworld.")]),
            ("latin_unspaced_compound", [_row("HelloWorld.")], [_row("Hello"), _row("World.")]),
            ("cjk_reordered", [_row("雨が降っていた。誰も話さなかった。")], [_row("誰も話さなかった。"), _row("雨が降っていた。")]),
            ("cjk_char_mutated", [_row("雨が降っていた。誰も話さなかった。")], [_row("雨が降っていた。"), _row("誰も言わなかった。")]),
            ("cjk_dropped", [_row("雨が降っていた。誰も話さなかった。")], [_row("雨が降っていた。")]),
            ("cjk_duplicated", [_row("雨が降っていた。誰も話さなかった。")], [_row("雨が降っていた。"), _row("雨が降っていた。"), _row("誰も話さなかった。")]),
        )
        for name, source, reply in rejected_cases:
            with self.subTest(case=name):
                bound, quality = crso.get_review_source_binding(source, reply)
                self.assertIsNone(bound)
                self.assertFalse(quality["passed"])
                self.assertIn("review_text_mismatch", [f["code"] for f in quality["findings"]])
        # Interior space drift in a single CJK entry still goes through label recovery and restores original text.
        bound_drift, quality_drift = crso.get_review_source_binding(
            [_row("雨が降っていた。誰も話さなかった。", speaker="NARRATOR")],
            [_row("雨が降っていた。 誰も話さなかった。", speaker="ALICE")],
        )
        self.assertTrue(quality_drift["passed"])
        self.assertTrue(quality_drift.get("source_bound_label_recovery"))
        self.assertEqual("雨が降っていた。誰も話さなかった。", bound_drift[0]["text"])

    def test_cjk_bracket_ascii_spans_asymmetric_punctuation_hangul_and_literal_word_audit(self):
        # CJK corner brackets around ASCII/digits and asymmetric CJK quotes/ellipses/em-dashes
        # must pass both without and with source_span verification.
        valid_cases = (
            ("jp_ascii_brackets", "彼女は「OK」「NG」と言った。",
             [_row("彼女は"), _row("「OK」", "ALICE"), _row("「NG」", "BOB"), _row("と言った。")]),
            ("jp_digit_brackets", "「100」「200」",
             [_row("「100」", "ALICE"), _row("「200」", "BOB")]),
            ("jp_bracket_then_digits", "「OK」100",
             [_row("「OK」", "ALICE"), _row("100", "BOB")]),
            ("jp_digits_then_bracket", "100「OK」",
             [_row("100", "ALICE"), _row("「OK」", "BOB")]),
            ("cn_quote_then_ascii_name", "“别走。”Alice说。",
             [_row("“别走。”", "BOB"), _row("Alice说。", "NARRATOR")]),
            ("cn_ascii_then_quote", "HP100“别走。”",
             [_row("HP100", "NARRATOR"), _row("“别走。”", "BOB")]),
            ("cn_ellipsis_then_ascii", "她低声说……Alice笑了。",
             [_row("她低声说……", "NARRATOR"), _row("Alice笑了。", "NARRATOR")]),
            ("cn_emdash_then_ascii", "他说——Alice笑了。",
             [_row("他说——", "NARRATOR"), _row("Alice笑了。", "NARRATOR")]),
            ("halfwidth_cjk_punct", "OK｡NG",
             [_row("OK｡", "ALICE"), _row("NG", "BOB")]),
            ("korean_spaced_passes", "안녕하세요 반갑습니다",
             [_row("안녕하세요", "ALICE"), _row("반갑습니다", "BOB")]),
        )
        for name, raw, reply in valid_cases:
            for with_span in (False, True):
                with self.subTest(case=name, with_span=with_span):
                    src = mark_entries([_row(raw, "NARRATOR")], raw) if with_span else [_row(raw, "NARRATOR")]
                    bound, quality = crso.get_review_source_binding(
                        src, reply, source_text=raw if with_span else None,
                    )
                    self.assertTrue(quality["passed"], quality)
                    self.assertEqual([r["text"] for r in reply], [r["text"] for r in bound])

        # Space-delimited Korean Hangul and Latin/curly-quote unspaced splits stay rejected.
        rejected_cases = (
            ("korean_unspaced", "안녕하세요반갑습니다", [_row("안녕하세요", "ALICE"), _row("반갑습니다", "BOB")]),
            ("korean_halfwidth_unspaced", "\uffa1\uffa2", [_row("\uffa1", "ALICE"), _row("\uffa2", "BOB")]),
            ("korean_curly_unspaced", "“안녕하세요”반갑습니다", [_row("“안녕하세요”", "ALICE"), _row("반갑습니다", "BOB")]),
            ("latin_curly_pair", "“Hello.”“World.”", [_row("“Hello.”", "ALICE"), _row("“World.”", "BOB")]),
            ("latin_curly_name", "“Hello.”Alice said.", [_row("“Hello.”", "ALICE"), _row("Alice said.", "NARRATOR")]),
            ("latin_ellipsis", "Hello…World", [_row("Hello…", "ALICE"), _row("World", "BOB")]),
        )
        for name, raw, reply in rejected_cases:
            with self.subTest(rejected=name):
                bound, quality = crso.get_review_source_binding([_row(raw, "NARRATOR")], reply)
                self.assertIsNone(bound)
                self.assertFalse(quality["passed"])
                self.assertIn("review_text_mismatch", [f["code"] for f in quality["findings"]])

        # Forged CJK brackets in fragments cannot bypass Latin separation in _get_review_source_span_fragments.
        with self.assertRaises(crso.SourceSpanError):
            crso._get_review_source_span_fragments("HelloWorld", "HelloWorld", [0, 10], ["Hello」", "「World"])

        # Literal-source mode still enforces audit_literal_words on unspaced CJK mid-token splits.
        bound_lit, quality_lit = crso.get_review_source_binding(
            [_row("彼はHPが100残っていた。", "NARRATOR")],
            [_row("彼はHPが", "NARRATOR"), _row("100残っていた。", "ALICE")],
            literal_source_preserving=True,
        )
        self.assertIsNone(bound_lit)
        self.assertFalse(quality_lit["passed"])
        self.assertIn("literal_source_word_mismatch", [f["code"] for f in quality_lit["findings"]])

    def test_cjk_source_span_fragments_respect_non_breaking_spans_and_shared_readers(self):
        # #4260 + #4803: pre-existing shared-span rows inside a non-breaking chant stay valid in
        # get_review_source_entries and get_review_scope_coverage for both spaced Latin and unspaced CJK.
        for label, source, body, frags in (
            ("latin_chant", 'Mira chanted, "Ignis, lumen, arde!"', "Ignis, lumen, arde!", ["Ignis, lumen,", "arde!"]),
            ("cjk_chant", 'Mira chanted, "光よ集え"', "光よ集え", ["光よ", "集え"]),
        ):
            with self.subTest(shared_reader=label):
                start = source.index(body)
                span = [start, start + len(body)]
                shared_rows = [_row(frag, speaker="MIRA", source_span=span) for frag in frags]
                resolved = crso.get_review_source_entries(shared_rows, source)
                self.assertEqual(2, len(resolved))
                self.assertTrue(crso.get_review_scope_coverage(source, shared_rows))

        # Unspaced CJK splits inside a spell_chant non-breaking span must be rejected on review binding,
        # while keeping the chant intact passes.
        chant_source = 'Mira chanted, "光よ集え"'
        c_start = chant_source.index("光よ集え")
        c_span = [c_start, c_start + len("光よ集え")]
        chant_entry = _row("光よ集え", speaker="MIRA", spoken=True, source_span=c_span,
                           dialogue_channel="spell_chant", non_breaking_span=c_span)
        bound_keep, q_keep = crso.get_review_source_binding(
            [chant_entry], [_row("光よ集え", speaker="MIRA")], source_text=chant_source,
        )
        self.assertTrue(q_keep["passed"], q_keep)
        self.assertEqual(c_span, bound_keep[0]["source_span"])
        bound_split, q_split = crso.get_review_source_binding(
            [chant_entry], [_row("光よ", speaker="MIRA"), _row("集え", speaker="MIRA")], source_text=chant_source,
        )
        self.assertIsNone(bound_split)
        self.assertFalse(q_split["passed"])
        self.assertEqual("review_source_span_unverified", q_split["findings"][0]["code"])
        self.assertEqual("non_breaking_span_split", q_split["findings"][0]["reason_code"])

        # Direct fallback call without precomputed non_breaking_spans also enforces non_breaking_span_split,
        # while explicit non_breaking_spans=() opts out for shared-span readers.
        with self.assertRaises(crso.SourceSpanError) as ctx_direct:
            crso._get_review_source_span_fragments(chant_source, "光よ集え", c_span, ["光よ", "集え"])
        self.assertEqual("non_breaking_span_split", ctx_direct.exception.reason_code)
        self.assertEqual(
            [[c_start, c_start + 2], [c_start + 2, c_start + 4]],
            crso._get_review_source_span_fragments(chant_source, "光よ集え", c_span, ["光よ", "集え"],
                                                   non_breaking_spans=()),
        )

        # Unspaced CJK split inside an inline foreign_phrase in a dominant-English book is rejected,
        # while splitting cleanly outside the foreign phrase passes.
        foreign_source = (
            "She walked down the quiet hall and opened the heavy oak door slowly. "
            "He read 光よ集え on the bronze shield softly."
        )
        narr_text = "He read 光よ集え on the bronze shield softly."
        n_start = foreign_source.index(narr_text)
        narr_entry = _row(narr_text, speaker="NARRATOR", spoken=False, source_span=[n_start, n_start + len(narr_text)])
        bound_f_bad, q_f_bad = crso.get_review_source_binding(
            [narr_entry],
            [_row("He read 光よ", speaker="NARRATOR"), _row("集え on the bronze shield softly.", speaker="NARRATOR")],
            source_text=foreign_source,
        )
        self.assertIsNone(bound_f_bad)
        self.assertFalse(q_f_bad["passed"])
        self.assertEqual("non_breaking_span_split", q_f_bad["findings"][0]["reason_code"])
        bound_f_ok, q_f_ok = crso.get_review_source_binding(
            [narr_entry],
            [_row("He read", speaker="NARRATOR"), _row("光よ集え", speaker="ALICE"),
             _row("on the bronze shield softly.", speaker="NARRATOR")],
            source_text=foreign_source,
        )
        self.assertTrue(q_f_ok["passed"], q_f_ok)
        self.assertEqual(3, len(bound_f_ok))

        # Embedded Latin foreign_phrase inside a dominant-Japanese book: outer corner-bracket split passes,
        # inner split across the foreign phrase is rejected.
        jp_source = (
            "雨が静かに降り続き、古い時計の音が部屋に響いていた。誰も動かず、窓の外を見つめていた。"
            "彼女は「Good morning」と言った。"
        )
        jp_sent = "彼女は「Good morning」と言った。"
        j_start = jp_source.index(jp_sent)
        jp_entry = _row(jp_sent, speaker="NARRATOR", source_span=[j_start, j_start + len(jp_sent)])
        bound_jp_ok, q_jp_ok = crso.get_review_source_binding(
            [jp_entry],
            [_row("彼女は", speaker="NARRATOR"), _row("「Good morning」", speaker="ALICE"), _row("と言った。", speaker="NARRATOR")],
            source_text=jp_source,
        )
        self.assertTrue(q_jp_ok["passed"], q_jp_ok)
        bound_jp_bad, q_jp_bad = crso.get_review_source_binding(
            [jp_entry],
            [_row("彼女は「Good", speaker="NARRATOR"), _row("morning」と言った。", speaker="ALICE")],
            source_text=jp_source,
        )
        self.assertIsNone(bound_jp_bad)
        self.assertFalse(q_jp_bad["passed"])
        self.assertEqual("non_breaking_span_split", q_jp_bad["findings"][0]["reason_code"])


if __name__ == "__main__":
    unittest.main()
