"""Delivery reference clips for clone voices (#2688 P1).

Synthetic voices, text and bytes only. No model, GPU or listening claim
follows from these fixtures: they pin which reference each line resolves to,
what generation refuses, and that lines without an assignment keep the exact
take identity they had before.
"""
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import core
from core import AppError, handle_app_error
import delivery_clips
from delivery_clips import (MAX_DELIVERY_LINES, DeliveryClipRecordError, get_delivery_clip_problems,
                            get_delivery_clip_record, get_delivery_clip_refused_lines, get_delivery_clip_suggestion,
                            get_delivery_clip_views, get_orphaned_delivery_lines,
                            resolve_delivery_clips)
from project import ProjectManager
from take_publication import get_receipt_voice_digest, get_take_voice_identity
from timeline_anchors import build_uid_index, full_uid_index_context, resolve_timeline_anchors
import tts
from tts import get_chunk_render_voice_selection, get_chunk_voice_inputs
from tests.test_support import create_test_symlink_or_skip, skip_unless_symlink
from tests.refactor_patch_helpers import get_editor_family, patch_family


NEUTRAL = "designed_voices/alice.wav"
WHISPER = "designed_voices/alice__whisper.wav"
SHOUT = "designed_voices/alice__shout.wav"
TEEN = "designed_voices/alice_teen.wav"
TEEN_WHISPER = "designed_voices/alice_teen__whisper.wav"


def clip(ref_audio, for_ref=NEUTRAL, text="A soft synthetic sample.", for_sha="0" * 64, sha="1" * 64):
    return {"ref_audio": ref_audio, "ref_text": text, "sha256": sha,
            "for_ref_audio": for_ref, "for_ref_sha256": for_sha}


def rows(count, speaker="ALICE"):
    return [{"id": i, "uid": f"u{i}", "speaker": speaker, "text": f"Synthetic line {i}.",
             "instruct": ""} for i in range(count)]


def alice(**extra):
    return {"type": "clone", "ref_audio": NEUTRAL, "ref_text": "A plain synthetic sample.", "seed": 41,
            "delivery_clips": {"whisper": clip(WHISPER), "shout": clip(SHOUT, text="A loud synthetic sample.")},
            **extra}


def line(index, name="whisper", uid=None):
    point = {"from_index": index, "clip": name}
    if uid is not None:
        point["from_uid"] = uid
    return point


def ref_at(voices, book, index):
    return get_chunk_voice_inputs(voices, book[index], index)[book[index]["speaker"]]


def receipt_digest(voices, book, index):
    """The version-3 voice digest a take on this line binds (take_publication)."""
    name, effective, _ = get_chunk_render_voice_selection(voices, book[index]["speaker"], book[index], index)
    return get_receipt_voice_digest(3, effective[name], 41)


class ResolverTests(unittest.TestCase):
    def test_assigned_line_uses_clip_and_neighbours_stay_neutral(self):
        # Plan test 1.
        book = rows(6)
        voices = {"ALICE": alice(delivery_lines=[line(9, uid="u2")])}
        resolved = resolve_timeline_anchors(voices, book)
        self.assertEqual((WHISPER, "A soft synthetic sample."),
                         (ref_at(resolved, book, 2)["ref_audio"], ref_at(resolved, book, 2)["ref_text"]))
        for index in (0, 1, 3, 4, 5):
            self.assertEqual((NEUTRAL, "A plain synthetic sample."),
                             (ref_at(resolved, book, index)["ref_audio"], ref_at(resolved, book, index)["ref_text"]))
        self.assertEqual({41}, {ref_at(resolved, book, index)["seed"] for index in range(6)})
        self.assertIn("delivery_lines", voices["ALICE"])  # Rule 17: input untouched
        self.assertNotIn("delivery_lines", resolved["ALICE"])

    def test_untagged_rows_keep_byte_equal_take_identity(self):
        # Plan test 2: the v3 digest and the invalidation projection of every
        # untagged line are unchanged by clips and assignments.
        book = rows(8) + rows(2, speaker="BOB")
        teen = {"type": "clone", "ref_audio": TEEN, "ref_text": "A younger synthetic sample.", "seed": 41}
        plain = {"ALICE": {k: v for k, v in alice(versions={"teen": teen}).items() if k != "delivery_clips"},
                 "BOB": {"type": "custom", "voice": "Ryan", "seed": 41}}
        plain["ALICE"]["version_timeline"] = [{"from_index": 5, "from_uid": "u5", "version_id": "teen"}]
        tagged = copy.deepcopy(plain)
        tagged["ALICE"]["delivery_clips"] = alice()["delivery_clips"]
        tagged["ALICE"]["versions"]["teen"]["delivery_clips"] = {"whisper": clip(TEEN_WHISPER, for_ref=TEEN)}
        tagged["ALICE"]["delivery_lines"] = [line(2, uid="u2"), line(6, uid="u6"), line(3, "shout", uid="u3")]
        before = resolve_timeline_anchors(plain, book)
        after = resolve_timeline_anchors(tagged, book)
        for index in set(range(len(book))) - {2, 3, 6}:
            with self.subTest(index=index):
                old = get_chunk_voice_inputs(before, book[index], index)
                new = get_chunk_voice_inputs(after, book[index], index)
                self.assertEqual(json.dumps(old, sort_keys=True), json.dumps(new, sort_keys=True))
                name, old_entry, _ = get_chunk_render_voice_selection(before, book[index]["speaker"], book[index], index)
                _, new_entry, _ = get_chunk_render_voice_selection(after, book[index]["speaker"], book[index], index)
                self.assertEqual(get_take_voice_identity(old_entry[name], 41),
                                 get_take_voice_identity(new_entry[name], 41))
                self.assertEqual(receipt_digest(before, book, index), receipt_digest(after, book, index))
        for index in (2, 3, 6):
            self.assertNotEqual(receipt_digest(before, book, index), receipt_digest(after, book, index))

    def test_config_without_delivery_lines_is_returned_unchanged(self):
        voices = {"ALICE": alice()}
        self.assertIs(voices, resolve_delivery_clips(voices, {}))
        self.assertIs(voices, resolve_timeline_anchors(voices, rows(3)))

    def test_resolving_twice_equals_resolving_once(self):
        # Plan test 3.
        book = rows(12)
        teen = {"type": "clone", "ref_audio": TEEN, "ref_text": "A younger synthetic sample.",
                "delivery_clips": {"whisper": clip(TEEN_WHISPER, for_ref=TEEN)}}
        voices = {"ALICE": alice(versions={"teen": teen}, delivery_lines=[line(2, uid="u2"), line(7, uid="u7")],
                                 version_timeline=[{"from_index": 6, "from_uid": "u6", "version_id": "teen"}])}
        once = resolve_timeline_anchors(voices, book)
        self.assertEqual(once, resolve_timeline_anchors(once, book))
        self.assertEqual(once, resolve_timeline_anchors(once, rows(3), sparse=True))

    def test_state_clip_and_state_boundaries(self):
        # Plan test 4: a state over [10, 50) with its own whisper.
        book = rows(60)
        teen = {"type": "clone", "ref_audio": TEEN, "ref_text": "A younger synthetic sample.", "seed": 77,
                "delivery_clips": {"whisper": clip(TEEN_WHISPER, for_ref=TEEN)}}
        timeline = [{"from_index": 10, "from_uid": "u10", "version_id": "teen"},
                    {"from_index": 50, "from_uid": "u50", "version_id": None}]
        voices = {"ALICE": alice(versions={"teen": teen}, version_timeline=timeline,
                                 delivery_lines=[line(i, uid=f"u{i}") for i in (9, 10, 20, 49)])}
        resolved = resolve_timeline_anchors(voices, book)
        expected = {8: NEUTRAL, 9: WHISPER, 10: TEEN_WHISPER, 11: TEEN, 19: TEEN, 20: TEEN_WHISPER,
                    21: TEEN, 48: TEEN, 49: TEEN_WHISPER, 50: NEUTRAL, 51: NEUTRAL}
        self.assertEqual(expected, {index: ref_at(resolved, book, index)["ref_audio"] for index in expected})
        self.assertEqual([41, 77, 77, 77, 41], [ref_at(resolved, book, i)["seed"] for i in (9, 10, 20, 49, 50)])
        # One point per line: a replaced state start and an existing boundary are not duplicated.
        self.assertEqual([(9, "delivery:whisper:"), (10, "delivery:whisper:teen"), (11, "teen"),
                          (20, "delivery:whisper:teen"), (21, "teen"), (49, "delivery:whisper:teen"), (50, None)],
                         [(p["from_index"], p["version_id"]) for p in resolved["ALICE"]["version_timeline"]])

    def test_state_without_its_own_clip_does_not_use_the_base_clip(self):
        # Plan test 5 (negative): the base clip is bound to the base reference.
        book = rows(30)
        teen = {"type": "clone", "ref_audio": TEEN, "ref_text": "A younger synthetic sample."}
        voices = {"ALICE": alice(versions={"teen": teen}, delivery_lines=[line(20, uid="u20")],
                                 version_timeline=[{"from_index": 10, "from_uid": "u10", "version_id": "teen"}])}
        resolved = resolve_timeline_anchors(voices, book)
        self.assertEqual(TEEN, ref_at(resolved, book, 20)["ref_audio"])
        problems = get_delivery_clip_problems(voices, book, [20])
        self.assertEqual({20: [{"speaker": "ALICE", "clip": "whisper", "reason": "clip_stale"}]}, problems)

    def test_non_clone_ensemble_and_narrator_assignments_are_unchanged_and_reported(self):
        # Plan test 6 (negative).
        cases = {
            "custom": ({"type": "custom", "voice": "Ryan", "seed": 41}, "ALICE", "not_clone"),
            "design": ({"type": "design", "description": "A synthetic voice.", "seed": 41}, "ALICE", "not_clone"),
            "lora": ({"type": "lora", "adapter_path": "lora_models/x", "seed": 41}, "ALICE", "not_clone"),
            "ensemble": ({"type": "ensemble", "members": ["BOB"]}, "ALICE", "not_clone"),
            "narrator": (alice(), "NARRATOR", "narrator"),
        }
        for label, (entry, name, reason) in cases.items():
            with self.subTest(label=label):
                book = rows(4, speaker=name)
                plain = {name: entry, "BOB": {"type": "custom", "voice": "Ryan", "seed": 41}}
                tagged = copy.deepcopy(plain)
                tagged[name]["delivery_clips"] = alice()["delivery_clips"]
                tagged[name]["delivery_lines"] = [line(1, uid="u1")]
                before = resolve_timeline_anchors({**plain, name: {**plain[name], "delivery_clips":
                                                                   tagged[name]["delivery_clips"]}}, book)
                after = resolve_timeline_anchors(tagged, book)
                for index in range(4):
                    self.assertEqual(get_chunk_voice_inputs(before, book[index], index),
                                     get_chunk_voice_inputs(after, book[index], index))
                self.assertEqual(reason, get_delivery_clip_problems(tagged, book, [1])[1][0]["reason"])

    def test_missing_incomplete_clip_and_malformed_timeline_are_reported(self):
        book = rows(4)
        incomplete = alice()
        del incomplete["delivery_clips"]["whisper"]["ref_text"]
        voices = {"ALICE": {**incomplete, "delivery_clips": {"whisper": incomplete["delivery_clips"]["whisper"]},
                            "delivery_lines": [line(1, uid="u1"), line(2, "shout", uid="u2")]}}
        resolved = resolve_timeline_anchors(voices, book)
        self.assertEqual([NEUTRAL, NEUTRAL], [ref_at(resolved, book, i)["ref_audio"] for i in (1, 2)])
        self.assertEqual({1: "clip_invalid", 2: "clip_missing"},
                         {i: p[0]["reason"] for i, p in get_delivery_clip_problems(voices, book).items()})
        broken = {"ALICE": alice(delivery_lines=[line(1, uid="u1")],
                                 style_timeline=[{"from_index": "late", "character_style": "x"}])}
        self.assertNotIn("delivery_lines", resolve_timeline_anchors(broken, book)["ALICE"])
        self.assertEqual("voice_invalid", get_delivery_clip_problems(broken, book)[1][0]["reason"])

    def test_assignment_on_a_narrator_row_is_refused(self):
        book = rows(3)
        book[1]["speaker"] = "NARRATOR"
        voices = {"ALICE": alice(delivery_lines=[line(1, uid="u1")]), "NARRATOR": {"type": "custom"}}
        self.assertEqual("narrator", get_delivery_clip_problems(voices, book, [1])[1][0]["reason"])

    def test_assignment_on_an_ensemble_member_line_is_refused(self):
        book = rows(3, speaker="GROUP")
        voices = {"GROUP": {"type": "ensemble", "members": ["ALICE"]},
                  "ALICE": alice(delivery_lines=[line(1, uid="u1")])}
        self.assertEqual("speaker_mismatch", get_delivery_clip_problems(voices, book, [1])[1][0]["reason"])

    def test_unknown_clip_unknown_uid_and_ambiguous_uid(self):
        # Plan test 7, as amended for delivery_lines by the owner (F2): a clip
        # belongs to its line, so an unknown or ambiguous uid applies to no line.
        book = rows(6)
        voices = {"ALICE": alice(delivery_lines=[line(1, "sigh", uid="u1")])}
        resolved = resolve_timeline_anchors(voices, book)
        self.assertEqual(NEUTRAL, ref_at(resolved, book, 1)["ref_audio"])
        self.assertEqual("unknown_clip", get_delivery_clip_problems(voices, book, [1])[1][0]["reason"])
        orphan = {"ALICE": alice(delivery_lines=[line(4, uid="gone")])}
        self.assertEqual([NEUTRAL] * 6, [ref_at(resolve_timeline_anchors(orphan, book), book, i)["ref_audio"]
                                         for i in range(6)])
        self.assertEqual({}, get_delivery_clip_problems(orphan, book))
        self.assertEqual({"ALICE": 1}, get_orphaned_delivery_lines(orphan, book))
        twice = rows(6)
        twice[5]["uid"] = "u0"  # u0 now names two lines: not resolvable
        ambiguous = {"ALICE": alice(delivery_lines=[line(3, uid="u0")])}
        resolved = resolve_timeline_anchors(ambiguous, twice)
        self.assertEqual([NEUTRAL] * 3, [ref_at(resolved, twice, i)["ref_audio"] for i in (3, 0, 5)])
        self.assertEqual({"ALICE": 1}, get_orphaned_delivery_lines(ambiguous, twice))

    def test_missing_assignments_normalize_saved_indices_and_hide_non_string_clips(self):
        from routers import editor
        for index, clip, expected_index in (("4", {"unexpected": "private"}, 4), (None, "quiet", 0)):
            with self.subTest(index=index), delivery_book({}, ["ALICE"]) as (_, manager):
                point = {"from_uid": "gone", "clip": clip}
                if index is not None:
                    point["from_index"] = index
                Path(manager.voice_config_path).write_text(json.dumps({"ALICE": alice(delivery_lines=[point])}))
                with patch_family(get_editor_family(), "project_manager", manager), patch_family(get_editor_family(), "SCRIPT_PATH", manager.script_path):
                    from book_state_transaction import get_book_operation_token
                    data = editor._get_editor_quality_sync(get_book_operation_token(manager.root_dir))
                self.assertEqual([{"speaker": "ALICE", "from_uid": "gone", "from_index": expected_index,
                                   "clip": clip if isinstance(clip, str) else None}], data.get("delivery_clip_missing"))

    def test_points_without_a_uid_keep_the_recorded_index(self):
        # A book without uids has no other anchor: the index fallback stays.
        book = [{key: value for key, value in row.items() if key != "uid"} for row in rows(4)]
        voices = {"ALICE": alice(delivery_lines=[line(2)])}
        resolved = resolve_timeline_anchors(voices, book)
        self.assertEqual([NEUTRAL, NEUTRAL, WHISPER, NEUTRAL], [ref_at(resolved, book, i)["ref_audio"] for i in range(4)])
        # With uids present, a point that never had one still uses its index.
        self.assertEqual(WHISPER, ref_at(resolve_timeline_anchors(voices, rows(4)), rows(4), 2)["ref_audio"])
        self.assertEqual({}, get_orphaned_delivery_lines(voices, rows(4)))
        self.assertEqual({"ALICE": 1}, get_orphaned_delivery_lines(voices, rows(2)))  # past the end

    def test_a_null_uid_is_accepted_and_keeps_the_recorded_index(self):
        # #2703 item 7: None is the stored form of "no uid", like an absent key.
        point = {"from_index": 2, "from_uid": None, "clip": "whisper"}
        self.assertEqual([point], delivery_clips.get_validated_delivery_lines([point]))
        book = rows(4)
        voices = {"ALICE": alice(delivery_lines=[point])}
        resolved = resolve_timeline_anchors(voices, book)
        self.assertEqual([NEUTRAL, NEUTRAL, WHISPER, NEUTRAL], [ref_at(resolved, book, i)["ref_audio"] for i in range(4)])
        self.assertEqual({}, get_orphaned_delivery_lines(voices, book))
        self.assertNotIn("lines_invalid", str(get_delivery_clip_problems(voices, book)))

    def test_a_uid_point_without_a_uid_index_keeps_its_recorded_index(self):
        # #2703 item 3: only a non-empty whole-book index can orphan a uid
        # point. With no index to look the uid up in, it keeps from_index.
        point = line(2, uid="u9")
        voices = {"ALICE": alice(delivery_lines=[point])}
        book = rows(4)
        for label, uid_index, resolved in (
                ("no rows and no bound index", None, resolve_timeline_anchors(voices)),
                ("empty index", {}, resolve_timeline_anchors(voices, uid_index={}))):
            with self.subTest(label):
                self.assertEqual(2, delivery_clips.get_delivery_line_index(point, uid_index))
                self.assertEqual([NEUTRAL, NEUTRAL, WHISPER, NEUTRAL],
                                 [ref_at(resolved, book, i)["ref_audio"] for i in range(4)])
                self.assertEqual(resolved, resolve_delivery_clips(voices, uid_index))

    def test_unmatched_delivery_suggests_nothing_and_stays_neutral(self):
        # Plan test 8 (negative): a suggestion never assigns.
        book = rows(3)
        book[0]["instruct"] = "Calm and even."
        book[1]["instruct"] = "Whispering to herself."
        voices = {"ALICE": alice()}
        views = get_delivery_clip_views(voices, book)
        self.assertEqual({1: {"delivery_clip_suggestion": "whisper"}}, views)
        resolved = resolve_timeline_anchors(voices, book)
        self.assertEqual([NEUTRAL] * 3, [ref_at(resolved, book, i)["ref_audio"] for i in range(3)])
        custom = {"ALICE": {"type": "custom", "voice": "Ryan", "delivery_clips": alice()["delivery_clips"]}}
        self.assertEqual({}, get_delivery_clip_views(custom, book))

    def test_resolver_ignores_a_reserved_id_collision_by_overlaying_its_own_version(self):
        book = rows(3)
        voices = {"ALICE": alice(delivery_lines=[line(1, uid="u1")],
                                 versions={"delivery:whisper:": {"ref_audio": "designed_voices/other.wav"}})}
        resolved = resolve_timeline_anchors(voices, book)
        self.assertEqual(WHISPER, ref_at(resolved, book, 1)["ref_audio"])


class SuggestionTests(unittest.TestCase):
    def test_keyword_table_accepts_and_rejects(self):
        # Plan test 16 (Rule 21): labels it must accept and labels it must REJECT.
        accept = {
            "Whispering.": "whisper", "whispers urgently": "whisper", "In a hushed voice": "whisper",
            "Hush, quietly": "whisper", "barely above a whisper": "whisper", "WHISPERED": "whisper",
            "Shouting angrily": "shout", "yells": "shout", "She screamed.": "shout",
            "bellowing orders": "shout", "Roars with laughter": "shout", "yelling": "shout",
            "Not loud; whispering.": "whisper",
        }
        reject = ["", "Calmly.", "Softly.", "quietly", "Soft and quiet.", "yellow-tinted mood",
                  "an uproar of thought", "Shouts, then whispers.", "not whispering", "Not quite a whisper.",
                  "No longer shouting.", "Stops yelling.", "stop screaming", None, 7]
        for text, expected in accept.items():
            with self.subTest(text=text):
                self.assertEqual(expected, get_delivery_clip_suggestion(text))
        for text in reject:
            with self.subTest(text=text):
                self.assertIsNone(get_delivery_clip_suggestion(text))


@contextmanager
def delivery_book(voices, speakers, *, done=False):
    """A real book directory: script, chunks, voices and synthetic clip files."""
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        root = Path(tmp)
        for name, data in ((NEUTRAL, b"neutral"), (WHISPER, b"whisper"), (SHOUT, b"shout"),
                           (TEEN, b"teen"), (TEEN_WHISPER, b"teen-whisper")):
            (root / name).parent.mkdir(exist_ok=True)
            (root / name).write_bytes(data)
        (root / "annotated_script.json").write_text(json.dumps(
            [{"speaker": speaker, "text": f"Synthetic line {i}."} for i, speaker in enumerate(speakers)]))
        (root / "state.json").write_text('{"active_book_id":"book","book_generation":"one"}')
        manager = ProjectManager(tmp)
        book = [{"id": i, "uid": f"u{i}", "speaker": speaker, "text": f"Synthetic line {i}.", "instruct": "",
                 **({"status": "done", "audio_path": f"voicelines/line_{i}.wav"} if done else {"status": "pending"})}
                for i, speaker in enumerate(speakers)]
        manager.save_chunks(book)
        (root / "voice_config.json").write_text(json.dumps(voices))
        from routers import voices as voice_routes
        from tests.refactor_patch_helpers import patch_family
        from tests.voice_route_family import VOICE_ROUTE_MODULES
        stack.enter_context(patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp}))
        stack.enter_context(patch.object(core, "DATA_DIR", tmp))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")))
        yield root, manager


def write_clip(path):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", ""))
        stream.writeframes(b"\x00\x10" * 1600)


def bind_clips(voices):
    """Record the real digests, as the register route does."""
    bound = copy.deepcopy(voices)
    for entry in [bound["ALICE"], *(bound["ALICE"].get("versions") or {}).values()]:
        for record in (entry.get("delivery_clips") or {}).values():
            record["sha256"] = delivery_clips.get_voice_asset_sha256(record["ref_audio"])
            record["for_ref_sha256"] = delivery_clips.get_voice_asset_sha256(record["for_ref_audio"])
    return bound


MALFORMED_LINES = ({"1": "whisper"}, "u1", [None], ["whisper@1"],
                   [{"from_index": "one", "clip": "whisper"}], [{"from_index": -1, "clip": "whisper"}],
                   [{"from_index": 1.5, "clip": "whisper"}],
                   *([line(1, uid=uid)] for uid in (5, "", True, ["u1"], {"u": 1}, " u1 ", "x" * 129)))


class PreflightTests(unittest.TestCase):
    def test_missing_clip_and_rewritten_reference_refuse_the_named_line(self):
        # Plan tests 10 and 11.
        with delivery_book({}, ["ALICE"] * 4) as (root, manager):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(1, uid="u1"), line(2, "shout", uid="u2")])})
            book = manager.load_chunks()
            self.assertEqual({}, get_delivery_clip_problems(voices, book))
            (root / WHISPER).unlink()
            self.assertEqual({1: [{"speaker": "ALICE", "clip": "whisper", "reason": "file_missing"}]},
                             get_delivery_clip_problems(voices, book))
            self.assertEqual({}, get_delivery_clip_problems(voices, book, [0, 2, 3]))
            (root / WHISPER).write_bytes(b"whisper")
            (root / NEUTRAL).write_bytes(b"newtral")  # same size, rewritten in place
            problems = get_delivery_clip_problems(voices, book)
            self.assertEqual({1, 2}, set(problems))
            self.assertEqual({"reference_changed"}, {p[0]["reason"] for p in problems.values()})
            message = get_delivery_clip_refused_lines(problems)
            self.assertIn("chunk 1 (ALICE whisper", message)
            self.assertIn("chunk 2 (ALICE shout", message)

    def test_a_rewritten_clip_or_a_record_without_its_digest_is_refused(self):
        # F1: the clip's own sha256 binds the bytes it was registered with.
        with delivery_book({}, ["ALICE"] * 3) as (root, manager):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(1, uid="u1")])})
            book = manager.load_chunks()
            self.assertEqual({}, get_delivery_clip_problems(voices, book))
            for label, data in (("other bytes", b"wh1sper"), ("the neutral reference's bytes", b"neutral")):
                with self.subTest(label):
                    (root / WHISPER).write_bytes(data)
                    self.assertEqual({1: [{"speaker": "ALICE", "clip": "whisper", "reason": "clip_changed"}]},
                                     get_delivery_clip_problems(voices, book))
                    self.assertIn("the clip file changed", get_delivery_clip_refused_lines(
                        get_delivery_clip_problems(voices, book)))
            (root / WHISPER).write_bytes(b"whisper")
            self.assertEqual({}, get_delivery_clip_problems(voices, book))
            for value in (None, "", 7):
                unsigned = copy.deepcopy(voices)
                record = unsigned["ALICE"]["delivery_clips"]["whisper"]
                record.pop("sha256") if value is None else record.update(sha256=value)
                with self.subTest(sha256=value):
                    self.assertEqual("clip_invalid", get_delivery_clip_problems(unsigned, book)[1][0]["reason"])
                    self.assertEqual(NEUTRAL, ref_at(resolve_timeline_anchors(unsigned, book), book, 1)["ref_audio"])

    def test_malformed_stored_lines_refuse_that_voice_s_lines(self):
        from timeline_anchors import normalize_anchor_uid
        with self.assertRaises(UnicodeEncodeError):
            normalize_anchor_uid("u\ud800")
        # F3: generation refuses what the save route and scope rebase refuse.
        book = rows(4)
        book[2]["speaker"] = "BOB"
        for lines in (*MALFORMED_LINES, [line(1, uid="u\ud800")]):
            voices = {"ALICE": alice(delivery_lines=lines), "BOB": {"type": "custom", "voice": "Ryan"}}
            with self.subTest(lines=lines):
                problem = {"speaker": "ALICE", "clip": None, "reason": "lines_invalid"}
                self.assertEqual({0: [problem], 1: [problem], 3: [problem]}, get_delivery_clip_problems(voices, book))
                self.assertEqual({}, get_delivery_clip_problems(voices, book, [2]))
                self.assertEqual({3: {"delivery_clip_problem": problem}},
                                 {i: v for i, v in get_delivery_clip_views(voices, book).items() if i == 3})
                self.assertIn("chunk 3 (ALICE: the saved delivery clip assignments are malformed)",
                              get_delivery_clip_refused_lines(get_delivery_clip_problems(voices, book, [3])))
                resolved = resolve_timeline_anchors(voices, book)
                self.assertNotIn("delivery_lines", resolved["ALICE"])
                self.assertEqual(NEUTRAL, ref_at(resolved, book, 1)["ref_audio"])
        self.assertEqual({}, get_delivery_clip_problems({"ALICE": alice(delivery_lines=None)}, book))

    def test_clip_deleted_after_preflight_fails_the_row_as_missing_asset(self):
        # Plan test 10, second half: the engine never falls back to neutral.
        book = rows(3)
        voices = {"ALICE": alice(delivery_lines=[line(1, uid="u1")])}
        resolved = resolve_timeline_anchors(voices, book)
        name, effective, _ = get_chunk_render_voice_selection(resolved, "ALICE", book[1], 1)
        engine = tts.TTSEngine({"tts": {"mode": "local"}})
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp}), \
                patch.object(engine, "_init_local_clone", side_effect=AssertionError("no model load")), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            result = engine.generate_voice_result("Synthetic words.", "", name, effective,
                                                  str(Path(tmp) / "out.wav"))
        self.assertEqual("missing_asset", result.failure.category)
        self.assertIn("alice__whisper.wav", result.failure.detail)


class GenerationRouteTests(unittest.TestCase):
    def test_generation_routes_refuse_unusable_clips_before_scheduling(self):
        from routers import editor
        with delivery_book({}, ["ALICE"] * 3) as (root, manager):
            Path(manager.voice_config_path).write_text(json.dumps(
                {"ALICE": alice(delivery_lines=[line(1, uid="u1")])}))  # digest never recorded
            app = FastAPI(); app.include_router(editor.router)
            app.add_exception_handler(AppError, handle_app_error)
            with patch_family(get_editor_family(), "project_manager", manager), \
                    patch_family(get_editor_family(), "check_global_gpu_lock"), \
                    patch_family(get_editor_family(), "load_app_config", return_value={}), \
                    patch_family(get_editor_family(), "register_claimed_background_task", side_effect=lambda _tasks, name, claim, _task:
                                 editor.release_gpu_task_claim(name, claim, pending_only=True)) as schedule, \
                    TestClient(app) as client:
                for route, body in (("/api/generate_batch", {"indices": [0, 1]}),
                                    ("/api/generate_batch_fast", {"indices": [1]}),
                                    ("/api/chunks/1/generate", None)):
                    with self.subTest(route=route):
                        response = client.post(route, json=body)
                        self.assertEqual(409, response.status_code, response.text)
                        body = response.json()
                        self.assertEqual("error.generation.delivery_clips_unusable", body["message_key"])
                        lines = "chunk 1 (ALICE whisper: the clip file changed after it was registered)"
                        self.assertEqual(lines, body["message_values"]["lines"])
                        self.assertEqual({"1": [{"speaker": "ALICE", "clip": "whisper", "reason": "clip_changed"}]},
                                         body.get("data", {}).get("delivery_problems"))
                        self.assertEqual(f"Delivery clips cannot be used on {lines}. Fix the clip or clear "
                                         "these assignments, then generate again.", body["detail"])
                        schedule.assert_not_called()
                response = client.post("/api/generate_batch", json={"indices": [0, 2]})
                self.assertEqual(200, response.status_code, response.text)
                Path(manager.voice_config_path).write_text(json.dumps(
                    bind_clips({"ALICE": alice(delivery_lines=[line(1, uid="u1")])})))
                response = client.post("/api/chunks/1/generate")
                self.assertEqual(200, response.status_code, response.text)
                for label, config, detail in (
                        ("clip rewritten", None, "chunk 1 (ALICE whisper: the clip file changed"),
                        ("malformed lines", {"ALICE": alice(delivery_lines={"1": "whisper"})},
                         "chunk 1 (ALICE: the saved delivery clip assignments are malformed)")):
                    schedule.reset_mock()
                    if config is None:
                        (root / WHISPER).write_bytes(b"neutral")
                    else:
                        (root / WHISPER).write_bytes(b"whisper")
                        Path(manager.voice_config_path).write_text(json.dumps(config))
                    for route, body in (("/api/generate_batch", {"indices": [0, 1]}),
                                        ("/api/generate_batch_fast", {"indices": [1]}),
                                        ("/api/chunks/1/generate", None)):
                        with self.subTest(label, route=route):
                            response = client.post(route, json=body)
                            self.assertEqual(409, response.status_code, response.text)
                            self.assertIn(detail, response.json()["detail"])
                            self.assertIn(detail, response.json()["message_values"]["lines"])
                            schedule.assert_not_called()
                Path(manager.voice_config_path).write_text("{")  # unreadable: admission as before
                response = client.post("/api/generate_batch", json={"indices": [1]})
                self.assertEqual(200, response.status_code, response.text)

    def test_a_uid_that_is_not_a_non_empty_string_refuses_every_line_of_the_voice(self):
        # #2703 item 7: before the fix, from_uid 5 resolved silently by index.
        from routers import editor
        with delivery_book({}, ["ALICE", "BOB", "ALICE"]) as (root, manager):
            app = FastAPI(); app.include_router(editor.router)
            app.add_exception_handler(AppError, handle_app_error)
            with patch_family(get_editor_family(), "project_manager", manager), \
                    patch_family(get_editor_family(), "check_global_gpu_lock"), \
                    patch_family(get_editor_family(), "load_app_config", return_value={}), \
                    patch_family(get_editor_family(), "register_claimed_background_task", side_effect=lambda _tasks, name, claim, _task:
                                 editor.release_gpu_task_claim(name, claim, pending_only=True)) as schedule, \
                    TestClient(app) as client:
                reason = "ALICE: the saved delivery clip assignments are malformed"
                for uid in (5, "", " u1 ", "x" * 129):
                    voices = bind_clips({"ALICE": alice(delivery_lines=[{"from_index": 1, "from_uid": uid,
                                                                         "clip": "whisper"}]),
                                         "BOB": {"type": "custom", "voice": "Ryan"}})
                    Path(manager.voice_config_path).write_text(json.dumps(voices))
                    with self.subTest(from_uid=uid):
                        response = client.post("/api/generate_batch", json={"indices": [0, 1, 2]})
                        self.assertEqual(409, response.status_code, response.text)
                        self.assertEqual("error.generation.delivery_clips_unusable", response.json()["message_key"])
                        self.assertEqual(f"chunk 0 ({reason}); chunk 2 ({reason})",
                                         response.json()["message_values"]["lines"])
                        schedule.assert_not_called()
                        response = client.post("/api/generate_batch", json={"indices": [1]})
                        self.assertEqual(200, response.status_code, response.text)
                        schedule.reset_mock()


class OrphanedAssignmentTests(unittest.TestCase):
    """F2: a clip belongs to its line. Owner decision, 2026-12-06."""

    def test_deleting_an_assigned_line_moves_its_clip_nowhere(self):
        for label, speakers in (("same speaker next", ["ALICE", "ALICE", "ALICE", "ALICE", "ALICE"]),
                                ("other speaker next", ["ALICE", "ALICE", "ALICE", "BOB", "ALICE"])):
            with self.subTest(label), delivery_book({}, speakers, done=True) as (root, manager):
                voices = bind_clips({"ALICE": alice(delivery_lines=[line(2, uid="u2")]),
                                     "BOB": {"type": "custom", "voice": "Ryan", "seed": 7}})
                Path(manager.voice_config_path).write_text(json.dumps(voices))
                before = manager.load_chunks()
                deleted, after = manager.delete_chunk(2, expected_uid="u2")
                self.assertEqual(["u0", "u1", "u3", "u4"], [row["uid"] for row in after])
                # No other row loses its audio, and none is refused.
                self.assertEqual([(row["status"], row["audio_path"]) for row in before if row["uid"] != "u2"],
                                 [(row["status"], row["audio_path"]) for row in manager.load_chunks()])
                self.assertEqual({}, get_delivery_clip_problems(voices, after))
                resolved = resolve_timeline_anchors(voices, after)
                self.assertEqual(NEUTRAL, ref_at(resolved, after, 0)["ref_audio"])
                self.assertEqual(NEUTRAL, ref_at(resolved, after, 3)["ref_audio"])
                if speakers[3] == "ALICE":
                    self.assertEqual(NEUTRAL, ref_at(resolved, after, 2)["ref_audio"])
                else:
                    self.assertEqual(ref_at(resolve_timeline_anchors(voices, before), before, 3),
                                     ref_at(resolved, after, 2))
                self.assertEqual({"ALICE": 1}, get_orphaned_delivery_lines(voices, after))
                # The assignment stays stored, so undoing the deletion restores the clip.
                restored = manager.restore_chunk(2, deleted)
                self.assertEqual(WHISPER, ref_at(resolve_timeline_anchors(voices, restored), restored, 2)["ref_audio"])
                self.assertEqual("done", manager.load_chunks()[2]["status"])
                self.assertEqual({}, get_orphaned_delivery_lines(voices, restored))

    def test_a_moved_or_rewritten_line_that_keeps_its_uid_keeps_its_clip(self):
        with delivery_book({}, ["ALICE"] * 4) as (root, manager):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(2, uid="u2")])})
            Path(manager.voice_config_path).write_text(json.dumps(voices))
            manager.insert_chunk(0)
            manager.update_chunk(3, {"text": "Synthetic line two, regenerated."})
            book = manager.load_chunks()
            self.assertEqual("u2", book[3]["uid"])
            resolved = resolve_timeline_anchors(voices, book)
            self.assertEqual([NEUTRAL, NEUTRAL, NEUTRAL, WHISPER, NEUTRAL],
                             [ref_at(resolved, book, i)["ref_audio"] for i in range(5)])
            self.assertEqual({}, get_delivery_clip_problems(voices, book))
            self.assertEqual({}, get_orphaned_delivery_lines(voices, book))

    def test_sparse_batches_resolve_against_the_bound_whole_book_index(self):
        book = rows(6)
        # u3 now sits at index 3; the stale recorded index is 1.
        voices = {"ALICE": alice(delivery_lines=[line(1, uid="u3")])}
        batch = [{**book[i], "index": i} for i in (1, 3)]
        with full_uid_index_context(build_uid_index(book)):
            resolved = resolve_timeline_anchors(voices, batch, sparse=True)
        self.assertEqual(WHISPER, ref_at(resolved, book, 3)["ref_audio"])
        self.assertEqual(NEUTRAL, ref_at(resolved, book, 1)["ref_audio"])
        self.assertEqual(NEUTRAL, ref_at(resolved, book, 4)["ref_audio"])
        # Unbound, a batch that lacks the anchor row never lands the clip on the
        # row at the stale index.
        alone = resolve_timeline_anchors(voices, [batch[0]], sparse=True)
        self.assertEqual(NEUTRAL, ref_at(alone, book, 1)["ref_audio"])

    def test_the_editor_review_reports_orphaned_assignments(self):
        from routers import editor
        with delivery_book({}, ["ALICE"] * 3) as (root, manager):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(1, uid="u1"), line(5, uid="gone")])})
            Path(manager.voice_config_path).write_text(json.dumps(voices))
            app = FastAPI(); app.include_router(editor.router)
            with patch_family(get_editor_family(), "project_manager", manager), \
                    patch_family(get_editor_family(), "SCRIPT_PATH", str(root / "annotated_script.json")), TestClient(app) as client:
                token = client.get("/api/chunks/status").json()["book_token"]
                response = client.get("/api/chunks/quality", params={"expected_book_token": token})
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual({"ALICE": 1}, response.json()["delivery_clip_orphans"])
                Path(manager.voice_config_path).write_text(json.dumps({"ALICE": alice()}))
                response = client.get("/api/chunks/quality", params={"expected_book_token": token})
                self.assertEqual({}, response.json()["delivery_clip_orphans"])


def voice_client(stack):
    from routers import voices as voice_routes
    from tests.refactor_patch_helpers import patch_family
    from tests.voice_route_family import VOICE_ROUTE_MODULES
    app = FastAPI(); app.include_router(voice_routes.router)
    app.add_exception_handler(AppError, handle_app_error)
    return stack.enter_context(TestClient(app)), voice_routes._ensure_voice_snapshot()["book_token"]


class VoiceRouteTests(unittest.TestCase):
    def client(self, stack):
        return voice_client(stack)

    def test_saving_and_clearing_an_assignment_invalidates_exactly_that_line(self):
        # Plan test 9.
        with delivery_book({}, ["ALICE"] * 5, done=True) as (root, manager), ExitStack() as stack:
            config = Path(manager.voice_config_path)
            config.write_text(json.dumps(bind_clips({"ALICE": alice()})))
            client, token = self.client(stack)
            before = manager.load_chunks()
            response = client.post("/api/voices/ALICE/delivery_lines", json={
                "book_token": token, "lines": [{"from_index": 2, "from_uid": "u2", "clip": "whisper"}]})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([{"from_uid": "u2", "from_index": 2, "clip": "whisper"}],
                             json.loads(config.read_text())["ALICE"]["delivery_lines"])
            after = manager.load_chunks()
            self.assertEqual([2], [i for i in range(5) if after[i] != before[i]])
            self.assertEqual(("pending", None), (after[2]["status"], after[2]["audio_path"]))
            rerendered = copy.deepcopy(after)
            rerendered[2].update(status="done", audio_path="voicelines/line_2.wav")
            manager.save_chunks(rerendered)
            response = client.post("/api/voices/ALICE/delivery_lines", json={
                "book_token": token, "lines": [{"from_index": 2, "from_uid": "u2", "clip": None}]})
            self.assertEqual(200, response.status_code, response.text)
            self.assertNotIn("delivery_lines", json.loads(config.read_text())["ALICE"])
            cleared = manager.load_chunks()
            self.assertEqual([2], [i for i in range(5) if cleared[i] != rerendered[i]])
            self.assertEqual("pending", cleared[2]["status"])

    def test_delivery_lines_route_validation(self):
        with delivery_book({}, ["ALICE"] * 3) as (root, manager), ExitStack() as stack:
            config = Path(manager.voice_config_path)
            config.write_text(json.dumps({"ALICE": alice()}))
            client, token = self.client(stack)
            original = config.read_bytes()
            for body in ({"book_token": token, "lines": [{"from_index": 1, "clip": "sigh"}]},
                         {"book_token": token, "lines": []},
                         {"book_token": token, "lines": [{"from_index": 1, "clip": "whisper"}] * 51},
                         {"lines": [{"from_index": 1, "clip": "whisper"}]}):
                with self.subTest(body=str(body)[:60]):
                    self.assertEqual(422, client.post("/api/voices/ALICE/delivery_lines", json=body).status_code)
            self.assertEqual(409, client.post("/api/voices/ALICE/delivery_lines", json={
                "book_token": "f" * 64, "lines": [{"from_index": 1, "clip": "whisper"}]}).status_code)
            self.assertEqual(409, client.post("/api/voices/ALICE/delivery_lines", json={
                "book_token": token, "lines": [{"from_index": 9, "clip": "whisper"}]}).status_code)
            self.assertEqual(original, config.read_bytes())
            full = {"ALICE": alice(delivery_lines=[line(i, uid=f"x{i}") for i in range(10, 10 + MAX_DELIVERY_LINES)])}
            config.write_text(json.dumps(full))
            response = client.post("/api/voices/ALICE/delivery_lines", json={
                "book_token": token, "lines": [{"from_index": 1, "clip": "whisper"}]})
            self.assertEqual(422, response.status_code, response.text)
            self.assertEqual({"detail": f"A voice can have up to {MAX_DELIVERY_LINES} delivery clip lines.",
                              "message_key": "error.voice.delivery_lines_limit",
                              "message_values": {"limit": MAX_DELIVERY_LINES}}, response.json())
            response = client.post("/api/voices/ALICE/delivery_lines", json={
                "book_token": token, "lines": [{"from_index": 1, "clip": None}]})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(MAX_DELIVERY_LINES, len(json.loads(config.read_text())["ALICE"]["delivery_lines"]))

    def test_saving_a_line_keeps_an_orphan_recorded_at_the_same_index(self):
        # F2: an orphan applies to no line, so a new assignment never replaces it.
        with delivery_book({}, ["ALICE"] * 3) as (root, manager), ExitStack() as stack:
            config = Path(manager.voice_config_path)
            config.write_text(json.dumps({"ALICE": alice(delivery_lines=[line(1, "shout", uid="gone")])}))
            client, token = self.client(stack)
            response = client.post("/api/voices/ALICE/delivery_lines", json={
                "book_token": token, "lines": [{"from_index": 1, "from_uid": "u1", "clip": "whisper"}]})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([line(1, "shout", uid="gone"), {"from_uid": "u1", "from_index": 1, "clip": "whisper"}],
                             json.loads(config.read_text())["ALICE"]["delivery_lines"])

    def test_assignment_backfills_a_missing_line_uid_and_refuses_malformed_storage(self):
        with delivery_book({}, ["ALICE"] * 3) as (root, manager), ExitStack() as stack:
            config = Path(manager.voice_config_path)
            config.write_text(json.dumps({"ALICE": alice()}))
            saved = json.loads(Path(manager.chunks_path).read_text())
            del saved[1]["uid"]
            Path(manager.chunks_path).write_text(json.dumps(saved))
            client, token = self.client(stack)
            response = client.post("/api/voices/ALICE/delivery_lines", json={
                "book_token": token, "lines": [{"from_index": 1, "clip": "shout"}]})
            self.assertEqual(200, response.status_code, response.text)
            uid = json.loads(Path(manager.chunks_path).read_text())[1]["uid"]
            self.assertTrue(uid)
            self.assertEqual([{"from_uid": uid, "from_index": 1, "clip": "shout"}],
                             json.loads(config.read_text())["ALICE"]["delivery_lines"])
            for lines in MALFORMED_LINES:
                with self.subTest(lines=lines):
                    config.write_text(json.dumps({"ALICE": alice(delivery_lines=lines)}))
                    original = config.read_bytes()
                    response = client.post("/api/voices/ALICE/delivery_lines", json={
                        "book_token": token, "lines": [{"from_index": 1, "clip": None}]})
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertIn("assignments are malformed", response.json()["detail"])
                    self.assertEqual("error.voice.delivery_lines_malformed", response.json()["message_key"])
                    self.assertEqual(original, config.read_bytes())

    def test_register_rejects_empty_and_undecodable_clips_without_rebinding(self):
        with delivery_book({"ALICE": alice()}, ["ALICE"]) as (root, manager), ExitStack() as stack:
            client, token = self.client(stack)
            config = Path(manager.voice_config_path)
            original = config.read_bytes()
            for data in (b"", b"not a recording"):
                with self.subTest(data=data):
                    (root / WHISPER).write_bytes(data)
                    response = client.post("/api/voices/ALICE/delivery_clips/whisper", json={
                        "book_token": token, "ref_audio": WHISPER, "ref_text": "Soft."})
                    self.assertEqual(400, response.status_code, response.text)
                    self.assertEqual("error.voice.delivery_clip_invalid_file", response.json()["message_key"])
                    self.assertEqual(original, config.read_bytes())

    def test_register_checks_the_size_limit_before_decoding(self):
        import audio_validation
        for clip_path in (WHISPER, "designed_voices/sample.bin"):
            with self.subTest(clip_path=clip_path):
                with delivery_book({"ALICE": alice()}, ["ALICE"]) as (root, manager), ExitStack() as stack:
                    client, token = self.client(stack)
                    config = Path(manager.voice_config_path)
                    original = config.read_bytes()
                    write_clip(root / clip_path)
                    size = (root / clip_path).stat().st_size
                    url = "/api/voices/ALICE/delivery_clips/whisper"
                    body = {"book_token": token, "ref_audio": clip_path, "ref_text": "Soft."}
                    decode = stack.enter_context(patch.object(audio_validation, "validate_generated_audio",
                                                              wraps=audio_validation.validate_generated_audio))
                    with patch("voice_manifest.MAX_VOICE_ASSET_BYTES", size - 1):
                        refused = client.post(url, json=body)
                    self.assertEqual(422, refused.status_code, refused.text)
                    self.assertEqual("error.voice.delivery_clip_unreadable", refused.json()["message_key"])
                    self.assertEqual(original, config.read_bytes())
                    decode.assert_not_called()
                    with patch("voice_manifest.MAX_VOICE_ASSET_BYTES", size):
                        accepted = client.post(url, json=body)
                    self.assertEqual(200, accepted.status_code, accepted.text)
                    decode.assert_called_once_with(str(root / clip_path), "delivery clip")
                    record = json.loads(config.read_text())["ALICE"]["delivery_clips"]["whisper"]
                    self.assertEqual(delivery_clips.get_voice_asset_sha256(clip_path), record["sha256"])

    def test_register_refuses_a_file_replaced_between_validation_and_binding(self):
        import audio_validation
        validate = audio_validation.validate_generated_audio
        def replace(path, context):
            validate(path, context)
            Path(path).write_bytes(b"changed")
        with delivery_book({"ALICE": alice()}, ["ALICE"]) as (root, manager), ExitStack() as stack:
            client, token = self.client(stack)
            config = Path(manager.voice_config_path)
            original = config.read_bytes()
            write_clip(root / WHISPER)
            with patch.object(audio_validation, "validate_generated_audio", replace):
                response = client.post("/api/voices/ALICE/delivery_clips/whisper", json={
                    "book_token": token, "ref_audio": WHISPER, "ref_text": "Soft."})
            self.assertEqual(422, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_clip_unreadable", response.json()["message_key"])
            self.assertEqual(original, config.read_bytes())

    def test_two_missing_assignments_clear_one_and_keep_the_live_line(self):
        from routers import editor
        with delivery_book({}, ["ALICE"] * 5) as (_, manager), ExitStack() as stack:
            config = Path(manager.voice_config_path)
            config.write_text(json.dumps(bind_clips({"ALICE": alice()})))
            client, token = self.client(stack)
            stack.enter_context(patch_family(get_editor_family(), "project_manager", manager))
            stack.enter_context(patch_family(get_editor_family(), "SCRIPT_PATH", manager.script_path))
            app = FastAPI()
            app.include_router(editor.router)
            review = stack.enter_context(TestClient(app))
            book = review.get("/api/chunks/status").json()["book_token"]
            url = "/api/voices/ALICE/delivery_lines"
            result = client.post(url, json={"book_token": token,
                "lines": [line(1, uid="u1"), line(3, "shout", uid="u3")]})
            self.assertEqual(200, result.status_code, result.text)
            for index in (3, 1):
                result = review.delete(f"/api/chunks/{index}", params={
                    "expected_book_token": book, "expected_uid": f"u{index}"})
                self.assertEqual(200, result.status_code, result.text)
            live = line(1, "shout", uid="u2")
            result = client.post(url, json={"book_token": token, "lines": [live]})
            self.assertEqual(200, result.status_code, result.text)
            data = review.get("/api/chunks/quality", params={"expected_book_token": book}).json()
            self.assertEqual({"ALICE": 2}, data["delivery_clip_orphans"])
            self.assertEqual(["u1", "u3"], sorted(p["from_uid"] for p in data.get("delivery_clip_missing", [])))
            clear = {"book_token": data["delivery_book_token"], "lines": [line(1, None, "u1")],
                     "expected_chunks_revision": data["delivery_chunks_revision"]}
            result = client.post(url, json=clear)
            self.assertEqual(200, result.status_code, result.text)
            self.assertCountEqual([live, line(3, "shout", uid="u3")],
                                  json.loads(config.read_text())["ALICE"]["delivery_lines"])

    def test_review_can_clear_a_deleted_assignment_but_not_an_undone_deletion(self):
        from routers import editor
        with delivery_book({}, ["ALICE"] * 3) as (root, manager), ExitStack() as stack:
            config = Path(manager.voice_config_path)
            config.write_text(json.dumps(bind_clips({"ALICE": alice()})))
            client, token = self.client(stack)
            stack.enter_context(patch_family(get_editor_family(), "project_manager", manager))
            stack.enter_context(patch_family(get_editor_family(), "SCRIPT_PATH", manager.script_path))
            app = FastAPI()
            app.include_router(editor.router)
            review = stack.enter_context(TestClient(app))
            book = review.get("/api/chunks/status").json()["book_token"]
            url = "/api/voices/ALICE/delivery_lines"
            def save(*items):
                result = client.post(url, json={"book_token": token, "lines": items})
                self.assertEqual(200, result.status_code, result.text)
            def quality():
                response = review.get("/api/chunks/quality", params={"expected_book_token": book})
                self.assertEqual(200, response.status_code, response.text)
                return response.json()
            save(line(1, uid="u1"))
            deleted = review.delete("/api/chunks/1", params={"expected_book_token": book, "expected_uid": "u1"})
            self.assertEqual(200, deleted.status_code, deleted.text)
            data = quality()
            self.assertEqual({"ALICE": 1}, data["delivery_clip_orphans"])
            self.assertEqual([{"speaker": "ALICE", **line(1, uid="u1")}], data.get("delivery_clip_missing"))
            self.assertEqual(token, data["delivery_book_token"])
            clear = {"book_token": data["delivery_book_token"], "lines": [line(1, None, "u1")],
                     "expected_chunks_revision": data["delivery_chunks_revision"]}
            undo = deleted.json()
            result = review.post("/api/chunks/restore", json={"at_index": 1, "chunk": undo["deleted"],
                                                              "undo_token": undo["undo_token"]})
            self.assertEqual(200, result.status_code, result.text)
            original = config.read_bytes()
            self.assertEqual(409, client.post(url, json=clear).status_code)
            self.assertEqual(original, config.read_bytes())
            deleted = review.delete("/api/chunks/1", params={"expected_book_token": book, "expected_uid": "u1"})
            self.assertEqual(200, deleted.status_code, deleted.text)
            save(line(1, "shout", "u2"))
            clear["expected_chunks_revision"] = quality()["delivery_chunks_revision"]
            response = client.post(url, json=clear)
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([line(1, "shout", "u2")], json.loads(config.read_text())["ALICE"]["delivery_lines"])
            self.assertEqual([], quality()["delivery_clip_missing"])

    def test_clear_by_uid_removes_only_the_named_orphan_and_frees_capacity(self):
        points = [line(1, uid="u1"), line(1, uid="gone")]
        points.extend(line(i, uid=f"x{i}") for i in range(2, MAX_DELIVERY_LINES))
        with delivery_book({"ALICE": alice(delivery_lines=points)}, ["ALICE"] * 3) as (root, manager), ExitStack() as stack:
            client, token = self.client(stack)
            config = Path(manager.voice_config_path)
            original = config.read_bytes()
            def save(*items):
                return client.post("/api/voices/ALICE/delivery_lines", json={"book_token": token, "lines": items})
            for uid in (" u1 ", "x" * 129):
                response = save(line(1, None, uid))
                self.assertEqual(400, response.status_code)
                self.assertEqual("error.voice.timeline_invalid_uid", response.json()["message_key"])
                self.assertEqual(original, config.read_bytes())
            for item in (line(1, None, "unknown"), line(1, "shout", "gone")):
                self.assertEqual(409, save(item).status_code)
                self.assertEqual(original, config.read_bytes())
            response = save(line(1, None, "gone"), line(0, "shout", "u0"))
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([points[0], *points[2:], line(0, "shout", "u0")],
                             json.loads(config.read_text())["ALICE"]["delivery_lines"])
            response = save(line(MAX_DELIVERY_LINES - 1, None, f"x{MAX_DELIVERY_LINES - 1}"))
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual({"ALICE": MAX_DELIVERY_LINES - 3},
                             get_orphaned_delivery_lines(json.loads(config.read_text()), manager.load_chunks()))

    def test_orphan_clear_refuses_ambiguous_uids_and_keeps_legacy_index_assignments(self):
        with delivery_book({}, ["ALICE"] * 2) as (root, manager), ExitStack() as stack:
            client, token = self.client(stack)
            config = Path(manager.voice_config_path)
            for uid in ("duplicate", None):
                rows = [{"id": i, "uid": uid, "speaker": "ALICE", "text": "Test."} for i in range(2)]
                if uid:
                    rows.append({"id": 2, "uid": "unique", "speaker": "ALICE", "text": "More."})
                Path(manager.chunks_path).write_text(json.dumps(rows))
                config.write_text(json.dumps({"ALICE": alice(delivery_lines=[line(0, uid="duplicate")])}))
                original = config.read_bytes()
                response = client.post("/api/voices/ALICE/delivery_lines", json={
                    "book_token": token, "lines": [line(0, None, "duplicate")]})
                self.assertEqual(409, response.status_code, response.text)
                self.assertEqual(original, config.read_bytes())

    def test_register_clip_route_binds_the_current_reference(self):
        with delivery_book({}, ["ALICE", "BOB"]) as (root, manager), ExitStack() as stack:
            config = Path(manager.voice_config_path)
            write_clip(root / WHISPER)
            write_clip(root / TEEN_WHISPER)
            teen = {"type": "clone", "ref_audio": TEEN, "ref_text": "A younger synthetic sample."}
            config.write_text(json.dumps({"ALICE": {k: v for k, v in alice(versions={"teen": teen}).items()
                                                    if k != "delivery_clips"},
                                          "BOB": {"type": "custom", "voice": "Ryan"}}))
            client, token = self.client(stack)
            response = client.post("/api/voices/ALICE/delivery_clips/whisper", json={
                "book_token": token, "ref_audio": WHISPER, "ref_text": "A soft synthetic sample."})
            self.assertEqual(200, response.status_code, response.text)
            record = json.loads(config.read_text())["ALICE"]["delivery_clips"]["whisper"]
            self.assertEqual({"ref_audio": WHISPER, "ref_text": "A soft synthetic sample.",
                              "sha256": delivery_clips.get_voice_asset_sha256(WHISPER), "for_ref_audio": NEUTRAL,
                              "for_ref_sha256": delivery_clips.get_voice_asset_sha256(NEUTRAL),
                              "source": "register"}, record)
            response = client.post("/api/voices/ALICE/delivery_clips/whisper", json={
                "book_token": token, "version_id": "teen", "ref_audio": TEEN_WHISPER, "ref_text": "Soft."})
            self.assertEqual(200, response.status_code, response.text)
            saved = json.loads(config.read_text())["ALICE"]
            self.assertEqual(TEEN, saved["versions"]["teen"]["delivery_clips"]["whisper"]["for_ref_audio"])
            self.assertEqual(NEUTRAL, saved["delivery_clips"]["whisper"]["for_ref_audio"])
            original = config.read_bytes()
            path_key = "error.voice.delivery_clip_path"
            for speaker, clip_name, body, status, key in (
                    ("ALICE", "sigh", {"ref_audio": WHISPER}, 422, None),
                    ("ALICE", "whisper", {"ref_audio": "../alice__whisper.wav"}, 422, path_key),
                    ("ALICE", "whisper", {"ref_audio": "designed_voices/.."}, 422, path_key),
                    ("ALICE", "whisper", {"ref_audio": "designed_voices/sub/x.wav"}, 422, path_key),
                    ("ALICE", "whisper", {"ref_audio": "lora_models/alice.wav"}, 422, path_key),
                    ("ALICE", "whisper", {"ref_audio": "designed_voices/absent.wav"}, 422,
                     "error.voice.delivery_clip_missing"),
                    ("ALICE", "whisper", {"ref_audio": WHISPER, "version_id": "missing"}, 404,
                     "error.voice.version_not_found"),
                    ("BOB", "whisper", {"ref_audio": WHISPER}, 422, "error.voice.delivery_clip_not_clone")):
                with self.subTest(speaker=speaker, body=body):
                    response = client.post(f"/api/voices/{speaker}/delivery_clips/{clip_name}", json={
                        "book_token": token, "ref_text": "Soft.", **body})
                    self.assertEqual(status, response.status_code, response.text)
                    self.assertEqual(key, response.json().get("message_key"))
            real_digest = delivery_clips.get_voice_asset_sha256
            for unreadable, key in ((NEUTRAL, "error.voice.delivery_clip_reference_unreadable"),
                                    (WHISPER, "error.voice.delivery_clip_unreadable")):
                def digest(path, unreadable=unreadable):
                    if path == unreadable:
                        raise OSError("synthetic read failure")
                    return real_digest(path)
                with self.subTest(unreadable=unreadable), \
                        patch.object(delivery_clips, "get_voice_asset_sha256", side_effect=digest):
                    response = client.post("/api/voices/ALICE/delivery_clips/whisper", json={
                        "book_token": token, "ref_text": "Soft.", "ref_audio": WHISPER})
                    self.assertEqual(422, response.status_code, response.text)
                    self.assertEqual(key, response.json()["message_key"])
            self.assertEqual(original, config.read_bytes())

    def test_bulk_save_neither_drops_nor_accepts_client_delivery_keys(self):
        # Plan test 14.
        with delivery_book({}, ["ALICE"] * 2) as (root, manager), ExitStack() as stack:
            config = Path(manager.voice_config_path)
            stored = alice(delivery_lines=[line(1, uid="u1")])
            config.write_text(json.dumps({"ALICE": stored}))
            client, _token = self.client(stack)
            from routers import voices as voice_routes
            from tests.refactor_patch_helpers import patch_family
            from tests.voice_route_family import VOICE_ROUTE_MODULES
            snapshot = voice_routes._ensure_voice_snapshot()
            response = client.post("/api/voice_config/save", json={
                "revision": snapshot["revision"], "book_token": snapshot["book_token"],
                "voices": {"ALICE": {"type": "clone", "ref_audio": NEUTRAL, "ref_text": "A plain synthetic sample.",
                                     "seed": "41", "delivery_lines": [line(0)],
                                     "delivery_clips": {"whisper": clip("designed_voices/forged.wav")}}}})
            self.assertEqual(200, response.status_code, response.text)
            saved = json.loads(config.read_text())["ALICE"]
            self.assertEqual(stored["delivery_lines"], saved["delivery_lines"])
            self.assertEqual(stored["delivery_clips"], saved["delivery_clips"])

    def test_reserved_delivery_version_ids_are_refused(self):
        # Plan test 15.
        with delivery_book({}, ["ALICE"] * 2) as (root, manager), ExitStack() as stack:
            config = Path(manager.voice_config_path)
            config.write_text(json.dumps({"ALICE": alice(delivery_lines=[line(1, uid="u1")])}))
            client, token = self.client(stack)
            original = config.read_bytes()
            response = client.post("/api/voices/ALICE/versions", json={
                "book_token": token, "version_id": "delivery:whisper:", "config": {"type": "clone"}})
            self.assertEqual(422, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_version_reserved", response.json()["message_key"])
            from routers import voices as voice_routes
            from tests.refactor_patch_helpers import patch_family
            from tests.voice_route_family import VOICE_ROUTE_MODULES
            snapshot = voice_routes._ensure_voice_snapshot()
            response = client.post("/api/voice_config/save", json={
                "revision": snapshot["revision"], "book_token": snapshot["book_token"],
                "voices": {"ALICE": {"versions": {"delivery:shout:": {"type": "clone"}}}}})
            self.assertEqual(422, response.status_code, response.text)
            self.assertEqual("error.voice.delivery_version_reserved", response.json()["message_key"])
            self.assertEqual(original, config.read_bytes())
            response = client.post("/api/voices/ALICE/versions", json={
                "book_token": token, "version_id": "adult"})
            self.assertEqual(200, response.status_code, response.text)
            self.assertNotIn("delivery_lines", json.loads(config.read_text())["ALICE"]["versions"]["adult"])


class TakeAndPortabilityTests(unittest.TestCase):
    def test_take_digests_follow_assignments(self):
        # Plan test 12: an untagged line's v3 take survives another line being
        # tagged; a tagged line's take stops matching once the tag is cleared.
        book = rows(5)
        manager = ProjectManager.__new__(ProjectManager)
        def digest(voices, index):
            resolved = resolve_timeline_anchors(voices, book)
            selected = manager.get_chunk_render_voice_config(resolved, "ALICE", book[index], index,
                                                             batch_seed=41, finalize=True)
            return get_receipt_voice_digest(3, selected["ALICE"], 41)
        plain = {"ALICE": alice()}
        tagged = {"ALICE": alice(delivery_lines=[line(3, uid="u3")])}
        self.assertEqual(digest(plain, 1), digest(tagged, 1))
        self.assertNotEqual(digest(tagged, 3), digest(plain, 3))

    def test_portability_cast_mapping_and_scope_rebase(self):
        # Plan test 13.
        from core import get_portable_voice_config
        from project_scope_voices import get_scope_voice_plan
        from routers.voice_library import _apply_cast_mapping
        entry = alice(delivery_lines=[line(1, uid="u1")])
        portable = get_portable_voice_config(entry)
        self.assertNotIn("delivery_lines", portable)
        self.assertEqual(entry["delivery_clips"], portable["delivery_clips"])
        library = {"shared": {}, "casts": {"Cast": {"members": {
            "Lead": {"config": {**alice(), "delivery_lines": [line(4)]}}}}}}
        current = {"ALICE": entry}
        applied, names = _apply_cast_mapping(library, "Cast", {"ALICE": "Lead"}, current)
        self.assertEqual(["ALICE"], names)
        self.assertEqual(entry["delivery_lines"], applied["ALICE"]["delivery_lines"])
        self.assertNotIn("delivery_lines", _apply_cast_mapping(library, "Cast", {"ALICE": "Lead"},
                                                               {"ALICE": alice()})[0]["ALICE"])
        self.assertEqual([line(1, uid="u1")], current["ALICE"]["delivery_lines"])
        from fastapi import HTTPException
        forged = copy.deepcopy(library)
        forged["casts"]["Cast"]["members"]["Lead"]["config"]["versions"] = {
            "delivery:whisper:": {"type": "clone", "ref_audio": "designed_voices/other.wav"}}
        with self.assertRaises(HTTPException) as refused:
            _apply_cast_mapping(forged, "Cast", {"ALICE": "Lead"}, current)
        self.assertEqual(422, refused.exception.status_code)
        self.assertIn("reserved for delivery clips", refused.exception.detail)
        self.assertEqual("error.voice.delivery_version_reserved", refused.exception.message_key)
        self.assertEqual(entry, current["ALICE"])
        book = rows(6)
        voices = {"ALICE": alice(delivery_lines=[line(1, uid="u1"), line(4, uid="u4"), line(2, uid="u2")])}
        plan = get_scope_voice_plan(voices, book, 2)
        self.assertEqual([line(2, uid="u4"), line(0, uid="u2")], plan["voices"]["ALICE"]["delivery_lines"])
        orphaned = {"ALICE": alice(delivery_lines=[line(3, uid="gone"), line(4, uid="u4")])}
        self.assertEqual([line(2, uid="u4")],
                         get_scope_voice_plan(orphaned, book, 2)["voices"]["ALICE"]["delivery_lines"])
        self.assertEqual(WHISPER, plan["retained"][0]["effective_voices"]["ALICE"]["ref_audio"])
        self.assertEqual(NEUTRAL, plan["retained"][1]["effective_voices"]["ALICE"]["ref_audio"])


class EditorViewTests(unittest.TestCase):
    def test_editor_views_report_used_clip_problem_and_suggestion(self):
        from routers import editor
        with delivery_book({}, ["ALICE"] * 4) as (root, manager):
            book = manager.load_chunks()
            book[3]["instruct"] = "Shouting across the hall."
            manager.save_chunks(book)
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(1, uid="u1"), line(2, "shout", uid="u2")])})
            (root / SHOUT).unlink()
            Path(manager.voice_config_path).write_text(json.dumps(voices))
            app = FastAPI(); app.include_router(editor.router)
            with patch_family(get_editor_family(), "project_manager", manager), \
                    patch_family(get_editor_family(), "SCRIPT_PATH", str(root / "annotated_script.json")), TestClient(app) as client:
                for url in ("/api/chunks", "/api/chunks/status"):
                    response = client.get(url)
                    self.assertEqual(200, response.status_code, response.text)
                    views = response.json() if url == "/api/chunks" else response.json()["chunks"]
                    fields = [{key: row[key] for key in delivery_clips.DELIVERY_VIEW_FIELDS if key in row}
                              for row in views]
                    self.assertEqual([{}, {"delivery_clip": "whisper"},
                                      {"delivery_clip_problem": {"speaker": "ALICE", "clip": "shout",
                                                                 "reason": "file_missing"}},
                                      {"delivery_clip_suggestion": "shout"}], fields)

    def test_editor_views_are_unchanged_without_delivery_data(self):
        from routers import editor
        with delivery_book({}, ["ALICE"] * 3) as (root, manager):
            book = manager.load_chunks()
            book[1]["instruct"] = "Whispering."
            book[2]["delivery_clip"] = "shout"  # a stored key is never shown as the clip used
            manager.save_chunks(book)
            plain = {"ALICE": {k: v for k, v in alice().items() if k != "delivery_clips"}}
            Path(manager.voice_config_path).write_text(json.dumps(plain))
            app = FastAPI(); app.include_router(editor.router)
            with patch_family(get_editor_family(), "project_manager", manager), \
                    patch_family(get_editor_family(), "SCRIPT_PATH", str(root / "annotated_script.json")), TestClient(app) as client:
                views = client.get("/api/chunks").json()
            self.assertEqual([], [key for row in views for key in delivery_clips.DELIVERY_VIEW_FIELDS if key in row])
            self.assertEqual({}, get_delivery_clip_views(plain, book))


@contextmanager
def counted_reads():
    """Count each file's digest reads; the real read still runs."""
    reads, real = [], delivery_clips.get_voice_asset_sha256

    def read(value):
        reads.append(value)
        return real(value)
    with patch.object(delivery_clips, "get_voice_asset_sha256", side_effect=read):
        yield reads


class ViewDigestCacheTests(unittest.TestCase):
    # #2703 item 6: the 2 s editor poll reuses digests; generation never does.
    def setUp(self):
        delivery_clips._view_digests.clear()
        self.addCleanup(delivery_clips._view_digests.clear)

    @skip_unless_symlink
    def test_cached_target_does_not_make_a_linked_clip_usable(self):
        with delivery_book({}, ["ALICE"]) as (root, manager):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(0)])})
            book = manager.load_chunks()
            self.assertEqual({0: {"delivery_clip": "whisper"}}, get_delivery_clip_views(voices, book))
            linked = "designed_voices/linked.wav"
            (root / linked).symlink_to(root / WHISPER)
            voices["ALICE"]["delivery_clips"]["whisper"]["ref_audio"] = linked
            problem = {"speaker": "ALICE", "clip": "whisper", "reason": "file_missing"}
            with counted_reads() as reads:
                self.assertEqual({0: {"delivery_clip_problem": problem}}, get_delivery_clip_views(voices, book))
                self.assertEqual([], reads)
            self.assertEqual({0: [problem]}, get_delivery_clip_problems(voices, book))

    def test_cached_clip_must_still_fit_the_size_limit(self):
        for suffix in ("wav", "BIN", "safetensors", "json"):
            with self.subTest(suffix=suffix), delivery_book({}, ["ALICE"]) as (root, manager):
                name = "designed_voices/sample." + suffix
                write_clip(root / name)
                voice = alice(delivery_lines=[line(0)])
                voice["delivery_clips"]["whisper"]["ref_audio"] = name
                voices = bind_clips({"ALICE": voice})
                book = manager.load_chunks()
                size = (root / name).stat().st_size
                self.assertEqual({0: {"delivery_clip": "whisper"}}, get_delivery_clip_views(voices, book))
                limit = "MAX_ADAPTER_JSON_BYTES" if suffix == "json" else "MAX_VOICE_ASSET_BYTES"
                with patch("voice_manifest." + limit, size - 1):
                    problem = {"speaker": "ALICE", "clip": "whisper", "reason": "file_missing"}
                    self.assertEqual({0: {"delivery_clip_problem": problem}}, get_delivery_clip_views(voices, book))
                    problems = get_delivery_clip_problems(voices, book)
                    self.assertEqual({0: [problem]}, problems)
                    self.assertIn("the clip file is missing or unreadable", get_delivery_clip_refused_lines(problems))
                with patch("voice_manifest." + limit, size), counted_reads() as reads:
                    self.assertEqual({0: {"delivery_clip": "whisper"}}, get_delivery_clip_views(voices, book))
                    self.assertEqual([], reads)

    def test_same_size_rewrite_with_restored_mtime_invalidates_the_view(self):
        with delivery_book({}, ["ALICE"]) as (root, manager):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(0)])})
            book = manager.load_chunks()
            path = root / WHISPER
            before = path.stat()
            self.assertEqual("whisper", get_delivery_clip_views(voices, book)[0]["delivery_clip"])
            path.write_bytes(b"changed")
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            after = path.stat()
            self.assertEqual((before.st_size, before.st_ino, before.st_mtime_ns),
                             (after.st_size, after.st_ino, after.st_mtime_ns))
            # Windows reports creation time. Model a ctime tick there and on coarse clocks.
            ctime = after.st_ctime_ns if after.st_ctime_ns != before.st_ctime_ns else before.st_ctime_ns + 1
            with self._stat_override(path, st_ctime_ns=ctime):
                self.assertEqual("clip_changed", get_delivery_clip_views(voices, book)[0]
                                 .get("delivery_clip_problem", {}).get("reason"))

    @staticmethod
    def _stat_override(path, **changes):
        real = os.stat
        def stat(value, *args, **kwargs):
            result = real(value, *args, **kwargs)
            if value == str(path):
                fields = {key: getattr(result, key) for key in dir(result) if key.startswith("st_")}
                return SimpleNamespace(**{**fields, **changes})
            return result
        return patch.object(os, "stat", stat)

    def test_mtime_alone_invalidates_the_view(self):
        with delivery_book({}, ["ALICE"]) as (root, manager):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(0)])})
            book = manager.load_chunks()
            get_delivery_clip_views(voices, book)
            path = root / WHISPER
            with self._stat_override(path, st_mtime_ns=path.stat().st_mtime_ns + 1), counted_reads() as reads:
                self.assertEqual("whisper", get_delivery_clip_views(voices, book)[0]["delivery_clip"])
                self.assertEqual([WHISPER], reads)

    def test_rewrite_during_read_cannot_cache_old_bytes_under_the_new_key(self):
        with delivery_book({}, ["ALICE"]) as (root, manager):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(0)])})
            book = manager.load_chunks()
            read = delivery_clips.get_voice_asset_sha256
            def rewrite(value):
                digest = read(value)
                if value == WHISPER:
                    (root / WHISPER).write_bytes(b"changed during read")
                return digest
            with patch.object(delivery_clips, "get_voice_asset_sha256", rewrite):
                self.assertEqual("whisper", get_delivery_clip_views(voices, book)[0]["delivery_clip"])
            self.assertEqual("clip_changed", get_delivery_clip_views(voices, book)[0]
                             .get("delivery_clip_problem", {}).get("reason"))

    def test_cache_hit_protects_the_least_recently_inserted_file_from_eviction(self):
        with delivery_book({}, ["ALICE"]), patch.object(delivery_clips, "VIEW_DIGEST_CACHE_SIZE", 2), \
                counted_reads() as reads:
            for name in (WHISPER, NEUTRAL, WHISPER, SHOUT, WHISPER, NEUTRAL):
                delivery_clips._get_view_sha256(name)
            self.assertEqual([WHISPER, NEUTRAL, SHOUT, NEUTRAL], reads)

    def test_two_view_calls_read_each_file_once(self):
        with delivery_book({}, ["ALICE"] * 3) as (root, manager):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(1, uid="u1")])})
            book = manager.load_chunks()
            with counted_reads() as reads:
                for _ in range(2):
                    self.assertEqual({1: {"delivery_clip": "whisper"}}, get_delivery_clip_views(voices, book))
            self.assertEqual(sorted([WHISPER, NEUTRAL]), sorted(reads))

    def test_a_changed_file_is_read_again_by_the_view(self):
        with delivery_book({}, ["ALICE"] * 3) as (root, manager):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(1, uid="u1")])})
            book = manager.load_chunks()
            get_delivery_clip_views(voices, book)
            stat = os.stat(root / WHISPER)
            with counted_reads() as reads:
                os.utime(root / WHISPER, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                self.assertEqual({1: {"delivery_clip": "whisper"}}, get_delivery_clip_views(voices, book))
                self.assertEqual([WHISPER], reads)
                (root / WHISPER).write_bytes(b"a different synthetic whisper")
                self.assertEqual({1: {"delivery_clip_problem": {"speaker": "ALICE", "clip": "whisper",
                                                                "reason": "clip_changed"}}},
                                 get_delivery_clip_views(voices, book))
                self.assertEqual([WHISPER, WHISPER], reads)

    def test_generation_checks_read_every_file_on_every_call(self):
        # Phase 1 mutant X1 (a memo shared across checks) must stay killed.
        with delivery_book({}, ["ALICE"] * 3) as (root, manager):
            voices = bind_clips({"ALICE": alice(delivery_lines=[line(1, uid="u1")])})
            book = manager.load_chunks()
            get_delivery_clip_views(voices, book)  # a warm view cache changes nothing here
            with counted_reads() as reads:
                for _ in range(2):
                    self.assertEqual({}, get_delivery_clip_problems(voices, book))
            self.assertEqual(sorted([WHISPER, NEUTRAL] * 2), sorted(reads))

    def test_only_files_in_a_clip_folder_are_cached_and_the_cache_is_bounded(self):
        other = "voices/alice.wav"
        with delivery_book({}, ["ALICE"] * 3) as (root, manager):
            (root / "voices").mkdir()
            (root / other).write_bytes(b"neutral elsewhere")
            moved = alice(ref_audio=other, delivery_lines=[line(1, uid="u1")])
            moved["delivery_clips"]["whisper"]["for_ref_audio"] = other
            voices = bind_clips({"ALICE": moved})
            book = manager.load_chunks()
            with counted_reads() as reads:
                for _ in range(2):
                    self.assertEqual({1: {"delivery_clip": "whisper"}}, get_delivery_clip_views(voices, book))
            self.assertEqual(sorted([WHISPER, other, other]), sorted(reads))
            with patch.object(delivery_clips, "VIEW_DIGEST_CACHE_SIZE", 1), \
                    patch.dict(delivery_clips._view_digests, clear=True):
                voices = bind_clips({"ALICE": alice(delivery_lines=[line(1, uid="u1"), line(2, "shout", uid="u2")])})
                get_delivery_clip_views(voices, book)
                self.assertEqual(1, len(delivery_clips._view_digests))


class PollSnapshotTests(unittest.TestCase):
    def test_delivery_view_fields_change_rows_not_the_book_content(self):
        from editor_poll_snapshot import EditorPollSnapshots
        snapshots = EditorPollSnapshots()
        book = rows(2)
        first = snapshots.ensure_snapshot(book, {"book": 1})
        for field, value in (("delivery_clip", "whisper"), ("delivery_clip_suggestion", "shout"),
                             ("delivery_clip_problem", {"reason": "file_missing"})):
            with self.subTest(field=field):
                changed = [book[0], {**book[1], field: value}]
                delta = snapshots.ensure_snapshot(changed, {"book": 1}, first["revision"])
                self.assertFalse(delta["full"])
                self.assertEqual([1], delta["changed_ids"])


class ScopeRebaseTests(unittest.TestCase):
    def test_malformed_delivery_lines_refuse_a_scope_change(self):
        from project_scope_voices import get_scope_voice_plan
        for lines in MALFORMED_LINES:
            with self.subTest(lines=lines), self.assertRaisesRegex(ValueError, "needs inspection"):
                get_scope_voice_plan({"ALICE": alice(delivery_lines=lines)}, rows(4), 1)


class ClipRecordTests(unittest.TestCase):
    def test_record_requires_a_clone_voice_and_a_flat_clip_path(self):
        with delivery_book({}, ["ALICE"]) as (root, manager):
            voice = alice()
            write_clip(root / WHISPER)
            record = get_delivery_clip_record(voice, WHISPER, "Soft.")
            self.assertEqual(NEUTRAL, record["for_ref_audio"])
            for name in ("designed_voices/sub/x.wav", "lora_models/x.wav"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(b"clip")
            for bad_voice, path in (({"type": "custom"}, WHISPER), ({"type": "clone"}, WHISPER),
                                    ({"type": "custom", "voice": "Ryan", "ref_audio": NEUTRAL}, WHISPER),
                                    ({"type": "design", "ref_audio": NEUTRAL, "ref_text": "Plain."}, WHISPER),
                                    (voice, "designed_voices"), (voice, "designed_voices/.."),
                                    (voice, "designed_voices/sub/x.wav"), (voice, "lora_models/x.wav")):
                with self.subTest(voice=bad_voice.get("type"), path=path), \
                        self.assertRaises(DeliveryClipRecordError) as refused:
                    get_delivery_clip_record(bad_voice, path, "Soft.")
                self.assertEqual("not_clone" if bad_voice is not voice else "path", refused.exception.reason)
            (root / "clone_voices" / "folder.wav").mkdir(parents=True)
            for path in ("clone_voices/missing.wav", "clone_voices/folder.wav"):
                with self.subTest(path=path), self.assertRaises(DeliveryClipRecordError) as refused:
                    get_delivery_clip_record(voice, path, "Soft.")
                self.assertEqual("file_missing", refused.exception.reason)

    def test_record_refuses_a_symbolic_link(self):
        # F4: a link inside the data root is refused, and one leading out of it
        # never resolves.
        with delivery_book({}, ["ALICE"]) as (root, manager), tempfile.TemporaryDirectory() as outside:
            (Path(outside) / "x.wav").write_bytes(b"outside")
            links = {"designed_voices/inside.wav": root / WHISPER,
                     "designed_voices/outside.wav": Path(outside) / "x.wav"}
            for name, target in links.items():
                create_test_symlink_or_skip(root / name, target)
            self.assertTrue((root / "designed_voices/outside.wav").is_file())
            reasons = {"designed_voices/inside.wav": "symlink", "designed_voices/outside.wav": "path"}
            for name, reason in reasons.items():
                with self.subTest(name=name), self.assertRaises(DeliveryClipRecordError) as refused:
                    get_delivery_clip_record(alice(), name, "Soft.")
                self.assertEqual(reason, refused.exception.reason)
            config = Path(manager.voice_config_path)
            config.write_text(json.dumps({"ALICE": {k: v for k, v in alice().items() if k != "delivery_clips"}}))
            original = config.read_bytes()
            with ExitStack() as stack:
                client, token = voice_client(stack)
                for name in links:
                    with self.subTest(route=name):
                        response = client.post("/api/voices/ALICE/delivery_clips/whisper", json={
                            "book_token": token, "ref_audio": name, "ref_text": "Soft."})
                        self.assertEqual(422, response.status_code, response.text)
                        self.assertEqual(f"error.voice.delivery_clip_{reasons[name]}", response.json()["message_key"])
            self.assertEqual(original, config.read_bytes())


if __name__ == "__main__":
    unittest.main()
