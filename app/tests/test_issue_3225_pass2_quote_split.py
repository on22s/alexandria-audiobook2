"""A closing tag still proves the speaker when Pass 2 divides a quote (#3225).

Step 1 can save one quote as two rows (`Look` and `under the stone,`). Pass 2
then puts the rows in different requests. What this verifies, with synthetic
text only:
- a real run, both kinds of subdivision and the manual recovery route refuse a
  speaker that the closing tag contradicts;
- the tag counts only when the script rows just before the suffix supply the
  rest of the quote. Another row with the same words, a narrator row and a
  missing row prove nothing.
"""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

import three_pass_generate as tp
from generate_script import LLMGenParams
from pass_quality import (
    get_aligned_preceding_entries,
    get_attribution_tag_evidence,
    get_attribution_tag_proofs,
    get_preceding_entries,
    split_outer_quote_regions,
    validate_attribution,
)
from ruijerd_script_recovery_admission import get_pass2_recovery_preceding_entries
from tests import hypothesis_profile, test_script_recovery as recovery
from tests.refactor_patch_helpers import patch_family
from tests.test_three_pass_generate import _load_orchestration_fixture_cast
from tests.three_pass_family import THREE_PASS_FAMILY

CAST = {"MARA", "TOM"}
SOURCE = "Dusk fell. “Look under the stone,” Mara whispered."


def spoken(text):
    return {"type": "SPOKEN", "text": text}


def narrator(text):
    return {"type": "NARRATOR", "text": text}


ROWS = [narrator("Dusk fell."), spoken("Look"), spoken("under the stone,"), narrator("Mara whispered.")]
# The suffix follows `look`, not the separate quote that repeats its prefix.
REPEATED_SOURCE = "“Hey, look” “Hey, look under the stone,” Mara whispered."
REPEATED_ROWS = [spoken("Hey, look"), spoken("Hey,"), spoken("look"), spoken("under the stone,"),
                 narrator("Mara whispered.")]


class ScriptedModel:
    """Answers each request from its rows. A text's answers are used in order."""

    def __init__(self, rows, answers, too_long=lambda texts: False, cut_off=lambda texts: False):
        self.rows, self.too_long, self.cut_off = rows, too_long, cut_off
        self.answers = {text: list(names) for text, names in answers.items()}
        self.requests, self.switched = [], False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        prompt = kwargs["messages"][-1]["content"]
        finish = "stop"
        if "SOURCE TEXT:" in prompt:
            reply = self.rows
        else:
            entries = json.loads(prompt[prompt.rindex("[{"):prompt.rindex("}]") + 2])
            if "type" not in entries[0]:
                reply = [{"n": entry["n"], "instruct": "Calm, even delivery."} for entry in entries]
            else:
                texts = [entry["text"] for entry in entries]
                self.requests.append(texts)
                if self.too_long(texts):
                    error = RuntimeError("context window exceeded")
                    error.status_code = 400
                    raise error
                if self.cut_off(texts):  # no answer is used up, so the halves get the wrong one first
                    finish, self.switched, reply = "length", True, []
                else:
                    reply = [{"n": entry["n"], "speaker": self.get_answer(entry)} for entry in entries]
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(reply)), finish_reason=finish)])

    def get_answer(self, entry):
        if entry["type"] == "NARRATOR":
            return "NARRATOR"
        names = self.answers[entry["text"]]
        return names.pop(0) if len(names) > 1 else names[0]


class DividedQuoteRunTests(unittest.TestCase):
    params = LLMGenParams(max_tokens=800, temperature=0.1, segmentation="llm", structured_output="off")
    answers = {"Look": ["MARA"], "under the stone,": ["TOM", "MARA"]}

    def test_three_rows_across_windows_and_runtime_halves(self):
        source = "“Hey, look under the stone,” Mara whispered."
        rows = [spoken("Hey,"), spoken("look"), *ROWS[2:]]
        for size in (2, 25):
            with self.subTest(size=size):
                client = ScriptedModel(rows, {**self.answers, "Hey,": ["MARA"], "look": ["MARA"]},
                                       cut_off=lambda texts: len(texts) > 2)
                with contextlib.redirect_stdout(io.StringIO()), patch("time.sleep"):
                    result = tp.run_three_pass(
                        client, "m", source, self.params, chunk_size=6000, attribute_batch_size=size,
                        cast=_load_orchestration_fixture_cast(("MARA", "TOM")))
                self.assertEqual(2, client.requests.count(["under the stone,", "Mara whispered."]))
                self.assertEqual(["MARA", "MARA", "MARA", "NARRATOR"], [row["speaker"] for row in result])

    def run_book(self, batch_size, **model):
        client = ScriptedModel(ROWS, self.answers, **model)
        with contextlib.redirect_stdout(io.StringIO()) as log, patch("time.sleep"):
            rows = tp.run_three_pass(
                client, "m", SOURCE, self.params, chunk_size=6000, attribute_batch_size=batch_size,
                cast=_load_orchestration_fixture_cast(("MARA", "TOM")))
        self.assertEqual([row["text"] for row in ROWS], [row["text"] for row in rows])
        return [row["speaker"] for row in rows], client.requests, log.getvalue()

    def test_quote_divided_between_windows_refuses_the_wrong_speaker(self):
        speakers, requests, _ = self.run_book(2)
        suffix = ["under the stone,", "Mara whispered."]
        self.assertEqual([["Dusk fell.", "Look"], suffix, suffix], requests)
        self.assertEqual(["NARRATOR", "MARA", "MARA", "NARRATOR"], speakers)

    def test_quote_divided_after_a_failed_request_refuses_the_wrong_speaker(self):
        speakers, requests, log = self.run_book(25, too_long=lambda texts: len(texts) > 2)
        self.assertIn("subdividing 4 -> 2 + 2", log)
        self.assertEqual(2, requests.count(["under the stone,", "Mara whispered."]))
        self.assertEqual(["NARRATOR", "MARA", "MARA", "NARRATOR"], speakers)

    def test_quote_divided_by_the_request_budget_refuses_the_wrong_speaker(self):
        def fits(_system, _user, request_params, *_args, **_kwargs):
            reservation = getattr(request_params, "reasoning_reservation", None) or {}
            return reservation.get("entry_count", 1) <= 2
        with patch_family(THREE_PASS_FAMILY, "does_request_fit_context", side_effect=fits):
            speakers, requests, log = self.run_book(25)
        self.assertIn("exceeds budget; subdividing 4 entries", log)
        self.assertEqual(2, requests.count(["under the stone,", "Mara whispered."]))
        self.assertEqual(["NARRATOR", "MARA", "MARA", "NARRATOR"], speakers)


class DividedQuoteBatchTests(unittest.TestCase):
    def attribute(self, frozen, cut_off=lambda texts: False, source=SOURCE, **options):
        client = ScriptedModel(None, {**DividedQuoteRunTests.answers, "Hey, look": ["TOM"], "Go.": ["TOM"]},
                               cut_off=cut_off)
        with contextlib.redirect_stdout(io.StringIO()), patch("time.sleep"):
            rows = tp.attribute_batch(
                client, "m", frozen, DividedQuoteRunTests.params, ["MARA", "TOM"], source_text=source,
                cast=_load_orchestration_fixture_cast(("MARA", "TOM")), max_retries=1, **options)
        return [row["speaker"] for row in rows], client.requests

    def test_runtime_halves_keep_the_split(self):
        for exact_shift in (False, True):
            with self.subTest(repair_exact_shift=exact_shift):
                speakers, requests = self.attribute(
                    ROWS, cut_off=lambda texts: len(texts) > 2, repair_exact_shift=exact_shift)
                self.assertIn(["Dusk fell.", "Look"], requests)
                self.assertEqual(2, requests.count(["under the stone,", "Mara whispered."]))
                self.assertEqual(["NARRATOR", "MARA", "MARA", "NARRATOR"], speakers)

    def test_runtime_halves_keep_the_split_their_own_batch_started_in(self):
        source = SOURCE + " Rain came. “Go.” The door shut."
        frozen = [*ROWS[2:], narrator("Rain came."), spoken("Go.")]
        speakers, requests = self.attribute(
            frozen, cut_off=lambda texts: len(texts) > 2, source=source,
            preceding_entries=get_preceding_entries(ROWS + frozen[2:], range(2, 6)))
        self.assertIn(["Rain came.", "Go."], requests)
        self.assertEqual(2, requests.count(["under the stone,", "Mara whispered."]))
        self.assertEqual(["MARA", "NARRATOR", "NARRATOR", "TOM"], speakers)

    def test_repeated_words_from_another_quote_prove_nothing(self):
        for exact_shift in (False, True):
            with self.subTest(repair_exact_shift=exact_shift):
                indices = [0, 3, 4]
                speakers, requests = self.attribute(
                    [REPEATED_ROWS[index] for index in indices], source=REPEATED_SOURCE,
                    repair_exact_shift=exact_shift,
                    preceding_entries=get_preceding_entries(REPEATED_ROWS, indices))
                self.assertEqual(1, len(requests))
                self.assertEqual(["TOM", "TOM", "NARRATOR"], speakers)

    def test_generator_preceding_entries_work_across_halves_and_votes(self):
        speakers, requests = self.attribute(
            ROWS, cut_off=lambda texts: len(texts) > 2,
            preceding_entries=(row for row in get_preceding_entries(ROWS, range(len(ROWS)))))
        self.assertEqual(2, requests.count(["under the stone,", "Mara whispered."]))
        self.assertEqual(["NARRATOR", "MARA", "MARA", "NARRATOR"], speakers)

        client = ScriptedModel(None, {"under the stone,": ["TOM", "MARA", "MARA", "MARA"]})
        with contextlib.redirect_stdout(io.StringIO()), patch("time.sleep"):
            rows, confidences = tp.attribute_batch_voted(
                client, "m", ROWS[2:], DividedQuoteRunTests.params, ["MARA", "TOM"],
                votes=3, source_text=SOURCE,
                cast=_load_orchestration_fixture_cast(("MARA", "TOM")), max_retries=1,
                preceding_entries=(row for row in [ROWS[1], ROWS[2]]))
        self.assertEqual(["MARA", "NARRATOR"], [row["speaker"] for row in rows])
        self.assertEqual([1.0, 1.0], confidences)
        self.assertEqual(4, len(client.requests))

        with self.assertRaises(ValueError):
            self.attribute(ROWS[2:], source=None, preceding_entries=[ROWS[1]])
        with self.assertRaises(ValueError):
            tp.attribute_batch_voted(client, "m", ROWS[2:], DividedQuoteRunTests.params, ["MARA", "TOM"],
                                     votes=3, preceding_entries=iter([ROWS[1]]))
        self.assertEqual(4, len(client.requests))


class DividedQuoteEvidenceTests(unittest.TestCase):
    def get_evidence(self, previous):
        return get_attribution_tag_evidence(ROWS[2:], SOURCE, CAST, None, [previous, ROWS[2]])

    def test_only_the_rest_of_the_quote_proves_the_split(self):
        self.assertEqual({0: "MARA"}, self.get_evidence(spoken("Look")))
        for previous in (None, narrator("Look"), spoken("Loo"), spoken("look"), spoken("Look under"),
                         spoken("Dusk fell. “Look"), spoken(""), narrator("Dusk fell.")):
            with self.subTest(previous=previous):
                self.assertEqual({}, self.get_evidence(previous))

    def test_a_batch_without_script_rows_does_not_prove_its_first_suffix(self):
        self.assertEqual({}, get_attribution_tag_evidence(ROWS[2:], SOURCE, CAST))
        self.assertEqual({1: "MARA", 2: "MARA"}, get_attribution_tag_evidence(ROWS, SOURCE, CAST))

    def test_the_last_script_row_does_not_come_before_the_first(self):
        source = "“Look under the stone,” Mara whispered. “Look”"
        rows = [*ROWS[2:], spoken("Look")]
        self.assertIsNone(get_preceding_entries(rows, [0])[0])
        self.assertEqual({}, get_attribution_tag_evidence(rows, source, CAST))

    def test_proof_offsets_match_the_undivided_batch(self):
        whole, _ = get_attribution_tag_proofs(ROWS, SOURCE, CAST)
        part, _ = get_attribution_tag_proofs(ROWS[2:], SOURCE, CAST, None, ROWS[1:3])
        self.assertEqual(whole[2], part[0])

    def test_gate_uses_script_rows_only_without_ready_evidence(self):
        answer = [{"n": 0, "speaker": "TOM"}, {"n": 1, "speaker": "NARRATOR"}]
        report = validate_attribution(ROWS[2:], answer, SOURCE, CAST, preceding_entries=ROWS[1:3])
        self.assertEqual(["speaker_contradicts_source_tag"], [item["code"] for item in report["findings"]])
        self.assertTrue(validate_attribution(ROWS[2:], answer, SOURCE, CAST, tag_evidence={},
                                             preceding_entries=ROWS[1:3])["passed"])

    def test_misaligned_script_rows_are_an_error(self):
        with self.assertRaises(ValueError):
            get_attribution_tag_proofs(ROWS[2:], SOURCE, CAST, None, [ROWS[1]])
        for source in (SOURCE, "", None):
            for preceding in ([ROWS[1]], ROWS[:3]):
                with self.subTest(source=source, rows=len(preceding)), self.assertRaises(ValueError):
                    get_attribution_tag_proofs(ROWS[2:], source, CAST, None, preceding)

    def test_get_preceding_entries_rejects_invalid_and_out_of_range_indices(self):
        self.assertEqual([None, ROWS[2]], get_preceding_entries(ROWS, [0, 3]))
        for bad_entries, bad_index in (([], 0), (ROWS, len(ROWS)), (ROWS, -1), (ROWS, -2)):
            with self.subTest(entries_len=len(bad_entries), index=bad_index):
                with self.assertRaises(IndexError):
                    get_preceding_entries(bad_entries, [bad_index])
        for bad_index in (True, False, None, "0", 0.0, 1.0):
            with self.subTest(index=bad_index):
                with self.assertRaises(TypeError):
                    get_preceding_entries(ROWS, [bad_index])

    def test_malformed_preceding_rows_prove_nothing_without_crashing(self):
        for bad_previous in ("Look", ["Look"], {"type": "SPOKEN"},
                             {"type": "SPOKEN", "text": None}, {"type": "SPOKEN", "text": 123}):
            with self.subTest(previous=bad_previous):
                self.assertEqual({}, self.get_evidence(bad_previous))


class DividedQuoteRecoveryTests(unittest.TestCase):
    def test_recovery_checks_a_tag_after_four_spoken_rows(self):
        source = "“Hey, look under the stone,” Mara whispered."
        rows = [spoken("Hey,"), spoken("look"), spoken("under"), spoken("the stone,"), ROWS[-1]]
        response, saved = self.inject(source, rows, [3, 4], ["TOM", "NARRATOR"])
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(["speaker_contradicts_source_tag"],
                         [item["code"] for item in response.json()["detail"]["findings"]])
        self.assertEqual("attribute_failed", saved["stage"])
        response, saved = self.inject(source, rows, [3, 4], ["MARA", "NARRATOR"])
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(["MARA"] * 4 + ["NARRATOR"], [row["speaker"] for row in saved["named"][-5:]])

    def inject(self, source, rows, indices, speakers, change=None):
        """Post `speakers` for a failed batch at `indices` of the saved rows."""
        whole = [spoken("Look out"), narrator("Mara whispered.")]

        def write(tmp):
            path = recovery._write_fingerprinted_attribute_run(
                tmp, source, whole, roster=("MARA", "TOM"), marks=("“", "”"),
                cast=json.dumps([{"name": name, "aliases": []} for name in sorted(CAST)]).encode())
            checkpoint_path = Path(tp.three_pass_checkpoint_path(path))
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            # Save `source` as the rows Step 1 made of it.
            start = len(checkpoint["segmented"]) - len(split_outer_quote_regions(source))
            checkpoint["segmented"][start:] = rows
            named = [{"text": row["text"], "speaker": "NARRATOR" if row["type"] == "NARRATOR" else "MARA"}
                     for row in checkpoint["segmented"]]
            places = [start + index for index in indices]
            checkpoint["failed"].update(indices=places, entries=[rows[index] for index in indices])
            for place in places:
                named[place] = None
            checkpoint["named"] = named
            if change:
                change(checkpoint)
            checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
            manifest_path = Path(tp.three_pass_manifest_path(path))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["progress"].update(segmented_entries=len(checkpoint["segmented"]),
                                        attributed_entries=sum(isinstance(row, dict) for row in named))
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            return path

        answer = [{"n": n, "speaker": speaker} for n, speaker in enumerate(speakers)]
        response, _, after, _, _ = recovery.RecoveryTests()._inject_http(answer, writer=write)
        return response, json.loads(after)

    def test_a_pasted_speaker_must_match_the_closing_tag(self):
        source = "“Look under the stone,” Mara whispered."
        response, saved = self.inject(source, ROWS[1:], [1, 2], ["TOM", "NARRATOR"])
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(["speaker_contradicts_source_tag"],
                         [item["code"] for item in response.json()["detail"]["findings"]])
        self.assertEqual("attribute_failed", saved["stage"])
        response, saved = self.inject(source, ROWS[1:], [1, 2], ["MARA", "NARRATOR"])
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(["MARA", "MARA", "NARRATOR"], [row["speaker"] for row in saved["named"][-3:]])

    def test_a_saved_row_with_the_same_words_elsewhere_proves_nothing(self):
        response, saved = self.inject(REPEATED_SOURCE, REPEATED_ROWS, [0, 3, 4], ["TOM", "TOM", "NARRATOR"])
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(["TOM", "MARA", "MARA", "TOM", "NARRATOR"],
                         [row["speaker"] for row in saved["named"][-5:]])

    def test_damaged_indices_are_refused_without_a_crash(self):
        source = "“Look under the stone,” Mara whispered."
        for damage in (lambda places: places[:1], lambda places: [places[0], 10 ** 6],
                       lambda places: [places[0], True], lambda places: [-1, places[1]],
                       lambda places: "ab", lambda places: None):
            def change(checkpoint, damage=damage):
                checkpoint["failed"]["indices"] = damage(checkpoint["failed"]["indices"])
            with self.subTest(indices=damage([7, 8])):
                response, saved = self.inject(source, ROWS[1:], [1, 2], ["MARA", "NARRATOR"], change)
                self.assertEqual(409, response.status_code, response.text)
                self.assertEqual("attribute_failed", saved["stage"])

    def test_a_damaged_row_before_the_batch_is_refused_without_a_crash(self):
        source = "“Look under the stone,” Mara whispered."
        for row in (None, "Look", {"type": "SPOKEN"}, {"type": "SPOKEN", "text": None}, ["Look"]):
            def change(checkpoint, row=row):
                checkpoint["segmented"][checkpoint["failed"]["indices"][0] - 1] = row
            with self.subTest(row=row):
                response, saved = self.inject(source, ROWS[1:], [1, 2], ["MARA", "NARRATOR"], change)
                self.assertEqual(409, response.status_code, response.text)
                self.assertEqual("attribute_failed", saved["stage"])

    def test_a_checkpoint_that_does_not_place_the_rows_supplies_none(self):
        frozen = ROWS[2:]
        self.assertEqual([ROWS[1], ROWS[2]], get_pass2_recovery_preceding_entries(
            {"segmented": ROWS, "failed": {"indices": [2, 3]}}, frozen))
        for checkpoint in ({"failed": {"indices": [2, 3]}}, {"segmented": None, "failed": {"indices": [2, 3]}},
                           {"segmented": ROWS, "failed": {}}, {"segmented": ROWS, "failed": {"indices": [2]}},
                           {"segmented": ROWS, "failed": {"indices": [2, 4]}},
                           {"segmented": ROWS, "failed": {"indices": [-1, 3]}},
                           {"segmented": ROWS, "failed": {"indices": [True, 3]}},
                           {"segmented": ROWS, "failed": {"indices": [2, 2]}},
                           {"segmented": ROWS, "failed": {"indices": [[2], 3]}},
                           {"segmented": ROWS, "failed": {"indices": [2, {}]}}):
            with self.subTest(checkpoint=checkpoint):
                self.assertIsNone(get_pass2_recovery_preceding_entries(checkpoint, frozen))

    def inject_legacy(self, rows, frozen, route="inject"):
        """Answer a failed batch saved in a checkpoint with no fingerprint."""
        def write(tmp):
            script_path = recovery._write_failed_attribute_run(tmp)
            checkpoint_path = Path(tp.three_pass_checkpoint_path(script_path))
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            self.assertNotIsInstance(checkpoint.get("fingerprint"), dict)
            checkpoint.update(segmented=rows, named=[None] * len(rows))
            checkpoint["failed"].update(indices=[0, 2], entries=frozen, roster=["MARA", "TOM"])
            checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
            return script_path

        response, before, after, _, _ = recovery.RecoveryTests()._inject_http(
            [{"n": 0, "speaker": "NARRATOR"}, {"n": 1, "speaker": "MARA"}],
            writer=write, route=route, payload={} if route == "skip" else None)
        return response, before == after

    def test_damaged_preceding_row_in_legacy_checkpoint_returns_409_not_500(self):
        for bad_row in ("CORRUPT", ["Look"], None, {"type": "SPOKEN"}, {"type": ["SPOKEN"], "text": "Look"},
                        {"type": "SPOKEN", "text": None}, {"type": "SPOKEN", "text": 123}):
            rows = [narrator("“Look under the stone,” Mara whispered."), bad_row, spoken("unrelated")]
            frozen = [narrator("x"), spoken("under the stone,")]
            with self.subTest(bad_row=bad_row):
                response, unchanged = self.inject_legacy(rows, frozen)
                self.assertEqual((409, True), (response.status_code, unchanged), response.text)
                with self.assertRaises(HTTPException) as refused:
                    get_pass2_recovery_preceding_entries({"segmented": rows, "failed": {"indices": [0, 2]}}, frozen)
                self.assertEqual(409, refused.exception.status_code)

    def test_a_legacy_checkpoint_is_answered_only_when_it_is_undamaged(self):
        first, last = narrator("“Look under the stone,” Mara whispered."), spoken("under the stone,")
        for route in ("inject", "skip"):
            with self.subTest(route=route, row="undamaged"):
                response, unchanged = self.inject_legacy([first, spoken("Look"), last], [first, last], route)
                self.assertEqual((200, False), (response.status_code, unchanged), response.text)
            for bad_row in ("CORRUPT", None, {"text": "Look"}, {"type": "SPOKEN", "text": None}):
                with self.subTest(route=route, row=bad_row):
                    response, unchanged = self.inject_legacy([first, bad_row, last], [first, last], route)
                    self.assertEqual((409, True), (response.status_code, unchanged), response.text)


@st.composite
def divided_scripts(draw):
    """Tagged quotes, the rows Step 1 saved, the rows of one batch, and the
    speaker that the closing tag of its quote proves for each row (#4554)."""
    words = iter(("amber", "birch", "cedar", "delta", "ember", "flint", "grove", "heath", "inlet",
                  "jolly", "knoll", "larch", "maple", "north", "ochre", "pearl", "quill", "ridge"))
    paragraphs, rows, proven = [], [], {}
    for _ in range(draw(st.integers(1, 3))):
        pieces = [" ".join(next(words) for _ in range(draw(st.integers(1, 2))))
                  for _ in range(draw(st.integers(1, 3)))]
        name = draw(st.sampled_from(("Mara", "Tom")))
        tag = f"{name} whispered."
        paragraphs.append(f"“{' '.join(pieces)},” {tag}")
        pieces[-1] += ","
        proven.update(dict.fromkeys(range(len(rows), len(rows) + len(pieces)), name.upper()))
        rows.extend(spoken(piece) for piece in pieces)
        rows.append(narrator(tag))
    batch = draw(st.lists(st.integers(0, len(rows) - 1), min_size=1, unique=True).map(sorted))
    return "\n\n".join(paragraphs), rows, batch, proven


class DividedQuotePropertyTests(unittest.TestCase):
    def test_uses_the_shared_profile(self):
        for settings in hypothesis_profile.given_test_settings(sys.modules[__name__]).values():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, settings)

    @given(case=divided_scripts())
    @example(case=("“Hey, look under the stone,” Mara whispered.",
                   [spoken("Hey,"), spoken("look"), *ROWS[2:]], [2, 3], {0: "MARA", 1: "MARA", 2: "MARA"}))
    @example(case=("“Hey, look under the stone,” Mara whispered.",
                   [spoken("Hey,"), spoken("look"), *ROWS[2:]], [0, 1], {0: "MARA", 1: "MARA", 2: "MARA"}))
    @example(case=("“Hey, look under the stone,” Mara whispered.",
                   [spoken("Hey,"), spoken("look"), *ROWS[2:]], [0], {0: "MARA", 1: "MARA", 2: "MARA"}))
    @example(case=("“amber birch,” Mara whispered.",
                   [spoken("amber"), spoken("birch,"), narrator("Mara whispered.")], [1, 2],
                   {0: "MARA", 1: "MARA"}))
    def test_dividing_a_script_never_changes_what_a_tag_proves(self, case):
        source, rows, batch, proven = case
        frozen = [rows[index] for index in batch]
        preceding = get_preceding_entries(rows, batch)
        self.assertEqual({position: proven[index] for position, index in enumerate(batch) if index in proven},
                         get_attribution_tag_evidence(frozen, source, CAST, None, preceding))
        # Pass 2 can pick the rows one by one and then split them down to one row.
        picked = get_aligned_preceding_entries(frozen, [preceding[position] for position in range(len(batch))])
        for position, index in enumerate(batch if len(batch) > 1 else ()):
            self.assertEqual({0: proven[index]} if index in proven else {}, get_attribution_tag_evidence(
                frozen[position:position + 1], source, CAST, None, picked[position:position + 1]))
        # The same batch with any other row in front of a later part loses that proof.
        for position, index in enumerate(batch):
            if index not in proven or not index or rows[index - 1]["type"] != "SPOKEN":
                continue
            for other in (None, *(row for row in rows if row is not rows[index - 1])):
                changed = [*preceding[:position], other, *preceding[position + 1:]]
                self.assertNotIn(position, get_attribution_tag_evidence(frozen, source, CAST, None, changed))


if __name__ == "__main__":
    unittest.main()
