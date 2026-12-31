"""The second look at Step 2 speakers inside a whole run (#4627): what it asks, saves, survives and leaves alone."""
import contextlib
import hashlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx2
import openai

import attribution_prompt_variants as variants
import config_settings
import run_spec_receipt
import three_pass_generate as tp
import three_pass_run_spec
from generate_script import LLMGenParams
from generation_checkpoint_deltas import load_generation_delta_checkpoint
from lilia_turn_slip import get_record_with_hand_rows
from sylphiette_three_pass_checkpoint import get_pasted_entries
from utils import atomic_json_write
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY

NUMBERS = ("one", "two", "three")
REST = "Nobody spoke for a while, and the rain came down on the road and on the trees behind them.\n\n"
SPLIT = "“It was late,” said Olaf, “and it was dark by then.”\n\n"


def build_scene(number):
    return (f"“Is it far to house {number}?” asked Nita.\n\n“Two miles to house {number}.”\n\n"
            f"“Then we walk to house {number}.”\n\n“Not to house {number}.”\n\n“Come to house {number},” said Nita.\n\n")


BOOK = "They had walked all day, and they were tired and cold.\n\n" + REST.join(map(build_scene, NUMBERS)) + REST + SPLIT
TRUTH = {text.format(number): who for number in NUMBERS for text, who in (
    ("Is it far to house {}?", "NITA"), ("Two miles to house {}.", "OLAF"), ("Then we walk to house {}.", "NITA"),
    ("Not to house {}.", "OLAF"), ("Come to house {},", "NITA"))}
TRUTH.update({"It was late,": "OLAF", "and it was dark by then.": "OLAF"})
# Step 2 gives every third line to the wrong person, and splits the last paragraph.
STEP_2 = {**TRUTH, **{f"Then we walk to house {number}.": "OLAF" for number in NUMBERS}, "It was late,": "NITA"}
REPAIRED = {**STEP_2, "It was late,": "OLAF"}


def get_letters(text):
    return "".join(filter(str.isalnum, text.lower()))


class StubModel:
    """An OpenAI-shaped client that answers second-look questions only; Steps 2 and 3 are stubbed above it."""

    def __init__(self, truth=TRUTH, act=None):
        self.requests, self.truth, self.act = [], {get_letters(text): who for text, who in truth.items()}, act
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        system, user = (message["content"] for message in kwargs["messages"])
        self.requests.append((system, user))
        names = [self.truth[get_letters(text)] for _, text in re.findall(r"\|(\d+)\|(.*?)\|\1\|", user, re.S)]
        reply = self.act(len(self.requests), names) if self.act else names
        if isinstance(reply, BaseException):
            raise reply
        content = reply if isinstance(reply, str) else json.dumps(
            [{"n": n, "speaker": who} for n, who in enumerate(reply)])
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=content))])


def build_connection_error():
    return openai.APIConnectionError(request=httpx2.Request("POST", "http://127.0.0.1:1/v1"))


def build_server_error(status=500, body=None):
    request = httpx2.Request("POST", "http://127.0.0.1:1/v1")
    return openai.APIStatusError("fixture", response=httpx2.Response(status, request=request), body=body)


class RecheckCase(unittest.TestCase):
    PARAMS = LLMGenParams(max_tokens=500, segmentation="quotes", temperature=0.0, api_retry_limit=0)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name, "script.json")
        logs = patch("badigadi_llm.get_response_log_path", lambda name: str(Path(folder.name, name)))
        logs.start()
        self.addCleanup(logs.stop)
        self.instructed = []

    def run_book(self, model, *, book=BOOK, asks=True, params=PARAMS, step_2=STEP_2, unchecked=(), instruct=None, saved=True,
                 **options):
        """-> (script rows, printed text)."""
        def attribute(_client, _model, batch, _params, **_kwargs):
            rows = [{"text": row["text"], "speaker": "NARRATOR" if row["type"] == "NARRATOR" else step_2[row["text"]],
                     **({"attribution_unchecked": ["fixture"]} if row["text"] in unchecked else {})} for row in batch]
            return rows, [1.0] * len(rows)

        def write_notes(_client, _model, batch, _params, **_kwargs):
            if instruct:
                instruct([row["text"] for row in batch])
            self.instructed += [(row["text"], row["speaker"]) for row in batch]
            return [{**row, "instruct": "Read naturally."} for row in batch]

        printed = io.StringIO()
        with patch.object(tp, "attribute_batch_voted", side_effect=attribute), \
                patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=write_notes), \
                contextlib.redirect_stdout(printed):
            rows = tp.run_three_pass(model, "fixture", book, params, 3000, on_exhaustion="keep",
                                     output_path=str(self.output) if saved else None, turn_slip_recheck=asks,
                                     **options)
        return rows, printed.getvalue()

    def get_checkpoint(self):
        return load_generation_delta_checkpoint(tp.three_pass_checkpoint_path(str(self.output)))

    def get_summary(self):
        with open(tp.three_pass_manifest_path(str(self.output)), encoding="utf-8") as handle:
            return json.load(handle)["passes"]["attribute"].get("turn_slip")

    def assert_speakers(self, expected, rows):
        self.assertEqual(expected, {row["text"]: row["speaker"] for row in rows if row["speaker"] != "NARRATOR"})


class WholeRunTests(RecheckCase):
    def test_on_it_corrects_the_speakers_before_the_delivery_notes(self):
        model, step_2_attempts = StubModel(), []
        rows, printed = self.run_book(model, attribution_attempt_sink=step_2_attempts)
        self.assert_speakers(TRUTH, rows)
        self.assertEqual(3, len(model.requests))
        self.assertEqual([], step_2_attempts)          # the stubbed Step 2 made none, and these are not Step 2's
        self.assertEqual(TRUTH, {text: who for text, who in self.instructed if who != "NARRATOR"})
        self.assertEqual({"status": "complete", "passages": 3, "lines": 9, "repaired": 1, "answers_used": 3,
                          "refused": 0, "unanswered": 0, "changed": 4}, self.get_summary())
        self.assertIn("1 lines corrected from their own speech tags; 3 passages (9 lines) do not fit the page, 3 still "
                      "to ask", printed)
        self.assertIn("Step 2 (speakers): second look 3 of 3 - asking the model", printed)
        self.assertIn("4 lines have a new speaker; 3 of 3 answers fit the page better and were used", printed)

    def test_a_tag_after_an_interrupted_line_keeps_it_out_of_a_nearby_recheck(self):
        for dash in ("-", "--", "‒", "–", "—", "―"):
            for tag in ("began Nita", "Nita began"):
                with self.subTest(dash=dash, tag=tag):
                    interrupted = f"I was only{dash}"
                    book = (
                        "They had walked all day, and they were tired and cold.\n\n"
                        "“We can begin,” said Olaf.\n\n"
                        f"“{interrupted}” {tag}.\n\n"
                        "“Then go,” said Olaf.\n\n"
                        "“Wait for me,” said Peter.\n\n"
                    ) + REST
                    step_2 = {"We can begin,": "OLAF", interrupted: "NITA", "Then go,": "PETER",
                              "Wait for me,": "PETER"}
                    model = StubModel({**step_2, interrupted: "PETER", "Then go,": "OLAF"})
                    rows, _ = self.run_book(model, book=book, step_2=step_2, saved=False)
                    self.assert_speakers({**step_2, "Then go,": "OLAF"}, rows)
                    self.assertEqual(1, len(model.requests))
                    self.assertIn(f"{{NITA}} “{interrupted}” {tag}.", model.requests[0][1])

    def test_a_modifier_in_a_speech_tag_keeps_the_resumed_line_out_of_recheck(self):
        modifiers = ("looking at Olaf", "before Olaf could answer", "her hand trembling", "then continued")
        for dash_number, dash in enumerate(("—", "\u2060—", "--")):
            for modifier_number, modifier in enumerate(modifiers):
                with self.subTest(dash=dash, modifier=modifier):
                    self.output = self.output.with_name(f"script-{dash_number}-{modifier_number}.json")
                    self.instructed.clear()
                    interrupted = f"I was only{dash}"
                    book = (
                        "They had walked all day, and they were tired and cold.\n\n"
                        "“We can begin,” said Olaf.\n\n"
                        f"“{interrupted}” Nita began, {modifier}, “trying to help.”\n\n"
                        "“Then go,” said Olaf.\n\n"
                        "“Wait for me,” said Peter.\n\n"
                    ) + REST
                    step_2 = {"We can begin,": "OLAF", interrupted: "NITA", "trying to help.": "NITA",
                              "Then go,": "PETER", "Wait for me,": "PETER"}
                    model = StubModel({**step_2, interrupted: "PETER", "trying to help.": "PETER", "Then go,": "OLAF"})
                    rows, _ = self.run_book(model, book=book, step_2=step_2)
                    self.assert_speakers({**step_2, "Then go,": "OLAF"}, rows)
                    self.assertEqual(1, len(model.requests))
                    self.assertIn(f"{{NITA}} “{interrupted}”", model.requests[0][1])
                    self.assertIn("{NITA} “trying to help.”", model.requests[0][1])
                    changed = self.get_checkpoint()["turn_slip"]["changed"]
                    self.assertEqual(["Then go,"], [row["text"] for row in changed.values()])
                    self.assertEqual("NITA", dict(self.instructed)["trying to help."])

    def test_an_action_after_an_interruption_does_not_take_the_line(self):
        for number, (dash, action) in enumerate((dash, action) for dash in ("—", "\u2060—", "--") for action in (
                "began to pack her suitcase", "began packing her bag", "began a long speech", "went on with her packing",
                "interrupted him")):
            with self.subTest(dash=dash, action=action):
                self.output = self.output.with_name(f"script-{number}.json")
                line = f"Do not go{dash}"
                book = ("They had walked all day, and they were tired and cold.\n\n“I leave tonight,” said Nita.\n\n"
                        f"Olaf called after her from the garden gate.\n\n“{line}” Nita {action}.\n\n") + REST
                step_2 = {"I leave tonight,": "NITA", line: "OLAF"}
                model = StubModel({**step_2, line: "NITA"})
                rows, _ = self.run_book(model, book=book, step_2=step_2)
                self.assert_speakers(step_2, rows)
                self.assertEqual([], model.requests)

    def test_the_question_is_the_measured_one_and_does_not_show_the_present_speakers(self):
        model = StubModel()
        self.run_book(model)
        system, user = model.requests[0]
        self.assertEqual(variants.TURN_SLIP_SYSTEM, system)
        self.assertTrue(user.startswith("ROSTER: NITA, OLAF\n\nPASSAGE:\nThey had walked all day"), user[:80])
        self.assertIn("{NITA} “Is it far to house one?” asked Nita.\n\n|0|“Two miles to house one.”|0|\n\n|1|“Then we", user)
        self.assertTrue(user.endswith(
            "TURN MAP (one step per paragraph with speech, in order): NITA (settled) > [0] > [1] > [2] > NITA (settled)"
            "\n\nDecide the speaker of every marked line. Count the turns from the settled lines before you answer."))

    def test_off_it_asks_nothing_but_still_repairs_split_paragraphs(self):
        model = StubModel()
        rows, printed = self.run_book(model, asks=False)
        self.assert_speakers(REPAIRED, rows)
        self.assertEqual([], model.requests)
        self.assertIn("1 lines corrected from their own speech tags; asking the model about other passages is off", printed)
        self.assertEqual({"status": "repair_only", "repaired": 1, "changed": 1}, self.get_summary())
        record = self.get_checkpoint()["turn_slip"]
        self.assertEqual(({}, ["NITA"]), (record["answers"], [row["speaker"] for row in record["changed"].values()]))

    def test_a_book_in_another_language_is_left_alone(self):
        # The tags are English on purpose: read as English, this page has a contradiction to ask about.
        prose = "La noche estaba muy oscura, y Nita y Olaf no sabían qué hacer con el perro que venía por el camino.\n\n"
        lines = {"¿Está muy lejos la casa de tu hermano?": "NITA", "No, pero el camino es muy malo.": "OLAF",
                 "Entonces vamos ahora mismo.": "OLAF", "Es mejor esperar un poco.": "OLAF",
                 "Yo no quiero esperar más,": "NITA"}
        tags = iter((" asked Nita.", "", "", "", " said Nita."))
        book = prose * 3 + "\n\n".join(f"“{line}”{next(tags)}" for line in lines) + "\n\n" + prose
        model = StubModel(truth=lines)
        rows, printed = self.run_book(model, book=book, step_2=lines)
        self.assert_speakers(lines, rows)
        self.assertEqual([], model.requests)
        self.assertIn("It reads English only, and this book reads as es.", printed)
        self.assertEqual({"status": "not_english"}, self.get_summary())
        self.output = self.output.with_name("english.json")
        with patch.object(tp, "detect_book_language", return_value="en"):
            self.run_book(model, book=book, step_2=lines)
        self.assertEqual(1, len(model.requests))

    def test_a_book_without_a_contradiction_sends_no_request(self):
        model = StubModel()
        rows, printed = self.run_book(model, step_2=TRUTH)
        self.assert_speakers(TRUTH, rows)
        self.assertEqual([], model.requests)
        self.assertEqual({"status": "complete", "passages": 0, "lines": 0, "repaired": 0, "answers_used": 0,
                          "refused": 0, "unanswered": 0, "changed": 0}, self.get_summary())
        self.assertNotIn("asking the model", printed.partition("Second look")[2].partition("Step 3")[0])
        self.assertNotIn("turn_slip", self.get_checkpoint())

    def test_an_answer_that_fits_no_better_is_not_used(self):
        model = StubModel(act=lambda _number, names: ["OLAF"] * len(names))
        rows, _ = self.run_book(model)
        self.assert_speakers(REPAIRED, rows)
        self.assertEqual((0, 1), (self.get_summary()["answers_used"], self.get_summary()["changed"]))

    def test_an_alias_answer_becomes_the_name_on_the_cast_list(self):
        cast = tp.get_cast_from_data([{"name": "ILSE BERG", "aliases": ["NITA"]}, {"name": "OLAF", "aliases": []}])
        full = {text: "ILSE BERG" if who == "NITA" else who for text, who in STEP_2.items()}
        model = StubModel()
        rows, _ = self.run_book(model, step_2=full, cast={**cast, "sha256": "0" * 64})
        self.assert_speakers({text: "ILSE BERG" if who == "NITA" else who for text, who in TRUTH.items()}, rows)
        self.assertTrue(model.requests[0][1].startswith("ROSTER: ILSE BERG (also: NITA), OLAF\n"))
        # The page says "asked Nita", and only the cast list knows that this is Ilse.
        self.assertIn("{ILSE BERG} “Is it far to house one?” asked Nita.", model.requests[0][1])

    def test_a_named_teller_reaches_the_question(self):
        model = StubModel()
        self.run_book(model, first_person_narrator="Nita")
        self.assertIn("This book is narrated in the first person by NITA.", model.requests[0][0])
        # The teller says "I asked", so a line that "asked Nita" follows is not settled as the teller's.
        self.assertIn("|0|“Is it far to house one?”|0| asked Nita.", model.requests[0][1])
        # A teller who has no line of their own yet can still be the answer.
        model = StubModel()
        self.run_book(model, first_person_narrator="Ilse", saved=False)
        self.assertTrue(model.requests[0][1].startswith("ROSTER: ILSE, NITA, OLAF\n"), model.requests[0][1][:60])

    def test_a_name_that_the_book_never_writes_is_not_offered(self):
        model = StubModel()
        self.run_book(model, step_2={**STEP_2, "Then we walk to house three.": "ZELDA"})
        self.assertTrue(model.requests[0][1].startswith("ROSTER: NITA, OLAF\n"), model.requests[0][1][:60])

    def test_a_question_goes_out_as_one_normal_step_2_call(self):
        """The same checks, two tries, room for reasoning, and a failure that is reported instead of filled in."""
        cast = {**tp.get_cast_from_data([{"name": "NITA", "aliases": []}, {"name": "OLAF", "aliases": []}]), "sha256": "0" * 64}
        with patch.object(tp, "attribute_batch", wraps=tp.attribute_batch) as calls, \
                patch.object(tp, "ensure_run_request_params", wraps=tp.ensure_run_request_params) as sizes, \
                patch.object(tp, "get_rechecked_speakers", wraps=tp.get_rechecked_speakers) as judge:
            model = StubModel()
            self.run_book(model, cast=cast, first_person_narrator="Olaf")
        segmented = self.get_checkpoint()["segmented"]
        self.assertEqual(len(model.requests), calls.call_count)
        for call in calls.call_args_list:
            batch = call.args[2]
            targets = [segmented.index(row) for row in batch]
            self.assertEqual("fixture", call.args[1])
            self.assertEqual((2, "fail", BOOK, cast["names"]), (
                call.kwargs["max_retries"], call.kwargs["on_exhaustion"], call.kwargs["source_text"], call.kwargs["cast"]["names"]))
            self.assertEqual(tp.get_preceding_entries(segmented, targets), call.kwargs["preceding_entries"])
        asked = [call.args[1] for call in sizes.call_args_list
                 if (call.args[1].reasoning_reservation or {}).get("per_entry_tokens") == tp.ATTRIBUTE_TOKENS_PER_ENTRY]
        self.assertEqual([len(call.args[2]) for call in calls.call_args_list],
                         [params.reasoning_reservation["entry_count"] for params in asked[-calls.call_count:]])
        with patch.object(tp, "get_indexed_reasoning_request_params") as sized:
            asked[-1].request_params_resolver(self.PARAMS, profile_bound=True)
        self.assertEqual({"allow_retry_growth": True, "profile_bound": True}, sized.call_args.kwargs)
        (_, user), = sized.call_args.args[2](None)
        self.assertIn("TURN MAP", user)
        self.assertEqual((cast["alias_groups"], "OLAF"), judge.call_args.args[3:])

    def test_a_speaker_that_the_source_states_is_not_asked_about(self):
        original = tp.get_deterministic_named_entry

        def get_entry(entry, cast=None):
            if entry["text"].startswith("Then we walk"):
                return {"speaker": "OLAF", "text": entry["text"]}
            return original(entry, cast)

        model = StubModel()
        with patch.object(tp, "get_deterministic_named_entry", get_entry):
            rows, _ = self.run_book(model)
        self.assert_speakers(REPAIRED, rows)
        self.assertNotIn("|“Then we walk", model.requests[0][1])

    def test_the_progress_line_counts_the_extra_questions(self):
        def get_counts(model):
            _, printed = self.run_book(model, planned_calls={1: 0, 2: 1, 3: 1})
            self.assertRegex(printed.rpartition("ETA:")[2], r"\[eta_seconds=0 fraction=1\.000\]")
            return re.findall(r"Step 2 of 3, (\d of \d) window", printed)

        self.assertEqual(["1 of 1", "2 of 4", "3 of 4", "4 of 4"], get_counts(StubModel()))
        self.output = self.output.with_name("outage.json")
        self.assertEqual(["1 of 1", "2 of 4", "2 of 3"], get_counts(
            StubModel(act=lambda number, names: names if number == 1 else build_connection_error())))
        self.output = self.output.with_name("errors.json")
        self.assertEqual(["1 of 1", "1 of 3", "1 of 2", "2 of 2"], get_counts(
            StubModel(act=lambda number, names: names if number == 3 else build_server_error())))


class TroubleTests(RecheckCase):
    def test_the_breaker_explains_what_happens_after_completion(self):
        model = StubModel(act=lambda _number, _names: build_server_error())
        rows, printed = self.run_book(model)
        self.assert_speakers(REPAIRED, rows)
        self.assertEqual("done", self.get_checkpoint()["stage"])
        self.assertNotIn("A resumed run asks them again", printed)
        self.assertIn("Generate and Retry cannot reopen a finished script", printed)
        self.assertIn("Start over", printed)

    def test_a_refused_answer_keeps_the_speakers_and_is_not_asked_again(self):
        model = StubModel(act=lambda number, names: "I cannot help with that." if "house two" in model.requests[-1][1].split(
            "|0|")[1] else names)
        rows, printed = self.run_book(model)
        self.assert_speakers({**TRUTH, "Then we walk to house two.": "OLAF"}, rows)
        self.assertEqual(1, self.get_summary()["refused"])
        self.assertEqual("complete", self.get_summary()["status"])
        self.assertIn("Second look 2 of 3 gave no usable answer (PassExhausted", printed)
        self.assertEqual(1, list(self.get_checkpoint()["turn_slip"]["answers"].values()).count(None))

    def test_a_dead_server_ends_the_look_but_not_the_book(self):
        model = StubModel(act=lambda number, names: names if number == 1 else build_connection_error())
        rows, printed = self.run_book(model)
        self.assert_speakers({**REPAIRED, "Then we walk to house one.": "NITA"}, rows)
        self.assertEqual(2, len(model.requests))
        self.assertEqual(("incomplete", 2), (self.get_summary()["status"], self.get_summary()["unanswered"]))
        self.assertIn("No answer came for 2 passages", printed)

    def test_one_server_error_skips_its_passage_only(self):
        model = StubModel(act=lambda number, names: build_server_error() if number == 1 else names)
        rows, _ = self.run_book(model)
        self.assert_speakers({**TRUTH, "Then we walk to house one.": "OLAF"}, rows)
        self.assertEqual(3, len(model.requests))
        self.assertEqual("incomplete", self.get_summary()["status"])

    def test_server_errors_in_a_row_end_the_look(self):
        model = StubModel(act=lambda _number, _names: build_server_error())
        with patch.object(tp, "TURN_SLIP_FAILURE_LIMIT", 2):
            rows, _ = self.run_book(model)
        self.assert_speakers(REPAIRED, rows)
        self.assertEqual(2, len(model.requests))
        self.assertEqual(3, self.get_summary()["unanswered"])

    def test_three_server_errors_in_a_row_are_the_limit(self):
        model = StubModel(act=lambda _number, _names: build_server_error())
        self.run_book(model, book=BOOK + REST + build_scene("four"), step_2=self.add_fourth(STEP_2))
        self.assertEqual(3, len(model.requests))
        self.assertEqual((4, 4), (self.get_summary()["passages"], self.get_summary()["unanswered"]))

    @staticmethod
    def add_fourth(speakers):
        return {**speakers, **{text.replace("three", "four"): who for text, who in speakers.items() if "three" in text}}

    def test_a_good_answer_starts_the_count_of_errors_again(self):
        add_fourth = self.add_fourth
        model = StubModel(add_fourth(TRUTH), lambda number, names: build_server_error() if number % 2 else names)
        with patch.object(tp, "TURN_SLIP_FAILURE_LIMIT", 2):
            rows, _ = self.run_book(model, book=BOOK + REST + build_scene("four"), step_2=add_fourth(STEP_2))
        self.assertEqual(4, len(model.requests))
        self.assert_speakers({**add_fourth(REPAIRED), "Then we walk to house two.": "NITA",
                              "Then we walk to house four.": "NITA"}, rows)

    def test_a_passage_that_the_server_calls_too_long_is_not_asked_again(self):
        too_long = {"error": {"code": "context_length_exceeded", "message": "maximum context length exceeded"}}
        model = StubModel(act=lambda _number, _names: build_server_error(400, too_long))
        rows, _ = self.run_book(model)
        self.assert_speakers(REPAIRED, rows)
        self.assertEqual(3, len(model.requests))
        self.assertEqual(("complete", 3), (self.get_summary()["status"], self.get_summary()["refused"]))

    def test_a_passage_that_is_too_long_is_skipped_without_a_request(self):
        original = tp.does_request_fit_context

        def is_fitting(system, user, *args, **kwargs):
            return "TURN MAP" not in user and original(system, user, *args, **kwargs)

        model = StubModel()
        with patch.object(tp, "does_request_fit_context", is_fitting), patch.object(tp, "TURN_SLIP_FAILURE_LIMIT", 1):
            rows, printed = self.run_book(model)
        self.assert_speakers(REPAIRED, rows)
        self.assertEqual([], model.requests)
        self.assertEqual(("complete", 3), (self.get_summary()["status"], self.get_summary()["refused"]))
        self.assertIn("(TokenBudgetError: the passage does not fit", printed)

    def test_a_fault_in_the_look_itself_keeps_the_speakers(self):
        for name in ("detect_book_language", "build_recheck_plan", "get_rechecked_speakers"):
            with self.subTest(name), patch.object(tp, name, side_effect=ZeroDivisionError("fixture")):
                rows, printed = self.run_book(StubModel(), saved=False)
                self.assert_speakers(STEP_2, rows)
                self.assertIn("Second look at the speakers FAILED (ZeroDivisionError: fixture)", printed)

    def test_a_failed_save_still_stops_the_run(self):
        original = tp._save_three_pass_checkpoint

        def save(*args, turn_slip=None, **kwargs):
            if turn_slip is not None:
                raise OSError("no space left")
            return original(*args, **kwargs)

        with patch.object(tp, "_save_three_pass_checkpoint", save), self.assertRaisesRegex(OSError, "no space left"):
            self.run_book(StubModel())

    def test_it_waits_until_step_2_is_finished(self):
        model = StubModel()
        rows, printed = self.run_book(model, unchecked={"Two miles to house one."})
        self.assert_speakers(STEP_2, rows)
        self.assertEqual([], model.requests)
        self.assertIn("waits until Step 2 has a checked speaker for every line", printed)
        self.assertEqual({"status": "waiting"}, self.get_summary())
        # The next run settles that line, and then the look runs, although the script was written once.
        self.assertEqual("done", self.get_checkpoint()["stage"])
        rows, _ = self.run_book(model)
        self.assert_speakers(TRUTH, rows)
        self.assertEqual(3, len(model.requests))

    def test_it_waits_when_step_2_gave_up_on_lines(self):
        def attribute(*_args, **_kwargs):
            raise tp.PassExhausted("fixture")

        with patch.object(tp, "attribute_batch_voted", side_effect=attribute), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            tp.run_three_pass(StubModel(), "fixture", BOOK, self.PARAMS, 3000, output_path=str(self.output),
                              collect_all_failures=True)
        self.assertIn("waits until Step 2 has a checked speaker for every line", printed.getvalue())
        self.assertEqual({"status": "waiting"}, self.get_summary())

    def test_a_server_with_structured_answers_gets_the_numbers_of_this_question(self):
        batch = [{"type": "SPOKEN", "text": "One."}, {"type": "SPOKEN", "text": "Two."}]
        schema = tp.get_attribution_response_schema(["NITA", "OLAF"])
        params = LLMGenParams(max_tokens=500, response_schema=schema)
        provider = variants.make_turn_slip_provider(("system", "user"), 2)
        with patch.object(variants, "call_llm_for_entries", return_value=[]) as call:
            provider("client", "model", "", "", params, "log", "label", 1, "checks", "observer", retry_decider="decider",
                     frozen_batch=batch)
        self.assertEqual(("client", "model", "system", "user"), call.call_args.args[:4])
        self.assertEqual(tp.get_exact_index_schema(schema, range(2), frozen_entries=batch), call.call_args.args[4].response_schema)
        self.assertEqual({"log_name": "log", "label": "label", "max_retries": 1, "validate_entries": "checks",
                          "attempt_observer": "observer", "retry_decider": "decider"}, call.call_args.kwargs)

    def test_part_of_a_question_gets_no_answer(self):
        provider = variants.make_turn_slip_provider(("system", "user"), 2)
        with patch.object(variants, "call_llm_for_entries", side_effect=AssertionError("sent")):
            self.assertEqual([], provider(None, "m", "", "", self.PARAMS, "log", "label", 0, None, None,
                                          frozen_batch=[{"type": "SPOKEN", "text": "One."}]))


class ResumeTests(RecheckCase):
    def interrupt(self, model, **options):
        with self.assertRaises(KeyboardInterrupt):
            self.run_book(model, **options)

    def test_an_interrupted_look_asks_only_what_is_left(self):
        whole, _ = self.run_book(StubModel(), saved=False)
        first = StubModel(act=lambda number, names: names if number < 3 else KeyboardInterrupt())
        self.interrupt(first)
        checkpoint = self.get_checkpoint()
        self.assertEqual(2, len(checkpoint["turn_slip"]["answers"]))
        self.assertEqual(STEP_2, {row["text"]: row["speaker"] for row in checkpoint["named"]
                                  if row["speaker"] != "NARRATOR"})
        second = StubModel()
        rows, printed = self.run_book(second)
        self.assertEqual([first.requests[2]], second.requests)
        self.assertEqual(whole, rows)
        self.assertIn("1 still to ask", printed)

    def test_a_finished_look_is_not_asked_again(self):
        def stop(texts):
            raise KeyboardInterrupt

        whole, _ = self.run_book(StubModel(), saved=False)
        self.interrupt(StubModel(), instruct=stop)
        model = StubModel()
        rows, printed = self.run_book(model)
        self.assertEqual(whole, rows)
        self.assertEqual([], model.requests)
        self.assertIn("0 still to ask", printed)
        self.assertEqual(("complete", 3, 4), tuple(self.get_summary()[key] for key in ("status", "answers_used", "changed")))

    def run_older_version(self, *, finishes=False, **options):
        """Leave the checkpoint of a run from before this step existed. -> the script, if that run finishes."""
        def skip(_client, _model, _params, _segmented, named, *_args, answers, **_kwargs):
            return {"speakers": [row["speaker"] for row in named], "answers": answers, "summary": {}}

        with patch.object(tp, "recheck_turn_slips", side_effect=skip):
            rows = self.run_book(StubModel(), **options)[0] if finishes else self.interrupt(StubModel(), **options)
        self.assertNotIn("turn_slip", self.get_checkpoint())
        return rows

    def test_a_run_from_before_this_step_resumes_and_gets_it(self):
        def stop_at(number):
            calls = []

            def stop(texts):
                calls.append(texts)
                if len(calls) == number:
                    raise KeyboardInterrupt

            return stop

        whole, _ = self.run_book(StubModel(), saved=False)
        for number in (1, 3):                      # before any delivery note, and after the first of two windows
            with self.subTest(number=number), patch.object(tp, "iter_unique_entry_batches", self.iter_small_batches):
                self.output = self.output.with_name(f"older{number}.json")
                self.instructed.clear()
                self.run_older_version(instruct=stop_at(number))
                written = {text for text, _ in self.instructed}
                self.assertEqual(number == 3, bool(written))
                self.instructed.clear()
                model = StubModel()
                rows, _ = self.run_book(model)
                self.assertEqual(whole, rows)
                self.assertEqual(3, len(model.requests))
                self.assertEqual({text for text in written if text in STEP_2 and STEP_2[text] != TRUTH[text]},
                                 {text for text, _ in self.instructed if text in STEP_2} & written)

    def test_a_resumed_run_follows_the_current_setting(self):
        def stop(texts):
            raise KeyboardInterrupt

        for first, second, expected, asked in ((True, False, REPAIRED, 0), (False, True, TRUTH, 3)):
            with self.subTest(first=first):
                self.output = self.output.with_name(f"switched{asked}.json")
                self.interrupt(StubModel(), asks=first, instruct=stop)
                model = StubModel()
                rows, _ = self.run_book(model, asks=second)
                self.assert_speakers(expected, rows)
                self.assertEqual(asked, len(model.requests))

    def test_a_resume_after_an_outage_finishes_the_look_and_redoes_only_the_changed_notes(self):
        whole, _ = self.run_book(StubModel(), saved=False)
        self.instructed.clear()
        calls = []

        def stop(texts):
            calls.append(texts)
            if len(calls) == 3:                # Step 3 splits the first of the two windows into two calls
                raise KeyboardInterrupt

        with patch.object(tp, "iter_unique_entry_batches", self.iter_small_batches):
            self.interrupt(StubModel(act=lambda number, names: names if number == 1 else build_connection_error()),
                           instruct=stop)
            written = {text for text, _ in self.instructed}
            self.assertIn("Then we walk to house one.", written)
            self.assertIn("Then we walk to house two.", written)
            self.instructed.clear()
            model = StubModel()
            rows, _ = self.run_book(model)
        self.assertEqual(2, len(model.requests))
        self.assertEqual(whole, rows)
        self.assertEqual({"status": "complete", "passages": 3, "lines": 9, "repaired": 1, "answers_used": 3,
                          "refused": 0, "unanswered": 0, "changed": 4}, self.get_summary())
        # House one had its answer, and so its note, before the first run stopped.
        self.assertEqual({"Then we walk to house two."}, {text for text, _ in self.instructed if text in STEP_2} & written)

    def test_a_fault_in_a_resumed_look_leaves_no_line_with_an_earlier_answer(self):
        def stop(texts):
            calls.append(texts)
            if len(calls) == 3:
                raise KeyboardInterrupt

        calls = []
        with patch.object(tp, "iter_unique_entry_batches", self.iter_small_batches):
            self.interrupt(StubModel(act=lambda number, names: names if number == 1 else build_connection_error()),
                           instruct=stop)
            with patch.object(tp, "build_recheck_plan", side_effect=ZeroDivisionError("fixture")):
                rows, _ = self.run_book(StubModel())
        self.assert_speakers(STEP_2, rows)

    @staticmethod
    def iter_small_batches(entries, size=25, target_chars=0):
        """Two windows, so that a run can stop between them."""
        rows = list(enumerate(entries))
        yield rows[:18]
        yield rows[18:]

    def assert_kept(self, before, **options):
        """Generate on a finished script sends no question, writes no note and gives the same rows."""
        self.instructed.clear()
        model = StubModel(act=lambda _number, _names: AssertionError("asked"))
        rows, printed = self.run_book(model, **options)
        self.assertEqual(before, rows)
        self.assertEqual(([], []), (model.requests, self.instructed))
        self.assertEqual({"status": "already_finished"}, self.get_summary())
        self.assertIn("skipped, because this script is already finished. Use Start over in Generate", printed)

    def test_a_finished_script_keeps_its_speakers_even_if_some_questions_went_unanswered(self):
        first = StubModel(act=lambda number, names: names if number == 1 else build_connection_error())
        before, printed = self.run_book(first)
        self.assertEqual(2, len(first.requests))
        self.assertIn("They are asked again only if this run stops before the script is finished.", printed)
        for asks in (True, False):
            with self.subTest(asks=asks):
                self.assert_kept(before, asks=asks)

    def test_a_finished_script_from_before_this_step_stays_as_it_is(self):
        before = self.run_older_version(finishes=True)
        self.assert_speakers(STEP_2, before)
        for asks in (True, False):
            with self.subTest(asks=asks):
                self.assert_kept(before, asks=asks)

    def test_a_finished_script_without_a_dialogue_map_stays_as_it_is(self):
        """The map runs after Step 3. When it fails, the script is finished and only its manifest says incomplete."""
        with patch.object(tp, "apply_dialogue_map", side_effect=ValueError("fixture")):
            before = self.run_older_version(finishes=True)
            self.assertEqual("dialogue_map", self.get_checkpoint()["diagnostic_failures"][0]["pass"])
            self.assert_kept(before)

    def test_an_unchecked_note_in_a_finished_script_changes_no_speaker(self):
        before = self.run_older_version(finishes=True)
        state = self.get_checkpoint()
        index = next(i for i, row in enumerate(state["annotated"]) if row["text"] == "Then we walk to house one.")
        state["annotated"][index]["instruct_unchecked"] = True
        atomic_json_write(state, tp.three_pass_checkpoint_path(str(self.output)))
        self.instructed.clear()
        model = StubModel()
        rows, _ = self.run_book(model)
        self.assertEqual(before, rows)
        self.assertEqual(([], [("Then we walk to house one.", "OLAF")]), (model.requests, self.instructed))

    def test_a_finished_run_that_repeats_step_1_gets_its_look(self):
        """A diagnostic run can finish with a part of the book missing. It starts again there, and so do the speakers."""
        self.run_older_version(finishes=True)
        original = tp._load_three_pass_checkpoint

        def load(*args, **kwargs):
            return {**original(*args, **kwargs), "diagnostic_failures": [{"pass": "segment", "chunk": 1}]}

        model = StubModel()
        with patch.object(tp, "_load_three_pass_checkpoint", load):
            rows, _ = self.run_book(model)
        self.assertEqual(3, len(model.requests))
        self.assert_speakers(TRUTH, rows)

    def paste_notes(self, texts):
        """What the recovery panel does with pasted delivery notes. -> the entries that they belong to."""
        state = self.get_checkpoint()
        indices = [index for index, row in enumerate(state["named"]) if row["text"] in texts]
        notes = state["annotated"] + [None] * (len(state["named"]) - len(state["annotated"]))
        for index in indices:
            notes[index] = {**state["named"][index], "instruct": "Read this firmly."}
        atomic_json_write({**state, "annotated": notes, "stage": "instruct",
                           "turn_slip": get_record_with_hand_rows(state.get("turn_slip"), indices)},
                          tp.three_pass_checkpoint_path(str(self.output)))
        return indices

    def test_pasted_notes_keep_the_speakers_that_the_user_saw(self):
        """Also around them, and also when the server is gone: the passage of a pasted note is not asked again."""
        def stop(_texts):
            raise KeyboardInterrupt

        for texts in ({"Then we walk to house one."}, {"Two miles to house one."}, {"Two miles to house one.", "It was late,"}):
            with self.subTest(texts):
                self.output = self.output.with_name(f"pasted{len(texts)}{min(texts)[:3]}.json")
                self.interrupt(StubModel(), instruct=stop)
                indices = self.paste_notes(texts)
                model = StubModel(act=lambda _number, _names: build_connection_error())
                rows, _ = self.run_book(model)
                self.assert_speakers(TRUTH, rows)
                self.assertEqual([], model.requests)
                self.assertEqual(["Read this firmly."] * len(texts), [rows[index]["instruct"] for index in indices])
                self.assertEqual(indices, self.get_checkpoint()["turn_slip"]["by_hand"])

    def test_what_the_user_pasted_before_this_step_existed_survives(self):
        """Such a checkpoint does not say what was pasted. The manifest beside it does."""
        def stop(_texts):
            raise KeyboardInterrupt

        text = "Then we walk to house one."
        for pasted, note in (("instruct", "Read this firmly."), ("attribute", "Read naturally.")):
            with self.subTest(pasted):
                self.output = self.output.with_name(f"older_{pasted}.json")
                self.run_older_version(instruct=stop)
                state = self.get_checkpoint()
                index = next(i for i, row in enumerate(state["named"]) if row["text"] == text)
                if pasted == "instruct":
                    state["annotated"] = [None] * index + [{**state["named"][index], "instruct": note}]
                atomic_json_write({**state, "stage": pasted}, tp.three_pass_checkpoint_path(str(self.output)))
                atomic_json_write({"fingerprint": state["fingerprint"], "status": "incomplete", "recovered_units": [
                    {"pass": pasted, "resolution": "manual", "batch_indices": [index]}]},
                    tp.three_pass_manifest_path(str(self.output)))
                # The manifest still says so after a stop. The answers that came before it are not asked again.
                self.interrupt(StubModel(act=lambda number, names: names if number == 1 else KeyboardInterrupt()))
                model = StubModel()
                rows, _ = self.run_book(model)
                self.assertEqual(2, len(model.requests))
                self.assertEqual(("OLAF", note), (rows[index]["speaker"], rows[index]["instruct"]))
                self.assert_speakers({**TRUTH, text: "OLAF"}, rows)
                self.assertEqual([index], self.get_checkpoint()["turn_slip"]["by_hand"])

    def test_the_manifest_names_the_pasted_entries_of_this_run_only(self):
        run, unit = {"model": "a"}, {"pass": "instruct", "resolution": "manual", "batch_indices": [4, 2]}
        manifest = {"fingerprint": run, "status": "incomplete", "recovered_units": [unit]}
        self.assertEqual({2, 4}, get_pasted_entries(manifest, run))
        self.assertEqual({2, 4, 7}, get_pasted_entries({**manifest, "recovered_units": [
            unit, {**unit, "pass": "attribute", "batch_indices": [7, True, "1", None]}]}, run))
        for name, damaged in {
                "no manifest": None, "another run": {**manifest, "fingerprint": {"model": "b"}},
                "finished": {**manifest, "status": "complete"}, "nothing pasted": {**manifest, "recovered_units": None},
                "skipped": {**manifest, "recovered_units": [{**unit, "resolution": "fallback"}]},
                "step 1": {**manifest, "recovered_units": [{**unit, "pass": "segment"}]},
                "no list": {**manifest, "recovered_units": [{**unit, "batch_indices": 4}, "x"]}}.items():
            with self.subTest(name):
                self.assertEqual(set(), get_pasted_entries(damaged, run))

    def test_a_legacy_paste_is_durable_before_the_first_recheck_request(self):
        def stop(_texts):
            raise KeyboardInterrupt

        self.run_older_version(instruct=stop)
        state = self.get_checkpoint()
        pasted = [i for i, row in enumerate(state["named"]) if row["text"] in ("It was late,", "Then we walk to house one.")]
        self.assertEqual(2, len(pasted))
        atomic_json_write({**state, "stage": "attribute"}, tp.three_pass_checkpoint_path(str(self.output)))
        manifest = Path(tp.three_pass_manifest_path(str(self.output)))
        atomic_json_write({"status": "incomplete", "fingerprint": state["fingerprint"], "recovered_units": [
            {"pass": "attribute", "resolution": "manual", "batch_indices": [*pasted, -1, len(state["named"])]},
            {"pass": "attribute", "resolution": "narrated_as_is", "batch_indices": [1]}]}, str(manifest))
        self.interrupt(StubModel(act=lambda *_: KeyboardInterrupt()))
        checkpoint = self.get_checkpoint()
        self.assertEqual(pasted, checkpoint.get("turn_slip", {}).get("by_hand"))
        self.assertEqual(state["named"], checkpoint["named"])
        self.assertEqual("attribute", checkpoint["stage"])
        # Even when a later manifest no longer lists recovered units, both kinds of repair must respect the paste.
        manifest.unlink()
        rows, _ = self.run_book(StubModel())
        self.assert_speakers({**TRUTH, "It was late,": "NITA", "Then we walk to house one.": "OLAF"}, rows)
        self.assertEqual(pasted, self.get_checkpoint()["turn_slip"]["by_hand"])

    def test_a_speaker_given_by_hand_stays(self):
        """The recovery panel lets the user answer a failed batch of Step 2; neither part of the look changes it."""
        self.interrupt(StubModel(act=lambda number, names: KeyboardInterrupt()))
        given = [index for index, row in enumerate(self.get_checkpoint()["named"])
                 if row["text"] in ("Then we walk to house one.", "It was late,")]
        original = tp._load_three_pass_checkpoint

        def load(*args, **kwargs):
            state = original(*args, **kwargs)
            return {**state, "turn_slip": get_record_with_hand_rows(state.get("turn_slip"), given)}

        with patch.object(tp, "_load_three_pass_checkpoint", load):
            rows, _ = self.run_book(StubModel())
        self.assert_speakers({**TRUTH, **{rows[index]["text"]: STEP_2[rows[index]["text"]] for index in given}}, rows)
        self.assertEqual(given, self.get_checkpoint()["turn_slip"]["by_hand"])
        rows, _ = self.run_book(StubModel(), asks=False)
        self.assertEqual("NITA", rows[given[1]]["speaker"])

    def test_an_answer_of_the_wrong_length_is_asked_again_alone(self):
        original = tp._load_three_pass_checkpoint
        for damage in ([], ["NITA"], ["OLAF", "NITA", "OLAF", "NITA"]):
            def load(*args, damage=damage, **kwargs):
                state = original(*args, **kwargs)
                answers = state["turn_slip"]["answers"]
                answers[next(iter(answers))] = damage
                return state

            with self.subTest(damage=damage):
                self.output = self.output.with_name(f"short{len(damage)}.json")
                first = StubModel(act=lambda number, names: names if number < 3 else KeyboardInterrupt())
                self.interrupt(first)
                self.assertEqual(2, len(self.get_checkpoint()["turn_slip"]["answers"]))
                model = StubModel()
                with patch.object(tp, "_load_three_pass_checkpoint", load):
                    rows, printed = self.run_book(model)
                self.assertIn(first.requests[2], model.requests)
                self.assertEqual(2, len(model.requests))
                self.assertIn("2 still to ask", printed)
                self.assert_speakers(TRUTH, rows)

    def test_a_damaged_record_costs_only_its_requests(self):
        original = tp._load_three_pass_checkpoint
        self.interrupt(StubModel(act=lambda number, names: names if number < 3 else KeyboardInterrupt()))
        for damage in ([], "x", {"answers": 5, "changed": {"x": 1}}):
            def load(*args, damage=damage, **kwargs):
                return {**original(*args, **kwargs), "turn_slip": damage}

            model = StubModel(act=lambda number, names: names if number < 3 else KeyboardInterrupt())
            with self.subTest(damage=damage), patch.object(tp, "_load_three_pass_checkpoint", load):
                self.interrupt(model)
                self.assertEqual(3, len(model.requests))


class SettingTests(unittest.TestCase):
    OFF = {"generation": {"three_pass_turn_slip_recheck": False}}
    MODEL = {"llm_mode": "local", "llm_local": {"model_name": "fixture", "base_url": "http://fixture/v1"}}

    def test_it_is_on_unless_the_saved_setting_says_no(self):
        self.assertIs(True, config_settings.TURN_SLIP_RECHECK_DEFAULT)
        self.assertIs(True, config_settings.GenerationConfig().three_pass_turn_slip_recheck)
        saved = config_settings.GenerationConfig(three_pass_turn_slip_recheck=False).model_dump()
        self.assertIs(False, config_settings.GenerationConfig(**saved).three_pass_turn_slip_recheck)
        for config, expected in (({}, True), ({"generation": None}, True), ({"generation": {}}, True), (self.OFF, False),
                                 ({"generation": {"three_pass_turn_slip_recheck": True}}, True)):
            with self.subTest(config):
                self.assertIs(expected, config_settings.is_turn_slip_recheck_on(config))

    def test_one_constant_holds_the_default(self):
        with patch.object(config_settings, "TURN_SLIP_RECHECK_DEFAULT", False):
            self.assertFalse(config_settings.is_turn_slip_recheck_on({"generation": {}}))

    def run_main(self, config, flags, receipt=None):
        """-> (what the run got, what the run log says), from the real main() up to the first request."""
        seen, infos = [], []

        def run(*_args, **options):
            seen.append(options["turn_slip_recheck"])
            options["on_run_start"]("fresh", None)
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, "book.txt")
            source.write_text(BOOK, encoding="utf-8")
            argv = ["three_pass_generate", str(source), "--output", str(Path(folder, "out.json")), *flags]
            with patch.object(tp.sys, "argv", argv), patch.object(tp, "load_app_config", return_value=config), \
                    patch.object(tp, "ensure_ideal_settings",
                                 return_value=(None, {"context_length": 32768}, "fixture")), \
                    patch.object(tp, "make_run_client", return_value=object()), \
                    patch.object(tp, "run_three_pass", side_effect=run), \
                    patch.object(run_spec_receipt, "load_receipt_file", return_value=receipt), \
                    patch("review_startup.record_run_info",
                          lambda *_args, **options: infos.append(options["settings"])), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
                tp.main()
        return *seen, infos[0]["turn_slip_recheck"]

    def test_the_command_line_wins_over_the_saved_setting(self):
        for config, flags, expected in (({}, [], True), ({}, ["--no-turn-slip-recheck"], False),
                                        (self.OFF, [], False), (self.OFF, ["--turn-slip-recheck"], True)):
            with self.subTest(config=config, flags=flags):
                self.assertEqual((expected, expected), self.run_main({**self.MODEL, **config}, flags))

    def test_a_run_with_a_receipt_follows_the_current_setting(self):
        """The Script tab resumes a run with its receipt, which may be older than the setting."""
        params = tp.get_three_pass_run_params(self.MODEL, {"context_length": 32768})
        bundle = three_pass_run_spec.canonical_spec(
            prepared_text=BOOK, model_name="fixture", chunk_size=3000, params=params, options={},
            settings=tp.resolve_three_pass_generation_settings(self.MODEL), llm_profile=self.MODEL["llm_local"],
            provider_request_sha256=three_pass_run_spec.get_provider_request_digest(self.MODEL["llm_local"], None))
        self.assertNotIn("turn_slip", json.dumps(bundle["spec"]))
        receipt = {"schema": 1, "run_id": "a" * 32, "spec": bundle["spec"], "fingerprint": bundle["fingerprint"],
                   "chunk_count": bundle["chunk_count"], "sha256": "b" * 64,
                   "prepared_text_sha256": hashlib.sha256(BOOK.encode("utf-8")).hexdigest()}
        admitted = ["--run-spec-receipt", "receipt.json", "--run-spec-digest", "b" * 64]
        for config, flags, expected in (({}, [], True), (self.OFF, [], False),
                                        ({}, ["--no-turn-slip-recheck"], False)):
            with self.subTest(config=config, flags=flags):
                self.assertEqual((expected, expected),
                                 self.run_main({**self.MODEL, **config}, [*admitted, *flags], receipt))


if __name__ == "__main__":
    unittest.main()
