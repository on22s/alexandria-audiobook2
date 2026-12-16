"""#3267: a missing quote split does not by itself prove narration."""
import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from dialogue_spans import detect_convention, spoken_spans
from routers import script
from tests import test_recovery_validation_matrix as matrix
from tests.test_issue_2713_recovery_quote_depth import LEAD, _FailedSegment
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _pick
from three_pass_generate import three_pass_checkpoint_path, three_pass_manifest_path


PAIRS = (
    ("deVries: Close the window.", "The rain stopped.  Mara walked home.\n\nShe didn’t turn back."),
    ("ALEX (quietly): Walk with me.", "Alex walked down the narrow street."),
    ("KAI [aside]: Meet me downstairs.", "The old staircase creaked under his boots."),
    ("Z. Cho:Leave the door open.", "Z. Cho left the door open."),
    ("mira：I can hear the bell.", "The bell rang at 6:30."),
    ("SENTRY 3: Come forward.", "The third sentry took a step forward."),
    ("Олег: Пора идти.", "Олег дошёл до реки."),
    ("ミナ：もういいよ。", "空が明るくなった。"),
    ("The lights dimmed. — Who went there?", "The lamps — all three of them — dimmed."),
    ("The sky cleared. – Come outside!", "The rain-soaked branches glistened."),
    ("‐Leave the letter here.", "The letter lay on the table."),
    ("‒ Only until noon.", "The hands of the clock met at noon."),
    ("-\u00a0Put the cup down.", "The cup was empty."),
    ("I know the way, Leah said softly.", "Leah knew the way home."),
    ("Not today, answered Neil.", "Neil stayed in the yard."),
    ("I saw it first, she whispered to him.", "She saw the light through the hedge."),
    ("Just a moment, they replied in chorus.", "They stood beneath a battered awning."),
    ("Come down, I shouted from the street.", "I climbed down the ladder."),
    ("Leave it there, Ana told the porter.", "Ana left the box beside the gate."),
    ("Auf keinen Fall, sagte sie.", "Sie ging nach Hause."),
    ("Attends, murmura Luc.", "Luc posa son sac."),
    ("Ven aquí, dijo Ana.", "Ana salió al jardín."),
    ("The tide rose. ‹Hurry!", "Water rose around the pier."),
    ("› Komm zurück! ‹", "Das Boot lag am Ufer."),
    ("‚Geh jetzt!", "Der Garten lag im Schatten."),
    ("Who knocked?\nNobody.\nAre you sure?", "A loose shutter hit the wall.\nThe house was empty."),
    ("Where is the parcel?\nUpstairs.", "The parcel was upstairs."),
    ("Keep going (Mia yelled).", "Mia crossed the bridge."),
    ("Take my hand, the boy in the blue coat cried.", "The sleeve of the boy’s blue coat was torn."),
    ("The moon rose.\n-- Look at the sky.", "The moon rose over the hills."),
    ("Once more, he muttered.", "He couldn’t see the shore."),
    ("Stay close, she insisted.", "The twins’ coats dried in the sun."),
)

# Keep the failed paragraph in its own chunk, under both quote settings.
QUOTES = ("“How far?” “Two miles.” “Which way?” “East.” “Are you sure?” “Yes.” "
          + "The wind blew across the lake. " * 14 + "Mira went indoors.")
OFF = ("three_pass_quoted_must_be_spoken", "three_pass_unquoted_must_be_narrator")


class PlainTextSkipTests(_FailedSegment, unittest.TestCase):
    def _assert_skip_and_resume(self, harness, path, checkpoint, source):
        self.assertEqual(source, checkpoint["failed"]["source"])
        response = self._skip(harness, checkpoint)
        self.assertEqual(200, response.status_code, response.text)
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotEqual(script.get_script_recovery_token(checkpoint), script.get_script_recovery_token(saved))
        self.assertEqual([{"type": "NARRATOR", "text": source}], saved["segmented"][len(checkpoint["segmented"]):])
        self.assertEqual([*checkpoint["segment_chunk_counts"], 1], saved["segment_chunk_counts"])
        self.assertEqual("narrated_as_is", saved["resolutions"][-1])
        self.assertEqual(checkpoint["chunks_done"] + 1, saved["chunks_done"])
        self.assertIsNone(saved["failed"])
        retry = harness.api("post", "/api/generate_script/retry", {})
        self.assertEqual(200, retry.status_code, retry.text)
        calls = []
        with contextlib.redirect_stdout(io.StringIO()):
            code = harness.worker(harness.scheduled[-1][4], _factory({}, fail=("segment",), calls=calls),
                                  policy="fail")
        self.assertEqual(0, code)
        self.assertNotIn("segment", calls)
        published = harness.rows()
        self.assertEqual(len(saved["segmented"]), len(published))
        self.assertEqual(("NARRATOR", source), (published[-1]["speaker"], published[-1]["text"]))
        self.assertFalse(published[-1].get("spoken"))

    def _assert_refused(self, harness, path, checkpoint):
        manifest = Path(three_pass_manifest_path(str(harness.script_path)))
        before = path.read_bytes(), manifest.read_bytes()
        response = self._skip(harness, checkpoint)
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(before, (path.read_bytes(), manifest.read_bytes()))
        retry = harness.api("post", "/api/generate_script/retry", {})
        self.assertEqual(200, retry.status_code, retry.text)
        calls = []
        with patch.object(matrix, "_pick", _pick), contextlib.redirect_stdout(io.StringIO()):
            code = harness.worker(harness.scheduled[-1][4], _factory({}, fail=("segment",), calls=calls),
                                  policy="fail")
        self.assertIn("segment", calls)
        self.assertNotEqual(0, code)
        self.assertIsNone(harness.rows())

    def _check_auto_skip(self, source, relaxed, plain, prefix=QUOTES):
        config = _config(custom_chunk=520)
        if relaxed:
            config["generation"].update(dict.fromkeys(OFF, False))
        book = prefix + "\n\n" + source if prefix else source
        with contextlib.closing(_Harness({}, config=config, source_text=book)) as harness:
            command, *_ = harness.admit()

            def pick(tag, payloads, fail, calls, text=""):
                if tag == "segment" and source in text:
                    raise RuntimeError("deterministic failure: segment")
                return _pick(tag, payloads, fail, calls, text)

            with patch.object(matrix, "_pick", side_effect=pick), contextlib.redirect_stdout(io.StringIO()):
                harness.worker(command, _factory({}), policy="fail")
            path = Path(three_pass_checkpoint_path(str(harness.script_path)))
            checkpoint = json.loads(path.read_bytes())
            self.assertEqual("auto", harness.worker_observed["params"].segmentation)
            self.assertEqual("segment", checkpoint["failed"]["pass"])
            self.assertEqual(source, checkpoint["failed"]["source"])
            if plain:
                self._assert_skip_and_resume(harness, path, checkpoint, source)
            else:
                self._assert_refused(harness, path, checkpoint)

    def test_auto_skip_refuses_possible_turns_but_resumes_matched_prose(self):
        self.assertEqual("paired_quotes", detect_convention(QUOTES))
        for speech, prose in PAIRS:
            for relaxed in (False, True):
                for source in (speech, prose):
                    with self.subTest(source=source, relaxed=relaxed):
                        self._check_auto_skip(source, relaxed, source == prose)

    def test_skip_requires_a_quote_convention_and_no_carried_turn(self):
        opening = "\n".join(("RIN: What was your route?", "EVA: Why do you ask?",
                             "RIN: The ferry was late.", "EVA: I saw it come in.",
                             "RIN: Which dock?", "EVA: The south one."))
        turn = LEAD.format(opener="EVA: ").replace("He looked up from the table. ", "")
        carried = opening + "\n" + turn + " and that was all."
        prose = "A cloud passed over the sun."
        mixed = QUOTES.replace("The wind", "MAY: Go!", 1).replace("Yes.” ", "Yes.”\n")
        secondary = QUOTES.replace("The wind", "‘Ready?’", 1)
        for relaxed in (False, True):
            for prefix in ("", QUOTES.replace("“", "").replace("”", ""), mixed, secondary):
                with self.subTest(prefix=prefix[:20], relaxed=relaxed):
                    self._check_auto_skip(prose, relaxed, False, prefix)
            with self.subTest(relaxed=relaxed):
                self._check_auto_skip(prose, relaxed, True)
                self._check_auto_skip("—Wait until the tide turns!", relaxed, False, "")
                self._check_auto_skip("Move the table, commanded the captain.", relaxed, False)
                self._check_auto_skip("Wait for me.", relaxed, False, "")
                self._check_auto_skip("The blue notebooks were the twins’.", relaxed, False)
            with self.subTest(carried=True, relaxed=relaxed):
                try:
                    harness, path, checkpoint = self._failed_segment(
                        carried, off=OFF if relaxed else (), chunk_size=520, fail_when="that was all")
                    failed = checkpoint["failed"]["source"]
                    start = carried.rindex(failed)
                    self.assertEqual(3, checkpoint["failed"]["chunk"])
                    self.assertTrue(any(a <= start and start + len(failed) <= b
                                        for a, b in spoken_spans(carried, "label_lines")))
                    self._assert_refused(harness, path, checkpoint)
                finally:
                    self.doCleanups()

    def test_skip_preserves_ambiguous_quotes_and_carried_depth(self):
        self._check_auto_skip("The hall was empty.", False, True)
        for source, options in (
                ("‘Wait for me.’", {}),
                ("‘Wait for me.", {}),
                ("＂＂", {"off": OFF}),
                (LEAD.format(opener="“") + " and that was all.",
                 {"off": (OFF[1],), "chunk_size": 520, "fail_when": "that was all"})):
            with self.subTest(source=source):
                try:
                    harness, path, checkpoint = self._failed_segment(source, **options)
                    if "chunk_size" in options:
                        self.assertEqual(3, checkpoint["failed"]["chunk"])
                        self.assertEqual("and the church, and that was all.", checkpoint["failed"]["source"])
                    self._assert_refused(harness, path, checkpoint)
                finally:
                    self.doCleanups()
