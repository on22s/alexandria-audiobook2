"""#3267: a missing quote split does not by itself prove narration."""
import contextlib
import io
import json
import unittest
from pathlib import Path

from routers import script
from tests.test_issue_2713_recovery_quote_depth import LEAD, _FailedSegment
from tests.test_recovery_validation_matrix import _Harness, _config, _factory
from three_pass_generate import three_pass_checkpoint_path, three_pass_manifest_path


class PlainTextSkipTests(_FailedSegment, unittest.TestCase):
    def test_skip_preserves_plain_text_and_resumes_after_the_failed_chunk(self):
        source = "The rain stopped.  Mara walked home.\n\nShe didn’t turn back."
        harness, path, checkpoint = self._failed_segment(source)
        self._assert_skip_and_resume(harness, path, checkpoint, source)

    def _assert_skip_and_resume(self, harness, path, checkpoint, source):
        self.assertEqual(source, checkpoint["failed"]["source"])
        response = self._skip(harness, checkpoint)
        self.assertEqual(200, response.status_code, response.text)
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotEqual(script.get_script_recovery_token(checkpoint), script.get_script_recovery_token(saved))
        self.assertEqual([{"type": "NARRATOR", "text": source}], saved["segmented"])
        self.assertEqual([1], saved["segment_chunk_counts"])
        self.assertEqual(["narrated_as_is"], saved["resolutions"])
        self.assertEqual(1, saved["chunks_done"])
        self.assertIsNone(saved["failed"])
        retry = harness.api("post", "/api/generate_script/retry", {})
        self.assertEqual(200, retry.status_code, retry.text)
        calls = []
        with contextlib.redirect_stdout(io.StringIO()):
            code = harness.worker(harness.scheduled[-1][4], _factory({}, fail=("segment",), calls=calls),
                                  policy="fail")
        self.assertEqual(0, code)
        self.assertNotIn("segment", calls)
        self.assertEqual([("NARRATOR", source)], [(row["speaker"], row["text"]) for row in harness.rows()])

    def test_skip_distinguishes_plain_text_from_uncertain_or_carried_speech(self):
        for source, options in (
                ("Wait for me.", {}),
                ("‘Wait for me.’", {}),
                ("‘Wait for me.", {}),
                ("＂＂", {"off": ("three_pass_quoted_must_be_spoken", "three_pass_unquoted_must_be_narrator")}),
                (LEAD.format(opener="“") + " and that was all.",
                 {"off": ("three_pass_unquoted_must_be_narrator",), "chunk_size": 520, "fail_when": "that was all"})):
            with self.subTest(source=source):
                harness, path, checkpoint = self._failed_segment(source, **options)
                if "chunk_size" in options:
                    self.assertEqual(3, checkpoint["failed"]["chunk"])
                    self.assertEqual("and the church, and that was all.", checkpoint["failed"]["source"])
                manifest = Path(three_pass_manifest_path(str(harness.script_path)))
                before = path.read_bytes(), manifest.read_bytes()
                response = self._skip(harness, checkpoint)
                if source == "Wait for me.":
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual([{"type": "NARRATOR", "text": source}],
                                     json.loads(path.read_text(encoding="utf-8"))["segmented"])
                    continue
                self.assertEqual(422, response.status_code, response.text)
                self.assertEqual(before, (path.read_bytes(), manifest.read_bytes()))

    def test_auto_skip_refuses_possible_turns_but_resumes_matched_prose(self):
        pairs = (
            ("Wait here, Lina said. I'll bring a lantern.", "At the gate, Lina waited. It was dark."),
            ("Where did you put it?\nUnder the bench, Lina replied.", "Where was the key?\nLina looked under the bench."),
            ("LINA: Put down the lantern!\nMILO: Stay back!", "LINA put down the lantern.\nMILO stepped back."),
            ("Lina: Wait by the gate.", "Lina waited by the gate."),
            ("-- Stay by the gate!", "Lina turned -- the gate was open."),
            ("‹ Reste ici ! ›", "Lina resta ici."),
            ("› Reste ici !", "Milo resta ici."),
            ("‚Warte am Tor!", "Lina wartete am Tor."),
            ("Stay here! I replied.", "It grew late! I waited."),
            ("- Stand back!", "A well-lit path led back."),
            ("Reste ici, dit-elle.", "Sans bruit, elle resta ici."),
            ("LINA:Wait!", "Lina said that she would wait."),
            ("The road ended. -- Turn left! -- The gate opened.", "The road ended. The gate -- at last -- opened."),
            ("The blue notebooks were the twins’.", "Lina returned the twins’ notebooks."),
        )
        for speech, prose in pairs:
            for relaxed in (False, True):
                for source in (speech, prose):
                    with self.subTest(source=source, relaxed=relaxed):
                        self._check_auto_skip(source, relaxed, source == prose)

    def _check_auto_skip(self, source, relaxed, plain):
        config = _config()
        if relaxed:
            config["generation"].update(three_pass_quoted_must_be_spoken=False,
                                        three_pass_unquoted_must_be_narrator=False)
        with contextlib.closing(_Harness({}, config=config, source_text=source)) as harness:
            command, *_ = harness.admit()
            with contextlib.redirect_stdout(io.StringIO()):
                harness.worker(command, _factory({}, fail=("segment",)), policy="fail")
            path = Path(three_pass_checkpoint_path(str(harness.script_path)))
            checkpoint = json.loads(path.read_bytes())
            self.assertEqual("auto", harness.worker_observed["params"].segmentation)
            self.assertEqual("segment", checkpoint["failed"]["pass"])
            self.assertEqual(source, checkpoint["failed"]["source"])
            if plain:
                self._assert_skip_and_resume(harness, path, checkpoint, source)
                return
            manifest = Path(three_pass_manifest_path(str(harness.script_path)))
            before = path.read_bytes(), manifest.read_bytes()
            response = self._skip(harness, checkpoint)
            self.assertEqual(422, response.status_code, response.text)
            self.assertEqual(before, (path.read_bytes(), manifest.read_bytes()))
            retry = harness.api("post", "/api/generate_script/retry", {})
            self.assertEqual(200, retry.status_code, retry.text)
            calls = []
            with contextlib.redirect_stdout(io.StringIO()):
                code = harness.worker(harness.scheduled[-1][4], _factory({}, fail=("segment",), calls=calls),
                                      policy="fail")
            self.assertIn("segment", calls)
            self.assertNotEqual(0, code)
            self.assertIsNone(harness.rows())
