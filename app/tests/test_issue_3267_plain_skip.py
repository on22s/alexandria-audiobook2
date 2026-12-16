"""#3267: Skip can accept a whole unmarked chunk without guessing a split."""
import contextlib
import io
import json
import unittest
from pathlib import Path

from routers import script
from tests import test_issue_2713_recovery_quote_depth as depth
from tests.test_recovery_validation_matrix import _factory
from three_pass_generate import three_pass_checkpoint_path, three_pass_manifest_path


class PlainSkipTests(depth._FailedSegment, unittest.TestCase):
    def _assert_saved_and_published(self, harness, path, checkpoint, source):
        self.assertEqual(source, checkpoint["failed"]["source"])
        response = self._skip(harness, checkpoint)
        self.assertEqual(200, response.status_code, response.text)
        saved = json.loads(path.read_bytes())
        self.assertNotEqual(script.get_script_recovery_token(checkpoint), script.get_script_recovery_token(saved))
        self.assertIsNone(saved["failed"])
        self.assertEqual(checkpoint["chunks_done"] + 1, saved["chunks_done"])
        self.assertEqual([*checkpoint["segmented"], {"type": "NARRATOR", "text": source}], saved["segmented"])
        self.assertEqual([*checkpoint["segment_chunk_counts"], 1], saved["segment_chunk_counts"])
        self.assertEqual("narrated_as_is", saved["resolutions"][-1])
        manifest = json.loads(Path(three_pass_manifest_path(str(harness.script_path))).read_bytes())
        self.assertEqual("incomplete", manifest["status"])
        self.assertEqual(saved["chunks_done"], manifest["progress"]["chunks_completed"])
        self.assertEqual(len(saved["segmented"]), manifest["progress"]["segmented_entries"])
        self.assertEqual("narrated_as_is", manifest["chunks"][-1]["resolution"])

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

    def test_skip_saves_the_whole_unmarked_chunk(self):
        for source in ("He waited by the door for an hour. Then he left the house.",
                       "The rain stopped.  Mara walked home.\n\nShe didn't take her sister’s coat.",
                       "LINA: Stay here!\nMILO: I will."):
            with self.subTest(source=source):
                self._assert_saved_and_published(*self._failed_segment(source), source)
                self.doCleanups()

    def test_skip_preserves_the_accepted_dialogue_prefix(self):
        prefix = "“Where?” “Here.” " + "The wind blew across the lake. " * 15 + "Mira went indoors."
        source = "Mira said nothing: the house was empty."
        harness, path, checkpoint = self._failed_segment(
            prefix + "\n\n" + source, chunk_size=520, fail_when=source)
        self.assertEqual(2, checkpoint["failed"]["chunk"])
        self.assertIn("SPOKEN", [row["type"] for row in checkpoint["segmented"]])
        self._assert_saved_and_published(harness, path, checkpoint, source)

    def test_legacy_first_chunk_must_have_no_accepted_rows(self):
        source = "It was dark. Rain fell."
        writer = depth._legacy_writer(source, chunk=1)

        def write_partial(tmp):
            target = writer(tmp)
            path = Path(three_pass_checkpoint_path(target))
            checkpoint = json.loads(path.read_bytes())
            checkpoint["segmented"] = [{"type": "NARRATOR", "text": "It was dark."}]
            path.write_text(json.dumps(checkpoint), encoding="utf-8")
            return target

        post = depth.LegacyCheckpointDepthTests()._post
        route = "/api/generate_script/skip"
        response, unchanged, _ = post(write_partial, route, {"chunk": 1})
        self.assertEqual(422, response.status_code, response.text)
        self.assertTrue(unchanged)
        response, _, saved = post(writer, route, {"chunk": 1})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual([{"type": "NARRATOR", "text": source}], saved["segmented"])

    def test_only_an_unmarked_chunk_without_partial_entries_can_supply_a_missing_row(self):
        for source in ("The keys were the Smiths'", "The keys were the twins’.", "‘Wait.’", "‹Wait.›",
                       "﹁Wait.﹂", "﹃Wait.﹄", "｢Wait.｣", "〝Wait.〞", "＇Wait.＇", "〈Wait.〉", "❝Wait.❞"):
            with self.subTest(source=source):
                harness, path, checkpoint = self._failed_segment(source)
                before = harness.snapshot()
                response = self._skip(harness, checkpoint)
                self.assertEqual(422, response.status_code, response.text)
                self.assertEqual(["missing_entries"], [f["code"] for f in response.json()["detail"]["findings"]])
                self.assertEqual(before, harness.snapshot())
                self.doCleanups()

        source = "The rain stopped. Mara walked home."
        harness, path, checkpoint = self._failed_segment(source)
        checkpoint["failed"]["entries"] = [{"type": "NARRATOR", "text": "The rain stopped."}]
        path.write_text(json.dumps(checkpoint), encoding="utf-8")
        before = harness.snapshot()
        self.assertEqual(422, self._skip(harness, checkpoint).status_code)
        self.assertEqual(before, harness.snapshot())
        del checkpoint["failed"]["entries"]
        path.write_text(json.dumps(checkpoint), encoding="utf-8")
        self._assert_saved_and_published(harness, path, checkpoint, source)
