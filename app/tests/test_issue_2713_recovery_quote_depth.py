"""#2713, #2776, #2564 and #2446: recovery reads a chunk at the quote depth the
run carried into it, and refuses when that depth is unknown.

A chunk that opens inside a quotation reads wrongly on its own: the closer
has no opener, so the speech before it looks like narration. Generation
carries the depth across chunks. Skip and pasted recovery now check a chunk
at that depth, and refuse with a translated message when a checkpoint is too
old to record it (#2713 item 1, #2776). All text is synthetic.
"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import core
import three_pass_generate as tp
from generate_script import LLMGenParams
from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from routers import script
from three_pass_generate import three_pass_checkpoint_path
from tests import test_recovery_validation_matrix as matrix
from tests import test_script_recovery as recovery
from tests.test_recovery_validation_matrix import _Harness, _config, _factory
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY
import sylphiette_segment_step
import badigadi_artifacts
import badigadi_llm
import generate_script

DEPTH_KEY = "safety.generation.recovery_quote_depth_unknown"
DEPTH_MESSAGE = ("This older checkpoint does not record whether this chunk starts inside a quotation, "
                 "so a skipped or pasted split cannot be checked. Use Start over to generate the script again. "
                 "The checkpoint was preserved.")
UNVOUCHED = [{"code": "unvouched_quote_split", "entry_number": 1,
              "message": "The quote marks do not settle which text is speech."}]
# The continuation shapes of the #2700 review (#2713 item 1). The first ends
# with no later quote; the others hold later dialogue or use ASCII quotes.
CONTINUATIONS = {
    "curly, no later quote": "and that was all,” she said. He left.",
    "curly, later quote": "and that was all,” she said. He left. “Fine,” he said.",
    "ascii, no later quote": 'and that was all," she said. He left.',
    "ascii, later quote": 'and that was all," she said. He left. "Fine," he said.',
}
# At a chunk size of 520, chunk 2 ends inside this speech and chunk 3, the
# continuation shape, opens inside it.
LEAD = ("He looked up from the table. {opener}I went to the market and the docks and the bakery "
        + "and the mill by the river " * 18 + "and the church,")
SPEECH_TAIL = "and the church, and that was all,"


def _legacy_writer(source, chunk=2):
    """The legacy fixture of test_script_recovery: a string fingerprint and no
    receipt, so the route has no admitted chunk records."""
    writer = recovery._write_failed_run if chunk == 2 else recovery._write_first_chunk_failed_run

    def write(tmp):
        with patch.object(recovery, "SOURCE", source):
            return writer(tmp)
    return write


class LegacyCheckpointDepthTests(unittest.TestCase):
    """#2713 item 1 and #2776: no guessed depth on a legacy continuation chunk."""

    def _post(self, writer, route, payload):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = writer(tmp)
            checkpoint_path = three_pass_checkpoint_path(script_path)
            before = Path(checkpoint_path).read_bytes()
            manifest_before = Path(tp.three_pass_manifest_path(script_path)).read_bytes()
            app = FastAPI()
            app.include_router(script.router)
            app.add_exception_handler(core.AppError, core.handle_app_error)
            with patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", script_path), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", os.path.join(tmp, "config.json")), \
                    patch.dict(script.process_state["script"], running=False), \
                    TestClient(app) as client:
                response = client.post(route, json=payload)
            after = Path(checkpoint_path).read_bytes()
            manifest_after = Path(tp.three_pass_manifest_path(script_path)).read_bytes()
            return response, before == after and manifest_before == manifest_after, json.loads(after)

    def _assert_depth_refused(self, response, unchanged):
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual({"detail": DEPTH_MESSAGE, "message_key": DEPTH_KEY}, response.json())
        self.assertTrue(unchanged, "the refused checkpoint and manifest must stay byte-identical")

    def test_skip_refuses_every_continuation_shape(self):
        for label, source in CONTINUATIONS.items():
            with self.subTest(source=label):
                response, unchanged, _ = self._post(
                    _legacy_writer(source), "/api/generate_script/skip", {"chunk": 2})
                self._assert_depth_refused(response, unchanged)

    def test_paste_refuses_truthful_and_wrong_rows_alike(self):
        # The gate cannot judge either reading without the depth, so the
        # truthful rows are refused too: the user regenerates the chunk.
        truthful = [{"type": "SPOKEN", "text": "and that was all,"},
                    {"type": "NARRATOR", "text": "she said. He left."}]
        narrated = [{"type": "NARRATOR", "text": CONTINUATIONS["curly, no later quote"]}]
        for rows in (truthful, narrated):
            with self.subTest(rows=rows):
                response, unchanged, _ = self._post(
                    _legacy_writer(CONTINUATIONS["curly, no later quote"]),
                    "/api/generate_script/inject", {"chunk": 2, "entries": rows})
                self._assert_depth_refused(response, unchanged)

    def test_a_chunk_without_quotes_is_refused_too(self):
        # The depth is unknown whatever the chunk holds: an earlier chunk may
        # have opened a speech that runs through all of this one.
        source = "He waited by the door for an hour and then he left the house."
        response, unchanged, _ = self._post(
            _legacy_writer(source), "/api/generate_script/inject",
            {"chunk": 2, "entries": [{"type": "NARRATOR", "text": source}]})
        self._assert_depth_refused(response, unchanged)

    def test_the_first_chunk_has_a_known_depth(self):
        # No chunk comes before chunk 1, so it opens outside any quotation.
        source = CONTINUATIONS["curly, later quote"].replace("and that was all,” ", "")
        rows = [{"type": "NARRATOR", "text": "she said. He left."},
                {"type": "SPOKEN", "text": "Fine,"}, {"type": "NARRATOR", "text": "he said."}]
        response, _, checkpoint = self._post(
            _legacy_writer(source, chunk=1), "/api/generate_script/skip", {"chunk": 1})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(rows, checkpoint["segmented"])
        response, _, checkpoint = self._post(
            _legacy_writer(source, chunk=1), "/api/generate_script/inject", {"chunk": 1, "entries": rows})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(rows, checkpoint["segmented"])

    def test_legacy_chunk_one_cannot_inherit_auto_exemptions(self):
        source = "She sang “Fall down, fall down . . . “\n\nThe lights went down."
        narrated = [{"type": "NARRATOR", "text": text} for text in
                    ("She sang", "Fall down, fall down . . .", "The lights went down.")]
        for mode in ("quotes", "llm"):
            for later in ("", "\n\n“We close at ten,” Mara said."):
                with self.subTest(mode=mode, later=later):
                    def write(tmp):
                        path = _legacy_writer(source + later, chunk=1)(tmp)
                        config = Path(tmp) / "config.json"
                        data = json.loads(config.read_text(encoding="utf-8"))
                        data["generation"]["three_pass_segmentation"] = mode
                        config.write_text(json.dumps(data), encoding="utf-8")
                        return path

                    rows = narrated + ([{"type": "SPOKEN", "text": "We close at ten,"},
                                        {"type": "NARRATOR", "text": "Mara said."}] if later else [])
                    response, unchanged, _ = self._post(
                        write, "/api/generate_script/inject", {"chunk": 1, "entries": rows})
                    self.assertEqual(422, response.status_code, response.text)
                    self.assertEqual([2, 3], [f["entry_number"] for f in response.json()["detail"]["findings"]])
                    self.assertTrue(unchanged)

    def test_the_refusal_is_translated(self):
        for locale in ("en", "ja", "es-419", "zh-CN"):
            with self.subTest(locale=locale):
                catalog = json.loads((Path(__file__).parent.parent / "static" / "i18n"
                                      / f"ui.{locale}.json").read_text(encoding="utf-8"))
                self.assertTrue(catalog.get(DEPTH_KEY))
                if locale == "en":
                    self.assertEqual(DEPTH_MESSAGE, catalog[DEPTH_KEY])
                else:
                    self.assertNotEqual(DEPTH_MESSAGE, catalog[DEPTH_KEY])


class _FailedSegment:
    """Fail Pass 1 through the real worker on a modern (receipt) checkpoint."""

    def _failed_segment(self, source, *, off=(), chunk_size=None, fail_when=None):
        case = {"case": "issue-2713", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        config = _config(force_segment_llm=True, custom_chunk=chunk_size)
        for control in off:
            config["generation"][control] = False
        harness = _Harness(case, config=config, source_text=source)
        self.addCleanup(harness.close)
        command, *_ = harness.admit()
        if fail_when is None:
            factory = _factory({}, fail=("segment", "attribute", "instruct"))
        else:
            real_pick = matrix._pick

            def pick(tag, payloads, fail, calls, text=""):
                if tag == "segment" and fail_when in text:
                    raise RuntimeError("deterministic failure: segment")
                return real_pick(tag, payloads, fail, calls, text)
            factory = _factory({}, fail=("attribute", "instruct"))
            patcher = patch.object(matrix, "_pick", side_effect=pick)
            patcher.start()
            self.addCleanup(patcher.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            harness.worker(command, factory, policy="fail")
        path = Path(three_pass_checkpoint_path(str(harness.script_path)))
        checkpoint = json.loads(path.read_text())
        self.assertEqual("segment", checkpoint["failed"]["pass"])
        return harness, path, checkpoint

    def _inject(self, harness, checkpoint, rows):
        return harness.api("post", "/api/generate_script/inject",
                           {"chunk": checkpoint["failed"]["chunk"], "entries": rows})

    def _skip(self, harness, checkpoint):
        return harness.api("post", "/api/generate_script/skip", {"chunk": checkpoint["failed"]["chunk"]})


class CarriedDepthPasteTests(_FailedSegment, unittest.TestCase):
    """#2713 item 5: a paste is checked at the depth the run carried.

    With both quote controls on, generation saves the marks' split itself, so
    a chunk waits for recovery only with one control off. Each control then
    checks one side: the speech's tail as SPOKEN is not narration, and as
    NARRATOR it is not speech. Read alone, the chunk got both wrong."""

    def _continuation(self, tail, off):
        opener = "“" if "”" in tail else '"'
        harness, path, checkpoint = self._failed_segment(
            LEAD.format(opener=opener) + " " + tail, off=(off,), chunk_size=520, fail_when="that was all")
        self.assertEqual(3, checkpoint["failed"]["chunk"])
        self.assertEqual("and the church, " + tail, checkpoint["failed"]["source"])
        return harness, path, checkpoint

    @staticmethod
    def _rows(tail):
        truthful = [{"type": "SPOKEN", "text": SPEECH_TAIL},
                    {"type": "NARRATOR", "text": "she said. He left."}]
        # The wrong reading, with the closer kept and with it dropped.
        closer = "”" if "”" in tail else '"'
        narrated = [[{"type": "NARRATOR", "text": SPEECH_TAIL + mark + " she said. He left."}]
                    for mark in (closer, "")]
        if tail.split("He left.")[1].strip():
            later = [{"type": "SPOKEN", "text": "Fine,"}, {"type": "NARRATOR", "text": "he said."}]
            truthful, narrated = truthful + later, [rows + later for rows in narrated]
        return truthful, narrated

    def _assert_saved(self, harness, path, checkpoint, rows):
        response = self._inject(harness, checkpoint, rows)
        self.assertEqual(200, response.status_code, response.text)
        after = json.loads(path.read_text())
        self.assertEqual(rows, after["segmented"][len(checkpoint["segmented"]):])
        self.assertIsNone(after["failed"])

    def test_a_cut_inside_speech_is_not_an_unpaired_stretch(self):
        source = LEAD.format(opener="“").split(". ", 1)[1] + " " + CONTINUATIONS["curly, no later quote"]
        harness, path, checkpoint = self._failed_segment(
            source, chunk_size=520, off=("three_pass_unquoted_must_be_narrator",))
        chunk = checkpoint["failed"]["source"]
        self.assertEqual(1, checkpoint["failed"]["chunk"])
        self.assertTrue(chunk.startswith("“"))
        self.assertNotIn("”", chunk)
        self.assertIn("”", source[len(chunk):])
        before = harness.snapshot()
        response = self._inject(harness, checkpoint, [{"type": "NARRATOR", "text": chunk[1:]}])
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(["quote_region_misclassified"],
                         [finding["code"] for finding in response.json()["detail"]["findings"]])
        self.assertEqual(before, harness.snapshot())
        self._assert_saved(harness, path, checkpoint, [{"type": "SPOKEN", "text": chunk[1:]}])

    def test_the_truthful_rows_pass(self):
        for label, tail in CONTINUATIONS.items():
            for off in ("three_pass_quoted_must_be_spoken", "three_pass_unquoted_must_be_narrator"):
                with self.subTest(source=label, off=off):
                    truthful, _ = self._rows(tail)
                    self._assert_saved(*self._continuation(tail, off), truthful)

    def test_the_speech_tail_as_narration_is_refused(self):
        for label, tail in CONTINUATIONS.items():
            truthful, narrated = self._rows(tail)
            for rows in narrated:
                with self.subTest(source=label, rows=rows):
                    harness, path, checkpoint = self._continuation(tail, "three_pass_unquoted_must_be_narrator")
                    token = script.get_script_recovery_token(checkpoint)
                    response = self._inject(harness, checkpoint, rows)
                    self.assertEqual(422, response.status_code, response.text)
                    codes = {finding["code"] for finding in response.json()["detail"]["findings"]}
                    self.assertTrue(codes)
                    self.assertLessEqual(codes, {"crosses_quote_boundary", "mixed_quote_region",
                                                 "quote_region_misclassified"})
                    after = json.loads(path.read_text())
                    self.assertEqual(token, script.get_script_recovery_token(after))
                    self.assertEqual(checkpoint["segmented"], after["segmented"])
                    # The refusal leaves the chunk open for the truthful paste.
                    self._assert_saved(harness, path, checkpoint, truthful)


class SkipGateOrderTests(_FailedSegment, unittest.TestCase):
    """#2713 items 2 and 3: which refusal Skip reports, and in what words."""

    def test_a_split_the_gate_refuses_keeps_the_gate_refusal(self):
        # The marks leave this split unvouched (the closer has no opener) and
        # the gate refuses it as well. The gate's own findings and message
        # come back, as they did before Skip learned to refuse unvouched
        # splits: that check runs only after the gate passes.
        source = "'and that was all,” she said. He left. «Stop»"
        analysis = analyze_outer_quote_regions(source)
        self.assertTrue(tp.is_marks_split_unvouched(analysis))
        rows = [{"type": row["type"], "text": row["text"].strip()}
                for row in analysis["regions"] if row.get("text", "").strip()]
        gate = validate_segment_quality(source, rows)
        self.assertFalse(gate["passed"])
        harness, path, checkpoint = self._failed_segment(source)
        token = script.get_script_recovery_token(checkpoint)
        response = self._skip(harness, checkpoint)
        self.assertEqual(422, response.status_code, response.text)
        detail = response.json()["detail"]
        self.assertEqual("Even the deterministic split does not pass the fidelity gate; "
                         "paste a segmentation by hand.", detail["message"])
        self.assertEqual(gate["findings"], detail["findings"])
        self.assertNotIn("unvouched_quote_split", [finding["code"] for finding in detail["findings"]])
        self.assertEqual(token, script.get_script_recovery_token(json.loads(path.read_text())))

    def test_an_unvouched_split_names_the_marks_not_the_gate(self):
        harness, _path, checkpoint = self._failed_segment("‘He said “run”,’ she said. ‘Then go,’ he said.")
        response = self._skip(harness, checkpoint)
        self.assertEqual(422, response.status_code, response.text)
        detail = response.json()["detail"]
        self.assertEqual("The quote marks do not settle which text is speech; "
                         "paste a segmentation by hand.", detail["message"])
        self.assertEqual(UNVOUCHED, detail["findings"])


class MixedConventionRecoveryTests(_FailedSegment, unittest.TestCase):
    """#2446: the three mixed-convention shapes, through the recovery routes."""

    def _assert_refused(self, harness, path, checkpoint, response):
        self.assertEqual(422, response.status_code, response.text)
        after = json.loads(path.read_text())
        self.assertEqual(script.get_script_recovery_token(checkpoint), script.get_script_recovery_token(after))
        self.assertEqual("segment_failed", after["stage"])
        return response.json()["detail"]["findings"]

    def test_british_sibling_is_never_saved_as_the_forced_split(self):
        # Shape 1 with both single-quote conventions, the whole paragraph pair
        # and the chunk cut at the end of the second speech's words.
        for outer, close, inner, end in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            source = (f"{outer}He told “go” to the dogs{close} {inner}walk “now”{end} is the order"
                      f"\n\n{outer}and he said “stop”,{close} she said.")
            cut = source[:source.rindex(close)]
            for chunk in (source, cut):
                with self.subTest(chunk=chunk):
                    analysis = analyze_outer_quote_regions(chunk)
                    for mode in ("auto", "lexical"):
                        with contextlib.redirect_stdout(io.StringIO()):
                            self.assertEqual((None, None), tp.quote_regions_decision(mode, chunk, analysis))
                    with contextlib.redirect_stdout(io.StringIO()):
                        forced, resolution = tp.quote_regions_decision("quotes", chunk, analysis)
                    self.assertEqual("quote_forced", resolution)
                    harness, path, checkpoint = self._failed_segment(chunk)
                    self.assertEqual(chunk, checkpoint["failed"]["source"])
                    findings = self._assert_refused(harness, path, checkpoint, self._skip(harness, checkpoint))
                    self.assertEqual(["mixed_quote_region"], [finding["code"] for finding in findings])
                    pasted = [{"type": row["type"], "text": row["text"]} for row in forced]
                    self._assert_refused(harness, path, checkpoint, self._inject(harness, checkpoint, pasted))

    def test_later_same_convention_closer_saves_only_the_two_row_reading(self):
        # Shape 2: `quotes` once certified a wider span ending at `boys’`.
        source = "‘Yes’ she said, holding up 'Exhibit “A”' to the jurors’ faces and the boys’ toys."
        report = "she said, holding up 'Exhibit “A”' to the jurors’ faces and the boys’ toys."
        analysis = analyze_outer_quote_regions(source)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual((None, None), tp.quote_regions_decision("auto", source, analysis))
        wider = [{"type": "SPOKEN", "text": "Yes’ she said, holding up 'Exhibit “A”' to the jurors’ faces and the boys"},
                 {"type": "NARRATOR", "text": "toys."}]
        harness, path, checkpoint = self._failed_segment(source)
        findings = self._assert_refused(harness, path, checkpoint, self._inject(harness, checkpoint, wider))
        self.assertIn("quote_region_misclassified", [finding["code"] for finding in findings])
        rows = [{"type": "SPOKEN", "text": "Yes"}, {"type": "NARRATOR", "text": report}]
        response = self._inject(harness, checkpoint, rows)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(rows, json.loads(path.read_text())["segmented"])

    def test_yes_family_truthful_rows_pass(self):
        # Shape 3: the truthful rows were refused on every tree before.
        source = "‘Yes’ she said, holding up 'Exhibit “A”' to the jurors’ faces."
        rows = [{"type": "SPOKEN", "text": "Yes"},
                {"type": "NARRATOR", "text": "she said, holding up 'Exhibit “A”' to the jurors’ faces."}]
        analysis = analyze_outer_quote_regions(source)
        for supplied in (None, analysis):
            self.assertTrue(validate_segment_quality(source, rows, supplied)["passed"])
        harness, path, checkpoint = self._failed_segment(source)
        response = self._inject(harness, checkpoint, rows)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(rows, json.loads(path.read_text())["segmented"])


class DisplayedObjectRepairTests(unittest.TestCase):
    """#2564: native repair keeps a displayed exhibit in its narrator row."""

    SOURCE = "‘Yes’ she said, holding up 'Exhibit “A”' to the jurors’ faces."
    ROWS = [{"type": "SPOKEN", "text": "Yes"},
            {"type": "NARRATOR", "text": "she said, holding up 'Exhibit “A”' to the jurors’ faces."}]

    def _segment(self):
        params = LLMGenParams(max_tokens=4096, hard_max_tokens=16384, temperature=0,
                              structured_output="off", segmentation="llm",
                              segment_system_prompt="Segment.", segment_user_prompt_template="{chunk}")

        def create(**_kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(self.ROWS, ensure_ascii=False)),
                finish_reason="stop")], usage=None)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as logs, \
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=os.path.join(logs, "responses.log")), \
                contextlib.redirect_stdout(io.StringIO()):
            return sylphiette_segment_step._call_segment(client, "fixture", self.SOURCE, "Segment.", self.SOURCE, params,
                                    "SEGMENT", 0, None, quote_analysis=analyze_outer_quote_regions(self.SOURCE))

    def test_the_exhibit_label_stays_in_the_narrator_row(self):
        self.assertEqual(self.ROWS, self._segment())

    def test_without_the_guard_the_repair_splits_the_label(self):
        # The test above fails without `is_displayed_object_narrator_row`:
        # the repair splits `A` out as speech and the gate refuses the rows.
        with patch_family(THREE_PASS_FAMILY, "is_displayed_object_narrator_row", return_value=False):
            self.assertNotEqual(self.ROWS, self._segment())


if __name__ == "__main__":
    unittest.main()
