"""Step 1 Auto must admit the source roles it sends to Pass 2 (#2625)."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import core
import three_pass_generate as worker
from generate_script import LLMGenParams
from routers import script
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads, _prompt_batch

MODIFIER = 'The “weatherproof” crate leaked from every seam.'
FIRST = '“Keep the spare dry,” Tavi said.'
SECOND = 'Nella yelled, ‘Open the west gate!’'
LAST = '“Bring the cart,” Tavi added.'
SOURCE = ' '.join((MODIFIER, FIRST, SECOND, LAST))


def narrator(text):
    return {"type": "NARRATOR", "text": text}


def spoken(text):
    return {"type": "SPOKEN", "text": text}


TRUTH = [narrator(MODIFIER), spoken("Keep the spare dry,"), narrator("Tavi said. Nella yelled,"),
         spoken("Open the west gate!"), spoken("Bring the cart,"), narrator("Tavi added.")]


class AutoQuoteRoleTests(unittest.TestCase):
    def test_source_roles_and_conventions(self):
        params = LLMGenParams(segmentation="auto")
        for text, rows in (
                (SOURCE, TRUTH),
                (MODIFIER, [narrator(MODIFIER)]),
                (' '.join((FIRST, SECOND)), TRUTH[1:4]),
                (SECOND, [narrator("Nella yelled,"), spoken("Open the west gate!")]),
                ('She inspected the term “North”. “North,” he said.',
                 [narrator('She inspected the term North.'), spoken('North,'), narrator('he said.')]),
                ('Nella cried, \'Don\'t go!\' “Wait!” ‘I can’t!’ Tavi replied.',
                 [narrator('Nella cried,'), spoken("Don't go!"), spoken('Wait!'), spoken('I can’t!'),
                  narrator('Tavi replied.')])):
            with self.subTest(text=text):
                analysis = worker.analyze_outer_quote_regions(text)
                self.assertEqual((None, None), worker.quote_regions_decision("auto", text, analysis))
                self.assertTrue(worker.validate_segment_for_params(text, rows, params, analysis)["passed"])
                wrong = [dict(row) for row in rows]
                wrong[0]["type"] = "SPOKEN" if wrong[0]["type"] == "NARRATOR" else "NARRATOR"
                self.assertFalse(worker.validate_segment_for_params(text, wrong, params, analysis)["passed"])

    def test_only_the_ambiguous_quotation_can_take_either_role(self):
        text = "“Stay,” Tavi said. ‘North!’ “Wait!”"
        for middle in ([narrator("Tavi said. ‘North!’")], [narrator("Tavi said."), spoken("North!")]):
            rows = [spoken("Stay,"), *middle, spoken("Wait!")]
            self.assertEqual((None, None), worker.quote_regions_decision(
                "auto", text, worker.analyze_outer_quote_regions(text)))
            self.assertTrue(worker.validate_segment_for_params(text, rows, LLMGenParams(segmentation="auto"))["passed"])
        for rows in (TRUTH[1:], TRUTH + TRUTH[-1:], TRUTH[:3] + TRUTH[4:5] + TRUTH[3:4] + TRUTH[5:],
                     TRUTH[:3] + [spoken("Open the west gate! Bring the cart,")] + TRUTH[5:],
                     [dict(TRUTH[0], text=MODIFIER.replace("The ", "")), *TRUTH[1:]],
                     [*TRUTH[:3], dict(TRUTH[3], source_label="Tavi"), *TRUTH[4:]]):
            self.assertFalse(worker.validate_segment_for_params(SOURCE, rows, LLMGenParams(segmentation="auto"))["passed"])

    def test_literal_presets_and_resolved_shortcuts(self):
        analysis = worker.analyze_outer_quote_regions(SOURCE)
        for mode in ("quotes", "lexical"):
            self.assertEqual((analysis["regions"], "quote_presegmented"),
                             worker.quote_regions_decision(mode, SOURCE, analysis))
        self.assertEqual((None, None), worker.quote_regions_decision("llm", SOURCE, analysis))
        for text in ('She whispered, “weatherproof” and left.', '“She yelled ‘Go!’ twice,” Tavi said.',
                     "Tavi’s crates aren't dry. “Don’t wait!”", 'The sign read ‘Open the gate!’ ' + FIRST):
            analysis = worker.analyze_outer_quote_regions(text)
            self.assertEqual((analysis["regions"], "quote_presegmented"),
                             worker.quote_regions_decision("auto", text, analysis))

    def test_mixed_completed_chunks_retain_their_source_and_roles(self):
        chunks = ["At noon.", SOURCE, "Dusk fell.", SECOND]
        rows = [narrator("At noon."), *TRUTH, narrator("Dusk fell."),
                narrator("Nella yelled,"), spoken("Open the west gate!")]
        for count, length in ((0, 0), (1, 1), (2, 7), (3, 8), (4, 10)):
            self.assertTrue(worker.is_completed_prefix_matching(
                rows[:length], chunks, count, auto_quote_roles=True))
        for changed in ([*rows[:4], narrator("Open the west gate!"), *rows[5:]],
                        rows[:-1], rows + rows[-1:], [narrator("At moon."), *rows[1:]]):
            self.assertFalse(worker.is_completed_prefix_matching(
                changed, chunks, 4, auto_quote_roles=True))

    def test_admitted_worker_and_pasted_recovery(self):
        harness = _Harness({}, config=_config(custom_prompts=True), source_text=SOURCE)
        self.addCleanup(harness.close)
        command, _, _, receipt = harness.admit()
        params = LLMGenParams(**receipt["spec"]["params"])
        settings = receipt["spec"]["settings"]
        plan = worker.build_three_pass_request_preflight(SOURCE, settings, params.context_length, 1, params=params)
        self.assertEqual(1, plan["segmentation"]["llm_chunks"])
        requests = []
        segment_rows = TRUTH

        def create(**kwargs):
            system, prompt = [message["content"] for message in kwargs["messages"]]
            rows = _prompt_batch(prompt)
            if rows and "type" in rows[0]:
                stage = "attribute"
                answer = [{"n": row["n"], "speaker": ("NELLA" if "west gate" in row["text"] else
                                                      "TAVI" if row["type"] == "SPOKEN" else "NARRATOR")}
                          for row in rows]
            elif rows:
                stage = "instruct"
                answer = [{"n": row["n"], "instruct": "Calm."} for row in rows]
            else:
                stage = "segment"
                answer = segment_rows
            requests.append((stage, system, prompt, rows))
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(answer)), finish_reason="stop")], usage=None)

        def factory(*args, **kwargs):
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        def checkpoint():
            return worker.load_generation_delta_checkpoint(harness.artifact_paths()["checkpoint"])

        # First produce a real failure. The old literal split must not be saved,
        # either by a model retry or by the paste endpoint.
        segment_rows = worker.analyze_outer_quote_regions(SOURCE)["regions"]
        self.assertEqual(1, harness.worker(command, factory))
        self.assertTrue(requests)
        self.assertEqual({"segment"}, {stage for stage, *_ in requests})
        self.assertIn(SOURCE, requests[0][2])
        self.assertIn("override the mechanical quote rule", requests[0][1])
        self.assertEqual("segment_failed", checkpoint()["stage"])
        detail = harness.api("get", "/api/generate_script/recovery/detail")
        self.assertEqual(200, detail.status_code, detail.text)
        self.assertIn("override the mechanical quote rule", detail.json()["prompt"]["system"])
        token = script.get_script_recovery_token(checkpoint())
        before, scheduled, calls = harness.snapshot(), len(harness.scheduled), len(requests)
        api = "/api/generate_script"
        for wrong in (segment_rows, TRUTH[:-1], TRUTH + TRUTH[3:4]):
            response = harness.api("post", api + "/inject", {"chunk": 1, "entries": wrong})
            self.assertEqual(422, response.status_code, response.text)
            self.assertEqual(before, harness.snapshot())
            self.assertEqual(token, script.get_script_recovery_token(checkpoint()))
            self.assertEqual(SOURCE, harness.source.read_text())
            self.assertEqual((scheduled, calls), (len(harness.scheduled), len(requests)))
        response = harness.api("post", api + "/inject", {"chunk": 1, "entries": TRUTH})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(TRUTH, checkpoint()["segmented"])
        self.assertNotEqual(token, script.get_script_recovery_token(checkpoint()))
        response = harness.api("post", api + "/retry", {})
        self.assertEqual(200, response.status_code, response.text)
        requests.clear()
        self.assertEqual(0, harness.worker(harness.scheduled[-1][4], factory))
        self.assertEqual("attribute", requests[0][0])
        self.assertEqual(TRUTH, checkpoint()["segmented"])

        # Start Over asks the model again and its truthful reply survives the
        # native repair and fidelity gate before reaching the attribution request.
        requests.clear()
        segment_rows = TRUTH
        threads = []
        start = core.start_claimed_task_thread

        def start_thread(*args):
            thread = start(*args)
            threads.append(thread)
            return thread

        with patch.object(core, "start_claimed_task_thread", side_effect=start_thread), patch.object(
                script, "run_process", side_effect=lambda cmd, task: harness.worker(cmd, factory)):
            self.assertEqual(200, harness.api("post", api, {"start_over": True}).status_code)
            self.assertEqual(1, len(threads))
            threads[0].join(10)
            self.assertFalse(threads[0].is_alive())
        self.assertEqual(["segment", "attribute", "instruct"], [request[0] for request in requests])
        self.assertEqual(TRUTH, checkpoint()["segmented"])
        self.assertEqual([r["text"] for r in TRUTH if r["type"] == "SPOKEN"],
                         [r["text"] for r in requests[1][3] if r["type"] == "SPOKEN"])
        self.assertEqual(["NARRATOR", "TAVI", "NARRATOR", "NELLA", "TAVI", "NARRATOR"],
                         [r["speaker"] for r in harness.rows()])
        manifest = json.loads(Path(harness.artifact_paths()["manifest"]).read_text())
        self.assertEqual("clean", manifest["chunks"][0]["resolution"])

    def test_sealed_predecessor_keeps_its_resolved_rows(self):
        source = ' '.join((FIRST, SECOND, LAST)).replace('Tavi', 'MIRA')
        old_rows = worker.analyze_outer_quote_regions(source)["regions"]
        harness = _Harness({}, config=_config(custom_prompts=True), source_text=source)
        self.addCleanup(harness.close)
        canonical = script.three_pass_run_spec.canonical_spec
        with patch.object(script.three_pass_run_spec, "canonical_spec", side_effect=lambda **kw: canonical(
                **dict(kw, relocate_source_cuts=worker.EVENT_PHRASE_RANK_CUT_PLAN))):
            command, _, _, receipt = harness.admit()
        settings = dict(receipt["spec"]["settings"], relocate_source_cuts=worker.EVENT_PHRASE_RANK_CUT_PLAN)
        params = LLMGenParams(**receipt["spec"]["params"])
        self.assertEqual([], worker.get_three_pass_planning_entries(source, settings, params)[2])
        self.assertEqual([source], worker.get_three_pass_planning_entries(
            source, dict(settings, relocate_source_cuts=True), params)[2])
        calls = []
        self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=("attribute",), calls=calls),
                                           policy="fail"))
        self.assertNotIn("segment", calls)
        checkpoint_path = harness.artifact_paths()["checkpoint"]
        self.assertEqual(old_rows, worker.load_generation_delta_checkpoint(checkpoint_path)["segmented"])
        response = harness.api("post", "/api/generate_script/retry", {})
        self.assertEqual(200, response.status_code, response.text)
        resumed = script.run_spec_receipt.load_receipt(str(harness.root))
        for key in ("relocate_source_cuts", "chunk_digests", "params"):
            self.assertEqual(receipt["spec"][key], resumed["spec"][key])
        calls.clear()
        self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(_payloads(), calls=calls)))
        self.assertNotIn("segment", calls)
        self.assertEqual(old_rows, worker.load_generation_delta_checkpoint(checkpoint_path)["segmented"])
