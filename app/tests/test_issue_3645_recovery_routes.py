"""The recovery page on a failed run that saved no Step 1 labels (#3645).

Builds from before run receipts could save a checkpoint without labels. Retry,
Generate, a pasted split and Skip must treat such a run as they treat the same
run with its labels: the source and the Step 1 gate decide, not a label.

The book is synthetic. The real routes and the real worker run in-process;
only the model's replies are scripted.
"""
import contextlib
import copy
import io
import json
import unittest
from unittest.mock import patch

import core
import three_pass_generate as tp
from generation_checkpoint_deltas import get_generation_checkpoint_snapshot
from routers import script
from tests.test_issue_3645_3646_checkpoint_markers import (HARBOR, _drop_word, _get_model, _get_without,
                                                           _replace_first, _split, _Stop)
from tests.test_recovery_validation_matrix import _config, _factory, _Harness, _payloads
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY

ROUTES = "/api/generate_script"
# HARBOR's three chunks at half the length. A build of today cuts this book at the same places, but not HARBOR,
# so the cases that start the worker again use HARBOR.
SHORT = "\n\n".join([*HARBOR.split("\n\n")[:40], *HARBOR.split("\n\n")[80:150], *HARBOR.split("\n\n")[-40:]])
SETTLED, ASKED = "quote_presegmented", "clean"
UNLABELLED = ("resolutions", "segment_chunk_counts")
# Rows the Step 1 gate accepted although a word is gone, and rows that match the source exactly.
REPLIES = {"gate rows": _drop_word, "exact rows": None}


def _get_failing_reply(start, edit):
    """Split every chunk but the one that opens with `start`."""
    def reply(rows):
        if rows[0]["text"].startswith(start):
            return [{"type": "NARRATOR", "text": "No."}]
        return edit(rows) if edit else rows
    return reply


class FailedRunTestCase(unittest.TestCase):
    """One failed app run, put back byte for byte before each case."""

    def open_run(self, source=SHORT, config=None):
        if config is None:
            config = _config(custom_chunk=12000 if source == HARBOR else 6000, context=11264)
            config["llm"]["max_output_tokens"] = config["generation"]["max_tokens"] = 8192
        self.source = source
        self.harness = _Harness({}, config=config, source_text=source)
        self.addCleanup(self.harness.close)
        self.output = self.harness.script_path

    def open_failed_run(self, edit=None, source=SHORT):
        """A run the app admitted before receipts. The marks settle chunk 1 and the model fails on chunk 3."""
        self.open_run(source)
        with patch_family(THREE_PASS_FAMILY, "get_fresh_native_cut_plan", return_value=False):
            self.run_worker(self.harness.admit_legacy(), _get_failing_reply("Morning", edit))
        saved = self.keep()
        self.assertEqual(("segment_failed", 2, [SETTLED, ASKED, "fail"]),
                         (saved["stage"], saved["chunks_done"], saved["resolutions"]))
        return saved

    def keep(self):
        """Remember every file the run has now."""
        root = self.harness.root
        self.files = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
        self.manifest = json.loads(self.manifest_path.read_bytes()) if self.manifest_path.exists() else None
        return self.get_saved()

    def put_back(self, checkpoint, manifest=None):
        root = self.harness.root
        for path in [path for path in root.rglob("*") if path.is_file()]:
            path.unlink()
        for name, data in self.files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(data)
        core._task_claims.clear()
        self.checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
        if manifest is not None:
            self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    @property
    def checkpoint_path(self):
        return self.output.with_name(self.output.name + ".threepass_checkpoint.json")

    @property
    def manifest_path(self):
        return self.output.with_name(self.output.name + ".threepass_manifest.json")

    def get_saved(self):
        return get_generation_checkpoint_snapshot(str(self.checkpoint_path))[0]

    def run_worker(self, command, edit=None):
        """-> (the Step 1 chunks sent, exit code or None when stopped in Step 2, what it printed)."""
        sent, log = [], io.StringIO()
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log), contextlib.suppress(_Stop):
            return sent, self.harness.worker(command, lambda *_a, **_k: _get_model(sent, 99, edit)), log.getvalue()
        return sent, None, log.getvalue()

    def call(self, route, payload=None):
        """-> (HTTP status, answer) of one recovery route. Generate has no JSON answer here."""
        core._task_claims.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            if route == "generate":
                try:
                    script.start_script_generation(script.BackgroundTasks(), str(self.harness.source), None)
                except script.HTTPException as refusal:
                    return refusal.status_code, refusal.detail
                return 200, None
            try:
                response = self.harness.api("get" if route.startswith("recovery") else "post",
                                            f"{ROUTES}/{route}", payload)
            except (TypeError, ValueError, AttributeError, LookupError) as crash:
                # The test client raises what the app answers with HTTP 500.
                return 500, repr(crash)
        return response.status_code, response.json()

    def answer(self, route):
        """Paste a good split, or press Skip, for the chunk that failed."""
        failed = self.get_saved()["failed"]
        return self.call(route, {"chunk": failed["chunk"], **(
            {"entries": _split(failed["source"])} if route == "inject" else {})})

    def assert_answer(self, route, status):
        """Press `route` and check its HTTP status. A refusal keeps every byte and starts nothing."""
        before = {path: path.read_bytes() for path in self.harness.root.rglob("*") if path.is_file()}
        launched = len(self.harness.scheduled)
        found, answer = self.answer(route) if route in ("inject", "skip") else self.call(route, {})
        self.assertEqual(status, found, answer)
        if status != 200:
            self.assertEqual(launched, len(self.harness.scheduled))
            for path, data in before.items():
                self.assertEqual(data, path.read_bytes(), path.name)
        return answer

    def assert_resumes_at_the_failed_chunk(self):
        """Run the worker the page just launched: it asks for chunk 3 only and keeps every earlier word."""
        command = self.harness.scheduled[-1][4]
        self.assertIn("--run-spec-receipt", command)
        sent, code, text = self.run_worker(command)
        self.assertIsNone(code, text)
        self.assertEqual(["Morning sunlight"], [chunk[:16] for chunk in sent])
        saved = self.get_saved()
        self.assertEqual(3, saved["chunks_done"])
        words = " ".join(row["text"] for row in saved["segmented"]).split()
        source = self.source.replace('"', "").split()
        # Not assertEqual: its diff of two long lists takes minutes.
        self.assertTrue([word for word in source if word != "quietly"] == [word for word in words if word != "quietly"],
                        "the resumed run lost, moved or repeated source words")
        return saved


class RecoveryWithoutLabelsTests(FailedRunTestCase):
    def test_the_page_shows_the_failed_chunk(self):
        for rows, edit in REPLIES.items():
            saved = self.open_failed_run(edit)
            for label, checkpoint in (("labels", saved), ("no labels", _get_without(saved, "resolutions")),
                                      ("no labels or counts", _get_without(saved, *UNLABELLED))):
                for route in ("recovery", "recovery/detail"):
                    with self.subTest(rows=rows, label=label, route=route):
                        self.put_back(checkpoint)
                        status, answer = self.call(route)
                        self.assertEqual((200, True, "segment", 3), (
                            status, answer.get("recoverable"), answer.get("failed_pass"), answer.get("failed_chunk")))

    def test_retry_and_generate_resume_at_the_failed_chunk(self):
        for rows, edit in REPLIES.items():
            saved = self.open_failed_run(edit, HARBOR)
            for route in ("retry", "generate"):
                for label, checkpoint, kept in (
                        ("labels", _get_without(saved, "segment_chunk_counts"), ASKED),
                        ("no labels", _get_without(saved, "resolutions"), "resumed"),
                        ("no labels or counts", _get_without(saved, *UNLABELLED), "resumed")):
                    with self.subTest(rows=rows, route=route, label=label):
                        self.put_back(checkpoint)
                        status, answer = self.call(route, {})
                        self.assertEqual(200, status, answer)
                        finished = self.assert_resumes_at_the_failed_chunk()
                        self.assertEqual([SETTLED, kept, ASKED], finished["resolutions"])

    def test_a_pasted_split_and_skip_complete_the_labels(self):
        for rows, edit in REPLIES.items():
            saved = self.open_failed_run(edit)
            for route, resolution in (("inject", "manual"), ("skip", "narrated_as_is")):
                for label, checkpoint, kept in (
                        ("labels", _get_without(saved, "segment_chunk_counts"), ASKED),
                        ("no labels", _get_without(saved, "resolutions"), "resumed"),
                        ("no labels or counts", _get_without(saved, *UNLABELLED), "resumed")):
                    with self.subTest(rows=rows, route=route, label=label):
                        self.put_back(checkpoint)
                        status, answer = self.answer(route)
                        self.assertEqual((200, {"accepted": True, "chunk": 3, "chunks_done": 3,
                                                "resolution": resolution}), (status, answer))
                        labels = [SETTLED, kept, resolution]
                        self.assertEqual(labels, self.get_saved()["resolutions"])
                        manifest = json.loads(self.manifest_path.read_bytes())
                        self.assertEqual(labels, [row["resolution"] for row in manifest["chunks"]])
                        # Every chunk counts towards the progress shown, not only the labelled ones.
                        self.assertEqual(len(self.source.split()), manifest["progress"]["source_words_completed"])
                        # The run goes on to Step 2 without asking for any chunk again.
                        self.assertEqual((200, None), self.call("generate"))
                        sent, code, text = self.run_worker(self.harness.scheduled[-1][4])
                        self.assertEqual(([], None), (sent, code), text)

    def test_a_second_press_after_an_early_stop_resumes(self):
        # The first press writes a receipt that pins the old file. The worker can
        # stop before its first save, so the next press meets both.
        saved = _get_without(self.open_failed_run(_drop_word, HARBOR), *UNLABELLED)
        for second in ("retry", "generate"):
            for claim in ("a", "b"):
                with self.subTest(second=second, claim=claim):
                    self.put_back(saved)
                    self.assertEqual(200, self.call("retry", {})[0])
                    self.assertIn("--run-spec-receipt", self.harness.scheduled[-1][4])
                    self.assertEqual(200, self.call("recovery")[0])

                    def reserve(*_args, claim_id=claim * 32, **_kwargs):
                        core._task_claims["script"] = {"id": claim_id, "phase": "pending"}
                        return claim_id

                    with patch_family(SCRIPT_ROUTER_FAMILY, "reserve_background_task", side_effect=reserve):
                        status, answer = self.call(second, {})
                    self.assertEqual(200, status, answer)
                    self.assertEqual([SETTLED, "resumed", ASKED],
                                     self.assert_resumes_at_the_failed_chunk()["resolutions"])

    def test_damage_gets_the_same_answer_with_and_without_labels(self):
        chunk = tp.split_into_chunk_records(SHORT, max_size=6000)[0]["text"]
        invented = [{"type": "NARRATOR", "text": "A dragon burned every ship in the harbor that night."}]
        for name, edit in REPLIES.items():
            saved = self.open_failed_run(edit)
            rows, first = saved["segmented"], saved["segment_chunk_counts"][0]
            joined = {"type": "NARRATOR", "text": " ".join(row["text"] for row in rows[:first])}
            for damage, changed, status in (
                    ("none", rows, 200),
                    # A missing label cannot let a row join settled speech to narration (#4321).
                    ("settled rows joined", [joined, *rows[first:]], 409),
                    ("settled rows joined, marks kept", [{"type": "NARRATOR", "text": chunk}, *rows[first:]], 409),
                    # Before the added-run check, a chunk of 70 sentences allowed this much.
                    ("a sentence added", [*rows, *invented], 200),
                    ("two sentences added", [*rows, *invented * 2], 200),
                    ("twenty sentences added", [*rows, *invented * 20], 409),
                    ("a settled word lost", _replace_first(rows, "Clara checked", "Clara"), 409),
                    ("speech called narration", [dict(row, type="NARRATOR") if index == 1 else row
                                                 for index, row in enumerate(rows)], 409),
                    ("the model's chunk is missing", rows[:first], 409)):
                # The manifest tells the same lie, so only the content check can object.
                manifest = copy.deepcopy(self.manifest)
                manifest["progress"]["segmented_entries"] = len(changed)
                routes = ("retry", "recovery", "generate", "inject") if damage == "a settled word lost" else ("retry",)
                for label, dropped in (("labels", UNLABELLED[1:]), ("no labels", UNLABELLED)):
                    for route in routes:
                        with self.subTest(rows=name, damage=damage, label=label, route=route):
                            candidate = _get_without(dict(saved, segmented=changed), *dropped)
                            if damage in ("a sentence added", "two sentences added"):
                                self.put_back(candidate, manifest)
                                self.assert_answer(route, 409)
                                candidate = _get_without(candidate, "step1_reading")
                            self.put_back(candidate, manifest)
                            self.assert_answer(route, status)

    def test_saved_labels_that_are_wrong_keep_refusing(self):
        for name, edit in REPLIES.items():
            saved = _get_without(self.open_failed_run(edit), "segment_chunk_counts")
            for labels in ([], None, "clean", 7, {"0": ASKED}, {SETTLED: 1, ASKED: 1, "fail": 1}, [SETTLED],
                           [SETTLED, ASKED], [ASKED, ASKED, "fail"], ["quote_forced", ASKED, "fail"],
                           [SETTLED, SETTLED, "fail"], ["resumed", "resumed", "fail"], [None, ASKED, "fail"],
                           [SETTLED, None, "fail"], [SETTLED, ASKED, "fail", ASKED]):
                for route in ("retry", "recovery", "generate", "inject") if labels in ([], 7) else ("retry",):
                    with self.subTest(rows=name, labels=labels, route=route):
                        self.put_back(dict(saved, resolutions=labels))
                        self.assert_answer(route, 409)

    def test_wrong_labels_refuse_when_the_manifest_repeats_them(self):
        # Only the content check can object here. Rows that match the source exactly prove themselves, as before.
        for name, edit in REPLIES.items():
            saved = _get_without(self.open_failed_run(edit), "segment_chunk_counts")
            for labels in ([SETTLED, ASKED, "fail"], [ASKED, ASKED, "fail"], ["quote_forced", ASKED, "fail"],
                           [SETTLED, SETTLED, "fail"], ["resumed", "resumed", "fail"]):
                with self.subTest(rows=name, labels=labels):
                    self.put_back(dict(saved, resolutions=labels), dict(self.manifest, chunks=[
                        dict(row, resolution=label)
                        for row, label in zip(self.manifest["chunks"], labels, strict=True)]))
                    self.assert_answer("retry", 200 if name == "exact rows" or labels[:2] == [SETTLED, ASKED] else 409)

    def test_the_manifest_must_still_agree_with_what_is_known(self):
        saved = _get_without(self.open_failed_run(_drop_word), *UNLABELLED)
        good = self.manifest["chunks"]
        self.assertEqual([SETTLED, ASKED, "fail"], [row["resolution"] for row in good])

        def relabel(index, label):
            return [dict(row, resolution=label) if position == index else row for position, row in enumerate(good)]

        for label, chunks, status in (
                ("as saved", good, 200), ("nothing judged yet", [dict(row, resolution="pending") for row in good], 200),
                ("no list", None, 200), ("the model's chunk under another label", relabel(1, "near_miss"), 200),
                ("no rows", [], 409), ("a row short", good[:2], 409), ("a row over", [*good, good[-1]], 409),
                ("a row that is text", [*good[:2], "fail"], 409), ("a null row", [None, *good[1:]], 409),
                ("the settled chunk as clean", relabel(0, ASKED), 409),
                ("the settled chunk under another mark", relabel(0, "quote_forced"), 409),
                ("the settled chunk unlabelled", [{"index": 1}, *good[1:]], 409),
                ("the failed chunk as clean", relabel(2, ASKED), 409)):
            for route in ("retry", "inject") if label == "the settled chunk as clean" else ("retry",):
                with self.subTest(label=label, route=route):
                    self.put_back(saved, dict(self.manifest, chunks=chunks))
                    self.assert_answer(route, status)

    def test_a_run_with_a_receipt_still_refuses_missing_labels(self):
        # A run with a receipt always saves its labels, so their absence is damage.
        self.open_run()
        self.run_worker(self.harness.admit()[0], _get_failing_reply("Morning", _drop_word))
        saved = self.keep()
        self.assertEqual(("segment_failed", [SETTLED, ASKED, "fail"]), (saved["stage"], saved["resolutions"]))
        self.assertIn(tp.CHECKPOINT_DIGEST, saved)
        for label, checkpoint, status in (
                ("labels", saved, 200), ("no labels", _get_without(saved, "resolutions"), 409),
                ("no labels or counts", _get_without(saved, *UNLABELLED), 409),
                ("no labels or digest", _get_without(saved, "resolutions", tp.CHECKPOINT_DIGEST), 409)):
            for route in ("recovery", "retry", "generate", "inject"):
                with self.subTest(label=label, route=route):
                    self.put_back(checkpoint)
                    self.assert_answer(route, status)

    def test_a_failure_on_the_first_chunk_recovers_too(self):
        # Nothing is finished, so the failure is the only thing the run could label.
        self.open_run("\n\n".join(SHORT.split("\n\n")[40:]))
        with patch_family(THREE_PASS_FAMILY, "get_fresh_native_cut_plan", return_value=False):
            self.run_worker(self.harness.admit_legacy(), _get_failing_reply("The cold sea breeze", None))
        saved = self.keep()
        self.assertEqual(("segment_failed", 0, ["fail"]), (saved["stage"], saved["chunks_done"], saved["resolutions"]))
        for label, checkpoint, status in (
                ("labels", saved, 200), ("no labels", _get_without(saved, *UNLABELLED), 200),
                ("an empty list", dict(saved, resolutions=[]), 409)):
            for route in ("recovery", "retry", "generate", "inject", "skip"):
                with self.subTest(label=label, route=route):
                    self.put_back(checkpoint)
                    self.assert_answer(route, status)
                    if status == 200 and route in ("inject", "skip"):
                        self.assertEqual(["manual" if route == "inject" else "narrated_as_is"],
                                         self.get_saved()["resolutions"])

    def test_a_failure_in_a_later_step_recovers_too(self):
        chunk = tp.split_into_chunk_records(SHORT, max_size=6000)[1]["text"]
        replies = dict(_payloads(), segment_by_source={chunk: _drop_word(_split(chunk))})
        for step in ("attribute", "instruct"):
            self.open_run()
            with patch_family(THREE_PASS_FAMILY, "get_fresh_native_cut_plan", return_value=False), \
                    patch("tests.test_recovery_validation_matrix._speaker_for",
                          lambda row: "NARRATOR" if row["type"] == "NARRATOR" else "THOMAS"), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(1, self.harness.worker(
                    self.harness.admit_legacy(), _factory(replies, fail=(step,)), policy="fail"))
            saved = self.keep()
            self.assertEqual((f"{step}_failed", [SETTLED, ASKED, ASKED]), (saved["stage"], saved["resolutions"]))
            unlabelled = _get_without(saved, *UNLABELLED)
            for route in ("recovery", "retry", "generate"):
                with self.subTest(step=step, route=route):
                    self.put_back(unlabelled)
                    self.assert_answer(route, 200)
            answers = [{"n": n, "speaker": "NARRATOR" if row["type"] == "NARRATOR" else "THOMAS"}
                       if step == "attribute" else {"n": n, "instruct": "Neutral."}
                       for n, row in enumerate(saved["failed"]["entries"])]
            for route, payload in (("inject", {"entries": answers}), ("skip", {})):
                with self.subTest(step=step, route=route):
                    self.put_back(unlabelled)
                    status, answer = self.call(route, payload)
                    self.assertEqual((200, True), (status, answer.get("accepted")), answer)
                    self.assertEqual([SETTLED, "resumed", "resumed"], self.get_saved()["resolutions"])
                    self.assertEqual(200, self.call("generate")[0])
            for labels in ([], [ASKED] * 3):
                with self.subTest(step=step, labels=labels):
                    self.put_back(dict(unlabelled, resolutions=labels))
                    self.assert_answer("retry", 409)

    def test_a_boundary_that_splits_a_destination_is_still_named(self):
        # The saved boundary falls inside "Rev. Reed". The user must hear that,
        # not that the progress cannot be verified.
        left = "Her badge read Rev. Reed. " + (
            "The cold sea breeze moved quietly over the dry timber docks along the eastern shore. " * 60
        ) + "She ran past the Rev."
        source = left + " Reed. The fox came back over the old stone bridge."
        chunk = tp.split_into_chunk_records(source, max_size=len(left))[0]["text"]
        save = tp._save_three_pass_checkpoint

        def stop_after_the_first_chunk(*args, **kwargs):
            save(*args, **kwargs)
            if args[2] == "segment" and args[4] == 1:
                raise _Stop

        for name, edit in REPLIES.items():
            rows = _split(chunk)
            replies = dict(_payloads(), segment_by_source={chunk: edit(rows) if edit else rows})
            self.open_run(source=source, config=_config(custom_chunk=len(left), force_segment_llm=True))
            with patch_family(THREE_PASS_FAMILY, "get_admitted_segment_cut", return_value=None), \
                    patch_family(THREE_PASS_FAMILY, "get_fresh_native_cut_plan", return_value=False), \
                    patch.object(tp, "_save_three_pass_checkpoint", stop_after_the_first_chunk), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(_Stop):
                self.harness.worker(self.harness.admit_legacy(), _factory(replies))
            saved = self.keep()
            self.assertEqual((1, [ASKED]), (saved["chunks_done"], saved["resolutions"]))
            for label, checkpoint in (("labels", saved), ("no labels", _get_without(saved, *UNLABELLED))):
                with self.subTest(rows=name, label=label):
                    self.put_back(checkpoint)
                    answer = self.assert_answer("recovery", 200)
                    self.assertEqual((True, "safety.generation.recovery_source_cut"),
                                     (answer.get("start_over_required"), answer.get("message_key")))
                    self.assertIn("splits a destination", str(self.assert_answer("retry", 409)))


if __name__ == "__main__":
    unittest.main()
