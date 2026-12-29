"""A saved run whose fingerprint or size estimate this build cannot read (#3645, #3646).

Such a file may hold work on this book, so no run may write over it. Every
route refuses, keeps every byte, names the file and says how to begin again.
A readable save from another job still starts over.

The books are synthetic. The real worker, command line, batch routes and app
admission run in-process; only the model's replies are scripted.
"""
import contextlib
import io
import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import core
import three_pass_generate as tp
from review_startup import get_path_free_text
from routers import script
from sylphiette_segment_cut_plan import get_start_over_advice
from tests import hypothesis_profile  # noqa: F401
from tests.test_issue_3645_3646_checkpoint_markers import (GATES, HARBOR, NATIVE, SavedRunTestCase, _get_marked,
                                                           _get_model, _get_params, _Stop)
from tests.test_recovery_validation_matrix import _config, _Harness
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY

HASH = "a" * 64
ABSENT = object()
ESTIMATE = tp.OUTPUT_ESTIMATE_KEY


def _with(**changes):
    """-> an edit that sets these fingerprint fields; ABSENT removes one."""
    return lambda saved: {key: value for key, value in {**saved, **changes}.items() if value is not ABSENT}


def _first_build(**changes):
    """The builds of 2026-07-21 05:09 to 16:30 saved a chunk size and no settings hash."""
    return lambda saved: _with(**changes)({
        "source_sha256": saved["source_sha256"], "model_name": saved["model_name"], "chunk_size": 6000,
        "pipeline": "three_pass"})


DAMAGED = {
    "no fingerprint": lambda _: ABSENT, "null": lambda _: None, "text": lambda _: "old", "list": lambda _: ["old"],
    "number": lambda _: 7, "empty": lambda _: {}, "only a settings field": lambda _: {"settings": "different"},
    "no pipeline": _with(pipeline=ABSENT), "another pipeline": _with(pipeline="one_pass"),
    "no source": _with(source_sha256=ABSENT), "null source": _with(source_sha256=None),
    "short source": _with(source_sha256=HASH[:63]), "upper-case source": _with(source_sha256=HASH.upper()),
    "source and a newline": _with(source_sha256=HASH + "\n"), "source in a list": _with(source_sha256=[HASH]),
    "no source, unknown plan": _with(source_sha256=ABSENT, native_cut_plan="future_v9"),
    "no settings": _with(settings_sha256=ABSENT), "null settings": _with(settings_sha256=None),
    "short settings": _with(settings_sha256=HASH[:40]), "number settings": _with(settings_sha256=5),
    "no model": _with(model_name=ABSENT), "number model": _with(model_name=3),
    "text binding": _with(model_binding="x"), "list binding": _with(model_binding=[]),
    "null binding": _with(model_binding=None),
    "number parser": _with(auto_quote_parser=3), "null parser": _with(auto_quote_parser=None),
    "null in a field from a later build": _with(later_field=None),
    "null cut plan": _with(native_cut_plan=ABSENT, auto_quote_policy=ABSENT, relocate_source_cuts=None),
    "unknown estimate": _with(**{ESTIMATE: "unspaced_v9"}), "null estimate": _with(**{ESTIMATE: None}),
    "empty estimate": _with(**{ESTIMATE: ""}), "number estimate": _with(**{ESTIMATE: 1}),
    "list estimate": _with(**{ESTIMATE: ["unspaced_v1"]}),
    "first build, no chunk size": _first_build(chunk_size=ABSENT),
    "first build, text chunk size": _first_build(chunk_size="6000"),
    "first build, true as chunk size": _first_build(chunk_size=True),
    "first build, short settings": _first_build(settings_sha256=HASH[:40]),
    "first build, no source": _first_build(source_sha256=ABSENT),
}
OTHER_JOBS = {
    "other settings": _with(settings_sha256=HASH), "another model": _with(model_name="another", settings_sha256=HASH),
    "no model name": _with(model_name=None), "an empty model name": _with(model_name=""),
    "a failover model": _with(
        model_binding={"primary_model": "fixture", "failover_model": "b", "failover_used": False}),
    "another parser": _with(auto_quote_parser="spacy==0.0"), "a field from a later build": _with(later_field="v9"),
    "a known estimate": _with(**{ESTIMATE: tp.UNSPACED_OUTPUT_ESTIMATE}),
    "another source": _with(source_sha256=HASH),
}
# Auto, an explicit output and a batch have always refused these. They are not damage, so the other routes start over.
STRICT_READER_ONLY = {
    "first build": _first_build(), "another source, first build": _first_build(source_sha256=HASH),
    "another source, no settings": _with(source_sha256=HASH, settings_sha256=ABSENT)}
OTHER_DAMAGED_SOURCE = {
    "another source, unknown estimate": _with(source_sha256=HASH, **{ESTIMATE: "unspaced_v9"}),
    "another source, no model": _with(source_sha256=HASH, model_name=ABSENT, model_binding=7)}
# Routes that share a reader with a fully tested one get one shape of each kind.
ONE_OF_EACH = ("no fingerprint", "empty", "no source", "no settings", "no model", "text binding",
               "unknown estimate", "null estimate")

REASON = (r"Saved generation (checkpoint has an (invalid fingerprint|unknown (or conflicting )?cut plan)"
          r"|layout has an unknown output estimate)\.")


def _get_message(prefix, output):
    """The whole refusal: what is wrong, which file it is and how to begin again."""
    name = re.escape(Path(output).name + ".threepass_checkpoint.json")
    app = (r"use Start over in the app\. From the command line, "
           if Path(output).name == "annotated_script.json" else "")
    return (rf"(?m)^{prefix.format(name=name)}{REASON} It was preserved\. To begin again, {app}move or delete {name}, "
            rf"next to the output file, and run again\.$")


LOADER, READER, ALONE = "Invalid three-pass checkpoint {name}: ", "Cannot read saved generation layout: ", ""


class UnreadableFingerprintTests(SavedRunTestCase):
    def save_changed(self, saved, change, output=None):
        fingerprint = change(saved["fingerprint"])
        rest = {key: value for key, value in saved.items() if key != "fingerprint"}
        self.save(rest if fingerprint is ABSENT else {**rest, "fingerprint": fingerprint}, output)

    def test_a_direct_run_refuses_and_keeps_every_byte(self):
        strict = {"require_matching_checkpoint": True}
        for route, text, mode, options, labels in (
                ("Model only", GATES, {}, {}, DAMAGED), ("Auto", GATES, {"segmentation": "auto"}, {}, DAMAGED),
                ("Quote marks only", HARBOR, {"segmentation": "quotes"}, {}, ONE_OF_EACH),
                ("Model only, 40,000 characters", GATES, {}, {"chunk_size": 40000}, ONE_OF_EACH),
                ("Model only, no known context", GATES, {"context_length": None}, {}, ONE_OF_EACH),
                ("Model only, cuts moved", GATES, {}, {"relocate_source_cuts": True}, ONE_OF_EACH),
                ("Model only, strict", GATES, {}, strict, ONE_OF_EACH)):
            self.open_folder(route)
            params = _get_params(**mode)
            self.run_direct(text, params, **{key: value for key, value in options.items() if key not in strict})
            saved = self.get_saved()
            self.assertGreaterEqual(saved["chunks_done"], 1)
            # Auto reads the fingerprint before it cuts; the other runs meet it in the loader.
            prefix, error = (ALONE, ValueError) if route == "Auto" else (LOADER, RuntimeError)
            for label in labels:
                with self.subTest(route=route, fingerprint=label):
                    self.save_changed(saved, DAMAGED[label])
                    self.assert_direct_refusal(self.run_direct(text, params, **options),
                                               _get_message(prefix, self.output), error)

    def test_the_command_line_refuses_and_keeps_every_byte(self):
        for form, mode, labels, prefix in (
                ("default", "llm", DAMAGED, "Error: " + LOADER), ("default", "auto", ONE_OF_EACH, READER),
                ("explicit", "llm", ONE_OF_EACH, READER), ("explicit", "auto", ONE_OF_EACH, READER)):
            self.open_folder(f"{form} {mode}")
            output = self.root / "annotated_script.json" if form == "default" else self.output
            argv = [self.write_book(GATES, mode), *([] if form == "default" else ["--output", str(output)])]
            self.run_command_line(argv, output=output)
            saved = self.get_saved(output)
            self.assertEqual(1, saved["chunks_done"])
            for label in labels:
                with self.subTest(form=form, mode=mode, fingerprint=label):
                    self.save_changed(saved, DAMAGED[label], output)
                    run = self.run_command_line(argv, output=output)
                    self.assertIsInstance(run.error, SystemExit)
                    self.assertTrue(run.error.code)
                    self.assertRegex(run.text if run.error.code == 1 else str(run.error), _get_message(prefix, output))
                    self.assert_untouched(run)
                    self.assertFalse(output.exists())

    def test_start_over_is_offered_for_the_apps_own_book_only(self):
        # The button replaces the book in the app's data folder, not a file of the same name elsewhere.
        output = self.root / "elsewhere" / "annotated_script.json"
        output.parent.mkdir()
        argv = [self.write_book(GATES, "llm"), "--output", str(output)]
        self.run_command_line(argv, output=output)
        self.save_changed(self.get_saved(output), DAMAGED["empty"], output)
        run = self.run_command_line(argv, output=output)
        self.assert_untouched(run)
        self.assertRegex(str(run.error), "To begin again, move or delete annotated_script")

    def test_command_line_describes_the_checkpoint_when_a_filter_hides_its_name(self):
        book = self.write_book(GATES, "llm")
        for name in ("user@host.json", "Connection to Mars.json", "sk-fixtureSECRETfixtureSECRET0123.json"):
            with self.subTest(name=name):
                output = self.root / name
                self.save({"fingerprint": {}}, output)
                run = self.run_command_line([book, "--output", str(output)], output=output)
                self.assert_untouched(run)
                self.assertFalse(output.exists())
                self.assertIsInstance(run.error, SystemExit)
                message = str(run.error)
                self.assertIn("invalid fingerprint. It was preserved.", message)
                self.assertIn("move or delete the checkpoint next to the output file", message)
                self.assertIn("full output file name with .threepass_checkpoint.json added", message)
                for private in ("user@host", "Mars", "fixtureSECRET", str(self.root)):
                    self.assertNotIn(private, message)

    def test_loader_does_not_name_a_different_file_before_the_advice(self):
        names = ["user@host.json", "Connection to Mars.json"]
        if Path(r"a\b.json").name == r"a\b.json":  # A backslash is part of the name on Linux.
            names.append(r"a\b.json")
        for name in names:
            with self.subTest(name=name):
                output = self.root / name
                self.save({"fingerprint": {}}, output)
                before = self.get_bytes(output)
                with self.assertRaises(RuntimeError) as caught:
                    tp._load_three_pass_checkpoint(str(output), {"source_sha256": HASH})
                self.assertEqual(before, self.get_bytes(output))
                message = str(caught.exception)
                self.assertTrue(message.startswith("Invalid three-pass checkpoint <redacted>: "), message)
                self.assertIn("move or delete the checkpoint next to the output file", message)
                self.assertIn("full output file name with .threepass_checkpoint.json added", message)

    @given(st.text(alphabet="abcé 文.@\\", min_size=1, max_size=32))
    @example("user@host.json")
    @example("Connection to Mars.json")
    @example(r"a\b.json")
    def test_start_over_never_directs_deletion_of_a_partial_name(self, name):
        output = str(self.root / name)
        checkpoint = Path(tp.three_pass_checkpoint_path(output)).name
        advice = get_start_over_advice(output)
        self.assertEqual(advice, get_path_free_text(advice))
        if f"move or delete {checkpoint}, next to the output file" not in advice:
            self.assertIn("move or delete the checkpoint next to the output file", advice)
            self.assertIn("full output file name with .threepass_checkpoint.json added", advice)

    def test_another_job_still_starts_over(self):
        for route, params in (("Model only", _get_params()), ("Auto", _get_params(segmentation="auto"))):
            self.open_folder(route)
            self.run_direct(GATES, params)
            saved = self.get_saved()
            self.assert_resumed(self.run_direct(GATES, params), "Mira visited gate 14.")
            for label, change in {**OTHER_JOBS, **OTHER_DAMAGED_SOURCE, **STRICT_READER_ONLY}.items():
                with self.subTest(route=route, fingerprint=label):
                    self.save_changed(saved, change)
                    run = self.run_direct(GATES, params)
                    if route == "Auto" and label in STRICT_READER_ONLY:
                        self.assert_direct_refusal(run, _get_message(ALONE, self.output), ValueError)
                    else:
                        self.assert_started_over(run)
        self.open_folder("command line")
        output = self.root / "annotated_script.json"
        argv = [self.write_book(GATES, "llm")]
        self.run_command_line(argv, output=output)
        saved = self.get_saved(output)
        for label, change in {**OTHER_JOBS, **OTHER_DAMAGED_SOURCE, **STRICT_READER_ONLY}.items():
            with self.subTest(route="command line", fingerprint=label):
                self.save_changed(saved, change, output)
                self.assert_started_over(self.run_command_line(argv, output=output))

    def test_a_save_that_matches_is_never_questioned(self):
        # Every field a build writes: the check runs only when the job differs, and accepts each of them.
        for label, params, options in (
                ("Model only", _get_params(), {}), ("Auto", _get_params(segmentation="auto"), {}),
                ("whole layout", _get_params(), {"relocate_source_cuts": False}),
                ("moved cuts", _get_params(segmentation="auto"), {"relocate_source_cuts": True}),
                ("Japanese", _get_params(), {})):
            with self.subTest(label=label):
                self.open_folder(label)
                text = "\n\n".join(f"第{n}章。川は古い石の橋を静かに越えて流れていた。" * 20
                                   for n in range(40)) if label == "Japanese" else GATES
                self.run_direct(text, params, **options)
                saved = self.get_saved()
                self.assertEqual(label == "Japanese", ESTIMATE in saved["fingerprint"])
                tp.validate_checkpoint_fingerprint(saved["fingerprint"], str(self.output))
                run = self.run_direct(text, params, **options)
                self.assertEqual((None, "resumed"), (run.error, run.state))

    def test_work_held_in_delta_shards_is_kept_too(self):
        real = tp.get_native_three_pass_fingerprint
        for label in ("empty", "no source", "unknown estimate"):
            with self.subTest(fingerprint=label):
                self.open_folder(label)
                with patch.object(tp, "get_native_three_pass_fingerprint",
                                  side_effect=lambda *args, change=DAMAGED[label], **kwargs: change(
                                      real(*args, **kwargs))):
                    self.run_direct(GATES, _get_params(), chunks=3)
                run = self.run_direct(GATES, _get_params())
                self.assertGreater(len(run.before), 1)
                self.assert_direct_refusal(run, _get_message(LOADER, self.output))

    def test_the_way_out_in_the_message_works(self):
        """Remove the file that the message names and the run begins again, then resumes as usual."""
        def follow(message, output):
            name = re.search(r"move or delete (\S+), next to the output file", message).group(1)
            (Path(output).parent / name).unlink()

        self.run_direct(GATES, _get_params(), chunks=3)
        self.assertGreater(len(self.get_bytes()), 1)
        self.save_changed(self.get_saved(), DAMAGED["empty"])
        follow(str(self.run_direct(GATES, _get_params()).error), self.output)
        self.assertEqual("fresh", self.run_direct(GATES, _get_params()).state)
        self.assert_resumed(self.run_direct(GATES, _get_params()), "Mira visited gate 14.")

        for form, mode, sample in (("default", "llm", False), ("default", "auto", False), ("explicit", "llm", False),
                                   ("default", "llm", True), ("explicit", "auto", True)):
            with self.subTest(form=form, mode=mode, sample=sample):
                self.open_folder(f"{form} {mode} {sample}")
                output = self.root / "annotated_script.json" if form == "default" else self.output
                argv = [self.write_book(GATES, mode), *([] if form == "default" else ["--output", str(output)])]
                if sample:
                    # Each sample keeps a checkpoint of its own, which Start over never replaces.
                    argv, output = [*argv, "--preflight"], Path(f"{output}.preflight_first.json")
                self.run_command_line(argv, output=output)
                self.save_changed(self.get_saved(output), DAMAGED["no model"], output)
                run = self.run_command_line(argv, output=output)
                self.assert_untouched(run)
                self.assertTrue(run.error.code)
                message = run.text if run.error.code == 1 else str(run.error)
                if sample:
                    self.assertRegex(message, _get_message("Preflight failed: " + LOADER, output))
                follow(message, output)
                self.assertEqual("fresh", self.run_command_line(argv, output=output).state)
                self.assertEqual("resumed", self.run_command_line(argv, output=output).state)

    def test_a_batch_book_is_named_before_the_batch_starts(self):
        config = _config(custom_chunk=12000, context=32768, force_segment_llm=True)
        config["llm"]["max_output_tokens"] = config["generation"]["max_tokens"] = 8192
        harness = _Harness({}, config=config, source_text=GATES)
        self.addCleanup(harness.close)
        output = harness.root / "book.json"
        command = script.build_generate_script_command(str(harness.source), output_path=str(output))
        request = {"tasks": [{"filename": "book.txt"}]}

        def run_worker():
            sent = []
            with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(_Stop):
                return sent, str(harness.worker(command, lambda *_a, **_k: _get_model(sent, 1)))
            return sent, None

        run_worker()
        saved = self.get_saved(output)
        self.assertEqual(1, saved["chunks_done"])
        with patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(harness.root)), \
                patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", str(harness.root)):
            for label in ONE_OF_EACH:
                with self.subTest(fingerprint=label):
                    self.save_changed(saved, DAMAGED[label], output)
                    before = self.get_bytes(output)
                    for route in ("preflight", "start"):
                        response = harness.api("post", "/api/generate_script/batch/" + route, request)
                        self.assertEqual(400, response.status_code, response.text)
                        self.assertRegex(response.json()["detail"], _get_message(ALONE, output))
                    sent, code = run_worker()
                    self.assertEqual([], sent)
                    self.assertRegex(code, _get_message(READER, output))
                    self.assertEqual(before, self.get_bytes(output))
            Path(tp.three_pass_checkpoint_path(str(output))).unlink()
            response = harness.api("post", "/api/generate_script/batch/preflight", request)
            self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(run_worker()[0][0].startswith("Mira visited gate 0."))

    def test_the_worker_of_an_app_run_refuses_and_start_over_works(self):
        config = _config(custom_chunk=12000, context=32768, force_segment_llm=True)
        config["llm"]["max_output_tokens"] = config["generation"]["max_tokens"] = 8192

        def run_worker(harness, command):
            sent, log = [], io.StringIO()
            with contextlib.redirect_stdout(log), contextlib.suppress(_Stop):
                return sent, harness.worker(command, lambda *_a, **_k: _get_model(sent, 1)), log.getvalue()
            return sent, None, log.getvalue()

        def start_over(harness):
            launched, threads, start = [], [], core.start_claimed_task_thread
            core._task_claims.clear()
            with patch.object(core, "start_claimed_task_thread",
                              side_effect=lambda *args: threads.append(start(*args)) or threads[-1]), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "run_process",
                                 side_effect=lambda command, _task: launched.append(command) or 0), \
                    contextlib.redirect_stdout(io.StringIO()):
                response = harness.api("post", "/api/generate_script", {"start_over": True})
                for thread in threads:
                    thread.join(20)
            return response, launched

        for admission in ("before receipts", "with a receipt"):
            harness = _Harness({}, config=config, source_text=GATES)
            self.addCleanup(harness.close)
            output = harness.script_path
            command = harness.admit_legacy() if admission == "before receipts" else harness.admit()[0]
            run_worker(harness, command)
            saved = self.get_saved(output)
            self.assertEqual((1, admission == "with a receipt"),
                             (saved["chunks_done"], tp.CHECKPOINT_DIGEST in saved))
            for label in ONE_OF_EACH:
                with self.subTest(admission=admission, fingerprint=label):
                    self.save_changed(saved, DAMAGED[label], output)
                    before = self.get_bytes(output)
                    sent, code, text = run_worker(harness, command)
                    self.assertEqual(([], 1), (sent, code))
                    self.assertRegex(text, _get_message("Error: " + LOADER, output))
                    self.assertEqual(before, self.get_bytes(output))
            response, launched = start_over(harness)
            self.assertEqual(200, response.status_code, response.text)
            sent, code, text = run_worker(harness, launched[0])
            self.assertEqual((None, True), (code, sent[0].startswith("Mira visited gate 0.")), text)
            self.assertNotIn("Resuming saved progress", text)

    def test_every_reader_gives_the_same_verdict(self):
        # A ValueError on every route: the command line, the batch and the app turn that into their own refusal.
        self.run_direct(GATES, _get_params())
        saved = self.get_saved()
        self.assertEqual(NATIVE, saved["fingerprint"]["native_cut_plan"])
        path = str(self.output)
        readers = (
            (ALONE, lambda: tp.validate_checkpoint_fingerprint(self.get_saved().get("fingerprint"), path)),
            (ALONE, lambda: tp.get_output_source_cut_plan(path, GATES, None)),
            (LOADER, lambda: tp._load_three_pass_checkpoint(path, saved["fingerprint"], 6)))
        for label, change in {**DAMAGED, **OTHER_JOBS}.items():
            with self.subTest(fingerprint=label):
                self.save_changed(saved, change)
                for prefix, read in readers:
                    if label not in DAMAGED:
                        read()
                        continue
                    with self.assertRaises((ValueError, RuntimeError)) as refusal:
                        read()
                    self.assertRegex(str(refusal.exception), _get_message(prefix, path))
        with self.assertRaisesRegex(ValueError, _get_message(ALONE, path)) as refusal:
            tp.validate_checkpoint_fingerprint(
                _get_marked(saved, {"relocate_source_cuts": "future_v9"})["fingerprint"], path)
        self.assertIs(tp.UnreadableCutPlanError, type(refusal.exception))  # A direct Auto run asks for the type.


if __name__ == "__main__":
    unittest.main()
