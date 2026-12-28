"""Saved Step 1 markers on every resume route (#3645, #3646).

#3646: a saved cut plan this build cannot read refuses. It never starts the
book over and writes over the saved work.
#3645: a checkpoint saved without Step 1 labels resumes on its content, and
the run it starts can be stopped and resumed again.

The books are synthetic. The real worker, command line, batch preflight and
UI admission run in-process; only the model's replies are scripted.
"""
import contextlib
import copy
import io
import json
import os
import re
import sys
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import three_pass_generate as tp
from generate_script import LLMGenParams
from generation_checkpoint_deltas import get_generation_checkpoint_snapshot
from pass_quality import split_outer_quote_regions
from routers import script
from tests.test_recovery_validation_matrix import _config, _Harness
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY

# Narration only: 3 chunks at 12,000 characters, 6 when sized to the context.
GATES = "\n\n".join(
    f"Mira visited gate {gate}. " + "The river rose above the stone bridge before the fox came back. " * 6
    for gate in range(78)).strip()
# Chunk 1 holds every quote mark, so its marks settle it; the model gets the rest.
HARBOR = "\n\n".join(
    ['Clara checked the harbor lantern carefully before stepping onto the wooden pier. '
     '"The northern fog is lifting before sunrise," Thomas called out.'] * 80
    + ["The cold sea breeze moved quietly over the dry timber docks along the eastern shore."] * 140
    + ["Morning sunlight finally reached the granite quay and warmed the iron bollards."] * 80)
# The same opening with enough narration to stop the run twice.
LONG_HARBOR = "\n\n".join(
    HARBOR.split("\n\n")[:80]
    + [f"The cold sea breeze moved quietly over dry timber dock {dock} along the eastern shore."
       for dock in range(540)])

NATIVE = tp.NATIVE_CONTEXT_CUT_PLAN
UNREADABLE = {
    "unknown": {"native_cut_plan": "future_v9"},
    "empty": {"native_cut_plan": ""},
    "number": {"native_cut_plan": 123},
    "null": {"native_cut_plan": None},
    "list": {"native_cut_plan": [NATIVE]},
    "near miss": {"native_cut_plan": NATIVE + " "},
    "beside a relocated plan": {"native_cut_plan": NATIVE, "relocate_source_cuts": True},
    "beside relocate False": {"native_cut_plan": NATIVE, "relocate_source_cuts": False},
    "beside a quote policy": {"native_cut_plan": NATIVE, "auto_quote_policy": tp.NATIVE_AUTO_QUOTE_PLAN},
    "unknown quote policy": {"auto_quote_policy": "future_v9"},
    "unknown relocated plan": {"relocate_source_cuts": "future_v9"},
}
# Routes that share a reader with a fully tested one get one plan of each kind.
ONE_OF_EACH = ("unknown", "beside a relocated plan", "unknown quote policy", "unknown relocated plan")
PLAN_KEYS = ("native_cut_plan", "auto_quote_policy", "relocate_source_cuts")
UNREADABLE_PLAN = r"Saved generation checkpoint has an unknown (or conflicting )?(cut plan|quote policy)\."
# Every route adds which file it is and how to begin again.
PLAN_REFUSAL = UNREADABLE_PLAN + (
    r" It was preserved\. To begin again, (use Start over in the app\. From the command line, )?move or delete "
    r"\S+\.threepass_checkpoint\.json, next to the output file, and run again\.$")
LAYOUT_REFUSAL = r"^Saved segmentation does not match this cut plan; saved progress was preserved\.$"

Run = namedtuple("Run", "state sent error before after text")


class _Stop(KeyboardInterrupt):
    """Stop the worker where a cancel would, with its last checkpoint on disk."""


def _split(chunk):
    if '"' in chunk:
        return [{"type": row["type"], "text": row["text"]} for row in split_outer_quote_regions(chunk)]
    return [{"type": "NARRATOR", "text": text} for text in re.split(r"(?<=[.!?])\s+", chunk)]


def _drop_word(rows):
    """A reply the Step 1 gate accepts although it lost one harmless word."""
    return _replace_first(rows, "quietly ", "")


def _replace_first(rows, old, new):
    rows = copy.deepcopy(rows)
    row = next((row for row in rows if old in row["text"]), None)
    if row is not None:
        row["text"] = row["text"].replace(old, new, 1)
    return rows


def _get_model(sent, chunks, edit=None):
    """Split `chunks` Step 1 requests, then stop; Steps 2 and 3 never answer."""
    def create(**kwargs):
        prompt = "\n".join(str(message["content"]) for message in kwargs["messages"])
        source = re.search(r"SOURCE TEXT:\s*(.*)", prompt, re.DOTALL)
        if source is None or len(sent) >= chunks:
            raise _Stop
        sent.append(source.group(1).strip())
        rows = _split(sent[-1])
        content = json.dumps(edit(rows) if edit else rows)
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(
            message=SimpleNamespace(content=content), finish_reason="stop")])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _get_params(**kwargs):
    return LLMGenParams(**{"context_length": 8192, "max_tokens": 8192, "segmentation": "llm", **kwargs})


AUTO = {"segmentation": "auto", "max_tokens": 2048, "hard_max_tokens": 4096, "segment_output_ratio": 1.5}


def _get_marked(checkpoint, marker):
    marked = copy.deepcopy(checkpoint)
    for key in PLAN_KEYS:
        marked["fingerprint"].pop(key, None)
    marked["fingerprint"].update(marker)
    return marked


def _get_without(checkpoint, *keys):
    return {key: copy.deepcopy(value) for key, value in checkpoint.items() if key not in keys}


class SavedRunTestCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.open_folder("first")

    def open_folder(self, name):
        """Give the next case a data folder of its own."""
        self.root = self.folder / name
        self.root.mkdir()
        self.output = self.root / "book.json"

    def get_bytes(self, output=None):
        """Every byte the saved run owns: its header and any delta shards."""
        path = Path(tp.three_pass_checkpoint_path(str(output or self.output)))
        return {entry.relative_to(path.parent).as_posix(): entry.read_bytes()
                for entry in sorted(path.parent.rglob("*")) if entry.is_file()
                and entry.relative_to(path.parent).as_posix().startswith(path.name)
                and ".lock" not in entry.name}

    def get_saved(self, output=None):
        return get_generation_checkpoint_snapshot(tp.three_pass_checkpoint_path(str(output or self.output)))[0]

    def save(self, checkpoint, output=None):
        path = Path(tp.three_pass_checkpoint_path(str(output or self.output)))
        text = checkpoint if isinstance(checkpoint, str) else json.dumps(checkpoint)
        path.write_text(text, encoding="utf-8")

    def run_direct(self, text, params, *, chunk_size=12000, chunks=1, edit=None, output=None, **kwargs):
        output = output or self.output
        sent, states, error, before = [], [], None, self.get_bytes(output)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            try:
                tp.run_three_pass(_get_model(sent, chunks, edit), "fixture", text, params, chunk_size,
                                  output_path=str(output),
                                  on_run_start=lambda state, _plan: states.append(state), **kwargs)
            except _Stop:
                pass
            except (RuntimeError, ValueError, AttributeError, TypeError, LookupError) as refusal:
                # A crash is kept as well: the caller checks the type.
                error = refusal
        return Run(next(iter(states), None), sent, error, before, self.get_bytes(output), log.getvalue())

    def run_command_line(self, argv, *, output, chunks=1, edit=None, context=8192):
        sent, error, before, log = [], None, self.get_bytes(output), io.StringIO()
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(self.root)}), \
                patch.object(sys, "argv", ["three_pass_generate", *argv]), \
                patch.object(tp, "ensure_ideal_settings",
                             return_value=(False, {"context_length": context, "parallel": 1}, "stub")), \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                tp.main(client_factory=lambda *_: _get_model(sent, chunks, edit))
            except _Stop:
                pass
            except SystemExit as refusal:
                error = refusal
        text = log.getvalue()
        state = "resumed" if "Resuming saved progress" in text else "fresh" if sent else None
        return Run(state, sent, error, before, self.get_bytes(output), text)

    def write_book(self, text, mode, *, max_tokens=8192, context=8192):
        (self.root / "book.txt").write_text(text, encoding="utf-8")
        (self.root / "config.json").write_text(json.dumps({
            "llm_mode": "local",
            "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1",
                          "context_length": context},
            "generation": {"max_tokens": max_tokens, "three_pass_segmentation": mode,
                           "three_pass_chunk_size": 12000, "three_pass_attribute_context_chars": 0}}),
            encoding="utf-8")
        return str(self.root / "book.txt")

    def assert_untouched(self, run):
        self.assertEqual(([], None), (run.sent, run.state))
        self.assertTrue(run.before)
        self.assertEqual(run.before, run.after)

    def assert_direct_refusal(self, run, pattern, error=RuntimeError):
        self.assertIs(error, type(run.error), run.error)
        self.assertRegex(str(run.error), pattern)
        self.assert_untouched(run)

    def assert_resumed(self, run, first_words):
        self.assertIsNone(run.error)
        self.assertEqual("resumed", run.state)
        self.assertEqual([True], [chunk.startswith(first_words) for chunk in run.sent])

    def assert_started_over(self, run, text=GATES):
        self.assertIsNone(run.error)
        self.assertEqual("fresh", run.state)
        self.assertEqual([True], [text.startswith(chunk[:200]) for chunk in run.sent])
        self.assertNotEqual(run.before, run.after)


class UnreadableCutPlanTests(SavedRunTestCase):
    """#3646"""

    def test_a_direct_run_refuses_and_keeps_every_byte(self):
        strict = {"require_matching_checkpoint": True}
        for route, text, mode, options, labels in (
                ("Model only", GATES, {}, {}, UNREADABLE),
                ("Auto", GATES, {"segmentation": "auto"}, {}, UNREADABLE),
                ("Model only, 40,000 characters", GATES, {}, {"chunk_size": 40000}, ONE_OF_EACH),
                ("Model only, no known context", GATES, {"context_length": None}, {}, ONE_OF_EACH),
                ("Model only, cuts kept", GATES, {}, {"relocate_source_cuts": False}, ONE_OF_EACH),
                ("Model only, cuts moved", GATES, {}, {"relocate_source_cuts": True}, ONE_OF_EACH),
                ("Model only, strict", GATES, {}, strict, ONE_OF_EACH),
                ("Quote marks only", HARBOR, {"segmentation": "quotes"}, {}, ONE_OF_EACH)):
            self.open_folder(route)
            params = _get_params(**mode)
            # A strict run never starts a book, so an ordinary one seeds it.
            self.run_direct(text, params, **{key: value for key, value in options.items() if key not in strict})
            saved = self.get_saved()
            self.assertGreaterEqual(saved["chunks_done"], 1)
            # Auto reads the plan before it cuts; the other runs meet it in the loader.
            prefix = "^" if route == "Auto" else (
                r"^Invalid three-pass checkpoint book\.json\.threepass_checkpoint\.json: ")
            for label in labels:
                with self.subTest(route=route, marker=label):
                    self.save(_get_marked(saved, UNREADABLE[label]))
                    self.assert_direct_refusal(self.run_direct(text, params, **options), prefix + PLAN_REFUSAL)

    def test_the_default_output_command_line_refuses_and_names_the_file(self):
        for name, mode, flags, labels in (
                ("Model only", "llm", [], UNREADABLE), ("Auto", "auto", [], ONE_OF_EACH),
                ("cuts moved", "llm", ["--relocate-source-cuts"], ONE_OF_EACH)):
            self.open_folder(name)
            output = self.root / "annotated_script.json"
            argv = [self.write_book(GATES, mode), *flags]
            self.run_command_line(argv, output=output)
            saved = self.get_saved(output)
            self.assertEqual(1, saved["chunks_done"])
            for label in labels:
                with self.subTest(name=name, marker=label):
                    self.save(_get_marked(saved, UNREADABLE[label]), output)
                    run = self.run_command_line(argv, output=output)
                    self.assertIsInstance(run.error, SystemExit)
                    self.assert_untouched(run)
                    self.assertFalse(output.exists())
                    if mode == "llm":
                        self.assertEqual(1, run.error.code)
                        self.assertRegex(run.text, r"(?m)^Error: Invalid three-pass checkpoint annotated_script\.json"
                                                   r"\.threepass_checkpoint\.json: " + PLAN_REFUSAL)
                    else:
                        self.assertRegex(str(run.error), "^Cannot read saved generation layout: " + PLAN_REFUSAL)

    def test_an_explicit_output_still_refuses(self):
        for mode in ("llm", "auto"):
            self.open_folder(mode)
            argv = [self.write_book(GATES, mode), "--output", str(self.output)]
            self.run_command_line(argv, output=self.output)
            saved = self.get_saved()
            for label in ONE_OF_EACH:
                with self.subTest(mode=mode, marker=label):
                    self.save(_get_marked(saved, UNREADABLE[label]))
                    run = self.run_command_line(argv, output=self.output)
                    self.assertRegex(str(run.error), "^Cannot read saved generation layout: " + PLAN_REFUSAL)
                    self.assert_untouched(run)

    def test_the_worker_of_a_run_admitted_before_receipts_refuses(self):
        harness = _Harness({}, config=_config(custom_chunk=12000, context=8192, force_segment_llm=True),
                           source_text=GATES)
        self.addCleanup(harness.close)
        command = harness.admit_legacy()

        def run_worker():
            sent, log = [], io.StringIO()
            with contextlib.redirect_stdout(log), contextlib.suppress(_Stop):
                return sent, harness.worker(command, lambda *_a, **_k: _get_model(sent, 1)), log.getvalue()
            return sent, None, log.getvalue()

        run_worker()
        saved = self.get_saved(harness.script_path)
        self.assertEqual(1, saved["chunks_done"])
        self.save(_get_marked(saved, UNREADABLE["unknown"]), harness.script_path)
        before = self.get_bytes(harness.script_path)
        sent, code, text = run_worker()
        self.assertEqual(([], 1), (sent, code))
        self.assertRegex(text, "(?m)^Error: Invalid three-pass checkpoint .*: " + PLAN_REFUSAL)
        self.assertEqual(before, self.get_bytes(harness.script_path))

    def test_every_route_asks_the_same_question_about_a_saved_plan(self):
        # The loader, the layout reader and the plan readers agree on each plan:
        # all of them refuse it, or none does. The command line, batch and UI
        # turn a ValueError into their own refusal, so the error must be one.
        self.assertTrue(issubclass(tp.UnreadableCutPlanError, ValueError))
        self.run_direct(GATES, _get_params())
        saved = self.get_saved()
        readable = {
            "none": ({}, False),
            "native": ({"native_cut_plan": NATIVE}, NATIVE),
            "quote policy": ({"auto_quote_policy": tp.TIME_NATIVE_QUOTE_PLAN}, tp.TIME_NATIVE_QUOTE_PLAN),
            "whole layout": ({"relocate_source_cuts": True}, tp.LEGACY_CUT_PLAN),
            "relocate False": ({"relocate_source_cuts": False}, False),
            "named": ({"relocate_source_cuts": tp.EXECUTION_CUT_PLAN}, tp.EXECUTION_CUT_PLAN),
        }
        other_job = dict(saved["fingerprint"], settings_sha256="0" * 64)
        for label, (marker, plan) in readable.items():
            with self.subTest(readable=label):
                marked = _get_marked(saved, marker)
                self.save(marked)
                try:
                    answers = (tp.get_checkpoint_cut_plan(marked["fingerprint"]),
                               tp.get_output_source_cut_plan(str(self.output), GATES, None)[0],
                               tp._load_three_pass_checkpoint(str(self.output), other_job, 6))
                except (ValueError, RuntimeError) as refusal:
                    self.fail(f"a plan this build knows was refused: {refusal}")
                self.assertEqual((plan, plan, None), answers)
        for label, marker in UNREADABLE.items():
            with self.subTest(unreadable=label):
                marked = _get_marked(saved, marker)
                self.save(marked)
                with self.assertRaisesRegex(tp.UnreadableCutPlanError, "^" + UNREADABLE_PLAN + "$"):
                    tp.get_checkpoint_cut_plan(marked["fingerprint"])
                with self.assertRaisesRegex(tp.UnreadableCutPlanError, "^" + PLAN_REFUSAL):
                    tp.get_output_source_cut_plan(str(self.output), GATES, None)
                with self.assertRaisesRegex(RuntimeError, "^Invalid three-pass checkpoint .*: " + PLAN_REFUSAL):
                    tp._load_three_pass_checkpoint(str(self.output), other_job, 6)
        # The plan question reads a null relocation as "no plan", but no build saves a null, so it is damage.
        marked = _get_marked(saved, {"relocate_source_cuts": None})
        self.save(marked)
        self.assertIs(False, tp.get_checkpoint_cut_plan(marked["fingerprint"]))
        with self.assertRaisesRegex(ValueError, "^Saved generation checkpoint has an invalid fingerprint"):
            tp.get_output_source_cut_plan(str(self.output), GATES, None)
        with self.assertRaisesRegex(RuntimeError, "^Invalid three-pass checkpoint .* invalid fingerprint"):
            tp._load_three_pass_checkpoint(str(self.output), other_job, 6)

    def test_progress_in_delta_shards_is_kept_too(self):
        real = tp.get_saved_plan_fields
        with patch.object(tp, "get_saved_plan_fields", side_effect=lambda *args, **kwargs: {
                **real(*args, **kwargs), "native_cut_plan": "future_v9"}):
            self.run_direct(GATES, _get_params(), chunks=3)
        run = self.run_direct(GATES, _get_params())
        self.assertGreater(len(run.before), 1)
        self.assert_direct_refusal(run, PLAN_REFUSAL)

    def test_another_book_starts_over_whatever_plan_it_saved(self):
        other = GATES.replace("Mira", "Nora")
        for mode in ("llm", "auto"):
            self.open_folder(mode)
            params = _get_params(segmentation=mode)
            self.run_direct(GATES, params)
            saved = self.get_saved()
            for label in ONE_OF_EACH:
                with self.subTest(mode=mode, marker=label):
                    self.save(_get_marked(saved, UNREADABLE[label]))
                    self.assert_started_over(self.run_direct(other, params), other)

    def test_other_saved_runs_behave_as_before(self):
        params, auto = _get_params(), _get_params(segmentation="auto")
        self.assert_started_over(self.run_direct(GATES, params))
        saved = self.get_saved()
        self.assert_resumed(self.run_direct(GATES, params), "Mira visited gate 14.")
        self.save(saved)
        self.assert_started_over(self.run_direct(GATES, _get_params(temperature=0.9)))
        fingerprint = saved["fingerprint"]
        # These four started over. Damage may be this book's work, so it refuses now;
        # test_issue_3646_unreadable_fingerprints.py has every shape and route.
        for label, change in (
                ("unknown estimate", {"fingerprint": {**fingerprint, tp.OUTPUT_ESTIMATE_KEY: "unspaced_v9"}}),
                ("no fingerprint", {"fingerprint": None}),
                ("a list as fingerprint", {"fingerprint": ["old"]}),
                ("no source hash", {"fingerprint": {
                    **_get_without(fingerprint, "source_sha256"), "native_cut_plan": "future_v9"}})):
            with self.subTest(label=label):
                self.save({**saved, **change})
                self.assert_direct_refusal(self.run_direct(GATES, params), "^Invalid three-pass checkpoint book")
        self.save(_get_marked(saved, {}))
        self.assert_direct_refusal(self.run_direct(GATES, params), LAYOUT_REFUSAL)
        self.save("{corrupt")
        self.assert_direct_refusal(self.run_direct(GATES, params),
                                   r"^Invalid three-pass checkpoint book\.json\.threepass_checkpoint\.json: Expecting")
        # A direct Auto run keeps its own errors; only an unreadable plan changed.
        self.assert_direct_refusal(self.run_direct(GATES, auto), "^Expecting", json.JSONDecodeError)
        for change, pattern in (
                ({"fingerprint": {**fingerprint, tp.OUTPUT_ESTIMATE_KEY: "unspaced_v9"}}, "unknown output estimate"),
                ({"fingerprint": {}}, "invalid fingerprint"), ({"stage": "later"}, "invalid stage")):
            with self.subTest(auto=pattern):
                self.save({**saved, **change})
                self.assert_direct_refusal(self.run_direct(GATES, auto), pattern, ValueError)


class MissingLabelTests(SavedRunTestCase):
    """#3645"""

    def seed_harbor(self, *, text=HARBOR, edit=_drop_word, **kwargs):
        self.run_direct(text, _get_params(**AUTO), edit=edit, relocate_source_cuts=False, **kwargs)
        saved = self.get_saved()
        self.assertEqual(["quote_presegmented", "clean"], saved["resolutions"][:2])
        self.assertFalse(set(PLAN_KEYS) & set(saved["fingerprint"]))
        return saved

    def get_unlabelled(self, saved):
        return _get_without(saved, "resolutions", "segment_chunk_counts")

    def test_a_direct_run_resumes_at_the_next_chunk(self):
        saved = self.seed_harbor()
        for label, checkpoint in (("no labels or counts", self.get_unlabelled(saved)),
                                  ("no labels", _get_without(saved, "resolutions"))):
            for options in ({}, {"require_matching_checkpoint": True}, {"relocate_source_cuts": False}):
                with self.subTest(label=label, options=options):
                    self.save(checkpoint)
                    self.assert_resumed(self.run_direct(HARBOR, _get_params(**AUTO), **options), "Morning sunlight")
                    finished = self.get_saved()
                    self.assertEqual(["quote_presegmented", "resumed", "clean"], finished["resolutions"])
                    # Every source word once and in order, less the one the reply dropped.
                    words = " ".join(row["text"] for row in finished["segmented"]).split()
                    source = HARBOR.replace('"', "").split()
                    self.assertEqual(source.count("quietly") - 1, words.count("quietly"))
                    kept, expected = ([word for word in part if word != "quietly"] for part in (words, source))
                    # Not assertEqual: its diff of two long lists takes minutes.
                    self.assertTrue(expected == kept, "the resumed run lost, moved or repeated source words")

    def test_failed_diagnostic_and_later_stages_resume(self):
        def break_last_chunk(rows):
            return [{"type": "NARRATOR", "text": "No."}] if rows[0]["text"].startswith("Morning") else _drop_word(rows)

        diagnostic = {"collect_all_failures": True}
        for stage, edit, options in (("segment_failed", break_last_chunk, {}),
                                     ("segment_incomplete", break_last_chunk, diagnostic),
                                     ("segment", _drop_word, {})):
            with self.subTest(stage=stage):
                self.open_folder(stage)
                saved = self.seed_harbor(edit=edit, chunks=99, **options)
                self.assertEqual(stage, saved["stage"])
                self.save(self.get_unlabelled(saved))
                run = self.run_direct(HARBOR, _get_params(**AUTO), chunks=99, **options)
                self.assertIsNone(run.error)
                self.assertEqual("recovered" if options else "resumed", run.state)
                self.assertEqual(int(stage != "segment"), len(run.sent))
                labels = self.get_saved().get("resolutions")
                self.assertEqual(["quote_presegmented", "resumed", "clean"] if run.sent else None, labels)

    def test_the_resumed_run_can_be_stopped_and_resumed_again(self):
        # The run that filled the gap must save labels its own next check accepts.
        filled = ["quote_presegmented", "resumed", "resumed"]
        for label, edit, labels, kept in (
                ("gate rows", _drop_word, None, filled), ("exact rows", None, None, filled),
                ("exact rows, emptied labels", None, [], filled),
                ("exact rows, last label lost", None, ["quote_presegmented", "clean"],
                 ["quote_presegmented", "clean", "resumed"])):
            with self.subTest(label=label):
                self.open_folder(label)
                saved = self.seed_harbor(text=LONG_HARBOR, edit=edit, chunks=2)
                self.save({**self.get_unlabelled(saved), **({} if labels is None else {"resolutions": labels})})
                for done in (4, 5):
                    run = self.run_direct(LONG_HARBOR, _get_params(**AUTO), edit=_drop_word)
                    self.assert_resumed(run, "The cold sea breeze")
                    self.assertEqual(done, self.get_saved()["chunks_done"])
                self.assertEqual([*kept, "clean", "clean"], self.get_saved()["resolutions"])

    def test_a_missing_label_never_changes_what_the_content_check_says(self):
        # The same rows get the same answer with the labels the run saved and
        # without any: the quote split and the Step 1 gate decide, not a label.
        saved = self.seed_harbor()
        first = saved["segment_chunk_counts"][0]
        rows = saved["segmented"]
        invented = [{"type": "NARRATOR", "text": "A dragon burned every ship in the harbor that night."}]
        spoken = next(index for index, row in enumerate(rows) if row["type"] == "SPOKEN")
        for label, change, refused in (
                ("as saved", {}, False),
                ("settled chunk loses a word", {"segmented": _replace_first(rows, "Clara checked", "Clara")}, True),
                ("settled chunk gains a word", {
                    "segmented": _replace_first(rows, "Clara checked", "Clara then checked")}, True),
                ("settled quote called narration", {"segmented": [
                    {**row, "type": "NARRATOR"} if index == spoken else row for index, row in enumerate(rows)]}, True),
                ("every settled row called narration", {"segmented": [
                    {**row, "type": "NARRATOR"} for row in rows]}, True),
                ("model chunk loses rows", {"segmented": rows[:-40]}, True),
                ("model chunk gains invented rows", {"segmented": [*rows, *invented * 20]}, True),
                ("model chunk missing", {"segmented": rows[:first]}, True),
                ("settled chunk missing", {"segmented": rows[first:]}, True),
                ("counts move a settled row", {"segment_chunk_counts": [first - 1, len(rows) - first + 1]}, True),
                # A missing label cannot let a row join settled speech to narration (#4321).
                ("settled rows joined", {"segmented": [
                    {"type": "NARRATOR", "text": " ".join(row["text"] for row in rows[:3])}, *rows[3:]]}, True)):
            for labels in ({"resolutions": saved["resolutions"]}, {}):
                with self.subTest(label=label, labels=labels):
                    self.save({**self.get_unlabelled(saved), **labels, **change})
                    run = self.run_direct(HARBOR, _get_params(**AUTO))
                    if refused:
                        self.assert_direct_refusal(run, LAYOUT_REFUSAL)
                    else:
                        self.assert_resumed(run, "Morning sunlight")

    def test_saved_labels_that_disagree_still_refuse(self):
        saved = _get_without(self.seed_harbor(), "segment_chunk_counts")
        for labels in ([], ["quote_presegmented"], ["clean", "clean"], ["resumed", "clean"], ["resumed", "resumed"],
                       ["quote_forced", "clean"], ["quote_presegmented", "quote_presegmented"],
                       ["quote_presegmented", "fail"]):
            with self.subTest(labels=labels):
                self.save({**saved, "resolutions": labels})
                self.assert_direct_refusal(self.run_direct(HARBOR, _get_params(**AUTO)), LAYOUT_REFUSAL)

    def test_a_context_sized_checkpoint_that_lost_its_plan_still_refuses(self):
        self.run_direct(HARBOR, _get_params(**AUTO), edit=_drop_word)
        saved = _get_marked(self.get_saved(), {})
        saved["fingerprint"].pop("auto_quote_parser")
        self.save(self.get_unlabelled(saved))
        self.assert_direct_refusal(self.run_direct(HARBOR, _get_params(**AUTO)), LAYOUT_REFUSAL)

    def test_both_command_line_forms_resume(self):
        for form in ("default", "explicit"):
            with self.subTest(form=form):
                self.open_folder(form)
                output = self.root / "annotated_script.json" if form == "default" else self.output
                argv = [self.write_book(HARBOR, "auto", max_tokens=2048)]
                argv += ["--output", str(output)] if form == "explicit" else []
                with patch_family(THREE_PASS_FAMILY, "get_fresh_native_cut_plan", return_value=False):
                    self.run_command_line(argv, output=output, edit=_drop_word)
                saved = self.get_saved(output)
                self.assertEqual(["quote_presegmented", "clean"], saved["resolutions"])
                self.save(self.get_unlabelled(saved), output)
                self.assert_resumed(self.run_command_line(argv, output=output), "Morning sunlight")
                self.assertEqual(["quote_presegmented", "resumed", "clean"], self.get_saved(output)["resolutions"])

    def test_batch_and_the_app_resume(self):
        config = _config(custom_chunk=12000, context=11264)
        config["llm"]["max_output_tokens"] = config["generation"]["max_tokens"] = 8192
        harness = _Harness({}, config=config, source_text=HARBOR)
        self.addCleanup(harness.close)

        def run_worker(command, edit=None):
            sent = []
            with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(_Stop):
                self.fail(f"the worker exited {harness.worker(command, lambda *_a, **_k: _get_model(sent, 1, edit))}")
            return sent

        def seed(command, output):
            with patch_family(THREE_PASS_FAMILY, "get_fresh_native_cut_plan", return_value=False):
                run_worker([part for part in command if part != "--relocate-source-cuts"], _drop_word)
            saved = self.get_saved(output)
            self.assertEqual(["quote_presegmented", "clean"], saved["resolutions"])
            self.assertFalse(set(PLAN_KEYS) & set(saved["fingerprint"]))
            return saved

        output = harness.root / "book.json"
        command = script.build_generate_script_command(str(harness.source), output_path=str(output))
        request = {"tasks": [{"filename": "book.txt"}]}
        saved = seed(command, output)
        with patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(harness.root)), \
                patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", str(harness.root)):
            for label, checkpoint, status in (
                    ("no labels", self.get_unlabelled(saved), 200),
                    ("labels that disagree", {**saved, "resolutions": ["clean", "clean"]}, 400)):
                with self.subTest(batch=label):
                    self.save(checkpoint, output)
                    before = self.get_bytes(output)
                    response = harness.api("post", "/api/generate_script/batch/preflight", request)
                    self.assertEqual(status, response.status_code, response.text)
                    self.assertEqual(before, self.get_bytes(output))
        self.save(self.get_unlabelled(saved), output)
        self.assertTrue(run_worker(command)[0].startswith("Morning sunlight"))

        saved = seed(harness.admit_legacy(), harness.script_path)
        self.save(self.get_unlabelled(saved), harness.script_path)
        script.start_script_generation(script.BackgroundTasks(), str(harness.source), None)
        command = harness.scheduled[-1][4]
        self.assertIn("--require-matching-checkpoint", command)
        self.assertNotIn("--run-spec-receipt", command)
        self.assertTrue(run_worker(command)[0].startswith("Morning sunlight"))

    def test_a_missing_label_is_the_one_the_quote_marks_settle(self):
        self.assertEqual(["quote_presegmented", "resumed", "quote_forced"],
                         tp.get_missing_resolutions(["quote_presegmented", None, "quote_forced"]))


if __name__ == "__main__":
    unittest.main()
