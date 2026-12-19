import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import generation_checkpoint_deltas

from experiments import asr_backends, background_speakers, character_style_selector, character_traits
from experiments import library_voice_fidelity, library_voice_fidelity_resume_20260831, trait_usage
from tests.test_support import apply_test_module_providers


class TraitCohortTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        for name in ("casts", "line", "logs", "base1", "base2", "data/folder"):
            (root / name).mkdir(parents=True)
        self.output = root / "result.json"
        self.args = SimpleNamespace(
            books=["pdnc_alpha"], folders=["folder"], fixtures=root, pdnc_dir=root,
            casts_a=root / "casts", line_runs=root / "line", line_logs=root / "logs",
            baseline_runs=[root / "base1", root / "base2"],
            baseline_logs=[root / "base1", root / "base2"],
            cast_lists=root, output=self.output,
        )
        (root / "data/folder/character_info.csv").write_text(
            "Main Name,Gender,Aliases\nAlice,F,set()\n", encoding="utf-8"
        )
        (root / "attribution_gold_pdnc_alpha.json").write_text(
            '{"entries":[{"line":"I agree.","expected_speaker":"Alice"}]}', encoding="utf-8"
        )
        (root / "pdnc_alpha.cast.json").write_text(
            '{"cast":[{"name":"ALICE","aliases":[]}]}', encoding="utf-8"
        )
        for directory in self.args.baseline_runs:
            self.write_checkpoint(directory, "cast", "adult")
            (directory / "pdnc_alpha__cast.log").write_text(
                "prompt=10 completion=10", encoding="utf-8"
            )
        modules = {"routers.voices": SimpleNamespace(
            _infer_character_traits=lambda *_: {"gender": "female"})}
        contexts = contextlib.ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(apply_test_module_providers(modules))
        self.score_cast = contexts.enter_context(
            patch.object(character_traits, "score_cast_traits", wraps=character_traits.score_cast_traits)
        )
        contexts.enter_context(patch.object(character_traits, "provenance", return_value={}))
        contexts.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def add_cast(self, trial, age):
        (self.args.casts_a / f"pdnc_alpha__cast{trial}.json").write_text(json.dumps({"cast": [
            {"name": "ALICE", "aliases": [], "gender": "female", "age_group": age}
        ]}), encoding="utf-8")

    def write_checkpoint(self, directory, arm, age, *, speaker="ALICE", complete=True):
        path = directory / f"pdnc_alpha__{arm}.json.threepass_checkpoint.json"
        path.write_text(
            json.dumps({"segmented": [{"text": "I agree."}] if complete else [
                {"text": "I agree."}, {"text": "I can wait."}
            ], "named": [{"text": "I agree.", "speaker": speaker, "line_gender": "female",
                          "line_age_group": age}]}), encoding="utf-8"
        )

    def add_line(self, trial, age, **checkpoint_options):
        self.write_checkpoint(self.args.line_runs, f"line{trial}", age, **checkpoint_options)
        (self.args.line_logs / f"pdnc_alpha__line{trial}.log").write_text(
            "prompt=10 completion=10", encoding="utf-8"
        )

    def test_rejects_mismatched_book_and_folder_counts(self):
        for trial in (1, 2):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult")
        self.args.books.append("beta")
        with self.assertRaisesRegex(ValueError, r"--books and --folders must have equal counts"):
            character_traits.run_score(self.args)
        self.assertFalse(self.output.exists())
        self.score_cast.assert_not_called()

    def test_rejects_unpaired_trial_ids_even_with_equal_arm_sizes(self):
        for trial in (1, 2, 3):
            self.add_cast(trial, "adult")
        for trial in (1, 3, 4):
            self.add_line(trial, "adult")
        self.output.write_text("previous result", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"pdnc_alpha: .*missing cast: \[4\], missing line: \[2\]"):
            character_traits.run_score(self.args)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous result")
        self.score_cast.assert_not_called()

    def test_reports_real_ids_for_valid_trials_in_numeric_order(self):
        for trial, age in ((1, "child"), (10, "adult"), (2, "teen")):
            self.add_cast(trial, age)
            self.add_line(trial, age)
        character_traits.run_score(self.args)
        result = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual([(r["run"], r["a_age"], r["b_age"]) for r in result["rows"]],
                         [(1, "child", "child"), (2, "teen", "teen"), (10, "adult", "adult")])
        self.assertEqual(result["gate"]["per_character_n"], 3)

    def test_noncontiguous_trials_drive_attribution_and_ignore_orphan_logs(self):
        for trial in ("01", 10):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult", speaker="BOB" if trial == 10 else "ALICE")
        (self.args.line_logs / "pdnc_alpha__line99.log").write_text("prompt=1000 completion=1000")
        character_traits.run_score(self.args)
        gate = json.loads(self.output.read_text(encoding="utf-8"))["gate"]
        self.assertEqual(gate["who_speaks_named_pct"], {
            "line1": 100.0, "line10": 0.0, "base1": 100.0, "base2": 100.0,
        })
        self.assertEqual(gate["token_rise_pct"], 0)
        self.assertFalse(gate["who_speaks_pass"])

    def test_incomplete_admitted_trial_preserves_existing_report(self):
        for trial in (1, 2, 10):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult", complete=trial != 10)
        self.output.write_bytes(b"previous result")
        with self.assertRaisesRegex(ValueError, r"pdnc_alpha/line10: pass 2 incomplete"):
            character_traits.run_score(self.args)
        self.assertEqual(self.output.read_bytes(), b"previous result")

    def add_second_book(self):
        other_folder = self.args.pdnc_dir / "data/beta"
        other_folder.mkdir()
        (other_folder / "character_info.csv").write_bytes(
            (self.args.pdnc_dir / "data/folder/character_info.csv").read_bytes()
        )
        for directory in (self.args.fixtures, self.args.casts_a, self.args.line_runs,
                          self.args.line_logs, *self.args.baseline_runs):
            for source in directory.glob("*pdnc_alpha*"):
                source.with_name(source.name.replace("pdnc_alpha", "pdnc_beta")).write_bytes(
                    source.read_bytes()
                )
        self.args.books.append("pdnc_beta")
        self.args.folders.append("beta")

    def test_renumbering_one_books_trial_leaves_the_gate_scores_unchanged(self):
        for trial in (1, 2):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult")
        self.add_second_book()
        wrong = self.args.line_runs / "pdnc_beta__line1.json.threepass_checkpoint.json"
        wrong.write_text(wrong.read_text(encoding="utf-8").replace("ALICE", "BOB"), encoding="utf-8")
        character_traits.run_score(self.args)
        first = json.loads(self.output.read_text(encoding="utf-8"))["gate"]
        for directory in (self.args.casts_a, self.args.line_runs, self.args.line_logs):
            for path in directory.glob("pdnc_beta__*2.*"):
                path.rename(path.with_name(path.name.replace("2.", "10.", 1)))
        character_traits.run_score(self.args)
        second = json.loads(self.output.read_text(encoding="utf-8"))["gate"]
        self.assertEqual(first["named_delta_pts"], -25.0)
        self.assertEqual(second["named_delta_pts"], first["named_delta_pts"])
        self.assertEqual(second["choose"], first["choose"])

    def test_rejects_repeated_book_before_reading_cohort(self):
        self.args.books *= 2
        self.args.folders *= 2
        self.output.write_bytes(b"previous result")
        with patch.object(background_speakers, "load_gold_index") as read_gold:
            with self.assertRaisesRegex(ValueError, r"duplicate book.*pdnc_alpha"):
                character_traits.run_score(self.args)
            read_gold.assert_not_called()
        self.assertEqual(self.output.read_bytes(), b"previous result")

    def test_distinct_books_use_each_trials_checkpoint_once(self):
        for trial in (1, 2):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult")
        self.add_second_book()
        paths = []
        for book, tokens in zip(self.args.books, (100, 160), strict=True):
            for directory, logs, arm in [
                (self.args.line_runs, self.args.line_logs, "line1"),
                (self.args.line_runs, self.args.line_logs, "line2"),
                *((base, base, "cast") for base in self.args.baseline_runs),
            ]:
                path = directory / f"{book}__{arm}{trait_usage.CHECKPOINT_SUFFIX}"
                doc = json.loads(path.read_bytes())
                doc["stage"] = "done"
                path.write_text(json.dumps(doc), encoding="utf-8")
                self.save_receipt(path, logs, tokens + (20 if arm == "line2" else 0))
                paths.append(path)

        with patch.object(generation_checkpoint_deltas, "load_generation_checkpoint_document",
                          wraps=generation_checkpoint_deltas.load_generation_checkpoint_document) as load:
            character_traits.run_score(self.args)
        report = json.loads(self.output.read_bytes())
        self.assertEqual([(row["book"], row["run"]) for row in report["rows"]],
                         [(book, trial) for book in self.args.books for trial in (1, 2)])
        self.assertEqual(report["gate"]["tokens_per_run"], {"line": 280, "base1": 260, "base2": 260})
        self.assertEqual(report["gate"]["choose"], "B (per line)")
        self.assertCountEqual([Path(call.args[0]) for call in load.call_args_list], paths)

    def save_receipt(self, path, logs, tokens):
        usage = trait_usage.get_usage_path(logs, path)
        trait_usage.save_usage_file(usage, trait_usage.get_checkpoint_usage_digest(path), [{"prompt_tokens": tokens, "completion_tokens": 0}])
        return usage

    def test_repeated_usage_members_preserve_report_with_legacy_log_present(self):
        for trial in (1, 2):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult")
        path = self.args.line_runs / f"pdnc_alpha__line1{trait_usage.CHECKPOINT_SUFFIX}"
        path.write_text(json.dumps({**json.loads(path.read_bytes()), "stage": "done"}), encoding="utf-8")
        usage = self.save_receipt(path, self.args.line_logs, 20)
        character_traits.run_score(self.args)
        previous = self.output.read_bytes()
        doc = json.loads(usage.read_bytes())
        for key, first, second in (("provider_tokens", [[1, 0]], [[999, 0]]),
                                   ("provider_tokens", [[999, 0]], [[1, 0]]),
                                   ("version", 2, 2),
                                   ("checkpoint_sha256", doc["checkpoint_sha256"], doc["checkpoint_sha256"])):
            with self.subTest(key=key, first=first):
                fields = [(k, v) for k, v in doc.items() if k != key] + [(key, first), (key, second)]
                usage.write_text("{" + ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in fields) + "}",
                                 encoding="utf-8")
                with self.assertRaisesRegex(ValueError, r"invalid usage file|[Dd]uplicate"):
                    character_traits.run_score(self.args)
                self.assertEqual(self.output.read_bytes(), previous)

    def test_checkpoint_pair_replacement_cannot_mix_scores(self):
        for trial in (1, 2):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult")
        for directory, logs, arm in [(self.args.line_runs, self.args.line_logs, "line1"),
                                      (self.args.baseline_runs[0], self.args.baseline_logs[0], "cast")]:
            with self.subTest(arm=arm):
                path = directory / f"pdnc_alpha__{arm}{trait_usage.CHECKPOINT_SUFFIX}"
                old = {**json.loads(path.read_bytes()), "stage": "done"}
                path.write_text(json.dumps(old), encoding="utf-8")
                usage = self.save_receipt(path, logs, 100)
                old_usage = usage.read_bytes()
                character_traits.run_score(self.args)
                old_report = self.output.read_bytes()

                new_row = {**old["named"][0], "line_gender": "male"}
                if arm == "cast":
                    new_row["speaker"] = "BOB"
                new = {**old, "named": [new_row]}
                path.write_text(json.dumps(new), encoding="utf-8")
                self.save_receipt(path, logs, 10)
                new_usage = usage.read_bytes()
                character_traits.run_score(self.args)
                new_report = self.output.read_bytes()
                old_gate, new_gate = (json.loads(report)["gate"] for report in (old_report, new_report))
                metric = "gender_accuracy_pct" if arm == "line1" else "who_speaks_named_pct"
                self.assertNotEqual(old_gate[metric], new_gate[metric])
                self.assertNotEqual(old_gate["tokens_per_run"], new_gate["tokens_per_run"])

                path.write_text(json.dumps(old), encoding="utf-8")
                usage.write_bytes(old_usage)
                resolve = generation_checkpoint_deltas.load_generation_checkpoint_document
                swapped = False

                def replace_after_read(candidate):
                    nonlocal swapped
                    checkpoint = resolve(candidate)
                    if Path(candidate) == path and not swapped:
                        swapped = True
                        path.write_text(json.dumps(new), encoding="utf-8")
                        usage.write_bytes(new_usage)
                    return checkpoint

                with patch.object(generation_checkpoint_deltas, "load_generation_checkpoint_document",
                                  side_effect=replace_after_read):
                    try:
                        character_traits.run_score(self.args)
                    except ValueError as exc:
                        self.assertIn("does not match", str(exc))
                        self.assertEqual(self.output.read_bytes(), new_report)
                    else:
                        self.assertIn(self.output.read_bytes(), (old_report, new_report))
                self.assertTrue(swapped)

    def test_legacy_trial_revisions_are_checked_before_report_replacement(self):
        for trial in (1, 2):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult")
        score = character_traits.run_score
        for runs, logs, trial in ((self.args.line_runs, self.args.line_logs, "line1"),
                                  (self.args.baseline_runs[0], self.args.baseline_logs[0], "cast")):
            path = runs / f"pdnc_alpha__{trial}{trait_usage.CHECKPOINT_SUFFIX}"
            log = logs / f"pdnc_alpha__{trial}.log"
            original = json.loads(path.read_bytes())
            changed = {**original, "named": [{**original["named"][0], "line_gender": "male"}]}
            for replacement in ("pair", "log", "checkpoint", "delta"):
                with self.subTest(trial=trial, replacement=replacement):
                    writer = generation_checkpoint_deltas.GenerationCheckpointDeltas(path, reset=True)
                    writer.save_checkpoint(original)
                    log.write_text("prompt=10 completion=10", encoding="utf-8")
                    score(self.args)
                    prior = self.output.read_bytes()

                    def swap(*_):
                        if replacement in ("pair", "checkpoint"):
                            writer.save_checkpoint(changed, compact=True)
                        elif replacement == "delta":
                            writer.save_checkpoint(changed)
                        if replacement in ("pair", "log"):
                            new_log = log.with_suffix(".new")
                            new_log.write_text("prompt=1 completion=2", encoding="utf-8")
                            new_log.replace(log)
                        return {}

                    with patch.object(character_traits, "provenance", side_effect=swap):
                        with self.assertRaisesRegex(ValueError, "legacy evidence changed"):
                            score(self.args)
                    self.assertEqual(self.output.read_bytes(), prior)

    def test_admitted_trial_requires_usable_token_log(self):
        for trial in (1, 2):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult")
        self.output.write_bytes(b"previous result")
        log = self.args.line_logs / "pdnc_alpha__line2.log"
        log.unlink()
        with self.assertRaisesRegex(ValueError, r"pdnc_alpha__line2.log: missing token log"):
            character_traits.run_score(self.args)
        log.write_text("prompt=0 completion=0")
        with self.assertRaisesRegex(ValueError, r"pdnc_alpha__line2.log: no usable token counts"):
            character_traits.run_score(self.args)
        log.write_text("tokens: prompt=10 completion=10\ntokens: prompt=? completion=900\n")
        with self.assertRaisesRegex(ValueError, r"pdnc_alpha__line2.log:2: incomplete token counts"):
            character_traits.run_score(self.args)
        log.write_text("tokens: prompt=10 completion=10")
        (self.args.baseline_logs[1] / "pdnc_alpha__cast.log").write_text(
            "prompt=10 completion=10\nprompt=900 completion=?\n"
        )
        with self.assertRaisesRegex(ValueError, r"pdnc_alpha__cast.log:2: incomplete token counts"):
            character_traits.run_score(self.args)
        self.assertEqual(self.output.read_bytes(), b"previous result")

    def test_terminal_transcripts_require_verified_count_only_evidence(self):
        for trial in (1, 2):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult")
        logs = [self.args.line_logs / "pdnc_alpha__line2.log",
                *(directory / "pdnc_alpha__cast.log" for directory in self.args.baseline_logs)]
        complete = "  finish_reason=stop | tokens: prompt=10 completion=10 | took 1.0s\n"
        for log in logs:
            self.output.write_bytes(b"previous result")
            for trace in (
                complete,
                complete * 2,
                "  finish_reason=stop | tokens: prompt=400 completion=500"
                " | tokens: prompt=10 completion=10 | took 1.0s\n",
                "\n" + "=" * 80 + "\nATTRIBUTE | attempt 1 | finish_reason=\n" + complete,
            ):
                with self.subTest(log=log, trace=trace):
                    log.write_text(trace, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "expected a verified count-only log"):
                        character_traits.run_score(self.args)
                    self.assertEqual(self.output.read_bytes(), b"previous result")
            log.write_text("tokens: prompt=10 completion=10\n", encoding="utf-8")
        character_traits.run_score(self.args)
        gate = json.loads(self.output.read_bytes())["gate"]
        self.assertEqual(gate["tokens_per_run"], {"line": 20, "base1": 20, "base2": 20})

    def test_experiment_captures_provider_usage_and_binds_it_to_the_checkpoint(self):
        import three_pass_generate as pipeline
        from experiments import background_speakers_ab as runner
        from experiments import trait_usage
        from generate_script import LLMGenParams

        self.add_cast(1, "adult")
        self.add_cast(2, "adult")
        self.add_line(1, "adult")
        source = 'Alice said. "I agree."'
        root = self.output.parent
        source_path = root / "book.txt"
        source_path.write_text(source, encoding="utf-8")
        seed = str(root / "seed.json")
        output = self.args.line_runs / "pdnc_alpha__line2.json"
        checkpoint_path = Path(pipeline.three_pass_checkpoint_path(str(output)))
        usage_path = output.with_suffix(".usage.json")
        params = LLMGenParams(max_tokens=500, temperature=.4, retry_initial_delay_seconds=0)
        fingerprint = pipeline.three_pass_fingerprint(source, "fixture", 6000, params)
        segmented = [{"type": "NARRATOR", "text": "Alice said."},
                     {"type": "SPOKEN", "text": "I agree."}]
        pipeline._save_three_pass_checkpoint(seed, fingerprint, "segment", segmented, 1, [], [],
                                            resolutions=["clean"])
        replies = iter((
            (None, 6, 4),
            ([{"n": 0, "speaker": "NARRATOR"}, {"n": 1, "speaker": "ALICE"}], 4, 6),
            ([{"n": 0, "instruct": "Calm."}, {"n": 1, "instruct": "Warm."}], 7, 3),
        ))

        def create(**kwargs):
            rows, prompt, completion = next(replies)
            print("  finish_reason=stop | tokens: prompt=400 completion=500 | took 0.1s")
            return SimpleNamespace(choices=[] if rows is None else [SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=json.dumps(rows)))],
                usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion))

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        def run(*, attribution_attempt_sink, on_completed_checkpoint=None):
            pipeline.run_three_pass(client, "fixture", source, params, chunk_size=6000,
                                    output_path=str(output), attribution_attempt_sink=attribution_attempt_sink,
                                    on_completed_checkpoint=on_completed_checkpoint)

        original_checkpoint = root / "generated-checkpoint.json"

        def generate_then_replace(**kwargs):
            run(**kwargs)
            checkpoint_path.rename(original_checkpoint)
            altered = {**json.loads(original_checkpoint.read_bytes()), "elapsed_s": {"other_run": 123}}
            checkpoint_path.write_text(json.dumps(altered), encoding="utf-8")

        argv = ["--source", str(source_path), "--output", str(output),
                "--pass1-checkpoint", pipeline.three_pass_checkpoint_path(seed),
                "--arm", "base", "--capture-usage"]
        with (
            patch.object(runner, "provenance", return_value={}),
            patch.object(runner, "install_arm"),
            patch.object(pipeline, "_load_three_pass_checkpoint", pipeline._load_three_pass_checkpoint),
            patch.object(pipeline, "main", side_effect=generate_then_replace) as generator,
        ):
            runner.main(argv)
            with self.assertRaisesRegex(SystemExit, "requires a fresh output"):
                runner.main(argv)
            self.assertEqual(generator.call_count, 1)
            with self.assertRaisesRegex(RuntimeError, "no later progress"):
                run(attribution_attempt_sink=[])
        with self.assertRaisesRegex(ValueError, "does not match"):
            trait_usage.get_log_tokens(usage_path.parent, checkpoint_path)
        original_checkpoint.replace(checkpoint_path)
        self.assertEqual(json.loads(usage_path.read_bytes())["provider_tokens"], [[6, 4], [4, 6]])
        saved = usage_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "incomplete token counts"):
            trait_usage.save_usage_file(usage_path, trait_usage.get_checkpoint_usage_digest(checkpoint_path), [
                {"prompt_tokens": 4, "completion_tokens": 6, "error": None},
                {"prompt_tokens": None, "completion_tokens": None,
                 "error": "no choices", "provider_response_received": True},
            ])
        self.assertEqual(usage_path.read_bytes(), saved)
        usage_path.rename(self.args.line_logs / usage_path.name)
        legacy = self.args.line_logs / "pdnc_alpha__line2.log"
        legacy.write_text("  finish_reason=stop | tokens: prompt=400 completion=500 | took 0.1s\n")
        character_traits.run_score(self.args)
        self.assertEqual(json.loads(self.output.read_bytes())["gate"]["tokens_per_run"],
                         {"line": 20, "base1": 20, "base2": 20})
        previous = self.output.read_bytes()
        # A stale receipt must refuse even if a legacy token file is available.
        legacy.write_text("prompt=1 completion=1")
        usage = self.args.line_logs / usage_path.name
        original = json.loads(usage.read_bytes())
        for invalid, diagnostic in (
            ({**original, "version": 1}, "invalid usage file"),
            ({**original, "checkpoint_sha256": "0" * 64}, "does not match"),
            ({**original, "provider_tokens": [[4, None]]}, "incomplete token counts"),
            ({**original, "provider_tokens": [[4, True]]}, "incomplete token counts"),
        ):
            with self.subTest(usage=invalid):
                usage.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, diagnostic):
                    character_traits.run_score(self.args)
                self.assertEqual(self.output.read_bytes(), previous)
        self.assertTrue(checkpoint_path.exists())

    def test_gender_gate_uses_correct_counts_before_rounding(self):
        names = [f"ALICE {index}" for index in range(1001)]
        (self.args.pdnc_dir / "data/folder/character_info.csv").write_text(
            "Main Name,Gender,Aliases\n" + "".join(f"{name},F,set()\n" for name in names))
        gold = [{"line": f"Test line {index}.", "expected_speaker": name}
                for index, name in enumerate(names)]
        (self.args.fixtures / "attribution_gold_pdnc_alpha.json").write_text(json.dumps({"entries": gold}))
        cast = [{"name": name, "aliases": [], "gender": "female", "age_group": "adult"} for name in names]
        (self.args.fixtures / "pdnc_alpha.cast.json").write_text(json.dumps({"cast": cast}))
        named = [{"text": row["line"], "speaker": row["expected_speaker"], "line_gender": "female"}
                 for row in gold]
        checkpoint = {"named": named, "segmented": [{"text": row["text"]} for row in named]}
        for trial in (1, 2):
            self.add_line(trial, "adult")
            (self.args.casts_a / f"pdnc_alpha__cast{trial}.json").write_text(json.dumps({"cast": cast}))
        for directory, arm in [(self.args.line_runs, "line1"), (self.args.line_runs, "line2"),
                               *((base, "cast") for base in self.args.baseline_runs)]:
            (directory / f"pdnc_alpha__{arm}{trait_usage.CHECKPOINT_SUFFIX}").write_text(json.dumps(checkpoint))
        for gender, correct, choice in (("female", 2002, "B (per line)"), ("male", 2001, "A (per character)")):
            named[0]["line_gender"] = gender
            (self.args.line_runs / f"pdnc_alpha__line1{trait_usage.CHECKPOINT_SUFFIX}").write_text(
                json.dumps(checkpoint))
            character_traits.run_score(self.args)
            result = json.loads(self.output.read_bytes())
            gate = result["gate"]
            self.assertEqual(gate["per_character_n"], 2002)
            self.assertEqual(sum(row["b"] == row["gold_gender"] for row in result["rows"]), correct)
            self.assertEqual([gate["gender_accuracy_pct"][arm] for arm in "ab"], [100.0, 100.0])
            self.assertEqual(gate["choose"], choice)

    def test_cost_gate_uses_exact_average_before_rounding(self):
        for trial in (1, 2):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult")
        for directory in self.args.baseline_logs:
            (directory / "pdnc_alpha__cast.log").write_text("prompt=10000 completion=0\n")
        for second_trial, expected in ((12500, True), (12501, False), (12508, False)):
            for trial, tokens in ((1, 12500), (2, second_trial)):
                (self.args.line_logs / f"pdnc_alpha__line{trial}.log").write_text(
                    f"prompt={tokens} completion=0\n")
            character_traits.run_score(self.args)
            gate = json.loads(self.output.read_bytes())["gate"]
            self.assertEqual(gate["token_rise_pct"], 25.0)
            self.assertIs(gate["cost_pass"], expected)
            self.assertEqual(gate["choose"], "B (per line)" if expected else "A (per character)")

    def test_report_serialization_failure_preserves_previous_report(self):
        for trial in (1, 2):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult")
        previous = b"prior report\r\n"
        self.output.write_bytes(previous)

        def fail_write(_value, handle, **_kwargs):
            handle.write('{"gate":')
            raise OSError("synthetic report write failure")

        with patch("utils.json.dump", side_effect=fail_write):
            with self.assertRaisesRegex(OSError, "synthetic report write failure"):
                character_traits.run_score(self.args)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_trial_without_named_coverage_stays_in_cohort_without_a_score(self):
        for trial in (1, 10):
            self.add_cast(trial, "adult")
            self.add_line(trial, "adult")
        path = self.args.line_runs / "pdnc_alpha__line10.json.threepass_checkpoint.json"
        path.write_text(path.read_text(encoding="utf-8").replace("I agree.", "We can leave."),
                        encoding="utf-8")
        character_traits.run_score(self.args)
        gate = json.loads(self.output.read_bytes())["gate"]
        self.assertEqual(gate["who_speaks_named_pct"], {
            "line1": 100.0, "line10": None, "base1": 100.0, "base2": 100.0,
        })
        self.assertEqual(gate["named_delta_pts"], 0.0)

    def test_rejects_one_matched_trial(self):
        self.add_cast(1, "adult")
        self.add_line(1, "adult")
        with self.assertRaisesRegex(ValueError, "at least two paired"):
            character_traits.run_score(self.args)
        self.assertFalse(self.output.exists())


class ExperimentCacheTests(unittest.TestCase):
    def test_zip_lookup_is_scoped_to_directory_in_both_entry_points(self):
        with tempfile.TemporaryDirectory() as temp:
            roots = [Path(temp) / name for name in ("first", "second")]
            for root in roots:
                root.mkdir()
                (root / "Demo, dataset.zip").touch()
            (roots[0] / "Other.zip").touch()
            for module in (library_voice_fidelity, library_voice_fidelity_resume_20260831):
                with self.subTest(entry_point=module.__name__):
                    for root in (*roots, roots[0]):
                        self.assertEqual(module.find_zip("demo_dataset", root),
                                         str(root / "Demo, dataset.zip"))
                    self.assertIsNone(module.find_zip("other", roots[1]))
                    cache = {}
                    self.assertEqual(module.find_zip("other", roots[0], cache),
                                     str(roots[0] / "Other.zip"))
                    self.assertIsNone(module.find_zip("other", roots[1], cache))

    def test_sensevoice_reuses_each_model_only_for_its_own_directory(self):
        def load(*, model, **kwargs):
            return SimpleNamespace(generate=lambda **request: [{"text": f"{model} {request['language']}"}])

        loader = Mock(side_effect=load)
        with apply_test_module_providers({"funasr": SimpleNamespace(AutoModel=loader)}):
            for model, language in (("synthetic/first", "en"), ("synthetic/second", "ja"),
                                    ("synthetic/first", "zh")):
                text, segments = asr_backends.run_sensevoice("synthetic.wav", model, language)
                self.assertEqual((text, segments), (f"{model} {language}", []))
        self.assertEqual([call.kwargs["model"] for call in loader.call_args_list],
                         ["synthetic/first", "synthetic/second"])


class EmptyStyleProfileTests(unittest.TestCase):
    def test_implicit_only_report_keeps_baseline_and_records_zero_overrides(self):
        entries = [{"id": "q", "line": "I agree.", "quote_type": "Implicit", "expected_speaker": "ALICE"}]
        rows = [{"arm": "baseline", "id": "book:q", "predicted": "UNKNOWN",
                 "correct": False, "candidates": ["ALICE"]}]
        with tempfile.TemporaryDirectory() as temp:
            baseline, inputs, output = (Path(temp) / name for name in ("baseline", "inputs", "output"))
            baseline.write_text(json.dumps({"rows": rows}), encoding="utf-8")
            inputs.write_text(json.dumps({"entries": entries}), encoding="utf-8")
            argv = ["selector", "--baseline", str(baseline), "--inputs", str(inputs), "--out", str(output)]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                character_style_selector.main()
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["rows"], [{"id": "q", "expected": "ALICE", "baseline": "UNKNOWN",
                                         "predicted": "UNKNOWN", "baseline_correct": False,
                                         "reason": "baseline_default", "candidates": ["ALICE"]}])
        summary = report["summary"]
        for key in ("overrides", "delta_points", "gained", "lost"):
            self.assertEqual(summary[key], 0, key)
        self.assertEqual(summary["n"], 1)
        self.assertEqual(summary["p_value"], 1.0)
        self.assertFalse(summary["advance"])

    def test_explicit_seed_without_any_ngrams_cannot_override(self):
        entries = [
            {"id": "e", "line": "Hi", "quote_type": "Explicit", "expected_speaker": "ALICE"},
            {"id": "q", "line": "I agree.", "quote_type": "Implicit", "expected_speaker": "ALICE"},
        ]
        rows = [
            {"arm": "baseline", "id": "e", "predicted": "ALICE", "correct": True},
            {"arm": "baseline", "id": "q", "predicted": "UNKNOWN", "correct": False},
        ]
        selected = character_style_selector.select(entries, rows)
        self.assertEqual([(row["predicted"], row["reason"]) for row in selected],
                         [("ALICE", "baseline_default"), ("UNKNOWN", "baseline_default")])
