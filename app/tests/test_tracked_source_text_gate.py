"""Tests for the single private-output guard, tracked source-text gate, and script rules.

Covers #3230 and #3231 using synthetic inputs only:
- ``app/experiments/private_data_guard.py`` (output routing + fail-loud readers)
- ``tools/audit/check_tracked_source_text.py`` (tracked + staged pre-commit gate)
- ``ExperimentRecord.write`` / ``enable_checkpoint`` tracked-path refusal
- Guarded writer/reader regressions (fixtures, pronunciation, listening, ledgers)
- Non-prose synthetic probe integrity and discriminability
- Bounded Hypothesis property rules via ``tests.hypothesis_profile``
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given
from hypothesis import strategies as st

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "app"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from experiments.manifest import ExperimentRecord
from experiments.private_data_guard import (
    PrivateInputUnavailableError,
    PrivateOutputPathError,
    ensure_private_output_path,
    get_private_output_path,
    is_counts_only_summary,
    require_private_file,
    require_private_json,
)
from experiments import proper_noun_pronunciation as pnp
from tools.audit import check_tracked_source_text as gate


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX"):
        env.pop(key, None)
    env.setdefault("GIT_AUTHOR_NAME", "test")
    env.setdefault("GIT_AUTHOR_EMAIL", "test@example.invalid")
    env.setdefault("GIT_COMMITTER_NAME", "test")
    env.setdefault("GIT_COMMITTER_EMAIL", "test@example.invalid")
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        env=env,
    )


def _init_scratch_repo(root: Path) -> Path:
    _git(root, "init", "-q")
    (root / ".gitignore").write_text("ab_test_runtime/local_only/\n", encoding="utf-8")
    (root / "ab_test_runtime" / "experiments").mkdir(parents=True, exist_ok=True)
    tracked = root / "ab_test_runtime" / "experiments" / "tracked_summary.json"
    tracked.write_text('{"counts": {"rows": 5}}\n', encoding="utf-8")
    _git(root, "add", ".gitignore", "ab_test_runtime/experiments/tracked_summary.json")
    _git(root, "commit", "-q", "-m", "initial")
    return root


class PrivateDataGuardTests(unittest.TestCase):
    def test_get_private_output_path_stays_under_local_only_and_rejects_escape(self):
        path = get_private_output_path("experiments/demo.json", repo=REPO)
        self.assertEqual(REPO / "ab_test_runtime" / "local_only" / "experiments" / "demo.json", path)
        with self.assertRaises(PrivateOutputPathError):
            get_private_output_path("/tmp/escape.json", repo=REPO)
        with self.assertRaises(PrivateOutputPathError):
            get_private_output_path("../escape.json", repo=REPO)

    def test_ensure_private_output_path_rules_in_git_repo(self):
        with tempfile.TemporaryDirectory() as outer, tempfile.TemporaryDirectory() as external:
            repo = _init_scratch_repo(Path(outer))
            tracked = repo / "ab_test_runtime" / "experiments" / "tracked_summary.json"
            untracked_visible = repo / "ab_test_runtime" / "experiments" / "new_private.json"
            ignored = repo / "ab_test_runtime" / "local_only" / "experiments" / "raw.json"
            ext_out = Path(external) / "raw.json"

            # External path and gitignored local_only path are allowed.
            self.assertEqual(ext_out, ensure_private_output_path(ext_out))
            self.assertEqual(ignored, ensure_private_output_path(ignored, repo=repo))

            # Private rows never go into a tracked file. A public result may be measured again.
            with self.assertRaises(PrivateOutputPathError):
                ensure_private_output_path(tracked, repo=repo)
            self.assertEqual(tracked, ensure_private_output_path(tracked, repo=repo, allow_public_source=True))

            # An ignore rule of this one PC does not make a results folder private.
            exclude = repo / ".git" / "info" / "exclude"
            exclude.parent.mkdir(parents=True, exist_ok=True)
            exclude.write_text("/ab_test_runtime/\n", encoding="utf-8")
            with self.assertRaises(PrivateOutputPathError):
                ensure_private_output_path(untracked_visible, repo=repo)
            self.assertEqual(ignored, ensure_private_output_path(ignored, repo=repo))

            # Non-ignored untracked in-repo file is refused for private outputs,
            # but allowed when explicitly marked public/synthetic.
            with self.assertRaises(PrivateOutputPathError):
                ensure_private_output_path(untracked_visible, repo=repo)
            self.assertEqual(
                untracked_visible,
                ensure_private_output_path(untracked_visible, repo=repo, allow_public_source=True),
            )

            # Symlink inside local_only pointing at a tracked file is refused.
            link = repo / "ab_test_runtime" / "local_only" / "sneaky_link.json"
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(tracked)
            with self.assertRaises(PrivateOutputPathError):
                ensure_private_output_path(link, repo=repo)

    def test_require_private_json_fails_loudly_on_missing_counts_only_and_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "absent.json"
            with self.assertRaises(PrivateInputUnavailableError):
                require_private_file(missing, label="demo input")
            with self.assertRaises(PrivateInputUnavailableError):
                require_private_json(missing, label="demo json")

            counts_only = root / "counts.json"
            counts_only.write_text('{"counts": {"rows": 12}}\n', encoding="utf-8")
            self.assertTrue(is_counts_only_summary(json.loads(counts_only.read_text())))
            with self.assertRaisesRegex(PrivateInputUnavailableError, "counts only"):
                require_private_json(counts_only, require_list_key="rows")
            self.assertTrue(is_counts_only_summary({"local_only": True}))
            self.assertFalse(is_counts_only_summary({"counts": {"rows": 1}, "rows": [{"id": 1}]}))

            synthetic = root / "synth.json"
            synthetic.write_text('{"synthetic": true, "entries": [{"id": "1"}]}\n', encoding="utf-8")
            with self.assertRaisesRegex(PrivateInputUnavailableError, "synthetic"):
                require_private_json(synthetic, require_list_key="entries", reject_synthetic=True)
            loaded = require_private_json(synthetic, require_list_key="entries", reject_synthetic=False)
            self.assertEqual(1, len(loaded["entries"]))

            incomplete = root / "incomplete.json"
            incomplete.write_text('{"rows": []}\n', encoding="utf-8")
            with self.assertRaisesRegex(PrivateInputUnavailableError, "non-empty 'rows'"):
                require_private_json(incomplete, require_list_key="rows")

    def test_experiment_record_refuses_tracked_path_and_allows_local_only(self):
        with tempfile.TemporaryDirectory() as outer:
            repo = _init_scratch_repo(Path(outer))
            gold = repo / "private_gold.json"
            gold.write_text(
                json.dumps({"entries": [{"id": "1", "line": "Synthetic line.", "expected_speaker": "ROWAN"}]}),
                encoding="utf-8",
            )
            env = {"loaded": True, "context_length": 4096, "parallel": 1, "verified_model": "demo"}
            record = ExperimentRecord(
                "demo_exp", str(repo), "demo", "http://127.0.0.1:8090/v1",
                str(gold), {"temperature": 0.0}, environment=env,
            )
            record.add("base", "1", "Synthetic line.", "ROWAN", "ROWAN", True)

            tracked = repo / "ab_test_runtime" / "experiments" / "tracked_summary.json"
            before = tracked.read_bytes()
            with self.assertRaises(PrivateOutputPathError):
                record.write(str(tracked))
            self.assertEqual(before, tracked.read_bytes())

            with self.assertRaises(PrivateOutputPathError):
                record.enable_checkpoint(str(tracked))

            local_out = repo / "ab_test_runtime" / "local_only" / "demo_run.json"
            written = record.write(str(local_out))
            self.assertEqual(str(local_out), written)
            self.assertTrue(local_out.is_file())


class TrackedSourceTextGateTests(unittest.TestCase):
    def test_live_repository_passes_tracked_source_text_gate(self):
        problems = gate.check_repository(REPO)
        self.assertEqual([], problems, f"Gate reported violations: {problems[:5]}")

    def test_pronunciation_lexicon_and_ledgers_follow_policy(self):
        import pronunciation
        self.assertEqual({}, pronunciation.load_lexicon())
        pron_doc = json.loads((REPO / "pronunciation.json").read_text(encoding="utf-8"))
        self.assertEqual({}, pron_doc.get("names"))

        # #3231: original 100/899 snapshot cleaned + fresh 133/1077 ledger beside it.
        old_ledger = json.loads(
            (REPO / "ab_test_runtime/audit/alias_correction_rescore.json").read_text(encoding="utf-8")
        )
        new_ledger = json.loads(
            (REPO / "ab_test_runtime/audit/alias_correction_rescore_current.json").read_text(encoding="utf-8")
        )
        self.assertEqual(100, old_ledger["artifacts_changed"])
        self.assertEqual(899, old_ledger["row_evaluations_changed"])
        self.assertEqual(133, new_ledger["artifacts_changed"])
        self.assertEqual(1077, new_ledger["row_evaluations_changed"])
        for doc in (old_ledger, new_ledger):
            self.assertNotIn("correction", doc)
            for item in doc["artifacts"]:
                self.assertNotIn("changed_ids", item)
                self.assertIn("artifact", item)
                self.assertIn("changed_row_evaluations", item)
                self.assertIsInstance(item.get("arms"), dict)
        self.assertIn("local", new_ledger["scope"].lower())

        # Routing counts replace untracked distill/routed dumps with neutral R01..R12 groups.
        routing = json.loads(
            (REPO / "ab_test_runtime/audit/routing_counts.json").read_text(encoding="utf-8")
        )
        self.assertEqual([f"R{i:02d}" for i in range(1, 13)], sorted(routing.keys()))

        # Pending licence manifest exists and every listed file is present.
        pending = gate.load_pending_licence_files()
        self.assertGreater(len(pending), 200)
        missing = [rel for rel in pending if not (REPO / rel).is_file()]
        self.assertEqual([], missing[:5])

    def test_gate_catches_planted_violations(self):
        planted_cases = [
            ("ab_test_runtime/distill/train__sample.jsonl", b'{"line":"hi"}\n', "forbidden"),
            ("ab_test_runtime/views/tts_adapter_demo.html", b"<html>hi</html>", "HTML"),
            ("ab_test_runtime/unseen_holdout/v1/holdout.json",
             json.dumps({"clips": [{"text": "Private book sentence."}]}).encode(), "raw field"),
            ("ab_test_runtime/experiments/raw_rows.json",
             json.dumps({"rows": [{"id": "1", "line": "Private sentence.", "expected": "ROWAN"}]}).encode(),
             "raw source/label"),
            ("ab_test_runtime/experiments/instruct_demo.json",
             json.dumps({"comparisons": [{"speaker": "MARA", "text": "Private passage."}]}).encode(),
             "raw source/label"),
            ("ab_test_runtime/experiments/lexicon_demo.json",
             json.dumps({"roots": ["/run/media/alice/books"], "counts": {"n": 1}}).encode(),
             "local machine"),
            ("pronunciation.json",
             json.dumps({"names": {"Rowan": ""}}).encode(), "empty placeholder"),
            ("ab_test_runtime/audit/alias_correction_rescore.json",
             json.dumps({"correction": {"from": "A", "to": "B"}, "artifacts": []}).encode(),
             "correction"),
            ("ab_test_runtime/audit/alias_correction_rescore_current.json",
             json.dumps({"artifacts": [{"artifact": "x.json", "changed_ids": ["1"]}]}).encode(),
             "changed_ids"),
            ("app/fixtures/attribution_gold_demo.json",
             json.dumps({"entries": [{"id": "1", "line": "Private.", "expected_speaker": "ROWAN"}]}).encode(),
             "synthetic"),
            ("app/experiments/nonprose_category_probes.json",
             json.dumps({"synthetic": True, "probes": [{"text": "ISBN 00", "source_sha256": "0" * 64}], "controls": []}).encode(),
             "controls"),
            ("app/experiments/pitch_profile_passages.json",
             json.dumps({"synthetic": True, "passages": [{"text": "Line.", "source_sha256": "0" * 64}]}).encode(),
             "sha256 mismatch"),
        ]
        for rel, payload, expected_fragment in planted_cases:
            with self.subTest(rel=rel):
                problems = gate.inspect_path_bytes(rel, payload)
                self.assertTrue(problems, f"Expected violation for {rel}")
                self.assertTrue(
                    any(expected_fragment.lower() in msg.lower() for msg in problems),
                    f"Expected {expected_fragment!r} in {problems!r}",
                )

    def test_staged_gate_blocks_private_rows_and_allows_counts_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_scratch_repo(Path(tmp))
            ok_file = repo / "ab_test_runtime" / "experiments" / "clean_counts.json"
            ok_file.write_text('{"counts": {"rows": 10, "correct": 8}}\n', encoding="utf-8")
            _git(repo, "add", "ab_test_runtime/experiments/clean_counts.json")
            self.assertEqual([], gate.check_staged(repo))
            self.assertEqual(0, gate.main(["--staged", "--repo", str(repo)]))

            bad_file = repo / "ab_test_runtime" / "experiments" / "leaked.json"
            bad_file.write_text(
                json.dumps({"rows": [{"id": "1", "line": "Private quote.", "expected": "MARA"}]}),
                encoding="utf-8",
            )
            _git(repo, "add", "ab_test_runtime/experiments/leaked.json")
            staged_problems = gate.check_staged(repo)
            self.assertEqual(1, len(staged_problems))
            self.assertIn("leaked.json", staged_problems[0])
            self.assertEqual(1, gate.main(["--staged", "--repo", str(repo)]))

            # A clean file that is already committed is read again when it changes.
            _git(repo, "rm", "-q", "--cached", "ab_test_runtime/experiments/leaked.json")
            _git(repo, "commit", "-q", "-m", "clean counts")
            ok_file.write_text(bad_file.read_text(encoding="utf-8"), encoding="utf-8")
            _git(repo, "add", "ab_test_runtime/experiments/clean_counts.json")
            self.assertIn("clean_counts.json", "".join(gate.check_staged(repo)))

            # The app's own book files are refused by name, wherever the gate looks.
            (repo / "chunks.json").write_text("[]", encoding="utf-8")
            _git(repo, "add", "-f", "chunks.json")
            for check in (gate.check_staged, gate.check_repository):
                self.assertIn("chunks.json", "".join(check(repo)))


class NoWayBackTests(unittest.TestCase):
    """Every shape in which book text came back, or could come back, into a commit."""

    LINE = "The lantern on the pier went out before anyone reached the boat."
    ROOT = "ab_test_runtime/experiments/"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def problems(self, name, document, register=None):
        raw = document if isinstance(document, bytes) else json.dumps(document, ensure_ascii=False).encode()
        return gate.inspect_path_bytes(name, raw, register=register or gate.SourceRegister(self.root))

    def test_text_is_refused_in_any_key_container_and_format(self):
        line = self.LINE
        leaks = {
            "not_made_up.json": {"synthetic": False, "rows": [{"text": line}]},
            "answer_counts.json": {"runs": [{"named": {"n": 2, "answers": {"MIRTA VANTOR": 2}}}]},
            "chat.json": {"messages": [{"role": "user", "content": line}]},
            "nested.json": {"books": [{"arms": {"a": [{"text": line}]}}]},
            "summary.json": {"summary": {"worst": [{"heard": line}]}},
            "five_words.json": {"worst": [{"heard": "Tie the second rope now."}]},
            "meta.json": {"meta": {"sample": line}},
            "list.json": {"rows": [{"text": [line, line]}]},
            "keys.json": {"by_line": {line: 3}},
            "label.json": {"rows": [{"speaker": "MARA VANCE", "correct": True}]},
            "answer.json": {"arms": [{"gold": "Mara", "pred": "Ilya"}]},
            "japanese.json": {"rows": [{"heard": "\u6e2f\u306e\u706f\u308a\u304c\u6d88\u3048\u305f\u3002"}]},
            "named_dracor_kokoro.json": {"rows": [{"text": line}]},
            "UPPER.JSON": {"rows": [{"text": line}]},
            "bom.json": b"\xef\xbb\xbf" + json.dumps({"rows": [{"text": line}]}).encode(),
            "broken.json": json.dumps({"rows": [{"text": line}]}).encode()[:-2],
            "rows.jsonl": json.dumps({"i": 1, "text": line}).encode() + b"\n",
            "rows.csv": f"id,text\n1,{line}\n".encode(),
            "notes.txt": line.encode(),
            "run.partial_ckpt": line.encode(),
            "new_campaign/run.log": f"12:01 heard: {line}\n".encode(),
            "unseen_three_pass_20260815/new_run.log": f"12:01 heard: {line}\n".encode(),
            "rows.json.gz": b"\x1f\x8b\x08\x00binary",
        }
        for name, document in leaks.items():
            with self.subTest(name=name):
                self.assertTrue(self.problems(self.ROOT + name, document), f"{name} got through")
        for name in ("scripts/my_book.json", "annotated_script.json", "voice_config.json", "chunks.json",
                     "character_aliases.json", "voice_library.json"):
            with self.subTest(name=name):
                self.assertTrue(gate.inspect_path_bytes(name, b"{}", register=gate.SourceRegister(self.root)))

    def test_ordinary_results_pass_and_public_text_needs_one_register_line(self):
        for name, document in {
            "scores.json": {"rows": [{"id": "b1:L12", "line": "L12", "predicted": "pass", "correct": True}],
                            "prompt": "michel2", "verdict": "The second arm was slower on every one of the books."},
            "voices.json": {"rows": [{"speaker": "af_heart", "wer": 0.02}, {"speaker": "NARRATOR", "wer": 0.1}]},
            "made_up.json": {"synthetic": True, "rows": [{"speaker": "MARA", "text": self.LINE}]},
            "numbers.csv": b"id,arm,n\n1,base,20\n",
        }.items():
            with self.subTest(name=name):
                self.assertEqual([], self.problems(self.ROOT + name, document))
        name = "app/fixtures/attribution_gold_public_novel.json"
        document = {"entries": [{"line": self.LINE, "expected_speaker": "MARA"}]}
        self.assertTrue(self.problems(name, document))
        register = self.root / gate.SOURCE_REGISTER
        register.parent.mkdir(parents=True)
        register.write_text(json.dumps({"sources": {"gutenberg": {"licence": "public domain", "paths": [name]}}}))
        self.assertEqual([], [p for p in self.problems(name, document) if "holds text" in p])

    def test_a_file_checked_by_hand_is_checked_again_after_a_change(self):
        name = self.ROOT + "ratings.json"
        raw = json.dumps({"rows": [{"text": self.LINE}]}).encode()
        register = self.root / gate.SOURCE_REGISTER
        register.parent.mkdir(parents=True)
        register.write_text(json.dumps({"reviewed": {name: hashlib.sha256(raw).hexdigest()[:16]}}))
        self.assertEqual([], self.problems(name, raw))
        self.assertTrue(self.problems(name, raw + b" "))

    def test_guard_works_with_a_translated_git_and_refuses_a_hard_link(self):
        from experiments import private_data_guard as guard
        repo = _init_scratch_repo(self.root)
        with patch.dict(os.environ, {"LC_ALL": "de_DE.UTF-8"}):
            self.assertEqual("C", guard._git_clean_env()["LC_ALL"])
        # Brackets in a file name are letters, not a pattern that finds tracked_summary.json.
        self.assertFalse(guard._is_git_tracked(repo, f"{self.ROOT}/[t]racked_summary.json"))
        german = subprocess.CompletedProcess([], 1, b"", "Fehler: Pfad stimmt mit keiner Datei \u00fcberein".encode())
        with patch.object(guard.subprocess, "run", return_value=german):
            self.assertFalse(guard._is_git_tracked(repo, "ab_test_runtime/local_only/new.json"))
        tracked = repo / self.ROOT / "tracked_summary.json"
        link = repo / "ab_test_runtime" / "local_only" / "link.json"
        link.parent.mkdir(parents=True)
        os.link(tracked, link)
        with self.assertRaisesRegex(PrivateOutputPathError, "hard link"):
            ensure_private_output_path(link)

    def test_public_input_is_decided_by_the_register_and_not_by_a_word_in_the_name(self):
        from experiments.private_data_guard import is_public_input
        for name in ("pdnc_emma", "setcx18"):  # a public novel, and a made-up fixture
            self.assertTrue(is_public_input(f"app/fixtures/attribution_gold_{name}.json"), name)
        repo = _init_scratch_repo(self.root)
        rows = {"entries": [{"id": "1", "line": self.LINE, "expected_speaker": "ROWAN"}]}
        private = repo / "attribution_gold_kokoro_dracor.json"
        private.write_text(json.dumps(rows))
        public = repo / "attribution_gold_made_up.json"
        public.write_text(json.dumps({"synthetic": True, **rows}))
        self.assertFalse(is_public_input(private, repo=repo))
        out = repo / self.ROOT / "tracked_summary.json"
        for golds, allowed in ((public, True), ([public, private], False), (private, False)):
            record = ExperimentRecord("demo", str(repo), "demo", "http://127.0.0.1:1/v1",
                                      [str(g) for g in golds] if isinstance(golds, list) else str(golds),
                                      {"temperature": 0.0}, environment={"loaded": True})
            with self.subTest(golds=golds):
                if allowed:
                    record.enable_checkpoint(str(out) + ".ckpt")
                else:
                    with self.assertRaises(PrivateOutputPathError):
                        record.enable_checkpoint(str(out) + ".ckpt")

    def test_writers_that_put_rows_back_refuse_a_path_that_git_would_take(self):
        out = ["--out", str(REPO / self.ROOT / "zz_guard_demo.json")]
        for script, extra in (("instruct_audit", []), ("reference_intervention", []),
                              ("production_trigram_audit", ["--scripts", "x", "--sources", "x"]),
                              ("elson_trigram", ["--artifact", "x"]),
                              ("custom_voice_instruct_drift", ["--script", "x"])):
            with self.subTest(script=script):
                result = subprocess.run([sys.executable, str(APP / "experiments" / f"{script}.py"), *extra, *out],
                                        capture_output=True, text=True, timeout=120)
                self.assertNotEqual(0, result.returncode)
                self.assertRegex(result.stderr, "Refusing to write raw private output")

    def test_labelling_steps_share_one_ignored_folder(self):
        from experiments.finalise_fixture import get_default_bundle_path
        expected = REPO / "ab_test_runtime" / "fixtures_draft" / "labelling_bundle__demo.json"
        self.assertEqual(expected, get_default_bundle_path("demo"))
        self.assertEqual(expected, ensure_private_output_path(expected))
        for script in ("make_fixture", "ingest_judgements", "judge_prompts"):
            source = (APP / "experiments" / f"{script}.py").read_text(encoding="utf-8")
            self.assertRegex(source, r'"ab_test_runtime"(?:,| /) "fixtures_draft"(?:,| /) f"labelling_bundle__', script)

    def test_score_summary_keeps_run_details_and_refuses_text_in_them(self):
        from tools.audit.audit_experiment_artifacts import classify_artifact, get_score_groups
        self.assertEqual(1234, classify_artifact(str(REPO / self.ROOT / "reference_rank1_pilot.json"))["seed"])
        document = {"counts": {"rows": 4, "correct": 2, "answered": 4},
                    "score_groups": [{"book": "b1", "arm": "base", "n": 4, "correct": 2, "accuracy_pct": 50.0}],
                    "run": {"model": "demo/model-8b", "ctx": "4096"}, "summary": {"base": {"n": 4}}}
        self.assertEqual(document["score_groups"], get_score_groups(document))
        for change in ({"run": {"model": self.LINE}}, {"run": {"heard": "x"}}, {"summary": {"base": self.LINE}},
                       {"counts": {**document["counts"], "rows": 5}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                get_score_groups({**document, **change})
        with open(REPO / "results_index.csv", encoding="utf-8", newline="") as handle:
            counted = [row for row in csv.DictReader(handle) if row["validation"] == "counts only"]
        self.assertGreater(len(counted), 1000)
        self.assertEqual([], [row["artifact"] for row in counted if not row["experiment"]])


@unittest.skipIf(os.name == "nt", "the hooks need bash")
class HookTests(unittest.TestCase):
    """The real hooks, in a clone that has no app environment."""

    LEAK = "ab_test_runtime/experiments/leak.json"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo with space"
        self.repo.mkdir()
        _init_scratch_repo(self.repo)
        for relative in (".githooks/pre-merge-commit", "tools/check_staged_source_text.sh", "tools/regen_derived.sh",
                         "tools/audit/check_tracked_source_text.py", "tools/audit/tracked_text_sources.json",
                         "tools/audit/pending_licence_files.json"):
            target = self.repo / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((REPO / relative).read_bytes())
            target.chmod(0o755)
        # Only the first step of pre-commit: the rest needs the whole project.
        first = (REPO / ".githooks/pre-commit").read_text(encoding="utf-8").split("# The regeneration takes")[0]
        self.assertIn("check_staged_source_text.sh", first)
        (self.repo / ".githooks/pre-commit").write_text(first, encoding="utf-8")
        (self.repo / ".githooks/pre-commit").chmod(0o755)
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "hooks")
        _git(self.repo, "branch", "old")
        _git(self.repo, "config", "core.hooksPath", ".githooks")

    def write_leak(self, root):
        (root / self.LEAK).write_text(json.dumps({"rows": [{"text": NoWayBackTests.LINE}]}), encoding="utf-8")
        _git(root, "add", self.LEAK)

    def test_commit_in_a_linked_worktree_is_refused_without_an_app_environment(self):
        linked = self.repo.parent / "linked"
        _git(self.repo, "worktree", "add", "-q", str(linked), "old")
        for root in (self.repo, linked):
            for extra in ((), ("--", self.LEAK)):
                with self.subTest(root=root.name, extra=extra):
                    self.write_leak(root)
                    with self.assertRaises(subprocess.CalledProcessError) as caught:
                        _git(root, "commit", "-q", "-m", "leak", *extra)
                    self.assertIn(b"leak.json", caught.exception.stderr)

    def test_clean_merge_of_an_old_branch_with_a_private_file_is_refused(self):
        _git(self.repo, "checkout", "-q", "old")
        self.write_leak(self.repo)
        _git(self.repo, "-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", "before the cleanup")
        _git(self.repo, "checkout", "-q", "-")
        (self.repo / "other.txt").write_text("x", encoding="utf-8")
        _git(self.repo, "add", "other.txt")
        _git(self.repo, "commit", "-q", "-m", "main moved")
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            _git(self.repo, "merge", "-q", "--no-edit", "old")
        self.assertIn(b"leak.json", caught.exception.stderr)


class ScriptGuardsAndRegressionTests(unittest.TestCase):
    def test_proper_noun_pronunciation_literal_pattern_and_tracked_refusal(self):
        # Parenthesized character names must be matched literally, never as regex groups.
        pattern = pnp.compile_literal_name_pattern("Tessa (Young)")
        self.assertIsNotNone(pattern.search("Later Tessa (Young) arrived."))
        self.assertIsNone(pattern.search("Later Tessa Young arrived."))
        self.assertIsNone(pattern.search("Later xTessa (Young) arrived."))

        chunks = [
            {"text": "Tessa (Young) opened the wooden lantern door carefully and stepped out into the quiet courtyard."},
            {"text": "Tessa Young walked past the harbour gate in silence without looking back at the sea."},
            {"text": "She heard Tessa (Young) calling from the north bridge while the bells rang across town."},
        ]
        selected = pnp.select_consistency_lines(
            chunks, "Tessa (Young)", limit=5, classify_fn=lambda _t: "prose",
        )
        self.assertEqual([chunks[0], chunks[2]], selected)

        # No hardcoded private defaults: omitting --substitutes-file / --consistency-name exits 2.
        with self.assertRaises(SystemExit) as cm:
            pnp.main([])
        self.assertEqual(2, cm.exception.code)

        # Tracked output path is refused before loading models or inputs.
        tracked = str(REPO / "ab_test_runtime" / "experiments" / "proper_noun_pronunciation.json")
        with self.assertRaises(PrivateOutputPathError):
            pnp.main([
                "--substitutes-file", "/nonexistent/subs.json",
                "--consistency-name", "Tessa (Young)",
                "--out", tracked,
            ])

    def test_finalise_fixture_refuses_tracked_path_and_preserves_aliases(self):
        from experiments import finalise_fixture
        tracked = str(REPO / "app" / "fixtures" / "attribution_gold_seriesb03.json")
        with self.assertRaises(PrivateOutputPathError):
            finalise_fixture.finalise("demo", "/nonexistent/bundle.json", tracked)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bundle.json"
            bundle.write_text(json.dumps({
                "book": "demo",
                "entries": [
                    {"id": "0001", "line": "Synthetic spoken line.", "expected_speaker": "MARA", "note": "direct"},
                ],
                "aliases": [["MARA", "MARA VANCE"]],
            }), encoding="utf-8")
            out = root / "gold_demo.json"
            finalise_fixture.finalise("demo", bundle, out)
            written = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(1, len(written["entries"]))
            self.assertEqual("MARA", written["entries"][0]["expected_speaker"])
            self.assertIn(["MARA", "MARA VANCE"], written["aliases"])

            # Re-finalising merges new alias groups with prior alias groups.
            bundle2 = root / "bundle2.json"
            bundle2.write_text(json.dumps({
                "book": "demo",
                "entries": [
                    {"id": "0001", "line": "Synthetic spoken line.", "expected_speaker": "MARA", "note": "direct"},
                ],
                "aliases": [["MARA", "M. VANCE"]],
            }), encoding="utf-8")
            finalise_fixture.finalise("demo", bundle2, out)
            merged = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual([["M. VANCE", "MARA", "MARA VANCE"]], merged["aliases"])

            # Corrupt existing fixture is refused loudly rather than silently clobbered.
            out.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                finalise_fixture.finalise("demo", bundle, out)

    def test_readers_fail_loudly_on_counts_only_repo_summaries(self):
        from experiments import (
            confidence,
            lexicon_from_measurements,
            nonprose_replication,
            pair_e_row,
            shipping_readiness,
        )
        counts_exp = REPO / "ab_test_runtime" / "experiments" / "lora_serving_eval__local-rocm-lora.json"
        self.assertTrue(counts_exp.is_file())
        with self.assertRaises(ValueError):
            shipping_readiness.get_paired_serving_run(str(counts_exp))

        respell_counts = REPO / "ab_test_runtime" / "experiments" / "respelling_measure_rescored.json"
        with self.assertRaises(PrivateInputUnavailableError):
            pair_e_row.load(str(respell_counts))
        with self.assertRaises(PrivateInputUnavailableError):
            lexicon_from_measurements.load(str(respell_counts))

        nonprose_counts = REPO / "ab_test_runtime" / "experiments" / "prose_vs_nonprose_v3.json"
        with self.assertRaises(ValueError):
            nonprose_replication.load_selected_pairs(str(nonprose_counts), 2)

        conf_counts = REPO / "ab_test_runtime" / "experiments" / "closed_set__seriesb03__qwen__qwen3-14b__local-llamacpp.json"
        with self.assertRaises(PrivateInputUnavailableError):
            confidence.load(str(conf_counts))


class NonProseSyntheticProbeQualityTests(unittest.TestCase):
    def test_nonprose_probes_have_valid_digests_and_discriminate_from_prose(self):
        from experiments.prose_vs_nonprose import nonprose_score

        path = REPO / "app" / "experiments" / "nonprose_category_probes.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(doc.get("synthetic"))
        probes = doc["probes"]
        controls = doc["controls"]
        self.assertEqual(24, len(probes))
        self.assertEqual(24, len(controls))
        self.assertEqual(6, len({p["category"] for p in probes}))

        # Verify every digest matches its text.
        for item in probes + controls:
            text = " ".join(item["text"].split())
            expected = hashlib.sha256(text.encode("utf-8")).hexdigest()
            self.assertEqual(expected, item["source_sha256"])

        # Synthetic non-prose probes must score materially higher than their prose controls
        # so an all-prose replacement mutant cannot pass silently.
        probe_mean = sum(nonprose_score(p["text"]) for p in probes) / len(probes)
        control_mean = sum(nonprose_score(c["text"]) for c in controls) / len(controls)
        self.assertGreater(probe_mean, control_mean + 0.20)
        self.assertEqual([], gate.inspect_json_document("app/experiments/nonprose_category_probes.json", doc))


class TrackedSourceTextPropertyTests(unittest.TestCase):
    @given(
        container=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=16).filter(
            lambda key: key not in gate.OWN_TEXT_KEYS),
        field=st.sampled_from(["text", "raw_response", "reasoning", "expected_speaker", "transcript"]),
        value=st.text(alphabet=st.characters(min_codepoint=33, max_codepoint=126), min_size=1, max_size=40),
    )
    @example(container="comparisons", field="text", value="Sample line.")
    def test_property_gate_always_rejects_raw_text_in_any_container(
        self, container: str, field: str, value: str,
    ):
        doc = {container: [{field: value}]}
        problems = gate.inspect_json_document("ab_test_runtime/experiments/generated_probe.json", doc)
        self.assertTrue(problems, f"Gate missed {container}[].{field}")

    @given(
        counts=st.dictionaries(
            keys=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=16),
            values=st.integers(min_value=0, max_value=100000),
            min_size=1,
            max_size=10,
        )
    )
    def test_property_gate_always_accepts_numeric_counts_only_summaries(self, counts: dict[str, int]):
        doc = {"counts": counts}
        self.assertTrue(is_counts_only_summary(doc))
        self.assertEqual(
            [],
            gate.inspect_json_document("ab_test_runtime/experiments/generated_counts.json", doc),
        )

    @given(
        base=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz", min_size=2, max_size=12),
        tag=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz", min_size=2, max_size=8),
        wrapper=st.sampled_from([("(", ")"), ("[", "]"), (".", "."), ("+", "*"), ("?", "!")]),
    )
    @example(base="Tessa", tag="Young", wrapper=("(", ")"))
    def test_property_literal_name_pattern_handles_regex_metacharacters(
        self, base: str, tag: str, wrapper: tuple[str, str],
    ):
        name = f"{base} {wrapper[0]}{tag}{wrapper[1]}"
        pattern = pnp.compile_literal_name_pattern(name)
        self.assertIsNotNone(pattern.search(f"Look at {name} now."))
        # Prefix-glued word character before leading alpha base must not match.
        self.assertIsNone(pattern.search(f"Look at z{name} now."))
        # Variant with metacharacters stripped must not match.
        stripped = f"{base} {tag}"
        self.assertIsNone(pattern.search(f"Look at {stripped} now."))


class CountsOnlyReaderFailFastTests(unittest.TestCase):
    """Readers of now-counts-only artifacts must fail fast with local-data guidance."""

    def test_stage4_and_stage7_validators_refuse_counts_only_artifacts(self):
        import run_stage4_checkpoint as stage4
        import run_stage7_pitch as stage7
        from experiments import pitch_profile_matrix as pitch

        stage4_path = REPO / "ab_test_runtime/experiments/nonprose_replication_pilot.json"
        with self.assertRaisesRegex(stage4.ArtifactValidationError, "counts only"):
            stage4.validate_stage4_artifact(str(stage4_path), 4)

        pitch_path = REPO / "ab_test_runtime/experiments/pitch_profile_matrix_pilot.json"
        with self.assertRaisesRegex(pitch.PitchProfileError, "counts only"):
            pitch.validate_artifact(str(pitch_path), expected_count=4)
        pitch_doc = json.loads(pitch_path.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(RuntimeError, "counts only"):
            stage7.require_pilot_gate(pitch_doc)

    def test_respelling_completion_and_measure_respellings_fail_fast_on_counts_only(self):
        from experiments import measure_respellings as mr
        from experiments import respelling_completion as rc

        partial_path = REPO / "ab_test_runtime/experiments/respelling_e_row__ay_n1200.json"
        state, err = rc.get_respelling_completion_state(str(partial_path), 1200)
        self.assertEqual(2, state)
        self.assertIsNotNone(err)
        self.assertIn("counts only", err)
        self.assertIn("counts only", rc.get_respelling_document_completion_error({"counts": {"rows": 1200}}, 1200))
        proc = subprocess.run(
            [sys.executable, str(REPO / "app/experiments/respelling_completion.py"),
             str(partial_path), "1200", "--refuse-unreadable"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(2, proc.returncode, proc.stderr)
        self.assertIn("counts only", proc.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidates = root / "candidates.json"
            candidates.write_text(json.dumps({
                "candidates": [{"term": "demo", "kana": "ケケ", "books": 10, "series": 2, "verdict": "ja"}],
            }), encoding="utf-8")
            out = root / "out.json"

            # --only-failed pointing at checked-in counts-only respelling_measure.json
            only_failed_path = REPO / "ab_test_runtime/experiments/respelling_measure.json"
            argv = [
                "measure_respellings.py",
                "--candidates", str(candidates),
                "--only-failed", str(only_failed_path),
                "--out", str(out),
            ]
            with patch.object(sys, "argv", argv), \
                 patch("experiments.asr_backends.to_reading", return_value="keke"):
                with self.assertRaisesRegex(PrivateInputUnavailableError, "counts only"):
                    mr.main()

            # --only-failed pointing at a non-summary artifact with empty results also fails fast.
            empty_prior = root / "empty_prior.json"
            empty_prior.write_text('{"results": []}\n', encoding="utf-8")
            argv_empty = [
                "measure_respellings.py",
                "--candidates", str(candidates),
                "--only-failed", str(empty_prior),
                "--out", str(out),
            ]
            with patch.object(sys, "argv", argv_empty), \
                 patch("experiments.asr_backends.to_reading", return_value="keke"):
                with self.assertRaisesRegex(PrivateInputUnavailableError, "non-empty 'results'"):
                    mr.main()

            # --term-books pointing at checked-in counts-only shipped_book_lexicon_coverage.json
            term_books_path = REPO / "ab_test_runtime/experiments/shipped_book_lexicon_coverage.json"
            argv_tb = [
                "measure_respellings.py",
                "--candidates", str(candidates),
                "--terms", "demo",
                "--term-books", str(term_books_path),
                "--out", str(out),
            ]
            with patch.object(sys, "argv", argv_tb), \
                 patch("experiments.asr_backends.to_reading", return_value="keke"):
                with self.assertRaisesRegex(PrivateInputUnavailableError, "counts only"):
                    mr.main()

    def test_retrain_serving_and_listening_readers_fail_fast_on_counts_only_or_missing(self):
        import types
        from experiments import adapter_listening as al
        from experiments import retrain_honest as rh
        from experiments import second_rater_package as srp
        from experiments import serving_results as sr

        retrain_path = REPO / "ab_test_runtime/experiments/reference_rank1_pilot.json"
        dummy_args = types.SimpleNamespace(
            epochs=6, lora_r=64, lora_alpha=128, seed=1234,
            reference_rank=1, eval_lines=8, use_medoid=True, medoid_clips=14,
            adapters=["demo"], controls=[],
        )
        with self.assertRaisesRegex(ValueError, "counts only"):
            rh.get_completed_retrain_result(str(retrain_path), dummy_args)
        with self.assertRaisesRegex(ValueError, "counts only"):
            rh.load_resumed_results(str(retrain_path), True, 1234, 1, 8, dummy_args)

        with self.assertRaisesRegex(ValueError, "counts only"):
            sr.get_complete_serving_rows({"counts": {"rows": 2}})

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(al, "HOLDOUT", tmp):
                with self.assertRaisesRegex(PrivateInputUnavailableError, "holdout metadata"):
                    al._text("demo_adapter", 0)
            out_dir = Path(tmp) / "pkg"
            with self.assertRaises(srp.PackageError):
                srp.build(
                    str(out_dir),
                    str(Path(tmp) / "pub.json"),
                    str(Path(tmp) / "key.json"),
                    seed=1, lines=1, data_root=tmp,
                )
            # When WAV clips exist but holdout metadata.jsonl is absent, fail fast clearly.
            import wave
            adapter = srp.PAIRS[0][0]
            wav_targets = [
                Path(tmp) / "ab_test_runtime/guarded_holdout" / adapter / "val/unseen_000.wav",
                Path(tmp) / "lora_models" / adapter / "identity_check/check_0.wav",
                Path(tmp) / "ab_test_runtime/tight_rebuild" / adapter / "tight/adapter/identity_check/check_0.wav",
            ]
            for wav_path in wav_targets:
                wav_path.parent.mkdir(parents=True, exist_ok=True)
                with wave.open(str(wav_path), "wb") as fh:
                    fh.setnchannels(1)
                    fh.setsampwidth(2)
                    fh.setframerate(16000)
                    fh.writeframes(b"\0\0" * 600)
            with self.assertRaisesRegex(PrivateInputUnavailableError, "holdout metadata"):
                srp.build(
                    str(Path(tmp) / "pkg2"),
                    str(Path(tmp) / "pub2.json"),
                    str(Path(tmp) / "key2.json"),
                    seed=1, lines=1, data_root=tmp,
                )

            # shipped_book_lexicon_coverage refuses counts-only triage file instead of silently ignoring it.
            from experiments import shipped_book_lexicon_coverage as sblc
            triage_path = REPO / "ab_test_runtime/experiments/shipped_term_triage.json"
            argv = [
                "shipped_book_lexicon_coverage.py",
                "--triage", str(triage_path),
                "--out", str(Path(tmp) / "cov.json"),
            ]
            fake_scan = (set(), set(), set(), ["Book.json"], {"Book": 1}, {"demo": {"Book"}}, True)
            with patch.object(sys, "argv", argv), patch.object(sblc, "scan", return_value=fake_scan):
                with self.assertRaisesRegex(PrivateInputUnavailableError, "counts only"):
                    sblc.main()


if __name__ == "__main__":
    unittest.main()
