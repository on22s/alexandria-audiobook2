"""Synthetic-repository tests for provenance re-anchoring and history-reading checks."""
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tests.test_support import get_isolated_git_environment, isolate_git_environment

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _git(cwd, *args, input_bytes=None):
    return subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
        cwd=str(cwd),
        input=input_bytes,
        capture_output=True,
        check=True,
        env=get_isolated_git_environment(),
    )


def _rev_parse(cwd, rev="HEAD"):
    return _git(cwd, "rev-parse", rev).stdout.decode("ascii").strip()


def _commit_all(cwd, message, timestamp):
    env = get_isolated_git_environment()
    env["GIT_AUTHOR_DATE"] = f"{timestamp} +0000"
    env["GIT_COMMITTER_DATE"] = f"{timestamp} +0000"
    subprocess.run(["git", "add", "-A"], cwd=str(cwd), check=True, env=env, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         "commit", "-q", "-m", message],
        cwd=str(cwd),
        check=True,
        env=env,
        capture_output=True,
    )
    return _rev_parse(cwd)


def _rewrite_repo_with_filter(archive_repo: Path, rewritten_repo: Path, map_path: Path,
                              text_replace: tuple[str, str], path_renames: dict[str, str]):
    """Replay linear history of archive_repo into rewritten_repo, rewriting bytes and paths.

    Produces a standard git-filter-repo format commit-map (header + '<old> <new>' lines).
    """
    old_token, new_token = text_replace
    old_b = old_token.encode("utf-8")
    new_b = new_token.encode("utf-8")

    commits = _git(archive_repo, "rev-list", "--reverse", "refs/heads/main").stdout.decode("ascii").splitlines()
    _git(rewritten_repo, "init", "-q", "-b", "main")
    _git(rewritten_repo, "config", "core.autocrlf", "false")

    commit_map = {}
    for old_sha in commits:
        meta = _git(archive_repo, "show", "-s", "--format=%at%n%B", old_sha).stdout.decode("utf-8")
        ts, msg = meta.split("\n", 1)
        msg = msg.replace(old_token, new_token).rstrip("\n")

        # Clear working tree (keep .git)
        for child in list(rewritten_repo.iterdir()):
            if child.name == ".git":
                continue
            if child.is_dir() and not child.is_symlink():
                import shutil
                shutil.rmtree(child)
            else:
                child.unlink()

        listing = _git(archive_repo, "ls-tree", "-rz", old_sha).stdout
        for rec in listing.split(b"\0"):
            if not rec:
                continue
            hdr, raw_rel = rec.split(b"\t", 1)
            mode, _otype, oid = hdr.split()
            rel = raw_rel.decode("utf-8")
            new_rel = path_renames.get(rel, rel)
            blob = _git(archive_repo, "cat-file", "blob", oid.decode("ascii")).stdout
            new_blob = blob.replace(old_b, new_b)
            target = rewritten_repo / new_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(new_blob)

        new_sha = _commit_all(rewritten_repo, msg, int(ts))
        commit_map[old_sha] = new_sha

    lines = ["old                                      new\n"]
    for old_sha, new_sha in commit_map.items():
        lines.append(f"{old_sha} {new_sha}\n")
    map_path.write_text("".join(lines), encoding="ascii", newline="\n")
    return commit_map


def _commit_reanchored_tree(worktree):
    """Commit the tool's output, as the runbook does before regenerating indexes."""
    return _commit_all(worktree, "re-anchor provenance after history rewrite", 1800000000)


HISTORY_REWRITE_REL = "ab_test_runtime/audit/history_rewrite.json"


class ReanchorProvenanceTests(unittest.TestCase):
    def setUp(self):
        isolate_git_environment(self)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.archive = self.root / "archive"
        self.rewritten = self.root / "rewritten"
        self.archive.mkdir()
        self.rewritten.mkdir()
        self.map_path = self.root / "commit-map"
        self._build_synthetic_repos()

    def tearDown(self):
        self.temp.cleanup()

    def _build_synthetic_repos(self):
        from experiments.manifest import HARNESS_DIGEST_SCHEME
        from experiments.provenance import (
            get_harness_commit_proof,
            get_harness_sha256_at_commit,
        )

        _git(self.archive, "init", "-q", "-b", "main")
        _git(self.archive, "config", "core.autocrlf", "false")

        harness_dir = self.archive / "app" / "experiments"
        fixtures_dir = self.archive / "app" / "fixtures"
        artifacts_dir = self.archive / "ab_test_runtime" / "experiments"
        harness_dir.mkdir(parents=True)
        fixtures_dir.mkdir(parents=True)
        artifacts_dir.mkdir(parents=True)

        # Commit 1: initial harness + two gold fixtures (one keeps path, one gets renamed)
        (harness_dir / "probe.py").write_text("LABEL = 'OLDTOKEN_V1'\n", encoding="utf-8", newline="\n")
        gold_same = fixtures_dir / "attribution_gold_public.json"
        gold_same_doc = {
            "entries": [
                {"id": "pub-1", "expected_speaker": "ALICE", "entry_index": 0,
                 "quote_type": "explicit", "category": "dialog", "line": "Hi from OLDTOKEN"},
            ],
            "aliases": [["ALICE", "AL"]],
        }
        gold_same.write_text(json.dumps(gold_same_doc, indent=2) + "\n", encoding="utf-8", newline="\n")

        gold_renamed = fixtures_dir / "attribution_gold_OLDTOKEN.json"
        gold_renamed_doc = {
            "entries": [
                {"id": "OLDTOKEN-1", "expected_speaker": "BOB", "entry_index": 0,
                 "quote_type": "anaphoric", "category": "dialog", "line": "Line one"},
                {"id": "OLDTOKEN-2", "expected_speaker": "CAROL", "entry_index": 1,
                 "quote_type": "explicit", "category": "dialog", "line": "Line two"},
            ],
            "aliases": [["BOB", "ROBERT"]],
        }
        gold_renamed.write_text(json.dumps(gold_renamed_doc, indent=2) + "\n", encoding="utf-8", newline="\n")
        self.c1 = _commit_all(self.archive, "commit 1 with OLDTOKEN", 1700000001)

        # Commit 2: updated harness (for dirty-descendant verification)
        (harness_dir / "probe.py").write_text("LABEL = 'OLDTOKEN_V2'\n", encoding="utf-8", newline="\n")
        self.c2 = _commit_all(self.archive, "commit 2 with OLDTOKEN", 1700000002)

        # Commit 3: write all artifact categories
        h1_legacy = get_harness_sha256_at_commit(str(self.archive), self.c1, scheme=None)
        h1_canon = get_harness_sha256_at_commit(str(self.archive), self.c1, scheme=HARNESS_DIGEST_SCHEME)
        h2_legacy = get_harness_sha256_at_commit(str(self.archive), self.c2, scheme=None)
        proof_c1 = get_harness_commit_proof(str(self.archive), self.c1)
        gold_same_sha = hashlib.sha256(gold_same.read_bytes()).hexdigest()
        gold_renamed_sha = hashlib.sha256(gold_renamed.read_bytes()).hexdigest()

        # 1. Clean verifying block (legacy scheme absent) + matching same-path gold
        (artifacts_dir / "clean_verified.json").write_text(
            json.dumps({
                "meta": {
                    "experiment": "demo",
                    "gold_path": "app/fixtures/attribution_gold_public.json",
                    "gold_sha256": gold_same_sha,
                    "gold_lines": 1,
                    "gold_files": {"public": gold_same_sha},
                    "git": {
                        "commit": self.c1,
                        "dirty": False,
                        "harness_sha256": h1_legacy,
                    },
                },
                "rows": [{"id": "pub-1", "expected": "ALICE", "predicted": "AL", "correct": True}],
            }, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        # 2. Clean verifying block with sha256-lf-v1 scheme + harness_commit_proof + nested block
        (artifacts_dir / "clean_with_proof.json").write_text(
            json.dumps({
                "provenance": {
                    "script": "goal_evidence_audit.py",
                    "git": {
                        "commit": self.c1,
                        "dirty": False,
                        "source_state": "clean",
                        "harness_sha256": h1_canon,
                        "harness_sha256_scheme": HARNESS_DIGEST_SCHEME,
                        "harness_commit_proof": proof_c1,
                    },
                },
                "scoring_provenance": {
                    "script": "scorer.py",
                    "git": {
                        "commit": self.c2,
                        "dirty": False,
                        "harness_sha256": h2_legacy,
                    },
                },
            }, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        # 3. Dirty verifying block (recorded at c1, harness from descendant c2) + renamed gold
        (artifacts_dir / "dirty_descendant_verified.json").write_text(
            json.dumps({
                "meta": {
                    "experiment": "demo",
                    "gold_path": "app/fixtures/attribution_gold_OLDTOKEN.json",
                    "gold_sha256": gold_renamed_sha,
                    "gold_lines": 2,
                    "gold_files": {"OLDTOKEN": gold_renamed_sha},
                    "git": {
                        "commit": self.c1,
                        "dirty": True,
                        "harness_sha256": h2_legacy,
                    },
                },
                "rows": [],
            }, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        # 4. Unverifiable block whose commit is NOT in archive + stale gold hash
        (artifacts_dir / "unverifiable_missing.json").write_text(
            json.dumps({
                "meta": {
                    "experiment": "demo",
                    "gold_path": "app/fixtures/attribution_gold_public.json",
                    "gold_sha256": "a" * 64,
                    "gold_lines": 1,
                    "git": {
                        "commit": "f" * 40,
                        "dirty": True,
                        "harness_sha256": "b" * 64,
                    },
                },
                "rows": [],
            }, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        # 5. Unverifiable dirty block whose commit IS an ancestor of main (legacy ancestry case)
        (artifacts_dir / "unverifiable_on_main.json").write_text(
            json.dumps({
                "meta": {
                    "experiment": "demo",
                    "gold_path": "app/fixtures/attribution_gold_public.json",
                    "gold_sha256": "c" * 64,
                    "gold_lines": 1,
                    "git": {
                        "commit": self.c1,
                        "dirty": True,
                        "harness_sha256": "d" * 64,
                    },
                },
                "rows": [],
            }, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        # 6. Inconsistent block (clean tree with mismatched harness)
        (artifacts_dir / "inconsistent_clean.json").write_text(
            json.dumps({
                "provenance": {
                    "script": "probe.py",
                    "git": {
                        "commit": self.c1,
                        "dirty": False,
                        "harness_sha256": "e" * 64,
                    },
                },
            }, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        self.c3 = _commit_all(self.archive, "commit 3 artifacts", 1700000003)

        self.commit_map = _rewrite_repo_with_filter(
            self.archive,
            self.rewritten,
            self.map_path,
            text_replace=("OLDTOKEN", "SYNTHBOOK"),
            path_renames={
                "app/fixtures/attribution_gold_OLDTOKEN.json":
                    "app/fixtures/attribution_gold_SYNTHBOOK.json",
            },
        )
        self.map_sha256 = hashlib.sha256(self.map_path.read_bytes()).hexdigest()

    def test_reanchor_verifying_blocks_preserves_unverifiable_and_inconsistent(self):
        from experiments.provenance import check_harness_provenance
        from tools.audit import audit_legacy_attribution as legacy_audit
        from tools.audit.reanchor_provenance import reanchor_worktree

        # Before re-anchoring, check mode must report work needed.
        pre_check = reanchor_worktree(
            self.archive, self.rewritten, self.map_path, self.rewritten, check=True
        )
        self.assertTrue(pre_check["needs_update"])
        self.assertEqual(4, pre_check["provenance_blocks"]["missed_in_check"])

        # Re-anchor in write mode.
        report = reanchor_worktree(
            self.archive, self.rewritten, self.map_path, self.rewritten, check=False
        )
        self.assertEqual(self.map_sha256, report["map_sha256"])
        self.assertEqual(4, report["provenance_blocks"]["reanchored"])
        self.assertEqual(2, report["provenance_blocks"]["kept_unverifiable"])
        self.assertEqual(1, report["provenance_blocks"]["kept_inconsistent"])
        self.assertEqual(1, report["provenance_blocks"]["ancestry_reanchored"])
        self.assertEqual(2, report["gold_hashes"]["reanchored"])
        self.assertEqual(2, report["gold_hashes"]["kept_stale"])

        # The rewrite record binds the commit-map digest and the one vouched ancestry pair.
        record = json.loads((self.rewritten / HISTORY_REWRITE_REL).read_text(encoding="utf-8"))
        self.assertEqual(
            {
                "schema_version": 1,
                "map_sha256": self.map_sha256,
                "ancestry_mappings": [
                    {"from_commit": self.c1, "commit": self.commit_map[self.c1]},
                ],
                "reanchored_blocks": 4,
            },
            record,
        )
        _commit_reanchored_tree(self.rewritten)

        # 1. Clean verified block now verifies on rewritten repo and records rewritten_from + map_sha256.
        clean_doc = json.loads((self.rewritten / "ab_test_runtime/experiments/clean_verified.json").read_text())
        clean_git = clean_doc["meta"]["git"]
        self.assertEqual(self.commit_map[self.c1], clean_git["commit"])
        self.assertEqual(self.c1, clean_git["rewritten_from"]["commit"])
        self.assertEqual(self.map_sha256, clean_git["rewritten_from"]["map_sha256"])
        status, detail = check_harness_provenance(clean_doc["meta"], repo=str(self.rewritten))
        self.assertEqual("verified", status, detail)
        self.assertIn("re-anchored", detail)

        # Gold hash re-anchored and accepted by legacy audit.
        self.assertEqual(self.map_sha256, clean_doc["meta"]["gold_rewritten_from"]["map_sha256"])
        with mock.patch.object(legacy_audit, "REPO", str(self.rewritten)):
            gold_res = legacy_audit._current_gold(clean_doc["meta"], clean_doc["rows"])
            self.assertTrue(gold_res["available"])
            self.assertFalse(gold_res["hash_changed"])
            self.assertTrue(legacy_audit._git_commit_is_in_history(clean_git))

        # 2. Clean block with harness_commit_proof and nested scoring_provenance both verify.
        proof_doc = json.loads((self.rewritten / "ab_test_runtime/experiments/clean_with_proof.json").read_text())
        self.assertEqual(
            "verified",
            check_harness_provenance(proof_doc["provenance"], repo=str(self.rewritten))[0],
        )
        self.assertEqual(
            "verified",
            check_harness_provenance(proof_doc["scoring_provenance"], repo=str(self.rewritten))[0],
        )

        # 3. Dirty descendant block re-anchors commit -> map[c1], harness -> harness(map[c2]), verifies,
        #    and renamed gold fixture re-anchors cleanly.
        from experiments.provenance import get_harness_sha256_at_commit, get_reproducible_harness_source
        dirty_doc = json.loads((self.rewritten / "ab_test_runtime/experiments/dirty_descendant_verified.json").read_text())
        self.assertEqual(self.commit_map[self.c1], dirty_doc["meta"]["git"]["commit"])
        expected_h2_rew = get_harness_sha256_at_commit(str(self.rewritten), self.commit_map[self.c2], scheme=None)
        expected_h1_rew = get_harness_sha256_at_commit(str(self.rewritten), self.commit_map[self.c1], scheme=None)
        self.assertEqual(expected_h2_rew, dirty_doc["meta"]["git"]["harness_sha256"])
        self.assertNotEqual(expected_h1_rew, dirty_doc["meta"]["git"]["harness_sha256"])
        self.assertEqual(
            self.commit_map[self.c2],
            get_reproducible_harness_source(dirty_doc["meta"], repo=str(self.rewritten)),
        )
        self.assertEqual(
            "verified",
            check_harness_provenance(dirty_doc["meta"], repo=str(self.rewritten))[0],
        )
        with mock.patch.object(legacy_audit, "REPO", str(self.rewritten)):
            gold_res = legacy_audit._current_gold(dirty_doc["meta"], [])
            self.assertTrue(gold_res["available"])
            self.assertFalse(gold_res["hash_changed"])
        self.assertEqual(
            dirty_doc["meta"]["gold_sha256"],
            dirty_doc["meta"]["gold_files"]["SYNTHBOOK"],
        )

        # 4. Unverifiable missing-commit block is untouched and stays unverifiable; stale gold stays stale.
        unv_doc = json.loads((self.rewritten / "ab_test_runtime/experiments/unverifiable_missing.json").read_text())
        self.assertEqual("f" * 40, unv_doc["meta"]["git"]["commit"])
        self.assertEqual("b" * 64, unv_doc["meta"]["git"]["harness_sha256"])
        self.assertNotIn("rewritten_from", unv_doc["meta"]["git"])
        self.assertNotIn("ancestry_rewritten_to", unv_doc["meta"]["git"])
        self.assertNotIn("gold_rewritten_from", unv_doc["meta"])
        self.assertEqual(
            "unverifiable",
            check_harness_provenance(unv_doc["meta"], repo=str(self.rewritten))[0],
        )
        with mock.patch.object(legacy_audit, "REPO", str(self.rewritten)):
            self.assertTrue(legacy_audit._current_gold(unv_doc["meta"], [])["hash_changed"])
            self.assertNotEqual(True, legacy_audit._git_commit_is_in_history(unv_doc["meta"]["git"]))

        # 5. Unverifiable dirty block on main keeps commit/harness/unverifiable status,
        #    but records ancestry_rewritten_to so legacy audit preserves ancestry.
        unv_main = json.loads((self.rewritten / "ab_test_runtime/experiments/unverifiable_on_main.json").read_text())
        self.assertEqual(self.c1, unv_main["meta"]["git"]["commit"])
        self.assertEqual("d" * 64, unv_main["meta"]["git"]["harness_sha256"])
        self.assertNotIn("rewritten_from", unv_main["meta"]["git"])
        self.assertEqual(
            self.commit_map[self.c1],
            unv_main["meta"]["git"]["ancestry_rewritten_to"]["commit"],
        )
        self.assertEqual(
            "unverifiable",
            check_harness_provenance(unv_main["meta"], repo=str(self.rewritten))[0],
        )
        with mock.patch.object(legacy_audit, "REPO", str(self.rewritten)):
            self.assertTrue(legacy_audit._git_commit_is_in_history(unv_main["meta"]["git"]))

        # 6. Inconsistent block is completely untouched and stays inconsistent.
        inc_doc = json.loads((self.rewritten / "ab_test_runtime/experiments/inconsistent_clean.json").read_text())
        self.assertEqual(self.c1, inc_doc["provenance"]["git"]["commit"])
        self.assertEqual("e" * 64, inc_doc["provenance"]["git"]["harness_sha256"])
        self.assertNotIn("rewritten_from", inc_doc["provenance"]["git"])
        self.assertNotIn("ancestry_rewritten_to", inc_doc["provenance"]["git"])
        self.assertEqual(
            "inconsistent",
            check_harness_provenance(inc_doc["provenance"], repo=str(self.rewritten))[0],
        )

    def test_running_twice_changes_nothing_and_check_mode_catches_missed_block(self):
        from tools.audit.reanchor_provenance import main as reanchor_main

        cli_args = [
            "--archive", str(self.archive),
            "--rewritten", str(self.rewritten),
            "--commit-map", str(self.map_path),
            "--worktree", str(self.rewritten),
        ]

        # --check fails before re-anchoring and changes no files.
        before_bytes = {
            p.name: p.read_bytes()
            for p in (self.rewritten / "ab_test_runtime/experiments").glob("*.json")
        }
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertNotEqual(0, reanchor_main(cli_args + ["--check"]))
        after_check_bytes = {
            p.name: p.read_bytes()
            for p in (self.rewritten / "ab_test_runtime/experiments").glob("*.json")
        }
        self.assertEqual(before_bytes, after_check_bytes)
        record_path = self.rewritten / HISTORY_REWRITE_REL
        self.assertFalse(record_path.exists())

        # First run succeeds.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, reanchor_main(cli_args))
        first_bytes = {
            p.name: p.read_bytes()
            for p in (self.rewritten / "ab_test_runtime/experiments").glob("*.json")
        }

        # --check passes now.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, reanchor_main(cli_args + ["--check"]))

        # Second run changes nothing.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, reanchor_main(cli_args))
        second_bytes = {
            p.name: p.read_bytes()
            for p in (self.rewritten / "ab_test_runtime/experiments").glob("*.json")
        }
        self.assertEqual(first_bytes, second_bytes)

        # A record edited after the run fails --check, and a write run restores it.
        record_bytes = record_path.read_bytes()
        record_doc = json.loads(record_bytes)
        record_doc["ancestry_mappings"] = []
        record_path.write_text(json.dumps(record_doc, indent=2) + "\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertNotEqual(0, reanchor_main(cli_args + ["--check"]))
            self.assertEqual(0, reanchor_main(cli_args))
        self.assertEqual(record_bytes, record_path.read_bytes())

        # Revert one verifying block: --check must fail non-zero without writing.
        target = self.rewritten / "ab_test_runtime/experiments/clean_verified.json"
        target.write_bytes(before_bytes["clean_verified.json"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertNotEqual(0, reanchor_main(cli_args + ["--check"]))
        self.assertEqual(before_bytes["clean_verified.json"], target.read_bytes())

    def test_gold_fixture_with_own_provenance_reanchors_before_artifact_gold_hash(self):
        from experiments.provenance import (
            check_harness_provenance,
            get_harness_sha256_at_commit,
        )
        from tools.audit import audit_legacy_attribution as legacy_audit
        from tools.audit.reanchor_provenance import reanchor_worktree

        # Add a gold fixture that has NO OLDTOKEN bytes, only a verifying provenance block,
        # and an artifact whose meta.gold_sha256 matches that fixture.
        h2 = get_harness_sha256_at_commit(str(self.archive), self.c2, scheme=None)
        prov_gold = self.archive / "app" / "fixtures" / "attribution_gold_selfprov.json"
        prov_gold.write_text(
            json.dumps({
                "provenance": {
                    "script": "make_gold.py",
                    "git": {"commit": self.c2, "dirty": False, "harness_sha256": h2},
                },
                "entries": [
                    {"id": "sp-1", "expected_speaker": "DAVE", "entry_index": 0,
                     "quote_type": "explicit", "category": "dialog", "line": "No rewrite token"},
                ],
            }, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        orig_gold_sha = hashlib.sha256(prov_gold.read_bytes()).hexdigest()
        art = self.archive / "ab_test_runtime" / "experiments" / "uses_selfprov_gold.json"
        art.write_text(
            json.dumps({
                "meta": {
                    "experiment": "demo",
                    "gold_path": "app/fixtures/attribution_gold_selfprov.json",
                    "gold_sha256": orig_gold_sha,
                    "gold_lines": 1,
                    "git": {"commit": self.c2, "dirty": False, "harness_sha256": h2},
                },
                "rows": [],
            }, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        _commit_all(self.archive, "commit 4 self-provenanced gold", 1700000004)
        self.commit_map = _rewrite_repo_with_filter(
            self.archive,
            self.rewritten,
            self.map_path,
            text_replace=("OLDTOKEN", "SYNTHBOOK"),
            path_renames={
                "app/fixtures/attribution_gold_OLDTOKEN.json":
                    "app/fixtures/attribution_gold_SYNTHBOOK.json",
            },
        )
        self.map_sha256 = hashlib.sha256(self.map_path.read_bytes()).hexdigest()

        run1 = reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=False)
        _commit_reanchored_tree(self.rewritten)
        post = reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=True)
        self.assertFalse(post["needs_update"])
        self.assertEqual(run1["gold_hashes"]["kept_stale"], post["gold_hashes"]["kept_stale"])

        rew_gold = json.loads((self.rewritten / "app/fixtures/attribution_gold_selfprov.json").read_text())
        self.assertEqual("verified", check_harness_provenance(rew_gold["provenance"], repo=str(self.rewritten))[0])
        rew_art = json.loads((self.rewritten / "ab_test_runtime/experiments/uses_selfprov_gold.json").read_text())
        self.assertEqual(orig_gold_sha, rew_art["meta"]["gold_rewritten_from"]["gold_sha256"])
        with mock.patch.object(legacy_audit, "REPO", str(self.rewritten)):
            self.assertFalse(legacy_audit._current_gold(rew_art["meta"], [])["hash_changed"])

    def test_unchanged_gold_fixture_is_kept_without_rewritten_from(self):
        from tools.audit.reanchor_provenance import reanchor_worktree

        static_gold = self.archive / "app" / "fixtures" / "attribution_gold_static.json"
        static_gold.write_text(
            json.dumps({
                "entries": [{"id": "st-1", "expected_speaker": "EVE", "entry_index": 0}],
            }, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        static_sha = hashlib.sha256(static_gold.read_bytes()).hexdigest()
        art = self.archive / "ab_test_runtime" / "experiments" / "uses_static_gold.json"
        art.write_text(
            json.dumps({
                "meta": {
                    "experiment": "demo",
                    "gold_path": "app/fixtures/attribution_gold_static.json",
                    "gold_sha256": static_sha,
                    "gold_lines": 1,
                },
                "rows": [],
            }, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        _commit_all(self.archive, "commit 4 static gold", 1700000004)
        self.commit_map = _rewrite_repo_with_filter(
            self.archive,
            self.rewritten,
            self.map_path,
            text_replace=("OLDTOKEN", "SYNTHBOOK"),
            path_renames={
                "app/fixtures/attribution_gold_OLDTOKEN.json":
                    "app/fixtures/attribution_gold_SYNTHBOOK.json",
            },
        )
        report = reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=False)
        self.assertEqual(1, report["gold_hashes"]["kept_unchanged"])
        rew_art = json.loads((self.rewritten / "ab_test_runtime/experiments/uses_static_gold.json").read_text())
        self.assertEqual(static_sha, rew_art["meta"]["gold_sha256"])
        self.assertNotIn("gold_rewritten_from", rew_art["meta"])

    def test_parse_commit_map_rejects_malformed_line_and_writes_atomically(self):
        from tools.audit import reanchor_provenance as rp

        bad_map = self.root / "bad-map"
        bad_map.write_text("old new\nnot-a-sha also-bad\n", encoding="ascii")
        with self.assertRaises(ValueError):
            rp.parse_commit_map(bad_map)

        with mock.patch.object(rp, "atomic_json_write", wraps=rp.atomic_json_write) as spy:
            rp.reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=False)
            self.assertGreater(spy.call_count, 0)
            for call in spy.call_args_list:
                self.assertIs(call.kwargs.get("allow_nonatomic_fallback"), False)
                self.assertEqual("\n", call.kwargs.get("newline"))

    def test_malformed_reanchor_metadata_fails_closed(self):
        from experiments.provenance import (
            check_harness_provenance,
            get_reproducible_harness_source,
        )
        from tools.audit import audit_legacy_attribution as legacy_audit
        from tools.audit.reanchor_provenance import reanchor_worktree

        reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=False)
        clean_doc = json.loads((self.rewritten / "ab_test_runtime/experiments/clean_verified.json").read_text())

        # Tamper rewritten_from -> check_harness_provenance fails closed as inconsistent.
        bad_prov = copy.deepcopy(clean_doc["meta"])
        bad_prov["git"]["rewritten_from"] = {"commit": "not-hex", "harness_sha256": "0" * 64, "map_sha256": "0" * 64}
        self.assertIsNone(get_reproducible_harness_source(bad_prov, repo=str(self.rewritten)))
        self.assertEqual("inconsistent", check_harness_provenance(bad_prov, repo=str(self.rewritten))[0])
        with mock.patch.object(legacy_audit, "REPO", str(self.rewritten)):
            self.assertFalse(legacy_audit._git_commit_is_in_history(bad_prov["git"]))

        # Tamper ancestry_rewritten_to -> rejected.
        unv_main = json.loads((self.rewritten / "ab_test_runtime/experiments/unverifiable_on_main.json").read_text())
        bad_anc = copy.deepcopy(unv_main["meta"]["git"])
        bad_anc["ancestry_rewritten_to"]["from_commit"] = "0" * 40
        with mock.patch.object(legacy_audit, "REPO", str(self.rewritten)):
            self.assertFalse(legacy_audit._git_commit_is_in_history(bad_anc))

        # Tamper gold_rewritten_from -> hash_changed is True.
        bad_gold = copy.deepcopy(clean_doc["meta"])
        bad_gold["gold_rewritten_from"] = {"gold_sha256": "not-a-sha", "map_sha256": self.map_sha256}
        with mock.patch.object(legacy_audit, "REPO", str(self.rewritten)):
            self.assertTrue(legacy_audit._current_gold(bad_gold, clean_doc["rows"])["hash_changed"])


    def test_hand_edited_rewritten_from_fails_check_without_being_rewritten(self):
        from tools.audit.reanchor_provenance import reanchor_worktree

        reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=False)
        target = self.rewritten / "ab_test_runtime/experiments/clean_verified.json"
        reanchored = target.read_bytes()
        doc = json.loads(reanchored)
        # The block itself still verifies on the work tree: only the archive side was edited.
        cases = {
            "harness": lambda git: git["rewritten_from"].__setitem__("harness_sha256", "0" * 64),
            "malformed": lambda git: git["rewritten_from"].__setitem__("commit", "not-hex"),
        }
        for name, edit in cases.items():
            with self.subTest(edit=name):
                edited = copy.deepcopy(doc)
                edit(edited["meta"]["git"])
                edited_bytes = (json.dumps(edited, indent=2) + "\n").encode("utf-8")
                target.write_bytes(edited_bytes)
                report = reanchor_worktree(
                    self.archive, self.rewritten, self.map_path, self.rewritten, check=True
                )
                self.assertTrue(report["needs_update"])
                self.assertEqual(1, report["provenance_blocks"].get("rewritten_from_unconfirmed"))
                self.assertEqual(0, report["provenance_blocks"]["missed_in_check"])
                # A write run cannot repair it either, and must not touch it.
                write = reanchor_worktree(
                    self.archive, self.rewritten, self.map_path, self.rewritten, check=False
                )
                self.assertEqual(1, write["provenance_blocks"]["rewritten_from_unconfirmed"])
                self.assertEqual(edited_bytes, target.read_bytes())
        # A wrong map digest is still confirmable from the archive: --check
        # reports the block as missed, and a write run puts the digest back.
        edited = copy.deepcopy(doc)
        edited["meta"]["git"]["rewritten_from"]["map_sha256"] = "1" * 64
        target.write_text(json.dumps(edited, indent=2) + "\n", encoding="utf-8", newline="\n")
        report = reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=True)
        self.assertTrue(report["needs_update"])
        self.assertEqual(1, report["provenance_blocks"]["missed_in_check"])
        reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=False)
        repaired = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(self.map_sha256, repaired["meta"]["git"]["rewritten_from"]["map_sha256"])

        target.write_bytes(reanchored)
        report = reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=True)
        self.assertFalse(report["needs_update"])
        self.assertEqual(0, report["provenance_blocks"]["rewritten_from_unconfirmed"])

    def test_a_write_that_does_not_verify_on_the_worktree_stops_the_run(self):
        from experiments import provenance as prov
        from tools.audit import reanchor_provenance as rp

        worktree = str(self.rewritten.resolve())
        real_check = prov.check_harness_provenance

        def worktree_answers(status):
            def check(block, repo=prov.REPO, harness_path="app/experiments", **kwargs):
                if str(Path(repo).resolve()) == worktree:
                    return status, "forced by the test"
                return real_check(block, repo=repo, harness_path=harness_path, **kwargs)
            return check

        # First anchoring of a verified block, and anchoring of an ancestry
        # link, each re-check the block on the worktree before writing.
        for name, status, message in (
            ("first anchor", "inconsistent", "failed verification"),
            ("ancestry link", "verified", "changed provenance status"),
        ):
            with self.subTest(name), mock.patch.object(
                    prov, "check_harness_provenance", worktree_answers(status)):
                with self.assertRaisesRegex(RuntimeError, message):
                    rp.reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten)

        # A repair of an already re-anchored block re-checks it too.
        rp.reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten)
        with mock.patch.object(prov, "check_harness_provenance", worktree_answers("inconsistent")):
            with self.assertRaisesRegex(RuntimeError, "failed verification"):
                rp.reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten)

    def test_commit_map_pairs_off_main_or_unchanged_are_not_vouched(self):
        from tools.audit import audit_legacy_attribution as legacy_audit
        from tools.audit.reanchor_provenance import reanchor_worktree

        archive = self.root / "mini-archive"
        rewritten = self.root / "mini-rewritten"
        archive.mkdir()
        rewritten.mkdir()
        _git(archive, "init", "-q", "-b", "main")
        _git(archive, "config", "core.autocrlf", "false")
        (archive / "README.txt").write_text("synthetic fixture\n", encoding="utf-8", newline="\n")
        harness = archive / "app" / "experiments"
        harness.mkdir(parents=True)
        (harness / "base.py").write_text("BASE = 1\n", encoding="utf-8", newline="\n")
        c0 = _commit_all(archive, "root without the token", 1700000100)
        (harness / "probe.py").write_text("LABEL = 'OLDTOKEN'\n", encoding="utf-8", newline="\n")
        c1 = _commit_all(archive, "harness", 1700000101)
        _git(archive, "checkout", "-q", "-b", "side")
        (archive / "side.txt").write_text("side\n", encoding="utf-8", newline="\n")
        side = _commit_all(archive, "side branch", 1700000102)
        _git(archive, "checkout", "-q", "main")
        experiments = archive / "ab_test_runtime" / "experiments"
        experiments.mkdir(parents=True)
        for name, commit in (("on_unchanged_root", c0), ("on_main", c1), ("on_side", side)):
            (experiments / f"{name}.json").write_text(json.dumps({"meta": {"git": {
                "commit": commit, "dirty": True, "harness_sha256": "9" * 64}}}, indent=2) + "\n",
                encoding="utf-8", newline="\n")
        # A clean, verifying block on the unchanged root exists in both histories.
        # The archive still judges it, so it is not taken for one written after the rewrite.
        from experiments.provenance import get_harness_sha256_at_commit
        clean_root = experiments / "clean_on_unchanged_root.json"
        clean_root.write_text(json.dumps({"meta": {"git": {
            "commit": c0, "dirty": False,
            "harness_sha256": get_harness_sha256_at_commit(str(archive), c0, scheme=None)}}}, indent=2) + "\n",
            encoding="utf-8", newline="\n")
        _commit_all(archive, "artifacts", 1700000103)
        map_path = self.root / "mini-map"
        commit_map = _rewrite_repo_with_filter(archive, rewritten, map_path, ("OLDTOKEN", "SYNTHBOOK"), {})
        self.assertEqual(c0, commit_map[c0])  # an untouched root keeps its id

        # A rewritten commit that is not on rewritten main, as a corrupt map might name.
        _git(rewritten, "checkout", "-q", "-b", "rside", commit_map[c1])
        (rewritten / "rside.txt").write_text("rside\n", encoding="utf-8", newline="\n")
        rside = _commit_all(rewritten, "rewritten side", 1700000104)
        _git(rewritten, "checkout", "-q", "main")
        commit_map[c1] = rside        # main commit mapped off main
        commit_map[side] = c0         # off-main commit mapped onto main
        map_path.write_text("old new\n" + "".join(f"{o} {n}\n" for o, n in commit_map.items()),
                            encoding="ascii", newline="\n")

        report = reanchor_worktree(archive, rewritten, map_path, rewritten)
        self.assertEqual(3, report["provenance_blocks"]["kept_unverifiable"])
        self.assertEqual(0, report["provenance_blocks"]["ancestry_reanchored"])
        self.assertEqual(1, report["provenance_blocks"]["unchanged_verified"])
        self.assertEqual(0, report["provenance_blocks"]["written_after_rewrite"])
        for name in ("on_unchanged_root", "on_main", "on_side"):
            with self.subTest(name):
                git = json.loads((rewritten / f"ab_test_runtime/experiments/{name}.json").read_text())
                self.assertNotIn("ancestry_rewritten_to", git["meta"]["git"])
        record = json.loads((rewritten / HISTORY_REWRITE_REL).read_text(encoding="utf-8"))
        self.assertEqual([], record["ancestry_mappings"])
        _commit_reanchored_tree(rewritten)
        with mock.patch.object(legacy_audit, "REPO", str(rewritten)):
            self.assertTrue(legacy_audit._git_commit_is_in_history({"commit": c0, "dirty": True}))

    def test_gold_hashes_that_cannot_be_paired_are_left_alone(self):
        from tools.audit.reanchor_provenance import reanchor_worktree

        fixtures = self.archive / "app" / "fixtures"
        experiments = self.archive / "ab_test_runtime" / "experiments"
        entries = [{"id": "x-1", "expected_speaker": "FRED", "entry_index": 0,
                    "quote_type": "explicit", "category": "dialog"}]
        shas = {}
        for suffix, line in (("a", "first"), ("b", "second")):
            gold = fixtures / f"attribution_gold_OLDTOKEN_{suffix}.json"
            # Same structure, different text that the rewrite changes: a rename
            # cannot say which archive file became which rewritten one.
            gold.write_text(json.dumps({"entries": [dict(entries[0], line=f"OLDTOKEN {line}")]}, indent=2) + "\n",
                            encoding="utf-8", newline="\n")
            shas[suffix] = hashlib.sha256(gold.read_bytes()).hexdigest()
            (experiments / f"uses_gold_{suffix}.json").write_text(json.dumps({"meta": {
                "gold_path": f"app/fixtures/attribution_gold_OLDTOKEN_{suffix}.json",
                "gold_sha256": shas[suffix], "gold_lines": 1}, "rows": []}, indent=2) + "\n",
                encoding="utf-8", newline="\n")
        # A gold_files digest that never matched the archive fixture.
        (experiments / "stale_gold_files.json").write_text(json.dumps({"meta": {
            "gold_files": {"public": "a" * 64}}, "rows": []}, indent=2) + "\n",
            encoding="utf-8", newline="\n")
        _commit_all(self.archive, "commit 4 ambiguous renames and a stale digest", 1700000004)
        rewritten = self.root / "rewritten-gold"
        rewritten.mkdir()
        _rewrite_repo_with_filter(
            self.archive, rewritten, self.map_path, ("OLDTOKEN", "SYNTHBOOK"),
            {f"app/fixtures/attribution_gold_OLDTOKEN{s}.json": f"app/fixtures/attribution_gold_SYNTHBOOK{s}.json"
             for s in ("", "_a", "_b")},
        )
        reanchor_worktree(self.archive, rewritten, self.map_path, rewritten)
        for name in ("uses_gold_a", "uses_gold_b", "stale_gold_files"):
            with self.subTest(name):
                meta = json.loads((rewritten / f"ab_test_runtime/experiments/{name}.json").read_text())["meta"]
                self.assertNotIn("gold_rewritten_from", meta)
        stale = json.loads((rewritten / "ab_test_runtime/experiments/stale_gold_files.json").read_text())
        self.assertEqual({"public": "a" * 64}, stale["meta"]["gold_files"])

    def test_squash_proof_block_is_counted_unrecheckable_and_still_checked(self):
        from experiments.manifest import HARNESS_DIGEST_SCHEME
        from experiments.provenance import (
            check_harness_provenance,
            get_harness_commit_proof,
            get_harness_sha256_at_commit,
        )
        from tools.audit.reanchor_provenance import reanchor_worktree

        # A PR-only commit that never reaches the archive: same harness as c2, one more file.
        pr = self.root / "pr"
        _git(self.root, "clone", "-q", str(self.archive), str(pr))
        _git(pr, "checkout", "-q", "-b", "pr", self.c2)
        (pr / "notes.txt").write_text("pr-only change\n", encoding="utf-8", newline="\n")
        pr_commit = _commit_all(pr, "pr-only commit", 1700000005)
        squash_git = {
            "commit": pr_commit,
            "dirty": False,
            "source_state": "clean",
            "harness_sha256": get_harness_sha256_at_commit(
                str(pr), pr_commit, scheme=HARNESS_DIGEST_SCHEME),
            "harness_sha256_scheme": HARNESS_DIGEST_SCHEME,
            "harness_commit_proof": get_harness_commit_proof(str(pr), pr_commit),
        }
        rel = "ab_test_runtime/experiments/squash_proof.json"
        (self.archive / rel).write_text(
            json.dumps({"provenance": {"script": "probe.py", "git": squash_git}}, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        _commit_all(self.archive, "commit 4 squash-proof record", 1700000004)
        with self.assertRaises(subprocess.CalledProcessError):
            _git(self.archive, "cat-file", "-e", f"{pr_commit}^{{commit}}")
        self.assertEqual(
            "verified",
            check_harness_provenance({"git": squash_git}, repo=str(self.archive))[0],
        )

        rewritten = self.root / "rewritten-squash"
        rewritten.mkdir()
        commit_map = _rewrite_repo_with_filter(
            self.archive, rewritten, self.map_path,
            text_replace=("OLDTOKEN", "SYNTHBOOK"),
            path_renames={
                "app/fixtures/attribution_gold_OLDTOKEN.json":
                    "app/fixtures/attribution_gold_SYNTHBOOK.json",
            },
        )

        first = reanchor_worktree(self.archive, rewritten, self.map_path, rewritten, check=False)
        self.assertEqual(5, first["provenance_blocks"]["reanchored"])
        git = json.loads((rewritten / rel).read_text(encoding="utf-8"))["provenance"]["git"]
        self.assertEqual(pr_commit, git["rewritten_from"]["commit"])
        self.assertIn(git["commit"], set(commit_map.values()))
        self.assertEqual("verified", check_harness_provenance({"git": git}, repo=str(rewritten))[0])
        _commit_reanchored_tree(rewritten)

        # A second run and --check cannot re-verify it from the archive (no old proof
        # bytes are kept), so they count it apart instead of calling it inconsistent.
        second = reanchor_worktree(self.archive, rewritten, self.map_path, rewritten, check=False)
        self.assertEqual(0, second["files_modified"])
        self.assertEqual(1, second["provenance_blocks"].get("reanchored_unrecheckable"))
        self.assertEqual(4, second["provenance_blocks"]["already_reanchored"])
        self.assertEqual(
            first["provenance_blocks"]["kept_inconsistent"],
            second["provenance_blocks"]["kept_inconsistent"],
        )
        check = reanchor_worktree(self.archive, rewritten, self.map_path, rewritten, check=True)
        self.assertFalse(check["needs_update"])
        self.assertEqual(1, check["provenance_blocks"]["reanchored_unrecheckable"])

        # --check still catches a later edit to such a block.
        target = rewritten / rel
        good = target.read_bytes()
        edits = {
            "old_harness": lambda g: g["rewritten_from"].__setitem__("harness_sha256", "0" * 64),
            "map_digest": lambda g: g["rewritten_from"].__setitem__("map_sha256", "1" * 64),
            "commit": lambda g: g.__setitem__("commit", commit_map[self.c1]),
            "harness": lambda g: g.__setitem__("harness_sha256", "2" * 64),
            "unmapped commit": lambda g: g.__setitem__("commit", "e" * 40),
            "proof": lambda g: g["harness_commit_proof"].__setitem__("trees", []),
            # Dirty-source contradictions are only caught by verifying on the work tree.
            "source_state dirty": lambda g: g.__setitem__("source_state", "dirty:edited"),
            "modified_tracked_files": lambda g: g.__setitem__("modified_tracked_files", ["x.py"]),
            "source_state_detail": lambda g: g.__setitem__("source_state_detail", "edited"),
            # Not a squash-proof entry any more: it takes the archive path.
            "dirty flipped to true": lambda g: g.__setitem__("dirty", True),
        }
        for name, edit in edits.items():
            with self.subTest(edit=name):
                doc = json.loads(good)
                edit(doc["provenance"]["git"])
                target.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
                check = reanchor_worktree(self.archive, rewritten, self.map_path, rewritten, check=True)
                self.assertTrue(check["needs_update"])
                self.assertEqual(0, check["provenance_blocks"]["reanchored_unrecheckable"])
                self.assertEqual(1, check["provenance_blocks"]["rewritten_from_unconfirmed"])
        target.write_bytes(good)


    def test_check_fails_when_a_reanchored_block_loses_rewritten_from(self):
        from tools.audit.reanchor_provenance import reanchor_worktree

        first = reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=False)
        record_path = self.rewritten / HISTORY_REWRITE_REL
        self.assertEqual(4, json.loads(record_path.read_text(encoding="utf-8"))["reanchored_blocks"])
        self.assertEqual(4, first["history_rewrite_record"]["reanchored_blocks"])
        _commit_reanchored_tree(self.rewritten)
        good_check = reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=True)
        self.assertFalse(good_check["needs_update"])
        self.assertEqual(4, good_check["history_rewrite_record"]["recorded_reanchored_blocks"])

        target = self.rewritten / "ab_test_runtime/experiments/clean_verified.json"
        good = target.read_bytes()

        def drop_rewritten_from(git):
            del git["rewritten_from"]

        def drop_and_edit_harness(git):
            del git["rewritten_from"]
            git["harness_sha256"] = "2" * 64

        # The scorer's C1 and C2: each moves the block out of already_reanchored
        # into a counter that --check alone would accept.
        edits = {
            "C1 rewritten_from removed": (drop_rewritten_from, "written_after_rewrite"),
            "C2 rewritten_from removed, harness edited": (drop_and_edit_harness, "kept_inconsistent"),
        }
        for name, (edit, landed_in) in edits.items():
            with self.subTest(edit=name):
                doc = json.loads(good)
                edit(doc["meta"]["git"])
                target.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
                check = reanchor_worktree(
                    self.archive, self.rewritten, self.map_path, self.rewritten, check=True
                )
                blocks = check["provenance_blocks"]
                self.assertEqual(3, blocks["already_reanchored"] + blocks["reanchored_unrecheckable"])
                self.assertEqual(
                    good_check["provenance_blocks"][landed_in] + 1, blocks[landed_in])
                self.assertEqual(0, blocks["rewritten_from_unconfirmed"])
                self.assertEqual(0, blocks["missed_in_check"])
                self.assertTrue(check["needs_update"])
                self.assertTrue(check["history_rewrite_record"]["missed_in_check"])
                self.assertEqual(3, check["history_rewrite_record"]["reanchored_blocks"])
                self.assertEqual(4, check["history_rewrite_record"]["recorded_reanchored_blocks"])
        target.write_bytes(good)

        # Regenerating an artifact after the rewrite is the same edit. A write
        # run updates the count, as the runbook does after regenerating indexes.
        doc = json.loads(good)
        drop_rewritten_from(doc["meta"]["git"])
        target.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
        regenerated = target.read_bytes()
        write = reanchor_worktree(self.archive, self.rewritten, self.map_path, self.rewritten, check=False)
        self.assertEqual("written", write["history_rewrite_record"]["status"])
        self.assertEqual(1, write["files_modified"])
        self.assertEqual(regenerated, target.read_bytes())
        self.assertEqual(3, json.loads(record_path.read_text(encoding="utf-8"))["reanchored_blocks"])
        self.assertFalse(reanchor_worktree(
            self.archive, self.rewritten, self.map_path, self.rewritten, check=True)["needs_update"])

    def test_block_written_after_the_rewrite_is_judged_on_the_worktree(self):
        from experiments.manifest import HARNESS_DIGEST_SCHEME
        from experiments.provenance import get_harness_commit_proof, get_harness_sha256_at_commit
        from tools.audit.reanchor_provenance import reanchor_worktree

        first = reanchor_worktree(
            self.archive, self.rewritten, self.map_path, self.rewritten, check=False
        )["provenance_blocks"]
        new_head = _commit_reanchored_tree(self.rewritten)
        self.assertNotIn(new_head, set(self.commit_map) | set(self.commit_map.values()))
        artifact = self.rewritten / "ab_test_runtime/experiments/written_after_rewrite.json"

        def write_and_check(harness, timestamp):
            artifact.write_text(json.dumps({"provenance": {
                "script": "goal_evidence_audit.py",
                "git": {
                    "commit": new_head,
                    "dirty": False,
                    "source_state": "clean",
                    "harness_sha256": harness,
                    "harness_sha256_scheme": HARNESS_DIGEST_SCHEME,
                    "harness_commit_proof": get_harness_commit_proof(str(self.rewritten), new_head),
                },
            }}, indent=2) + "\n", encoding="utf-8", newline="\n")
            _commit_all(self.rewritten, "artifact written after the rewrite", timestamp)
            written = artifact.read_bytes()
            check = reanchor_worktree(
                self.archive, self.rewritten, self.map_path, self.rewritten, check=True
            )
            # A write run must leave it alone too.
            write = reanchor_worktree(
                self.archive, self.rewritten, self.map_path, self.rewritten, check=False
            )
            self.assertEqual(written, artifact.read_bytes())
            self.assertEqual(0, write["files_modified"])
            return check

        # It verifies on the rewritten tree, so it is neither inconsistent nor missed.
        good = write_and_check(
            get_harness_sha256_at_commit(str(self.rewritten), new_head, scheme=HARNESS_DIGEST_SCHEME),
            1800000001,
        )
        blocks = good["provenance_blocks"]
        self.assertFalse(good["needs_update"])
        self.assertEqual(0, good["files_needing_update"])
        self.assertEqual(1, blocks["written_after_rewrite"])
        self.assertEqual(first["kept_inconsistent"], blocks["kept_inconsistent"])
        self.assertEqual(first["kept_unverifiable"], blocks["kept_unverifiable"])
        self.assertEqual(first["reanchored"], blocks["already_reanchored"])

        # One whose harness does not match its commit is still inconsistent.
        bad = write_and_check("0" * 64, 1800000002)
        blocks = bad["provenance_blocks"]
        self.assertEqual(0, bad["files_needing_update"])
        self.assertEqual(0, blocks["written_after_rewrite"])
        self.assertEqual(first["kept_inconsistent"] + 1, blocks["kept_inconsistent"])

class HistoryCheckReanchorTests(unittest.TestCase):
    """Direct tests of provenance.py and audit_legacy_attribution.py re-anchor support."""

    def setUp(self):
        isolate_git_environment(self)
        self.temp = tempfile.TemporaryDirectory()
        self.repo = Path(self.temp.name)
        harness = self.repo / "app" / "experiments"
        fixtures = self.repo / "app" / "fixtures"
        harness.mkdir(parents=True)
        fixtures.mkdir(parents=True)
        _git(self.repo, "init", "-q", "-b", "main")
        _git(self.repo, "config", "core.autocrlf", "false")
        (harness / "probe.py").write_text("X = 1\n", encoding="utf-8", newline="\n")
        self.gold = fixtures / "gold.json"
        self.gold.write_text(
            json.dumps({"entries": [{"id": "1", "expected_speaker": "ALICE"}]}),
            encoding="utf-8",
        )
        self.commit = _commit_all(self.repo, "init", 1700000001)

    def tearDown(self):
        self.temp.cleanup()

    def test_check_harness_provenance_accepts_valid_rewritten_from_and_rejects_malformed(self):
        from experiments.provenance import (
            check_harness_provenance,
            get_harness_sha256_at_commit,
            get_reproducible_harness_source,
        )

        h = get_harness_sha256_at_commit(str(self.repo), self.commit, scheme=None)
        valid_block = {
            "git": {
                "commit": self.commit,
                "dirty": False,
                "harness_sha256": h,
                "rewritten_from": {
                    "commit": "1" * 40,
                    "harness_sha256": "2" * 64,
                    "map_sha256": "3" * 64,
                },
            }
        }
        status, detail = check_harness_provenance(valid_block, repo=str(self.repo))
        self.assertEqual("verified", status, detail)
        self.assertIn("re-anchored from", detail)

        for bad_rf in (
            {"commit": "bad", "harness_sha256": "2" * 64, "map_sha256": "3" * 64},
            {"commit": "1" * 40, "harness_sha256": "bad", "map_sha256": "3" * 64},
            {"commit": "1" * 40, "harness_sha256": "2" * 64, "map_sha256": "bad"},
            {"commit": "1" * 40, "harness_sha256": "2" * 64, "map_sha256": "3" * 64, "extra": "x"},
        ):
            with self.subTest(bad_rf=bad_rf):
                bad_block = copy.deepcopy(valid_block)
                bad_block["git"]["rewritten_from"] = bad_rf
                self.assertIsNone(get_reproducible_harness_source(bad_block, repo=str(self.repo)))
                self.assertEqual("inconsistent", check_harness_provenance(bad_block, repo=str(self.repo))[0])

    def _write_record(self, map_sha256, pairs, *, commit=True, stage=False):
        path = self.repo / HISTORY_REWRITE_REL
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "schema_version": 1,
            "map_sha256": map_sha256,
            "ancestry_mappings": [
                {"from_commit": from_commit, "commit": to_commit}
                for from_commit, to_commit in sorted(pairs)
            ],
            "reanchored_blocks": 0,
        }, indent=2) + "\n", encoding="utf-8", newline="\n")
        if commit:
            return _commit_all(self.repo, "history rewrite record", 1700000009)
        if stage:
            _git(self.repo, "add", HISTORY_REWRITE_REL)
        return None

    def _side_commit(self):
        """A commit object present in the repository that is not an ancestor of main."""
        _git(self.repo, "checkout", "-q", "-b", "side")
        (self.repo / "side.txt").write_text("side\n", encoding="utf-8")
        side = _commit_all(self.repo, "side", 1700000002)
        _git(self.repo, "checkout", "-q", "main")
        return side

    @staticmethod
    def _anc_block(from_commit, to_commit, map_sha256):
        return {
            "commit": from_commit,
            "dirty": True,
            "ancestry_rewritten_to": {
                "commit": to_commit, "from_commit": from_commit, "map_sha256": map_sha256,
            },
        }

    def test_forged_ancestry_rewritten_to_promotes_nothing_without_a_committed_record(self):
        from tools.audit import audit_legacy_attribution as legacy_audit

        side = self._side_commit()
        absent = "a" * 40
        forged_map = "0" * 64
        with mock.patch.object(legacy_audit, "REPO", str(self.repo)):
            # The scorer's probe: no rewrite has happened, so no record exists.
            for from_commit in (absent, side):
                with self.subTest(from_commit=from_commit, record="none"):
                    self.assertFalse(legacy_audit._git_commit_is_in_history(
                        self._anc_block(from_commit, self.commit, forged_map)))

            # A record that lists the forged pairs but is not committed at HEAD.
            pairs = {(absent, self.commit), (side, self.commit)}
            self._write_record(forged_map, pairs, commit=False)
            for from_commit in (absent, side):
                with self.subTest(from_commit=from_commit, record="untracked"):
                    self.assertFalse(legacy_audit._git_commit_is_in_history(
                        self._anc_block(from_commit, self.commit, forged_map)))
            self._write_record(forged_map, pairs, commit=False, stage=True)
            for from_commit in (absent, side):
                with self.subTest(from_commit=from_commit, record="staged"):
                    self.assertFalse(legacy_audit._git_commit_is_in_history(
                        self._anc_block(from_commit, self.commit, forged_map)))

            # Committed, then edited in the work tree: only the committed bytes count.
            real_map = "4" * 64
            self._write_record(real_map, {(absent, self.commit)})
            self._write_record(forged_map, pairs, commit=False)
            with self.subTest(record="edited after commit"):
                self.assertFalse(legacy_audit._git_commit_is_in_history(
                    self._anc_block(absent, self.commit, forged_map)))
                self.assertFalse(legacy_audit._git_commit_is_in_history(
                    self._anc_block(absent, self.commit, real_map)))
                self.assertFalse(legacy_audit._git_commit_is_in_history(
                    self._anc_block(side, self.commit, forged_map)))
            _git(self.repo, "checkout", "-q", "--", HISTORY_REWRITE_REL)
            self.assertTrue(legacy_audit._git_commit_is_in_history(
                self._anc_block(absent, self.commit, real_map)))

    def test_ancestry_rewritten_to_must_match_the_committed_record(self):
        from tools.audit import audit_legacy_attribution as legacy_audit

        side = self._side_commit()
        absent = "a" * 40
        unlisted = "b" * 40
        map_sha = "4" * 64
        # The rewrite target is an ancestor of HEAD. self.commit is listed as a
        # from_commit too, to check that an old commit still in history is refused.
        (self.repo / "later.txt").write_text("later\n", encoding="utf-8")
        record_parent = _commit_all(self.repo, "rewritten target", 1700000003)
        not_on_main = "d" * 40
        self._write_record(map_sha, {
            (absent, record_parent), (side, record_parent), (self.commit, record_parent),
            (not_on_main, side),
        })
        with mock.patch.object(legacy_audit, "REPO", str(self.repo)):
            # Positive control: a vouched pair verifies whether or not the old
            # object is still in this clone, so the answer is the same everywhere.
            self.assertTrue(legacy_audit._git_commit_is_in_history(
                self._anc_block(absent, record_parent, map_sha)))
            self.assertTrue(legacy_audit._git_commit_is_in_history(
                self._anc_block(side, record_parent, map_sha)))
            refused = {
                "wrong map digest": self._anc_block(absent, record_parent, "5" * 64),
                "pair not in record": self._anc_block(unlisted, record_parent, map_sha),
                "target differs from record": self._anc_block(absent, self.commit, map_sha),
                "old commit still in history": self._anc_block(self.commit, record_parent, map_sha),
            }
            for name, block in refused.items():
                with self.subTest(name):
                    self.assertFalse(legacy_audit._git_commit_is_in_history(block))
            both = self._anc_block(absent, record_parent, map_sha)
            both["rewritten_from"] = {"commit": absent, "harness_sha256": "2" * 64, "map_sha256": map_sha}
            self.assertFalse(legacy_audit._git_commit_is_in_history(both))
            mismatched = self._anc_block(absent, record_parent, map_sha)
            mismatched["ancestry_rewritten_to"]["from_commit"] = unlisted
            self.assertFalse(legacy_audit._git_commit_is_in_history(mismatched))
            # A block may not borrow another block's vouched pair.
            borrowed = self._anc_block(absent, record_parent, map_sha)
            borrowed["commit"] = unlisted
            self.assertFalse(legacy_audit._git_commit_is_in_history(borrowed))
            # A vouched pair still needs its target in current history.
            self.assertFalse(legacy_audit._git_commit_is_in_history(
                self._anc_block(not_on_main, side, map_sha)))

            # rewritten_from must carry the record's digest as well.
            rf_block = {
                "commit": self.commit,
                "dirty": False,
                "rewritten_from": {"commit": absent, "harness_sha256": "2" * 64, "map_sha256": map_sha},
            }
            self.assertTrue(legacy_audit._git_commit_is_in_history(rf_block))
            malformed = copy.deepcopy(rf_block)
            malformed["rewritten_from"]["harness_sha256"] = "bad"
            self.assertFalse(legacy_audit._git_commit_is_in_history(malformed))
            # A record-bound rewritten_from does not vouch for its block's own
            # commit: that commit must still be an ancestor of HEAD.
            for name, commit in {"side commit": side, "absent commit": unlisted}.items():
                with self.subTest(name):
                    off_main = copy.deepcopy(rf_block)
                    off_main["commit"] = commit
                    self.assertFalse(legacy_audit._git_commit_is_in_history(off_main))
            rf_block["rewritten_from"]["map_sha256"] = "5" * 64
            self.assertFalse(legacy_audit._git_commit_is_in_history(rf_block))

    def test_rewritten_from_and_gold_rewritten_from_need_the_record(self):
        from tools.audit import audit_legacy_attribution as legacy_audit

        gold_sha = hashlib.sha256(self.gold.read_bytes()).hexdigest()
        meta = {
            "gold_path": "app/fixtures/gold.json",
            "gold_sha256": gold_sha,
            "gold_lines": 1,
            "gold_rewritten_from": {"gold_sha256": "5" * 64, "map_sha256": "4" * 64},
        }
        rf_block = {
            "commit": self.commit,
            "dirty": False,
            "rewritten_from": {"commit": "a" * 40, "harness_sha256": "2" * 64, "map_sha256": "4" * 64},
        }
        with mock.patch.object(legacy_audit, "REPO", str(self.repo)):
            self.assertTrue(legacy_audit._current_gold(meta, [])["hash_changed"])
            self.assertFalse(legacy_audit._git_commit_is_in_history(rf_block))
            self._write_record("4" * 64, set())
            self.assertFalse(legacy_audit._current_gold(meta, [])["hash_changed"])
            self.assertTrue(legacy_audit._git_commit_is_in_history(rf_block))
            for name, grf in {
                "wrong map digest": {"gold_sha256": "5" * 64, "map_sha256": "6" * 64},
                "malformed": {"gold_sha256": "bad", "map_sha256": "4" * 64},
                "digest only": {"map_sha256": "4" * 64},
            }.items():
                with self.subTest(name):
                    bad = copy.deepcopy(meta)
                    bad["gold_rewritten_from"] = grf
                    self.assertTrue(legacy_audit._current_gold(bad, [])["hash_changed"])

    def test_malformed_history_rewrite_record_is_ignored(self):
        from experiments.provenance import load_history_rewrite_record

        good = {
            "schema_version": 1,
            "map_sha256": "4" * 64,
            "ancestry_mappings": [{"from_commit": "a" * 40, "commit": self.commit}],
            "reanchored_blocks": 3,
        }
        no_count = {key: value for key, value in good.items() if key != "reanchored_blocks"}
        bad_records = {
            "extra key": {**good, "note": "x"},
            "no count": no_count,
            "bool count": {**good, "reanchored_blocks": True},
            "negative count": {**good, "reanchored_blocks": -1},
            "text count": {**good, "reanchored_blocks": "3"},
            "schema": {**good, "schema_version": 2},
            "bool schema": {**good, "schema_version": True},
            "map digest": {**good, "map_sha256": "4" * 63},
            "short target": {**good, "ancestry_mappings": [{"from_commit": "a" * 40, "commit": "c" * 12}]},
            "self pair": {**good, "ancestry_mappings": [{"from_commit": self.commit, "commit": self.commit}]},
            "duplicate from": {**good, "ancestry_mappings": good["ancestry_mappings"] * 2},
            "not a list": {**good, "ancestry_mappings": {}},
        }
        path = self.repo / HISTORY_REWRITE_REL
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(good), encoding="utf-8")
        _commit_all(self.repo, "good record", 1700000010)
        self.assertEqual("4" * 64, load_history_rewrite_record(str(self.repo))["map_sha256"])
        for name, record in bad_records.items():
            with self.subTest(name):
                path.write_text(json.dumps(record), encoding="utf-8")
                _commit_all(self.repo, f"bad record {name}", 1700000011)
                self.assertIsNone(load_history_rewrite_record(str(self.repo)))

    def test_pdnc_context_result_rejects_malformed_gold_rewritten_from(self):
        from experiments import pdnc_context_evidence as pce

        books = pce.get_context_books("pilot", "evidence")
        bundle = {
            "books": list(books),
            "limit": 1,
            "entries": [
                {"id": f"{book}-0", "line": "Hi", "expected_speaker": "ALICE"}
                for book in books
            ],
        }
        bundle_path = self.repo / "bundle.json"
        bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
        bundle_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        doc = {
            "meta": {
                "validation": "ok",
                "finished": 1.0,
                "phase": "pilot",
                "intervention": "evidence",
                "decoding": {"books": list(books), "limit": 1},
                "gold_sha256": bundle_sha,
                "gold_rewritten_from": {"gold_sha256": "bad", "map_sha256": "4" * 64},
            },
            "rows": [],
        }
        res_path = self.repo / "result.json"
        res_path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "malformed gold_rewritten_from"):
            pce.get_completed_context_result(res_path, bundle_path, "pilot", "evidence", 1)


if __name__ == "__main__":
    unittest.main()
