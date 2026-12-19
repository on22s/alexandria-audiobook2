import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "tools" / "label_graphify_opencode.py"
_SPEC = importlib.util.spec_from_file_location("label_graphify_opencode", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def _live_graphify_bin():
    graphify_bin = shutil.which("graphify")
    if graphify_bin and os.name == "posix":
        return graphify_bin
    return None


def _make_repo(tmp: str) -> Path:
    repo = Path(tmp)
    out_dir = repo / "graphify-out"
    out_dir.mkdir()
    (out_dir / "graph.json").write_text(
        json.dumps(
            {
                "nodes": [
                    {"id": "n0", "label": "lock_gpu()", "source_file": "app/core.py"},
                    {"id": "n1", "label": "export_mp3()", "source_file": "app/project.py"},
                ],
                "links": [{"source": "n1", "target": "n0"}],
            }
        ),
        encoding="utf-8",
    )
    (out_dir / ".graphify_analysis.json").write_text(
        json.dumps({"communities": {"0": ["n0"], "1": ["n1"]}, "cohesion": {"0": 1.0, "1": 1.0}}),
        encoding="utf-8",
    )
    return repo


class LabelGraphifyOpenCodeTests(unittest.TestCase):
    def test_summaries_rank_by_file_frequency_and_degree_and_skip_docstrings(self):
        graph_data = {
            "nodes": [
                {"id": "a1", "label": "aaa_helper()", "source_file": "app/aaa_minor.py"},
                {"id": "doc1", "label": "Atomically publish a retry into book.", "source_file": "app/zzz_dominant.py"},
                {"id": "z1", "label": "zzz_low()", "source_file": "app/zzz_dominant.py"},
                {"id": "z2", "label": "zzz_hub()", "source_file": "app/zzz_dominant.py"},
                {"id": "z3", "label": "zzz_mid()", "source_file": "app/zzz_dominant.py"},
            ],
            "links": [
                {"source": "z2", "target": "z1"},
                {"source": "z2", "target": "z3"},
                {"source": "z2", "target": "a1"},
                {"source": "z3", "target": "z1"},
            ],
        }
        analysis_data = {"communities": {"0": ["a1", "doc1", "z1", "z2", "z3"]}}

        [(cid, line)] = mod.build_community_summaries(graph_data, analysis_data)
        self.assertEqual(cid, "0")
        # The alphabetically-first file must not win over the dominant one.
        self.assertIn("top_files=['app/zzz_dominant.py(4)', 'app/aaa_minor.py(1)']", line)
        # The highest-degree hub comes first; the docstring node is excluded.
        self.assertIn("top_hubs=['zzz_hub()', 'zzz_low()', 'zzz_mid()', 'aaa_helper()']", line)
        self.assertNotIn("Atomically publish", line)

    def test_parse_label_response_extracts_wrapped_json_and_rejects_bad_answers(self):
        wrapped = 'Sure!\n```json\n{"0": "GPU   Task Locks", "1": "Audio Export"}\n```'
        self.assertEqual(
            mod.parse_label_response(wrapped, ["0", "1"]),
            {"0": "GPU Task Locks", "1": "Audio Export"},
        )
        with self.assertRaisesRegex(ValueError, "omitted 1 community"):
            mod.parse_label_response('{"0": "GPU Task Locks"}', ["0", "1"])
        with self.assertRaisesRegex(ValueError, "empty or placeholder"):
            mod.parse_label_response('{"0": "Community 0"}', ["0"])
        with self.assertRaisesRegex(ValueError, "must be a string"):
            mod.parse_label_response('{"0": 7}', ["0"])
        with self.assertRaisesRegex(ValueError, "did not contain a JSON object"):
            mod.parse_label_response("no json here", ["0"])

    def test_failed_batch_leaves_existing_labels_and_sig_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _make_repo(tmp)
            labels_path = repo / "graphify-out" / ".graphify_labels.json"
            sig_path = repo / "graphify-out" / ".graphify_labels.json.sig"
            labels_path.write_text(json.dumps({"0": "Original Label"}), encoding="utf-8")
            sig_path.write_text("{}", encoding="utf-8")

            def failing_runner(_prompt: str) -> str:
                raise RuntimeError("boom")

            with self.assertRaisesRegex(RuntimeError, "boom"):
                mod.run_labeling(repo, batch_runner=failing_runner)
            self.assertEqual(json.loads(labels_path.read_text(encoding="utf-8")), {"0": "Original Label"})
            self.assertTrue(sig_path.exists())

    def test_refresh_removes_stale_sig_before_cluster_only_and_preserves_file_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _make_repo(tmp)
            labels_path = repo / "graphify-out" / ".graphify_labels.json"
            sig_path = repo / "graphify-out" / ".graphify_labels.json.sig"
            labels_path.write_text("{}", encoding="utf-8")
            os.chmod(labels_path, 0o664)
            sig_path.write_text('{"0": "stale"}', encoding="utf-8")
            seen = {}

            def fake_cluster_only(repo_root: Path) -> None:
                # Graphify must not see the stale sig, or it hub-renames our labels.
                seen["sig_present"] = sig_path.exists()
                seen["mode"] = stat.S_IMODE(labels_path.stat().st_mode)
                sig_path.write_text('{"0": "fresh"}', encoding="utf-8")

            result = mod.run_labeling(
                repo,
                batch_runner=lambda _prompt: '{"0": "GPU Locks", "1": "Audio Export"}',
                cluster_only_runner=fake_cluster_only,
            )
            self.assertEqual(result, {"0": "GPU Locks", "1": "Audio Export"})
            self.assertFalse(seen["sig_present"])
            if os.name == "posix":
                self.assertEqual(seen["mode"], 0o664)

    def test_refresh_fails_loudly_when_graphify_replaces_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _make_repo(tmp)
            labels_path = repo / "graphify-out" / ".graphify_labels.json"

            def renaming_cluster_only(_repo_root: Path) -> None:
                labels_path.write_text(json.dumps({"0": "GPU Locks", "1": "export_mp3()"}), encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, r"replaced 1 of 2 label\(s\).*\['1'\]"):
                mod.run_labeling(
                    repo,
                    batch_runner=lambda _prompt: '{"0": "GPU Locks", "1": "Audio Export"}',
                    cluster_only_runner=renaming_cluster_only,
                )

    def test_find_duplicate_labels_flags_collisions(self):
        dups = mod.find_duplicate_labels({"0": "Audio Export", "1": "GPU Locks", "2": "Audio Export"})
        self.assertEqual(dups, {"Audio Export": ["0", "2"]})

    def _assert_directed_build_steps_in_order(self, text):
        required_steps = (
            "graphify update .",
            "g['directed']=True",
            "rm graphify-out/.graphify_build_state.json",
            "graphify update . --force",
            "graphify cluster-only .",
        )
        pos = 0
        for step in required_steps:
            idx = text.find(step, pos)
            self.assertNotEqual(-1, idx, f"missing or out-of-order step {step!r} in:\n{text}")
            pos = idx + len(step)

    def test_directed_build_guidance_replaces_extract_in_script_and_ignore_file(self):
        script_text = _SCRIPT_PATH.read_text(encoding="utf-8")
        ignore_text = (_SCRIPT_PATH.parents[1] / ".graphifyignore").read_text(encoding="utf-8")
        for text in (script_text, ignore_text):
            self.assertNotIn("graphify extract . --code-only", text)
            self._assert_directed_build_steps_in_order(text)
            self.assertIn("first list of callers", text)
            self.assertIn("grep", text.lower())
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as ctx:
                mod.run_labeling(Path(tmp))
            message = str(ctx.exception)
            self.assertNotIn("graphify extract", message)
            self._assert_directed_build_steps_in_order(message)

    def test_missing_analysis_file_reports_directed_build_steps_and_cluster_only_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            out_dir = repo / "graphify-out"
            out_dir.mkdir()
            # Layout produced by graphify 0.9.129 `graphify update . --force`: no .graphify_analysis.json.
            (out_dir / "graph.json").write_text(
                json.dumps({"directed": True, "nodes": [], "links": []}),
                encoding="utf-8",
            )
            (out_dir / "GRAPH_REPORT.md").write_text("# report\n", encoding="utf-8")
            (out_dir / ".graphify_labels.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileNotFoundError) as ctx:
                mod.run_labeling(repo, dry_run=True)
            message = str(ctx.exception)
            self.assertNotIn("graphify extract", message)
            self._assert_directed_build_steps_in_order(message)
        graphify_bin = _live_graphify_bin()
        if graphify_bin:
            with tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp)
                (repo / "a.py").write_text("from b import beta\ndef alpha():\n    return beta()\n", encoding="utf-8")
                (repo / "b.py").write_text("from a import alpha\ndef beta():\n    return alpha()\n", encoding="utf-8")
                env = os.environ.copy()
                env["PATH"] = os.path.dirname(graphify_bin) + os.pathsep + env.get("PATH", "")
                res = subprocess.run(
                    ["bash", "-c", mod._DIRECTED_BUILD_GUIDE],
                    cwd=repo,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(0, res.returncode, res.stdout + res.stderr)
                out_dir = repo / "graphify-out"
                self.assertTrue((out_dir / ".graphify_analysis.json").is_file())
                graph = json.loads((out_dir / "graph.json").read_text(encoding="utf-8"))
                self.assertTrue(graph.get("directed"))
                edges = {(e["source"], e["target"]) for e in graph.get("links", []) if e.get("relation") == "calls"}
                self.assertTrue({("a_alpha", "b_beta"), ("b_beta", "a_alpha")}.issubset(edges), edges)
                self.assertEqual({}, mod.run_labeling(repo, dry_run=True))

    def test_live_graphify_shell_check_is_guarded_to_posix(self):
        with patch.object(shutil, "which", return_value="/fake/graphify") as mock_which:
            with patch.object(os, "name", "nt"):
                self.assertIsNone(_live_graphify_bin())
            with patch.object(os, "name", "posix"):
                self.assertEqual("/fake/graphify", _live_graphify_bin())
            mock_which.assert_called_with("graphify")
        with patch.object(shutil, "which", return_value=None) as mock_which:
            with patch.object(os, "name", "posix"):
                self.assertIsNone(_live_graphify_bin())
            mock_which.assert_called_with("graphify")

        with patch.object(sys.modules[__name__], "_live_graphify_bin", return_value=None), \
                patch.object(subprocess, "run") as mock_run:
            self.test_missing_analysis_file_reports_directed_build_steps_and_cluster_only_layout()
            mock_run.assert_not_called()

        def fake_run(cmd, cwd, env, capture_output, text, timeout):
            self.assertEqual(["bash", "-c", mod._DIRECTED_BUILD_GUIDE], cmd)
            out_dir = Path(cwd) / "graphify-out"
            out_dir.mkdir()
            (out_dir / ".graphify_analysis.json").write_text("{}", encoding="utf-8")
            (out_dir / "graph.json").write_text(
                json.dumps(
                    {
                        "directed": True,
                        "nodes": [],
                        "links": [
                            {"source": "a_alpha", "target": "b_beta", "relation": "calls"},
                            {"source": "b_beta", "target": "a_alpha", "relation": "calls"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with patch.object(sys.modules[__name__], "_live_graphify_bin", return_value="/fake/graphify"), \
                patch.object(subprocess, "run", side_effect=fake_run) as mock_run, \
                patch.object(mod, "run_labeling", wraps=mod.run_labeling) as mock_label:
            self.test_missing_analysis_file_reports_directed_build_steps_and_cluster_only_layout()
            self.assertEqual(1, mock_run.call_count)
            self.assertEqual(2, mock_label.call_count)

    def test_bidirectional_calls_both_survive_degree_count_and_labeling(self):
        graph = {
            "directed": True,
            "nodes": [
                {"id": "a", "label": "alpha()", "source_file": "a.py"},
                {"id": "b", "label": "beta()", "source_file": "b.py"},
            ],
            "links": [
                {"source": "a", "target": "b", "relation": "calls"},
                {"source": "b", "target": "a", "relation": "calls"},
            ],
        }
        degrees = mod.compute_node_degrees(graph)
        self.assertEqual(2, degrees["a"])
        self.assertEqual(2, degrees["b"])
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            out_dir = repo / "graphify-out"
            out_dir.mkdir()
            graph_path = out_dir / "graph.json"
            graph_path.write_text(json.dumps(graph), encoding="utf-8")
            (out_dir / ".graphify_analysis.json").write_text(
                json.dumps({"communities": {"0": ["a", "b"]}}), encoding="utf-8"
            )
            seen = {}

            def fake_cluster_only(repo_root: Path) -> None:
                seen["graph"] = json.loads((repo_root / "graphify-out" / "graph.json").read_text(encoding="utf-8"))

            mod.run_labeling(
                repo,
                batch_runner=lambda _prompt: '{"0": "Mutual Call Pair"}',
                cluster_only_runner=fake_cluster_only,
            )
            self.assertTrue(seen["graph"]["directed"])
            self.assertEqual(
                {("a", "b"), ("b", "a")},
                {(e["source"], e["target"]) for e in seen["graph"]["links"]},
            )


if __name__ == "__main__":
    unittest.main()
