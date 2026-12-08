import importlib.util
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "tools" / "label_graphify_opencode.py"
_SPEC = importlib.util.spec_from_file_location("label_graphify_opencode", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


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


if __name__ == "__main__":
    unittest.main()
