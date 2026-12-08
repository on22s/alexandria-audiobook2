import importlib.util
import json
import stat
import tempfile
import unittest
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "tools" / "label_graphify_opencode.py"
_SPEC = importlib.util.spec_from_file_location("label_graphify_opencode", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


class LabelGraphifyOpenCodeTests(unittest.TestCase):
    def test_build_community_summaries_ranks_by_file_frequency_and_degree_skipping_docstrings(self):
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

        summaries = mod.build_community_summaries(graph_data, analysis_data)
        self.assertEqual(len(summaries), 1)
        cid, line = summaries[0]
        self.assertEqual(cid, "0")
        self.assertIn("top_files=['app/zzz_dominant.py(4)', 'app/aaa_minor.py(1)']", line)
        # Highest-degree hub zzz_hub() comes before alphabetical aaa_helper(), and docstring node is excluded.
        self.assertIn("top_hubs=['zzz_hub()', 'zzz_low()', 'zzz_mid()', 'aaa_helper()']", line)
        self.assertNotIn("Atomically publish", line)

    def test_missing_only_skips_curated_labels_and_keeps_placeholders(self):
        graph_data = {
            "nodes": [
                {"id": "n0", "label": "fn0()", "source_file": "app/a.py"},
                {"id": "n1", "label": "fn1()", "source_file": "app/b.py"},
                {"id": "n2", "label": "fn2()", "source_file": "app/c.py"},
            ],
            "links": [],
        }
        analysis_data = {"communities": {"0": ["n0"], "1": ["n1"], "2": ["n2"]}}
        existing = {"0": "Curated Subsystem", "1": "Community 1"}

        summaries = mod.build_community_summaries(
            graph_data, analysis_data, existing_labels=existing, missing_only=True
        )
        self.assertEqual([cid for cid, _ in summaries], ["1", "2"])

    def test_parse_label_response_extracts_wrapped_json_and_rejects_omissions_or_placeholders(self):
        wrapped = 'Sure!\n```json\n{"0": "GPU   Task Locks", "1": "Audio Export"}\n```'
        self.assertEqual(
            mod.parse_label_response(wrapped, ["0", "1"]),
            {"0": "GPU Task Locks", "1": "Audio Export"},
        )

        with self.assertRaisesRegex(ValueError, "omitted 1 community"):
            mod.parse_label_response('{"0": "GPU Task Locks"}', ["0", "1"])

        with self.assertRaisesRegex(ValueError, "empty or placeholder"):
            mod.parse_label_response('{"0": "Community 0"}', ["0"])

        with self.assertRaisesRegex(ValueError, "did not contain a JSON object"):
            mod.parse_label_response("no json here", ["0"])

    def test_resolve_graphify_python_reads_shebang_and_fails_loudly_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_py = tmp_path / "python3"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_py.chmod(fake_py.stat().st_mode | stat.S_IXUSR)

            fake_graphify = tmp_path / "graphify"
            fake_graphify.write_text(f"#!{fake_py}\nprint('hi')\n", encoding="utf-8")
            fake_graphify.chmod(fake_graphify.stat().st_mode | stat.S_IXUSR)

            resolved = mod.resolve_graphify_python(which_fn=lambda name: str(fake_graphify) if name == "graphify" else None)
            self.assertEqual(resolved, fake_py)

            with self.assertRaises(FileNotFoundError):
                mod.resolve_graphify_python(which_fn=lambda _name: None)

    def test_run_labeling_writes_atomically_and_preserves_existing_file_on_batch_error(self):
        with tempfile.TemporaryDirectory() as tmp:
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
            labels_path = out_dir / ".graphify_labels.json"
            labels_path.write_text(json.dumps({"0": "Original Label"}), encoding="utf-8")

            # Batch failure must not clobber existing labels on disk.
            def failing_runner(_prompt: str) -> str:
                raise RuntimeError("boom")

            with self.assertRaisesRegex(RuntimeError, "boom"):
                mod.run_labeling(repo, skip_report=True, batch_runner=failing_runner)
            self.assertEqual(json.loads(labels_path.read_text(encoding="utf-8")), {"0": "Original Label"})

            # Successful --missing-only preserves existing curated label and adds the missing one.
            def ok_runner(prompt: str) -> str:
                self.assertIn("1 (1 nodes)", prompt)
                self.assertNotIn("0 (1 nodes)", prompt)
                return '{"1": "Audio Export Pipeline"}'

            result = mod.run_labeling(repo, missing_only=True, skip_report=True, batch_runner=ok_runner)
            self.assertEqual(result, {"0": "Original Label", "1": "Audio Export Pipeline"})
            self.assertEqual(json.loads(labels_path.read_text(encoding="utf-8")), result)

    def test_find_duplicate_labels_flags_collisions(self):
        dups = mod.find_duplicate_labels({"0": "Audio Export", "1": "GPU Locks", "2": "Audio Export"})
        self.assertEqual(dups, {"Audio Export": ["0", "2"]})


if __name__ == "__main__":
    unittest.main()
