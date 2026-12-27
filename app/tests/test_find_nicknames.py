from tests.test_support import assert_file_lock_released
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from core import get_script_line_counts
import find_nicknames
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


SPEAKERS = ["NARRATOR", "BEATRICE", "VUNARO"]


def _parse(aliases):
    raw = json.dumps({"aliases": aliases, "evidence": {}})
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        parsed, _evidence = find_nicknames._parse_alias_response(raw, SPEAKERS)
    return parsed, buffer.getvalue()


class ParseAliasResponseTests(unittest.TestCase):
    def test_alias_free_discovery_preserves_human_registry(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "aliases.json")
            path.write_text(json.dumps({"Betty": "Beatrice"}))
            self.assertEqual({"Betty": "Beatrice"},
                             find_nicknames.save_discovered_aliases(str(path), {}))
            self.assertEqual({"Betty": "Beatrice"}, json.loads(path.read_text()))

    def test_discovery_merges_latest_registry_and_keeps_existing_conflicts(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "aliases.json")
            path.write_text(json.dumps({"Betty": "BEATRICE"}))
            result = find_nicknames.save_discovered_aliases(
                str(path), {"Betty": "BETTY", "Tibbo": "TIBBS"}, roster=["TIBBS"])
            self.assertEqual({"Betty": "BEATRICE", "Tibbo": "TIBBS"}, result)
            self.assertEqual(result, json.loads(path.read_text()))

    def test_discovery_refuses_to_replace_unreadable_human_registry(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "aliases.json")
            path.write_text('{broken')
            with self.assertRaisesRegex(ValueError, "valid JSON object"):
                find_nicknames.save_discovered_aliases(str(path), {"Tibbo": "TIBBS"})
            self.assertEqual('{broken', path.read_text())

    def test_exact_variant_resolves_case_insensitively(self):
        parsed, output = _parse({"Vunaro": "BEATRICE"})
        self.assertEqual({"VUNARO": "BEATRICE"}, parsed)
        self.assertNotIn("[near-miss]", output)

    def test_near_miss_variant_is_dropped_but_reported(self):
        parsed, output = _parse({"BEATRICES": "VUNARO"})
        self.assertEqual({}, parsed)
        self.assertIn("[near-miss] variant 'BEATRICES'", output)
        self.assertIn("closest is 'BEATRICE'", output)
        self.assertIn("not merged", output)

    def test_clean_miss_variant_is_dropped_silently(self):
        parsed, output = _parse({"TIBBO": "VUNARO"})
        self.assertEqual({}, parsed)
        self.assertNotIn("[near-miss]", output)

    def test_near_miss_canonical_is_reported_and_unapproved_mapping_dropped(self):
        parsed, output = _parse({"VUNARO": "BEATRICES"})
        self.assertEqual({}, parsed)
        self.assertIn("[near-miss] canonical 'BEATRICES'", output)
        self.assertIn("closest is 'BEATRICE'", output)

    def test_novel_canonical_without_near_miss_is_dropped(self):
        parsed, output = _parse({"VUNARO": "VENTARI"})
        self.assertEqual({}, parsed)
        self.assertNotIn("[near-miss]", output)

    def test_punctuation_variant_resolves_via_shared_normalization(self):
        # "MR SMITH" and "MR. SMITH" share the same _identity_key (casefold +
        # strip non-word chars), so the shared resolver must match them even
        # though a plain .strip().lower() comparison would not.
        raw = json.dumps({"aliases": {"MR SMITH": "VUNARO"}, "evidence": {}})
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            parsed, _evidence = find_nicknames._parse_alias_response(
                raw, ["NARRATOR", "VUNARO", "MR. SMITH"])
        self.assertEqual({"MR. SMITH": "VUNARO"}, parsed)
        self.assertNotIn("[near-miss]", buffer.getvalue())




class ConcurrentAliasPublicationTests(unittest.TestCase):
    def test_http_correction_and_discovery_share_lock_and_latest_human_values(self):
        import copy
        import threading
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import core
        from routers import script
        from utils import file_lock
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "aliases.json")
            path.write_text(json.dumps({"Betty": "OLD_ROOT", "Removed": "OLD"}))
            before = path.read_bytes()
            manual_input = {" Betty ": " HUMAN_ROOT ", "Human": "ROOT", " ": "discard"}
            discovered = {"Betty": "MODEL_ROOT", "Auto": "AUTO_ROOT"}
            original_inputs = copy.deepcopy((manual_input, discovered))
            manual_publisher_entered = threading.Event()
            release_manual = threading.Event()
            discovery_attempted = threading.Event()
            discovery_done = threading.Event()
            errors, responses, outputs = [], [], []
            original_write = script.atomic_json_write

            def pause_manual_publication(value, destination, **kwargs):
                self.assertEqual(str(path), destination)
                self.assertTrue(Path(str(path) + '.lock').is_file())
                manual_publisher_entered.set()
                if not release_manual.wait(3):
                    raise AssertionError('Manual fixture publication was not released')
                return original_write(value, destination)

            def observe_discovery_lock(destination):
                self.assertEqual(str(path), destination)
                discovery_attempted.set()
                return file_lock(destination)

            app = FastAPI()
            app.include_router(script.router)
            with patch_family(SCRIPT_ROUTER_FAMILY, "CHARACTER_ALIASES_PATH", str(path)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch.object(core, "process_state", {}), patch.object(core, "_task_claims", {}), \
                 patch.object(core, "_gpu_leases", {}), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "atomic_json_write", side_effect=pause_manual_publication), \
                 patch.object(find_nicknames, "file_lock", side_effect=observe_discovery_lock), \
                 TestClient(app) as client:
                def manual_worker():
                    try:
                        responses.append(client.post('/api/character_aliases', json=manual_input))
                    except BaseException as error:
                        errors.append(error)

                def discovery_worker():
                    try:
                        outputs.append(find_nicknames.save_discovered_aliases(str(path), discovered, roster=["AUTO_ROOT"]))
                    except BaseException as error:
                        errors.append(error)
                    finally:
                        discovery_done.set()

                manual = threading.Thread(target=manual_worker)
                discovery = threading.Thread(target=discovery_worker)
                try:
                    manual.start()
                    self.assertTrue(manual_publisher_entered.wait(3))
                    discovery.start()
                    self.assertTrue(discovery_attempted.wait(3))
                    self.assertFalse(discovery_done.wait(0.05), 'Discovery bypassed the held manual-publication lock')
                    self.assertEqual(before, path.read_bytes())
                    self.assertTrue(Path(str(path) + '.lock').is_file())
                finally:
                    release_manual.set()
                    for thread in (manual, discovery):
                        if thread.ident is not None:
                            thread.join(5)
                self.assertFalse(manual.is_alive())
                self.assertFalse(discovery.is_alive())
            self.assertEqual([], errors)
            self.assertEqual(200, responses[0].status_code, responses[0].text)
            self.assertEqual({'status':'saved', 'count':2}, responses[0].json())
            expected = {'Betty':'HUMAN_ROOT', 'Human':'ROOT', 'Auto':'AUTO_ROOT'}
            self.assertEqual([expected], outputs)
            self.assertEqual(expected, json.loads(path.read_text()))
            assert_file_lock_released(str(path))
            self.assertEqual(original_inputs, (manual_input, discovered))


class DamagedScriptEntryTests(unittest.TestCase):
    def test_non_text_speaker_type_or_text_rows_are_skipped_without_attribute_error(self):
        damaged_entries = [
            {"speaker": 123, "text": "Number speaker."},
            {"speaker": ["Al"], "text": "List speaker."},
            {"speaker": 0, "type": "Dora", "text": "An empty speaker of any kind uses the type, as the line counts do."},
            {"speaker": None, "type": 456, "text": "Number legacy type."},
            {"speaker": "Alice", "text": 789},
            {"speaker": "Alice", "text": ["List text."]},
            "not-a-dict",
            None,
            {"speaker": "Alice", "text": "Bob waited beside the gate."},
            {"type": "Bob", "text": "Alice waved back to Bob."},
            {"speaker": "NARRATOR", "text": "Alice and Bob walked down the road."},
        ]
        speakers, samples, cooccur = find_nicknames.collect_context(damaged_entries)
        self.assertEqual(["Alice", "Bob", "Dora", "NARRATOR"], speakers)
        self.assertEqual({"Alice": ["Bob waited beside the gate."],
                          "Bob": ["Alice waved back to Bob."],
                          "Dora": ["An empty speaker of any kind uses the type, as the line counts do."],
                          "NARRATOR": ["Alice and Bob walked down the road."]}, samples)
        self.assertEqual(["Alice waved back to Bob.", "Alice and Bob walked down the road."], cooccur)

    def test_entry_helpers_preserve_valid_speaker_and_legacy_type_fallback(self):
        self.assertEqual("Alice", find_nicknames._entry_speaker({"speaker": " Alice "}))
        self.assertEqual("Alice", find_nicknames._entry_speaker({"speaker": "", "type": " Alice "}))
        self.assertEqual("Alice", find_nicknames._entry_speaker({"speaker": None, "type": "Alice"}))
        self.assertEqual("Hello", find_nicknames._entry_text({"text": " Hello "}))
        self.assertEqual("", find_nicknames._entry_speaker({"speaker": 5}))
        self.assertEqual("", find_nicknames._entry_speaker({"speaker": ["Al"]}))
        self.assertEqual("", find_nicknames._entry_text({"text": 5}))
        self.assertEqual("", find_nicknames._entry_text({"text": ["Hi"]}))

    def test_the_scan_says_how_many_damaged_lines_it_leaves_out(self):
        healthy = [{"speaker": 0, "type": "Dora", "text": "An empty speaker uses the type."}]
        damaged = [{"speaker": ["Carol"], "text": "A character who speaks only here."},
                   {"speaker": None, "type": 7, "text": "A number."}, {"speaker": "Dora", "text": ["List text."]}, "not a line"]
        for entries, expected in (healthy, []), (healthy + damaged, [
                "WARNING: 4 script line(s) have a damaged speaker name or text, so they were left out. "
                "A character who speaks only there is not in the result."]):
            with self.subTest(lines=len(entries)), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(({}, {}), find_nicknames.find_nicknames(None, "model", entries))
                self.assertEqual(expected, out.getvalue().splitlines())
                self.assertEqual({"Dora": 1}, get_script_line_counts(entries))  # these leave out the same lines


if __name__ == "__main__":
    unittest.main()
