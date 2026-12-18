"""Regression tests for cast-list attestation, reply shapes, and conflicts (#3446, #3419, #3420)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cast_list
from tests import test_incremental_cast as inc_fixtures
from tests.test_incremental_cast import Client


class CastAttestationTests(unittest.TestCase):
    """#3446: cast names and aliases must be attested in source text."""

    def test_unattested_misspelled_name_is_refused_and_recorded(self):
        source_text = '"Hello," said Mrs. Brown. Mrs. Brown smiled. "Good day," Mrs. Brown replied.'
        reply = [{"name": "MRS. BROWNE", "aliases": []}, {"name": "MRS. BROWN", "aliases": []}]
        for mode in ("--no-incremental", "--incremental"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(source_text, encoding="utf-8")
                with patch("generate_script.get_response_log_path",
                           return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, Client([reply]), mode)
                self.assertEqual(0, code)
                saved = json.loads(out.read_text(encoding="utf-8"))
                names = [row["name"] for row in saved["cast"]]
                self.assertEqual(["MRS. BROWN"], names)
                self.assertNotIn("MRS. BROWNE", names)
                self.assertEqual([{"name": "MRS. BROWNE", "reason": "not attested in source text"}],
                                 saved["provenance"]["refused_names"])

    def test_unattested_alias_is_dropped_and_recorded(self):
        source_text = '"Hello," said Mrs. Brown. Mrs. Brown smiled. Mrs. Brown waved.'
        reply = [{"name": "MRS. BROWN", "aliases": ["LADY BROWNE"]}]
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(source_text, encoding="utf-8")
            code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, Client([reply]), "--no-incremental")
            self.assertEqual(0, code)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual([{"name": "MRS. BROWN", "aliases": []}], saved["cast"])
            self.assertEqual(
                [{"alias": "LADY BROWNE", "name": "MRS. BROWN", "reason": "not attested in source text"}],
                saved["provenance"]["dropped_aliases"])

    def test_attestation_ignores_case_spacing_honorific_period_and_reuses_pass2(self):
        source_text = '"Hello," said Mrs. Brown. Mrs. Brown smiled. Mrs. Brown left.'
        reply = [{"name": "MRS BROWN", "aliases": ["MRS.  BROWN", "MRS. BROWNE"]}]
        kept, dropped, refused = cast_list.get_cast_attested_in_source(reply, source_text)
        self.assertEqual([{"name": "MRS BROWN", "aliases": []}], kept)
        self.assertEqual([("MRS. BROWNE", "MRS BROWN", "not attested in source text")], dropped)
        self.assertEqual([], refused)
        # Reuses Pass 2's attested_new_speakers (Russian inflection attested via Pass 2).
        cyrillic_source = "С Александрой поговорили. С Александрой согласились. С Александрой ушли."
        cyrillic_reply = [{"name": "АЛЕКСАНДРА", "aliases": []}]
        with patch("three_pass_generate.attested_new_speakers",
                   wraps=__import__("three_pass_generate").attested_new_speakers) as spy:
            kept_ru, _, refused_ru = cast_list.get_cast_attested_in_source(cyrillic_reply, cyrillic_source)
        self.assertGreaterEqual(spy.call_count, 1)
        self.assertEqual([{"name": "АЛЕКСАНДРА", "aliases": []}], kept_ru)
        self.assertEqual([], refused_ru)

    def test_jose_and_accented_jose_are_one_person_unless_last_names_differ(self):
        # Same person across windows (JOSE / JOSÉ)
        text = "José spoke.\n\nJose and Pepe replied.\n\n"
        client = Client([[{"name": "JOSÉ", "aliases": []}], [{"name": "JOSE", "aliases": ["PEPE"]}]])
        cast, _, _ = cast_list.request_incremental_cast(client, "fixture", text, 25, 8000)
        self.assertEqual([{"name": "JOSÉ", "aliases": ["PEPE"]}], cast)
        # Whole-book dedup also unifies JOSE and JOSÉ
        cleaned, _ = cast_list.get_cast_without_refused_aliases(
            [{"name": "JOSÉ", "aliases": []}, {"name": "JOSE", "aliases": ["PEPE"]}])
        self.assertEqual([{"name": "JOSÉ", "aliases": ["PEPE"]}], cleaned)
        # Different last names stay two distinct people
        text_two = "José Garcia spoke.\n\nJose Lopez replied.\n\n"
        client_two = Client([[{"name": "JOSÉ GARCIA", "aliases": []}], [{"name": "JOSE LOPEZ", "aliases": []}]])
        cast_two, _, _ = cast_list.request_incremental_cast(client_two, "fixture", text_two, 25, 8000)
        self.assertEqual([{"name": "JOSÉ GARCIA", "aliases": []}, {"name": "JOSE LOPEZ", "aliases": []}], cast_two)
        # Cross-accent attestation: text says "José", model replies "JOSE" (and vice versa)
        kept_plain, _, refused_plain = cast_list.get_cast_attested_in_source(
            [{"name": "JOSE", "aliases": []}], "José spoke three times. José smiled.")
        self.assertEqual([{"name": "JOSE", "aliases": []}], kept_plain)
        self.assertEqual([], refused_plain)
        # Unattested last name is refused even when first name matches
        kept, _, refused = cast_list.get_cast_attested_in_source(
            [{"name": "JOSE LOPEZ", "aliases": []}], "José Garcia spoke three times. José Garcia smiled.")
        self.assertEqual([], kept)
        self.assertEqual([("JOSE LOPEZ", "not attested in source text")], refused)

    def test_unattested_canonical_with_attested_alias_promotes_attested_alias(self):
        source_text = "Mrs. Brown spoke. Mrs. Brown smiled. Mrs. Brown waved."
        reply = [{"name": "MRS. BROWNE", "aliases": ["MRS. BROWN"]}]
        kept, dropped, refused = cast_list.get_cast_attested_in_source(reply, source_text)
        self.assertEqual([{"name": "MRS. BROWN", "aliases": []}], kept)
        self.assertEqual([], dropped)
        self.assertEqual([("MRS. BROWNE", "not attested in source text")], refused)

    def test_established_canonical_name_can_gain_new_alias_in_later_window(self):
        text = "Mrs. Brown arrived.\n\nClara laughed.\n\n"
        client = Client([[{"name": "MRS. BROWN", "aliases": []}],
                         [{"name": "MRS. BROWN", "aliases": ["CLARA", "GHOST"]}]])
        cast, _, dropped = cast_list.request_incremental_cast(client, "fixture", text, 22, 8000)
        self.assertEqual([{"name": "MRS. BROWN", "aliases": ["CLARA"]}], cast)
        self.assertEqual([("GHOST", "MRS. BROWN", "not attested in source text")], dropped)


class CastReplyShapeAndRetryTests(unittest.TestCase):
    """#3419: accept four unambiguous reply shapes and name parse errors on retry."""

    def test_flat_alternating_name_and_alias_list_parses(self):
        raw = json.dumps(["ALICE", ["THE PILOT"], "BOB", ["THE COOK"], "CAROL"])
        self.assertEqual(
            [{"name": "ALICE", "aliases": ["THE PILOT"]},
             {"name": "BOB", "aliases": ["THE COOK"]},
             {"name": "CAROL", "aliases": []}],
            cast_list.parse_cast_list(raw))
        for bad in ([["ALICE"]], ["ALICE", ["A"], ["B"]], ["ALICE", [1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cast_list.parse_cast_list(json.dumps(bad))

    def test_name_to_aliases_mapping_parses(self):
        raw = json.dumps({"ANNE ELLIOT": ["ANNE", "MISS ELLIOT"], "CAPTAIN WENTWORTH": ["WENTWORTH"]})
        self.assertEqual(
            [{"name": "ANNE ELLIOT", "aliases": ["ANNE", "MISS ELLIOT"]},
             {"name": "CAPTAIN WENTWORTH", "aliases": ["WENTWORTH"]}],
            cast_list.parse_cast_list(raw))

    def test_single_bare_cast_object_parses(self):
        for raw in (json.dumps({"name": "EDNA", "aliases": ["MRS. PONTELLIER"]}),
                    json.dumps({"NAME": "EDNA", "ALIASES": ["MRS. PONTELLIER"]})):
            with self.subTest(raw=raw):
                self.assertEqual([{"name": "EDNA", "aliases": ["MRS. PONTELLIER"]}],
                                 cast_list.parse_cast_list(raw))

    def test_two_json_values_and_json_followed_by_text_parse(self):
        expected = [{"name": "ALICE", "aliases": []}, {"name": "BOB", "aliases": []}]
        self.assertEqual(
            expected,
            cast_list.parse_cast_list('[{"name": "ALICE", "aliases": []}]\n[{"name": "BOB", "aliases": []}]'))
        self.assertEqual(
            expected,
            cast_list.parse_cast_list('{"name": "ALICE", "aliases": []}\n{"name": "BOB", "aliases": []}'))
        self.assertEqual(
            [{"name": "ALICE", "aliases": []}],
            cast_list.parse_cast_list('[{"name": "ALICE", "aliases": []}]\nNote: Alice is the only speaker.'))
        self.assertEqual(
            [{"name": "ALICE", "aliases": []}],
            cast_list.parse_cast_list('```json\n[{"name": "ALICE", "aliases": []}]\n```\nDone.'))
        for malformed in ('[{"name": "ALICE"}], {"name": "BOB"}',
                          '[{"name": "ALICE"}] {bad',
                          '[{"name": "ALICE"}]]'):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                cast_list.parse_cast_list(malformed)

    def test_malformed_json_retry_names_parse_error_without_leaking_reply(self):
        bad_reply = '[{"name": "PRIVATE-SECRET" "aliases": []}]'
        good_reply = [{"name": "ALICE", "aliases": []}]
        client = Client([(bad_reply, "stop"), good_reply])
        with tempfile.TemporaryDirectory() as directory, \
                patch("generate_script.get_response_log_path",
                      return_value=str(Path(directory) / "responses.log")):
            cast, _, attempts = cast_list.request_cast_list(client, "fixture", "Alice spoke.", 1000)
        self.assertEqual(good_reply, cast)
        self.assertEqual(2, attempts)
        first_prompt = client.requests[0]["messages"][0]["content"]
        second_prompt = client.requests[1]["messages"][0]["content"]
        self.assertNotEqual(first_prompt, second_prompt)
        self.assertIn("Expecting ',' delimiter", second_prompt)
        self.assertNotIn("PRIVATE-SECRET", second_prompt)
        # Budget fallback: tight max_input_tokens still retries with base prompt instead of crashing.
        from llm_request_budget import get_prompt_token_estimate
        exact_limit = get_prompt_token_estimate([{"role": "user", "content": cast_list.PROMPT + "Alice spoke."}])
        tight_client = Client([(bad_reply, "stop"), good_reply])
        with tempfile.TemporaryDirectory() as directory, \
                patch("generate_script.get_response_log_path",
                      return_value=str(Path(directory) / "responses.log")):
            cast_tight, _, attempts_tight = cast_list.request_cast_list(
                tight_client, "fixture", "Alice spoke.", 1000, limits={"max_input_tokens": exact_limit})
        self.assertEqual(good_reply, cast_tight)
        self.assertEqual(2, attempts_tight)


class CastConflictAndOversizedParagraphTests(unittest.TestCase):
    """#3420: conflicts and oversized paragraphs must not end the whole cast build."""

    def test_duplicate_canonical_name_in_window_merges_without_failing(self):
        contribution = [{"name": "JANE BENNET", "aliases": ["JANE"]},
                        {"name": "JANE BENNET", "aliases": ["MISS BENNET"]}]
        merged, dropped = cast_list.merge_cast_window([], contribution)
        self.assertEqual([{"name": "JANE BENNET", "aliases": ["JANE", "MISS BENNET"]}], merged)
        self.assertEqual([], dropped)

    def test_duplicate_alias_ownership_drops_conflict_and_keeps_cast(self):
        # Cross-window duplicate alias ownership
        prev = [{"name": "BRADDOCKS", "aliases": ["HENRY"]}]
        merged, dropped = cast_list.merge_cast_window(prev, [{"name": "COHN", "aliases": ["HENRY"]}])
        self.assertEqual([{"name": "BRADDOCKS", "aliases": ["HENRY"]}, {"name": "COHN", "aliases": []}], merged)
        self.assertEqual([("HENRY", "COHN", "more than one character claims it")], dropped)
        # Same-window duplicate alias ownership drops from both claimants
        same_merged, same_dropped = cast_list.merge_cast_window(
            [], [{"name": "BRADDOCKS", "aliases": ["HENRY"]}, {"name": "COHN", "aliases": ["HENRY"]}])
        self.assertEqual([{"name": "BRADDOCKS", "aliases": []}, {"name": "COHN", "aliases": []}], same_merged)
        self.assertEqual(2, len(same_dropped))

    def test_alias_colliding_with_canonical_name_drops_alias_in_both_directions(self):
        # Cross-window: alias collides with established canonical name
        prev = [{"name": "MADAME LEBRUN", "aliases": []}]
        merged, dropped = cast_list.merge_cast_window(
            prev, [{"name": "MADAME PONTELLIER", "aliases": ["MADAME LEBRUN"]}])
        self.assertEqual(
            [{"name": "MADAME LEBRUN", "aliases": []}, {"name": "MADAME PONTELLIER", "aliases": []}],
            merged)
        self.assertEqual([("MADAME LEBRUN", "MADAME PONTELLIER", "it is another character's name")], dropped)
        # Same-window: row 1 claims row 2's canonical name as an alias
        same_merged, same_dropped = cast_list.merge_cast_window(
            [], [{"name": "MRS. JOHN DASHWOOD", "aliases": ["MRS. DASHWOOD"]},
                 {"name": "MRS. DASHWOOD", "aliases": []}])
        self.assertEqual(
            [{"name": "MRS. JOHN DASHWOOD", "aliases": []}, {"name": "MRS. DASHWOOD", "aliases": []}],
            same_merged)
        self.assertEqual([("MRS. DASHWOOD", "MRS. JOHN DASHWOOD", "it is another character's name")], same_dropped)

    def test_oversized_paragraph_splits_cleanly_without_refusing_book(self):
        sentence = "Elizabeth Bennet spoke with calm resolve. "
        long_para = sentence * 363  # 15,246 chars, > 15,000
        self.assertGreater(len(long_para), 15000)
        windows = list(cast_list.iter_source_windows(long_para, 15000))
        self.assertEqual(2, len(windows))
        self.assertEqual(long_para, "".join(part for _, _, part in windows))
        self.assertTrue(all(0 < len(part) <= 15000 for _, _, part in windows))
        # Preferred split at sentence boundary
        self.assertTrue(windows[0][2].endswith(". "))
        # Full incremental build succeeds on the oversized paragraph
        client = Client([[{"name": "ELIZABETH BENNET", "aliases": []}], []])
        cast, win_meta, _ = cast_list.request_incremental_cast(client, "fixture", long_para, 15000, 8000)
        self.assertEqual([{"name": "ELIZABETH BENNET", "aliases": []}], cast)
        self.assertEqual(2, len(win_meta))
        # Hard split fallback preserves CRLF atomically
        crlf_text = "x" * 9 + "\r\n" + "y" * 9
        crlf_windows = list(cast_list.iter_source_windows(crlf_text, 10))
        self.assertEqual(crlf_text, "".join(part for _, _, part in crlf_windows))
        self.assertFalse(any(part.endswith("\r") for _, _, part in crlf_windows))


if __name__ == "__main__":
    unittest.main()
