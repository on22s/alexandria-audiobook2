"""Regression tests for cast-list attestation, reply shapes, and conflicts (#3446, #3419, #3420)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cast_list
import paul_cast_parts
from tests import test_incremental_cast as inc_fixtures
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.test_incremental_cast import Client
import badigadi_artifacts
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family


class CastAttestationTests(unittest.TestCase):
    """#3446: cast names and aliases must be attested in source text."""

    def test_unattested_misspelled_name_is_refused_and_recorded(self):
        source_text = '"Hello," said Mrs. Brown. Mrs. Brown smiled. "Good day," Mrs. Brown replied.'
        reply = [{"name": "MRS. BROWNE", "aliases": []}, {"name": "MRS. BROWN", "aliases": []}]
        for mode in ("--no-incremental", "--incremental"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(source_text, encoding="utf-8")
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, Client([reply]), mode)
                self.assertEqual(0, code)
                saved = json.loads(out.read_text(encoding="utf-8"))
                names = [row["name"] for row in saved["cast"]]
                self.assertEqual(["MRS. BROWN"], names)
                self.assertNotIn("MRS. BROWNE", names)
                self.assertEqual([{"name": "MRS. BROWNE", "reason": "not attested in source text"}],
                                 saved["provenance"]["refused_names"])

    def test_unattested_alias_is_dropped_and_recorded_in_private_log_only(self):
        source_text = '"Hello," said Mrs. Brown. Mrs. Brown smiled. Mrs. Brown waved.'
        reply = [{"name": "MRS. BROWN", "aliases": ["LADY BROWNE"]}]
        for mode in ("--no-incremental", "--incremental"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                log_path = Path(directory) / "responses.log"
                source.write_text(source_text, encoding="utf-8")
                stdout = io.StringIO()
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(log_path)):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, Client([reply]), mode, output=stdout)
                self.assertEqual(0, code)
                saved = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual([{"name": "MRS. BROWN", "aliases": []}], saved["cast"])
                self.assertEqual(
                    [{"alias": "LADY BROWNE", "name": "MRS. BROWN", "reason": "not attested in source text"}],
                    saved["provenance"]["dropped_aliases"])
                self.assertNotIn("LADY BROWNE", stdout.getvalue())
                self.assertIn("Dropped 1 unattested cast alias(es).", stdout.getvalue())
                self.assertIn("LADY BROWNE", log_path.read_text(encoding="utf-8"))

    def test_attestation_reuses_pass2_and_refuses_near_misses_and_common_words(self):
        source_text = (
            '"Hello," said Mrs. Brown. Anne met Johnson and John. '
            'They ate al dente pasta while he said the main road was clear.'
        )
        reply = [
            {"name": "MRS. BROWN", "aliases": ["MRS. BROWNE"]},
            {"name": "ANN", "aliases": []},
            {"name": "JOHN", "aliases": ["OHN"]},
            {"name": "AL", "aliases": []},
            {"name": "HE", "aliases": []},
            {"name": "MAIN", "aliases": []},
        ]
        kept, dropped, refused = cast_list.get_cast_attested_in_source(reply, source_text)
        self.assertEqual([{"name": "MRS. BROWN", "aliases": []}, {"name": "JOHN", "aliases": []}], kept)
        self.assertEqual(
            [("MRS. BROWNE", "MRS. BROWN", "not attested in source text"),
             ("OHN", "JOHN", "not attested in source text")],
            dropped)
        self.assertEqual(
            [("ANN", "not attested in source text"),
             ("AL", "only a word with a small letter in source text"),
             ("HE", "only a word with a small letter in source text"),
             ("MAIN", "only a word with a small letter in source text")],
            refused)
        # Reuses Pass 2's get_name_attestation_verdict (Russian inflection attested via Pass 2).
        cyrillic_source = "С Александрой поговорили. С Александрой согласились. С Александрой ушли."
        cyrillic_reply = [{"name": "АЛЕКСАНДРА", "aliases": []}]
        with patch_family(PASS_QUALITY_FAMILY, "get_name_attestation_verdict",
                          wraps=__import__("pass_quality").get_name_attestation_verdict) as spy:
            kept_ru, _, refused_ru = cast_list.get_cast_attested_in_source(cyrillic_reply, cyrillic_source)
        self.assertGreaterEqual(spy.call_count, 1)
        self.assertEqual([{"name": "АЛЕКСАНДРА", "aliases": []}], kept_ru)
        self.assertEqual([], refused_ru)

    def test_cjk_names_attest_like_pass2_including_single_char_and_particles(self):
        # Japanese 1-char name + particle, 2-char name + particle, katakana, Chinese, Korean
        jp_text = "「行こう」と僕は言った。僕は笑った。「はい」と田中が言った。タナカは頷いた。"
        jp_reply = [
            {"name": "僕", "aliases": []},
            {"name": "田中", "aliases": ["タナカ"]},
            {"name": "山田", "aliases": []},
        ]
        kept_jp, _, refused_jp = cast_list.get_cast_attested_in_source(jp_reply, jp_text)
        self.assertEqual([{"name": "僕", "aliases": []}, {"name": "田中", "aliases": ["タナカ"]}], kept_jp)
        self.assertEqual([("山田", "not attested in source text")], refused_jp)
        # Chinese single occurrence and Korean before particle
        zh_text = "张三说：“明天见。”"
        kept_zh, _, refused_zh = cast_list.get_cast_attested_in_source([{"name": "张三", "aliases": []}], zh_text)
        self.assertEqual([{"name": "张三", "aliases": []}], kept_zh)
        self.assertEqual([], refused_zh)
        ko_text = "김 첨지는 웃었다."
        kept_ko, _, refused_ko = cast_list.get_cast_attested_in_source([{"name": "김 첨지", "aliases": []}], ko_text)
        self.assertEqual([{"name": "김 첨지", "aliases": []}], kept_ko)
        self.assertEqual([], refused_ko)
        # End-to-end kappa-style CJK build succeeds without refusing speakers.
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text("「行こう」と僕は言った。僕は笑った。「はい」と田中が言った。", encoding="utf-8")
            code = inc_fixtures.IncrementalCastTests.run_main(
                self, source, out,
                Client([[{"name": "僕", "aliases": []}, {"name": "田中", "aliases": []}]]),
                "--no-incremental")
            self.assertEqual(0, code)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual([{"name": "僕", "aliases": []}, {"name": "田中", "aliases": []}], saved["cast"])

    def test_jose_and_accented_jose_are_one_person_unless_last_names_differ(self):
        # Same person across windows (JOSE / JOSÉ) via get_speaker_identity_key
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
        # Unattested last name is refused even when first name matches
        kept, _, refused = cast_list.get_cast_attested_in_source(
            [{"name": "JOSE LOPEZ", "aliases": []}], "José Garcia spoke three times. José Garcia smiled.")
        self.assertEqual([], kept)
        self.assertEqual([("JOSE LOPEZ", "not attested in source text")], refused)

    def test_unattested_canonical_with_attested_alias_promotes_only_when_unclaimed(self):
        source_text = "Mrs. Brown spoke. Mrs. Brown smiled. Mrs. Brown waved."
        reply = [{"name": "MRS. BROWNE", "aliases": ["MRS. BROWN"]}]
        kept, dropped, refused = cast_list.get_cast_attested_in_source(reply, source_text)
        self.assertEqual([{"name": "MRS. BROWN", "aliases": []}], kept)
        self.assertEqual([], dropped)
        self.assertEqual([("MRS. BROWNE", "not attested in source text")], refused)

    def test_unattested_canonical_never_promotes_alias_belonging_to_another_row(self):
        # Braddocks shape: unattested MRS. BRADDLOCKS must NOT promote BRADDOCKS and merge spouses. No other row has
        # ELIZABETH, so she keeps a row of her own (#3974).
        source_text = "Mrs. Braddocks spoke to Henry Braddocks. Elizabeth laughed. Henry laughed. Braddocks nodded."
        reply = [
            {"name": "MRS. BRADDLOCKS", "aliases": ["BRADDOCKS", "ELIZABETH"]},
            {"name": "BRADDOCKS", "aliases": ["HENRY"]},
        ]
        kept, dropped, refused = cast_list.get_cast_attested_in_source(reply, source_text)
        self.assertEqual([{"name": "BRADDOCKS", "aliases": ["HENRY"]}], kept)
        self.assertCountEqual([["BRADDOCKS", "HENRY"], ["ELIZABETH"]],
                              [[row["name"], *row["aliases"]] for row in paul_cast_parts._finalize_whole_book_cast(reply, source_text)[0]])
        self.assertEqual([("MRS. BRADDLOCKS", "not attested in source text")], refused)
        self.assertEqual([("ELIZABETH", "ELIZABETH", "the reply had it next to a refused name"),
                          ("BRADDOCKS", "MRS. BRADDLOCKS", "its character's name is not attested")], dropped)
        # Also refuses promotion when the attested alias belongs to an earlier window (prior_keys).
        kept_inc, dropped_inc, refused_inc = cast_list.get_cast_attested_in_source(
            [{"name": "MRS. BRADDLOCKS", "aliases": ["BRADDOCKS"]}],
            source_text,
            prior_keys={"braddocks"},
        )
        self.assertEqual([], kept_inc)
        self.assertEqual([("MRS. BRADDLOCKS", "not attested in source text")], refused_inc)
        self.assertEqual(
            [("BRADDOCKS", "MRS. BRADDLOCKS", "its character's name is not attested")],
            dropped_inc)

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
        self.assertEqual(
            [{"name": "ALICE", "aliases": ["THE PILOT"]}],
            cast_list.parse_cast_list(json.dumps(["ALICE", ["THE PILOT"]])))
        for bad in ([["ALICE"]], ["ALICE", ["A"], ["B"]], ["ALICE", [1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cast_list.parse_cast_list(json.dumps(bad))

    def test_name_to_aliases_mapping_parses_and_duplicate_keys_are_refused(self):
        raw = json.dumps({
            "ANNE ELLIOT": ["ANNE", "MISS ELLIOT"],
            "CAPTAIN WENTWORTH": ["WENTWORTH"],
            "LADY RUSSELL": ["RUSSELL"],
        })
        self.assertEqual(
            [{"name": "ANNE ELLIOT", "aliases": ["ANNE", "MISS ELLIOT"]},
             {"name": "CAPTAIN WENTWORTH", "aliases": ["WENTWORTH"]},
             {"name": "LADY RUSSELL", "aliases": ["RUSSELL"]}],
            cast_list.parse_cast_list(raw))
        with self.assertRaisesRegex(ValueError, "ambiguous cast wrapper"):
            cast_list.parse_cast_list('{"ALICE": ["A"], "alice": ["B"]}')
        # Single-key category wrapper still unwraps as main did.
        self.assertEqual(
            [{"name": "ALICE", "aliases": []}],
            cast_list.parse_cast_list(json.dumps({"SPEAKERS": [{"name": "ALICE", "aliases": []}]})))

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
                          '[{"name": "ALICE"}]]',
                          '[{"name": "ALICE"}]\n"BOB"]',
                          '```json\n[{"name": "ALICE"}]\n```\n```json\n[{"name": "BOB"}]\n```'):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                cast_list.parse_cast_list(malformed)

    def test_malformed_json_retry_names_parse_error_without_leaking_reply(self):
        bad_reply = '[{"name": "PRIVATE-SECRET" "aliases": []}]'
        good_reply = [{"name": "ALICE", "aliases": []}]
        client = Client([(bad_reply, "stop"), good_reply])
        with tempfile.TemporaryDirectory() as directory, \
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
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
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
            cast_tight, _, attempts_tight = cast_list.request_cast_list(
                tight_client, "fixture", "Alice spoke.", 1000, limits={"max_input_tokens": exact_limit})
        self.assertEqual(good_reply, cast_tight)
        self.assertEqual(2, attempts_tight)


class CastConflictAndOversizedParagraphTests(unittest.TestCase):
    """#3420: conflicts and oversized paragraphs must not end the whole cast build."""

    def test_duplicate_canonical_name_in_window_merges_without_failing(self):
        contribution = [{"name": "JANE BENNET", "aliases": ["JANE"]},
                        {"name": "JANE BENNET", "aliases": ["MISS BENNET"]}]
        merged, dropped, contested = cast_list.merge_cast_window([], contribution)
        self.assertEqual([{"name": "JANE BENNET", "aliases": ["JANE", "MISS BENNET"]}], merged)
        self.assertEqual([], dropped)
        self.assertEqual(frozenset(), contested)

    def test_duplicate_alias_ownership_drops_conflict_from_both_and_keeps_cast(self):
        # Cross-window duplicate alias ownership drops from BOTH established and new claimants.
        prev = [{"name": "BRADDOCKS", "aliases": ["HENRY"]}]
        merged, dropped, contested = cast_list.merge_cast_window(prev, [{"name": "COHN", "aliases": ["HENRY"]}])
        self.assertEqual([{"name": "BRADDOCKS", "aliases": []}, {"name": "COHN", "aliases": []}], merged)
        self.assertEqual(
            [("HENRY", "BRADDOCKS", "more than one character claims it"),
             ("HENRY", "COHN", "more than one character claims it")],
            dropped)
        self.assertEqual(frozenset({"henry"}), contested)
        # Same-window duplicate alias ownership drops from both claimants
        same_merged, same_dropped, same_contested = cast_list.merge_cast_window(
            [], [{"name": "BRADDOCKS", "aliases": ["HENRY"]}, {"name": "COHN", "aliases": ["HENRY"]}])
        self.assertEqual([{"name": "BRADDOCKS", "aliases": []}, {"name": "COHN", "aliases": []}], same_merged)
        self.assertEqual(2, len(same_dropped))
        self.assertEqual(frozenset({"henry"}), same_contested)

    def test_alias_colliding_with_canonical_name_drops_alias_in_both_directions(self):
        # Cross-window: alias collides with established canonical name
        prev = [{"name": "MADAME LEBRUN", "aliases": []}]
        merged, dropped, contested = cast_list.merge_cast_window(
            prev, [{"name": "MADAME PONTELLIER", "aliases": ["MADAME LEBRUN"]}])
        self.assertEqual(
            [{"name": "MADAME LEBRUN", "aliases": []}, {"name": "MADAME PONTELLIER", "aliases": []}],
            merged)
        self.assertEqual([("MADAME LEBRUN", "MADAME PONTELLIER", "it is another character's name")], dropped)
        self.assertEqual(frozenset(), contested)
        # Same-window: row 1 claims row 2's canonical name as an alias
        same_merged, same_dropped, same_contested = cast_list.merge_cast_window(
            [], [{"name": "MRS. JOHN DASHWOOD", "aliases": ["MRS. DASHWOOD"]},
                 {"name": "MRS. DASHWOOD", "aliases": []}])
        self.assertEqual(
            [{"name": "MRS. JOHN DASHWOOD", "aliases": []}, {"name": "MRS. DASHWOOD", "aliases": []}],
            same_merged)
        self.assertEqual([("MRS. DASHWOOD", "MRS. JOHN DASHWOOD", "it is another character's name")], same_dropped)
        self.assertEqual(frozenset(), same_contested)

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
        # Preferred split at sentence boundary over a later space inside the limit
        sent_pref_text = "First sentence ends here. Second sentence has several extra words before ending."
        sent_windows = list(cast_list.iter_source_windows(sent_pref_text, 45))
        self.assertEqual("First sentence ends here. ", sent_windows[0][2])
        self.assertEqual(sent_pref_text, "".join(part for _, _, part in sent_windows))
        # Whitespace fallback when no newline or sentence boundary fits
        ws_text = "alpha beta gamma delta epsilon"
        ws_windows = list(cast_list.iter_source_windows(ws_text, 15))
        self.assertEqual("alpha beta ", ws_windows[0][2])
        self.assertEqual(ws_text, "".join(part for _, _, part in ws_windows))
        # Hard split fallback preserves CRLF atomically
        crlf_text = "x" * 9 + "\r\n" + "y" * 9
        crlf_windows = list(cast_list.iter_source_windows(crlf_text, 10))
        self.assertEqual(crlf_text, "".join(part for _, _, part in crlf_windows))
        self.assertFalse(any(part.endswith("\r") for _, _, part in crlf_windows))
        # --source-chars help text reflects splitting instead of stale refusal advice.
        help_buf = io.StringIO()
        with contextlib.redirect_stdout(help_buf), self.assertRaises(SystemExit):
            cast_list.main(["--help"])
        self.assertNotIn("increase or supply blank-line breaks", help_buf.getvalue())
        self.assertIn("split into bounded chunks", help_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
