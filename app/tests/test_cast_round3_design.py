"""Frozen design tests and mutant-killing regressions for cast-list round 3 (#3446, #3419, #3420)."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cast_list
from speaker_identity import get_speaker_identity_key as K
from tests import test_incremental_cast as inc_fixtures
from tests.test_incremental_cast import Client


KAPPA_TEXT = "「行こう」と僕は言った。僕は笑った。「はい」と田中が言った。"

FROZEN_ATTESTATION_CASES = [
    (True, "THE DETECTIVE", '"Late," said the detective. The detective left.', "score2 N1 / main fixture"),
    (True, "THE OLD MAN", "The road was empty. the old man said nothing. Then the old man laughed.", "LitBank shape"),
    (True, "A GIRL", '"Wait!" cried a girl from the window.', "LitBank shape"),
    (True, "MY FATHER", '"No," my father said.', "LitBank shape"),
    (True, "A THIN.  ELDERLY GENTLEMAN", '"Sir," said a thin, elderly gentleman.', "LitBank label artifact"),
    (True, "THE SALOON-KEEPER", '"Out," said the saloon-keeper.', "LitBank hyphen"),
    (True, "MR WOODHOUSE", "Mr. Woodhouse sighed. Mr. Woodhouse spoke.", "honorific period"),
    (True, "MRS BROWN", "Mrs. Brown spoke. Mrs. Brown left.", "honorific period"),
    (True, "MRS. BROWN", "Mrs Brown spoke. Mrs Brown left.", "honorific period reverse"),
    (True, "O'BRIEN", "O\u2019Brien nodded.", "curly apostrophe"),
    (True, "JOSE", "José spoke. José laughed. José left.", "accent fold"),
    (True, "JOSÉ", "Jose spoke. Jose laughed.", "accent fold reverse"),
    (True, "JOSE LOPEZ", "José Lopez spoke.", "multi-word accent fold"),
    (True, "BRI-CHAN", "Bri-chan waved. Bri-chan smiled.", "honorific suffix"),
    (True, "I", "Then I said no, and I left.", "first-person alias"),
    (True, "ALICE", "Alice spoke.", "one capitalised mention"),
    (True, "僕", KAPPA_TEXT, "CJK 1-char with particle"),
    (True, "田中", KAPPA_TEXT, "CJK 2-char with particle"),
    (True, "タナカ", "「はい」とタナカが言った。", "katakana one occurrence"),
    (True, "张三", "张三说：“好。”", "Chinese one occurrence"),
    (True, "김 첨지", "김 첨지는 웃었다.", "Korean particle"),
    (True, "紳士", "紳士は言った。", "Japanese kanji"),
    (True, "АЛЕКСАНДРА", "Он видел Александру. Александра ушла.", "Russian inflection via Pass 2"),
    (True, "NURSE", '"Hush," said Nurse, and Nurse smiled.', "address form mid-sentence capital"),
    (False, "MRS. BROWNE", "Mrs. Brown spoke. Mrs. Brown left. Mrs. Brown sat.", "#3446 Test"),
    (False, "MRS. BRADDLOCKS", "Mrs. Braddocks spoke to Henry Braddocks.", "#3446 / score1 H2"),
    (False, "ANN", "Anne spoke. Anne left.", "near-miss prefix"),
    (False, "JOHN", "Johnson spoke. Johnson left.", "near-miss prefix"),
    (False, "OHN", "John spoke.", "near-miss suffix"),
    (False, "BROWN", "Brownlow spoke.", "near-miss prefix"),
    (False, "M. BROWN", "Mr. Brown spoke.", "near-miss honorific"),
    (False, "DETECTIVE BROWN", "Mr. Brown spoke. The detective left.", "non-consecutive words"),
    (False, "JOSÉ LOPEZ", "José Garcia spoke.", "different last names"),
    (False, "AL", "Pasta al dente, said Bob.", "lowercase single word"),
    (False, "HE", '"No," he said. He left.', "non-person word"),
    (False, "MAIN", "They walked down the main road.", "lowercase single word"),
    (False, "DANT", "Dantès spoke.", "accent fragment"),
    (False, "MERC", "Mercédès spoke.", "accent fragment"),
    (False, "HOWEVER", "However, it rained. However, he stayed.", "sentence-initial word"),
    (False, "THE STRANGER", "The detective spoke.", "absent description"),
    (False, "SPEAKERS", "Alice spoke. Bob spoke.", "absent category key"),
    (False, "WOMEN", "The women laughed. The women left.", "lowercase-only single word"),
    (False, "FAMILY", "Her family was poor.", "lowercase-only single word"),
    (False, "その他", "「はい」と田中が言った。", "Japanese key absent"),
    (False, "여학생", "여학생인 그녀는 웃었다. 여학생님이신 분.", "#3466 known Pass 2 gap"),
]

SYNTHETIC_TEXT = (
    "Alice spoke. Bob spoke. Carol spoke. Henry spoke. "
    "Mrs. Braddocks spoke. Dora spoke. Fred said hi. George said bye. "
)


def _rows_summary(rows):
    return sorted((row["name"], tuple(row["aliases"])) for row in rows)


class CastRound3AttestationTests(unittest.TestCase):
    """Rule A: single cast-label attestation function."""

    def test_frozen_attestation_table(self):
        for expected, label, text, origin in FROZEN_ATTESTATION_CASES:
            with self.subTest(label=label, origin=origin):
                self.assertEqual(expected, cast_list.get_cast_label_attestation(label, text))

    def test_quote_initial_single_word_capital_is_refused(self):
        # Kills A6: a capital right after an opening quote mark must not attest a single word.
        text = 'He paused. "Perhaps if we wait," he murmured. It was perhaps too late.'
        self.assertFalse(cast_list.get_cast_label_attestation("PERHAPS", text))

    def test_lowercase_only_single_word_is_refused_by_default(self):
        # Open question default: single word written only in lowercase is refused.
        self.assertFalse(cast_list.get_cast_label_attestation("NURSE", "The nurse waited. Then the nurse spoke."))
        # Determiner form attests as a multi-word phrase.
        self.assertTrue(cast_list.get_cast_label_attestation("THE NURSE", "The nurse waited."))

    def test_prior_keys_exempt_established_labels_in_later_window(self):
        # Kills A8: established labels stay exempt even when absent from the current window.
        kept, dropped, refused = cast_list.get_cast_attested_in_source(
            [{"name": "ALICE", "aliases": ["THE LADY"]}],
            "Bob spoke alone.",
            prior_keys={K("ALICE"), K("THE LADY")},
        )
        self.assertEqual([{"name": "ALICE", "aliases": ["THE LADY"]}], kept)
        self.assertEqual([], dropped)
        self.assertEqual([], refused)


class CastRound3PromotionAndContestedTests(unittest.TestCase):
    """Rules B and C: single-alias-only promotion and persistent contested aliases."""

    def test_frozen_promotion_cases(self):
        cases = [
            ("braddocks_issue_shape",
             [{"name": "MRS. BRADDLOCKS", "aliases": ["BRADDOCKS"]}, {"name": "BRADDOCKS", "aliases": ["HENRY"]}],
             [("BRADDOCKS", ("HENRY",))]),
            ("twins_group_two_members",
             [{"name": "THE TWINS", "aliases": ["FRED", "GEORGE"]}],
             []),
            ("category_unattested_key",
             [{"name": "SPEAKERS", "aliases": ["ALICE", "BOB"]}, {"name": "OTHERS", "aliases": ["CAROL"]}],
             [("CAROL", ())]),
            ("women_men",
             [{"name": "WOMEN", "aliases": ["ALICE", "CAROL"]}, {"name": "MEN", "aliases": ["BOB", "HENRY"]}],
             []),
            ("single_alias_misspelt_name",
             [{"name": "MRS. BRADDLOCKS", "aliases": ["MRS. BRADDOCKS"]}],
             [("MRS. BRADDOCKS", ())]),
            ("twins_one_member_in_text",
             [{"name": "THE TWINS", "aliases": ["FRED", "ZED"]}],
             [("FRED", ())]),
            ("single_alias_is_other_rows_alias_later",
             [{"name": "MRS. BRADDLOCKS", "aliases": ["HENRY"]}, {"name": "BOB", "aliases": ["HENRY"]}],
             [("BOB", ("HENRY",))]),
            ("single_alias_is_other_rows_alias_earlier",
             [{"name": "BOB", "aliases": ["HENRY"]}, {"name": "MRS. BRADDLOCKS", "aliases": ["HENRY"]}],
             [("BOB", ("HENRY",))]),
            ("promote_collides_existing",
             [{"name": "ALICIA", "aliases": ["BOB"]}, {"name": "BOB", "aliases": []}],
             [("BOB", ())]),
            ("attested_rows_kept",
             [{"name": "ALICE", "aliases": []}, {"name": "HENRY", "aliases": ["MRS. BRADDOCKS"]}],
             [("ALICE", ()), ("HENRY", ("MRS. BRADDOCKS",))]),
        ]
        for tag, cast, want in cases:
            with self.subTest(tag=tag):
                kept, _, _ = cast_list.get_cast_attested_in_source(cast, SYNTHETIC_TEXT)
                self.assertEqual(sorted(want), _rows_summary(kept))

    def test_refused_row_aliases_are_recorded_as_dropped(self):
        # Kills B5: dropped aliases of a refused row are recorded.
        kept, dropped, refused = cast_list.get_cast_attested_in_source(
            [{"name": "THE TWINS", "aliases": ["FRED", "GEORGE"]}], SYNTHETIC_TEXT)
        self.assertEqual([], kept)
        self.assertEqual([("THE TWINS", "not attested in source text")], refused)
        self.assertEqual(
            [("FRED", "THE TWINS", "its character's name is not attested"),
             ("GEORGE", "THE TWINS", "its character's name is not attested")],
            dropped)

    def test_prior_window_or_contested_alias_is_never_promoted(self):
        # Kills B4: neither prior_keys nor contested keys may be promoted.
        text = "Ally waved. Ally ran."
        kept_prior, _, _ = cast_list.get_cast_attested_in_source(
            [{"name": "ROBERTA", "aliases": ["ALLY"]}], text, prior_keys={K("ALICE"), K("ALLY")})
        self.assertEqual([], kept_prior)
        kept_contested, dropped_contested, _ = cast_list.get_cast_attested_in_source(
            [{"name": "ROBERTA", "aliases": ["ALLY"]}], text, contested={K("ALLY")})
        self.assertEqual([], kept_contested)
        self.assertEqual([("ALLY", "ROBERTA", "its character's name is not attested")], dropped_contested)

    def test_self_alias_does_not_stop_row(self):
        # Kills R20: a self-alias is skipped rather than stopping the rest of the row's aliases.
        kept, dropped, refused = cast_list.get_cast_attested_in_source(
            [{"name": "ALICE", "aliases": ["ALICE", "DORA"]}], SYNTHETIC_TEXT)
        self.assertEqual([{"name": "ALICE", "aliases": ["DORA"]}], kept)
        self.assertEqual([], dropped)
        self.assertEqual([], refused)

    def test_contested_aliases_persist_across_windows_without_mutating_input(self):
        # Kills C1, C2, C3, C4: P_regrant across 4 windows, immutability, own-row allowed, same-owner repeat.
        cast = []
        contested = set()
        log = []
        for win in ([{"name": "ALICE", "aliases": ["ALLY"]}],
                    [{"name": "BOB", "aliases": ["ALLY"]}],
                    [{"name": "BOB", "aliases": ["ALLY"]}],
                    [{"name": "ALICE", "aliases": ["ALLY"]}]):
            snapshot = set(contested)
            cast, dropped, next_contested = cast_list.merge_cast_window(cast, win, contested)
            self.assertEqual(snapshot, contested)  # C4: input never mutated
            contested = set(next_contested)
            log.append((_rows_summary(cast), sorted({(a, w) for a, _, w in dropped})))
        self.assertEqual([("ALICE", ()), ("BOB", ())], log[1][0])
        self.assertEqual([("ALICE", ()), ("BOB", ())], log[2][0])
        self.assertEqual([("ALLY", "contested in an earlier window")], log[2][1])
        self.assertEqual([("ALICE", ()), ("BOB", ())], log[3][0])
        self.assertEqual([("ALLY", "contested in an earlier window")], log[3][1])
        self.assertEqual([K("ALLY")], sorted(contested))
        # C3: contested label may be listed as its own character row.
        cast_own, _, _ = cast_list.merge_cast_window(cast, [{"name": "ALLY", "aliases": []}], contested)
        self.assertEqual([("ALICE", ()), ("ALLY", ()), ("BOB", ())], _rows_summary(cast_own))
        # Same-window contested is dropped from both and carried.
        c_same, _, k_same = cast_list.merge_cast_window(
            [], [{"name": "ALICE", "aliases": ["ALLY"]}, {"name": "BOB", "aliases": ["ALLY"]}])
        self.assertEqual([("ALICE", ()), ("BOB", ())], _rows_summary(c_same))
        self.assertEqual([K("ALLY")], sorted(k_same))
        # C2: same-owner repeat is not a contest.
        c_rep, d_rep, k_rep = cast_list.merge_cast_window(
            [{"name": "ALICE", "aliases": ["ALLY"]}], [{"name": "ALICE", "aliases": ["ALLY", "AL"]}])
        self.assertEqual([("ALICE", ("ALLY", "AL"))], _rows_summary(c_rep))
        self.assertEqual([], d_rep)
        self.assertEqual([], sorted(k_rep))

    def test_contested_alias_does_not_strip_other_aliases_of_either_claimant(self):
        # Kills R17 and R18.
        prev = [{"name": "ALICE", "aliases": ["ALLY", "THE PILOT"]}]
        contrib = [{"name": "BOB", "aliases": ["ALLY", "THE COOK"]}]
        merged, dropped, contested = cast_list.merge_cast_window(prev, contrib)
        self.assertEqual([("ALICE", ("THE PILOT",)), ("BOB", ("THE COOK",))], _rows_summary(merged))
        self.assertEqual([K("ALLY")], sorted(contested))
        self.assertEqual(
            [("ALLY", "ALICE", "more than one character claims it"),
             ("ALLY", "BOB", "more than one character claims it")],
            dropped)

    def test_three_window_contested_alias_end_to_end_incremental_and_provenance(self):
        # Real loop test: request_incremental_cast + main() provenance across 4 windows.
        text = "Alice and Ally.\n\nBob and Ally.\n\nBob and Ally.\n\nAlice and Ally.\n\n"
        replies = [
            [{"name": "ALICE", "aliases": ["ALLY"]}],
            [{"name": "BOB", "aliases": ["ALLY"]}],
            [{"name": "BOB", "aliases": ["ALLY"]}],
            [{"name": "ALICE", "aliases": ["ALLY"]}],
        ]
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(text, encoding="utf-8")
            with patch("generate_script.get_response_log_path",
                       return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, Client(replies), "--incremental", "--source-chars", "18")
            self.assertEqual(0, code)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual([{"name": "ALICE", "aliases": []}, {"name": "BOB", "aliases": []}], saved["cast"])
            self.assertEqual([{"key": K("ALLY"), "label": "ALLY"}], saved["provenance"]["contested_aliases"])
            reasons = [(row["alias"], row["name"], row["reason"]) for row in saved["provenance"]["dropped_aliases"]]
            self.assertIn(("ALLY", "BOB", "contested in an earlier window"), reasons)
            self.assertIn(("ALLY", "ALICE", "contested in an earlier window"), reasons)

    def test_incremental_passes_prior_keys_to_attestation(self):
        # Kills R9: an established alias/name absent from window 2 stays attested via prior_keys.
        text = "Alice, The Pilot.\n\nBob spoke.\n\n"
        replies = [
            [{"name": "ALICE", "aliases": ["THE PILOT"]}],
            [{"name": "ALICE", "aliases": ["THE PILOT"]}, {"name": "BOB", "aliases": []}],
        ]
        cast, _, dropped = cast_list.request_incremental_cast(Client(replies), "fixture", text, 20, 8000)
        self.assertEqual([{"name": "ALICE", "aliases": ["THE PILOT"]}, {"name": "BOB", "aliases": []}], cast)
        self.assertEqual([], dropped)


class CastRound3ReplyShapeTests(unittest.TestCase):
    """Rule D: mapping reply accepted only when every key is attested in the window."""

    def test_frozen_mapping_shape_table_through_request_cast_list(self):
        good_fallback = [{"name": "ALICE", "aliases": []}]
        refuse_cases = [
            ("speakers_others", {"SPEAKERS": ["ALICE", "BOB"], "OTHERS": ["CAROL"]}, SYNTHETIC_TEXT),
            ("main_minor", {"MAIN": ["ALICE", "BOB"], "MINOR": ["CAROL"]}, SYNTHETIC_TEXT),
            ("family_servants", {"FAMILY": ["ALICE", "BOB"], "SERVANTS": ["CAROL"]}, SYNTHETIC_TEXT),
            ("women_men", {"WOMEN": ["ALICE", "CAROL"], "MEN": ["BOB", "HENRY"]}, SYNTHETIC_TEXT),
            ("women_men_lowercase_in_text", {"WOMEN": ["ALICE"], "MEN": ["BOB"]},
             SYNTHETIC_TEXT + "The women laughed. The men left. Men are men."),
            ("spanish", {"PERSONAJES": ["ALICE", "BOB"], "OTROS": ["CAROL"]}, SYNTHETIC_TEXT),
            ("camelcase", {"MainCharacters": ["ALICE", "BOB"], "MinorCharacters": ["CAROL"]}, SYNTHETIC_TEXT),
            ("japanese_keys_in_english", {"登場人物": ["ALICE", "BOB"], "その他": ["CAROL"]}, SYNTHETIC_TEXT),
            ("one_real_one_category", {"ALICE": ["ALLY"], "OTHERS": ["BOB"]}, SYNTHETIC_TEXT),
        ]
        for tag, reply, text in refuse_cases:
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as directory:
                client = Client([(json.dumps(reply, ensure_ascii=False), "stop"), good_fallback])
                with patch("generate_script.get_response_log_path",
                           return_value=str(Path(directory) / "responses.log")):
                    cast, _, attempts = cast_list.request_cast_list(client, "fixture", text, 1000)
                self.assertEqual(good_fallback, cast)
                self.assertEqual(2, attempts)
                retry_prompt = client.requests[1]["messages"][0]["content"]
                self.assertIn("ambiguous cast wrapper", retry_prompt)
                # Kills D3: retry prompt must never echo mapping key text.
                for key in reply:
                    if key not in text:
                        self.assertNotIn(key, retry_prompt)

        accept_cases = [
            ("real_names", {"ALICE": ["THE LADY"], "BOB": []}, SYNTHETIC_TEXT,
             [{"name": "ALICE", "aliases": ["THE LADY"]}, {"name": "BOB", "aliases": []}]),
            ("description_key_in_text", {"THE DETECTIVE": ["INSPECTOR"], "ALICE": []},
             SYNTHETIC_TEXT + '"Late," said the detective.',
             [{"name": "THE DETECTIVE", "aliases": ["INSPECTOR"]}, {"name": "ALICE", "aliases": []}]),
            # Known gap pinned by test: uncased Japanese category keys present in Japanese text attest.
            ("japanese_keys_in_japanese_text_KNOWN_GAP",
             {"登場人物": ["田中"], "その他": ["僕"]},
             "その他の人々。「はい」と田中が言った。登場人物は少ない。",
             [{"name": "登場人物", "aliases": ["田中"]}, {"name": "その他", "aliases": ["僕"]}]),
        ]
        for tag, reply, text, expected in accept_cases:
            with self.subTest(tag=tag):
                client = Client([(json.dumps(reply, ensure_ascii=False), "stop")])
                cast, _, attempts = cast_list.request_cast_list(client, "fixture", text, 1000)
                self.assertEqual(expected, cast)
                self.assertEqual(1, attempts)

    def test_single_key_wrappers_still_unwrap_and_invalid_objects_raise_value_error(self):
        # Kills D4, R23, Cosmic Ray 113.
        for wrapper_key in ("speakers", "characters"):
            with self.subTest(wrapper_key=wrapper_key):
                raw = json.dumps({wrapper_key: [{"name": "ALICE", "aliases": []}]})
                self.assertEqual([{"name": "ALICE", "aliases": []}], cast_list.parse_cast_list(raw))
        with self.assertRaises(ValueError):
            cast_list.parse_cast_list('{"a": "b"}')
        with self.assertRaisesRegex(ValueError, "ambiguous cast wrapper"):
            cast_list.parse_cast_list('{"ALICE": ["A"], "alice": ["B"]}')

    def test_second_fenced_block_is_refused(self):
        # Kills R14.
        with self.assertRaises(ValueError):
            cast_list.parse_cast_list('```json\n[{"name": "ALICE"}]\n```\n```json\n[{"name": "BOB"}]\n```')

    def test_refused_names_and_unattested_row_aliases_never_print_to_stdout(self):
        # Kills R6, R19, Cosmic Ray 740 and 1024.
        source_text = "Alice spoke. Bob spoke. Fred said hi. George said bye."
        reply = [
            {"name": "ALICE", "aliases": ["GHOST"]},
            {"name": "SECRET-PAIR", "aliases": ["FRED", "GEORGE"]},
            {"name": "SECRET-SOLO", "aliases": []},
        ]
        for mode in ("--no-incremental", "--incremental"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                log_path = Path(directory) / "responses.log"
                source.write_text(source_text, encoding="utf-8")
                stdout = io.StringIO()
                with patch("generate_script.get_response_log_path", return_value=str(log_path)):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, Client([reply]), mode, output=stdout)
                self.assertEqual(0, code)
                printed = stdout.getvalue()
                self.assertNotIn("SECRET-PAIR", printed)
                self.assertNotIn("SECRET-SOLO", printed)
                self.assertNotIn("GHOST", printed)
                self.assertNotIn("FRED", printed)
                self.assertNotIn("GEORGE", printed)
                self.assertIn("Refused 2 unattested cast name(s).", printed)
                self.assertIn("Dropped 3 unattested cast alias(es).", printed)
                logged = log_path.read_text(encoding="utf-8")
                self.assertIn("unattested cast name", logged)
                self.assertIn("SECRET-SOLO", logged)
                self.assertIn("FRED (SECRET-PAIR)", logged)
                self.assertIn("GHOST", logged)


if __name__ == "__main__":
    unittest.main()
