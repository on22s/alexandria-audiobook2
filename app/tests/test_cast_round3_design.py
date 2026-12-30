"""Frozen design tests and mutant-killing regressions for cast-list round 3 (#3446, #3419, #3420)."""
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cast_list
import paul_cast_identity
import paul_cast_names
import paul_cast_parsing
import paul_cast_parts
import luke_group_labels
from tests.refactor_patch_helpers import patch_family
import speaker_identity
from speaker_identity import get_speaker_identity_key as K
from tests import test_incremental_cast as inc_fixtures
from tests.test_incremental_cast import Client
from tests.refactor_patch_helpers import patch_family
from tests.test_speaker_identity import KEPT_GROUP_LABELS, ONE_PERSON_LABELS, is_group_before_3576
import badigadi_artifacts
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family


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
    (True, "KAI-CHAN", "Kai-chan waved. Kai-chan smiled.", "honorific suffix"),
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
    (True, "여학생", "여학생인 그녀는 웃었다. 여학생님이신 분.", "#3466 Korean 인/님 copula and honorific"),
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

    def test_single_word_mid_sentence_capital_clause_multi_letter_label_and_linebreak_n3(self):
        # M1.1 + N3: exercise _is_single_word_attested_by_mid_sentence_capital with a multi-letter
        # label (NURSE) that Pass 2 refuses because lowercase "nurse" also appears.
        from pass_quality import NAME_ATTESTATION_UNATTESTED, get_name_attestation_verdict
        # Lowercase occurrence before the mid-sentence capital (kills 225 start+2 and 226 break).
        text_after_word = "The nurse came in. Later the nurse waited. Then said Nurse."
        self.assertEqual(NAME_ATTESTATION_UNATTESTED, get_name_attestation_verdict("NURSE", text_after_word, 1))
        self.assertTrue(cast_list.get_cast_label_attestation("NURSE", text_after_word))
        # Capital after comma and after semicolon (kills S1 / 228 ',;' drop).
        text_after_comma = "The nurse waited. Come here, Nurse."
        self.assertEqual(NAME_ATTESTATION_UNATTESTED, get_name_attestation_verdict("NURSE", text_after_comma, 1))
        self.assertTrue(cast_list.get_cast_label_attestation("NURSE", text_after_comma))
        text_after_semi = "The nurse waited. Stay here; Nurse nodded."
        self.assertEqual(NAME_ATTESTATION_UNATTESTED, get_name_attestation_verdict("NURSE", text_after_semi, 1))
        self.assertTrue(cast_list.get_cast_label_attestation("NURSE", text_after_semi))
        # N3: a capital directly after a line break (\n or \r\n) does not count.
        self.assertFalse(cast_list.get_cast_label_attestation("NURSE", '"Hush," said\nNurse. Later the nurse left.'))
        self.assertFalse(cast_list.get_cast_label_attestation("NURSE", '"Hush," said\r\nNurse. Later the nurse left.'))

    def test_multi_word_label_whose_first_word_is_last_token_returns_false(self):
        # M1.4: kills dropping pos + width <= len(tokens) at line 213.
        self.assertFalse(cast_list.get_cast_label_attestation("THE STRANGER", '"Wait," said the'))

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
    """Rules B and C: the names behind a refused label (#3974) and persistent contested aliases."""

    def test_frozen_promotion_cases(self):
        cases = [
            ("braddocks_issue_shape",
             [{"name": "MRS. BRADDLOCKS", "aliases": ["BRADDOCKS"]}, {"name": "BRADDOCKS", "aliases": ["HENRY"]}],
             [("BRADDOCKS", ("HENRY",))]),
            ("twins_group_two_members",
             [{"name": "THE TWINS", "aliases": ["FRED", "GEORGE"]}],
             [], ["FRED", "GEORGE"]),      # A group is several people: one row each, never one row for both.
            ("category_unattested_key",
             [{"name": "SPEAKERS", "aliases": ["ALICE", "BOB"]}, {"name": "OTHERS", "aliases": ["CAROL"]}],
             [("CAROL", ())], ["ALICE", "BOB", "CAROL"]),
            ("women_men",
             [{"name": "WOMEN", "aliases": ["ALICE", "CAROL"]}, {"name": "MEN", "aliases": ["BOB", "HENRY"]}],
             [], ["ALICE", "BOB", "CAROL", "HENRY"]),
            ("two_names_of_one_person",
             [{"name": "PORTER", "aliases": ["BRADDOCKS", "MRS. BRADDOCKS"]}],
             [], ["MRS. BRADDOCKS=BRADDOCKS"]),
            ("two_names_and_one_belongs_to_another_row",
             [{"name": "PORTER", "aliases": ["ALICE", "HENRY"]}, {"name": "BOB", "aliases": ["HENRY"]}],
             [("BOB", ("HENRY",))], ["ALICE", "BOB=HENRY"]),
            ("single_alias_misspelt_name",
             [{"name": "MRS. BRADDLOCKS", "aliases": ["MRS. BRADDOCKS"]}],
             [("MRS. BRADDOCKS", ())]),
            ("promotion_followed_by_more_rows",
             [{"name": "MRS. BRADDLOCKS", "aliases": ["MRS. BRADDOCKS"]}, {"name": "ALICE", "aliases": []}],
             [("ALICE", ()), ("MRS. BRADDOCKS", ())]),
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
        for tag, cast, want, *finished in cases:       # Two names or more behind a refused label wait for the end of the build (#3974).
            with self.subTest(tag=tag):
                kept, _, _ = cast_list.get_cast_attested_in_source(cast, SYNTHETIC_TEXT)
                self.assertEqual(sorted(want), _rows_summary(kept))
                rows = paul_cast_parts._finalize_whole_book_cast(cast, SYNTHETIC_TEXT)[0]
                self.assertEqual(*(finished or [["=".join((name, *aliases)) for name, aliases in sorted(want)]]),
                                 sorted("=".join((row["name"], *row["aliases"])) for row in rows))

    def test_refused_row_aliases_are_recorded_as_dropped(self):
        # Kills B5: dropped aliases of a refused row are recorded.
        kept, dropped, refused = cast_list.get_cast_attested_in_source(
            [{"name": "THE TWINS", "aliases": ["FRED", "GEORGE"]}, {"name": "FRED", "aliases": []}, {"name": "GEORGE", "aliases": []}],
            SYNTHETIC_TEXT)
        self.assertEqual([{"name": "FRED", "aliases": []}, {"name": "GEORGE", "aliases": []}], kept)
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

    def test_punctuation_only_alias_does_not_hide_later_attested_alias(self):
        kept, dropped, refused = cast_list.get_cast_attested_in_source(
            [{"name": "ALICE", "aliases": ["---", "DORA"]}], SYNTHETIC_TEXT)
        self.assertEqual([{"name": "ALICE", "aliases": ["DORA"]}], kept)
        self.assertEqual(([], []), (dropped, refused))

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

    def test_merge_cast_window_continue_branches_keep_later_aliases_and_claims(self):
        # M1.5: kills continue->break at claimant counting (673) and canonical-name collision (704).
        # 1. Self-alias before a contested alias must still count the contested alias for BOB.
        merged1, dropped1, contested1 = cast_list.merge_cast_window(
            [{"name": "ALICE", "aliases": ["ALLY"]}],
            [{"name": "BOB", "aliases": ["BOB", "ALLY"]}],
        )
        self.assertEqual([("ALICE", ()), ("BOB", ())], _rows_summary(merged1))
        self.assertEqual([K("ALLY")], sorted(contested1))
        self.assertEqual(2, len(dropped1))
        # 2. Another character's canonical name as an alias must not drop later valid aliases on BOB.
        merged2, dropped2, contested2 = cast_list.merge_cast_window(
            [{"name": "ALICE", "aliases": []}],
            [{"name": "BOB", "aliases": ["ALICE", "THE COOK"]}],
        )
        self.assertEqual([("ALICE", ()), ("BOB", ("THE COOK",))], _rows_summary(merged2))
        self.assertEqual([("ALICE", "BOB", "it is another character's name")], dropped2)
        self.assertEqual(frozenset(), contested2)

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
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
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
        reports = []
        cast, _, dropped = cast_list.request_incremental_cast(
            Client(replies), "fixture", text, 20, 8000, report=reports.append)
        self.assertEqual([{"name": "ALICE", "aliases": ["THE PILOT"]}, {"name": "BOB", "aliases": []}], cast)
        self.assertEqual([], dropped)
        # Kills line 808 not-insertion: no refusal message when zero names are refused.
        self.assertFalse(any("refused" in line for line in reports))

    def test_incremental_loop_passes_contested_reports_refusals_and_filters_provenance(self):
        # M1.6: kills S8 (contested passed to attestation), S11 (provenance takes only contest reasons),
        # and line 808 (incremental refused-name report).
        text = "Alice and Bob met Ally.\n\nNarrator and Alice watched Ally.\n\n"
        replies = [
            [{"name": "ALICE", "aliases": ["ALLY"]}, {"name": "BOB", "aliases": ["ALLY"]}],
            [{"name": "BOB", "aliases": ["NARRATOR", "ALICE"]}, {"name": "ROBERTA", "aliases": ["ALLY"]}],
        ]
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(text, encoding="utf-8")
            stdout = io.StringIO()
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, Client(replies), "--incremental", "--source-chars", "36", output=stdout)
            self.assertEqual(0, code)
            saved = json.loads(out.read_text(encoding="utf-8"))
            # S8: ROBERTA[ALLY] must NOT promote contested ALLY into a cast row.
            self.assertEqual([{"name": "ALICE", "aliases": []}, {"name": "BOB", "aliases": []}], saved["cast"])
            # S11: provenance contested_aliases must contain ONLY contested ALLY, not NARRATOR or ALICE.
            self.assertEqual([{"key": K("ALLY"), "label": "ALLY"}], saved["provenance"]["contested_aliases"])
            # Line 808: incremental report announces refused unattested name count. The end of the log names ROBERTA (#3974).
            printed = stdout.getvalue()
            self.assertIn("Cast window 2/2: refused 1 unattested cast name(s).", printed)
            self.assertIn("Left out ROBERTA: the text that the model read does not have this name.", printed)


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
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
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

    def test_refused_names_print_with_a_reason_but_unattested_row_aliases_never_do(self):
        # Kills R6, R19, Cosmic Ray 740 and 1024. The owner of the book sees which characters are missing (#3974).
        source_text = "Alice spoke. Bob spoke. Fred said hi. George said bye. Then the porter left."
        reply = [
            {"name": "ALICE", "aliases": ["GHOST"]},
            {"name": "SECRET-PAIR", "aliases": ["FRED", "GEORGE"]},
            {"name": "SECRET-SOLO", "aliases": []},
            {"name": "BOB", "aliases": ["FRED"]},
            {"name": "PORTER", "aliases": []},
        ]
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
                printed = stdout.getvalue()
                self.assertIn("Left out PORTER: the text that the model read has this word with a small letter, not as a name.\n"
                              "Left out SECRET-PAIR, SECRET-SOLO: the text that the model read does not have this name.\n", printed)
                self.assertNotIn("GHOST", printed)
                self.assertNotIn("FRED", printed)
                self.assertNotIn("GEORGE", printed)
                self.assertIn("Dropped 2 unattested cast alias(es).", printed)
                logged = log_path.read_text(encoding="utf-8")
                self.assertIn("unattested cast name", logged)
                self.assertIn("SECRET-SOLO", logged)
                self.assertIn("FRED (SECRET-PAIR)", logged)
                self.assertIn("GHOST", logged)

    def test_whole_book_refused_row_with_earlier_dropped_alias_stays_off_stdout(self):
        # M1.2: kills lines 1106 and 1110 (row[1] in refused_name_set / name not in refused_name_set).
        source_text = "Alice spoke. Alice smiled."
        reply = [{"name": "ALICE", "aliases": []}, {"name": "MR. SMITH", "aliases": ["NARRATOR"]}]
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(source_text, encoding="utf-8")
            stdout = io.StringIO()
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, Client([reply]), "--no-incremental", output=stdout)
            self.assertEqual(0, code)
            printed = stdout.getvalue()
            self.assertIn("Left out MR. SMITH: the text that the model read does not have this name.", printed)
            self.assertNotIn("NARRATOR", printed)
            self.assertNotIn("Dropped alias", printed)
            self.assertIn("Dropped 1 unattested cast alias(es).", printed)
        # Also verify a public dropped alias on a KEPT row is NOT miscounted as private (kills line 1145 True).
        reply_mixed = [
            {"name": "ALICE", "aliases": ["NARRATOR"]},
            {"name": "MR. SMITH", "aliases": ["UNKNOWN"]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(source_text, encoding="utf-8")
            stdout = io.StringIO()
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, Client([reply_mixed]), "--no-incremental", output=stdout)
            self.assertEqual(0, code)
            printed = stdout.getvalue()
            self.assertNotIn("from MR. SMITH", printed)
            self.assertIn("Dropped alias NARRATOR from ALICE:", printed)
            self.assertIn("Dropped 1 unattested cast alias(es).", printed)

    def test_mapping_keys_are_checked_against_window_text_not_prompt(self):
        # M1.6 (S7): PROMPT mentions "THE STRANGER" and "THE LANDLADY", which are absent from text.
        text = "Alice spoke. Bob spoke."
        bad_mapping = {"THE STRANGER": ["ALICE"], "THE LANDLADY": ["BOB"]}
        good_fallback = [{"name": "ALICE", "aliases": []}, {"name": "BOB", "aliases": []}]
        with tempfile.TemporaryDirectory() as directory:
            client = Client([(json.dumps(bad_mapping), "stop"), good_fallback])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                cast, _, attempts = cast_list.request_cast_list(client, "fixture", text, 1000)
            self.assertEqual(good_fallback, cast)
            self.assertEqual(2, attempts)

    def test_mapping_key_check_accepts_names_established_in_earlier_windows(self):
        # N2: in incremental mode, an established character key absent from window 2 is accepted.
        text = "Alice spoke to Bob.\n\nCarol spoke. Bob waved.\n\n"
        replies = [
            [{"name": "ALICE", "aliases": []}, {"name": "BOB", "aliases": []}],
            (json.dumps({"ALICE": [], "CAROL": []}), "stop"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(text, encoding="utf-8")
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, Client(replies), "--incremental", "--source-chars", "28")
            self.assertEqual(0, code)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(
                [("ALICE", ()), ("BOB", ()), ("CAROL", ())],
                _rows_summary(saved["cast"]))
            self.assertEqual(1, saved["provenance"]["windows"][1]["attempts"])

    def test_refused_row_never_promotes_pronoun_or_protected_or_group_alias_in_either_mode(self):
        # L1 + N-1 (O2): neither whole-book nor incremental mode may promote pronouns (modern English,
        # archaic English, JA, ZH, DE, FR, ES) or protected/group labels.
        cases = [
            ("pronoun_i_from_name", '"Come," I said. Then I left the house.',
             [{"name": "MR. SMITH", "aliases": ["I"]}]),
            ("pronoun_i_from_the_narrator", '"Come," I said. Then I left the house.',
             [{"name": "THE NARRATOR", "aliases": ["I"]}]),
            ("pronoun_en_they_kills_o2", '"Wait," said They. Later, They left.',
             [{"name": "JOHN DOE", "aliases": ["THEY"]}]),
            ("pronoun_en_you_kills_line73", '"Wait," said You. Later, You left.',
             [{"name": "JOHN DOE", "aliases": ["YOU"]}]),
            ("pronoun_en_him_kills_p1", '"Wait," said Him. Later, Him left.',
             [{"name": "JOHN DOE", "aliases": ["HIM"]}]),
            ("pronoun_en_her_kills_line84", '"Wait," said Her. Later, Her left.',
             [{"name": "JOHN DOE", "aliases": ["HER"]}]),
            ("pronoun_en_my_kills_p2", '"Wait," said My. Later, My left.',
             [{"name": "JOHN DOE", "aliases": ["MY"]}]),
            ("pronoun_en_myself", '"Wait," said Myself. Later, Myself left.',
             [{"name": "JOHN DOE", "aliases": ["MYSELF"]}]),
            ("pronoun_en_mine", '"Here," said Mine. Later, Mine left, and Mine slept.',
             [{"name": "JOHN DOE", "aliases": ["MINE"]}]),
            ("pronoun_archaic_thou", '"Come," said Thou, and Thou didst go.',
             [{"name": "JOHN DOE", "aliases": ["THOU"]}]),
            ("pronoun_archaic_ye_kills_p4", '"Come," said Ye, and Ye didst go.',
             [{"name": "JOHN DOE", "aliases": ["YE"]}]),
            ("pronoun_ja_boku", "「行こう」と僕は言った。僕は帰った。",
             [{"name": "田中", "aliases": ["僕"]}]),
            ("pronoun_ja_watakushi", "「参りましょう」とわたくしは言った。わたくしは帰った。",
             [{"name": "田中", "aliases": ["わたくし"]}]),
            ("pronoun_zh_wo", "我说：“走吧。”我走了。王先生不在。",
             [{"name": "李先生", "aliases": ["我"]}]),
            ("pronoun_zh_zan", "咱说：“走吧。”咱走了。",
             [{"name": "李先生", "aliases": ["咱"]}]),
            ("pronoun_zh_trad_women_kills_p5", "我們說：「走吧。」我們走了。",
             [{"name": "李先生", "aliases": ["我們"]}]),
            ("pronoun_zh_trad_tamen_it", "它們說：「走吧。」它們走了。",
             [{"name": "李先生", "aliases": ["它們"]}]),
            ("pronoun_de_ich", "„Komm“, sagte Ich. Dann ging Ich nach Hause, und Ich schlief.",
             [{"name": "DER ERZÄHLER", "aliases": ["ICH"]}]),
            ("pronoun_de_sie_kills_p3", "„Komm“, sagte Sie. Dann ging Sie nach Hause, und Sie schlief.",
             [{"name": "DER ERZÄHLER", "aliases": ["SIE"]}]),
            ("pronoun_de_er", "„Komm“, sagte Er. Dann ging Er, und Er schlief.",
             [{"name": "HERR X", "aliases": ["ER"]}]),
            ("pronoun_fr_moi", "« Viens », dit Moi. Puis Moi partit, et Moi sourit.",
             [{"name": "LE NARRATEUR", "aliases": ["MOI"]}]),
            ("pronoun_fr_il", "« Allons », dit Il. Puis Il partit, et Il dormit.",
             [{"name": "MONSIEUR X", "aliases": ["IL"]}]),
            ("pronoun_es_yo", "«Ven», dijo Yo. Luego Yo salí, y Yo sonreí.",
             [{"name": "EL NARRADOR", "aliases": ["YO"]}]),
            ("pronoun_es_el", "«Vamos», dijo Él. Luego Él se fue, y Él durmió.",
             [{"name": "DON PEDRO", "aliases": ["ÉL"]}]),
            ("pronoun_es_ella", "«Vamos», dijo Ella. Luego Ella se fue, y Ella durmió.",
             [{"name": "DOÑA ANA", "aliases": ["ELLA"]}]),
            ("group_the_crowd", '"Hurrah!" shouted the crowd. The crowd cheered.',
             [{"name": "JOHN DOE", "aliases": ["THE CROWD"]}]),
            ("protected_narrator", "Then Narrator spoke. Then Narrator smiled.",
             [{"name": "JOHN DOE", "aliases": ["NARRATOR"]}]),
            ("protected_unknown", "Then Unknown spoke, and Unknown left.",
             [{"name": "JOHN DOE", "aliases": ["UNKNOWN"]}]),
        ]
        for tag, source_text, reply in cases:
            results = {}
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(tag=tag, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(source_text, encoding="utf-8")
                    stdout = io.StringIO()
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(
                            self, source, out, Client([reply]), mode, output=stdout)
                    results[mode] = code
                    self.assertEqual(1, code, f"{tag} ({mode}) must refuse instead of promoting")
                    self.assertFalse(out.exists(), f"{tag} ({mode}) must not save a cast")
            self.assertEqual(results["--no-incremental"], results["--incremental"])

    def test_mapping_row_with_two_or_more_distinct_aliases_is_refused_in_both_modes(self):
        # M-1: any mapping row with >=2 distinct aliases (after removing alias==key and identity-folding)
        # is refused and retried in both whole-book and incremental modes, matching main's safety.
        refuse_cases = [
            ("english_the_family",
             "The family sat down. Alice spoke to Bob. The servants left. Carol spoke to Dora.",
             {"THE FAMILY": ["ALICE", "BOB"], "THE SERVANTS": ["CAROL", "DORA"]}),
            ("english_three_aliases",
             "The whole old family sat down. Alice spoke to Bob and Carol. The servants left. Dora smiled.",
             {"THE WHOLE OLD FAMILY": ["ALICE", "BOB", "CAROL"], "THE SERVANTS": ["DORA"]}),
            ("german_die_familie",
             "Die Familie saß am Tisch. Alice sprach mit Bob. Die Diener gingen. Carol sprach mit Dora.",
             {"DIE FAMILIE": ["ALICE", "BOB"], "DIE DIENER": ["CAROL", "DORA"]}),
            ("single_word_servants_guards",
             "Servants, Carol and Dora, came in. Then Guards, Tom and Jim, stood. Alice spoke.",
             {"SERVANTS": ["CAROL", "DORA"], "GUARDS": ["TOM", "JIM"]}),
            ("the_smiths_two_people",
             "The Smiths arrived late. John Smith sat down. Mary Smith smiled. Carol waved.",
             {"THE SMITHS": ["JOHN SMITH", "MARY SMITH"], "CAROL": []}),
            ("proper_name_lizzy_eliza_retries_as_on_main",
             "Elizabeth Bennet laughed. Lizzy, said Jane. Eliza, said Mr. Darcy. Fitzwilliam Darcy bowed.",
             {"ELIZABETH BENNET": ["LIZZY", "ELIZA"], "MR. DARCY": ["FITZWILLIAM DARCY"]}),
            ("jose_different_surnames_refused",
             "Los hermanos comieron. José Garcia habló. José López rió. Carmen salió.",
             {"LOS HERMANOS": ["JOSE GARCIA", "JOSÉ LÓPEZ"], "CARMEN": []}),
        ]
        for tag, text, bad_mapping in refuse_cases:
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(tag=tag, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    # Exhaust all 3 attempts with the multi-alias mapping -> refused (rc 1, no cast saved).
                    replies = [(json.dumps(bad_mapping, ensure_ascii=False), "stop")] * 3
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(
                            self, source, out, Client(replies), mode)
                    self.assertEqual(1, code, f"{tag} ({mode}) must refuse 2+ distinct aliases")
                    self.assertFalse(out.exists(), f"{tag} ({mode}) must not save merged cast")
            # Also verify retry note carries no key text on request_cast_list.
            with self.subTest(tag=tag, check="retry"), tempfile.TemporaryDirectory() as directory:
                fallback = [{"name": "ALICE", "aliases": []}]
                client = Client([(json.dumps(bad_mapping, ensure_ascii=False), "stop"), fallback])
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    cast, _, attempts = cast_list.request_cast_list(client, "fixture", text, 1000)
                self.assertEqual(fallback, cast)
                self.assertEqual(2, attempts)
                retry_prompt = client.requests[1]["messages"][0]["content"]
                self.assertIn("ambiguous cast wrapper", retry_prompt)
                for key in bad_mapping:
                    if key not in text:
                        self.assertNotIn(key, retry_prompt)

    def test_mapping_row_single_distinct_alias_after_folding_and_self_alias_stays_accepted(self):
        # M-1 + N-1 (O8): JOSE/JOSÉ under one key folds to 1 distinct alias (owner rule), and an
        # alias equal to the key is not counted as a distinct alias (kills O8 mutant).
        spanish_text = "Los hermanos comieron. José habló. Jose rió. Carmen salió."
        client_es = Client([(json.dumps({"LOS HERMANOS": ["JOSE", "JOSÉ"], "CARMEN": []},
                                        ensure_ascii=False), "stop")])
        cast_es, _, attempts_es = cast_list.request_cast_list(client_es, "fixture", spanish_text, 1000)
        self.assertEqual(1, attempts_es)
        self.assertEqual(
            [{"name": "LOS HERMANOS", "aliases": ["JOSE", "JOSÉ"]}, {"name": "CARMEN", "aliases": []}],
            cast_es)
        # Kills O8: alias equal to the key (exact and accent-folded) does not count toward >=2.
        self_alias_text = "Alice spoke to Bob. The lady smiled. José spoke to the pilot."
        for reply in (
            {"ALICE": ["ALICE", "THE LADY"], "BOB": []},
            {"JOSE": ["JOSÉ", "THE PILOT"], "BOB": []},
        ):
            with self.subTest(reply=reply):
                client_self = Client([(json.dumps(reply, ensure_ascii=False), "stop")])
                cast_self, _, attempts_self = cast_list.request_cast_list(
                    client_self, "fixture", self_alias_text, 1000)
                self.assertEqual(1, attempts_self)
                self.assertEqual(2, len(cast_self))

    def test_incremental_mapping_group_key_gaining_second_alias_is_refused(self):
        # M-1: in incremental mode, a key accepted in window 1 (with 1 alias or via list form)
        # that gains a second distinct alias in window 2 is refused, matching whole-book mode.
        w1 = "The family sat. Alice spoke. Carol waved. " * 4
        w2 = "The family left. Alice and Bob argued. Carol sat. " * 4
        full_text = f"{w1}\n\n{w2}"
        window_chars = str(max(len(w1), len(w2)) + 2)
        scenarios = [
            ("map_1_alias_then_map_2_aliases",
             (json.dumps({"THE FAMILY": ["ALICE"], "CAROL": []}), "stop"),
             (json.dumps({"THE FAMILY": ["ALICE", "BOB"], "CAROL": []}), "stop")),
            ("map_1_alias_then_map_new_2nd_alias_only",
             (json.dumps({"THE FAMILY": ["ALICE"], "CAROL": []}), "stop"),
             (json.dumps({"THE FAMILY": ["BOB"], "CAROL": []}), "stop")),
            ("list_0_aliases_then_map_2_aliases",
             [{"name": "THE FAMILY", "aliases": []}, {"name": "CAROL", "aliases": []}],
             (json.dumps({"THE FAMILY": ["ALICE", "BOB"], "CAROL": []}), "stop")),
        ]
        for tag, w1_reply, w2_bad in scenarios:
            with self.subTest(tag=tag, outcome="refused"), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(full_text, encoding="utf-8")
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, Client([w1_reply, w2_bad, w2_bad, w2_bad]),
                        "--incremental", "--source-chars", window_chars)
                self.assertEqual(1, code, f"{tag} must refuse window 2 (rc 1)")
                self.assertFalse(out.exists(), f"{tag} must not save merged cast to out")
            with self.subTest(tag=tag, outcome="retried"), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(full_text, encoding="utf-8")
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, Client([w1_reply, w2_bad, [{"name": "CAROL", "aliases": []}]]),
                        "--incremental", "--source-chars", window_chars)
                self.assertEqual(0, code)
                saved = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(2, saved["provenance"]["windows"][1]["attempts"])
                family_rows = [r for r in saved["cast"] if r["name"] == "THE FAMILY"]
                self.assertEqual(1, len(family_rows))
                self.assertNotIn("BOB", family_rows[0]["aliases"])
        # Whole-book mode also refuses the same two-alias mapping.
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(full_text, encoding="utf-8")
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out,
                    Client([(json.dumps({"THE FAMILY": ["ALICE", "BOB"], "CAROL": []}), "stop")] * 3),
                    "--no-incremental")
            self.assertEqual(1, code)
            self.assertFalse(out.exists())

    def test_extra_pronoun_keys_are_folded_and_disjoint_from_pass_quality(self):
        # L-1b: every extra pronoun key is stored in folded form and overlaps none of pass_quality's pronoun sets.
        import pass_quality
        from speaker_identity import get_speaker_identity_key
        extra = paul_cast_parsing._PROMOTION_REFUSED_EXTRA_PRONOUN_KEYS
        for key in extra:
            self.assertEqual(get_speaker_identity_key(key), key, f"unfolded pronoun key: {key!r}")
        for attr in ("_CONTINUATION_TAG_PRONOUNS", "_TAG_OBJECT_PRONOUNS", "_POSSESSIVE_PRONOUNS",
                     "_PERSONAL_PRONOUNS", "_SUBJECT_PRONOUNS",
                     "_AUTO_READER_PRONOUNS", "_GENDER_NOUN_PRONOUNS"):
            pq_set = getattr(pass_quality, attr)
            self.assertEqual(set(), set(extra) & set(pq_set), f"overlap with pass_quality.{attr}")

    def test_mapping_near_duplicate_keys_count_aliases_per_person_in_both_modes(self):
        # M-1b (row 5): near-duplicate mapping keys with one alias each share one identity key and must be refused.
        text = "The family sat. Alice spoke. Bob laughed. Carol waved."
        dup_cases = [
            ("dupkey_punct", {"THE FAMILY": ["ALICE"], "THE FAMILY.": ["BOB"], "CAROL": []}),
            ("dupkey_accent", {"THE FAMILY": ["ALICE"], "THE FAMÍLY": ["BOB"], "CAROL": []}),
            ("dupkey_space", {"THE FAMILY": ["ALICE"], "THE  FAMILY": ["BOB"], "CAROL": []}),
        ]
        for tag, bad_mapping in dup_cases:
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(tag=tag, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    replies = [(json.dumps(bad_mapping, ensure_ascii=False), "stop")] * 3
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(
                            self, source, out, Client(replies), mode)
                    self.assertEqual(1, code, f"{tag} ({mode}) must refuse near-duplicate keys")
                    self.assertFalse(out.exists())
        # Same alias repeated across near-duplicate keys is still 1 distinct alias -> accepted.
        same_alias_reply = {"THE FAMILY": ["ALICE"], "THE FAMILY.": ["ALICE"], "CAROL": []}
        client = Client([(json.dumps(same_alias_reply, ensure_ascii=False), "stop")])
        cast, _, attempts = cast_list.request_cast_list(client, "fixture", text, 1000)
        self.assertEqual(1, attempts)
        self.assertEqual(3, len(cast))

    def test_mapping_prior_alias_as_key_and_in_reply_alias_chain_refused_in_both_modes(self):
        # M-1b (rows 4, 4b, 4c): a mapping row keyed by a prior alias (list or mapping window 1) or an
        # in-reply alias chain merges two people and must be refused in both modes; repeating the same alias stays ok.
        w1 = "The family sat. Alice spoke. Carol waved. " * 4
        w2 = "The family left. Alice and Bob argued. Carol sat. " * 4
        full_text = f"{w1}\n\n{w2}"
        window_chars = str(max(len(w1), len(w2)) + 2)
        for tag, w1_reply in (
            ("row4_list_w1_then_alias_key_w2",
             [{"name": "THE FAMILY", "aliases": ["ALICE"]}, {"name": "CAROL", "aliases": []}]),
            ("row4b_map_w1_then_alias_key_w2",
             (json.dumps({"THE FAMILY": ["ALICE"], "CAROL": []}), "stop")),
        ):
            w2_bad = (json.dumps({"ALICE": ["BOB"], "CAROL": []}), "stop")
            with self.subTest(tag=tag, outcome="refused"), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(full_text, encoding="utf-8")
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, Client([w1_reply, w2_bad, w2_bad, w2_bad]),
                        "--incremental", "--source-chars", window_chars)
                self.assertEqual(1, code, f"{tag} must refuse window 2 (rc 1)")
                self.assertFalse(out.exists())
            with self.subTest(tag=tag, outcome="retried"), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(full_text, encoding="utf-8")
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, Client([w1_reply, w2_bad, [{"name": "CAROL", "aliases": []}]]),
                        "--incremental", "--source-chars", window_chars)
                self.assertEqual(0, code)
                saved = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(2, saved["provenance"]["windows"][1]["attempts"])
                family_rows = [r for r in saved["cast"] if r["name"] == "THE FAMILY"]
                self.assertEqual([{"name": "THE FAMILY", "aliases": ["ALICE"]}], family_rows)
        # Row 4c: whole-book mode also refuses the same chain in either key order.
        for tag, chain in (
            ("row4c_whole_forward", {"THE FAMILY": ["ALICE"], "ALICE": ["BOB"], "CAROL": []}),
            ("row4c_whole_reverse", {"ALICE": ["BOB"], "THE FAMILY": ["ALICE"], "CAROL": []}),
        ):
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(full_text, encoding="utf-8")
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, Client([(json.dumps(chain), "stop")] * 3), "--no-incremental")
                self.assertEqual(1, code, f"{tag} must refuse alias chain")
                self.assertFalse(out.exists())
        # Row 6: repeating the same alias in window 2 stays accepted on attempt 1.
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(full_text, encoding="utf-8")
            replies = [
                (json.dumps({"THE FAMILY": ["ALICE"], "CAROL": []}), "stop"),
                (json.dumps({"THE FAMILY": ["ALICE"], "CAROL": []}), "stop"),
            ]
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, Client(replies), "--incremental", "--source-chars", window_chars)
            self.assertEqual(0, code)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(1, saved["provenance"]["windows"][1]["attempts"])

    def test_mapping_incremental_edge_cases_and_q2_pinned(self):
        # N-1b + Q2: pin later-window 1-alias acceptance, new key with alias in window 2, empty-key alias,
        # prior alias sorting after row key, 3 combined aliases, repeated prior alias + new alias, and Q2.
        w1 = "The family sat. Alice, Ally, Al and Zara spoke. Carol waved. " * 3
        w2 = "The family left. Alice, Ally, Al, Bob, Robert and Dora talked. Carol sat. " * 3
        full_text = f"{w1}\n\n{w2}"
        window_chars = str(max(len(w1), len(w2)) + 2)
        # 1. Later-window mapping row with one alias accepted (kills >=1 / True) + new key with alias (kills ()->None).
        with self.subTest(case="later_window_one_alias_and_new_key"), tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(full_text, encoding="utf-8")
            replies = [
                [{"name": "ALICE", "aliases": []}, {"name": "CAROL", "aliases": []}],
                (json.dumps({"ALICE": ["ALLY"], "BOB": ["ROBERT"], "CAROL": []}), "stop"),
            ]
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, Client(replies), "--incremental", "--source-chars", window_chars)
            self.assertEqual(0, code)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(1, saved["provenance"]["windows"][1]["attempts"])
            self.assertIn(("ALICE", ("ALLY",)), _rows_summary(saved["cast"]))
            self.assertIn(("BOB", ("ROBERT",)), _rows_summary(saved["cast"]))
        # 2. Alias with empty identity key ("—") does not count toward >=2 (kills dropping alias_key check).
        with self.subTest(case="empty_identity_key_alias"):
            client = Client([(json.dumps({"ALICE": ["—", "ALLY"], "CAROL": []}, ensure_ascii=False), "stop")])
            cast, _, attempts = cast_list.request_cast_list(client, "fixture", w2, 1000)
            self.assertEqual(1, attempts)
            self.assertEqual(2, len(cast))
        # 3. Prior alias sorting after row key ("zara" > "alice", kills < / <=), 3 combined aliases (kills == 2),
        # and repeated prior alias + new alias (kills | -> ^).
        for tag, w1_reply, w2_bad in (
            ("prior_alias_sorts_after_key",
             (json.dumps({"ALICE": ["ZARA"], "CAROL": []}), "stop"),
             (json.dumps({"ALICE": ["BOB"], "CAROL": []}), "stop")),
            ("three_combined_aliases",
             (json.dumps({"THE FAMILY": ["ALICE"], "CAROL": []}), "stop"),
             (json.dumps({"THE FAMILY": ["BOB", "DORA"], "CAROL": []}), "stop")),
            ("repeated_prior_alias_plus_new",
             (json.dumps({"THE FAMILY": ["ALICE"], "CAROL": []}), "stop"),
             (json.dumps({"THE FAMILY": ["ALICE", "BOB"], "CAROL": []}), "stop")),
            ("empty_alias_row_first_before_two_aliases",
             [{"name": "CAROL", "aliases": []}],
             (json.dumps({"CAROL": [], "THE FAMILY": ["ALICE", "BOB"]}), "stop")),
            ("prior_key_starts_in_reply_alias_chain",
             [{"name": "THE FAMILY", "aliases": []}, {"name": "CAROL", "aliases": []}],
             (json.dumps({"THE FAMILY": ["ALICE"], "ALICE": ["BOB"], "CAROL": []}), "stop")),
        ):
            with self.subTest(case=tag), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(full_text, encoding="utf-8")
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, Client([w1_reply, w2_bad, w2_bad, w2_bad]),
                        "--incremental", "--source-chars", window_chars)
                self.assertEqual(1, code, f"{tag} must refuse window 2")
                self.assertFalse(out.exists())
        # 4. Q2 pinned: {"ALICE": []} and self-alias {"ALICE": ["ALICE"]} accepted when ALICE already has 2 aliases
        # from an earlier list reply (also kills dropping alias_key != name_key).
        for q2_tag, w2_q2 in (
            ("q2_empty_aliases_on_prior_two_alias_row", {"ALICE": [], "CAROL": []}),
            ("q2_self_alias_only_on_prior_two_alias_row", {"ALICE": ["ALICE"], "CAROL": []}),
        ):
            with self.subTest(case=q2_tag), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(full_text, encoding="utf-8")
                replies = [
                    [{"name": "ALICE", "aliases": ["ALLY", "AL"]}, {"name": "CAROL", "aliases": []}],
                    (json.dumps(w2_q2), "stop"),
                ]
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, Client(replies), "--incremental", "--source-chars", window_chars)
                self.assertEqual(0, code)
                saved = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(1, saved["provenance"]["windows"][1]["attempts"])
                self.assertIn(("ALICE", ("ALLY", "AL")), _rows_summary(saved["cast"]))

    def test_mapping_refusal_retry_notes_distinguish_unattested_keys_from_too_many_aliases(self):
        # N-2b: unattested-key and two-alias refusals emit distinct retry notes, neither leaking key text.
        text = "The family sat. Alice spoke. Bob laughed. Carol waved."
        fallback = [{"name": "ALICE", "aliases": []}]
        with tempfile.TemporaryDirectory() as directory:
            unattested_client = Client([
                (json.dumps({"SPEAKERS": ["ALICE"], "OTHERS": ["BOB"]}), "stop"),
                fallback,
            ])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                _, _, attempts = cast_list.request_cast_list(unattested_client, "fixture", text, 1000)
            self.assertEqual(2, attempts)
            unattested_prompt = unattested_client.requests[1]["messages"][0]["content"]
            self.assertIn("keys are not all names in the text", unattested_prompt)
            self.assertNotIn("two or more distinct aliases", unattested_prompt)
            self.assertNotIn("SPEAKERS", unattested_prompt)
            self.assertNotIn("OTHERS", unattested_prompt)

            aliases_client = Client([
                (json.dumps({"THE FAMILY": ["ALICE", "BOB"], "CAROL": []}), "stop"),
                fallback,
            ])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                _, _, attempts = cast_list.request_cast_list(aliases_client, "fixture", text, 1000)
            self.assertEqual(2, attempts)
            aliases_prompt = aliases_client.requests[1]["messages"][0]["content"]
            self.assertIn("two or more distinct aliases", aliases_prompt)
            self.assertNotIn("keys are not all names in the text", aliases_prompt)
            self.assertNotIn("THE FAMILY", aliases_prompt)
            self.assertNotIn("CAROL", aliases_prompt)

    def test_mixed_list_and_mapping_json_replies_are_refused_in_both_modes(self):
        # #3525 (L-1c): concatenated list/bare-object and mapping JSON in one reply must be refused.
        text = "The family sat. Alice spoke to Bob. Carol waved."
        mixed_cases = [
            ("list_then_mapping",
             '[{"name": "THE FAMILY", "aliases": ["ALICE"]}] {"THE FAMILY": ["BOB"], "CAROL": []}'),
            ("mapping_then_list",
             '{"THE FAMILY": ["BOB"], "CAROL": []} [{"name": "THE FAMILY", "aliases": ["ALICE"]}]'),
            ("bare_object_then_mapping",
             '{"name": "THE FAMILY", "aliases": ["ALICE"]} {"THE FAMILY": ["BOB"], "CAROL": []}'),
        ]
        for tag, raw_reply in mixed_cases:
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(tag=tag, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    replies = [(raw_reply, "stop")] * 3
                    client = Client(replies)
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(
                            self, source, out, client, mode)
                    self.assertEqual(1, code, f"{tag} in {mode} must be refused")
                    self.assertIn("mixed mapping and list", client.requests[1]["messages"][0]["content"])
                    self.assertFalse(out.exists())

    def test_cyclic_and_contested_mapping_replies_are_order_independent(self):
        # #3526 (N-1c): mutual 2-cycles never drop distinct aliases and contested cycles are order-independent.
        text = "The family met. Alice spoke to Bob. The lady smiled."
        cycle_cases = [
            ("cycle_family_first", '{"THE FAMILY": ["ALICE", "BOB"], "ALICE": ["THE FAMILY"]}'),
            ("cycle_alice_first", '{"ALICE": ["THE FAMILY"], "THE FAMILY": ["ALICE", "BOB"]}'),
        ]
        for tag, raw_reply in cycle_cases:
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(tag=tag, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    replies = [(raw_reply, "stop")] * 3
                    client = Client(replies)
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(
                            self, source, out, client, mode)
                    self.assertEqual(1, code, f"{tag} in {mode} must be refused")
                    self.assertIn("two or more distinct aliases", client.requests[1]["messages"][0]["content"])
                    self.assertFalse(out.exists())

        contested_a = '{"ALICE": ["THE LADY"], "BOB": ["THE LADY"], "THE LADY": ["ALICE"]}'
        contested_b = '{"BOB": ["THE LADY"], "ALICE": ["THE LADY"], "THE LADY": ["ALICE"]}'
        for mode in ("--no-incremental", "--incremental"):
            codes = []
            for raw_reply in (contested_a, contested_b):
                with tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    replies = [(raw_reply, "stop")] * 3
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        codes.append(inc_fixtures.IncrementalCastTests.run_main(
                            self, source, out, Client(replies), mode))
            self.assertEqual(codes[0], codes[1], f"contested cycle must be order-independent in {mode}")
            self.assertEqual(0, codes[0])

        # Contested non-cyclic alias ("THE LADY" claimed by both ALICE and BOB) must not redirect
        # into either claimant (kills changing `len(parents) != 1` to `not parents`).
        contested_non_cycle = '{"ALICE": ["THE LADY"], "BOB": ["THE LADY"], "THE LADY": ["CAROL"]}'
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(text + " Carol waved.", encoding="utf-8")
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, Client([(contested_non_cycle, "stop")]), "--no-incremental")
            self.assertEqual(0, code)

        # Benign 2-cycle (1 alias each) must be accepted (kills `if nxt in seen: return None`).
        benign_cycle = '{"ALICE": ["THE LADY"], "THE LADY": ["ALICE"]}'
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(text, encoding="utf-8")
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, Client([(benign_cycle, "stop")]), "--no-incremental")
            self.assertEqual(0, code)

        # Lollipop tail into a 2-cycle terminates and refuses (kills `seen.add(None)`).
        lollipop = '{"ALICE": ["BOB", "CAROL"], "BOB": ["ALICE"], "CAROL": ["THE LADY"]}'
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(text + " Carol waved.", encoding="utf-8")
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, Client([(lollipop, "stop")] * 3), "--no-incremental")
            self.assertEqual(1, code)

    def test_incremental_mapping_alias_key_echoing_canonical_name_is_accepted(self):
        # #3526 (N-2c / D04): kills removing `- {canonical_key}` from combined alias counting.
        w1 = "The family met. Alice spoke. Carol waved.\n\n"
        w2 = "Alice spoke to the family. Carol waved.\n"
        full_text = w1 + w2
        window_chars = str(len(w1))
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(full_text, encoding="utf-8")
            replies = [
                [{"name": "THE FAMILY", "aliases": ["ALICE"]}, {"name": "CAROL", "aliases": []}],
                (json.dumps({"ALICE": ["THE FAMILY"], "CAROL": []}), "stop"),
            ]
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, Client(replies), "--incremental", "--source-chars", window_chars)
            self.assertEqual(0, code)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(1, saved["provenance"]["windows"][1]["attempts"])
            self.assertIn(("THE FAMILY", ("ALICE",)), _rows_summary(saved["cast"]))

    def test_lone_surrogate_in_cast_reply_retries_and_recovers_or_refuses_in_both_modes(self):
        # #3351: lone UTF-16 surrogates in name or alias fail validation and trigger retry.
        self.assertIs(False, paul_cast_parsing._is_utf8_encodable("REED\ud800"))
        self.assertIs(True, paul_cast_parsing._is_utf8_encodable("REED"))
        text = "Reed spoke to Alice. Bob replied."
        bad_replies = [
            ("surrogate_in_name", '[{"name":"REED\\ud800","aliases":[]}]'),
            ("surrogate_in_alias", '[{"name":"REED","aliases":["ALICE\\ud800"]}]'),
        ]
        valid = [{"name": "REED", "aliases": []}, {"name": "ALICE", "aliases": []}]
        for tag, bad_raw in bad_replies:
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(tag=tag, mode=mode, outcome="recover"), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    client = Client([(bad_raw, "stop"), valid])
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                    self.assertEqual(0, code)
                    self.assertEqual(2, len(client.requests))
                    saved = json.loads(out.read_text(encoding="utf-8"))
                    self.assertEqual([("ALICE", ()), ("REED", ())], _rows_summary(saved["cast"]))

                with self.subTest(tag=tag, mode=mode, outcome="exhaust"), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    client = Client([(bad_raw, "stop")] * 3)
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                    self.assertEqual(1, code)
                    self.assertEqual(3, len(client.requests))
                    self.assertFalse(out.exists())

    def test_hyphenated_singulars_keep_both_aliases_in_merge_and_cli(self):
        # A title before a surname still wins, even after a count (base #3577 behavior).
        for label in ("BOB'S OTHER EX-MRS", "BOB’S MOST FAMOUS EX-MRS", "BOB'S TWO-FACED EX-MRS",
                      "THE TWENTY-TWO-YEAR-OLD EX-MRS", "THE ONLY TWO-FACED EX-MRS",
                      "THE NUMBER TWO EX-MRS", "BOB'S UNIT TWO EX-MRS", "THE 1 EX-MRS",
                      "THE EX-MRS", "THE EX-MRS.", "THE EX-MS", "BOB'S EX-MRS",
                      "THE WES-OF-THE-WEST", "THE MRS.-OF-THE-HOUSE", "THE WES--IN-RED",
                      "THE EX-MS-OF-ASH", "THE OTHER EX-MRS", "THE MOST FAMOUS EX-MRS",
                      "THE TWO-FACED EX-MRS", "THE TWO DR. SMITHS", "THE TWO MR. SMITHS",
                      "TWO MR. SMITHS", "THE TWO EX-MR.", "THE MRS. SMITHS"):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(label))
                rows = [{"name": label, "aliases": ["ALICE", "CLARA"]}]
                merged, dropped, _ = cast_list.merge_cast_window([], rows)
                self.assertEqual(rows, merged)
                self.assertEqual([], dropped)
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(f"Then {label} met Alice and Clara.", encoding="utf-8")
                client = Client([rows] * 3)
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, "--no-incremental")
                self.assertEqual(0, code)
                self.assertEqual(1, len(client.requests))
                self.assertEqual(merged, json.loads(out.read_bytes())["cast"])

    def test_counted_plurals_refuse_two_person_merge_in_merge_and_incremental_cli(self):
        first = "Dora waited at the old market beside the quiet lane and watched the clock.\n\n"
        previous = [{"name": "DORA", "aliases": []}]
        for label in ("THE TWO EX-MRS", "TWO EX-MRS", "THE THREE EX-MS", "ALL EX-MRS",
                      "BOTH EX-MRS.", "BOB'S TWO EX-MRS", "THE TWO WES-OF-YORK",
                      "TWO WES-OF-YORK", "THE TWO MRS.-OF-YORK", "THE ONLY TWO EX-MRS",
                      "BOB'S ONLY TWO EX-MRS", "HER TWO EX-MRS", "THE ONLY TWO WES--IN-RED",
                      "THE TWENTY-TWO EX-MRS", "TWENTY-TWO EX-MRS", "THE TWO, EX-MRS",
                      "(TWO) EX-MRS", "THE OTHER TWO EX-MS", "THE LAST SIX EX-MRS",
                      "HER 2 EX-MRS", "THE TWENTY EX-MS", "HER ONLY 12 EX-MS", "THE NINETY-NINE WES-OF-YORK", "THE EIGHTEEN EX-MRS",
                      "THE TWENTY-ONE EX-MRS", "THE ONLY TWO: EX-MRS", "BOB’S LAST SEVEN EX-MRS",
                      "THE ONLY TWO FORMER EX-MS", "THE FEW REMAINING EX-MRS"):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                self.assertTrue(paul_cast_parsing._is_cast_group_or_plural_label(label))
                rows = [{"name": label, "aliases": ["NADIA", "CLARA"]}]
                merged, dropped, _ = cast_list.merge_cast_window(previous, rows)
                self.assertEqual([*previous, {"name": label, "aliases": []}], merged)
                expected_reason = (
                    "narration, UNKNOWN and groups stay separate speakers"
                    if label == "BOTH EX-MRS." else "group label cannot merge multiple people"
                )
                self.assertEqual([("NADIA", label, expected_reason),
                                  ("CLARA", label, expected_reason)],
                                 dropped)
                second = f"Then {label} met Nadia and Clara."
                self.assertEqual(
                    paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON,
                    paul_cast_parts._get_group_rows_refusal_reason(rows, second, {"dora"}))
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(first + second, encoding="utf-8")
                client = Client([previous, rows, rows, rows])
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, client, "--incremental", "--source-chars", str(len(first)))
                self.assertEqual(1, code)
                self.assertEqual(4, len(client.requests))
                self.assertFalse(out.exists())

    def test_same_key_group_alias_survives_attestation_only_for_prior_allowed_variants(self):
        for name, alias, prior, expected in (
            ("THEMEN", "THE MEN", True, ["THE MEN"]),
            ("T. HEMEN", "THE MEN", True, ["THE MEN"]),
            ("THEMEN", "THE MEN", False, []),
            ("THE MEN", "THE MEN", True, []),
            ("THEMEN", "THE-MEN", True, ["THE-MEN"]),
            ("ALICE", "ALI CE", True, []),
            ("THECROWD", "THE CROWD", True, []),
        ):
            with self.subTest(name=name, alias=alias, prior=prior):
                self.assertEqual(K(name), K(alias))
                rows = [{"name": name, "aliases": [alias]}]
                kept, dropped, refused = cast_list.get_cast_attested_in_source(
                    rows, f"Then {name} spoke to {alias}.", prior_keys={K(name)} if prior else ())
                self.assertEqual([{"name": name, "aliases": expected}], kept)
                self.assertEqual(([], []), (dropped, refused))

    def test_group_spelling_is_evidence_but_a_self_alias_is_not_a_new_claim(self):
        # A self echo alone must not reopen an earlier cast with two aliases.
        person = ("alice", frozenset({"themen", "beth"}), frozenset({"ALICE", "THEMEN", "BETH"}))
        prior = dict.fromkeys(("alice", "themen", "beth"), person)
        name, alias = "THEMEN", "THE MEN"
        keys = {label: K(label).encode().decode() for label in (name, alias)}
        self.assertEqual(keys[name], keys[alias])
        self.assertIsNot(keys[name], keys[alias])
        with patch_family((paul_cast_parsing, paul_cast_names, paul_cast_identity, paul_cast_parts, cast_list),
                  "get_speaker_identity_key", side_effect=lambda text: keys.get(text, K(text))):
            self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
                [{"name": name, "aliases": [alias]}], "", set(prior), prior))

        # Fresh and prior-canonical rows keep THEMEN separate and keep CAROL under ALICE.
        cross_rows = [{"name": "ALICE", "aliases": [name, "CAROL"]}, {"name": name, "aliases": [alias]}]
        cross_text = "Alice called to Themen and Carol. The men spoke."
        self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(cross_rows, cross_text, set()))
        for label, first, previous, prior_persons in (
            ("fresh_window", "Dora waited at the old market beside the quiet lane.\n\n",
             [{"name": "DORA", "aliases": []}],
             {"dora": ("dora", frozenset(), frozenset({"DORA"}))}),
            ("prior_canonical", "Themen waited at the old market beside the quiet lane.\n\n",
             [{"name": "THEMEN", "aliases": []}],
             {"themen": ("themen", frozenset(), frozenset({"THEMEN"}))}),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as directory:
                self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
                    cross_rows, cross_text, set(prior_persons), prior_persons))
                direct = cast_list.merge_cast_window(previous, cross_rows)
                kept, _, _ = cast_list.get_cast_attested_in_source(
                    cross_rows, cross_text, prior_keys=prior_persons)
                self.assertEqual(direct, cast_list.merge_cast_window(previous, kept))
                expected_cast = [*previous, {"name": "ALICE", "aliases": ["CAROL"]}]
                if label == "fresh_window":
                    expected_cast.append({"name": "THEMEN", "aliases": []})
                self.assertEqual(expected_cast, direct[0])
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(first + cross_text, encoding="utf-8")
                client = Client([previous, cross_rows, cross_rows, cross_rows])
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, client, "--incremental", "--source-chars", str(len(first)))
                self.assertEqual(0, code)
                self.assertEqual(2, len(client.requests))
                self.assertEqual(direct[0], json.loads(out.read_bytes())["cast"])

        # An identical group self-echo on another row does not mark a prior alias key as group evidence.
        prior_alias = dict.fromkeys(
            ("alice", "themen"),
            ("alice", frozenset({"themen"}), frozenset({"ALICE", "THEMEN"})))
        same_name = "THE MEN"
        same_alias = same_name.encode().decode()
        self.assertEqual(same_name, same_alias)
        self.assertIsNot(same_name, same_alias)
        self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
            [{"name": "BOB", "aliases": ["THEMEN", "CAROL"]}, {"name": same_name, "aliases": [same_alias]}],
            "Bob met Themen and Carol. The men spoke.", set(prior_alias), prior_alias))

        # A protected group spelling cannot contribute evidence even on an established prior alias.
        protected_prior = dict.fromkeys(
            ("alice", "thecrowd"),
            ("alice", frozenset({"thecrowd"}), frozenset({"ALICE", "THECROWD"})))
        self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
            [{"name": "THECROWD", "aliases": ["THE CROWD", "CAROL"]}],
            "Carol spoke to Thecrowd and the crowd.", set(protected_prior), protected_prior))

        # A non-group respelling on an established prior alias cannot contribute group evidence.
        ordinary_prior = dict.fromkeys(
            ("alice", "aliana"),
            ("alice", frozenset({"aliana"}), frozenset({"ALICE", "ALIANA"})))
        self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
            [{"name": "ALIANA", "aliases": ["ALI ANA", "CAROL"]}],
            "Carol spoke to Aliana, also called Ali Ana.", set(ordinary_prior), ordinary_prior))

        # A non-self group alias must be attested before blocking a fresh row merge.
        fresh_group = [{"name": "ALICE", "aliases": ["THE MEN", "CAROL"]}]
        self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
            fresh_group, "Alice met Carol.", set()))
        self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON,
                         paul_cast_parts._get_group_rows_refusal_reason(
                             fresh_group, "Alice met Carol. The men spoke.", set()))

    def test_contested_and_protected_prior_spellings_save_the_direct_merge_without_retry(self):
        for label, spelling, protected in (
            ("THEMEN", "THE MEN", False), ("Thémen", "The-Men", False),
            ("T. HEMEN", "THE MEN", False), ("THEGUARDS", "THE GUARDS", False),
            ("THECROWD", "THE CROWD", True), ("ThéCrowd", "THE-CROWD", True),
            ("TheTwins", "THE TWINS", True),
        ):
            first = f"Alice, called {label}, waited at the market beside the quiet lane. " * 2 + "\n\n"
            second = f"Then Alice, Bob, {label} and Carol met. Later {spelling} spoke."
            previous = [{"name": "ALICE", "aliases": [label.upper()]}]
            person = ("alice", frozenset({K(label)}), frozenset({"ALICE", label.upper()}))
            prior = dict.fromkeys(("alice", K(label)), person)
            echo = {"name": label, "aliases": [spelling]}
            bob = {"name": "BOB", "aliases": [label, "CAROL"]}
            replies = [[bob, echo], [echo, bob]]
            if protected:
                for owner in (label, "ALICE"):
                    replies.extend([[{"name": owner, "aliases": aliases}]
                                    for aliases in ([spelling, "CAROL"], ["CAROL", spelling])])
            for reply in replies:
                with self.subTest(reply=reply), tempfile.TemporaryDirectory() as directory:
                    rows = cast_list.parse_cast_list(json.dumps(reply))
                    self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(rows, second, set(prior), prior))
                    direct = cast_list.merge_cast_window(previous, rows)
                    if len(rows) == 2:
                        self.assertEqual({K(label)}, direct[2])
                        self.assertEqual([{"name": "ALICE", "aliases": []},
                                          {"name": "BOB", "aliases": ["CAROL"]}], direct[0])
                    else:
                        self.assertEqual(set(), direct[2])
                        self.assertEqual([{"name": "ALICE", "aliases": [label.upper(), "CAROL"]}], direct[0])
                    kept, _, _ = cast_list.get_cast_attested_in_source(rows, second, prior_keys=prior)
                    # Attestation can strip a protected self-echo before it reaches drop reporting.
                    filtered = cast_list.merge_cast_window(previous, kept)
                    self.assertEqual((direct[0], direct[2]), (filtered[0], filtered[2]))
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(first + second, encoding="utf-8")
                    client = Client([previous, reply, reply, reply])
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(
                            self, source, out, client, "--incremental", "--source-chars", str(len(first)))
                    self.assertEqual(0, code)
                    self.assertEqual(2, len(client.requests))
                    self.assertEqual(direct[0], json.loads(out.read_bytes())["cast"])

    def test_protected_claim_contests_prior_alias_before_merge_discards_the_spelling(self):
        previous = [{"name": "ALICE", "aliases": ["THECROWD"]}]
        rows = [{"name": "BOB", "aliases": ["THE CROWD", "CAROL"]}]
        merged, dropped, conflicts = cast_list.merge_cast_window(previous, rows)
        self.assertEqual({"thecrowd"}, conflicts)
        self.assertEqual([{"name": "ALICE", "aliases": []}, {"name": "BOB", "aliases": ["CAROL"]}], merged)
        self.assertEqual(["THECROWD", "THE CROWD"], [alias for alias, _, _ in dropped])

    def test_contest_removes_prior_group_spelling_and_count_only_for_attested_claims(self):
        previous = [{"name": "ALICE", "aliases": ["THE MEN"]}]
        person = ("alice", frozenset({"themen"}), frozenset({"ALICE", "THE MEN"}))
        prior = dict.fromkeys(("alice", "themen"), person)
        for aliases in (["CAROL", "DAVE"], ["THE WOMEN"]):
            rows = [{"name": "ALICE", "aliases": aliases}, {"name": "BOB", "aliases": ["THEMEN"]}]
            text = "Alice met Carol, Dave and the women."
            with self.subTest(aliases=aliases):
                self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON,
                                 paul_cast_parts._get_group_rows_refusal_reason(rows, text, set(prior), prior))
                self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
                    rows, text + " Bob waited.", set(prior), prior))
                merged, _, conflicts = cast_list.merge_cast_window(previous, rows)
                self.assertEqual({"themen"}, conflicts)
                self.assertEqual([rows[0], {"name": "BOB", "aliases": []}], merged)

    def test_cast_counts_use_the_immediately_preceding_modifier_without_wrapping(self):
        for label, expected in (
            ("TWO UNIT EX-MRS", True),
            ("THE BLUE UNIT TWO EX-MRS", False),
            ("MARY-JONES", False),
            ("TWO MARY-JONES", True),
        ):
            with self.subTest(label=label):
                self.assertIs(expected, paul_cast_parsing._is_cast_group_or_plural_label(label))

    def test_claimants_exclude_empty_self_and_previously_contested_keys(self):
        owner_key = K("ALICE").encode().decode()
        self.assertIsNot(owner_key, K("ALICE"))
        rows = [("ALICE", owner_key, ["...", "ALÍCE", "BETH", "CAROL"])]
        self.assertEqual({"carol": {"ALICE", "BOB"}}, paul_cast_names._get_alias_claimants(
            {"carol": "BOB"}, rows, contested={"beth"}))

    def test_canonical_self_echo_does_not_contest_a_prior_accent_collision(self):
        # Earlier saved casts can have an alias and a canonical that differ by accent.
        previous = [{"name": "ALICE", "aliases": ["JOSÉ"]}, {"name": "JOSE", "aliases": []}]
        echo = [{"name": "JOSE", "aliases": ["JOSE"]}]
        self.assertEqual((previous, [], frozenset()), cast_list.merge_cast_window(previous, echo))

    def test_unrelated_contest_preserves_group_evidence_without_adding_an_alias(self):
        alice = ("alice", frozenset({"themen"}), frozenset({"ALICE", "THE MEN"}))
        zoe = ("zoe", frozenset({"beth"}), frozenset({"ZOE", "BETH"}))
        prior = {"alice": alice, "themen": alice, "zoe": zoe, "beth": zoe}
        claim = {"name": "BOB", "aliases": ["BETH"]}
        text = "Bob met Alice, Carol and the women."
        for row, expected in (
            ({"name": "ALICE", "aliases": ["CAROL"]}, paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON),
            ({"name": "THE WOMEN", "aliases": ["CAROL"]}, None),
        ):
            with self.subTest(row=row):
                self.assertEqual(expected, paul_cast_parts._get_group_rows_refusal_reason(
                    [claim, row], text, set(prior), prior))
        # The exclusion set is keyword-only, distinct from the prior roster.
        parsed = [("BOB", "bob", {"beth", "carol"})]
        self.assertEqual({"bob": (frozenset({"BOB"}), {"carol"})},
                         paul_cast_names._resolve_person_combined_aliases(parsed, prior, contested={"beth"}))
        with self.assertRaises(TypeError):
            paul_cast_names._resolve_person_combined_aliases(parsed, prior, {"beth"})

    def test_group_admission_skips_unusable_keys_and_checks_the_following_aliases(self):
        # The circled capital is attested but has no speaker identity key.
        text = "The men met Ⓐ, Carol and Dave."
        self.assertTrue(cast_list.get_cast_label_attestation("Ⓐ", text))
        self.assertEqual("", K("Ⓐ"))
        for aliases, expected in (
            (["Ⓐ", "CAROL"], None),
            (["Ⓐ", "CAROL", "DAVE"], paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON),
        ):
            with self.subTest(aliases=aliases):
                self.assertEqual(expected, paul_cast_parts._get_group_rows_refusal_reason(
                    [{"name": "THE MEN", "aliases": aliases}], text, set()))

    def test_lost_alias_alone_does_not_reopen_a_prior_person_with_two_aliases(self):
        alice = ("alicebob", frozenset({"carol", "dave"}), frozenset({"ALICEBOB", "CAROL", "DAVE"}))
        zoe = ("zoe", frozenset({"beth"}), frozenset({"ZOE", "BETH"}))
        prior = dict.fromkeys(("alicebob", "carol", "dave"), alice)
        prior.update(dict.fromkeys(("zoe", "beth"), zoe))
        rows = [{"name": "ALICE/BOB", "aliases": ["BETH"]}]
        self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(rows, "", set(prior), prior))
        # A real new claim after the contested alias still counts.
        rows[0]["aliases"].append("MARA")
        self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON,
                         paul_cast_parts._get_group_rows_refusal_reason(rows, "Then Mara spoke.", set(prior), prior))

    def test_prior_canonical_is_not_a_contestable_alias_regardless_of_key_identity(self):
        key = K("THE MEN")
        copy = key.encode().decode()
        self.assertEqual(key, copy)
        self.assertIsNot(key, copy)
        prior = {key: (copy, frozenset(), frozenset({"THE MEN"}))}
        rows = [{"name": "ALICE", "aliases": ["THE MEN", "CAROL"]}]
        self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
            rows, "Alice met Carol.", set(prior), prior))
        previous = [{"name": "THE MEN", "aliases": []}]
        self.assertEqual([*previous, {"name": "ALICE", "aliases": ["CAROL"]}],
                         cast_list.merge_cast_window(previous, rows)[0])

    def test_identical_echo_does_not_mark_another_owners_accent_variant_as_a_group(self):
        previous = [{"name": "ALICE", "aliases": ["THÉMEN"]}, {"name": "BOB", "aliases": ["THEMEN"]}]
        alice = ("alice", frozenset({"themen"}), frozenset({"ALICE", "THÉMEN"}))
        bob = ("bob", frozenset({"themen"}), frozenset({"BOB", "THEMEN"}))
        prior = {"alice": alice, "bob": bob, "themen": bob}
        name = "THE MEN"
        echo = name.encode().decode()
        self.assertEqual(name, echo)
        self.assertIsNot(name, echo)
        rows = [{"name": name, "aliases": [echo]}, {"name": "ALICE", "aliases": ["CAROL"]}]
        self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
            rows, "Then Carol spoke.", set(prior), prior))
        self.assertEqual(([{"name": "ALICE", "aliases": ["THÉMEN", "CAROL"]}, previous[1]], [], frozenset()),
                         cast_list.merge_cast_window(previous, rows))

    def test_prior_spaced_group_alias_blocks_second_person_in_merge_and_incremental_cli(self):
        for canonical, prior_label, group_alias in (
            ("ALICE", "THEMEN", "THE MEN"),
            ("ALICE", "T. HEMEN", "THE MEN"),
            ("ZOE", "THEMEN", "THE MEN"),
        ):
            first = f"{canonical}, called {prior_label}, waited at the window by the empty street.\n\n"
            second = f"{canonical}, called {prior_label} and {group_alias}, spoke with Carol."
            previous = [{"name": canonical, "aliases": [prior_label]}]
            rows = [{"name": prior_label, "aliases": [group_alias, "CAROL"]}]
            canon_key, label_key = K(canonical), K(prior_label)
            person = (canon_key, frozenset({label_key}), frozenset({canonical, prior_label}))
            prior = dict.fromkeys((canon_key, label_key), person)
            for text in (second, "Then Carol spoke."):
                self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON,
                                 paul_cast_parts._get_group_rows_refusal_reason(rows, text, set(prior), prior))
            direct = cast_list.merge_cast_window(previous, rows)
            self.assertEqual(previous, direct[0])
            self.assertEqual([("CAROL", canonical, "group label cannot merge multiple people")], direct[1])
            kept, _, _ = cast_list.get_cast_attested_in_source(rows, second, prior_keys=prior)
            self.assertEqual(direct, cast_list.merge_cast_window(previous, kept))

            for recover in (False, True):
                with self.subTest(canonical=canonical, prior_label=prior_label, recover=recover), \
                        tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(first + second, encoding="utf-8")
                    client = Client([previous, rows, previous] if recover else [previous, rows, rows, rows])
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(
                            self, source, out, client, "--incremental", "--source-chars", str(len(first)))
                    if recover:
                        self.assertEqual(0, code)
                        saved = json.loads(out.read_bytes())
                        self.assertEqual(2, saved["provenance"]["windows"][1]["attempts"])
                        self.assertEqual(direct[0], saved["cast"])
                    else:
                        self.assertEqual(1, code)
                        self.assertEqual(4, len(client.requests))
                        self.assertFalse(out.exists())

    def test_dash_suffix_uses_the_name_after_the_dash_and_ignores_trailing_hyphens(self):
        for label in ("THE EX-AIDE—WES", "THE CO-PILOT–WES", "THE WES‑IN‑BLUE", "THE WES‐OF‑YORK"):
            with self.subTest(label=label):
                self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(label))
                rows = [{"name": label, "aliases": ["NADIA", "CLARA"]}]
                self.assertEqual((rows, [], frozenset()), cast_list.merge_cast_window([], rows))
        self.assertTrue(paul_cast_parsing._is_cast_group_or_plural_label("THE TWO WES‑IN‑BLUE"))

    def test_mapping_contests_exclude_only_disputed_prior_spellings_and_keys(self):
        person = ("mary", frozenset({"amy", "zoe"}), frozenset({"MARY", "AMY", "ZOE"}))
        prior = dict.fromkeys(("amy", "mary", "zoe"), person)
        parsed = [("AMY", "amy", {"jane"})]
        # ZOE belongs to this roster. A dispute over BETH must not introduce a new alias.
        self.assertEqual({"mary": ({"AMY", "MARY"}, {"amy", "jane"})},
                         paul_cast_names._resolve_person_combined_aliases(
                             parsed, prior, contested={"zoe", "beth"}))
        self.assertEqual({"mary": ({"AMY", "MARY", "ZOE"}, {"amy", "zoe", "jane"})},
                         paul_cast_names._resolve_person_combined_aliases(parsed, prior))

    def test_admission_previews_one_owner_and_only_uncontested_promotions(self):
        # The alias keys sort on either side of the owner's key.
        mary = {"name": "MARY", "aliases": ["AMY", "ZOE"]}
        person = ("mary", frozenset({"amy", "zoe"}), frozenset({"MARY", "AMY", "ZOE"}))
        prior = dict.fromkeys(("amy", "mary", "zoe"), person)
        update = {"name": "MARY", "aliases": ["JANE"]}
        rows = [{"name": "GHOST", "aliases": ["MARTA"]}, update]
        promoted = {"name": "MARTA", "aliases": []}
        for contested, expected in (({"marta"}, [update]), (set(), [promoted, update])):
            with self.subTest(contested=contested), patch.object(
                    paul_cast_parts, "_resolve_cast_window", wraps=paul_cast_parts._resolve_cast_window) as preview:
                self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
                    rows, "Then Marta met Jane.", set(prior), prior, contested=contested))
                previous, contribution, carried = preview.call_args.args
                self.assertEqual([mary], [{**row, "aliases": sorted(row["aliases"])} for row in previous])
                self.assertEqual(expected, contribution)
                self.assertEqual(contested, carried)
            merged, dropped, conflicts, refused, disputed = paul_cast_parts._resolve_cast_window([mary], expected, contested)
            self.assertIsNone(refused)
            self.assertEqual(frozenset(), disputed)
            self.assertEqual((merged, dropped, conflicts), cast_list.merge_cast_window([mary], expected, contested))

    def test_contested_alias_becomes_canonical_and_retries_as_a_group(self):
        parts = ("Then Alice, known as Theguards, waited.", "Then Bob, known as Theguards, replied.",
                 "Then the Guards answered.", "Then Theguards turned to Clara and Eve.")
        first = [[{"name": name, "aliases": ["THEGUARDS"]}] for name in ("ALICE", "BOB")]
        group = [{"name": "THE GUARDS", "aliases": []}]
        bad = [{"name": "THEGUARDS", "aliases": ["CLARA", "EVE"]}]
        retry = [{"name": "THEGUARDS", "aliases": ["CLARA"]}]
        previous, contested = [], frozenset()
        for reply in (*first, group):
            previous, _, contested = cast_list.merge_cast_window(previous, reply, contested)
        self.assertEqual({"theguards"}, contested)
        self.assertEqual([("ALICE", ()), ("BOB", ()), ("THE GUARDS", ())], _rows_summary(previous))
        for labels in ("THE GUARDS", frozenset({"THE GUARDS"})):
            prior = {"theguards": ("theguards", frozenset(), labels)}
            self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, paul_cast_parts._get_group_rows_refusal_reason(
                bad, parts[-1], set(prior), prior, contested=contested))
            self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
                retry, parts[-1], set(prior), prior, contested=contested))
        self.assertEqual(previous, cast_list.merge_cast_window(previous, bad, contested)[0])
        expected = [*previous[:2], {"name": "THE GUARDS", "aliases": ["CLARA"]}]
        self.assertEqual((expected, [], contested), cast_list.merge_cast_window(previous, retry, contested))
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text("".join(part.ljust(60) + "\n\n" for part in parts), encoding="utf-8")
            client = Client([*first, group, bad, retry])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, "--incremental", "--source-chars", "62")
            self.assertEqual(0, code)
            self.assertEqual(5, len(client.requests))
            saved = json.loads(out.read_bytes())
            self.assertEqual(expected, saved["cast"])
            self.assertEqual([1, 1, 1, 2], [window["attempts"] for window in saved["provenance"]["windows"]])

    def test_canonical_ownership_precedes_group_aliases_in_both_cli_modes(self):
        alice = {"name": "ALICE", "aliases": ["BOB"]}
        # A broken merge must still fail the independent, whole-roster check.
        collision = [alice, {"name": "BOB", "aliases": []}]
        with patch.object(paul_cast_parts, "_resolve_cast_window",
                          return_value=(collision, [], frozenset(), None, frozenset())):
            with self.assertRaisesRegex(ValueError, "cast alias collides with canonical name"):
                cast_list.merge_cast_window([], [alice])
        for name, aliases in (("THE FAMILY", []), ("THE GUARDS", ["CLARA"])):
            group = {"name": name, "aliases": ["ALICE", *aliases]}
            text = f"Then {name} met Alice, Bob and Clara."
            for rows in ([group, alice], [alice, group]):
                expected = [alice if row == alice else {"name": name, "aliases": aliases} for row in rows]
                self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(rows, text, set()))
                self.assertEqual((expected, [("ALICE", name, "it is another character's name")], set()),
                                 cast_list.merge_cast_window([], rows))
                for mode in ("--incremental", "--no-incremental"):
                    with self.subTest(mode=mode, rows=rows), tempfile.TemporaryDirectory() as directory:
                        source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                        source.write_text(text, encoding="utf-8")
                        client = Client([rows] * 3)
                        code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                        self.assertEqual(0, code)
                        self.assertEqual(1, len(client.requests))
                        self.assertEqual(expected, json.loads(out.read_bytes())["cast"])
        prior = dict.fromkeys(("alice", "bob"), ("alice", frozenset({"bob"}), frozenset({"ALICE", "BOB"})))
        self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason([group], text, set(prior), prior))
        self.assertEqual([alice, {"name": name, "aliases": ["CLARA"]}],
                         cast_list.merge_cast_window([alice], [group])[0])
        # Two real aliases still require a retry after discarding a canonical claim.
        bad = [{"name": name, "aliases": ["ALICE", "CLARA", "EVE"]}]
        self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, paul_cast_parts._get_group_rows_refusal_reason(
            bad, text + " Then Eve spoke.", set(prior), prior))

    def test_grouped_digits_scales_and_dash_boundaries(self):
        self.assertEqual((123_456,), paul_cast_parsing._split_cardinal_token("123,456"))
        self.assertEqual([(2, 3, 3)], list(paul_cast_parsing._iter_unprefixed_cardinal_spans(["unit", "one", "three"])))
        for part, expected in ((5, 1500), ("twenty", 3000), ("one", 1100)):
            self.assertEqual(expected, paul_cast_parsing._eval_cardinal_atoms(("thousand", part, "hundred")))
        for separator in (",", "\u00a0", "\u202f", "\u2009", "\u066c", "\uff0c"):
            count = separator.join(("１", "٠٠٠", "001"))
            self.assertEqual((1_000_001,), paul_cast_parsing._split_cardinal_token(count))
            self.assertEqual([count, "ex-mrs"], paul_cast_parsing._GROUP_WORD_TOKEN_RE.findall(count + " ex-mrs"))
            for control in ("0" + separator + "001", "1" + separator + "0000", count + "-YEAR-OLD"):
                self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(f"THE {control} EX-MRS"), control)
        for scale, exponent in (("billion", 9), ("trillion", 12), ("quadrillion", 15), ("quintillion", 18),
                                ("sextillion", 21), ("septillion", 24), ("octillion", 27),
                                ("nonillion", 30), ("decillion", 33)):
            self.assertEqual((10**exponent, 2), paul_cast_parsing._consume_cardinal_span(["one", scale], 0))
        for label in ("THE AIDE—WES", "THE AIDE–WES", "THE AIDE‒WES", "THE AIDE―WES",
                      "THE AIDE — WES", "THE AIDE—WES OF YORK", "THE FIRST—AIDE—WES",
                      "THE 1\u2009001,002ND EX-MRS", "THE 1\u202f001\u202f002ND EX-MRS",
                      "THE 1\u2009001ST EX-MRS", "THE 1,001,002ND EX-MRS",
                      "THE 1\u2009001,0000 EX-MRS", "THE 2,0000 EX-MRS",
                      "THE NUMBER ONE BILLION EX-MRS", "THE TWENTY-FIRST EX-MRS", "THE EX-MRS III",
                      "THE ONE‑BILLION‑YEAR‑OLD EX-MRS", "THE 1\u202f000-YEAR-OLD EX-MRS"):
            rows = [{"name": label, "aliases": ["NADIA", "CLARA"]}]
            self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(label), label)
            self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(rows, f"Then {label} met Nadia and Clara.", set()))
            self.assertEqual((rows, [], set()), cast_list.merge_cast_window([], rows))
        for label in ("THE 1\u202f000 EX-MRS", "THE 1\u2009001 EX-MRS", "THE ١٬٠٠٠ EX-MRS", "THE 1\u00a0000 EX-MRS",
                      "THE 1\u2009001,002 EX-MRS", "THE 1\u202f001\u202f002 EX-MRS",
                      "THE １，０００ EX‑MRS", "THE １,０００ EX‑MRS", "THE ONE BILLION EX-MRS", "THE ONE TRILLION EX-MRS",
                      "THE FORTY‑TWO EX–MRS", "ONLY TWO EX–MRS", "THE ONE‑BILLION EX-MRS",
                      "THE TWO EX‒MRS", "THE TWO EX―MRS", "THE AIDE‑WES", "THE 1 ELDER TWO EX-MRS"):
            rows = [{"name": label, "aliases": ["NADIA", "CLARA"]}]
            self.assertTrue(paul_cast_parsing._is_cast_group_or_plural_label(label), label)
            self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, paul_cast_parts._get_group_rows_refusal_reason(
                rows, f"Then {label} met Nadia and Clara.", set()), label)
            self.assertEqual([{"name": label, "aliases": []}], cast_list.merge_cast_window([], rows)[0])

    def test_unspaced_dash_counts_preserve_compound_modifiers(self):
        for dash in ("-", "‐", "‑", "‒", "–", "—", "―", "⸺", "﹣", "－"):
            for count in ("TWO", "2", "BOTH", "TWENTY-TWO", "1,001"):
                for head in ("EX-MRS", "ACTING EX-MRS"):
                    label = f"THE {count}{dash}{head}"
                    self.assertTrue(paul_cast_parsing._is_cast_group_or_plural_label(label), label)
        for hyphen in ("-", "‐", "‑", "−"):
            for adjective in ("TWO-FACED", "TWENTY-FIRST", "TWENTY-FOURTH", "TWENTY-YEAR-OLD"):
                label = "THE " + adjective.replace("-", hyphen) + " EX-MRS"
                self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label(label), label)
        for dash in ("‒", "–", "—", "―", "⸺", "﹣", "－"):
            for word in ("RETIRED", "DIVORCED", "NORTH", "FASHIONED", "RED-HAIRED", "FORTY-YEAR-OLD"):
                label = f"THE TWO{dash}{word} EX-MRS"
                self.assertTrue(paul_cast_parsing._is_cast_group_or_plural_label(label), label)
        self.assertEqual(["the", "twenty", "two", "ex-mrs"], list(paul_cast_parsing._iter_group_tokens("THE TWENTY–TWO―EX-MRS")))
        self.assertEqual(["the", "twenty-two", "ex-mrs"], list(paul_cast_parsing._iter_group_tokens("THE TWENTY-TWO―EX-MRS")))
        self.assertEqual(["aide", "wes"], list(paul_cast_parsing._iter_group_tokens("AIDE‒WES")))
        self.assertEqual(["aide-wes"], list(paul_cast_parsing._iter_group_tokens("AIDE-WES")))
        self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label("THE AIDE⸺WES"))
        self.assertFalse(paul_cast_parsing._is_cast_group_or_plural_label("THE NUMBER TWO―EX-MRS"))

    def test_promotion_counts_distinct_refused_owners_and_reserves_attested_aliases(self):
        from three_pass_generate import load_cast
        clara = {"name": "CLARA", "aliases": []}
        unseen = {"name": "UNSEEN", "aliases": ["CLARA"]}
        guards = {"name": "THE GUARDS", "aliases": ["CLARA"]}
        text = "Then Clara and Nadia met the guards."
        for other, expected in (
            ("UNSEEN", [clara]), ("UNSÉEN", [clara]), ("ABSENT", []),
            ("THE GUARDS", [guards]),
        ):
            rows = [unseen, {"name": other, "aliases": ["CLARA"]}]
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(other=other, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    client = Client([rows])
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                    self.assertEqual((int(not expected), bool(expected)), (code, out.exists()))
                    if expected:
                        self.assertEqual(expected, json.loads(out.read_bytes())["cast"])
                        self.assertEqual({"CLARA": "THE GUARDS"} if expected == [guards] else {},
                                         load_cast(out)["alias_to_name"])
        for alias in ("CLARA", "NADIA"):
            rows = [guards, {"name": "THEGUARDS", "aliases": [alias]}]
            for order in (rows, rows[::-1]):
                expected = [guards] if alias == "CLARA" else [guards, {"name": "NADIA", "aliases": []}]
                self.assertEqual(_rows_summary(expected), _rows_summary(
                    cast_list.get_cast_attested_in_source(order, text)[0]))

    def test_retry_preview_rechecks_group_limit_after_alias_separation(self):
        first = [{"name": "THE GUARDS", "aliases": ["CLARA"]}]
        person = ("theguards", frozenset({"clara"}), frozenset({"THE GUARDS", "CLARA"}))
        prior = dict.fromkeys(("theguards", "clara"), person)
        reply = [{"name": "CLARA", "aliases": ["NADIA"]}]
        expected = [{"name": "THE GUARDS", "aliases": []}, *reply]
        preview = paul_cast_parts._preview_cast_window(
            reply, "Then Nadia spoke.", set(prior), prior, (), retry_disputes={"clara"})
        self.assertEqual((expected, [("CLARA", "THE GUARDS", "more than one character claims it")],
                          {"clara"}, None, frozenset()), preview)
        self.assertEqual(preview[:3], cast_list.merge_cast_window(first, reply, retry_disputes={"clara"}))
        self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON,
                         paul_cast_parts._get_group_rows_refusal_reason(reply, "Then Nadia spoke.", set(prior), prior))
        text = "Then the guards met Clara.\n\nThen Bob met Clara and Nadia."
        disputed = [{"name": "BOB", "aliases": ["CLARA"]}, *reply]
        client = Client([first, disputed, reply, reply])
        with tempfile.TemporaryDirectory() as directory, patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
            cast, windows, _ = cast_list.request_incremental_cast(
                client, "fixture", text, 29, 8000, report=lambda message: None)
        self.assertEqual(expected, cast)
        self.assertEqual([1, 2], [window["attempts"] for window in windows])

    def test_clarified_alias_becomes_canonical_in_preview_merge_and_generation(self):
        from three_pass_generate import load_cast
        first = [{"name": "ALICE", "aliases": ["CLARA", "DORA"]}]
        alice = {"name": "ALICE", "aliases": ["DORA"]}
        clara = {"name": "CLARA", "aliases": ["NADIA"]}
        guards = {"name": "THE GUARDS", "aliases": ["EVE"]}
        dispute = [dict(guards, aliases=["CLARA", "EVE"]), clara]
        expected = _rows_summary([alice, clara, guards])
        for reply in ([alice, clara, guards], [guards, clara, alice]):
            merged, dropped, conflicts = cast_list.merge_cast_window(first, reply)
            self.assertEqual(expected, _rows_summary(merged))
            self.assertEqual([("CLARA", "ALICE", "more than one character claims it")], dropped)
            self.assertEqual({"clara"}, conflicts)
        retained = cast_list.merge_cast_window(first, [*first, clara])[0]
        self.assertEqual([("ALICE", ("CLARA", "DORA", "NADIA"))], _rows_summary(retained))
        self.assertEqual([("ALICE", ("CLARA", "DORA", "NADIA"))],
                         _rows_summary(cast_list.merge_cast_window(first, [clara])[0]))
        parts = ("Then Alice met Clara and Dora.", "Then the guards called Eve while Clara met Nadia.")
        for reply, owner in (([alice, clara, guards], "CLARA"), ([guards, clara], "CLARA"),
                             ([dict(clara, name="CLÁRA"), guards], "CLÁRA")):
            with self.subTest(reply=reply), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text("".join(part.ljust(78) + "\n\n" for part in parts), encoding="utf-8")
                client = Client([first, dispute, reply, reply])
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, client, "--incremental", "--source-chars", "80")
                self.assertEqual((0, 3, True), (code, len(client.requests), out.exists()))
                self.assertIn("disputed", client.requests[2]["messages"][0]["content"])
                self.assertEqual({"DORA": "ALICE", "NADIA": owner,
                                  "EVE": "THE GUARDS"}, load_cast(out)["alias_to_name"])
                saved = json.loads(out.read_bytes())
                self.assertEqual([1, 2], [w["attempts"] for w in saved["provenance"]["windows"]])
                # CLARA has a row of her own, so she is not in dispute. The dropped aliases still say that Alice lost the name (#4579).
                self.assertNotIn("contested_aliases", saved["provenance"])
                self.assertIn({"alias": "CLARA", "name": "ALICE", "reason": "more than one character claims it"},
                              saved["provenance"]["dropped_aliases"])

    def test_grouped_ordinals_and_unicode_dashes_match_in_both_cli_modes(self):
        for label, is_plural in (
            ("THE 1\u2009001,002ND EX-MRS", False),
            ("THE 1\u202f001\u202f002ND EX-MRS", False),
            ("THE 1\u2009001ST EX-MRS", False),
            ("THE 1\u2009001,002 EX-MRS", True),
            ("THE 1\u202f001\u202f002 EX-MRS", True),
            ("THE AIDE\u2012WES", False),
            ("THE TWO―EX-MRS", True), ("THE 2―EX-MRS", True), ("THE TWO―ACTING EX-MRS", True),
            ("THE AIDE\u2015WES", False),
            ("THE TWO EX\u2012MRS", True),
            ("THE TWO EX\u2015MRS", True),
        ):
            rows = [{"name": label, "aliases": ["NADIA", "CLARA"]}]
            text = f"Then {label}, called Nadia and Clara, spoke."
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(label=label, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    client = Client([rows] * 3)
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                    if is_plural:
                        self.assertEqual(1, code)
                        self.assertEqual(3, len(client.requests))
                        self.assertFalse(out.exists())
                    else:
                        self.assertEqual(0, code)
                        self.assertEqual(1, len(client.requests))
                        self.assertEqual(rows, json.loads(out.read_bytes())["cast"])

    def test_whole_book_save_applies_attestation_before_ownership_resolution(self):
        text = "Then the Guards met Alice and Clara."
        cases = (
            (
                [{"name": "THE GUARDS", "aliases": ["ALICE", "CLARA"]},
                 {"name": "ALICE", "aliases": []},
                 {"name": "UNSEEN", "aliases": ["CLARA"]}],
                [{"name": "THE GUARDS", "aliases": ["CLARA"]}, {"name": "ALICE", "aliases": []}],
                [("CLARA", "UNSEEN", "its character's name is not attested"),
                 ("ALICE", "THE GUARDS", "it is another character's name")],
            ),
            (
                [{"name": "THE GUARDS", "aliases": ["CLARA"]},
                 {"name": "ALICE", "aliases": []},
                 {"name": "UNSEEN", "aliases": ["CLARA"]}],
                [{"name": "THE GUARDS", "aliases": ["CLARA"]}, {"name": "ALICE", "aliases": []}],
                [("CLARA", "UNSEEN", "its character's name is not attested")],
            ),
        )
        for rows, expected_cast, expected_dropped in cases:
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(rows=rows, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    client = Client([rows] * 3)
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                    self.assertEqual(0, code)
                    self.assertEqual(1, len(client.requests))
                    saved = json.loads(out.read_bytes())
                    self.assertEqual(expected_cast, saved["cast"])
                    self.assertEqual(
                        expected_dropped,
                        [(d["alias"], d["name"], d["reason"]) for d in saved["provenance"]["dropped_aliases"]])

        # Unattested spelling variant on another row must not contest an attested alias key.
        variant_text = "Then the Guards met Bob, Carol, and the lady."
        variant_rows = [
            {"name": "THE GUARDS", "aliases": ["THE LADY"]},
            {"name": "BOB", "aliases": ["THELADY"]},
            {"name": "CAROL", "aliases": ["THELADY"]},
        ]
        final_cast, dropped, private_unattested, refused_names = paul_cast_parts._finalize_whole_book_cast(
            variant_rows, variant_text)
        self.assertEqual(
            [{"name": "THE GUARDS", "aliases": ["THE LADY"]},
             {"name": "BOB", "aliases": []},
             {"name": "CAROL", "aliases": []}],
            final_cast)
        self.assertEqual(
            [("THELADY", "BOB", "not attested in source text"),
             ("THELADY", "CAROL", "not attested in source text")],
            dropped)
        self.assertEqual(dropped, private_unattested)
        self.assertEqual([], refused_names)

        # Duplicate canonical spellings sharing an unattested alias do not fabricate a contest.
        dup_text = "José spoke to Jose."
        dup_cast, dup_dropped, dup_private, _ = paul_cast_parts._finalize_whole_book_cast(
            [{"name": "JOSÉ", "aliases": ["GHOST"]}, {"name": "JOSE", "aliases": ["GHOST"]}], dup_text)
        self.assertEqual([{"name": "JOSÉ", "aliases": []}], dup_cast)
        self.assertEqual(
            [("GHOST", "JOSÉ", "not attested in source text"),
             ("GHOST", "JOSE", "not attested in source text")],
            dup_dropped)
        self.assertEqual(dup_dropped, dup_private)

        # Unattested rows and protected aliases must not fabricate a contest on an attested row's unattested alias.
        iso_text = "Then Alice met the pupils."
        iso_cast, iso_dropped, iso_private, iso_refused = paul_cast_parts._finalize_whole_book_cast(
            [
                {"name": "UNSEEN", "aliases": ["GHOST"]},
                {"name": "ALICE", "aliases": ["GHOST", "THECROWD"]},
                {"name": "THE PUPILS", "aliases": ["THE CROWD"]},
            ],
            iso_text,
        )
        self.assertEqual([{"name": "ALICE", "aliases": []}, {"name": "THE PUPILS", "aliases": []}], iso_cast)
        self.assertEqual([("UNSEEN", "not attested in source text")], iso_refused)
        self.assertEqual(
            [("GHOST", "UNSEEN", "its character's name is not attested"),
             ("GHOST", "ALICE", "not attested in source text"),
             ("THECROWD", "ALICE", "not attested in source text"),
             ("THE CROWD", "THE PUPILS", "narration, UNKNOWN and groups stay separate speakers")],
            iso_dropped)
        self.assertEqual(iso_dropped[:3], iso_private)

        # Whole-book CLI logs only private unattested aliases to responses.log, not public protected drops.
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            log_path = Path(directory) / "responses.log"
            source.write_text("Then Alice spoke.", encoding="utf-8")
            client = Client([[{"name": "ALICE", "aliases": ["NARRATOR", "GHOST"]}]])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(log_path)):
                code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, "--no-incremental")
            self.assertEqual(0, code)
            log_text = log_path.read_text(encoding="utf-8")
            self.assertIn("GHOST (ALICE): not attested in source text", log_text)
            self.assertNotIn("NARRATOR", log_text)

    def test_whole_book_unattested_multi_owner_claims_reclassify_only_attested_rows(self):
        text = "Then Alice, Bob, and Carol spoke."
        rows = [
            {"name": "UNSEEN", "aliases": ["NARRATOR", "MYSTERY"]},
            {"name": "ALICE", "aliases": ["MYSTERY"]},
            {"name": "BOB", "aliases": ["MYSTERY"]},
            {"name": "CAROL", "aliases": ["SOLO"]},
        ]
        final_cast, dropped, private_unattested, refused_names = paul_cast_parts._finalize_whole_book_cast(rows, text)
        self.assertEqual(
            [{"name": "ALICE", "aliases": []},
             {"name": "BOB", "aliases": []},
             {"name": "CAROL", "aliases": []}],
            final_cast)
        self.assertEqual([("UNSEEN", "not attested in source text")], refused_names)
        self.assertEqual(
            [("NARRATOR", "UNSEEN", "its character's name is not attested"),
             ("MYSTERY", "UNSEEN", "its character's name is not attested"),
             ("MYSTERY", "ALICE", "more than one character claims it"),
             ("MYSTERY", "BOB", "more than one character claims it"),
             ("SOLO", "CAROL", "not attested in source text")],
            dropped)
        self.assertEqual(
            [("NARRATOR", "UNSEEN", "its character's name is not attested"),
             ("MYSTERY", "UNSEEN", "its character's name is not attested"),
             ("SOLO", "CAROL", "not attested in source text")],
            private_unattested)

    def test_post_dispute_row_ownership_re_evaluates_and_requires_clarification(self):
        w1 = [{"name": "ALICE", "aliases": ["CLARA"]}]
        prior = dict.fromkeys(("alice", "clara"), ("alice", frozenset({"clara"}), frozenset({"ALICE", "CLARA"})))
        w1_text = "Then Alice met Clara."
        w2_text = "Then the Guards met Clara and Eve. Later Clara and Nadia spoke."
        w3_text = "Then Clara met Nadia and Alice."
        guards = {"name": "THE GUARDS", "aliases": ["CLARA", "EVE"]}
        clara = {"name": "CLARA", "aliases": ["NADIA"]}
        for w2 in ([guards, clara], [clara, guards]):
            with self.subTest(order=[r["name"] for r in w2]):
                self.assertEqual(
                    paul_cast_parsing._AMBIGUOUS_ROW_OWNER_REASON,
                    paul_cast_parts._get_group_rows_refusal_reason(w2, w2_text, set(prior), prior))
                merged, dropped, contested = cast_list.merge_cast_window(w1, w2)
                self.assertEqual(
                    [("ALICE", ()), ("CLARA", ("NADIA",)), ("THE GUARDS", ("EVE",))],
                    _rows_summary(merged))
                self.assertEqual(
                    [("CLARA", "ALICE", "more than one character claims it"),
                     ("CLARA", "THE GUARDS", "more than one character claims it")],
                    dropped)
                self.assertEqual(frozenset({"clara"}), contested)
                # Window 3 returning CLARA -> [NADIA] does not falsely contest NADIA.
                w3_merged, w3_dropped, w3_contested = cast_list.merge_cast_window(merged, [clara], contested)
                self.assertEqual(merged, w3_merged)
                self.assertEqual([], w3_dropped)
                self.assertEqual(frozenset({"clara"}), w3_contested)

        # CLI refuses ambiguous Window 2 until clarified, and never attaches NADIA to ALICE.
        width = 180
        blocks = [(part + " " + "Rain fell. " * width)[:width - 2] + "\n\n" for part in (w1_text, w2_text)]
        for clarified in (False, True):
            with self.subTest(clarified=clarified), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text("".join(blocks), encoding="utf-8")
                retry_reply = [{"name": "THE GUARDS", "aliases": ["CLARA", "EVE"]}]
                replies = [w1, [guards, clara], retry_reply] if clarified else [w1, [guards, clara], [guards, clara], [guards, clara]]
                client = Client(replies)
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, client, "--incremental", "--source-chars", str(width))
                if clarified:
                    self.assertEqual(0, code)
                    self.assertEqual(3, len(client.requests))
                    self.assertIn(
                        paul_cast_parsing._AMBIGUOUS_ROW_OWNER_REASON,
                        client.requests[2]["messages"][0]["content"])
                    saved = json.loads(out.read_bytes())
                    self.assertEqual(
                        [("ALICE", ()), ("THE GUARDS", ("EVE",))],
                        _rows_summary(saved["cast"]))
                else:
                    self.assertEqual(1, code)
                    self.assertEqual(4, len(client.requests))
                    self.assertFalse(out.exists())

        # Fixed-point convergence across a chained dispute (CLARA -> DORA -> NADIA).
        chain_prev = [{"name": "ALICE", "aliases": ["CLARA", "DORA"]}]
        chain_rows = [
            {"name": "BOB", "aliases": ["CLARA"]},
            {"name": "CLARA", "aliases": ["DORA"]},
            {"name": "DORA", "aliases": ["NADIA"]},
        ]
        chain_merged, _, chain_contested, chain_refusal, chain_disputed = paul_cast_parts._resolve_cast_window(
            chain_prev, chain_rows, frozenset())
        self.assertEqual(paul_cast_parsing._AMBIGUOUS_ROW_OWNER_REASON, chain_refusal)
        self.assertEqual(frozenset({"clara", "dora"}), chain_contested)
        self.assertEqual(frozenset({"clara", "dora"}), chain_disputed)
        self.assertEqual(
            [("ALICE", ()), ("BOB", ()), ("CLARA", ()), ("DORA", ("NADIA",))],
            _rows_summary(chain_merged))

        # Punctuation-only alias on a freshly disputed prior-alias row counts as no alias (no new row or refusal),
        # while still reporting the genuine competing claim on the prior alias.
        punct_merged, punct_dropped, punct_contested, punct_refusal, punct_disputed = paul_cast_parts._resolve_cast_window(
            w1, [{"name": "BOB", "aliases": ["CLARA"]}, {"name": "CLARA", "aliases": ["---"]}], frozenset())
        self.assertIsNone(punct_refusal)
        self.assertEqual(frozenset({"clara"}), punct_disputed)
        self.assertEqual([("ALICE", ()), ("BOB", ())], _rows_summary(punct_merged))
        self.assertEqual(frozenset({"clara"}), punct_contested)
        self.assertEqual(
            [("CLARA", "ALICE", "more than one character claims it"),
             ("CLARA", "BOB", "more than one character claims it")],
            punct_dropped)

        # A disputed group row with two aliases still reports the group refusal and drops both aliases.
        grp_prev = [{"name": "ALICE", "aliases": ["THEGUARDS"]}]
        grp_rows = [
            {"name": "BOB", "aliases": ["THEGUARDS", "CAROL"]},
            {"name": "THE GUARDS", "aliases": ["NADIA", "EVE"]},
        ]
        grp_merged, grp_dropped, grp_contested, grp_refusal, grp_disputed = paul_cast_parts._resolve_cast_window(
            grp_prev, grp_rows, frozenset())
        self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, grp_refusal)
        self.assertEqual(frozenset({"theguards"}), grp_contested)
        self.assertEqual(frozenset({"theguards"}), grp_disputed)
        self.assertEqual([("ALICE", ()), ("BOB", ("CAROL",)), ("THE GUARDS", ())], _rows_summary(grp_merged))
        self.assertIn(("NADIA", "THE GUARDS", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON), grp_dropped)
        self.assertIn(("EVE", "THE GUARDS", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON), grp_dropped)

    def test_typographic_hyphens_normalize_compound_adjectives_and_plural_heads(self):
        hyphens = ("-", "\u2010", "\u2011", "\u2212")
        for h in hyphens:
            for template in (
                f"THE TWO{h}FACED EX-MRS",
                f"THE TWENTY{h}YEAR{h}OLD EX-MRS",
                f"THE THREE{h}LEGGED EX-MRS",
                f"THE ONE{h}ARMED EX-MRS",
                f"THE 20{h}YEAR{h}OLD EX-MRS",
                f"THE 1,000{h}YEAR{h}OLD EX-MRS",
            ):
                with self.subTest(singular=template):
                    self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(template))
        for h in ("-", "\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
            for template in (
                f"THE TWO{h}HUNDRED EX-MRS",
                f"THE TWENTY{h}TWO EX-MRS",
                f"THE TWO EX{h}MRS",
                f"TWENTY-TWO EX{h}MRS",
            ):
                with self.subTest(plural=template):
                    self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(template))
        self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label("THE WES\u2014IN RED"))
        for plural_dash in (
            "THE TWO WES\u2014IN-RED",
            "THE TWO EX-MRS\u2014IN-RED",
            "THE TWO EX-MRS \u2014 IN RED",
            "THE TWENTY\u2009TWO EX-MRS",
        ):
            self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(plural_dash), plural_dash)

        for label in ("THE TWO\u2011FACED EX-MRS", "THE TWENTY\u2011YEAR\u2011OLD EX-MRS",
                      "THE THREE\u2011LEGGED EX-MRS"):
            with self.subTest(cli_singular=label), tempfile.TemporaryDirectory() as directory:
                rows = [{"name": label, "aliases": ["NADIA", "CLARA"]}]
                text = f"Then {label} met Nadia and Clara."
                self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(rows, text, set()))
                direct = cast_list.merge_cast_window([], rows)
                kept, _, _ = cast_list.get_cast_attested_in_source(rows, text)
                self.assertEqual(direct, cast_list.merge_cast_window([], kept))
                self.assertEqual(rows, direct[0])
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(text, encoding="utf-8")
                client = Client([rows] * 3)
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, "--incremental")
                self.assertEqual(0, code)
                self.assertEqual(1, len(client.requests))
                self.assertEqual(direct[0], json.loads(out.read_bytes())["cast"])

    def test_general_digit_and_word_cardinal_counts_and_boundaries(self):
        expected_words = {
            "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
            "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
            "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
            "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
            "dozen": 12, "hundred": 100, "thousand": 1000, "million": 1_000_000,
        }
        for word, want in expected_words.items():
            with self.subTest(word=word):
                self.assertEqual((want, 1), paul_cast_parsing._consume_cardinal_span([word], 0))

        for tokens, want in (
            (["0"], (0, 1)), (["1"], (1, 1)), (["01"], (1, 1)), (["02"], (2, 1)),
            (["\uff12"], (2, 1)), (["1,000"], (1000, 1)), (["10,000"], (10_000, 1)),
            (["12,345"], (12_345, 1)), (["1,000,000"], (1_000_000, 1)),
            (["twenty-two"], (22, 1)), (["two-hundred"], (200, 1)), (["2-hundred"], (200, 1)),
            (["one", "hundred"], (100, 2)), (["one", "hundred", "two"], (102, 3)),
            (["one", "hundred", "twenty", "two"], (122, 4)),
            (["one", "thousand", "two", "hundred"], (1200, 4)),
            (["two", "hundred", "thousand"], (200_000, 3)),
            (["two", "dozen"], (24, 2)), (["ninety", "nine", "hundred"], (9900, 3)),
            (["zero", "hundred"], (0, 2)), (["zero", "thousand"], (0, 2)),
            (["two", "three"], (2, 1)), (["one", "hundred", "zero"], (100, 2)),
            (["two-faced"], (None, 0)), (["two-three"], (None, 0)), (["1-2"], (None, 0)),
        ):
            with self.subTest(tokens=tokens):
                self.assertEqual(want, paul_cast_parsing._consume_cardinal_span(tokens, 0))

        for bad_atoms in (
            (1, 2), ("twenty", "thirty"), ("two", "three"), ("two", "twelve"),
            ("twenty", "zero"),
        ):
            with self.subTest(bad_atoms=bad_atoms):
                self.assertIsNone(paul_cast_parsing._eval_cardinal_atoms(bad_atoms))
        for bad_span, want in (
            (["hundred", "hundred"], (100, 1)),
            (["two", "dozen", "hundred"], (24, 2)),
            (["100", "hundred"], (100, 1)),
            (["one", "hundred", "zero"], (100, 2)),
        ):
            with self.subTest(bad_span=bad_span):
                self.assertEqual(want, paul_cast_parsing._consume_cardinal_span(bad_span, 0))

        for label in (
            "THE ONE HUNDRED EX-MRS", "THE TWO-HUNDRED EX-MRS", "THE TWO\u2011HUNDRED EX-MRS",
            "THE 1,000 EX-MRS", "THE 10,000 EX-MRS", "THE 12,345 EX-MRS", "THE 1,000,000 EX-MRS",
            "THE ONE THOUSAND EX-MRS", "THE THREE THOUSAND EX-MRS", "THE MILLION EX-MRS",
            "THE HUNDRED EX-MRS", "THE THOUSAND EX-MRS", "A DOZEN EX-MRS",
            "THE ONE HUNDRED AND TWO EX-MRS", "THE 02 EX-MRS", "THE \uff12 EX-MRS",
            "SIX MONTGOMERYS", "1,000 MONTGOMERYS", "ONE HUNDRED MONTGOMERYS",
            "ONE HUNDRED OF THE SOLDIERS", "1,000 OF THEM", "TWENTY-TWO OF US", "A DOZEN OF THEM",
            "OTHER KNIGHTS", "MOST KNIGHTS",
            "A HUNDRED MONTGOMERYS", "MY TWO CATS", "YOUR SIX MONTGOMERYS", "HIS TWO CATS",
            "HER SIX MONTGOMERYS", "ITS TWO CATS", "OUR SIX MONTGOMERYS", "THEIR TWO CATS",
            "ALL MONTGOMERYS", "BOTH MONTGOMERYS", "SOME MONTGOMERYS", "SEVERAL MONTGOMERYS",
            "MANY MONTGOMERYS", "FEW MONTGOMERYS", "THESE MONTGOMERYS", "THOSE MONTGOMERYS",
            "THE ALL EX-MRS", "THE BOTH EX-MRS", "THE SOME EX-MRS", "THE SEVERAL EX-MRS",
            "THE MANY EX-MRS", "THE FEW EX-MRS", "THE THESE EX-MRS", "THE THOSE EX-MRS",
        ):
            self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(label), label)

        for label in (
            "THE 0 EX-MRS", "THE 1 EX-MRS", "THE 01 EX-MRS", "THE ONE EX-MRS",
            "THE ZERO EX-MRS", "THE ZERO HUNDRED EX-MRS", "THE SINGLE EX-MRS",
            "AN EX-MRS", "A EX-MRS", "THE 1,0000 EX-MRS",
            "THE NUMBER ONE HUNDRED EX-MRS", "THE UNIT TWO HUNDRED EX-MRS",
            "THE NUMBER TWO OF US", "THE ONE OF US", "THE TWO NUMBERED OF US",
        ):
            self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(label), label)

        for label in ("THE ONE HUNDRED EX-MRS", "THE TWO-HUNDRED EX-MRS", "THE 1,000 EX-MRS",
                      "THE 10,000 EX-MRS", "THE ONE THOUSAND EX-MRS"):
            with self.subTest(cli_plural=label), tempfile.TemporaryDirectory() as directory:
                rows = [{"name": label, "aliases": ["NADIA", "CLARA"]}]
                text = f"Then {label} met Nadia and Clara."
                self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON,
                                 paul_cast_parts._get_group_rows_refusal_reason(rows, text, set()))
                direct = cast_list.merge_cast_window([], rows)
                self.assertEqual([{"name": label, "aliases": []}], direct[0])
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(text, encoding="utf-8")
                client = Client([rows, rows, rows])
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, "--incremental")
                self.assertEqual(1, code)
                self.assertEqual(3, len(client.requests))
                self.assertFalse(out.exists())

    def test_effective_claims_and_carried_contests_parity_across_all_three_shapes(self):
        newly, effective = paul_cast_names._get_effective_alias_claims(
            {"marta": "alice"}, [("bob", "bob", ["MARTA", "CLARA"]), ("carol", "carol", ["CLARA"])],
            contested={"oldkey"},
        )
        self.assertEqual(frozenset({"marta", "clara"}), newly)
        self.assertEqual(frozenset({"oldkey", "marta", "clara"}), effective)

        def run_three_window_cli(w1_reply, w2_reply, w3_reply, parts):
            width = 185
            blocks = [(part + " " + "Soft rain fell. " * width)[:width - 2] + "\n\n" for part in parts]
            with tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text("".join(blocks), encoding="utf-8")
                client = Client([w1_reply, w2_reply, w3_reply, w3_reply, w3_reply])
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, client, "--incremental", "--source-chars", str(width))
                saved = json.loads(out.read_bytes()) if out.exists() else None
                return code, len(client.requests), saved

        # Shape 1: previously contested key (MARTA) dropped by both admission and merge.
        s1_parts = [
            "Then Alice, known as Marta, waited.",
            "Then Bob spoke to Marta.",
            "Then the Guards told Marta, Clara and Eve to wait.",
        ]
        w1 = [{"name": "ALICE", "aliases": ["MARTA"]}]
        w2 = [{"name": "BOB", "aliases": ["MARTA"]}]
        w3_ok = [{"name": "THE GUARDS", "aliases": ["MARTA", "CLARA"]}]
        w3_bad = [{"name": "THE GUARDS", "aliases": ["MARTA", "CLARA", "EVE"]}]
        # The preview must resolve the contest before the final duplicate-owner check.
        preview, _, conflicts, retry, disputed = paul_cast_parts._resolve_cast_window(w1, w2, frozenset())
        self.assertEqual([("ALICE", ()), ("BOB", ())], _rows_summary(preview))
        self.assertEqual({"marta"}, conflicts)
        self.assertFalse(retry)
        self.assertEqual(frozenset({"marta"}), disputed)
        after_w2, _, contested_w2 = cast_list.merge_cast_window(w1, w2)
        self.assertEqual(frozenset({"marta"}), contested_w2)
        prior_w2 = {
            "alice": ("alice", frozenset(), frozenset({"ALICE"})),
            "bob": ("bob", frozenset(), frozenset({"BOB"})),
        }
        self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
            w3_ok, s1_parts[2], set(prior_w2), prior_w2, contested=contested_w2))
        self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, paul_cast_parts._get_group_rows_refusal_reason(
            w3_bad, s1_parts[2], set(prior_w2), prior_w2, contested=contested_w2))
        direct_s1 = cast_list.merge_cast_window(after_w2, w3_ok, contested_w2)
        kept_s1, _, _ = cast_list.get_cast_attested_in_source(
            w3_ok, s1_parts[2], prior_keys=prior_w2, contested=contested_w2)
        self.assertEqual(direct_s1, cast_list.merge_cast_window(after_w2, kept_s1, contested_w2))
        code, reqs, saved = run_three_window_cli(w1, w2, w3_ok, s1_parts)
        self.assertEqual((0, 3), (code, reqs))
        self.assertEqual(direct_s1[0], saved["cast"])
        self.assertEqual([{"name": "ALICE", "aliases": []}, {"name": "BOB", "aliases": []},
                          {"name": "THE GUARDS", "aliases": ["CLARA"]}], saved["cast"])
        code_bad, reqs_bad, saved_bad = run_three_window_cli(w1, w2, w3_bad, s1_parts)
        self.assertEqual((1, 5, None), (code_bad, reqs_bad, saved_bad))

        # Shape 2: previously contested group spelling (THE MEN) cannot poison an ordinary label.
        s2_parts = [
            "Then Alice spoke for the Men.",
            "Then Bob spoke for the Men.",
            "Then Carol told the Men, Dora and Eve to wait.",
        ]
        for w3_carol, expected_aliases in (
            ([{"name": "CAROL", "aliases": ["THE MEN", "DORA"]}], ["DORA"]),
            ([{"name": "CAROL", "aliases": ["THE MEN", "DORA", "EVE"]}], ["DORA", "EVE"]),
        ):
            with self.subTest(shape2_aliases=expected_aliases):
                m1 = [{"name": "ALICE", "aliases": ["THE MEN"]}]
                m2 = [{"name": "BOB", "aliases": ["THE MEN"]}]
                after_m2, _, contested_m2 = cast_list.merge_cast_window(m1, m2)
                self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
                    w3_carol, s2_parts[2], set(prior_w2), prior_w2, contested=contested_m2))
                direct_s2 = cast_list.merge_cast_window(after_m2, w3_carol, contested_m2)
                kept_s2, _, _ = cast_list.get_cast_attested_in_source(
                    w3_carol, s2_parts[2], prior_keys=prior_w2, contested=contested_m2)
                self.assertEqual(direct_s2, cast_list.merge_cast_window(after_m2, kept_s2, contested_m2))
                code2, reqs2, saved2 = run_three_window_cli(m1, m2, w3_carol, s2_parts)
                self.assertEqual((0, 3), (code2, reqs2))
                self.assertEqual(direct_s2[0], saved2["cast"])
                self.assertEqual(expected_aliases, saved2["cast"][-1]["aliases"])

        # Shape 3: fresh same-window contest drops contested key before group admission in both modes.
        s3_text = "Then the Guards told Marta, Clara and Eve to wait. Bob and Carol replied. The Men listened."
        fresh_ok = [{"name": "THE GUARDS", "aliases": ["MARTA", "CLARA"]}, {"name": "BOB", "aliases": ["MARTA"]}]
        fresh_ord = [{"name": "CAROL", "aliases": ["THE MEN", "DORA", "EVE"]}, {"name": "BOB", "aliases": ["THE MEN"]}]
        fresh_bad = [{"name": "THE GUARDS", "aliases": ["MARTA", "CLARA", "EVE"]}, {"name": "BOB", "aliases": ["MARTA"]}]
        for order_tag, rows in (("forward", fresh_ok), ("reverse", fresh_ok[::-1])):
            with self.subTest(fresh_group=order_tag):
                self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(rows, s3_text, set()))
                direct_f = cast_list.merge_cast_window([], rows)
                kept_f, _, _ = cast_list.get_cast_attested_in_source(rows, s3_text)
                self.assertEqual(direct_f, cast_list.merge_cast_window([], kept_f))
                for mode in ("--incremental", "--no-incremental"):
                    with tempfile.TemporaryDirectory() as directory:
                        source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                        source.write_text(s3_text, encoding="utf-8")
                        client = Client([rows] * 3)
                        with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                            code_f = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                        self.assertEqual(0, code_f)
                        self.assertEqual(1, len(client.requests))
                        self.assertEqual(direct_f[0], json.loads(out.read_bytes())["cast"])

        self.assertIsNone(paul_cast_parts._get_group_rows_refusal_reason(
            fresh_ord, s3_text + " Dora waited.", set()))
        self.assertEqual(
            [("BOB", ()), ("CAROL", ("DORA", "EVE"))],
            _rows_summary(cast_list.merge_cast_window([], fresh_ord)[0]),
        )
        self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON,
                         paul_cast_parts._get_group_rows_refusal_reason(fresh_bad, s3_text, set()))

        # Unattested alias spelling on another row must not create a phantom fresh contest.
        unattested_contest = [
            {"name": "THE GUARDS", "aliases": ["MARTA", "CLARA"]},
            {"name": "BOB", "aliases": ["M. ARTA"]},
        ]
        self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON,
                         paul_cast_parts._get_group_rows_refusal_reason(unattested_contest, s3_text, set()))
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(s3_text, encoding="utf-8")
            client = Client([unattested_contest] * 3)
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code_u = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, "--incremental")
            self.assertEqual(1, code_u)
            self.assertEqual(3, len(client.requests))
            self.assertFalse(out.exists())

    def test_cardinal_boundary_and_modifier_mutation_pins(self):
        # Multi-hundred tens/units, scale-after-tens, post-thousand continuation, and >100 scale rejection.
        for atoms, want in (
            (("two", "hundred", "twenty"), 220),
            (("twenty", "hundred"), 2000),
            (("one", "hundred", "one"), 101),
            (("two", "hundred", "one"), 201),
            ((990, "one"), 991),
            (("one", "thousand", "hundred"), 1100),
            (("one", "thousand", 5), 1005),
            (("ten", "one"), None),
            (("twenty", "ten"), None),
            (("twenty", "one", "two"), None),
            ((101, "hundred"), None),
        ):
            with self.subTest(atoms=atoms):
                self.assertEqual(want, paul_cast_parsing._eval_cardinal_atoms(atoms))

        # Exact boolean return types and start-index distinction on _has_plural_modifier.
        has_p, starts_p = paul_cast_parsing._has_plural_modifier(["the"])
        self.assertIs(False, has_p)
        self.assertIs(False, starts_p)
        self.assertEqual((True, False), paul_cast_parsing._has_plural_modifier(["the", "several"]))
        self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label("JOHN SEVERAL CATS"))

        # Non-leading plural modifier with hyphenated head vs non-hyphenated head.
        self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label("ONLY TWO EX-MRS"))
        self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label("ONLY TWENTY-TWO MONTGOMERYS"))
        self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label("EX-ONLY TWO MONTGOMERYS"))

        # Long token lists above Python's small-int cache (>256) keep value-equality bounds.
        self.assertEqual((130_000, 260), paul_cast_parsing._consume_cardinal_span(["one", "thousand"] * 130, 0))
        self.assertEqual([], list(paul_cast_parsing._iter_unprefixed_cardinal_spans(["x"] * 260)))
        self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(" ".join(["x"] * 260)))
        self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(" ".join(["x"] * 259 + ["two", "of", "us"])))

        # contested is keyword-only on _get_group_rows_refusal_reason.
        with self.assertRaises(TypeError):
            paul_cast_parts._get_group_rows_refusal_reason([], "", set(), None, ())

    def test_group_or_plural_list_rows_merging_multiple_people_are_refused(self):
        # #3481: attested group/plural list rows with >=2 aliases refuse and retry; valid single-person rows pass.
        # Direct unit pins for _is_cast_group_or_plural_label boundaries.
        for non_group in (
            "", None, "...", "OF THE MEN", "MR. FRIENDS", "DR. JOHN FRIENDS", "THE DR. FRIENDS",
            "THE MR. JONES", "THE DR. ADAMS", "MR. O'CONNOR", "O'CONNOR",
            "TWO YES", "BENNETS", "JOHN BENNETS", "JOHN TWO CATS", "CATS TWO",
            "TWO PRINCESS", "TWO MARQUIS", "THE MARQUIS", "THE PRINCESS",
            "SOME NEWS", "ALL CORPS", "OTHER SERIES", "SOME SPECIES", "OTHER LENS",
            "THE CORPS", "THE NEWS", "SOME AT HOME", "SOME ON BOARD",
            "THE OLD CHARLES", "THE YOUNG JAMES", "THE LITTLE AGNES",
            "THE OLD GILES", "THE YOUNG MILES", "THE OLD JULES", "THE YOUNG FRANCES",
            "THE OLD MOSES", "THE OLD JACQUES", "THE OLD GEORGES", "THE YOUNG HANS",
            "THE OLD LARS", "THE YOUNG NIELS", "THE OLD JENS", "THE YOUNG ANDERS",
            "OUR JAMES", "THEIR CHARLES", "THE QUEEN OF HEARTS", "THE CAPTAIN OF THE GUARDS",
            "THE LEADER OF THE CHORUS", "THE MAN OF MANY VOICES", "THE FRIEND OF EVERYONE",
            "THE LEADER OF THE CHORUS)", "THE FRIEND OF (EVERYONE",
            "THE HEAD OF THE FAMILY", "THE LEADER OF THE GANG", "THE MAN IN GLASSES",
            "THE GIRL WITH BLUE EYES", "THE OLDEST OF THE COLTS", "THE YOUNGEST OF THE GANG",
            "THE MOTHER OF THE TWINS", "A MAN IN THE CROWD", "THE TWINS' MOTHER",
            "THE OTHER OF THE BROTHERS", "THE OTHER OF THE TWO", "THE OTHER MAN",
            "THE MOST FAMOUS DETECTIVE", "THE CAPTAIN'S WIFE", "THE BOYS' MOTHER",
            "THE KING'S MESSENGER", "THE BOYS' OF ENGLAND", "THE CAPTAIN'S MR. FRIENDS",
            "TOM TWO MAN", "THE NUMBER TWO", "TOM BENNETS",
            "THE TWINS\u2019 MOTHER", "THE BOYS\u2019 OF ENGLAND",
            "MR. O'SULLIVAN BOYS", "DR. D'SOUZA FRIENDS",
            "THE TWO-FACED MAN", "THE FIVE-YEAR-OLD BOY", "THE FOUR-STAR GENERAL",
            "THE ALL-POWERFUL KING", "THE THREE-EYED RAVEN", "THE TWO-HEADED GIANT",
            "THE MANY-FACED GOD",
            "THE SPECIMEN", "THE ABDOMEN", "THE REGIMEN", "THE STAMEN", "THE ACUMEN",
            "THE BITUMEN", "THE CYCLAMEN", "THE DOLMEN", "THE FORAMEN", "THE ALBUMEN",
            "THE BRAHMEN", "THE CARMEN", "THE LUMEN", "THE RAMEN", "JOHN HORSEMEN",
            "ALICE AND BOB'S MOTHER", "ALICE'S AND BOB'S MOTHER", "THE KING'S GUARD",
            "THE EX-WIFE'S", "THE (YES)", "THE A-S", "THE OF THE MEN",
            "THE MRS. SMITHS", "THE TWO DR. SMITHS", "THE TWO MR. SMITHS",
            "TWO MR. SMITHS", "THE TWO EX-MR.", "THE OTHER EX-MRS",
            "THE MOST FAMOUS EX-MRS", "THE TWO-FACED EX-MRS", "THE NUMBER TWO EX-MRS",
            "BOB'S NUMBER TWO EX-MRS", "BOB'S UNIT TWO EX-MRS",
        ):
            self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(non_group), repr(non_group))
        for is_group in (
            "/", "&", "+", "TWO CATS", "THESE YOUNG BENNETS", "THE CHORUS", "THE WOMEN",
            "THE COURT", "THE CLERGY", "THE POLICE", "PRIESTS", "BANDITS",
            "TWO OF THE MEN", "THREE OF THE SOLDIERS", "BOTH OF THEM", "SEVERAL OF THEM",
            "ALL OF US", "SOME OF THE GUARDS", "MANY OF THE VILLAGERS",
            "MOST OF THE CREW", "FEW OF THE SAILORS", "THE GUARDS OF THE CASTLE",
            "THE TWINS OF VERONA", "THE CROWD IN THE SQUARE", "MR. AND MRS. BENNET", "ALICE/BOB",
            "THE TWO OF US", "THE OTHERS OF THE GROUP",
            "THE THREE MUSKETEERS", "THE TWO PIRATES", "THE FOUR HORSEMEN", "THE OTHER KNIGHTS",
            "THE TWO DETECTIVES", "THE FEW SURVIVORS", "THE MANY TRAVELERS", "THE SEVERAL AGENTS",
            "THE PIRATES", "THE BENNETS", "THE CATS", "THE YOUNG BENNETS",
            "THE BOERS", "THE LILLIPUTIANS",
            "CAPTAIN HOOK'S CREW", "MR. BENNET\u2019S DAUGHTERS", "LORD VANE'S GUARDS",
            "LADY CATHERINE'S MAIDS", "THE CAPTAIN'S MEN", "FATHER'S FRIENDS",
            "THE BOYS' CREW", "THE BOYS\u2019 CREW", "CAPTAIN HOOKS\u2019 CREW",
            "THE KING'S CAPTAIN'S CREW",
            "THE HORSEMEN", "THE AIRMEN", "THE POLICEMEN", "THE WATCHMEN",
            "THE FOOTMEN", "THE NOBLEWOMEN", "THE KING'S FOOTMEN",
            "THE KING'S KNIGHTS", "CAPTAIN HOOK'S PIRATES", "THE DUKE'S THIEVES",
            "ALICE'S CATS", "THE BOYS' DOGS",
            "THE CAPTAIN OF THE GUARD / THE SERGEANT", "DUKE OF YORK & EARL OF KENT",
            "BOY FROM LONDON + GIRL FROM PARIS",
            "ALICE'S MOTHER AND BOB'S FATHER", "MR. BENNET'S WIFE & MR. DARCY'S SISTER",
            "THE MAN IN BLACK (DUAL)", "VOICE IN THE DARK (CHORUS)",
            "A VOICE FROM ABOVE (UNISON)", "MAN OF IRON (TOGETHER)",
            "GIRL IN RED (VOICES)", "BOY IN BLUE (BOTH)", "STRANGER AT DOOR (EVERYONE)",
            "THE CO-EDS", "THE A-BS", "THE EX-GUARDS", "THE CO-WORKERS", "THE WELL-WISHERS",
            "THE MRS. AND MR. SMITHS", "THE BROTHERS", "THE MEN", "THE CO-EDS-OF-YORK",
            "MR. AND MRS. SMITH", "BOTH EX-MRS.", "THE TWO EX-MRS", "TWO EX-MRS",
            "THE THREE EX-MS", "ALL EX-MRS", "THE TWO WES-OF-YORK", "TWO WES-OF-YORK",
            "THE TWO MRS.-OF-YORK",
        ):
            self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(is_group), repr(is_group))

        text = ("The twins Fred and George laughed. The women Alice and Carol spoke. "
                "The chorus sang with Alice and Carol. The crowd cheered nearby. "
                "The family met Alice and Bob. The court, the clergy, and the police heard Alice and Bob. "
                "The ex-guards, the co-workers and the well-wishers waved. "
                "Elizabeth Bennet, called Lizzy and Miss Bennet, smiled. "
                "Mr. Holmes, called Sherlock and the detective, nodded. "
                "The princess, called Elena and Her Highness, waved. "
                "The Queen of Hearts, called the Queen and Her Majesty, shouted. "
                "The Captain of the Guards, Captain Vane, called Vane, gave the order.")
        group_cases = [
            ("ex_guards", [{"name": "THE EX-GUARDS", "aliases": ["ALICE", "BOB"]}]),
            ("co_workers", [{"name": "THE CO-WORKERS", "aliases": ["ALICE", "BOB"]}]),
            ("well_wishers", [{"name": "THE WELL-WISHERS", "aliases": ["ALICE", "BOB"]}]),
            ("the_twins", [{"name": "THE TWINS", "aliases": ["FRED", "GEORGE"]}]),
            ("the_women", [{"name": "THE WOMEN", "aliases": ["ALICE", "CAROL"]}]),
            ("the_women_three_aliases", [{"name": "THE WOMEN", "aliases": ["ALICE", "BOB", "CAROL"]}]),
            ("the_court", [{"name": "THE COURT", "aliases": ["ALICE", "BOB"]}]),
            ("the_clergy", [{"name": "THE CLERGY", "aliases": ["ALICE", "BOB"]}]),
            ("the_police", [{"name": "THE POLICE", "aliases": ["ALICE", "BOB"]}]),
            ("unattested_before_group", [
                {"name": "GHOST", "aliases": []},
                {"name": "THE WOMEN", "aliases": ["ALICE", "CAROL"]},
            ]),
            ("punct_name_before_group", [
                {"name": "---", "aliases": []},
                {"name": "THE WOMEN", "aliases": ["ALICE", "CAROL"]},
            ]),
            ("the_chorus", [{"name": "THE CHORUS", "aliases": ["ALICE", "CAROL"]}]),
            ("the_family_same_reply", [{"name": "THE FAMILY", "aliases": ["ALICE", "BOB"]}]),
            ("non_group_claims_group_bypass_a", [
                {"name": "ALICE", "aliases": ["THE WOMEN"]},
                {"name": "THE WOMEN", "aliases": ["CAROL", "BOB"]},
            ]),
            ("single_row_claims_group_and_person", [
                {"name": "ALICE", "aliases": ["THE WOMEN", "CAROL"]},
            ]),
        ]
        for tag, bad_rows in group_cases:
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(tag=tag, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    client = Client([bad_rows, bad_rows, bad_rows])
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                    self.assertEqual(1, code, f"{tag} in {mode} must be refused")
                    self.assertEqual(3, len(client.requests))
                    self.assertIn("group or plural label", client.requests[1]["messages"][0]["content"])
                    self.assertFalse(out.exists())

        # Incremental #3481 comment: window 1 establishes THE FAMILY -> [ALICE]; window 2 keys by ALICE -> [BOB]
        # even when window 2 text does not repeat "Alice" or "the family".
        w1 = "The family met Alice and Carol.\n\n"
        w2 = "Bob spoke to Carol.\n"
        with self.subTest(case="incremental_alias_keyed_group_merge"), tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(w1 + w2, encoding="utf-8")
            w1_reply = [{"name": "THE FAMILY", "aliases": ["ALICE"]}, {"name": "CAROL", "aliases": []}]
            w2_bad = [{"name": "ALICE", "aliases": ["BOB"]}, {"name": "CAROL", "aliases": []}]
            w2_fixed = [{"name": "ALICE", "aliases": []}, {"name": "BOB", "aliases": []}, {"name": "CAROL", "aliases": []}]
            client = Client([w1_reply, w2_bad, w2_fixed])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, "--incremental", "--source-chars", str(len(w1)))
            self.assertEqual(0, code)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(2, saved["provenance"]["windows"][1]["attempts"])
            self.assertEqual(
                [("BOB", ()), ("CAROL", ()), ("THE FAMILY", ("ALICE",))],
                _rows_summary(saved["cast"]))

        # A prior canonical stays separate even if the current window omits it.
        w1_b = "Bob spoke briefly now.\n\n"
        w2_b = "The women met Alice.\n"
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(w1_b + w2_b, encoding="utf-8")
            previous = [{"name": "BOB", "aliases": []}]
            client = Client([previous, [{"name": "THE WOMEN", "aliases": ["ALICE", "BOB"]}]])
            code = inc_fixtures.IncrementalCastTests.run_main(
                self, source, out, client, "--incremental", "--source-chars", str(len(w1_b)))
            self.assertEqual(0, code)
            self.assertEqual(2, len(client.requests))
            self.assertEqual([*previous, {"name": "THE WOMEN", "aliases": ["ALICE"]}],
                             json.loads(out.read_bytes())["cast"])

        # Cross-window bypass B: window 1 ALICE -> [THE WOMEN]; window 2 THE WOMEN -> [CAROL] must refuse.
        w1_c = "Alice stood with the women.\n\n"
        w2_c = "The women spoke with Carol.\n"
        with self.subTest(case="incremental_cross_window_group_bypass_b"), tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(w1_c + w2_c, encoding="utf-8")
            client = Client([
                [{"name": "ALICE", "aliases": ["THE WOMEN"]}],
                [{"name": "THE WOMEN", "aliases": ["CAROL"]}],
                [{"name": "THE WOMEN", "aliases": ["CAROL"]}],
                [{"name": "THE WOMEN", "aliases": ["CAROL"]}],
            ])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, "--incremental", "--source-chars", str(len(w1_c)))
            self.assertEqual(1, code)
            self.assertEqual(4, len(client.requests))
            self.assertFalse(out.exists())

        # Same-key punctuation variants (ALICE/BOB vs ALICE BOB) must refuse regardless of row order (F3).
        text_punct = "Alice/Bob met Carol and Dave."
        for pair_tag, rows_pair in (
            ("split_aliases_group_first", [
                {"name": "ALICE/BOB", "aliases": ["CAROL"]},
                {"name": "ALICE BOB", "aliases": ["DAVE"]},
            ]),
            ("split_aliases_plain_first", [
                {"name": "ALICE BOB", "aliases": ["DAVE"]},
                {"name": "ALICE/BOB", "aliases": ["CAROL"]},
            ]),
            ("zero_alias_group_first", [
                {"name": "ALICE/BOB", "aliases": []},
                {"name": "ALICE BOB", "aliases": ["CAROL", "DAVE"]},
            ]),
            ("zero_alias_plain_first", [
                {"name": "ALICE BOB", "aliases": ["CAROL", "DAVE"]},
                {"name": "ALICE/BOB", "aliases": []},
            ]),
        ):
            self.assertEqual(
                paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON,
                paul_cast_parts._get_group_rows_refusal_reason(rows_pair, text_punct, set()),
                pair_tag)

        # Direct _resolve_person_combined_aliases accepts both str and iterable prior_labels (R2-F1).
        str_resolved = paul_cast_names._resolve_person_combined_aliases(
            [("ALICE", "alice", {"carol"})],
            {"alice": ("alice", frozenset({"thewomen"}), "ALICE")},
        )
        self.assertEqual((frozenset({"ALICE"}), {"thewomen", "carol"}), str_resolved["alice"])
        set_resolved = paul_cast_names._resolve_person_combined_aliases(
            [("ALICE", "alice", {"carol"})],
            {"alice": ("alice", frozenset({"thewomen"}), frozenset({"ALICE", "THE WOMEN"}))},
        )
        self.assertEqual((frozenset({"ALICE", "THE WOMEN"}), {"thewomen", "carol"}), set_resolved["alice"])

        # R2-F1 NEW01: W1 ALICE -> [THE WOMEN]; W2 keyed by ALICE -> [CAROL] must refuse.
        w1_n1 = "Alice stood with the women.\n\n"
        w2_n1 = "Alice spoke with Carol.\n"
        with self.subTest(case="r2_f1_new01_incremental"), tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(w1_n1 + w2_n1, encoding="utf-8")
            client = Client([
                [{"name": "ALICE", "aliases": ["THE WOMEN"]}],
                [{"name": "ALICE", "aliases": ["CAROL"]}],
                [{"name": "ALICE", "aliases": ["CAROL"]}],
                [{"name": "ALICE", "aliases": ["CAROL"]}],
            ])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, "--incremental", "--source-chars", str(len(w1_n1)))
            self.assertEqual(1, code)
            self.assertEqual(4, len(client.requests))
            self.assertFalse(out.exists())

        # R2-F1 NEW03: 3-window chain ALICE->[THE WOMEN], ALICE->[BOB], BOB->[CAROL] refuses in W2.
        w1_n3 = "Alice stood with the women.\n\n"
        w2_n3 = "Alice spoke with Bob.\n\n"
        w3_n3 = "Bob spoke with Carol.\n"
        with self.subTest(case="r2_f1_new03_three_window_chain"), tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(w1_n3 + w2_n3 + w3_n3, encoding="utf-8")
            client = Client([
                [{"name": "ALICE", "aliases": ["THE WOMEN"]}],
                [{"name": "ALICE", "aliases": ["BOB"]}],
                [{"name": "ALICE", "aliases": ["BOB"]}],
                [{"name": "ALICE", "aliases": ["BOB"]}],
                [{"name": "BOB", "aliases": ["CAROL"]}],
            ])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, "--incremental", "--source-chars", str(len(w1_n3)))
            self.assertEqual(1, code)
            self.assertEqual(5, len(client.requests))
            self.assertFalse(out.exists())

        # R2-F1 NEW04: W1 ALICE->[THE GUARDS], W2 ALICE->[BOB, CAROL] refuses.
        w1_n4 = "Alice stood with the guards.\n\n"
        w2_n4 = "Alice met Bob and Carol.\n"
        with self.subTest(case="r2_f1_new04_guards_plus_two"), tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(w1_n4 + w2_n4, encoding="utf-8")
            client = Client([
                [{"name": "ALICE", "aliases": ["THE GUARDS"]}],
                [{"name": "ALICE", "aliases": ["BOB", "CAROL"]}],
                [{"name": "ALICE", "aliases": ["BOB", "CAROL"]}],
                [{"name": "ALICE", "aliases": ["BOB", "CAROL"]}],
            ])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, "--incremental", "--source-chars", str(len(w1_n4)))
            self.assertEqual(1, code)
            self.assertEqual(4, len(client.requests))
            self.assertFalse(out.exists())

        # R2-F1 NEW17: W1 ALICE->[THE WOMEN], W2 multi-row CAROL->[ALICE] + ALICE->[DAVE] refuses.
        w1_n17 = "Alice stood with the women today.\n\n"
        w2_n17 = "Carol greeted Alice and Dave.\n"
        with self.subTest(case="r2_f1_new17_multi_row_w2"), tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(w1_n17 + w2_n17, encoding="utf-8")
            w2_rows = [{"name": "CAROL", "aliases": ["ALICE"]}, {"name": "ALICE", "aliases": ["DAVE"]}]
            client = Client([[{"name": "ALICE", "aliases": ["THE WOMEN"]}], w2_rows, w2_rows, w2_rows])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, "--incremental", "--source-chars", str(len(w1_n17)))
            self.assertEqual(1, code)
            self.assertEqual(4, len(client.requests))
            self.assertFalse(out.exists())

        # R2-F1 direct merge_cast_window: NEW01, NEW02 (repeat prior group alias), NEW14 (contested prior group stripped).
        merged_n1, dropped_n1, _ = cast_list.merge_cast_window(
            [{"name": "ALICE", "aliases": ["THE WOMEN"]}],
            [{"name": "ALICE", "aliases": ["CAROL"]}],
        )
        self.assertEqual([("ALICE", ("THE WOMEN",))], _rows_summary(merged_n1))
        self.assertEqual([("CAROL", "ALICE", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON)], dropped_n1)

        merged_n2, dropped_n2, _ = cast_list.merge_cast_window(
            [{"name": "ALICE", "aliases": ["THE WOMEN"]}],
            [{"name": "ALICE", "aliases": ["THE WOMEN", "CAROL"]}],
        )
        self.assertEqual([("ALICE", ("THE WOMEN",))], _rows_summary(merged_n2))
        self.assertEqual([("CAROL", "ALICE", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON)], dropped_n2)

        merged_n14, dropped_n14, _ = cast_list.merge_cast_window(
            [{"name": "ALICE", "aliases": ["THE WOMEN"]}, {"name": "BOB", "aliases": []}],
            [{"name": "BOB", "aliases": ["THE WOMEN"]}, {"name": "ALICE", "aliases": ["CAROL", "DAVE"]}],
        )
        self.assertEqual([("ALICE", ("CAROL", "DAVE")), ("BOB", ())], _rows_summary(merged_n14))
        self.assertEqual(2, len(dropped_n14))

        # Direct merge_cast_window cross-window punctuation variant (ALICE BOB + ALICE/BOB) checks raw_label.
        merged_n15, dropped_n15, _ = cast_list.merge_cast_window(
            [{"name": "ALICE BOB", "aliases": ["CAROL"]}],
            [{"name": "ALICE/BOB", "aliases": ["DAVE"]}],
        )
        self.assertEqual([("ALICE BOB", ("CAROL",))], _rows_summary(merged_n15))
        self.assertEqual([("DAVE", "ALICE BOB", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON)], dropped_n15)

        # R3-F3: repeated alias key whose prior spelling was non-group (THEMEN -> THE MEN) marks group.
        merged_r3f3, dropped_r3f3, _ = cast_list.merge_cast_window(
            [{"name": "ALICE", "aliases": ["THEMEN"]}],
            [{"name": "ALICE", "aliases": ["THE MEN", "CAROL"]}],
        )
        self.assertEqual([("ALICE", ("THEMEN",))], _rows_summary(merged_r3f3))
        self.assertEqual([("CAROL", "ALICE", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON)], dropped_r3f3)

        # Punctuation-only / empty aliases with empty identity key are skipped cleanly (kills :979 bool-operand-drop).
        merged_empty_key, dropped_empty_key, _ = cast_list.merge_cast_window(
            [{"name": "ALICE", "aliases": []}],
            [{"name": "ALICE", "aliases": ["...", ""]}],
        )
        self.assertEqual([("ALICE", ())], _rows_summary(merged_empty_key))
        self.assertEqual([], dropped_empty_key)

        # R2-F2 end-to-end: singular prepositional / "other" rows pass; definite & possessive plurals refuse.
        r2_f2_refuse_cases = [
            ("the_three_musketeers", "The three musketeers, Athos and Porthos, drew swords.",
             [{"name": "THE THREE MUSKETEERS", "aliases": ["ATHOS", "PORTHOS"]}]),
            ("the_pirates", "The pirates, Flint and Silver, laughed loudly.",
             [{"name": "THE PIRATES", "aliases": ["FLINT", "SILVER"]}]),
            ("captain_hooks_crew", "Captain Hook's crew, Smee and Starkey, cheered.",
             [{"name": "CAPTAIN HOOK'S CREW", "aliases": ["SMEE", "STARKEY"]}]),
            ("mr_bennets_daughters", "Mr. Bennet's daughters, Jane and Lizzy, smiled.",
             [{"name": "MR. BENNET'S DAUGHTERS", "aliases": ["JANE", "LIZZY"]}]),
            ("the_horsemen", "The horsemen, War and Famine, rode west.",
             [{"name": "THE HORSEMEN", "aliases": ["WAR", "FAMINE"]}]),
            ("the_kings_knights", "The king's knights, Lancelot and Gawain, bowed.",
             [{"name": "THE KING'S KNIGHTS", "aliases": ["LANCELOT", "GAWAIN"]}]),
            ("prep_separator_slash", "The captain of the guard / the sergeant, Vane and Miller, spoke.",
             [{"name": "THE CAPTAIN OF THE GUARD / THE SERGEANT", "aliases": ["VANE", "MILLER"]}]),
            ("cross_possessive_and", "Alice's mother and Bob's father, Clara and Arthur, waved.",
             [{"name": "ALICE'S MOTHER AND BOB'S FATHER", "aliases": ["CLARA", "ARTHUR"]}]),
            ("the_co_eds", "The co-eds, Alice and Betty, studied together.",
             [{"name": "THE CO-EDS", "aliases": ["ALICE", "BETTY"]}]),
        ]
        for tag, case_text, bad_rows in r2_f2_refuse_cases:
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(tag=tag, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(case_text, encoding="utf-8")
                    client = Client([bad_rows, bad_rows, bad_rows])
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                    self.assertEqual(1, code)
                    self.assertEqual(3, len(client.requests))
                    self.assertFalse(out.exists())

        r2_f2_accept_cases = [
            ("mother_of_the_twins", "The mother of the twins, Mrs. Smith, called Clara, spoke gently.",
             [{"name": "THE MOTHER OF THE TWINS", "aliases": ["MRS. SMITH", "CLARA"]}]),
            ("man_in_the_crowd", "A man in the crowd, called Tom and the tinker, shouted.",
             [{"name": "A MAN IN THE CROWD", "aliases": ["TOM", "THE TINKER"]}]),
            ("other_of_the_brothers", "The other of the brothers, John, called Jack, nodded.",
             [{"name": "THE OTHER OF THE BROTHERS", "aliases": ["JOHN", "JACK"]}]),
            ("two_faced_man", "The two-faced man, Harvey, called Dent, laughed.",
             [{"name": "THE TWO-FACED MAN", "aliases": ["HARVEY", "DENT"]}]),
            ("the_specimen", "The specimen, Adam, called Subject One, stirred.",
             [{"name": "THE SPECIMEN", "aliases": ["ADAM", "SUBJECT ONE"]}]),
        ]
        for tag, case_text, ok_rows in r2_f2_accept_cases:
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(tag=tag, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(case_text, encoding="utf-8")
                    client = Client([ok_rows])
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                    self.assertEqual(0, code)
                    self.assertEqual(1, len(client.requests))
                    self.assertTrue(out.exists())

        # Direct merge_cast_window defense-in-depth for #3481 (2 aliases, 3 aliases, bypass B, split rows).
        merged, dropped, _ = cast_list.merge_cast_window(
            [{"name": "THE FAMILY", "aliases": ["ALICE"]}, {"name": "CAROL", "aliases": []}],
            [{"name": "ALICE", "aliases": ["BOB"]}, {"name": "CAROL", "aliases": []}],
        )
        self.assertEqual([("CAROL", ()), ("THE FAMILY", ("ALICE",))], _rows_summary(merged))
        self.assertEqual([("BOB", "THE FAMILY", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON)], dropped)

        merged3, dropped3, _ = cast_list.merge_cast_window(
            [{"name": "THE FAMILY", "aliases": ["ALICE"]}],
            [{"name": "ALICE", "aliases": ["BOB", "CAROL"]}],
        )
        self.assertEqual([("THE FAMILY", ("ALICE",))], _rows_summary(merged3))
        self.assertEqual(
            [("BOB", "THE FAMILY", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON),
             ("CAROL", "THE FAMILY", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON)],
            dropped3)

        merged_b, dropped_b, _ = cast_list.merge_cast_window(
            [{"name": "ALICE", "aliases": ["THE WOMEN"]}],
            [{"name": "THE WOMEN", "aliases": ["CAROL"]}],
        )
        self.assertEqual([("ALICE", ("THE WOMEN",))], _rows_summary(merged_b))
        self.assertEqual([("CAROL", "ALICE", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON)], dropped_b)

        merged_single_ga, dropped_single_ga, _ = cast_list.merge_cast_window(
            [], [{"name": "ALICE", "aliases": ["THE WOMEN", "CAROL"]}],
        )
        self.assertEqual([("ALICE", ())], _rows_summary(merged_single_ga))
        self.assertEqual(
            [("THE WOMEN", "ALICE", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON),
             ("CAROL", "ALICE", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON)],
            dropped_single_ga)

        for split_rows in (
            [{"name": "THE FAMILY", "aliases": ["ALICE", "BOB"]}],
            [{"name": "THE FAMILY", "aliases": ["ALICE"]}, {"name": "THE FAMILY", "aliases": ["BOB"]}],
            [{"name": "THE FAMILY", "aliases": ["BOB"]}, {"name": "THE FAMILY", "aliases": ["ALICE"]}],
        ):
            merged_split, dropped_split, _ = cast_list.merge_cast_window(
                [{"name": "THE FAMILY", "aliases": []}], split_rows)
            self.assertEqual([("THE FAMILY", ())], _rows_summary(merged_split))
            self.assertEqual(
                {("ALICE", "THE FAMILY", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON),
                 ("BOB", "THE FAMILY", paul_cast_parsing._GROUP_MERGE_DROPPED_REASON)},
                set(dropped_split))

        # Group row with 1 attested non-group alias plus self-alias, protected group alias, or unattested alias passes.
        for ok_tag, ok_rows in (
            ("self_alias_plus_one", [{"name": "THE FAMILY", "aliases": ["THE FAMILY", "ALICE"]}]),
            ("protected_group_alias_plus_one", [{"name": "THE WOMEN", "aliases": ["ALICE", "THE CROWD"]}]),
            ("unattested_alias_plus_one", [{"name": "THE WOMEN", "aliases": ["ALICE", "UNATTESTED_GHOST"]}]),
        ):
            with self.subTest(case=ok_tag), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(text, encoding="utf-8")
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, Client([ok_rows] * 3), "--no-incremental")
                self.assertEqual(0, code, f"{ok_tag} should be accepted")

        # Positive single-person multi-alias rows (including prepositional singulars) and 0-alias group rows pass.
        valid_rows = [
            {"name": "ELIZABETH BENNET", "aliases": ["LIZZY", "MISS BENNET"]},
            {"name": "MR. HOLMES", "aliases": ["SHERLOCK", "THE DETECTIVE"]},
            {"name": "THE PRINCESS", "aliases": ["ELENA", "HER HIGHNESS"]},
            {"name": "THE QUEEN OF HEARTS", "aliases": ["THE QUEEN", "HER MAJESTY"]},
            {"name": "THE CAPTAIN OF THE GUARDS", "aliases": ["CAPTAIN VANE", "VANE"]},
            {"name": "THE WOMEN", "aliases": []},
            {"name": "THE TWINS", "aliases": []},
        ]
        for mode in ("--no-incremental", "--incremental"):
            with self.subTest(case="valid_single_person_and_zero_alias_groups", mode=mode), \
                    tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text(text, encoding="utf-8")
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, Client([valid_rows]), mode)
                self.assertEqual(0, code)
                saved = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(
                    [("ELIZABETH BENNET", ("LIZZY", "MISS BENNET")),
                     ("MR. HOLMES", ("SHERLOCK", "THE DETECTIVE")),
                     ("THE CAPTAIN OF THE GUARDS", ("CAPTAIN VANE", "VANE")),
                     ("THE PRINCESS", ("ELENA", "HER HIGHNESS")),
                     ("THE QUEEN OF HEARTS", ("THE QUEEN", "HER MAJESTY")),
                     ("THE TWINS", ()),
                     ("THE WOMEN", ())],
                    _rows_summary(saved["cast"]))


class CastWindowContractTests(unittest.TestCase):
    def test_dash_separators_distinguish_plural_modifiers_and_ordinals(self):
        self.assertEqual("AIDE-WES", paul_cast_parsing._normalize_group_dashes("AIDE\u2014WES"))
        self.assertEqual("AIDE-WES IN", paul_cast_parsing._normalize_group_dashes("AIDE-WES―IN", separate_names=True))
        self.assertEqual(["the", "several", "ex-mrs"], list(paul_cast_parsing._iter_group_tokens("THE SEVERAL―EX-MRS")))
        for label, plural in (("THE SEVERAL―EX-MRS", True), ("THE TWENTY-SECOND EX-MRS", False),
                              ("THE TWENTY-THIRD EX-MRS", False), ("THE AIDE-WES―IN BLUE", False)):
            with self.subTest(label=label):
                rows = [{"name": label, "aliases": ["NADIA", "CLARA"]}]
                expected = paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON if plural else None
                self.assertEqual(expected, paul_cast_parts._get_group_rows_refusal_reason(
                    rows, f"Then {label} spoke to Nadia and Clara.", set()))
                self.assertEqual([] if plural else ["NADIA", "CLARA"],
                                 cast_list.merge_cast_window([], rows)[0][0]["aliases"])

    def test_default_request_forwards_options_and_labels_a_single_window_retry(self):
        text = "Then Clara spoke."
        rows = [{"name": "CLARA", "aliases": []}]
        client = Client([("broken", "stop"), (json.dumps(rows), None)])
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "responses.log"
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(log)):
                try:
                    result, _, attempts = cast_list.request_cast_list(client, "fixture-model", text, 731)
                except paul_cast_parts._CastReplyInterrupted:
                    self.fail("Only require_stop=True requires a stop finish reason")
            self.assertEqual((rows, 2), (result, attempts))
            self.assertIn("Cast window 1/1 | attempt 1/3 | invalid JSON", log.read_text(encoding="utf-8"))
        self.assertEqual(2, len(client.requests))
        for request in client.requests:
            self.assertEqual(("fixture-model", 731), (request["model"], request["max_tokens"]))
        prompt = cast_list.PROMPT + text
        self.assertEqual(prompt, client.requests[0]["messages"][0]["content"])
        self.assertTrue(client.requests[1]["messages"][0]["content"].startswith(prompt + "\n\nYour previous reply"))

    def test_window_options_require_keywords(self):
        for function, args in (
            (paul_cast_parsing._normalize_group_dashes, ("WES", True)),
            (paul_cast_names._get_alias_claimants, ({}, [], (), True)),
            (paul_cast_names._get_effective_alias_claims, ({}, [], (), True)),
            (paul_cast_parts._preview_cast_window, ([], "", set(), {}, (), ())),
            (paul_cast_parts._request_cast_window, (Client([[]]), "model", "text", 512, 1, "prompt")),
            (cast_list.merge_cast_window, ([], [], (), ())),
            (paul_cast_parts._resolve_prior_alias_disputes, ({}, {}, [], set(), frozenset(), (), False)),
            (paul_cast_parts._resolve_cast_window, ([], [], (), ())),
        ):
            with self.subTest(function=function.__name__), self.assertRaises(TypeError):
                function(*args)

    def test_separated_alias_preserves_an_existing_contest(self):
        prior = [{"name": "ALICE", "aliases": ["CLARA"]}]
        reply = [{"name": "ALICE", "aliases": []}, {"name": "CLARA", "aliases": ["NADIA"]}]
        merged, dropped, conflicts = cast_list.merge_cast_window(prior, reply, {"clara", "eve"})
        self.assertEqual(reply, merged)
        self.assertEqual([("CLARA", "ALICE", "more than one character claims it")], dropped)
        self.assertEqual({"clara", "eve"}, conflicts)

    def test_repeated_prior_name_is_not_an_alias_in_the_preview(self):
        name = "ALICE"
        duplicate = name.encode().decode()
        self.assertIsNot(name, duplicate)
        prior = {"alice": ("alice", frozenset(), [name, duplicate])}
        preview = paul_cast_parts._preview_cast_window([], "", set(prior), prior, ())
        self.assertEqual(([{"name": name, "aliases": []}], [], set(), None, frozenset()), preview)

    def test_unattested_reason_uses_value_equality_for_private_and_shared_drops(self):
        text = "Then Alice and Bob spoke."
        rows = [{"name": "ALICE", "aliases": ["GHOST", "NARRATOR"]},
                {"name": "BOB", "aliases": ["GHOST"]}]
        kept, drops, refused = cast_list.get_cast_attested_in_source(rows, text)
        # Recreate the strings so constant pooling cannot mask an identity comparison.
        copied = [(alias, owner, reason.encode().decode()) for alias, owner, reason in drops]
        with patch.object(paul_cast_parts, "get_cast_attested_in_source", return_value=(kept, copied, refused)):
            final, dropped, private, _ = paul_cast_parts._finalize_whole_book_cast(rows, text)
        self.assertEqual(kept, final)
        self.assertEqual([("GHOST", "ALICE", "more than one character claims it"),
                          ("NARRATOR", "ALICE", "narration, UNKNOWN and groups stay separate speakers"),
                          ("GHOST", "BOB", "more than one character claims it")], dropped)
        self.assertEqual([], private)

    def test_punctuation_dashes_preserve_word_boundaries_before_participles_and_adjectives(self):
        from three_pass_generate import load_cast
        for label, plural in (
            ("THE TWO\u2015RETIRED EX-MRS", True),
            ("THE TWO\u2015DIVORCED EX-MRS", True),
            ("THE TWO\u2015NORTH EX-MRS", True),
            ("THE TWO\u2014RETIRED EX-MRS", True),
            ("THE TWO\u2013RETIRED EX-MRS", True),
            ("THE TWO\u2012RETIRED EX-MRS", True),
            ("THE TWENTY\u2014SECOND EX-MRS", True),
            ("THE TWENTY\u2015TWO-YEAR-OLD EX-MRS", True),
            ("THE TWO\u2015RED-HAIRED EX-MRS", True),
            ("THE TWO\u2015FORTY-YEAR-OLD EX-MRS", True),
            ("THE TWO\u2015ONE-EYED EX-MRS", True),
            ("THE TWO\u2015FIVE-FOOT EX-MRS", True),
            ("THE TWO-NORTH EX-MRS", True),
            ("THE TWO-SECOND EX-MRS", True),
            ("THE TEN-FIRST EX-MRS", True),
            ("THE TWENTY-ONE-FIRST EX-MRS", True),
            ("THE TWENTY-TWENTIETH EX-MRS", True),
            ("THE TWO-RED-HAIRED EX-MRS", True),
            ("THE TWO-FORTY-YEAR-OLD EX-MRS", True),
            ("THE TWO-ONE-EYED EX-MRS", True),
            ("THE TWO-FIVE-FOOT EX-MRS", True),
            ("THE TWO-OLD EX-MRS", True),
            ("THE TWO-YEAR-NEW EX-MRS", True),
            ("THE TWO-YEAR-YOUNG EX-MRS", True),
            ("THE TWO-YEAR-OLD-EXTRA EX-MRS", True),
            ("THE BOTH-RETIRED EX-MRS", True),
            ("THE SEVERAL-RETIRED EX-MRS", True),
            ("THE FEW-RETIRED EX-MRS", True),
            ("THE MANY-RED-HAIRED EX-MRS", True),
            ("THE MANY-NORTH EX-MRS", True),
            ("THE MANY-EX-MRS", True),
            ("THE TWO-RETIRED-ACTING EX-MRS", True),
            ("THE TWENTY-FIRST-ACTING EX-MRS", True),
            ("THE ONE-TWO-EX-MRS", True),
            ("THE TWO-FACED EX-MRS", False),
            ("THE THREE-LEGGED EX-MRS", False),
            ("THE MANY-FACED EX-MRS", False),
            ("THE TWENTY-YEAR-OLD EX-MRS", False),
            ("THE TWENTY-TWO-YEAR-OLD EX-MRS", False),
            ("THE TWENTY-SECOND EX-MRS", False),
            ("THE ONE-TRILLIONTH EX-MRS", False),
            ("THE ONE-HUNDRED-FIRST EX-MRS", False),
            ("THE ONE-HUNDRED-TWENTIETH EX-MRS", False),
            ("THE TWO-HUNDRED-TWENTIETH EX-MRS", False),
            ("THE ONE-TWO-FACED EX-MRS", False),
            ("THE AIDE\u2015WES", False),
            ("THE AIDE\u2012WES", False),
            ("THE 1\u2009001,002ND EX-MRS", False),
        ):
            with self.subTest(label=label):
                self.assertIs(plural, paul_cast_parsing._is_cast_group_or_plural_label(label))
        self.assertEqual(["the", "two", "retired", "ex-mrs"],
                         list(paul_cast_parsing._iter_group_tokens("THE TWO\u2015RETIRED EX-MRS")))
        self.assertEqual(["the", "one", "two", "ex-mrs"],
                         list(paul_cast_parsing._iter_group_tokens("THE ONE-TWO-EX-MRS")))
        self.assertEqual(["the", "two", "forty-year-old", "ex-mrs"],
                         list(paul_cast_parsing._iter_group_tokens("THE TWO-FORTY-YEAR-OLD EX-MRS")))
        self.assertEqual(["the", "several", "ex-mrs"],
                         list(paul_cast_parsing._iter_group_tokens("THE SEVERAL-EX-MRS")))
        self.assertEqual(["the", "several", "two", "ex-mrs"],
                         list(paul_cast_parsing._iter_group_tokens("THE SEVERAL-TWO-EX-MRS")))
        self.assertIs(True, paul_cast_parsing._is_hyphenated_compound_ordinal(1, "trillionth"))
        self.assertIs(True, paul_cast_parsing._is_hyphenated_compound_ordinal(20, "first"))
        self.assertIs(False, paul_cast_parsing._is_hyphenated_compound_ordinal(10, "first"))
        self.assertIs(False, paul_cast_parsing._is_hyphenated_compound_ordinal(21, "first"))
        self.assertIs(True, paul_cast_parsing._is_hyphenated_compound_ordinal(100, "twentieth"))
        self.assertIs(True, paul_cast_parsing._is_hyphenated_compound_ordinal(200, "twentieth"))
        self.assertIs(False, paul_cast_parsing._is_hyphenated_compound_ordinal(20, "twentieth"))
        self.assertIs(False, paul_cast_parsing._is_hyphenated_compound_ordinal(20, "north"))

        for label, expect_refused in (
            ("THE TWO\u2015RETIRED EX-MRS", True),
            ("THE TWENTY\u2014SECOND EX-MRS", True),
            ("THE TWO-FORTY-YEAR-OLD EX-MRS", True),
            ("THE TWO-FACED EX-MRS", False),
            ("THE TWENTY-YEAR-OLD EX-MRS", False),
        ):
            rows = [{"name": label, "aliases": ["NADIA", "CLARA"]}]
            text = f"Then {label}, called Nadia and Clara, spoke."
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(cli_label=label, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    client = Client([rows] * 3)
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                    if expect_refused:
                        self.assertEqual((1, 3, False), (code, len(client.requests), out.exists()))
                    else:
                        self.assertEqual((0, 1, True), (code, len(client.requests), out.exists()))
                        self.assertEqual({"NADIA": label, "CLARA": label}, load_cast(out)["alias_to_name"])

    def test_refused_identity_promotion_aggregates_aliases_across_rows(self):
        from three_pass_generate import load_cast
        text = "Then Clara, Cl\u00e1ra, and Nadia told the guards to wait."
        kept_cases = (      # Nothing says that CLARA and NADIA behind a refused label are one person (#3974).
            ("multi_and_single", [
                {"name": "UNSEEN", "aliases": ["CLARA", "NADIA"]},
                {"name": "UNSEEN", "aliases": ["CLARA"]},
            ]),
            ("accent_multi_and_single", [
                {"name": "UNS\u00c9EN", "aliases": ["CLARA", "NADIA"]},
                {"name": "UNSEEN", "aliases": ["CLARA"]},
            ]),
            ("split_two_aliases", [
                {"name": "UNSEEN", "aliases": ["CLARA"]},
                {"name": "UNSEEN", "aliases": ["NADIA"]},
            ]),
        )
        for tag, pair in kept_cases:
            for order in (pair, pair[::-1]):
                kept, dropped, refused = cast_list.get_cast_attested_in_source(order, text)
                self.assertEqual([], kept, tag)
                self.assertEqual(2, len(refused), tag)
                self.assertCountEqual([("clara", "clara"), ("nadia", "nadia")], [(K(alias), K(name)) for alias, name, _ in dropped], tag)
                for mode in ("--no-incremental", "--incremental"):
                    with self.subTest(tag=tag, order=order, mode=mode), tempfile.TemporaryDirectory() as directory:
                        source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                        source.write_text(text, encoding="utf-8")
                        client = Client([order])
                        with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                            code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                        self.assertEqual((0, True), (code, out.exists()))
                        saved = json.loads(out.read_bytes())["cast"]
                        self.assertCountEqual([["clara"], ["nadia"]], [[K(label) for label in (row["name"], *row["aliases"])] for row in saved], tag)

        promoted_cases = (
            ("exact_dup", [{"name": "UNSEEN", "aliases": ["CLARA"]}, {"name": "UNSEEN", "aliases": ["CLARA"]}]),
            ("accent_dup", [{"name": "UNS\u00c9EN", "aliases": ["CLARA"]}, {"name": "UNSEEN", "aliases": ["CLARA"]}]),
            ("accent_alias", [{"name": "UNSEEN", "aliases": ["CLARA"]}, {"name": "UNSEEN", "aliases": ["CL\u00c1RA"]}]),
            ("unattested_companion", [{"name": "UNSEEN", "aliases": ["GHOST"]}, {"name": "UNSEEN", "aliases": ["CLARA"]}]),
            ("empty_companion", [{"name": "UNSEEN", "aliases": []}, {"name": "UNSEEN", "aliases": ["CLARA"]}]),
            ("protected_companion", [{"name": "UNSEEN", "aliases": ["NARRATOR"]}, {"name": "UNSEEN", "aliases": ["CLARA"]}]),
        )
        for tag, pair in promoted_cases:
            for order in (pair, pair[::-1]) if pair[0] != pair[1] else (pair,):
                kept, dropped, refused = cast_list.get_cast_attested_in_source(order, text)
                self.assertEqual(1, len(kept), tag)
                others = [alias for row in order for alias in row["aliases"] if alias in ("GHOST", "NARRATOR")]
                self.assertEqual([(alias, "UNSEEN", "its character's name is not attested") for alias in others], dropped, tag)
                self.assertEqual(2, len(refused), tag)
                expected_name = next(
                    alias for row in order for alias in row["aliases"]
                    if speaker_identity.get_speaker_identity_key(alias) == "clara"
                )
                self.assertEqual(expected_name, kept[0]["name"], tag)
                for mode in ("--no-incremental", "--incremental"):
                    with self.subTest(tag=tag, order=order, mode=mode), tempfile.TemporaryDirectory() as directory:
                        source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                        source.write_text(text, encoding="utf-8")
                        client = Client([order])
                        with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                            code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                        self.assertEqual((0, True), (code, out.exists()))
                        saved = json.loads(out.read_bytes())["cast"]
                        self.assertEqual(1, len(saved))
                        self.assertEqual([], saved[0]["aliases"])
                        self.assertEqual({}, load_cast(out)["alias_to_name"])

        # ALICE has a row from an earlier window. A refused label doesn't prove that CLARA is ALICE, so CLARA waits for a row (#3974).
        for rows in (
            [{"name": "UNSEEN", "aliases": ["ALICE", "CLARA"]}],
            [{"name": "UNSEEN", "aliases": ["ALICE"]}, {"name": "UNSEEN", "aliases": ["CLARA"]}],
            [{"name": "UNSEEN", "aliases": ["CLARA"]}, {"name": "UNSEEN", "aliases": ["ALICE"]}],
        ):
            kept, dropped, _ = cast_list.get_cast_attested_in_source(rows, "Then Clara spoke.", prior_keys={"alice"})
            self.assertEqual([], kept, rows)
            self.assertIn(("CLARA", "CLARA", "the reply had it next to a refused name"), dropped, rows)

    def test_discarded_unrelated_group_refusal_does_not_carry_tentative_split_into_retry(self):
        from three_pass_generate import load_cast
        first = [{"name": "ALICE", "aliases": ["CLARA"]}]
        separating = [
            {"name": "ALICE", "aliases": []},
            {"name": "CLARA", "aliases": ["NADIA"]},
            {"name": "THE GUARDS", "aliases": ["EVE", "DORA"]},
        ]
        retry_short = [
            {"name": "CLARA", "aliases": ["NADIA"]},
            {"name": "THE GUARDS", "aliases": ["EVE"]},
        ]
        # Discarded tentative split reports zero ambiguous disputed row owners.
        _, _, _, refusal, disputed = paul_cast_parts._resolve_cast_window(first, separating, frozenset())
        self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, refusal)
        self.assertEqual(frozenset(), disputed)

        parts = (
            "Then Alice, also called Clara, spoke.",
            "Then Alice said that Nadia and Clara were her other names. Bob met Clara. The guards called Eve, Dora, and Fay.",
        )
        scenarios = (
            ("unrelated_group_tentative_split", [first, separating, retry_short],
             {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}, [1, 2]),
            ("explicit_split_repeated_on_retry",
             [first, separating, [{"name": "ALICE", "aliases": []}, *retry_short]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2]),
            ("unrelated_group_keeps_nonrow_claim",
             [first, [{"name": "BOB", "aliases": ["CLARA"]}, {"name": "THE GUARDS", "aliases": ["EVE", "DORA"]}], retry_short],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2]),
            ("step1_group_step2_dispute_step3_clarify",
             [first, separating,
              [{"name": "THE GUARDS", "aliases": ["CLARA", "EVE"]}, {"name": "CLARA", "aliases": ["NADIA"]}],
              retry_short],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 3]),
            ("simultaneous_group_and_ambiguous_row",
             [first,
              [{"name": "THE GUARDS", "aliases": ["CLARA", "EVE", "FAY"]}, {"name": "CLARA", "aliases": ["NADIA"]}],
              retry_short],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2]),
        )
        for tag, replies, expected_map, expected_attempts in scenarios:
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text("".join(part.ljust(178) + "\n\n" for part in parts), encoding="utf-8")
                client = Client(replies)
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, client, "--incremental", "--source-chars", "180")
                self.assertEqual((0, True), (code, out.exists()), tag)
                self.assertEqual(expected_map, load_cast(out)["alias_to_name"], tag)
                saved = json.loads(out.read_bytes())
                self.assertEqual(expected_attempts, [w["attempts"] for w in saved["provenance"]["windows"]], tag)

        # Prior dispute on CLARA stays carried while a later discarded tentative split of DORA does not.
        parts_two = (
            "Then Alice, also called Clara and Dora, spoke.",
            "Then Clara met Nadia and Dora met Fay while the guards called Eve and Gina.",
        )
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text("".join(part.ljust(178) + "\n\n" for part in parts_two), encoding="utf-8")
            client = Client([
                [{"name": "ALICE", "aliases": ["CLARA", "DORA"]}],
                [{"name": "THE GUARDS", "aliases": ["CLARA", "EVE"]}, {"name": "CLARA", "aliases": ["NADIA"]}],
                [{"name": "ALICE", "aliases": []}, {"name": "DORA", "aliases": ["FAY"]},
                 {"name": "CLARA", "aliases": ["NADIA"]}, {"name": "THE GUARDS", "aliases": ["EVE", "GINA"]}],
                [{"name": "CLARA", "aliases": ["NADIA"]}, {"name": "DORA", "aliases": ["FAY"]},
                 {"name": "THE GUARDS", "aliases": ["EVE"]}],
            ])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, "--incremental", "--source-chars", "180")
            self.assertEqual((0, True), (code, out.exists()))
            self.assertEqual({"DORA": "ALICE", "FAY": "ALICE", "NADIA": "CLARA", "EVE": "THE GUARDS"},
                             load_cast(out)["alias_to_name"])

    def test_genuine_competing_claim_persists_into_retry_without_disputed_row(self):
        from three_pass_generate import load_cast
        initial = [{"name": "ALICE", "aliases": ["CLARA"]}, {"name": "BOB", "aliases": []}]
        claim = {"name": "BOB", "aliases": ["CLARA"]}
        bad_group = {"name": "THE GUARDS", "aliases": ["EVE", "DORA"]}
        good_group = {"name": "THE GUARDS", "aliases": ["EVE"]}
        clara_payload = {"name": "CLARA", "aliases": ["NADIA"]}

        # Direct window preview: genuine competing claims report disputed_prior_keys regardless of row shape.
        for draft in (
            [claim, bad_group],
            [claim, {"name": "CLARA", "aliases": []}, bad_group],
            [claim, {"name": "CLARA", "aliases": ["CL\u00c1RA"]}, bad_group],
            [claim, {"name": "CLARA", "aliases": ["---"]}, bad_group],
        ):
            _, _, _, refusal, disputed = paul_cast_parts._resolve_cast_window(initial, draft, frozenset())
            self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, refusal)
            self.assertEqual(frozenset({"clara"}), disputed)
        _, _, _, refusal, disputed = paul_cast_parts._resolve_cast_window(
            initial, [{"name": "ALICE", "aliases": []}, clara_payload, bad_group], frozenset())
        self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, refusal)
        self.assertEqual(frozenset(), disputed)

        sources = (
            "Then Alice, also called Clara, spoke. Bob was there.",
            "Then Bob claimed the name Clara. Clara called Nadia. The guards were Eve and Dora.",
            "Then Clara called Nadia again.",
        )
        scenarios = (
            ("no_clara_row_fwd", [initial, [claim, bad_group], [clara_payload, good_group], [clara_payload]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("no_clara_row_rev", [initial, [bad_group, claim], [good_group, clara_payload], [clara_payload]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("empty_clara_row", [initial, [claim, {"name": "CLARA", "aliases": []}, bad_group],
                                 [clara_payload, good_group], [clara_payload]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("self_alias_clara_row", [initial, [claim, {"name": "CLARA", "aliases": ["CL\u00c1RA"]}, bad_group],
                                      [clara_payload, good_group], [clara_payload]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("punct_alias_clara_row", [initial, [claim, {"name": "CLARA", "aliases": ["---"]}, bad_group],
                                       [clara_payload, good_group], [clara_payload]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("empty_alice_with_claim", [initial, [{"name": "ALICE", "aliases": []}, claim, bad_group],
                                        [clara_payload, good_group], [clara_payload]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("group_claims_clara_refused", [initial, [{"name": "THE GUARDS", "aliases": ["CLARA", "EVE", "DORA"]}],
                                            [clara_payload, good_group], [clara_payload]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("retry_reasserts_alice", [initial, [claim, bad_group],
                                       [{"name": "ALICE", "aliases": ["CLARA"]}, good_group], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("retry_omits_clara", [initial, [claim, bad_group], [good_group], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("unattested_claim_ignored", [initial, [{"name": "GHOST", "aliases": ["CLARA"]}, bad_group],
                                          [clara_payload, good_group], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("tentative_split_only", [initial, [{"name": "ALICE", "aliases": []}, clara_payload, bad_group],
                                      [clara_payload, good_group], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}, [1, 2, 1]),
        )
        for tag, replies, expected_map, expected_attempts in scenarios:
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text("".join(part.ljust(178) + "\n\n" for part in sources), encoding="utf-8")
                client = Client(replies)
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, client, "--incremental", "--source-chars", "180")
                self.assertEqual((0, True), (code, out.exists()), tag)
                self.assertEqual(expected_map, load_cast(out)["alias_to_name"], tag)
                saved = json.loads(out.read_bytes())
                self.assertEqual(expected_attempts, [w["attempts"] for w in saved["provenance"]["windows"]], tag)

        # Non-row dispute on CLARA survives a later discarded tentative split on DORA.
        two_alias_sources = (
            "Then Alice, also called Clara and Dora, spoke. Bob waited.",
            "Then Bob claimed Clara while Clara met Nadia, Dora met Fay, and the guards called Eve and Gina.",
        )
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text("".join(part.ljust(178) + "\n\n" for part in two_alias_sources), encoding="utf-8")
            client = Client([
                [{"name": "ALICE", "aliases": ["CLARA", "DORA"]}, {"name": "BOB", "aliases": []}],
                [claim, {"name": "THE GUARDS", "aliases": ["EVE", "GINA"]}],
                [{"name": "ALICE", "aliases": []}, {"name": "DORA", "aliases": ["FAY"]},
                 {"name": "THE GUARDS", "aliases": ["EVE", "GINA"]}],
                [clara_payload, {"name": "DORA", "aliases": ["FAY"]}, good_group],
            ])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, "--incremental", "--source-chars", "180")
            self.assertEqual((0, True), (code, out.exists()))
            self.assertEqual({"DORA": "ALICE", "FAY": "ALICE", "NADIA": "CLARA", "EVE": "THE GUARDS"},
                             load_cast(out)["alias_to_name"])

    def test_singular_multipart_compound_ages_ordinals_and_large_scale_count(self):
        from three_pass_generate import load_cast
        for rest, expected in (
            (["old"], False),
            (["year", "new"], False),
            (["year", "old", "extra"], False),
            (["year", "old"], True),
            (["second", "old"], True),
            (["forty", "old"], False),
            (["several", "old"], False),
            (["many", "old"], False),
            (["something", "year", "old"], True),
            (["odd", "year", "old"], True),
            (["plus", "year", "old"], True),
            (["ish", "year", "old"], True),
            (["or", "so", "year", "old"], True),
            (["or", "red", "year", "old"], False),
            (["and", "so", "year", "old"], False),
            (["or", "so", "extra", "year", "old"], False),
            (["so", "year", "old"], False),
            (["or", "year", "old"], False),
            (["thirty", "something", "year", "old"], False),
            (["retired", "year", "old"], False),
        ):
            with self.subTest(rest=rest):
                self.assertIs(expected, paul_cast_parsing._is_hyphenated_compound_age(rest))

        singular_mods = (
            "THIRTY-SOMETHING-YEAR-OLD",
            "TWENTY-ODD-YEAR-OLD",
            "FORTY-PLUS-YEAR-OLD",
            "THIRTY-ISH-YEAR-OLD",
            "TWENTY-OR-SO-YEAR-OLD",
            "30-SOMETHING-YEAR-OLD",
            "TWO-HUNDRED-SOMETHING-YEAR-OLD",
            "1,000-PLUS-YEAR-OLD",
            "THIRTY-SOMETHING-MONTH-OLD",
            "TWO-SECOND-OLD",
            "TWO-SOMETHING-YEAR-OLD",
            "TWENTY-FIRST-RANKED",
            "TWENTY-SECOND-PLACED",
            "ONE-HUNDRED-TWENTIETH-RATED",
            "TWO-HUNDRED-TWENTIETH-RATED",
            "TWO-TRILLIONTH-SEEDED",
            "20-FIRST-RANKED",
            "THIRTY-YEAR-OLD",
            "TWENTY-TWO-YEAR-OLD",
            "TWENTY-FIRST",
            "TWO-FACED",
        )
        for mod in singular_mods:
            for hyph in ("-", "\u2010", "\u2011", "\u2212"):
                if hyph != "-" and mod not in (
                    "THIRTY-SOMETHING-YEAR-OLD", "TWENTY-ODD-YEAR-OLD",
                    "FORTY-PLUS-YEAR-OLD", "TWENTY-FIRST-RANKED",
                ):
                    continue
                label = "THE " + mod.replace("-", hyph) + " EX-MRS"
                with self.subTest(label=label):
                    self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(label))
        self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label("THE 1\u2009001,002ND EX-MRS"))

        for bad in (
            "THE TWO\u2015RETIRED EX-MRS",
            "THE TWENTY\u2014SECOND EX-MRS",
            "THE TWENTY\u2015TWO-YEAR-OLD EX-MRS",
            "THE TWO\u2015FORTY-YEAR-OLD EX-MRS",
            "THE TWO\u2015RED-HAIRED EX-MRS",
            "THE TWO\u2014THIRTY-YEAR-OLD EX-MRS",
            "THE THIRTY\u2014SOMETHING-YEAR-OLD EX-MRS",
            "THE TWENTY\u2014FIRST-RANKED EX-MRS",
            "THE TWO-FORTY-YEAR-OLD EX-MRS",
            "THE TWO-FORTY-OLD EX-MRS",
            "THE TWO-SEVERAL-OLD EX-MRS",
            "THE TWO-MANY-OLD EX-MRS",
            "THE TWO-THIRTY-SOMETHING-YEAR-OLD EX-MRS",
            "THE TWO-RETIRED-YEAR-OLD EX-MRS",
            "THE TWO-OR-RED-YEAR-OLD EX-MRS",
            "THE TWO-AND-SO-YEAR-OLD EX-MRS",
            "THE TWO-PLUS-RETIRED-YEAR-OLD EX-MRS",
            "THE THIRTY-SOMETHING-YEAR-NEW EX-MRS",
            "THE THIRTY-SOMETHING-YEAR-OLD-EXTRA EX-MRS",
            "THE TWENTY-FIRST-RANKED-EXTRA EX-MRS",
            "THE TWO-FIRST-RATED EX-MRS",
            "THE TWO-FIRST-RANKED EX-MRS",
            "THE TWO-SECOND-RANKED EX-MRS",
            "THE TWENTY-TWENTIETH-RANKED EX-MRS",
            "THE TWENTY-FIRST-ACTING EX-MRS",
            "THE TWO-RED-HAIRED EX-MRS",
            "THE TWO-OLD EX-MRS",
        ):
            with self.subTest(bad=bad):
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(bad))

        for label, expect_refused in (
            ("THE THIRTY-SOMETHING-YEAR-OLD EX-MRS", False),
            ("THE TWENTY-ODD-YEAR-OLD EX-MRS", False),
            ("THE FORTY-PLUS-YEAR-OLD EX-MRS", False),
            ("THE TWENTY-OR-SO-YEAR-OLD EX-MRS", False),
            ("THE TWENTY-FIRST-RANKED EX-MRS", False),
            ("THE TWO-HUNDRED-TWENTIETH-RATED EX-MRS", False),
            ("THE TWO\u2015RETIRED EX-MRS", True),
            ("THE TWENTY\u2014SECOND EX-MRS", True),
            ("THE TWO-FORTY-OLD EX-MRS", True),
            ("THE TWO-SEVERAL-OLD EX-MRS", True),
            ("THE TWO-RETIRED-YEAR-OLD EX-MRS", True),
            ("THE TWENTY-FIRST-RANKED-EXTRA EX-MRS", True),
        ):
            rows = [{"name": label, "aliases": ["NELL", "ROSE"]}]
            text = f"Then {label}, also called Nell and Rose, came in alone."
            for mode in ("--no-incremental", "--incremental"):
                with self.subTest(cli_label=label, mode=mode), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                    source.write_text(text, encoding="utf-8")
                    client = Client([rows] * 3)
                    with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                        code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
                    if expect_refused:
                        self.assertEqual((1, 3, False), (code, len(client.requests), out.exists()))
                    else:
                        self.assertEqual((0, 1, True), (code, len(client.requests), out.exists()))
                        self.assertEqual({"NELL": label, "ROSE": label}, load_cast(out)["alias_to_name"])

        # Cosmic Ray C23 (>256 parts exceeds CPython's small-int cache so `is` diverges from `==`).
        big_count = "-".join(["THOUSAND"] * 257)
        big_label = f"THE {big_count} OF US"
        self.assertEqual(["the", big_count.lower(), "of", "us"],
                         list(paul_cast_parsing._iter_group_tokens(big_label)))
        self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(big_label))

    def test_forbidden_alias_claims_do_not_carry_retry_disputes(self):
        from three_pass_generate import load_cast
        initial = [{"name": "ALICE", "aliases": ["CLARA"]}, {"name": "BOB", "aliases": []}]
        bad_group = {"name": "THE GUARDS", "aliases": ["EVE", "DORA"]}
        good_group = {"name": "THE GUARDS", "aliases": ["EVE"]}
        clara_payload = {"name": "CLARA", "aliases": ["NADIA"]}

        # Direct claim helpers: allowed_only filters forbidden owners and aliases without short-circuiting later items.
        self.assertEqual(
            {"clara": {"ALICE", "NARRATOR"}},
            paul_cast_names._get_alias_claimants({"clara": "ALICE"}, [("NARRATOR", "narrator", ["CLARA"])]),
        )
        self.assertEqual(
            {"clara": {"ALICE"}},
            paul_cast_names._get_alias_claimants(
                {"clara": "ALICE"}, [("NARRATOR", "narrator", ["CLARA"])], allowed_only=True),
        )
        self.assertEqual(
            {"thecrowd": {"ALICE"}, "clara": {"ALICE", "BOB"}},
            paul_cast_names._get_alias_claimants(
                {"thecrowd": "ALICE", "clara": "ALICE"},
                [("BOB", "bob", ["...", "BOB", "OLDKEY", "THE CROWD", "CLARA"])],
                contested={"oldkey"},
                allowed_only=True,
            ),
        )
        newly_all, _ = paul_cast_names._get_effective_alias_claims(
            {"clara": "ALICE"}, [("THE TWINS", "thetwins", ["CLARA"])])
        newly_allowed, _ = paul_cast_names._get_effective_alias_claims(
            {"clara": "ALICE"}, [("THE TWINS", "thetwins", ["CLARA"])], allowed_only=True)
        self.assertEqual(frozenset({"clara"}), newly_all)
        self.assertEqual(frozenset(), newly_allowed)

        # Direct _resolve_cast_window: forbidden owners and forbidden alias spellings never carry retry disputes.
        for owner in ("NARRATOR", "NARRATION", "UNKNOWN", "UN-KNOWN", "THE TWINS",
                      "EVERYONE", "THE CROWD", "LIO AND LEA", "ALICE/BOB"):
            with self.subTest(direct_forbidden_owner=owner):
                _, _, contested, refusal, retry_disputed = paul_cast_parts._resolve_cast_window(
                    initial, [{"name": owner, "aliases": ["CLARA"]}, bad_group], frozenset())
                self.assertEqual(frozenset({"clara"}), contested)
                self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, refusal)
                self.assertEqual(frozenset(), retry_disputed)

        crowd_initial = [{"name": "ALICE", "aliases": ["THECROWD", "CLARA"]}, {"name": "BOB", "aliases": []}]
        for spelling, expected_retry in (("THE CROWD", frozenset()), ("THE-CROWD", frozenset()),
                                         ("THECROWD", frozenset({"thecrowd"}))):
            with self.subTest(direct_alias_spelling=spelling):
                _, _, contested, refusal, retry_disputed = paul_cast_parts._resolve_cast_window(
                    crowd_initial, [{"name": "BOB", "aliases": [spelling]}, bad_group], frozenset())
                self.assertEqual(frozenset({"thecrowd"}), contested)
                self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, refusal)
                self.assertEqual(expected_retry, retry_disputed)
        _, _, _, _, mixed_retry = paul_cast_parts._resolve_cast_window(
            crowd_initial, [{"name": "BOB", "aliases": ["THE CROWD", "CLARA"]}, bad_group], frozenset())
        self.assertEqual(frozenset({"clara"}), mixed_retry)

        # Direct chained dispute: a forbidden root cannot cascade into a carried retry dispute on DORA.
        chain_initial = [{"name": "ALICE", "aliases": ["CLARA", "DORA"]}, {"name": "BOB", "aliases": []}]
        chain_group = {"name": "THE GUARDS", "aliases": ["EVE", "FAY"]}
        _, _, _, _, forbidden_chain_retry = paul_cast_parts._resolve_cast_window(
            chain_initial,
            [{"name": "NARRATOR", "aliases": ["CLARA"]}, {"name": "CLARA", "aliases": ["DORA"]}, chain_group],
            frozenset(),
        )
        self.assertEqual(frozenset(), forbidden_chain_retry)
        _, _, _, _, eligible_chain_retry = paul_cast_parts._resolve_cast_window(
            chain_initial,
            [{"name": "BOB", "aliases": ["CLARA"]}, {"name": "CLARA", "aliases": ["DORA"]}, chain_group],
            frozenset(),
        )
        self.assertEqual(frozenset({"clara", "dora"}), eligible_chain_retry)
        # Combined forbidden + eligible claim in the same discarded reply still carries the eligible dispute.
        for draft in (
            [{"name": "NARRATOR", "aliases": ["CLARA"]}, {"name": "BOB", "aliases": ["CLARA"]}, bad_group],
            [{"name": "BOB", "aliases": ["CLARA"]}, {"name": "NARRATOR", "aliases": ["CLARA"]}, bad_group],
        ):
            _, _, _, _, combo_retry = paul_cast_parts._resolve_cast_window(initial, draft, frozenset())
            self.assertEqual(frozenset({"clara"}), combo_retry)

        # End-to-end CLI + loader checks across list/mapping retries, ambiguous-row refusal, chains, and controls.
        parts = (
            "Then Alice, also called Clara, spoke. Bob came in.",
            "The Narrator spoke. The Twins waited. Everyone and Unknown listened. Lio and Lea met Alice/Bob. "
            "The Guards called Eve and Dora. Clara greeted Nadia.",
            "Then Clara called Nadia again.",
        )
        scenarios = (
            ("narrator_refused_list",
             [initial, [{"name": "NARRATOR", "aliases": ["CLARA"]}, bad_group],
              [clara_payload, good_group], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("narrator_refused_mapping",
             [initial, [{"name": "NARRATOR", "aliases": ["CLARA"]}, bad_group],
              {"CLARA": ["NADIA"], "THE GUARDS": ["EVE"]}, [clara_payload], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE"}, [1, 3, 1]),
            ("the_twins_refused_list",
             [initial, [{"name": "THE TWINS", "aliases": ["CLARA"]}, bad_group],
              [clara_payload, good_group], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("the_twins_refused_mapping",
             [initial, [{"name": "THE TWINS", "aliases": ["CLARA"]}, bad_group],
              {"CLARA": ["NADIA"], "THE GUARDS": ["EVE"]}, [clara_payload], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE"}, [1, 3, 1]),
            ("unknown_refused_list",
             [initial, [{"name": "UNKNOWN", "aliases": ["CLARA"]}, bad_group],
              [clara_payload, good_group], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("everyone_refused_list",
             [initial, [{"name": "EVERYONE", "aliases": ["CLARA"]}, bad_group],
              [clara_payload, good_group], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("ram_and_rem_refused_list",
             [initial, [{"name": "LIO AND LEA", "aliases": ["CLARA"]}, bad_group],
              [clara_payload, good_group], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("slash_group_refused_list",
             [initial, [{"name": "ALICE/BOB", "aliases": ["CLARA"]}, bad_group],
              [clara_payload, good_group], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("narrator_ambiguous_row_retry",
             [initial, [{"name": "NARRATOR", "aliases": ["CLARA"]}, clara_payload],
              [clara_payload], [clara_payload]],
             {"CLARA": "ALICE", "NADIA": "ALICE"}, [1, 2, 1]),
            ("bob_ambiguous_row_retry",
             [initial, [{"name": "BOB", "aliases": ["CLARA"]}, clara_payload],
              [clara_payload], [clara_payload]],
             {"NADIA": "CLARA"}, [1, 2, 1]),
            ("combined_narrator_and_bob",
             [initial, [{"name": "NARRATOR", "aliases": ["CLARA"]}, {"name": "BOB", "aliases": ["CLARA"]}, bad_group],
              [clara_payload, good_group], [clara_payload]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("bob_refused_list",
             [initial, [{"name": "BOB", "aliases": ["CLARA"]}, bad_group],
              [clara_payload, good_group], [clara_payload]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("bob_refused_mapping",
             [initial, [{"name": "BOB", "aliases": ["CLARA"]}, bad_group],
              {"CLARA": ["NADIA"], "THE GUARDS": ["EVE"]}, [clara_payload], [clara_payload]],
             {"NADIA": "CLARA"}, [1, 3, 1]),
            ("narrator_accepted_control",
             [initial, [{"name": "NARRATOR", "aliases": ["CLARA"]}, good_group], [clara_payload]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 1, 1]),
            ("the_twins_accepted_control",
             [initial, [{"name": "THE TWINS", "aliases": ["CLARA"]}, good_group], [clara_payload]],
             {"NADIA": "CLARA", "EVE": "THE GUARDS"}, [1, 1, 1]),
        )
        for tag, replies, expected_map, expected_attempts in scenarios:
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text("".join(part.ljust(218) + "\n\n" for part in parts), encoding="utf-8")
                client = Client(replies)
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, client, "--incremental", "--source-chars", "220")
                self.assertEqual((0, True), (code, out.exists()), tag)
                self.assertEqual(expected_map, load_cast(out)["alias_to_name"], tag)
                saved = json.loads(out.read_bytes())
                self.assertEqual(expected_attempts, [w["attempts"] for w in saved["provenance"]["windows"]], tag)

        # End-to-end forbidden alias spelling (THE CROWD) vs eligible spelling (THECROWD).
        crowd_parts = (
            "Then Alice, called Thecrowd, spoke. Bob came in.",
            "Then Bob met The Crowd and Thecrowd. The Guards called Eve and Dora. Thecrowd greeted Nadia.",
            "Then Thecrowd called Nadia again.",
        )
        crowd_first = [{"name": "ALICE", "aliases": ["THECROWD"]}, {"name": "BOB", "aliases": []}]
        crowd_clarify = {"name": "THECROWD", "aliases": ["NADIA"]}
        for tag, spelling, expected_map in (
            ("forbidden_alias_target", "THE CROWD",
             {"THECROWD": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}),
            ("eligible_alias_target", "THECROWD",
             {"NADIA": "THECROWD", "EVE": "THE GUARDS"}),
        ):
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text("".join(part.ljust(178) + "\n\n" for part in crowd_parts), encoding="utf-8")
                client = Client([crowd_first, [{"name": "BOB", "aliases": [spelling]}, bad_group],
                                 [crowd_clarify, good_group], [crowd_clarify]])
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, client, "--incremental", "--source-chars", "180")
                self.assertEqual((0, True), (code, out.exists()), tag)
                self.assertEqual(expected_map, load_cast(out)["alias_to_name"], tag)

    def test_forbidden_claims_neither_suppress_eligible_disputes_nor_leak_through_folded_owners(self):
        from three_pass_generate import load_cast
        bad_group = {"name": "THE GUARDS", "aliases": ["EVE", "FAY"]}
        good_group = {"name": "THE GUARDS", "aliases": ["EVE"]}

        # Direct _get_alias_claimants 4-tuple raw_owner vs resolved owner checks.
        self.assertEqual(
            {"clara": {"ALICE", "THECROWD"}},
            paul_cast_names._get_alias_claimants(
                {"clara": "ALICE"}, [("THECROWD", "thecrowd", ["CLARA"], "THE CROWD")], allowed_only=False),
        )
        self.assertEqual(
            {"clara": {"ALICE"}},
            paul_cast_names._get_alias_claimants(
                {"clara": "ALICE"}, [("THECROWD", "thecrowd", ["CLARA"], "THE CROWD")], allowed_only=True),
        )
        self.assertEqual(
            {"clara": {"ALICE"}},
            paul_cast_names._get_alias_claimants(
                {"clara": "ALICE"}, [("THE CROWD", "thecrowd", ["CLARA"], "THECROWD")], allowed_only=True),
        )
        self.assertEqual(
            {"clara": {"ALICE", "THECROWD"}},
            paul_cast_names._get_alias_claimants(
                {"clara": "ALICE"}, [("THECROWD", "thecrowd", ["CLARA"], "THECROWD")], allowed_only=True),
        )

        # Unrelated forbidden claim must not suppress a separate eligible downstream dispute.
        initial = [{"name": "ALICE", "aliases": ["CLARA", "DORA"]}, {"name": "BOB", "aliases": []}]
        for source, owner_row, expected_retry in (
            ("NARRATOR", True, frozenset({"dora"})),
            ("THE TWINS", True, frozenset({"dora"})),
            ("THE CROWD", True, frozenset({"dora"})),
            ("UNKNOWN", True, frozenset({"dora"})),
            (None, True, frozenset({"dora"})),
            ("BOB", True, frozenset({"clara", "dora"})),
            ("NARRATOR", False, frozenset()),
            ("THE TWINS", False, frozenset()),
            ("THE CROWD", False, frozenset()),
            (None, False, frozenset()),
            ("BOB", False, frozenset({"clara", "dora"})),
        ):
            with self.subTest(downstream_source=source, owner_row=owner_row):
                draft = [{"name": "CLARA", "aliases": ["DORA"]}, bad_group]
                if owner_row:
                    draft.insert(0, {"name": "ALICE", "aliases": []})
                if source is not None:
                    draft.insert(0, {"name": source, "aliases": ["CLARA"]})
                _, _, _, refusal, retry_disputed = paul_cast_parts._resolve_cast_window(initial, draft, frozenset())
                self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, refusal)
                self.assertEqual(expected_retry, retry_disputed)

        # Forbidden alias spelling alongside independent eligible dispute (THE CROWD vs THECROWD).
        spell_init = [{"name": "ALICE", "aliases": ["THECROWD", "DORA"]}, {"name": "BOB", "aliases": []}]
        for spelling, expected_retry in (
            ("THE CROWD", frozenset({"dora"})),
            ("THE-CROWD", frozenset({"dora"})),
            ("THECROWD", frozenset({"thecrowd", "dora"})),
        ):
            with self.subTest(alias_spelling_downstream=spelling):
                draft = [
                    {"name": "BOB", "aliases": [spelling]},
                    {"name": "ALICE", "aliases": []},
                    {"name": "THECROWD", "aliases": ["DORA"]},
                    bad_group,
                ]
                _, _, _, refusal, retry_disputed = paul_cast_parts._resolve_cast_window(spell_init, draft, frozenset())
                self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, refusal)
                self.assertEqual(expected_retry, retry_disputed)

        # Folded raw-protected owner onto established ordinary canonical, reverse-folded canonical,
        # folded prior alias, same-window folded canonical, and coupled separation/dispute fixed points.
        fold_old = [{"name": "ALICE", "aliases": ["CLARA", "DORA"]}, {"name": "THECROWD", "aliases": []}]
        for owner, expected_standalone, expected_downstream in (
            ("THE CROWD", frozenset(), frozenset({"dora"})),
            ("THE-CROWD", frozenset(), frozenset({"dora"})),
            ("THECROWD", frozenset({"clara"}), frozenset({"clara", "dora"})),
        ):
            with self.subTest(folded_owner=owner):
                _, _, _, refusal_s, retry_s = paul_cast_parts._resolve_cast_window(
                    fold_old, [{"name": owner, "aliases": ["CLARA"]}, bad_group], frozenset())
                self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, refusal_s)
                self.assertEqual(expected_standalone, retry_s)
                _, _, _, refusal_d, retry_d = paul_cast_parts._resolve_cast_window(
                    fold_old,
                    [{"name": owner, "aliases": ["CLARA"]}, {"name": "ALICE", "aliases": []},
                     {"name": "CLARA", "aliases": ["DORA"]}, bad_group],
                    frozenset(),
                )
                self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, refusal_d)
                self.assertEqual(expected_downstream, retry_d)

        rev_old = [{"name": "ALICE", "aliases": ["CLARA", "DORA"]}, {"name": "THE CROWD", "aliases": []}]
        _, _, _, _, rev_standalone = paul_cast_parts._resolve_cast_window(
            rev_old, [{"name": "THECROWD", "aliases": ["CLARA"]}, bad_group], frozenset())
        self.assertEqual(frozenset(), rev_standalone)
        _, _, _, _, rev_downstream = paul_cast_parts._resolve_cast_window(
            rev_old,
            [{"name": "THECROWD", "aliases": ["CLARA"]}, {"name": "ALICE", "aliases": []},
             {"name": "CLARA", "aliases": ["DORA"]}, bad_group],
            frozenset(),
        )
        self.assertEqual(frozenset({"dora"}), rev_downstream)

        prior_alias_old = [{"name": "ALICE", "aliases": ["THECROWD"]}, {"name": "BOB", "aliases": ["CLARA"]}]
        for owner, expected_retry in (("THE CROWD", frozenset()), ("THE-CROWD", frozenset()),
                                      ("THECROWD", frozenset({"clara"}))):
            with self.subTest(folded_prior_alias=owner):
                _, _, _, _, pa_retry = paul_cast_parts._resolve_cast_window(
                    prior_alias_old, [{"name": owner, "aliases": ["CLARA"]}, bad_group], frozenset())
                self.assertEqual(expected_retry, pa_retry)

        # Coupled separation & dispute fixed points (same-window, Attack 6, Attack 6b, Attack 7).
        _, _, _, _, sw_retry = paul_cast_parts._resolve_cast_window(
            [{"name": "ALICE", "aliases": ["CLARA", "DORA"]}],
            [{"name": "THE CROWD", "aliases": []}, {"name": "THECROWD", "aliases": ["CLARA"]},
             {"name": "ALICE", "aliases": []}, {"name": "CLARA", "aliases": ["DORA"]}, bad_group],
            frozenset(),
        )
        self.assertEqual(frozenset({"dora"}), sw_retry)
        _, _, _, _, coupled_sep_retry = paul_cast_parts._resolve_cast_window(
            [{"name": "ALICE", "aliases": ["THECROWD", "CLARA", "DORA"]}],
            [{"name": "THE CROWD", "aliases": []}, {"name": "THECROWD", "aliases": ["CLARA"]},
             {"name": "ALICE", "aliases": []}, {"name": "CLARA", "aliases": ["DORA"]}, bad_group],
            frozenset(),
        )
        self.assertEqual(frozenset({"dora"}), coupled_sep_retry)
        _, _, _, _, coupled_nonsep_retry = paul_cast_parts._resolve_cast_window(
            [{"name": "ALICE", "aliases": ["THECROWD"]}, {"name": "BOB", "aliases": ["CLARA", "DORA"]}],
            [{"name": "THE CROWD", "aliases": []}, {"name": "THECROWD", "aliases": ["CLARA"]},
             {"name": "BOB", "aliases": []}, {"name": "CLARA", "aliases": ["DORA"]}, bad_group],
            frozenset(),
        )
        self.assertEqual(frozenset({"clara", "dora"}), coupled_nonsep_retry)
        _, _, _, _, coupled_post_dispute_retry = paul_cast_parts._resolve_cast_window(
            [{"name": "ALICE", "aliases": ["THECROWD", "CLARA", "DORA"]}, {"name": "BOB", "aliases": []}],
            [{"name": "BOB", "aliases": ["THECROWD"]}, {"name": "THE CROWD", "aliases": []},
             {"name": "THECROWD", "aliases": ["CLARA"]}, {"name": "ALICE", "aliases": []},
             {"name": "CLARA", "aliases": ["DORA"]}, bad_group],
            frozenset(),
        )
        self.assertEqual(frozenset({"thecrowd", "dora"}), coupled_post_dispute_retry)

        # Preview pass keeps allowed_only=False (ambiguous-owner refusal preserved) and self-alias separation.
        _, _, amb_conflicts, amb_refusal, amb_retry = paul_cast_parts._resolve_cast_window(
            initial,
            [{"name": "NARRATOR", "aliases": ["CLARA"]}, {"name": "ALICE", "aliases": []},
             {"name": "CLARA", "aliases": ["NADIA"]}],
            frozenset(),
        )
        self.assertEqual(paul_cast_parsing._AMBIGUOUS_ROW_OWNER_REASON, amb_refusal)
        self.assertEqual(frozenset({"clara"}), amb_conflicts)
        self.assertEqual(frozenset(), amb_retry)

        self_merged, self_dropped, self_conflicts, self_refusal, self_retry = paul_cast_parts._resolve_cast_window(
            [{"name": "ALICE", "aliases": ["CLARA"]}],
            [{"name": "ALICE", "aliases": []}, {"name": "CLARA", "aliases": ["CLARA"]}],
            frozenset(),
        )
        self.assertIsNone(self_refusal)
        self.assertEqual(frozenset({"clara"}), self_conflicts)
        self.assertEqual(frozenset(), self_retry)
        self.assertEqual([("ALICE", ()), ("CLARA", ())], _rows_summary(self_merged))
        self.assertEqual([("CLARA", "ALICE", "more than one character claims it")], self_dropped)

        # End-to-end CLI + load_cast verification across downstream, folded, mapping retries, and carry-over.
        ds_parts = (
            "Alice, called Clara and Dora, spoke. Bob waited.",
            "Alice and Clara met Dora. The Narrator, The Twins, and The Crowd watched. "
            "Bob greeted Gio. The Guards met Eve and Fay.",
            "Dora met Gio. Alice waited.",
        )
        repaired_gio = [{"name": "DORA", "aliases": ["GIO"]}, good_group]
        ds_scenarios = (
            ("downstream_narrator_list",
             [initial,
              [{"name": "NARRATOR", "aliases": ["CLARA"]}, {"name": "ALICE", "aliases": []},
               {"name": "CLARA", "aliases": ["DORA"]}, bad_group],
              repaired_gio, [{"name": "DORA", "aliases": ["GIO"]}]],
             {"CLARA": "ALICE", "GIO": "DORA", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("downstream_twins_mapping",
             [initial,
              [{"name": "THE TWINS", "aliases": ["CLARA"]}, {"name": "ALICE", "aliases": []},
               {"name": "CLARA", "aliases": ["DORA"]}, bad_group],
              {"DORA": ["GIO"], "THE GUARDS": ["EVE"]},
              [{"name": "DORA", "aliases": ["GIO"]}], [{"name": "DORA", "aliases": ["GIO"]}]],
             {"CLARA": "ALICE", "GIO": "DORA"}, [1, 3, 1]),
            ("downstream_crowd_list",
             [initial,
              [{"name": "THE CROWD", "aliases": ["CLARA"]}, {"name": "ALICE", "aliases": []},
               {"name": "CLARA", "aliases": ["DORA"]}, bad_group],
              repaired_gio, [{"name": "DORA", "aliases": ["GIO"]}]],
             {"CLARA": "ALICE", "GIO": "DORA", "EVE": "THE GUARDS"}, [1, 2, 1]),
            ("multi_attempt_carryover",
             [initial,
              [{"name": "BOB", "aliases": ["CLARA"]}, bad_group],
              [{"name": "NARRATOR", "aliases": ["CLARA"]}, {"name": "CLARA", "aliases": ["DORA"]}, bad_group],
              repaired_gio, [{"name": "DORA", "aliases": ["GIO"]}]],
             {"CLARA": "ALICE", "GIO": "DORA", "EVE": "THE GUARDS"}, [1, 3, 1]),
        )
        for tag, replies, expected_map, expected_attempts in ds_scenarios:
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text("".join(part.ljust(218) + "\n\n" for part in ds_parts), encoding="utf-8")
                client = Client(replies)
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, client, "--incremental", "--source-chars", "220")
                self.assertEqual((0, True), (code, out.exists()), tag)
                self.assertEqual(expected_map, load_cast(out)["alias_to_name"], tag)
                saved = json.loads(out.read_bytes())
                self.assertEqual(expected_attempts, [w["attempts"] for w in saved["provenance"]["windows"]], tag)

        fold_cli_old = [{"name": "ALICE", "aliases": ["CLARA"]}, {"name": "THECROWD", "aliases": []}]
        fold_cli_parts = (
            "Alice, called Clara, spoke. Thecrowd waited.",
            "The Crowd, The-Crowd and Thecrowd waited. Clara met Nadia. The Guards met Eve and Fay.",
            "Clara greeted Nadia.",
        )
        for owner, expected_map in (
            ("THE CROWD", {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}),
            ("THE-CROWD", {"CLARA": "ALICE", "NADIA": "ALICE", "EVE": "THE GUARDS"}),
            ("THECROWD", {"NADIA": "CLARA", "EVE": "THE GUARDS"}),
        ):
            with self.subTest(cli_folded_owner=owner), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
                source.write_text("".join(part.ljust(178) + "\n\n" for part in fold_cli_parts), encoding="utf-8")
                client = Client([
                    fold_cli_old,
                    [{"name": owner, "aliases": ["CLARA"]}, bad_group],
                    [{"name": "CLARA", "aliases": ["NADIA"]}, good_group],
                    [{"name": "CLARA", "aliases": ["NADIA"]}],
                ])
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                    code = inc_fixtures.IncrementalCastTests.run_main(
                        self, source, out, client, "--incremental", "--source-chars", "180")
                self.assertEqual((0, True), (code, out.exists()), owner)
                self.assertEqual(expected_map, load_cast(out)["alias_to_name"], owner)


MAN, WOMAN, LEADER, MOTHER = (
    "A MAN IN THE CROWD", "A WOMAN IN THE CROWD", "THE LEADER OF THE GROUP", "THE MOTHER OF THE TWINS")
# Casts with a label that mentions a group, and what each one saves. A window has one reply: (name, aliases) rows, a
# dict for the name-to-aliases form, or a tuple with one reply for each attempt. ZEBEDEE isn't in the book. A label
# that ends in OF THE CHORUS is only in the first window.
GROUP_MENTION_CASTS = {
    # The build counts aliases in a row with a group or plural label. A label that mentions a group must not count.
    "a group row": ([[("THE CROWD", [MAN, WOMAN])]], {"THE CROWD": []}),
    "a group row with a name": ([[("THE TWINS", [MOTHER, "NORA"])]], {"THE TWINS": [], "NORA": []}),
    "a plural row with a name": ([[("THE GUARDS", [MAN, "NORA"])]], {"THE GUARDS": ["NORA"]}),
    "a plural row with a plural": ([[("THE GUARDS", [MAN, "THE SOLDIERS"])]], {"THE GUARDS": ["THE SOLDIERS"]}),
    "a plural row with one man": ([[("THE GUARDS", [MAN])]], {"THE GUARDS": []}),
    "a person with a plural": ([[("NORA", [MAN, "THE GUARDS"])]], {"NORA": ["THE GUARDS"]}),
    "a person with a later plural": ([[("NORA", [WOMAN])], [("NORA", ["THE GUARDS"])]], {"NORA": ["THE GUARDS"]}),
    "a label with a plural": ([[(MAN, ["THE GUARDS"])]], {MAN: []}),
    "a label with a group": ([[(MAN, ["THE CROWD", "TOM"])]], {MAN: ["TOM"]}),
    "each row has its own answer": (
        [[("THE GUARDS", [MAN, "NORA"]), ("IVO", [LEADER]), ("CLARA", [WOMAN, "THE TINKER"]), (MOTHER, ["DORA"])]],
        {"THE GUARDS": ["NORA"], "IVO": [LEADER], "CLARA": ["THE TINKER", WOMAN], MOTHER: ["DORA"]}),
    "two labels for one person": ([[("NORA", [WOMAN, LEADER])]], {"NORA": [WOMAN, LEADER]}),
    "one label spelled twice": ([[("NORA", [WOMAN, WOMAN + "."])]], {"NORA": [WOMAN]}),
    "one label listed twice in a label's row": ([[(LEADER, [WOMAN, WOMAN])]], {LEADER: [WOMAN]}),
    # A name that isn't in the book gives its row to its only other name.
    "a name that is not in the book": ([[("ZEBEDEE", [MAN, "TOM"])]], {"TOM": []}),
    "a claim from a name that is not in the book": ([[("ZEBEDEE", [WOMAN]), ("NORA", [WOMAN])]], {"NORA": [WOMAN]}),
    # Any doubt about who the label is keeps the characters apart.
    "two claims": ([[("NORA", [WOMAN]), ("CLARA", [WOMAN])]], {"NORA": [], "CLARA": []}),
    "the narrator claims it too": ([[("NARRATOR", [MAN]), ("TOM", [MAN])]], {"NARRATOR": [], "TOM": []}),
    "a later claim": ([[("NORA", [WOMAN])], [("CLARA", [WOMAN])]], {"NORA": [], "CLARA": []}),
    "a later claim on the row's own label": ([[(MAN, ["TOM"])], [("TOM", []), ("CLARA", [MAN])]],
                                             {MAN: [], "TOM": [], "CLARA": []}),
    "a later claim and a row": (
        [[("NORA", [MAN])], [("IVO", [MAN]), (MAN, ["TOM"])]], {"NORA": [], "IVO": [], MAN: ["TOM"]}),
    "a later owner": ([[(MAN, ["TOM"])], [("IVO", ["TOM"])]], {MAN: [], "IVO": ["TOM"]}),
    "one reply lists both": ([[("NORA", [WOMAN]), (WOMAN, [])]], {"NORA": [], WOMAN: []}),
    "a later reply lists both": ([[("NORA", [WOMAN])], [("NORA", []), (WOMAN, [])]], {"NORA": [], WOMAN: []}),
    "a later reply lists both and a third": (
        [[("NORA", [WOMAN])], [("NORA", []), ("TOM", []), (WOMAN, [])]], {"NORA": [], "TOM": [], WOMAN: []}),
    "a later reply lists both by another name": (
        [[("NORA", [WOMAN, "MRS. SMITH"])], [("MRS. SMITH", []), (WOMAN, [])]], {"NORA": ["MRS. SMITH"], WOMAN: []}),
    "a later reply lists both, but one is not in its window": (
        [[("NORA", ["THE LEADER OF THE CHORUS"])], [("NORA", []), ("THE LEADER OF THE CHORUS", [])]], {"NORA": []}),
    "a middle reply lists both": ([[("NORA", [WOMAN])], [("NORA", []), (WOMAN, [])], [("TOM", [])]],
                                  {"NORA": [], WOMAN: [], "TOM": []}),
    "an earlier row": ([[(WOMAN, [])], [("NORA", [WOMAN])]], {WOMAN: [], "NORA": []}),
    # A later window doesn't know about the alias, so the label or the name gets a row of its own.
    # Two scenes can use one label for two people. No reply says that Clara is Nora. But nobody's name is lost (#3798).
    "a later row for the label": ([[("NORA", [WOMAN])], [(WOMAN, ["CLARA"])]], {"NORA": [WOMAN], "CLARA": []}),
    "two rows with one label": ([[(MAN, ["TOM"]), (MAN, ["IVO"])]], {MAN: ["TOM"], "IVO": []}),
    "two windows with one label": ([[(MAN, ["TOM"])], [(MAN, ["IVO"])]], {MAN: ["TOM"], "IVO": []}),
    "two people with one label and rows": ([[("TOM", [MAN]), ("IVO", [])], [(MAN, ["IVO"])]], {"TOM": [MAN], "IVO": []}),
    "a later reply names both": ([[("NORA", [WOMAN])], [(WOMAN, ["NORA", "CLARA"])]], {"NORA": [WOMAN, "CLARA"]}),
    "a later row for the name": ([[(MOTHER, ["MRS. SMITH", "CLARA"])], [("CLARA", ["DORA"])]],
                                 {"CLARA": ["DORA", MOTHER, "MRS. SMITH"]}),
    "a later row for the first name": ([[(MOTHER, ["CLARA", "MRS. SMITH"])], [("CLARA", ["DORA"])]],
                                       {"CLARA": ["DORA", MOTHER, "MRS. SMITH"]}),
    "later rows for two names": ([[(MOTHER, ["MRS. SMITH", "CLARA"])], [("CLARA", [])], [("MRS. SMITH", [])]],
                                 {"MRS. SMITH": [MOTHER], "CLARA": []}),
    "a later claim by the same person": ([[("NORA", [WOMAN, LEADER])], [(LEADER, [WOMAN])]], {"NORA": [LEADER, WOMAN]}),
    "a chain that ends with both": ([[("NORA", [WOMAN])], [(WOMAN, [LEADER])], [("NORA", []), (LEADER, [])]],
                                    {"NORA": [WOMAN], LEADER: []}),
    "a run-together spelling of a group": ([[(MAN, ["THE REST OF THECROWD"])], [("THE REST OF THE CROWD", [])]],
                                           {MAN: [], "THE REST OF THE CROWD": []}),
    # Two more places where the build would count or dispute the label.
    "a later name-to-aliases reply": ([[("NORA", [WOMAN])], {"NORA": ["CLARA"], "TOM": []}],
                                      {"NORA": ["CLARA", WOMAN], "TOM": []}),
    "a claim in a refused reply": (
        [[("NORA", ["TOM"])], ([(MAN, ["TOM"]), ("THE GUARDS", ["IVO", "CLARA"])], [("TOM", [])])], {"NORA": ["TOM"]}),
    "a claim in a refused reply, run-together spelling": (
        [[("NORA", ["TOM"])], ([(MAN, []), ("A MAN INTHECROWD", ["TOM"]), ("TOM", ["NORA"])], [("TOM", [])])],
        {"NORA": ["TOM"]}),
    "a claim in a refused reply, earlier run-together spelling": (
        [[("A MAN INTHECROWD", []), ("NORA", ["TOM"])], ([("TOM", ["IVO"]), (MAN, ["TOM"])], [("TOM", [])])],
        {"A MAN INTHECROWD": [], "NORA": ["TOM"]}),
}


class OnePersonGroupMentionCastTests(unittest.TestCase):
    """A cast keeps the aliases of one person whose label mentions a group (#3576)."""

    def load_aliases(self, label, aliases):
        from three_pass_generate import load_cast
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cast.json"
            path.write_text(json.dumps({"cast": [{"name": label, "aliases": aliases}]}), encoding="utf-8")
            return load_cast(path)["alias_to_name"]

    def build_cast(self, label, aliases, mode):
        """Run the cast command on one scripted reply. Return the exit code, the request count and the saved aliases."""
        from three_pass_generate import load_cast
        rows = [{"name": label, "aliases": aliases}, {"name": "CLARA", "aliases": []}]
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text(" ".join(f"{name} spoke." for name in (label, *aliases, "CLARA")), encoding="utf-8")
            client = Client([rows])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(self, source, out, client, mode)
            return code, len(client.requests), load_cast(out)["alias_to_name"] if out.exists() else None

    def build_windows(self, windows, mode="--incremental"):
        """Run the cast command with the replies of each window. A window's last reply repeats if the build asks again.
        Return the exit code, the prompts, the saved cast and the reported drops."""
        from three_pass_generate import load_cast
        attempts = [list(window) if isinstance(window, tuple) else [window] for window in windows]
        replies = [[reply if isinstance(reply, dict)
                    else [{"name": name, "aliases": aliases} for name, aliases in reply] for reply in window]
                   for window in attempts]
        rows = [row for window in attempts for reply in window
                for row in (reply.items() if isinstance(reply, dict) else reply)]
        labels = dict.fromkeys(label for name, aliases in rows for label in (name, *aliases) if label != "ZEBEDEE")
        parts = [f"Window {index}. " + " ".join(
            f"{label} spoke." if not index or not label.endswith("OF THE CHORUS") else "." * len(f"{label} spoke.")
            for label in labels) + "\n\n" for index in range(len(windows))]
        client = Client([])

        def answer(_):
            window = replies[int(client.requests[-1]["messages"][0]["content"].rsplit("Window ", 1)[1][0])]
            client.replies = iter([window.pop(0) if len(window) > 1 else window[0]])

        client.action = answer
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            source.write_text("".join(parts), encoding="utf-8")
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, mode, "--source-chars", str(len(parts[0])))
            data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"cast": [], "provenance": {}}
            if data["cast"]:
                load_cast(out)      # The next step must accept the file.
        return (code, [request["messages"][0]["content"] for request in client.requests],
                {row["name"]: row["aliases"] for row in data["cast"]},
                [tuple(row.values()) for row in data["provenance"].get("dropped_aliases", [])])

    def build_windows_before_3576(self, *args):
        with patch_family([speaker_identity, luke_group_labels], "is_group_speaker_head", is_group_before_3576):
            return self.build_windows(*args)

    def assert_aliases_kept(self, label, aliases):
        kept = dict.fromkeys(aliases, label)
        with self.subTest(kept=label, aliases=aliases):
            self.assertEqual(kept, self.load_aliases(label, aliases))
            for mode in ("--no-incremental", "--incremental"):
                self.assertEqual((0, 1, kept), self.build_cast(label, aliases, mode), mode)

    def assert_aliases_refused(self, label, aliases):
        """A cast file with the aliases doesn't load. The cast command saves the cast without them."""
        with self.subTest(refused=label, aliases=aliases):
            with self.assertRaisesRegex(ValueError, "protected cast alias"):
                self.load_aliases(label, aliases)
            for mode in ("--no-incremental", "--incremental"):
                self.assertEqual((0, 1, {}), self.build_cast(label, aliases, mode), mode)

    def test_both_issue_labels_keep_one_and_two_aliases(self):
        for label in ("THE MOTHER OF THE TWINS", "A MAN IN THE CROWD"):
            self.assert_aliases_kept(label, ["NORA"])
            self.assert_aliases_kept(label, ["NORA", "IVO"])
            self.assert_aliases_kept("NORA", [label])

    def test_doubtful_labels_save_the_cast_without_their_aliases(self):
        for label in ("THE REST OF THE CROWD", "EVERY MEMBER OF THE GROUP", "EACH OF THE TWINS",
                      "THE SOPRANOS IN THE CHORUS", "THE MOTHER OF ALICE AND BOB", "THE WOMAN IN BLACK AND WHITE",
                      "ALICE AND BOB'S MOTHER", "JANE BANKS IN THE CROWD", "HERCULES IN THE CROWD",
                      "DR. ELEANOR KNIGHTS IN THE CROWD"):
            self.assert_aliases_refused(label, ["NORA"])
            self.assert_aliases_refused(label, ["NORA", "IVO"])
            self.assert_aliases_refused("NORA", [label])

    def test_names_that_resemble_plurals_keep_both_aliases(self):
        for label in ("ELEANOR KNIGHTS", "JOHN PANEL", "HERBERT SCORE OF LEEDS"):
            self.assert_aliases_kept(label, ["NORA", "IVO"])

    def test_every_cast_saves_the_aliases_that_nothing_disputes(self):
        for reason, (windows, cast) in GROUP_MENTION_CASTS.items():
            for mode in ("--no-incremental", "--incremental") if len(windows) == 1 else ("--incremental",):
                with self.subTest(reason=reason, mode=mode):
                    code, prompts, saved, _ = self.build_windows(windows, mode)
                    self.assertEqual((0, cast), (code, saved))
                    self.assertEqual(prompts, self.build_windows_before_3576(windows, mode)[1])

    def test_no_random_cast_fails_or_loses_anybody(self):
        rng = random.Random(3576)
        labels = [MAN, WOMAN, LEADER, MOTHER, "A MAN INTHECROWD", "THE CROWD", "THE GUARDS", "THE SOLDIERS", "NARRATOR",
                  "NORA", "IVO", "TOM", "CLARA", "ZEBEDEE"]
        failed = joined = 0
        for number in range(80):
            pool = rng.sample(labels, 6)
            windows = [[(name, [alias for alias in rng.sample(pool, rng.randrange(4)) if alias != name])
                        for name in rng.sample(pool, rng.randint(1, 4))] for _ in range(rng.randint(1, 3))]
            with self.subTest(number=number, windows=windows):
                code, prompts, saved, _ = self.build_windows(windows)
                code_before, prompts_before, saved_before, _ = self.build_windows_before_3576(windows)
                self.assertEqual((code_before, prompts_before), (code, prompts))
                people = [{name, *aliases} for name, aliases in saved.items()]
                for name, aliases in saved_before.items():
                    self.assertTrue(any({name, *aliases} <= person for person in people), (name, aliases, saved))
                failed += code != 0
                joined += saved != saved_before
        self.assertGreater(failed, 2)
        self.assertGreater(joined, 20)

    def test_the_drop_report_has_only_the_aliases_that_stay_out(self):
        reason, singer = "narration, UNKNOWN and groups stay separate speakers", "THE LEADER OF THE CHORUS"
        for windows, saved, dropped in (
                ([[("NORA", [WOMAN, "THE CROWD"]), ("THE GUARDS", [MAN])], [("NORA", [WOMAN])]],
                 {"NORA": [WOMAN], "THE GUARDS": []}, [("THE CROWD", "NORA", reason), (MAN, "THE GUARDS", reason)]),
                ([[("NORA", [WOMAN]), ("CLARA", [WOMAN])]], {"NORA": [], "CLARA": []},
                 [(WOMAN, "NORA", reason), (WOMAN, "CLARA", reason)]),
                ([[("ZEBEDEE", [WOMAN]), ("NORA", [WOMAN])]], {"NORA": [WOMAN]},
                 [(WOMAN, "ZEBEDEE", "its character's name is not attested")]),
                # A later reply says the same the other way round, or in a window that doesn't have the label.
                ([[("CLARA", [WOMAN])], [(WOMAN, ["CLARA"])]], {"CLARA": [WOMAN]}, []),
                ([[("NORA", [singer])], [("NORA", [singer])]], {"NORA": [singer]}, []),
                # The build kept both names out of the label's row. Then the label moved to Tom, who has Ivo.
                ([[(MAN, ["TOM", "IVO"])], [("TOM", ["IVO"])]], {"TOM": ["IVO", MAN]}, [])):
            with self.subTest(windows=windows):
                self.assertEqual((saved, dropped), self.build_windows(windows)[2:])

    def test_a_label_that_is_not_in_the_book_stays_out(self):
        cast, *_ = paul_cast_parts._finalize_whole_book_cast([{"name": "NORA", "aliases": [WOMAN]}], "Nora spoke.")
        self.assertEqual([{"name": "NORA", "aliases": []}], cast)

    def test_the_last_step_changes_only_what_it_returns(self):
        cast = [{"name": "NORA", "aliases": ["MRS. SMITH"]}, {"name": WOMAN, "aliases": []}]
        dropped = [(WOMAN, "NORA", "narration, UNKNOWN and groups stay separate speakers")]
        before = json.dumps([cast, dropped])
        self.assertEqual(([{"name": "NORA", "aliases": ["MRS. SMITH", WOMAN]}], []),
                         cast_list.get_cast_with_held_aliases(cast, dropped))
        self.assertEqual(before, json.dumps([cast, dropped]))
        # An alias that one window didn't have and a later one did. The build keeps the record, so this step does too.
        cast, dropped = [{"name": "NORA", "aliases": ["IVO"]}], [("IVO", "NORA", "not attested in source text")]
        self.assertEqual((cast, dropped), cast_list.get_cast_with_held_aliases(cast, dropped))
        # Two windows spelled the alias differently. It keeps the spelling that is in the text of its window.
        dropped = [("A WOMAN INTHECROWD", "NORA", "not attested in source text"),
                   (WOMAN, "NORA", "narration, UNKNOWN and groups stay separate speakers")]
        self.assertEqual(([{"name": "NORA", "aliases": [WOMAN]}], []),
                         cast_list.get_cast_with_held_aliases([{"name": "NORA", "aliases": []}], dropped))

    def test_the_cast_row_rule_answers_as_it_did_before(self):
        labels = [*ONE_PERSON_LABELS, *(label for group in KEPT_GROUP_LABELS.values() for label in group)]
        now = {label: paul_cast_parsing._is_cast_group_or_plural_label(label) for label in labels}
        with patch_family([speaker_identity, luke_group_labels], "is_group_speaker_head", is_group_before_3576):
            before = {label: paul_cast_parsing._is_cast_group_or_plural_label(label) for label in labels}
        self.assertEqual(before, now)
        self.assertEqual({True, False}, set(now.values()))

    def test_the_label_rule_knows_the_cast_prepositions(self):
        words = {word.lower() for word, kind in luke_group_labels._LABEL_WORD_CLASSES.items() if kind == "P"}
        self.assertEqual(paul_cast_parsing._GROUP_PREPOSITIONS - {"with", "by"}, words)

    def test_the_label_rule_knows_the_cast_numbers(self):
        units, tens = paul_cast_parsing._GROUP_CARDINAL_UNITS, paul_cast_parsing._GROUP_CARDINAL_TENS
        words = {*units, *tens, *paul_cast_parsing._GROUP_CARDINAL_SCALES, *paul_cast_parsing._GROUP_PLURAL_DETERMINERS,
                 *(f"{ten}-{unit}" for ten in tens for unit, value in units.items() if 1 <= value <= 9)}
        self.assertEqual({"one"}, {
            word for word in words if luke_group_labels._get_label_word_class(word.upper()) != "-"})


if __name__ == "__main__":
    unittest.main()
