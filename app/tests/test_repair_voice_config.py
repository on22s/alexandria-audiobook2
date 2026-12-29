"""Tests for the voice-config split repair.

This script rewrites a file the user hand-tunes through the UI, so every way it
could quietly pick the wrong voice is worth a test. The bug it repairs was
itself silent: eight characters in the live book cast in two voices, invisible
because both spellings resolved exactly through `voice_config.get(speaker)`.

  case-insensitive canon    'VUNARO' was in the alias map and resolved; 'Vunaro'
                            was not. Case-sensitive matching is the whole
                            reason the split existed.
  same-voice not flagged    Two spellings sharing a voice are harmless.
                            Reporting them would bury the ones that matter.
  type outranks lines       Ranking by line count first gave TIBBO an
                            auto-created custom voice over a character LoRA on
                            a 1-vs-0 count.
  disputed surfaced         Where the two rules disagree the answer is
                            arguable and must be visible, not silent.
  losers keep their keys    The script still refers to characters by their
                            original spelling. Deleting a key would send those
                            lines to a fallback - a wrong voice traded for none.
  no mutation of input      Rule 17: apply_merges returns a new dict rather
                            than editing the config it was handed.
"""
import os
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401 - installs the shared profile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from repair_voice_config import (apply_merges, canonical, find_splits,
                                 voice_signature)
import repair_voice_config

LORA = {"type": "lora", "voice": "Ryan", "seed": "-1",
        "adapter_id": "husky_tenor_30s_m_fantasy"}
LORA_OTHER = {"type": "lora", "voice": "Ryan", "seed": "-1",
              "adapter_id": "breathy_alto_50s_f_fantasy"}
CUSTOM = {"type": "custom", "voice": "Aiden", "seed": "-1"}
DESIGN = {"type": "design", "voice": "Ryan", "seed": "-1"}
CLONE = {"type": "clone", "voice": "Ryan", "seed": "-1"}


class EnsembleRepairTests(unittest.TestCase):
    def test_deliberate_ensemble_survives_automatic_custom_with_more_lines(self):
        config = {'Alice': {'type': 'ensemble', 'members': ['ONE', 'TWO']},
                  'ALICE': dict(CUSTOM), 'ONE': dict(CUSTOM), 'TWO': dict(LORA)}
        before = json.dumps(config, sort_keys=True)
        splits = find_splits(config, {}, {'Alice': 5, 'ALICE': 10})
        self.assertEqual('Alice', splits[0]['winner'])
        self.assertFalse(splits[0]['ambiguous'])
        merged = apply_merges(config, splits)
        self.assertEqual(['ONE', 'TWO'], merged['ALICE']['members'])
        self.assertEqual('ensemble', merged['ALICE']['type'])
        self.assertEqual(before, json.dumps(config, sort_keys=True))

    def test_distinct_ensemble_members_are_ambiguous_and_require_override(self):
        config = {'Alice': {'type': 'ensemble', 'members': ['ONE', 'TWO']},
                  'ALICE': {'type': 'ensemble', 'members': ['ONE', 'THREE']}}
        splits = find_splits(config, {}, {'Alice': 5, 'ALICE': 10})
        self.assertEqual(1, len(splits))
        self.assertTrue(splits[0]['ambiguous'])
        self.assertEqual(config, apply_merges(config, splits))
        forced = apply_merges(config, splits, force_ambiguous=True)
        self.assertEqual(['ONE', 'THREE'], forced['Alice']['members'])
        self.assertEqual(['ONE', 'TWO'], config['Alice']['members'])

    def test_ensemble_and_other_top_deliberate_voice_are_ambiguous(self):
        config = {'Alice': {'type': 'ensemble', 'members': ['ONE', 'TWO']},
                  'ALICE': dict(CLONE)}
        splits = find_splits(config, {}, {'ALICE': 10})
        self.assertTrue(splits[0]['ambiguous'])
        self.assertEqual(config, apply_merges(config, splits))

    def test_identical_ensembles_remain_harmless_duplicates(self):
        config = {'Alice': {'type': 'ensemble', 'members': ['ONE', 'TWO']},
                  'ALICE': {'type': 'ensemble', 'members': ['ONE', 'TWO']}}
        self.assertEqual([], find_splits(config, {}, {}))


class TestCanonical(unittest.TestCase):

    def test_alias_map_is_case_insensitive(self):
        # The live bug: the map held 'VUNARO' and the script said 'Vunaro'.
        aliases = {"VUNARO": "VENTARI VUNARO"}
        self.assertEqual(canonical("Vunaro", aliases), "VENTARI VUNARO")
        self.assertEqual(canonical("VUNARO", aliases), "VENTARI VUNARO")

    def test_unmapped_name_folds_to_upper(self):
        self.assertEqual(canonical("Anastasia", {}), "ANASTASIA")
        self.assertEqual(canonical("ANASTASIA", {}), "ANASTASIA")

    def test_empty_and_missing_are_safe(self):
        self.assertEqual(canonical("", {}), "")
        self.assertEqual(canonical(None, None), "")

    def test_legacy_chain_through_the_fold_resolves_like_main(self):
        # F2 (#2464 r4): the folded-only index stopped at the intermediate
        # spelling. The shared main-key-first order follows the chain to BOB as
        # main did, and the documented JOSE/ALICE chain still reads one main-key
        # hop, exactly as main.
        chain = {"JOSE": "JOS\u00c9", "JOS\u00c9": "BOB"}
        self.assertEqual("BOB", canonical("JOS\u00c9", chain))
        self.assertEqual("JOS\u00c9", canonical("JOSE", chain))
        legacy = {"JOS\u00c9": "JOSE", "JOSE": "ALICE"}
        self.assertEqual("JOSE", canonical("JOS\u00c9", legacy))
        self.assertEqual("ALICE", canonical("JOSE", legacy))
        # A spelling only the fold links now follows the fold edge; main had no
        # match and returned the name itself.
        self.assertEqual("BOB", canonical("JOSE", {"JOS\u00c9": "BOB"}))
        # A target spelling main's key finds is its own answer, not a source to
        # follow: canonical() returns the query's uppercase form, never the
        # target's differently punctuated spelling (r6).
        self.assertEqual("MR HOLMES",
                         canonical("MR HOLMES", {"ALICE": "MR. HOLMES"}))


class TestSeedComparison(unittest.TestCase):
    @given(seed=st.integers(min_value=-1, max_value=2**64 - 1))
    @example(seed=7)
    @example(seed=-1)
    @example(seed=0)
    def test_clone_split_depends_on_seed_value(self, seed):
        clone = dict(CLONE, ref_audio="pip.wav")
        forms = [str(seed), f" {seed} "]
        if seed >= 0:
            forms.extend([f"+{seed}", f"00{seed}"])
        if seed == 0:
            forms.append("-0")
        for text in forms:
            config = {"Pip": dict(clone, seed=seed), "PIP": dict(clone, seed=text)}
            self.assertEqual([], find_splits(config, {}, {}))
            self.assertEqual(text, config["PIP"]["seed"])
        different = {"Pip": dict(clone, seed=seed), "PIP": dict(clone, seed=str(seed + 1))}
        self.assertTrue(find_splits(different, {}, {})[0]["ambiguous"])

    def test_missing_seed_is_distinct_from_an_explicit_seed(self):
        self.assertIsNone(voice_signature({"type": "clone"})[3])
        for seed in (-1, "-1", None):
            with self.subTest(seed=seed):
                config = {"Pip": {"type": "clone"}, "PIP": {"type": "clone", "seed": seed}}
                splits = find_splits(config, {}, {})
                self.assertEqual(1, len(splits))
                self.assertTrue(splits[0]["ambiguous"])

    def test_different_or_invalid_seeds_remain_distinct(self):
        for left, right in ((7, 8), (1, True), (0, False), (7, None), (7, "abc"),
                            (7, 7.0), (7, 7.9), (7, "7.0"), (7.0, "7.0"), (-1, ""), (-1, " "),
                            ("abc", "xyz"), (None, "null"), (None, "None"), (True, "true"),
                            (True, "True"), (7, [7]), ([7], "[7]"),
                            ({"a": 1}, {"a": True}), (7, "9" * 5000)):
            with self.subTest(left=left, right=right):
                config = {"Pip": dict(CLONE, seed=left), "PIP": dict(CLONE, seed=right)}
                splits = find_splits(config, {}, {})
                self.assertEqual(1, len(splits))
                self.assertTrue(splits[0]["ambiguous"])
                self.assertEqual(json.dumps(config), json.dumps(apply_merges(config, splits)))

    def test_invalid_dict_seed_ignores_key_order(self):
        config = {"Pip": dict(CLONE, seed={"a": 1, "b": 2}),
                  "PIP": dict(CLONE, seed={"b": 2, "a": 1})}
        self.assertEqual([], find_splits(config, {}, {}))

    def test_custom_invalid_bool_or_float_seed_does_not_outrank_valid_seed(self):
        for invalid in (True, False, 7.0, 7.9):
            with self.subTest(vs_unseeded=invalid):
                config = {"Pip": dict(CUSTOM, seed=invalid), "PIP": dict(CUSTOM, seed=-1)}
                splits = find_splits(config, {}, {"Pip": 1, "PIP": 50})
                self.assertEqual(1, len(splits))
                self.assertEqual("PIP", splits[0]["winner"])
                self.assertFalse(splits[0]["ambiguous"])
                self.assertFalse(splits[0]["disputed"])
                self.assertEqual(-1, apply_merges(config, splits)["Pip"]["seed"])
        for valid, invalid in ((1, True), (0, False), (7, 7.0), (7, 7.9)):
            with self.subTest(valid=valid, invalid=invalid):
                config = {"Pip": dict(CUSTOM, seed=valid), "PIP": dict(CUSTOM, seed=invalid)}
                splits = find_splits(config, {}, {"Pip": 1, "PIP": 50})
                self.assertEqual(1, len(splits))
                self.assertEqual("Pip", splits[0]["winner"])
                self.assertFalse(splits[0]["ambiguous"])
                self.assertTrue(splits[0]["disputed"])
                self.assertEqual(valid, apply_merges(config, splits)["PIP"]["seed"])
        three_way_bad = {"Pip": dict(CUSTOM, seed=1), "PIP": dict(CUSTOM, seed=True),
                         "pip": dict(CUSTOM, seed=-1)}
        bad_splits = find_splits(three_way_bad, {}, {"Pip": 1, "PIP": 5, "pip": 10})
        self.assertEqual("Pip", bad_splits[0]["winner"])
        self.assertFalse(bad_splits[0]["ambiguous"])
        three_way_equiv = {"Pip": dict(CUSTOM, seed=7), "PIP": dict(CUSTOM, seed="7"),
                           "pip": dict(CUSTOM, seed=-1)}
        equiv_splits = find_splits(three_way_equiv, {}, {"Pip": 1, "PIP": 5, "pip": 10})
        self.assertEqual("PIP", equiv_splits[0]["winner"])
        self.assertFalse(equiv_splits[0]["ambiguous"])

    def test_apply_leaves_equivalent_seeds_and_file_bytes_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "voices.json")
            clone = dict(CLONE, ref_audio="pip.wav")
            original = json.dumps({"Pip": dict(clone, seed=7), "PIP": dict(clone, seed="7")}).encode()
            path.write_bytes(original)
            argv = ["repair_voice_config.py", "--config", str(path), "--apply",
                    "--aliases", str(path.with_name("aliases.json")), "--script", str(path.with_name("script.json"))]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as output:
                repair_voice_config.main()
            self.assertIn("Nothing to repair", output.getvalue())
            self.assertEqual(original, path.read_bytes())
            self.assertEqual([], list(path.parent.glob("voices.json.bak-*")))


class TestFindSplits(unittest.TestCase):

    def test_same_voice_under_two_spellings_is_not_a_split(self):
        # Vunaro is duplicated but both point at one voice - not a defect.
        config = {"Vunaro": dict(LORA), "VENTARI VUNARO": dict(LORA)}
        aliases = {"VUNARO": "VENTARI VUNARO"}
        self.assertEqual(find_splits(config, aliases, {}), [])

    def test_legacy_chain_through_the_fold_reports_mains_voice_split(self):
        # F2 (#2464 r4): a config keyed JOSÉ and BOB is one character through
        # {"JOSE": "JOSÉ", "JOSÉ": "BOB"}. Main reported the voice split; the
        # folded-only lookup hid it.
        aliases = {"JOSE": "JOS\u00c9", "JOS\u00c9": "BOB"}
        config = {"JOS\u00c9": dict(LORA), "BOB": dict(CUSTOM)}
        splits = find_splits(config, aliases, {"JOS\u00c9": 1, "BOB": 4})
        self.assertEqual(1, len(splits), splits)
        self.assertEqual("BOB", splits[0]["canonical"])
        self.assertEqual({"JOS\u00c9", "BOB"}, set(splits[0]["keys"]))
        self.assertEqual("JOS\u00c9", splits[0]["winner"])

    def test_different_voices_under_two_spellings_is_a_split(self):
        config = {"Anastasia": dict(LORA), "ANASTASIA": dict(CUSTOM)}
        splits = find_splits(config, {}, {"Anastasia": 68, "ANASTASIA": 2})
        self.assertEqual(len(splits), 1)
        self.assertEqual(splits[0]["canonical"], "ANASTASIA")
        self.assertEqual(splits[0]["winner"], "Anastasia")

    def test_voice_type_outranks_line_count(self):
        # TIBBO: the LoRA has zero lines and must still win.
        config = {"Tibbo": dict(LORA), "TIBBO": dict(CUSTOM)}
        splits = find_splits(config, {}, {"TIBBO": 1, "Tibbo": 0})
        self.assertEqual(splits[0]["winner"], "Tibbo")

    def test_clone_outranks_custom(self):
        config = {"New Voice": dict(CLONE), "NEW VOICE": dict(CUSTOM)}
        splits = find_splits(config, {}, {"NEW VOICE": 1, "New Voice": 0})
        self.assertEqual(splits[0]["winner"], "New Voice")

    def test_disagreement_between_rules_is_flagged(self):
        config = {"Man 2": dict(DESIGN), "MAN 2": dict(CUSTOM)}
        splits = find_splits(config, {}, {"MAN 2": 8, "Man 2": 4})
        self.assertEqual(splits[0]["winner"], "Man 2")
        self.assertTrue(splits[0]["disputed"])
        self.assertIn("more lines", splits[0]["reason"])

    def test_agreement_is_not_flagged_disputed(self):
        config = {"Anastasia": dict(LORA), "ANASTASIA": dict(CUSTOM)}
        splits = find_splits(config, {}, {"Anastasia": 68, "ANASTASIA": 2})
        self.assertFalse(splits[0]["disputed"])

    def test_line_count_breaks_ties_within_a_type(self):
        config = {"Man A": dict(CUSTOM), "MAN A": dict(CUSTOM)}
        # Same type but different voices, so still a split.
        config["MAN A"] = {"type": "custom", "voice": "Zed", "seed": "-1"}
        splits = find_splits(config, {}, {"MAN A": 9, "Man A": 1})
        self.assertEqual(splits[0]["winner"], "MAN A")

    def test_non_dict_entries_are_ignored(self):
        # Older configs stored a bare voice name; it must not crash the scan.
        config = {"Legacy": "Ryan", "Anastasia": dict(LORA),
                  "ANASTASIA": dict(CUSTOM)}
        splits = find_splits(config, {}, {})
        self.assertEqual([s["canonical"] for s in splits], ["ANASTASIA"])

    def test_distinct_indic_names_are_not_a_split(self):
        # `राम` and `रमा` differ only in a vowel sign. The old identity key
        # dropped it and grouped the two characters, reporting a voice split
        # that belonged to two different people.
        config = {"राम": dict(LORA), "रमा": dict(CUSTOM)}
        self.assertEqual([], find_splits(config, {}, {"राम": 10, "रमा": 4}))

    def test_nukta_and_nasal_spellings_are_one_voice_not_a_split(self):
        # These are optional marks a writer adds or omits for one name, so a
        # config that assigns them two voices is one split, not two people.
        for spelled, plain in (("ज़ोया", "जोया"), ("चाँद", "चांद"), ("ਸਿੰਘ", "ਸਿਂਘ")):
            with self.subTest(name=spelled):
                config = {spelled: dict(LORA), plain: dict(CUSTOM)}
                splits = find_splits(config, {}, {spelled: 5, plain: 12})
                self.assertEqual(1, len(splits))
                self.assertEqual({spelled, plain}, set(splits[0]["keys"]))

    def test_casefold_spellings_of_one_name_still_report_a_split(self):
        # `İBRAHİM` and `Ibrahim` are one character: casefold adds a dot to
        # the first, and that dot is an optional mark, not a second name.
        config = {"İBRAHİM": dict(LORA), "Ibrahim": dict(CUSTOM)}
        splits = find_splits(config, {}, {"İBRAHİM": 3, "Ibrahim": 40})
        self.assertEqual(1, len(splits))
        self.assertEqual({"İBRAHİM", "Ibrahim"}, set(splits[0]["keys"]))

    def test_arabic_optional_diacritics_still_report_a_split(self):
        config = {"مُحَمَّد": dict(LORA), "محمد": dict(CUSTOM)}
        splits = find_splits(config, {}, {"مُحَمَّد": 2, "محمد": 30})
        self.assertEqual(1, len(splits))
        self.assertEqual({"مُحَمَّد", "محمد"}, set(splits[0]["keys"]))


class TestAdapterIdIsPartOfIdentity(unittest.TestCase):
    """The field is adapter_id, not adapter. Getting it wrong hid the worst
    split in the book: VENTARI VUNARO, 412 lines, a male baritone under one
    spelling and a fifty-year-old female alto under the other, reported as
    SAME VOICE because every LoRA entry looks alike on the wrong keys."""

    def test_same_type_different_adapter_is_a_split(self):
        config = {"Vunaro": dict(LORA_OTHER), "VENTARI VUNARO": dict(LORA)}
        splits = find_splits(config, {"VUNARO": "VENTARI VUNARO"},
                             {"Vunaro": 244, "VENTARI VUNARO": 168})
        self.assertEqual(len(splits), 1)

    def test_identical_adapter_is_not_a_split(self):
        config = {"Vunaro": dict(LORA), "VENTARI VUNARO": dict(LORA)}
        self.assertEqual(
            find_splits(config, {"VUNARO": "VENTARI VUNARO"}, {}), [])

    def test_signature_reads_adapter_id(self):
        self.assertIn("husky_tenor_30s_m_fantasy", voice_signature(LORA))

    def test_two_deliberate_voices_are_ambiguous(self):
        # No principled winner exists, and line count is a coin flip on the
        # most-heard voice in the book.
        config = {"Vunaro": dict(LORA_OTHER), "VENTARI VUNARO": dict(LORA)}
        splits = find_splits(config, {"VUNARO": "VENTARI VUNARO"},
                             {"Vunaro": 244, "VENTARI VUNARO": 168})
        self.assertTrue(splits[0]["ambiguous"])

    def test_two_distinct_design_voices_require_explicit_merge_override(self):
        config = {"Anna": {"type": "design", "seed": 10, "description": "Soft voice"},
                  "ANNA": {"type": "design", "seed": 20, "description": "Strong voice"}}
        splits = find_splits(config, {}, {"Anna": 20, "ANNA": 1})
        self.assertEqual(1, len(splits))
        self.assertTrue(splits[0]["ambiguous"])
        self.assertEqual(config, apply_merges(config, splits))
        forced = apply_merges(config, splits, force_ambiguous=True)
        self.assertEqual(config["Anna"], forced["ANNA"])
        self.assertEqual(20, config["ANNA"]["seed"])


    def test_ambiguous_splits_are_not_merged_by_default(self):
        config = {"Vunaro": dict(LORA_OTHER), "VENTARI VUNARO": dict(LORA)}
        splits = find_splits(config, {"VUNARO": "VENTARI VUNARO"},
                             {"Vunaro": 244, "VENTARI VUNARO": 168})
        merged = apply_merges(config, splits)
        self.assertEqual(merged["VENTARI VUNARO"]["adapter_id"],
                         "husky_tenor_30s_m_fantasy")

    def test_force_ambiguous_does_merge(self):
        config = {"Vunaro": dict(LORA_OTHER), "VENTARI VUNARO": dict(LORA)}
        splits = find_splits(config, {"VUNARO": "VENTARI VUNARO"},
                             {"Vunaro": 244, "VENTARI VUNARO": 168})
        merged = apply_merges(config, splits, force_ambiguous=True)
        self.assertEqual(merged["VENTARI VUNARO"]["adapter_id"],
                         "breathy_alto_50s_f_fantasy")

    def test_lora_versus_custom_is_not_ambiguous(self):
        # A deliberate voice against an auto-created fallback IS decidable.
        config = {"Anna": dict(LORA), "ANNA": dict(CUSTOM)}
        splits = find_splits(config, {}, {"Anna": 68, "ANNA": 2})
        self.assertFalse(splits[0]["ambiguous"])

    def test_fixed_seed_custom_choices_require_explicit_merge_override(self):
        config = {"Anna": {"type": "custom", "voice": "Aiden", "seed": 0},
                  "ANNA": {"type": "custom", "voice": "Aiden", "seed": "7"}}
        for counts in ({"Anna": 50, "ANNA": 1}, {"Anna": 1, "ANNA": 50}):
            with self.subTest(counts=counts):
                splits = find_splits(config, {}, counts)
                self.assertTrue(splits[0]["ambiguous"])
                self.assertEqual(config, apply_merges(config, splits))
                forced = apply_merges(config, splits, force_ambiguous=True)
                winner = max(counts, key=counts.get)
                self.assertEqual(config[winner], forced["Anna"])
                self.assertEqual(config[winner], forced["ANNA"])
                self.assertEqual(0, config["Anna"]["seed"])
                self.assertEqual("7", config["ANNA"]["seed"])

    def test_fixed_seed_custom_choice_outranks_unseeded_fallback(self):
        config = {"Anna": {"type": "custom", "voice": "Aiden", "seed": "0"},
                  "ANNA": {"type": "custom", "voice": "Aiden", "seed": "-1"}}
        splits = find_splits(config, {}, {"Anna": 1, "ANNA": 99})
        self.assertEqual("Anna", splits[0]["winner"])
        self.assertFalse(splits[0]["ambiguous"])
        self.assertEqual("0", apply_merges(config, splits)["ANNA"]["seed"])
        self.assertEqual("-1", config["ANNA"]["seed"])

    def test_fallback_variant_does_not_hide_conflicting_deliberate_choices(self):
        for first, second in (({**CUSTOM, "seed": 10}, {**CUSTOM, "seed": 20}),
                              (dict(LORA), dict(LORA_OTHER))):
            with self.subTest(first=first, second=second):
                config = {"Anna": first, "ANNA": second, "Ann": dict(CUSTOM)}
                splits = find_splits(config, {"ANN": "ANNA"}, {"Ann": 99})
                self.assertEqual(1, len(splits))
                self.assertTrue(splits[0]["ambiguous"])
                self.assertEqual(config, apply_merges(config, splits))

    def test_cli_preserves_conflicting_fixed_seed_choices_unless_forced(self):
        config = {"Anna": {"type": "custom", "voice": "Aiden", "seed": "0"},
                  "ANNA": {"type": "custom", "voice": "Aiden", "seed": "7"}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "voices.json")
            aliases = Path(folder, "aliases.json")
            script = Path(folder, "script.json")
            original = json.dumps(config, indent=2).encode()
            path.write_bytes(original)
            aliases.write_text("{}")
            script.write_text(json.dumps([{"speaker": "Anna"}] + [{"speaker": "ANNA"}] * 20))
            argv = ["repair_voice_config.py", "--config", str(path), "--aliases", str(aliases),
                    "--script", str(script), "--apply"]
            output = io.StringIO()
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(output):
                repair_voice_config.main()
            self.assertEqual(config, json.loads(path.read_bytes()))
            self.assertIn("AMBIGUOUS", output.getvalue())
            self.assertEqual(original, next(Path(folder).glob("voices.json.bak-*")).read_bytes())
            with patch.object(sys, "argv", argv + ["--force-ambiguous"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                repair_voice_config.main()
            saved = json.loads(path.read_bytes())
            self.assertEqual(config["ANNA"], saved["Anna"])
            self.assertEqual(config["ANNA"], saved["ANNA"])


class KnownVoiceConfigKeyTests(unittest.TestCase):
    """#2464 r7 M1: the config's own keys are known names for the fold.

    A key main's key finds must never be pulled through a fold-only alias edge,
    so `--apply` cannot merge two configured voices (or rewrite one character's
    voice with another's). Report and apply share `find_splits`, so they agree.
    """

    def test_configured_voices_stop_a_fold_only_alias_edge(self):
        for seeded in (5, -1):
            with self.subTest(seeded=seeded):
                config = {"ANNA": {"type": "custom", "voice": "Ryan", "seed": -1},
                          "JOSE": {"type": "custom", "voice": "Eric", "seed": seeded}}
                aliases = {"JOS\u00c9": "ANNA"}
                counts = {"ANNA": 10, "JOSE": 3}
                self.assertEqual([], find_splits(config, aliases, counts))
                self.assertEqual(config, apply_merges(config, find_splits(config, aliases, counts)))
                # `canonical()` without the operation's keys still follows the
                # fold-only edge (L1); the repair is the caller that knows the
                # config, and it passes its keys.
                self.assertEqual("ANNA", canonical("JOSE", aliases))
                self.assertEqual("JOSE", canonical("JOSE", aliases, ["JOSE"]))

    def test_an_alias_chain_still_reports_mains_voice_split(self):
        # The key is a source, so its main-key hop is main's own answer and the
        # split main reported is still reported.
        aliases = {"JOSE": "JOS\u00c9", "JOS\u00c9": "BOB"}
        config = {"JOS\u00c9": dict(LORA), "BOB": dict(CUSTOM)}
        splits = find_splits(config, aliases, {"JOS\u00c9": 4, "BOB": 9})
        self.assertEqual(1, len(splits), splits)
        self.assertEqual("BOB", splits[0]["canonical"])
        self.assertEqual({"JOS\u00c9", "BOB"}, set(splits[0]["keys"]))

    def test_fold_only_source_without_a_config_key_does_not_split(self):
        # JOSE is a config key, so the fold-only edge of the target's alias is
        # not followed; BOB is not fold-linked at all. main agreed: no split.
        config = {"JOSE": dict(CUSTOM), "BOB": dict(LORA)}
        self.assertEqual([], find_splits(config, {"JOS\u00c9": "BOB"},
                                         {"JOSE": 9, "BOB": 2}))

    def test_cli_report_and_apply_preserve_both_configured_voices(self):
        import subprocess
        for seeded in (5, -1):
            with self.subTest(seeded=seeded), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config = root / "voices.json"
                aliases = root / "aliases.json"
                script = root / "script.json"
                original = {"ANNA": {"type": "custom", "voice": "Ryan", "seed": -1},
                            "JOSE": {"type": "custom", "voice": "Eric", "seed": seeded}}
                config.write_text(json.dumps(original))
                aliases.write_text(json.dumps({"JOS\u00c9": "ANNA"}))
                script.write_text(json.dumps(
                    [{"speaker": "ANNA"}] * 10 + [{"speaker": "JOSE"}] * 3))
                before = config.read_bytes()
                args = [sys.executable, repair_voice_config.__file__,
                        "--config", str(config), "--aliases", str(aliases),
                        "--script", str(script)]
                report = subprocess.run(args, capture_output=True, text=True, timeout=10)
                self.assertEqual(0, report.returncode, report.stderr)
                self.assertIn("No character is cast in two voices", report.stdout)
                self.assertEqual(before, config.read_bytes())
                applied = subprocess.run(args + ["--apply"], capture_output=True,
                                         text=True, timeout=10)
                self.assertEqual(0, applied.returncode, applied.stderr)
                self.assertIn("No character is cast in two voices", applied.stdout)
                self.assertEqual(original, json.loads(config.read_text()))
                self.assertEqual(before, config.read_bytes())
                self.assertEqual([], list(root.glob("voices.json.bak-*")))

    def test_cli_still_repairs_a_legitimate_voice_split(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "voices.json"
            aliases = root / "aliases.json"
            script = root / "script.json"
            original = {"Anastasia": dict(LORA), "ANASTASIA": dict(CUSTOM)}
            config.write_text(json.dumps(original))
            aliases.write_text("{}")
            script.write_text(json.dumps(
                [{"speaker": "Anastasia"}] * 68 + [{"speaker": "ANASTASIA"}] * 2))
            args = [sys.executable, repair_voice_config.__file__,
                    "--config", str(config), "--aliases", str(aliases),
                    "--script", str(script)]
            report = subprocess.run(args, capture_output=True, text=True, timeout=10)
            self.assertEqual(0, report.returncode, report.stderr)
            self.assertIn("1 characters cast in more than one voice", report.stdout)
            applied = subprocess.run(args + ["--apply"], capture_output=True,
                                     text=True, timeout=10)
            self.assertEqual(0, applied.returncode, applied.stderr)
            saved = json.loads(config.read_text())
            self.assertEqual(voice_signature(LORA), voice_signature(saved["ANASTASIA"]))
            self.assertEqual(1, len(list(root.glob("voices.json.bak-*"))))

    def test_canonical_fold_only_source_follows_the_fold_and_known_key_stops_it(self):
        # L1: the surviving r6 mutant used `resolve` and required a source, which
        # answers JOSE here. The intended fold answer is BOB when JOSE is not a
        # known name, and JOSE itself when the caller's config already has it.
        registry = {"Jos\u00e8": "BOB", "AL": "JOS\u00c9"}
        self.assertEqual("BOB", canonical("JOSE", registry))
        self.assertEqual("JOSE", canonical("JOSE", registry, ["JOSE"]))
        # A target spelling is its own answer; a source follows its edge.
        self.assertEqual("JOS\u00c9", canonical("JOS\u00c9", registry))
        self.assertEqual("BOB", canonical("Jos\u00e8", registry))



class TestApplyMerges(unittest.TestCase):
    def test_losers_adopt_the_winner_voice(self):
        config = {"Anastasia": dict(LORA), "ANASTASIA": dict(CUSTOM)}
        splits = find_splits(config, {}, {"Anastasia": 68, "ANASTASIA": 2})
        merged = apply_merges(config, splits)
        self.assertEqual(voice_signature(merged["ANASTASIA"]),
                         voice_signature(LORA))

    def test_loser_keys_are_kept_not_deleted(self):
        # The script still says 'ANASTASIA'; dropping the key would send those
        # lines to a fallback voice instead of the right one.
        config = {"Anastasia": dict(LORA), "ANASTASIA": dict(CUSTOM)}
        splits = find_splits(config, {}, {"Anastasia": 68, "ANASTASIA": 2})
        self.assertIn("ANASTASIA", apply_merges(config, splits))

    def test_input_config_is_not_mutated(self):
        config = {"Anastasia": dict(LORA), "ANASTASIA": dict(CUSTOM)}
        splits = find_splits(config, {}, {"Anastasia": 68, "ANASTASIA": 2})
        apply_merges(config, splits)
        self.assertEqual(config["ANASTASIA"]["type"], "custom")

    def test_merged_entries_are_independent_copies(self):
        # A shared dict would make a later edit to one character silently
        # change another.
        config = {"Anastasia": dict(LORA), "ANASTASIA": dict(CUSTOM)}
        splits = find_splits(config, {}, {"Anastasia": 68, "ANASTASIA": 2})
        merged = apply_merges(config, splits)
        merged["ANASTASIA"]["voice"] = "CHANGED"
        self.assertEqual(merged["Anastasia"]["voice"], "Ryan")

    def test_untouched_characters_survive(self):
        config = {"Anastasia": dict(LORA), "ANASTASIA": dict(CUSTOM),
                  "NARRATOR": dict(DESIGN)}
        splits = find_splits(config, {}, {"Anastasia": 68, "ANASTASIA": 2})
        merged = apply_merges(config, splits)
        self.assertEqual(voice_signature(merged["NARRATOR"]),
                         voice_signature(DESIGN))


class TestRepairPersistence(unittest.TestCase):
    def test_apply_rejects_ui_change_after_report_without_writing_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "voice_config.json")
            original = {"Anastasia": dict(LORA), "ANASTASIA": dict(CUSTOM)}
            with open(path, "w", encoding="utf-8") as target:
                json.dump(original, target)
            real_find_splits = repair_voice_config.find_splits

            def intervening_save(config, aliases, counts):
                splits = real_find_splits(config, aliases, counts)
                with open(path, "w", encoding="utf-8") as target:
                    json.dump({**original, "NEW": dict(CLONE)}, target)
                return splits

            argv = ["repair_voice_config.py", "--config", path,
                    "--aliases", os.path.join(directory, "missing.json"),
                    "--script", os.path.join(directory, "missing_chunks.json"),
                    "--apply"]
            with patch.object(sys, "argv", argv), \
                 patch.object(repair_voice_config, "find_splits",
                              side_effect=intervening_save):
                with self.assertRaisesRegex(RuntimeError, "changed since the repair report"):
                    repair_voice_config.main()
            with open(path, encoding="utf-8") as source:
                saved = json.load(source)
            self.assertEqual(dict(CLONE), saved["NEW"])
            self.assertEqual(dict(CUSTOM), saved["ANASTASIA"])
            self.assertEqual(["chunks.json.lock", "voice_config.json", "voice_config.json.lock"], sorted(os.listdir(directory)))
            from tests.test_support import assert_file_lock_released
            assert_file_lock_released(path)

    def test_apply_uses_atomic_write_and_keeps_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "voice_config.json")
            original = {"Anastasia": dict(LORA), "ANASTASIA": dict(CUSTOM)}
            with open(path, "w", encoding="utf-8") as target:
                json.dump(original, target)
            argv = ["repair_voice_config.py", "--config", path,
                    "--aliases", os.path.join(directory, "missing.json"),
                    "--script", os.path.join(directory, "missing_chunks.json"),
                    "--apply"]
            with patch.object(sys, "argv", argv):
                repair_voice_config.main()
            with open(path, encoding="utf-8") as source:
                saved = json.load(source)
            self.assertEqual(dict(LORA), saved["ANASTASIA"])
            backups = [name for name in os.listdir(directory) if ".bak-" in name]
            self.assertEqual(1, len(backups))
            with open(os.path.join(directory, backups[0]), encoding="utf-8") as source:
                self.assertEqual(original, json.load(source))




class RepairAliasShapeTests(unittest.TestCase):
    def test_invalid_alias_shapes_raise_value_error_without_publishing_changes(self):
        import repair_voice_config as repair
        invalid_values = ([], ["BOB"], "BOB", 0, False,
                          {"Bob": None}, {"Bob": 7}, {"Bob": []}, {"Bob": ""})
        for aliases in invalid_values:
            with self.subTest(aliases=aliases), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config = root / "voices.json"
                aliases_path = root / "aliases.json"
                script = root / "script.json"
                config.write_text(json.dumps({"Bob": {"type": "lora", "adapter_id": "deliberate"},
                                              "BOB": {"type": "custom", "voice": "Ryan", "seed": -1}}))
                aliases_path.write_text(json.dumps(aliases))
                script.write_text("[]")
                originals = {p.name: p.read_bytes() for p in (config, aliases_path, script)}
                args = ["repair_voice_config", "--config", str(config), "--aliases", str(aliases_path),
                        "--script", str(script), "--apply"]
                with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(ValueError, "alias registry"):
                        repair.main()
                self.assertEqual(set(originals), {p.name for p in root.iterdir()})
                for path in (config, aliases_path, script):
                    self.assertEqual(originals[path.name], path.read_bytes())

    def test_valid_map_and_missing_aliases_keep_the_existing_case_contract(self):
        import copy
        aliases = {"Bob": "Robert"}
        before = copy.deepcopy(aliases)
        self.assertEqual("ROBERT", canonical("bOB", aliases))
        self.assertEqual("ANN", canonical("Ann", {}))
        self.assertEqual("ANN", canonical("Ann", None))
        self.assertEqual("", canonical(None, None))
        self.assertEqual(before, aliases)


class SharedRepairIdentityTests(unittest.TestCase):
    def test_generation_equivalent_identities_report_a_split_and_keep_voice_rules(self):
        import copy
        from speaker_identity import resolve_speaker_label
        for names, aliases in ((['Kel-chan', 'Kel chan'], {}),
                               (['José', 'José'], {}),
                               (['KEL', 'Kel chan'], {'Kel-chan': 'KEL'})):
            with self.subTest(names=names):
                config = {names[0]: dict(LORA), names[1]: dict(CUSTOM), 'Other': dict(CLONE)}
                prior = copy.deepcopy((config, aliases))
                if not aliases:
                    self.assertIsNotNone(resolve_speaker_label(names[1], [names[0]]))
                else:
                    self.assertEqual('KEL', canonical(names[1], aliases))
                splits = find_splits(config, aliases, {names[0]: 1, names[1]: 4})
                self.assertEqual(1, len(splits), splits)
                split = splits[0]
                self.assertEqual(set(names), set(split['keys']))
                self.assertEqual(names[0], split['winner'])
                self.assertEqual(min(canonical(name, aliases) for name in names), split['canonical'])
                merged = apply_merges(config, splits)
                self.assertEqual(LORA, merged[names[1]])
                self.assertEqual(CLONE, merged['Other'])
                self.assertEqual(prior, (config, aliases))
                self.assertEqual(set(config), set(merged))
                config[names[1]] = dict(LORA_OTHER)
                ambiguous = find_splits(config, aliases, {})
                self.assertTrue(ambiguous[0]['ambiguous'])
                self.assertEqual(config, apply_merges(config, ambiguous))

    def test_distinct_and_empty_normalized_identities_do_not_merge(self):
        for names in (['Alice', 'Bob'], ['Alice', 'Alicia'], ['Kel_chan', 'Kel chan'], ['!', '?']):
            with self.subTest(names=names):
                self.assertEqual([], find_splits({names[0]: dict(LORA), names[1]: dict(CUSTOM)}, {}, {}))

    def test_actual_cli_dry_run_and_apply_preserve_raw_keys_and_backup(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / 'voices.json'
            aliases = root / 'aliases.json'
            script = root / 'script.json'
            original = {'Kel-chan': dict(LORA), 'Kel chan': dict(CUSTOM), 'Other': dict(CLONE)}
            config.write_text(json.dumps(original))
            aliases.write_text('{}')
            script.write_text(json.dumps([{'speaker': 'Kel-chan'}, {'speaker': 'Kel chan'}]))
            before = config.read_bytes()
            args = [sys.executable, repair_voice_config.__file__, '--config', str(config),
                    '--aliases', str(aliases), '--script', str(script)]
            report = subprocess.run(args, capture_output=True, text=True, timeout=10)
            self.assertEqual(0, report.returncode, report.stderr)
            self.assertIn('1 characters cast in more than one voice', report.stdout)
            self.assertEqual(before, config.read_bytes())
            self.assertEqual([], list(root.glob('voices.json.bak-*')))
            applied = subprocess.run(args + ['--apply'], capture_output=True, text=True, timeout=10)
            self.assertEqual(0, applied.returncode, applied.stderr)
            updated = json.loads(config.read_text())
            self.assertEqual({**original, 'Kel chan': dict(LORA)}, updated)
            backups = list(root.glob('voices.json.bak-*'))
            self.assertEqual(1, len(backups))
            self.assertEqual(before, backups[0].read_bytes())
            self.assertEqual('{}', aliases.read_text())


    def test_precomposed_latin_accent_and_plain_spelling_report_split_and_ambiguity(self):
        # #2378: JOSÉ and Jose now share one identity key. Deliberate vs fallback
        # selects the deliberate voice; two different deliberate voices fail loud
        # as ambiguous and are skipped by apply_merges.
        config = {"JOSÉ": dict(LORA), "Jose": dict(CUSTOM)}
        splits = find_splits(config, {}, {"JOSÉ": 2, "Jose": 15})
        self.assertEqual(1, len(splits))
        self.assertEqual("JOSÉ", splits[0]["winner"])
        self.assertFalse(splits[0]["ambiguous"])
        merged = apply_merges(config, splits)
        self.assertEqual(LORA, merged["Jose"])

        conflicting = {"JOSÉ": dict(LORA), "Jose": dict(LORA_OTHER)}
        ambiguous = find_splits(conflicting, {}, {"JOSÉ": 10, "Jose": 10})
        self.assertEqual(1, len(ambiguous))
        self.assertTrue(ambiguous[0]["ambiguous"])
        self.assertEqual(conflicting, apply_merges(conflicting, ambiguous))


if __name__ == "__main__":
    unittest.main()
