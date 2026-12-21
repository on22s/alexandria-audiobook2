import contextlib
import copy
import io
import json
import unicodedata
import unittest

from speaker_identity import (build_speaker_consistency_report,
                              get_alias_identity_review_rows,
                              get_resolved_speaker_merge_map,
                              get_safe_alias_proposals,
                              get_saveable_alias_graph,
                              get_speaker_head_after_possessive,
                              get_speaker_label_head,
                              get_speaker_label_index,
                              get_validated_alias_graph,
                              get_validated_alias_map,
                              is_group_speaker_label,
                              is_plural_speaker_head,
                              is_speaker_merge_allowed, resolve_speaker_label,
                              stabilize_speaker_identities,
                              _CANDRABINDU_ANUSVARA, _IDENTITY_MARK_SCRIPTS,
                              _GROUP_WORD_TOKEN_RE, _is_trailing_participle,
                              _consume_cardinal_span, _eval_cardinal_atoms,
                              _get_alias_roots, _identity_key,
                              _is_adverb_modifier, _is_present_participle,
                              _has_non_modifier_group_keyword,
                              _is_singular_role_head, _strip_trailing_modifiers,
                              get_case_folded,
                              _main_identity_key,
                              _is_compound_modifier_preposition,
                              _is_extended_person_name, _is_identity_mark,
                              _uncertain_candidates)


def _entry(speaker):
    return {"speaker": speaker, "text": "Spoken text.", "instruct": "Natural."}


# Unicode 15.0 assigned U+0CF3 KANNADA SIGN COMBINING ANUSVARA ABOVE RIGHT and
# the Kawi block (U+11F00 SIGN CANDRABINDU, U+11F01 SIGN ANUSVARA). An
# interpreter older than Unicode 15.0 - CI runs Python 3.10 / Unicode 13.0 -
# reports those code points as unassigned (Cn) and cannot classify them. This
# is the complete exemption for the nasal-sign table test: any other Cn row is
# a table defect, not an interpreter limitation, and must fail rather than be
# skipped.
_UNASSIGNED_NASAL_SIGNS_ADDED_IN_UNICODE_15 = {
    "\u0cf3": "\u0c82",          # Kannada combining anusvara above right
    "\U00011f00": "\U00011f01",  # Kawi candrabindu
}


class SpeakerIdentityTests(unittest.TestCase):
    def test_prose_split_repair_respects_established_roster_spelling(self):
        entries = [{"speaker": "R UDEUS", "text": "Rudeus returned."}]
        original = copy.deepcopy(entries)
        result = stabilize_speaker_identities(entries, ["R UDEUS", "UNUSED ROSTER"])
        self.assertEqual("R UDEUS", result["entries"][0]["speaker"])
        self.assertEqual(["R UDEUS", "UNUSED ROSTER"], result["speakers"])
        self.assertEqual(original, entries)

    def test_split_repair_requires_a_complete_name_token_in_prose(self):
        for text in ("Rudeusson returned.", "Arudeus returned.", "Rudeus_1 returned."):
            with self.subTest(text=text):
                result = stabilize_speaker_identities([{"speaker": "R UDEUS", "text": text}])
                self.assertEqual("R UDEUS", result["entries"][0]["speaker"])

    def test_split_repair_returns_the_actual_repaired_speaker_and_keeps_roster(self):
        result = stabilize_speaker_identities(
            [{"speaker": "R UDEUS", "text": "(Rudeus) returned."},
             {"speaker": "ALICE", "text": "Hello."}], ["UNUSED ROSTER"])
        self.assertEqual(["RUDEUS", "ALICE"], [e["speaker"] for e in result["entries"]])
        self.assertEqual({"RUDEUS", "ALICE", "UNUSED ROSTER"}, set(result["speakers"]))
        self.assertNotIn("R UDEUS", result["speakers"])


    def test_canonically_equivalent_unicode_names_share_existing_identity(self):
        composed = "JOSÉ"
        decomposed = "JOSE\u0301"
        self.assertEqual(composed, resolve_speaker_label(decomposed, [composed]))
        self.assertEqual(composed, resolve_speaker_label("JOSE", [composed]))
        self.assertEqual(composed, resolve_speaker_label("JOSÈ", [composed]))
        entries = [_entry(decomposed), _entry("Jose")]
        original = copy.deepcopy(entries)
        result = stabilize_speaker_identities(entries, [composed])
        self.assertEqual([composed, composed], [e["speaker"] for e in result["entries"]])
        self.assertEqual(original, entries)
        self.assertIsNone(resolve_speaker_label("ＪＯＳＥ", ["JOSE"]))


    def test_consistency_report_counts_usage_and_deduplicates_suggestions(self):
        entries = [{"speaker": "ROSWAAL"}, {"speaker": "ROSWAL"},
                   {"speaker": "ROSWAAL"}]
        review = [{"entry_number": 2, "speaker": "ROSWAL",
                   "candidates": [{"speaker": "ROSWAAL", "similarity": 0.9231}]},
                  {"entry_number": 3, "speaker": "ROSWAL",
                   "candidates": [{"speaker": "ROSWAAL", "similarity": 0.9231}]}]

        report = build_speaker_consistency_report(entries, review)

        self.assertEqual(2, report["speaker_count"])
        self.assertEqual(2, report["speakers"][0]["entry_count"])
        self.assertEqual(1, len(report["review_suggestions"]))
    def test_safe_variants_reuse_first_established_spelling_without_mutation(self):
        entries = [_entry(" roswaal "), _entry("ROSWAAL"), _entry("Voice O.S.")]
        original = copy.deepcopy(entries)

        result = stabilize_speaker_identities(entries, ["ROSWAAL", "VOICE (O.S.)"])

        self.assertEqual(["ROSWAAL", "ROSWAAL", "VOICE (O.S.)"],
                         [entry["speaker"] for entry in result["entries"]])
        self.assertEqual(original, entries)

    def test_uncertain_typo_and_extended_name_are_reported_not_merged(self):
        entries = [_entry("ROSWAL"), _entry("OTTO SUWEN")]

        result = stabilize_speaker_identities(entries, ["ROSWAAL", "OTTO"])

        self.assertEqual(["ROSWAL", "OTTO SUWEN"],
                         [entry["speaker"] for entry in result["entries"]])
        self.assertEqual(["ROSWAAL"],
                         [item["speaker"] for item in result["review"][0]["candidates"]])
        self.assertEqual(["OTTO"],
                         [item["speaker"] for item in result["review"][1]["candidates"]])

    def test_distinct_names_are_not_reported(self):
        result = stabilize_speaker_identities(
            [_entry("EMILIA"), _entry("VILLAGER 2"), _entry("SUBARU'S MOTHER")],
            ["SUBARU", "VILLAGER 1"])
        self.assertEqual([], result["review"])

    def test_resolve_speaker_label_matches_punctuation_and_spacing_variants(self):
        labels = ["MR. SMITH", "NARRATOR"]
        self.assertEqual("MR. SMITH", resolve_speaker_label("MR SMITH", labels))
        self.assertEqual("MR. SMITH", resolve_speaker_label("mr smith", labels))
        self.assertEqual("MR. SMITH", resolve_speaker_label("Mr.Smith", labels))

    def test_resolve_speaker_label_returns_none_when_no_match(self):
        self.assertIsNone(resolve_speaker_label("NOBODY", ["MR. SMITH", "NARRATOR"]))
        self.assertIsNone(resolve_speaker_label("", ["MR. SMITH"]))

    def test_resolve_speaker_label_is_deterministic_on_duplicate_keys(self):
        # Both labels normalize to the same identity key; sorted order picks
        # the same winner every time regardless of input iteration order.
        labels = ["Mr Smith", "MR. SMITH"]
        self.assertEqual("MR. SMITH", resolve_speaker_label("mr smith", labels))
        self.assertEqual("MR. SMITH", resolve_speaker_label("mr smith", list(reversed(labels))))




class CombiningMarkIdentityTests(unittest.TestCase):
    """A combining mark is kept only where it is part of the letter.

    THE BUG. `_identity_key` removed everything that is not `\\w`, and `\\w`
    does not match combining marks (Mn/Mc). Devanagari vowel signs are Mc, so
    `राम` and `रमा` both folded to `रम`, and `सीता`/`सता` to `सत`; the
    stabilizer then rewrote the second character's label to the first and two
    characters shared one voice.

    THE OTHER HALF. Keeping every Mn/Mc split names that are one character:
    casefold turns `İ` into `i` plus a dot, and Arabic harakat, Hebrew niqqud
    and Latin/Greek accents are optional diacritics, not different names. Only
    the marks of the scripts whose marks are required are identity-bearing
    (the Brahmic and Southeast-Asian abugidas plus Thaana, N'Ko, Bassa Vah and
    the later tone-mark scripts), and within those anusvara is too
    (`रंजीत`/`रजीत` are different names) while candrabindu is its other
    spelling (`चाँद`/`चांद` are one).
    """

    def test_devanagari_vowel_signs_are_kept_in_the_key(self):
        self.assertEqual("राम", _identity_key("राम"))
        self.assertNotEqual(_identity_key("राम"), _identity_key("रमा"))
        self.assertNotEqual(_identity_key("सीता"), _identity_key("सता"))

    def test_other_abugida_marks_keep_names_distinct(self):
        pairs = [
            ("Bengali", "রাম", "রমা"),           # Mc vowel sign
            ("Tamil", "ராமா", "ரமா"),             # Mc vowel sign
            ("Tamil", "ராம்", "ராம"),             # Mn vowel sign/virama
            ("Thai", "กิ", "ก"),                  # Mn vowel sign
            ("Khmer", "កិ", "ក"),                  # Mn vowel sign
            ("Tibetan", "ཀི", "ཀ"),                # Mn vowel sign
        ]
        for script, first, second in pairs:
            with self.subTest(script=script):
                self.assertNotEqual(_identity_key(first), _identity_key(second))

    def test_nukta_folds_for_the_same_name(self):
        """A nukta is added or omitted by writers, so it does not split a name.

        It changes a consonant's value, but `ज़ोया`/`जोया` and
        `फ़ातिमा`/`फातिमा` are the same character, and main folded the nukta
        with every other mark. Keeping it split one person into two voices.
        """
        self.assertEqual(_identity_key("जोया"), _identity_key("ज़ोया"))
        self.assertEqual(_identity_key("फातिमा"), _identity_key("फ़ातिमा"))
        self.assertEqual("ज़ोया", resolve_speaker_label("जोया", ["ज़ोया"]))
        self.assertEqual("जोया", resolve_speaker_label("ज़ोया", ["जोया"]))
        result = stabilize_speaker_identities(
            [_entry("जोया"), _entry("ज़ोया")], ["जोया"])
        self.assertEqual(["जोया", "जोया"],
                         [entry["speaker"] for entry in result["entries"]])

    def test_precomposed_nukta_letter_matches_its_base(self):
        # NFC leaves the nukta letters decomposed (U+0958 -> क + nukta), so
        # the precomposed letter, the decomposed spelling and plain क are one
        # name once the nukta folds.
        self.assertEqual(_identity_key("\u0958"), _identity_key("क\u093c"))
        self.assertEqual(_identity_key("\u0958"), _identity_key("क"))

    def test_candrabindu_folds_with_anusvara(self):
        """Both are the same nasal spelling, so they share a key.

        Candrabindu is mapped onto the same script's anusvara, which keeps
        `चाँद`/`चांद` one name. A name with neither nasal mark is still
        different (`चाँद`/`चाद`), because anusvara itself is an identity mark.
        """
        self.assertEqual(_identity_key("चाँद"), _identity_key("चांद"))
        self.assertEqual(_identity_key("हँस"), _identity_key("हंस"))
        self.assertNotEqual(_identity_key("चाँद"), _identity_key("चाद"))
        self.assertEqual("चाँद", resolve_speaker_label("चांद", ["चाँद"]))
        result = stabilize_speaker_identities(
            [_entry("चाँद"), _entry("चांद")], ["चाँद"])
        self.assertEqual(["चाँद", "चाँद"],
                         [entry["speaker"] for entry in result["entries"]])

    def test_script_nasal_variants_fold_to_their_plain_anusvara(self):
        """Gurmukhi tippi/adak bindi, combining anusvara above and inverted
        candrabindu share a key with their script's plain anusvara, while a
        name with no nasal mark still splits.
        """
        pairs = [
            ("Gurmukhi tippi vs bindi", "ਸਿੰਘ", "ਸਿਂਘ", "ਸਿਘ"),
            ("Gurmukhi adak bindi vs bindi", "ਸਿ\u0a01ਘ", "ਸਿਂਘ", "ਸਿਘ"),
            ("Telugu combining anusvara above", "స\u0c04గీత", "సంగీత", "సగీత"),
            ("Telugu combining candrabindu above", "స\u0c00గీత", "సంగీత", "సగీత"),
            ("Malayalam combining anusvara above", "ഗ\u0d00", "ഗം", "ഗ"),
            ("Grantha combining anusvara above", "\U00011315\U00011300",
             "\U00011315\U00011302", "\U00011315"),
            ("Devanagari inverted candrabindu", "चा\u0900द", "चांद", "चाद"),
            ("Sharada inverted candrabindu", "\U00011191\U000111cf",
             "\U00011191\U00011181", "\U00011191"),
        ]
        for label, variant, anusvara, bare in pairs:
            with self.subTest(label=label):
                self.assertEqual(_identity_key(variant), _identity_key(anusvara))
                self.assertNotEqual(_identity_key(variant), _identity_key(bare))
        self.assertEqual("ਸਿੰਘ", resolve_speaker_label("ਸਿਂਘ", ["ਸਿੰਘ"]))
        result = stabilize_speaker_identities(
            [_entry("ਸਿੰਘ"), _entry("ਸਿਂਘ")], ["ਸਿੰਘ"])
        self.assertEqual(["ਸਿੰਘ", "ਸਿੰਘ"],
                         [entry["speaker"] for entry in result["entries"]])

    def test_zanabazar_candrabindu_with_ornament_matches_candrabindu_and_anusvara(self):
        """U+11A36 is a candrabindu, so it maps to anusvara like U+11A35.

        U+11A37 (CANDRA WITH ORNAMENT, no bindu) remains an optional ornament
        and folds away.
        """
        base = "\U00011a00"
        self.assertEqual(_identity_key(base + "\U00011a36"),
                         _identity_key(base + "\U00011a38"))
        self.assertEqual(_identity_key(base + "\U00011a36"),
                         _identity_key(base + "\U00011a35"))
        self.assertNotEqual(_identity_key(base + "\U00011a36"),
                            _identity_key(base))
        self.assertEqual(_identity_key(base + "\U00011a37"),
                         _identity_key(base))

    def test_every_unicode_nasal_sign_maps_to_its_own_scripts_plain_anusvara(self):
        """Enumerate Unicode Mn/Mc nasal signs rather than hand-picking.

        Every table entry must map a kept mark directly to its own script's
        plain anusvara (never chained through another mapped mark), and every
        Unicode mark named CANDRABINDU / ANUSVARA / BINDI / TIPPI in a script
        that has a plain anusvara must be an identity mark and fold to that
        script's plain anusvara. Checking the script first is the point: a
        nasal mark in a kept script that an optional-mark keyword masks out is
        exactly the #2347 split this table exists to fix.
        """
        keywords = ("CANDRABINDU", "ANUSVARA", "BINDI", "TIPPI")
        plain_suffixes = ("SIGN ANUSVARA", "SIGN ANUSVARAYA", "SIGN BINDI")

        def script_of(char):
            name = unicodedata.name(char, "")
            return next((s for s in _IDENTITY_MARK_SCRIPTS
                         if name.startswith(s + " ")), None)

        for src, dst in _CANDRABINDU_ANUSVARA.items():
            src_category = unicodedata.category(src)
            dst_category = unicodedata.category(dst)
            if "Cn" in (src_category, dst_category):
                with self.subTest(entry=(hex(ord(src)), hex(ord(dst)))):
                    # Control: the exemption is the two Unicode 15 additions,
                    # not the whole Cn category. A typo or an accidental
                    # unassigned mapping turns up here as an extra row and
                    # fails; it no longer disappears behind a broad skip.
                    self.assertEqual(
                        _UNASSIGNED_NASAL_SIGNS_ADDED_IN_UNICODE_15.get(src), dst,
                        f"Unexpected unassigned nasal-sign mapping "
                        f"U+{ord(src):04X} ({src_category}) to U+{ord(dst):04X} ({dst_category})",
                    )
                continue
            with self.subTest(entry=(hex(ord(src)), hex(ord(dst)))):
                self.assertTrue(_is_identity_mark(src))
                self.assertTrue(_is_identity_mark(dst))
                self.assertNotEqual(src, dst)
                self.assertNotIn(dst, _CANDRABINDU_ANUSVARA)
                self.assertIsNotNone(script_of(src))
                self.assertEqual(script_of(src), script_of(dst))
                self.assertTrue(
                    unicodedata.name(dst, "").endswith(plain_suffixes),
                    f"{hex(ord(dst))} ({unicodedata.name(dst, '')}) is not a plain anusvara",
                )

        by_script = {}
        for cp in range(0x110000):
            char = chr(cp)
            if unicodedata.category(char) not in ("Mn", "Mc"):
                continue
            name = unicodedata.name(char, "")
            if not any(kw in name for kw in keywords):
                continue
            script = script_of(char)
            if script is None:
                # Scriptless marks (U+0310 COMBINING CANDRABINDU) fold
                # everywhere; they are not a script's nasal sign.
                continue
            self.assertTrue(
                _is_identity_mark(char),
                f"{hex(ord(char))} ({name}) is a nasal sign in {script} but folds away",
            )
            by_script.setdefault(script, []).append((char, name))

        for script, marks in by_script.items():
            plains = [c for c, n in marks if n.endswith(plain_suffixes)]
            if not plains:
                # Single standalone mark such as LIMBU SMALL LETTER ANUSVARA.
                self.assertEqual(1, len(marks), f"{script}: {marks}")
                continue
            self.assertEqual(1, len(plains), f"{script}: multiple plain anusvaras {plains}")
            plain = plains[0]
            for char, name in marks:
                if char == plain:
                    continue
                with self.subTest(script=script, mark=hex(ord(char)), name=name):
                    self.assertEqual(plain, _CANDRABINDU_ANUSVARA.get(char))
                    self.assertEqual(_identity_key("a" + char),
                                     _identity_key("a" + plain))

    def test_script_name_must_start_the_character_name(self):
        """A script name appearing mid-name must not turn a mark into an identity mark.

        U+A8E0..U+A8F1 are COMBINING DEVANAGARI Vedic cantillation marks,
        U+11366..U+11374 are COMBINING GRANTHA marks, and Adlam/SignWriting
        MODIFIER marks contain 'MODI' as a substring; all must fold away.
        """
        for cp in range(0xA8E0, 0xA8F2):
            with self.subTest(cp=hex(cp)):
                self.assertEqual(_identity_key("क"),
                                 _identity_key("क" + chr(cp)))
        for char in ("\U00011366", "\U0001da9b", "\U0001e948"):
            with self.subTest(cp=hex(ord(char))):
                self.assertEqual(_identity_key("a"),
                                 _identity_key("a" + char))

    def test_anusvara_is_an_identity_mark(self):
        """Keeping anusvara splits real distinct names instead of merging them.

        Folding every nasal sign merged these pairs, which are different
        people. Candrabindu folds *into* anusvara; anusvara itself does not
        fold.
        """
        pairs = [
            ("Hindi", "रंजीत", "रजीत"),
            ("Sinhala", "රංජිත්", "රජිත්"),
            ("Sinhala", "සංජීව", "සජීව"),
            ("Kannada", "ರಂಜಿತ್", "ರಜಿತ್"),
            ("Telugu", "సంగీత", "సగీత"),
            ("Myanmar", "\u1000\u1036", "\u1000"),
        ]
        for script, first, second in pairs:
            with self.subTest(script=script):
                self.assertNotEqual(_identity_key(first), _identity_key(second))

    def test_script_specific_nasal_marks_stay_kept(self):
        """Thai/Lao/Khmer/Limbu nasal marks were already kept; keep them."""
        pairs = [
            ("Thai NIKHAHIT", "\u0e01\u0e4d"),
            ("Lao NIGGAHITA", "\u0e81\u0ecd"),
            ("Khmer NIKAHIT", "\u1780\u17c6"),
            ("Limbu U+1932", "\u1900\u1932"),
        ]
        for label, marked in pairs:
            with self.subTest(label=label):
                self.assertNotEqual(_identity_key(marked),
                                    _identity_key(marked[0]))

    def test_documented_unfolded_nasal_pairs_stay_distinct_by_policy(self):
        """These nasal pairs are deliberately unfolded, not blocked by a bug.

        #2358 documented Balinese, Javanese, Tibetan and Tulu-Tigalari nasal
        variants as staying separate: they are mostly sacred-syllable and
        transliteration distinctions rather than two spellings of one book
        name, and no book data asks for them to merge. Folding them would be a
        new production policy change, separate from the Unicode-version test
        exemption in the table test. Hindi keeps its #2347 behavior in the
        candrabindu and anusvara tests above.
        """
        pairs = [
            ("Balinese ulu candra vs cecek", "\u1b01", "\u1b02"),
            ("Javanese panyangga vs cecak", "\ua980", "\ua981"),
            ("Tibetan sna ldan vs rjes su nga ro", "\u0f83", "\u0f7e"),
            ("Tibetan nyi zla naa da vs rjes su nga ro", "\u0f82", "\u0f7e"),
        ]
        # Tulu-Tigalari arrived in Unicode 16.0. An older interpreter reports
        # its marks as Cn and cannot name them, so the pair is pinned only
        # where the code points exist; nothing is silently skipped in the
        # nasal-sign table test above.
        if unicodedata.category("\U000113ca") != "Cn":
            pairs.append(("Tulu-Tigalari candra anunasika vs anusvara",
                          "\U000113ca", "\U000113cc"))
        for label, first, second in pairs:
            with self.subTest(label=label):
                self.assertTrue(_is_identity_mark(first))
                self.assertTrue(_is_identity_mark(second))
                self.assertNotIn(first, _CANDRABINDU_ANUSVARA)
                self.assertNotIn(second, _CANDRABINDU_ANUSVARA)
                self.assertNotEqual(_identity_key("a" + first),
                                    _identity_key("a" + second))

    def test_mark_order_is_fixed_without_merging_different_marks(self):
        """NFC does not order a class-0 sign against a tone mark.

        Thai `กิ่`/`ก่ิ`, Lao `ກິ່`/`ກ່ິ` and Khmer `កំុ`/`កុំ` are the same
        spelling typed in either order, so the key sorts each run of kept
        marks. Names carrying different marks must still split.
        """
        same = [
            ("Thai", "\u0e01\u0e34\u0e48", "\u0e01\u0e48\u0e34"),
            ("Lao", "\u0e81\u0eb4\u0ec8", "\u0e81\u0ec8\u0eb4"),
            ("Khmer", "\u1780\u17c6\u17bb", "\u1780\u17bb\u17c6"),
            # The key also folds these stacks even when order matters.
            ("Tibetan", "\u0f40\u0fb2\u0fad", "\u0f40\u0fad\u0fb2"),
            ("Myanmar", "\u1019\u103b\u103d", "\u1019\u103d\u103b"),
        ]
        for script, first, second in same:
            with self.subTest(script=script):
                self.assertEqual(_identity_key(first), _identity_key(second))
        different = [
            ("Thai tone", "\u0e01\u0e34\u0e48", "\u0e01\u0e34\u0e49"),
            ("Lao tone", "\u0e81\u0eb4\u0ec8", "\u0e81\u0eb4\u0ec9"),
            ("Khmer mark", "\u1780\u17c6\u17bb", "\u1780\u17c6\u17b7"),
            ("Tibetan subjoined letter", "\u0f40\u0fb2\u0fad", "\u0f40\u0fb2\u0fb3"),
            ("Myanmar medial", "\u1019\u103b\u103d", "\u1019\u103b\u103e"),
        ]
        for script, first, second in different:
            with self.subTest(script=script):
                self.assertNotEqual(_identity_key(first), _identity_key(second))

    def test_lao_cancellation_and_thai_thanthakhat_are_kept(self):
        # U+0ECC is Lao's counterpart of Thai THANTHAKHAT U+0E4C, which was
        # already kept: both are identity marks, not optional decoration.
        self.assertNotEqual(_identity_key("\u0e81\u0ecc"),
                            _identity_key("\u0e81"))
        self.assertNotEqual(_identity_key("\u0e01\u0e4c"),
                            _identity_key("\u0e01"))

    def test_nko_and_bassa_vah_tone_marks_keep_names_distinct(self):
        # Their tone marks are required; before this they were outside the
        # script gate and folded away.
        self.assertNotEqual(_identity_key("\u07ca\u07eb"),
                            _identity_key("\u07ca\u07ec"))
        self.assertNotEqual(_identity_key("\u07ca\u07eb"),
                            _identity_key("\u07ca"))
        self.assertNotEqual(_identity_key("\U00016ad0\U00016af0"),
                            _identity_key("\U00016ad0\U00016af1"))

    def test_protected_labels_keep_their_own_key(self):
        """A required mark appended to a Latin word makes a different label.

        `UNKNOWNि` is not the protected `UNKNOWN`: the key keeps the
        Devanagari vowel sign, so the label is distinct. main's fold dropped
        the sign and therefore refused this merge; head allows it, which the
        gate found consistent and not exploitable, because plain
        `UNKNOWN`/`NARRATOR` stay protected and the suffixed label still needs
        an explicit alias. Pinned rather than changed: refusing it would need
        a second key for the protected check.
        """
        self.assertFalse(is_speaker_merge_allowed("UNKNOWN", "Bob"))
        self.assertTrue(is_speaker_merge_allowed("UNKNOWN\u093f", "Bob"))

    def test_stress_cantillation_and_decoration_marks_fold(self):
        """Optional marks fold even inside a kept abugida script."""
        pairs = [
            ("राम", "रा\u0951म"),           # U+0951 Devanagari stress udatta
            ("राम", "रा\u0952म"),           # U+0952 Devanagari stress anudatta
            ("राम", "रा\u0953म"),           # U+0953 Devanagari grave accent
            ("राम", "रा\u0954म"),           # U+0954 Devanagari acute accent
            ("ཀ", "ཀ\u0f35"),               # TIBETAN MARK NGAS BZUNG NYI ZLA
            ("ཀ", "ཀ\u0f37"),               # TIBETAN MARK NGAS BZUNG SGOR RTAGS
            ("ཀ", "ཀ\u0f86"),               # TIBETAN SIGN LCI RTAGS
            ("ཀ", "ཀ\u0f87"),               # TIBETAN SIGN YANG RTAGS
            ("ক", "ক\u09fe"),                # BENGALI SANDHI MARK
            ("क", "क\U0001145e"),              # NEWA SANDHI MARK
            ("क", "क\U000111c9"),              # SHARADA SANDHI MARK
            ("\u1b13", "\u1b13\u1b6b"),      # BALINESE MUSICAL SYMBOL COMBINING
            ("\u1b13", "\u1b13\u1b73"),      # ... and the last of the run
            ("ਕ", "ਕ\u0a51"),                # GURMUKHI SIGN UDAAT (stress)
            ("ਕ", "ਕ\u0a75"),                # GURMUKHI SIGN YAKASH (stress)
            ("\U00011600", "\U00011600\U00011640"),   # MODI ARDHACANDRA
            ("\U00011a00", "\U00011a00\U00011a37"),   # ZANABAZAR CANDRA WITH ORNAMENT
            ("\u0f40", "\u0f40\u0f18"),      # TIBETAN ASTROLOGICAL
            ("\u0f40", "\u0f40\u0f19"),      # TIBETAN ASTROLOGICAL
            ("\u0f40", "\u0f40\u0f39"),      # TIBETAN TSA -PHRU
            ("\u0f40", "\u0f40\u0fc6"),      # TIBETAN SYMBOL PADMA GDAN
            ("\u1a20", "\u1a20\u1a7f"),      # TAI THAM CRYPTOGRAMMIC DOT
            ("\u0e01", "\u0e01\u0e4e"),      # THAI YAMAKKAN
            ("\u0b15", "\u0b15\u0b55"),      # ORIYA OVERLINE
        ]
        for first, second in pairs:
            with self.subTest(first=first, second=second):
                self.assertEqual(_identity_key(first), _identity_key(second))

    def test_required_marks_in_late_scripts_keep_names_distinct(self):
        """Scripts whose required marks were still folded must split."""
        pairs = [
            ("Thaana vowels", "ހަސަން", "ހުސެން"),
            ("Kayah Li tone", "\ua90a", "\ua90a\ua92b"),
            ("Miao vowel", "\U00016f00", "\U00016f00\U00016f54"),
            ("Miao tone", "\U00016f00", "\U00016f00\U00016f8f"),
            ("Wancho tone", "\U0001e2c0", "\U0001e2c0\U0001e2ec"),
            ("Nyiakeng tone", "\U0001e100", "\U0001e100\U0001e130"),
        ]
        for script, first, second in pairs:
            with self.subTest(script=script):
                self.assertNotEqual(_identity_key(first), _identity_key(second))

    def test_mahajani_nukta_folds_like_every_nukta(self):
        # Mahajani's only mark is the nukta, so it makes no new name.
        self.assertEqual(_identity_key("\U00011150"),
                         _identity_key("\U00011150\U00011173"))

    def test_optional_diacritics_fold_exactly_as_before(self):
        """The pairs main already merged must stay merged.

        Latin/Greek/Cyrillic accents (including the ones casefold introduces),
        Arabic harakat and Hebrew niqqud are optional: they do not make a new
        name, so they fold away.
        """
        pairs = [
            ("İbrahim", "Ibrahim"),              # casefold makes U+0307
            ("İSMAİL", "ISMAIL"),
            ("مُحَمَّد", "محمد"),                   # Arabic harakat
            ("رَام", "رام"),
            ("שָׁלוֹם", "שלום"),                    # Hebrew niqqud
            ("ǰ", "j"), ("ẖ", "h"), ("ẗ", "t"), ("ẘ", "w"), ("ẙ", "y"),
            ("ΐ", "ι"), ("ΰ", "υ"), ("ῦ", "υ"), ("ᾶ", "α"),
        ]
        for first, second in pairs:
            with self.subTest(first=first, second=second):
                self.assertEqual(_identity_key(first), _identity_key(second))

    def test_precomposed_greek_varia_folds_to_its_base_letter(self):
        # Precomposed Greek accents decompose under NFD when the base is Greek,
        # so `ὺ` (U+1F7A), `υ\u0300` and plain `υ` all share one key (#2378).
        self.assertEqual("υ", _identity_key("ὺ"))
        self.assertEqual("υ", _identity_key("υ\u0300"))
        self.assertEqual(_identity_key("ὺ"), _identity_key("υ"))

    def test_controls_and_latin_keys_are_unchanged(self):
        """Representative keys keep their contract, with Latin accents folded."""
        expected = {
            "Ram": "ram", "Rama": "rama",
            "MR SMITH": "mrsmith", "MRS SMITH": "mrssmith",
            "김민수": "김민수", "김민소": "김민소",
            "สมชาย": "สมชาย", "สมชย": "สมชย",
            "R UDEUS": "rudeus", "RuDeUs": "rudeus",
            "SUBARU'S": "subarus", "MR. SMITH": "mrsmith",
            "Má": "ma", "Ma": "ma",
        }
        for name, key in expected.items():
            with self.subTest(name=name):
                self.assertEqual(key, _identity_key(name))

    def test_latin_accents_match_across_composed_decomposed_and_plain_forms(self):
        decomposed = "JOSE\u0301"
        self.assertEqual(_identity_key("JOSÉ"), _identity_key(decomposed))
        self.assertEqual(_identity_key("JOSÉ"), _identity_key("JOSE"))
        self.assertEqual("jose", _identity_key("José"))
        self.assertEqual(_identity_key("Nguyễn"), _identity_key("Nguye\u0302\u0303n"))
        self.assertEqual(_identity_key("Nguyễn"), _identity_key("Nguyen"))
        # Casefold decomposes ǰ into j plus a combining caron; that mark is
        # not part of an abugida, so it folds away and matches plain j.
        self.assertEqual(_identity_key("ǰ"), _identity_key("J\u030C"))
        self.assertEqual(_identity_key("ǰ"), _identity_key("j"))

    def test_casefold_and_optional_diacritics_merge_end_to_end(self):
        result = stabilize_speaker_identities(
            [_entry("İBRAHİM"), _entry("Ibrahim")], ["İBRAHİM"])
        self.assertEqual(["İBRAHİM", "İBRAHİM"],
                         [entry["speaker"] for entry in result["entries"]])
        self.assertEqual("İBRAHİM",
                         resolve_speaker_label("Ibrahim", ["İBRAHİM"]))
        result = stabilize_speaker_identities(
            [_entry("مُحَمَّد"), _entry("محمد")], ["مُحَمَّد"])
        self.assertEqual(["مُحَمَّد", "مُحَمَّد"],
                         [entry["speaker"] for entry in result["entries"]])
        self.assertEqual("مُحَمَّد",
                         resolve_speaker_label("محمد", ["مُحَمَّد"]))

    def test_two_devanagari_names_are_not_relabelled_by_stabilization(self):
        entries = [_entry("राम"), _entry("रमा")]
        result = stabilize_speaker_identities(entries, ["राम", "रमा"])
        self.assertEqual(["राम", "रमा"],
                         [entry["speaker"] for entry in result["entries"]])
        self.assertEqual([], result["changes"])
        self.assertEqual({"राम", "रमा"}, set(result["speakers"]))

    def test_the_order_of_arrival_does_not_change_the_outcome(self):
        result = stabilize_speaker_identities(
            [_entry("सता"), _entry("सीता")], ["सीता", "सता"])
        self.assertEqual(["सता", "सीता"],
                         [entry["speaker"] for entry in result["entries"]])
        self.assertEqual([], result["changes"])

    def test_a_saved_script_reloaded_from_disk_keeps_both_speakers(self):
        """Saved books store the labels, not the key, so reload re-derives it."""
        entries = json.loads(json.dumps([_entry("राम"), _entry("रमा")]))
        result = stabilize_speaker_identities(entries, ["राम", "रमा"])
        self.assertEqual(["राम", "रमा"],
                         [entry["speaker"] for entry in result["entries"]])

    def test_punctuation_and_spacing_still_fold_one_devanagari_name(self):
        result = stabilize_speaker_identities([_entry(" राम "), _entry("राम।")],
                                              ["राम"])
        self.assertEqual(["राम", "राम"],
                         [entry["speaker"] for entry in result["entries"]])

    def test_label_lookup_keeps_combining_mark_names_apart(self):
        labels = ["सीता", "सता"]
        self.assertEqual("सीता", resolve_speaker_label("सीता ", labels))
        self.assertIsNone(resolve_speaker_label("सता", ["सीता"]))
        self.assertEqual({"सीता", "सता"}, set(get_speaker_label_index(labels)))

    def test_alias_registry_does_not_report_a_false_target_conflict(self):
        """Two distinct names may each have their own canonical.

        Under the old key both variants folded to `रम`, so the second target
        looked like a conflicting normalization and the whole registry was
        refused. They are different characters, so both edges are valid.
        """
        registry = get_validated_alias_map({"राम": "रामजी", "रमा": "रमेश"})
        self.assertEqual({"राम": "रामजी", "रमा": "रमेश"}, registry)


class SplitNameSpellingTest(unittest.TestCase):
    """The best-formed spelling wins, not the first-arrived one.

    THE BUG. Generating seriesa18, the model emitted `R UDEUS` 86 times and
    `RUDEUS` 16 - the name split after its first letter, which happened to
    exactly one character in three books (every other capitalised name came
    through whole). Both spellings normalise to the same identity, so they were
    already being merged; the canonical was simply whichever arrived first, and
    the split one arrived first. All 102 lines in that book and 137 in
    seriesa23 ended up attributed to a person no cast list contains, so they
    match no voice.
    """

    def test_the_intact_spelling_wins_even_when_the_split_one_comes_first(self):
        out = stabilize_speaker_identities([
            {"speaker": "R UDEUS", "text": "first"},
            {"speaker": "RUDEUS", "text": "second"},
        ])
        self.assertEqual(["RUDEUS", "RUDEUS"],
                         [e["speaker"] for e in out["entries"]])
        self.assertIn("RUDEUS", out["speakers"])
        self.assertNotIn("R UDEUS", out["speakers"])

    def test_a_genuinely_multi_word_name_is_left_alone(self):
        """The repair must not glue real names together: these have no
        alternative spelling, so there is nothing to prefer."""
        names = ["NORTH KING WII TAA", "OLD MAN", "KNUCKLE GUARD"]
        out = stabilize_speaker_identities([{"speaker": n, "text": "x"} for n in names])
        self.assertEqual(names, [e["speaker"] for e in out["entries"]])

    def test_the_roster_still_wins_over_both_spellings(self):
        # An explicit cast list is the caller's own answer and outranks
        # anything inferred from how the model happened to write it.
        out = stabilize_speaker_identities(
            [{"speaker": "R UDEUS", "text": "a"}, {"speaker": "RUDEUS", "text": "b"}],
            established_speakers=["Rudeus"])
        self.assertEqual(["Rudeus", "Rudeus"], [e["speaker"] for e in out["entries"]])

    def test_the_change_is_recorded_so_it_can_be_audited(self):
        out = stabilize_speaker_identities([
            {"speaker": "R UDEUS", "text": "first"},
            {"speaker": "RUDEUS", "text": "second"},
        ])
        kinds = {c["type"] for c in out["changes"]}
        self.assertIn("speaker_spelling", kinds)


class FinishedScriptRepairTest(unittest.TestCase):
    """A script already saved with the broken name must still be repairable.

    Preferring the better spelling only helps while both exist. In seriesa18's
    saved script they do not: generation had already collapsed `RUDEUS` onto
    `R UDEUS` line by line, leaving 67 of the broken form and none of the good
    one. The book's own prose is the evidence - it says "Rudeus" 123 times and
    "R udeus" never.
    """

    def test_a_split_name_is_rejoined_when_the_prose_confirms_it(self):
        out = stabilize_speaker_identities([
            {"speaker": "R UDEUS", "text": "『Ariel-sama.』"},
            {"speaker": "NARRATOR", "text": "Rudeus turned to look at her."},
        ])
        self.assertEqual("RUDEUS", out["entries"][0]["speaker"])

    def test_nothing_is_joined_without_that_evidence(self):
        """`J SMITH` is a person, not a typo. Guessing invents a character."""
        out = stabilize_speaker_identities([
            {"speaker": "J SMITH", "text": "He said nothing at all."},
        ])
        self.assertEqual("J SMITH", out["entries"][0]["speaker"])

    def test_a_two_word_name_is_not_glued_together(self):
        out = stabilize_speaker_identities([
            {"speaker": "OLD MAN", "text": "The old man walked away."},
        ])
        self.assertEqual("OLD MAN", out["entries"][0]["speaker"])

    def test_the_repair_is_recorded(self):
        out = stabilize_speaker_identities([
            {"speaker": "R UDEUS", "text": "Rudeus said so himself."},
        ])
        self.assertIn("speaker_split_repair", {c["type"] for c in out["changes"]})


class AliasRegistryBoundaryAndConflictTests(unittest.TestCase):
    def test_alias_registry_count_and_name_length_boundaries(self):
        at_limit = {f"v{i}": f"c{i}" for i in range(10000)}
        validated = get_validated_alias_map(at_limit)
        self.assertEqual(10000, len(validated))

        over_limit = dict(at_limit)
        over_limit["v10000"] = "c10000"
        with self.assertRaises(ValueError):
            get_validated_alias_map(over_limit)

        max_name = "a" * 1024
        max_target = "b" * 1024
        self.assertEqual({max_name: max_target},
                         get_validated_alias_map({max_name: max_target}))
        with self.assertRaises(ValueError):
            get_validated_alias_map({"a" * 1025: "b"})
        with self.assertRaises(ValueError):
            get_validated_alias_map({"a": "b" * 1025})

    def test_alias_registry_stripped_and_normalized_target_conflicts(self):
        # Two raw keys stripping to the same variant with different exact targets.
        with self.assertRaises(ValueError):
            get_validated_alias_map({" A": "B", "A": "b"})

        # Two raw keys stripping to the same variant with the same target.
        self.assertEqual({"A": "B"},
                         get_validated_alias_map({"A": "B", "A ": "B"}))

        # Two spellings of one identity pointing to the same canonical target.
        self.assertEqual({"A": "B", "a": "B"},
                         get_validated_alias_map({"A": "B", "a": "B"}))

        # Two spellings of one identity pointing to conflicting canonical targets.
        with self.assertRaises(ValueError):
            get_validated_alias_map({"A": "B", "a": "C"})

    def test_alias_registry_rejects_empty_variant_or_target(self):
        # Stripping happens before this check, so whitespace-only is empty too.
        for value in ({"": "A"}, {" ": "A"}, {"A": ""}, {"A": " "}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                get_validated_alias_map(value)


class SpeakerIdentityEdgeAndAuditTests(unittest.TestCase):
    def test_empty_and_missing_speakers_pass_through_unchanged(self):
        entries = [
            {"speaker": None, "text": "a"},
            {"speaker": "", "text": "b"},
            {"text": "d"},
        ]
        result = stabilize_speaker_identities(
            entries, established_speakers=[None, "", "ALICE", "ALICE"])
        self.assertEqual(entries, result["entries"])
        self.assertEqual([], result["changes"])
        self.assertEqual([], result["review"])
        self.assertEqual(["ALICE"], result["speakers"])

        # Whitespace-only speaker passes through unchanged with no change or sentinel.
        ws_entries = [{"speaker": "   ", "text": "c"}]
        ws_result = stabilize_speaker_identities(ws_entries, established_speakers=["ALICE"])
        self.assertEqual(ws_entries, ws_result["entries"])
        self.assertEqual([], ws_result["changes"])
        self.assertEqual(["ALICE"], ws_result["speakers"])

        self.assertEqual("", _identity_key(None))
        self.assertEqual("", _identity_key(""))
        self.assertFalse(is_group_speaker_label(None))

        report = build_speaker_consistency_report(
            ["not-a-dict", {"speaker": None}, {"speaker": ""}, {"speaker": "ALICE"}])
        self.assertEqual(1, report["speaker_count"])
        self.assertEqual(
            [{"speaker": "ALICE", "entry_count": 1, "first_entry_numbers": [4]}],
            report["speakers"],
        )

    def test_stabilization_continues_past_non_dict_and_non_matching_entries(self):
        # First loop: non-dict entry before a variant that must be canonicalized.
        out_id = stabilize_speaker_identities(
            ["not-a-dict", {"speaker": " roswaal ", "text": "hello"}],
            established_speakers=["ROSWAAL"],
        )
        self.assertEqual("ROSWAAL", out_id["entries"][1]["speaker"])
        self.assertEqual(
            [{"type": "speaker_identity", "entry_number": 2,
              "before": " roswaal ", "after": "ROSWAAL"}],
            out_id["changes"],
        )

        # Spelling pass: non-dict and roster speaker before split/intact pair.
        out_spell = stabilize_speaker_identities(
            ["not-a-dict",
             {"speaker": "EMILIA", "text": "x"},
             {"speaker": "R UDEUS", "text": "a"},
             {"speaker": "RUDEUS", "text": "b"}],
            established_speakers=["EMILIA"],
        )
        self.assertEqual("RUDEUS", out_spell["entries"][2]["speaker"])
        self.assertEqual("RUDEUS", out_spell["entries"][3]["speaker"])
        self.assertIn(
            {"type": "speaker_spelling", "entry_number": 3,
             "before": "R UDEUS", "after": "RUDEUS"},
            out_spell["changes"],
        )

        # Split-repair pass: non-dict and non-split speaker before split name.
        out_split = stabilize_speaker_identities([
            "not-a-dict",
            {"speaker": "NARRATOR", "text": "Rudeus arrived."},
            {"speaker": "R UDEUS", "text": "Hello."},
        ])
        self.assertEqual("RUDEUS", out_split["entries"][2]["speaker"])
        self.assertEqual(
            [{"type": "speaker_split_repair",
              "before": "R UDEUS", "after": "RUDEUS"}],
            out_split["changes"],
        )

    def test_audit_records_entry_numbers_and_speaker_list_order(self):
        out = stabilize_speaker_identities([
            {"speaker": "BOB", "text": "hi"},
            {"speaker": "R UDEUS", "text": "a"},
            {"speaker": "ALICE", "text": "b"},
            {"speaker": "RUDEUS", "text": "c"},
            {"speaker": "ROSWAL", "text": "d"},
        ], established_speakers=["ROSWAAL"])

        self.assertEqual(["ROSWAAL", "BOB", "ALICE", "ROSWAL", "RUDEUS"],
                         out["speakers"])
        # 0.9231 (and 0.9524/0.90 below) are the review payload's SequenceMatcher
        # similarity values shown by the UI, pinned as a contract, not an internal detail.
        self.assertEqual(
            [{"entry_number": 5, "speaker": "ROSWAL",
              "candidates": [{"speaker": "ROSWAAL", "similarity": 0.9231}]}],
            out["review"],
        )
        self.assertIn(
            {"type": "speaker_identity", "entry_number": 4,
             "before": "RUDEUS", "after": "R UDEUS"},
            out["changes"],
        )
        self.assertIn(
            {"type": "speaker_spelling", "entry_number": 2,
             "before": "R UDEUS", "after": "RUDEUS"},
            out["changes"],
        )
        self.assertIn(
            {"type": "speaker_spelling", "entry_number": 4,
             "before": "R UDEUS", "after": "RUDEUS"},
            out["changes"],
        )

    def test_consistency_report_entry_index_cap_and_suggestion_deduplication(self):
        entries = [{"speaker": "ALICE"} for _ in range(7)]
        review = [
            {"entry_number": 2, "speaker": "ROSWAL",
             "candidates": [{"speaker": "ROSWAAL", "similarity": 0.9231}]},
            {"entry_number": 4, "speaker": "ROSWAL",
             "candidates": [{"speaker": "ROSWAAL", "similarity": 0.9231}]},
            {"entry_number": 5, "speaker": "ROSWAA",
             "candidates": [{"speaker": "ROSWAAL", "similarity": 0.9231}]},
            {"entry_number": 6, "speaker": "ROSWAL",
             "candidates": [{"speaker": "ROSWEL", "similarity": 0.90}]},
        ]
        report = build_speaker_consistency_report(entries, review)
        self.assertEqual(
            [{"speaker": "ALICE", "entry_count": 7,
              "first_entry_numbers": [1, 2, 3, 4, 5]}],
            report["speakers"],
        )
        self.assertEqual(
            [
                {"speaker": "ROSWAL",
                 "candidates": [{"speaker": "ROSWAAL", "similarity": 0.9231}],
                 "example_entry_number": 2},
                {"speaker": "ROSWAA",
                 "candidates": [{"speaker": "ROSWAAL", "similarity": 0.9231}],
                 "example_entry_number": 5},
                {"speaker": "ROSWAL",
                 "candidates": [{"speaker": "ROSWEL", "similarity": 0.90}],
                 "example_entry_number": 6},
            ],
            report["review_suggestions"],
        )

    def test_best_spelling_wins_when_the_split_spelling_was_seen_first(self):
        # The canonicals best-spelling filter and the later final-speaker pass
        # both keep the intact spelling: the split form is never a second speaker.
        out = stabilize_speaker_identities([
            {"speaker": "R UDEUS", "text": "a"},
            {"speaker": "RUDEUS", "text": "b"},
        ])
        self.assertEqual(["RUDEUS"], out["speakers"])
        self.assertEqual(["RUDEUS", "RUDEUS"],
                         [entry["speaker"] for entry in out["entries"]])

    def test_whitespace_and_silent_only_speakers_are_excluded_from_speakers_list(self):
        # Empty-looking labels (whitespace and/or silent word characters) pass
        # through untouched on the entries and never leak into result["speakers"].
        for label in ("   ", "\t\n", "\u00ad", "\u2060", " \u00ad ", "\u00ad \u00ad"):
            with self.subTest(label=repr(label)):
                entries = [{"speaker": label, "text": "Hello."}]
                with_roster = stabilize_speaker_identities(
                    entries, established_speakers=["ALICE"])
                self.assertEqual(["ALICE"], with_roster["speakers"])
                self.assertEqual(entries, with_roster["entries"])
                self.assertEqual([], with_roster["changes"])
                self.assertEqual([], with_roster["review"])

                without_roster = stabilize_speaker_identities(entries)
                self.assertEqual([], without_roster["speakers"])
                self.assertEqual(entries, without_roster["entries"])
                self.assertEqual([], without_roster["changes"])

        # Empty-looking roster entries are also skipped.
        roster_out = stabilize_speaker_identities(
            [{"speaker": "ALICE", "text": "Hello."}],
            established_speakers=["   ", "\t\n", "\u00ad", "\u2060", "\u00ad \u00ad", "ALICE"],
        )
        self.assertEqual(["ALICE"], roster_out["speakers"])

        # Mixed with real names: order is preserved and no duplicates are added.
        mixed_entries = [
            {"speaker": "   ", "text": "1"},
            {"speaker": "BOB", "text": "2"},
            {"speaker": "\t\n", "text": "3"},
            {"speaker": "CHARLIE", "text": "4"},
            {"speaker": "\u00ad", "text": "5"},
            {"speaker": "BOB", "text": "6"},
            {"speaker": "\u2060", "text": "7"},
            {"speaker": "ALICE", "text": "8"},
        ]
        mixed = stabilize_speaker_identities(
            mixed_entries, established_speakers=["ALICE"])
        self.assertEqual(["ALICE", "BOB", "CHARLIE"], mixed["speakers"])
        self.assertEqual(mixed_entries, mixed["entries"])
        self.assertEqual([], mixed["changes"])

        # Real names with surrounding whitespace keep unchanged behaviour.
        padded = stabilize_speaker_identities(
            [{"speaker": "  BOB  ", "text": "hi"},
             {"speaker": "\tALICE\n", "text": "hey"}],
            established_speakers=["ALICE"],
        )
        self.assertEqual(["ALICE", "BOB"], padded["speakers"])
        self.assertEqual(
            [{"speaker": "BOB", "text": "hi"}, {"speaker": "ALICE", "text": "hey"}],
            padded["entries"],
        )
        self.assertEqual(
            [{"type": "speaker_identity", "entry_number": 1,
              "before": "  BOB  ", "after": "BOB"},
             {"type": "speaker_identity", "entry_number": 2,
              "before": "\tALICE\n", "after": "ALICE"}],
            padded["changes"],
        )

        # Caller roster spelling with internal spacing stays byte-identical with no duplicate.
        spaced_roster = stabilize_speaker_identities(
            [{"speaker": "ALICE  BOB", "text": "hi"}],
            established_speakers=["ALICE  BOB"],
        )
        self.assertEqual(["ALICE  BOB"], spaced_roster["speakers"])
        self.assertEqual("ALICE  BOB", spaced_roster["entries"][0]["speaker"])

    def test_empty_looking_entry_is_never_rewritten_beside_a_punctuation_only_label(self):
        # "-" has `_identity_key` "", the same key an empty-looking label folds
        # to. These entries must stay untouched in either arrival order and
        # must never produce a change record (review 2403 rev1, finding 2).
        for label in ("\u00ad \u00ad", "   ", "\u00ad", ""):
            for label_first in (True, False):
                empty = {"speaker": label, "text": "a"}
                punct = {"speaker": "-", "text": "b"}
                entries = [empty, punct] if label_first else [punct, empty]
                with self.subTest(label=repr(label), label_first=label_first):
                    out = stabilize_speaker_identities(copy.deepcopy(entries))
                    self.assertEqual(entries, out["entries"])
                    self.assertEqual([], out["changes"])
                    self.assertEqual(["-"], out["speakers"])

        # An empty-looking entry skips only itself: entries after it still get
        # the best-spelling pass (mutation `continue` -> `break` would not).
        later = stabilize_speaker_identities([
            {"speaker": "\u00ad \u00ad", "text": "a"},
            {"speaker": "R UDEUS", "text": "b"},
            {"speaker": "RUDEUS", "text": "c"},
        ])
        self.assertEqual(["RUDEUS", "RUDEUS"],
                         [entry["speaker"] for entry in later["entries"][1:]])

    def test_consistency_report_skips_empty_looking_labels_without_merging_spellings(self):
        entries = [{"speaker": "\u00ad \u00ad", "text": "a"},
                   {"speaker": "ALICE", "text": "b"},
                   {"speaker": "ALICE  BOB", "text": "c"},
                   {"speaker": "-", "text": "d"}]
        out = stabilize_speaker_identities(entries)
        report = build_speaker_consistency_report(out["entries"], out["review"])
        self.assertEqual(
            [{"speaker": "-", "entry_count": 1, "first_entry_numbers": [4]},
             {"speaker": "ALICE", "entry_count": 1, "first_entry_numbers": [2]},
             {"speaker": "ALICE BOB", "entry_count": 1, "first_entry_numbers": [3]}],
            report["speakers"],
        )
        # Emptiness is decided by the helper; the usage row keeps the trimmed
        # spelling, so caller spellings with one and two spaces stay separate.
        spaced = build_speaker_consistency_report(
            [{"speaker": "ALICE  BOB"}, {"speaker": "ALICE BOB"}])
        self.assertEqual(["ALICE  BOB", "ALICE BOB"],
                         [item["speaker"] for item in spaced["speakers"]])

    def test_audit_script_treats_an_empty_looking_speaker_as_missing(self):
        from script_preflight import audit_script

        for label in ("   ", "\u00ad", "\u00ad \u00ad"):
            with self.subTest(label=repr(label)):
                report = audit_script(
                    [{"speaker": label, "text": "Hello there.",
                      "instruct": "Calm."}], "Hello there.")
                self.assertIn("missing_speaker",
                              [f["code"] for f in report["findings"]
                               if f["severity"] == "blocking"])

    def test_merge_allowed_removes_silent_characters_before_collapsing(self):
        # A silent character next to a space used to leave a stray double space,
        # so the same group label was refused as a merge (review finding 4c).
        self.assertTrue(is_speaker_merge_allowed("RAM AND \u00ad REM", "RAM AND REM"))
        self.assertTrue(is_speaker_merge_allowed("RAM AND REM", "RAM AND \u00ad REM"))
        self.assertFalse(is_speaker_merge_allowed("RAM AND \u00ad REM", "RAM AND REMO"))


class UnicodeScriptTableAndProtectionTests(unittest.TestCase):
    # An independent code point list catches edits to the production
    # name fragments. New marks require review when Unicode adds them.
    OPTIONAL_MARKS = {
        0x093C, 0x0951, 0x0952, 0x0953, 0x0954, 0x09BC, 0x09FE, 0x0A3C,
        0x0A51, 0x0A75, 0x0ABC, 0x0AFD, 0x0AFE, 0x0AFF, 0x0B3C, 0x0B55,
        0x0C3C, 0x0CBC, 0x0E4E, 0x0ECE, 0x0F18, 0x0F19, 0x0F35, 0x0F37,
        0x0F39, 0x0F86, 0x0F87, 0x0FC6, 0x1A7F, *range(0x1B6B, 0x1B74),
        0x1C37, 0x110BA, 0x111C9, 0x111CA, 0x11236, 0x112E9, 0x1133C,
        0x11446, 0x1145E, 0x114C3, 0x115C0, 0x11640, 0x116B7, 0x1183A,
        0x11943, 0x11A37, 0x11D42, 0x11F5A,
    }
    MARKED_SCRIPTS = (
        "DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL",
        "TELUGU", "KANNADA", "MALAYALAM", "SINHALA", "BRAHMI", "KAITHI",
        "KHOJKI", "KHUDAWADI", "SHARADA", "SIDDHAM", "TIRHUTA", "GRANTHA",
        "NEWA", "BHAIKSUKI", "MARCHEN", "MASARAM GONDI", "GUNJALA GONDI",
        "SOYOMBO", "ZANABAZAR SQUARE", "NANDINAGARI", "DIVES AKURU", "CHAKMA",
        "MODI", "TAKRI", "AHOM", "DOGRA", "SAURASHTRA", "SYLOTI NAGRI",
        "MEETEI MAYEK", "KHAROSHTHI", "LEPCHA", "LIMBU", "BUGINESE", "REJANG",
        "MAKASAR", "THAANA", "KAYAH LI", "MIAO", "WANCHO",
        "NYIAKENG PUACHUE HMONG", "NKO", "BASSA VAH", "THAI", "LAO", "TIBETAN",
        "MYANMAR", "KHMER", "BALINESE", "JAVANESE", "SUNDANESE", "BATAK",
        "CHAM", "TAGALOG", "HANUNOO", "BUHID", "TAGBANWA", "TAI THAM",
        "TAI VIET",
    )
    if int(unicodedata.unidata_version.split(".")[0]) >= 15:
        MARKED_SCRIPTS += ("KAWI",)
    if int(unicodedata.unidata_version.split(".")[0]) >= 16:
        MARKED_SCRIPTS += ("TULU-TIGALARI", "GURUNG KHEMA")

    def test_ukrainian_yi_loses_the_accent_but_i_and_y_stay_distinct(self):
        self.assertEqual(_identity_key("і"), _identity_key("ї"))
        self.assertNotEqual(_identity_key("и"), _identity_key("ї"))

    def test_every_identity_mark_script_row_preserves_its_marks(self):
        # Generated from _IDENTITY_MARK_SCRIPTS against the running
        # interpreter's unicodedata: no hand-picked list of 28 scripts can drift
        # away from the 69 rows again. Optional diacritics (nukta, stress
        # accents, Tibetan decoration) still fold; every required mark of a row
        # survives in the identity key.
        named_marks = []
        for code_point in range(0x110000):
            char = chr(code_point)
            if unicodedata.category(char) in ("Mn", "Mc"):
                name = unicodedata.name(char, "")
                if name:
                    named_marks.append((char, name))

        rows = set(_IDENTITY_MARK_SCRIPTS)
        for script in self.MARKED_SCRIPTS:
            self.assertIn(script, rows)
            marks = [(char, name) for char, name in named_marks
                     if name.startswith(script + " ")]
            with self.subTest(script=script):
                self.assertTrue(marks, f"{script} owns no Mn/Mc code point in this unicodedata")
            for char, name in marks:
                optional = ord(char) in self.OPTIONAL_MARKS
                with self.subTest(script=script, mark=name):
                    if optional:
                        self.assertFalse(_is_identity_mark(char))
                    else:
                        self.assertTrue(_is_identity_mark(char))
                        self.assertNotEqual(_identity_key("a" + char),
                                            _identity_key("a"))
        for script in rows - set(self.MARKED_SCRIPTS):
            marks = [name for _, name in named_marks
                     if name.startswith(script + " ")]
            with self.subTest(script=script):
                self.assertEqual([], marks)

    def test_extended_person_name_rejects_all_relation_words_and_digits(self):
        for relation in ("mother", "father", "sister", "brother", "daughter", "son"):
            with self.subTest(relation=relation):
                self.assertFalse(_is_extended_person_name(f"SUBARU {relation.upper()}", "SUBARU"))
        self.assertFalse(_is_extended_person_name("MAN 2", "MAN"))
        self.assertTrue(_is_extended_person_name("SUBARU NATSUKI", "SUBARU"))

        out = stabilize_speaker_identities(
            [_entry("SUBARU MOTHER"), _entry("SUBARU SON"), _entry("MAN 2")],
            ["SUBARU", "MAN"],
        )
        self.assertEqual([], out["review"])

    def test_uncertain_candidates_threshold_rounding_and_tie_break_order(self):
        # Default identity_keys=None path and 4-decimal rounding (12/13 -> 0.9231).
        self.assertEqual(
            [{"speaker": "ROSWAAL", "similarity": 0.9231}],
            _uncertain_candidates("ROSWAL", ["ROSWAAL"]),
        )
        # Exact 0.90 boundary (18/20) is included; lower similarity is excluded;
        # candidates are ordered by descending similarity then speaker name.
        candidates = _uncertain_candidates(
            "ABCDEFGHIJ",
            ["ZBCDEFGHIJ", "XBCDEFGHIJ", "ABCDEFGHIJK", "ZZZZZZZZZZ"],
        )
        self.assertEqual(
            [
                {"speaker": "ABCDEFGHIJK", "similarity": 0.9524},
                {"speaker": "XBCDEFGHIJ", "similarity": 0.9},
                {"speaker": "ZBCDEFGHIJ", "similarity": 0.9},
            ],
            candidates,
        )

    def test_group_keywords_describe_the_speaker_only_in_the_head_phrase(self):
        self.assertEqual(("THE TWINS", None), get_speaker_label_head("THE TWINS"))
        self.assertEqual(("THE TWINS ", "of"), get_speaker_label_head("THE TWINS OF VERONA"))
        for label, expected in (
            ("THE IN-HOUSE CHORUS", ("THE IN-HOUSE CHORUS", None)),
            ("THE IN-CROWD", ("THE IN-CROWD", None)),
            ("THE OUT-OF-TOWN CROWD", ("THE OUT-OF-TOWN CROWD", None)),
            ("AN ON-STAGE CHOIR", ("AN ON-STAGE CHOIR", None)),
            ("AN ON-STAGE CHORUS", ("AN ON-STAGE CHORUS", None)),
            ("THE STAND-IN CHORUS", ("THE STAND-IN CHORUS", None)),
            ("IN-CROWD", ("IN-CROWD", None)),
            ("THE IN-HOUSE LEADER OF THE CHORUS", ("THE IN-HOUSE LEADER ", "of")),
            ("THE OUT-OF-TOWN LEADER OF THE CHORUS", ("THE OUT-OF-TOWN LEADER ", "of")),
            ("A GUIDE-FOR-THE-GROUP", ("A GUIDE-", "for")),
            ("THE WES-OF-THE-WEST", ("THE WES-", "of")),
            ("THE MRS.-OF-THE-HOUSE", ("THE MRS.-", "of")),
            ("THE CO-EDS-OF-THE-WEST", ("THE CO-EDS-", "of")),
            ("THE STAND-IN", ("THE STAND-", "in")),
            ("-IN CHORUS", ("-IN CHORUS", None)),
            ("A SCOUT.IN THE CROWD", ("A SCOUT.", "in")),
            ("A SCOUT IN.THE CROWD", ("A SCOUT ", "in")),
            ("IN THE CROWD-", ("", "in")),
            ("MAN OF", ("MAN ", "of")),
            ("A " + "X" * 260 + " OF", ("A " + "X" * 260 + " ", "of")),
        ):
            with self.subTest(head_label=label):
                self.assertEqual(expected, get_speaker_label_head(label))
        self.assertIs(False, _is_compound_modifier_preposition("A MAN IN THE CROWD", 6, 8))
        self.assertEqual(("CAT AND BOB", True, False),
                         get_speaker_head_after_possessive("ALICE'S CAT AND BOB"))
        self.assertIs(False, is_plural_speaker_head("BENNETS"))
        self.assertIs(True, is_plural_speaker_head(head_text="THE HIKERS"))
        with self.assertRaises(TypeError):
            is_plural_speaker_head("THE HIKERS", "of")
        for prep in ("of", "in", "with", "from", "on", "off", "at", "by", "for", "to", "without",
                     "into", "onto", "upon", "over", "under", "near", "behind", "beside",
                     "about", "around", "between", "through", "outside", "inside", "aboard"):
            with self.subTest(preposition=prep):
                self.assertFalse(is_group_speaker_label(f"A SCOUT {prep} THE CROWD"))
        for label in ("THE MOTHER OF THE TWINS", "a man in the crowd",
                      "THE LEADER OF THE CHORUS", "THE FRIEND OF EVERYONE",
                      "THE MAN OF MANY VOICES", "A GUIDE-FOR-THE-GROUP",
                      "THE IN-HOUSE LEADER OF THE CHORUS",
                      "THE OUT-OF-TOWN LEADER OF THE CHORUS",
                      "THE EX-MRS", "THE EX-MRS.", "THE EX-MS", "BOB'S EX-MRS",
                      "THE WES-OF-THE-WEST", "THE MRS.-OF-THE-HOUSE",
                      "THE TWINS' MOTHER", "THE BOYS' MOTHER IN THE CROWD",
                      "THE OTHER OF THE TWINS", "MAN TWO IN THE CROWD",
                      "THE TWO-FACED MAN IN THE CROWD",
                      "THE MOST FAMOUS LEADER OF THE CHORUS",
                      "THE ALL-POWERFUL KING OF THE CROWD",
                      "THE PRINCESS IN THE CROWD", "THE GENIUS IN THE CROWD",
                      "THE MARQUIS IN THE CROWD", "THE CHAOS IN THE CROWD",
                      "THE ATLAS IN THE CROWD",
                      "TWO MEN IN TOWN", "THE GUARDS OF THE GATE",
                      "THE MEN.", "THE GUARDS.", "THE CLASS.",
                      "THE JURY FOREPERSON", "THE POLICE DETECTIVE",
                      "THE CHOIR ORGANIST", "THE CLASS CLOWN",
                      "LADY HANDS", "LADY HANDS IN THE CROWD",
                      "THE OLD DR. A. B. WATERS FROM TOWN",
                      "THE OLD DR. A. B. WATERS FROM THE CROWD",
                      "ELIAS WATERS FROM THE CROWD",
                      "THE WOMEN", "IN TOWN", "THE EX-GUARDS", "THE EX-SOLDIERS"):
            with self.subTest(label=label):
                self.assertFalse(is_group_speaker_label(label))
                self.assertTrue(is_speaker_merge_allowed(label, "CLARA"))
                self.assertTrue(is_speaker_merge_allowed("CLARA", label))
        for label in ("THE TWINS OF VERONA", "THE CROWD IN THE SQUARE", "THE TOWN CHORUS",
                      "THE CHORUS SURROUNDING THE CONDUCTOR",
                      "THE CHORUS AUDITIONING A NEW MEMBER",
                      "THE VOICES IN THE HALL", "BOTH", "EVERYONE", "UNISON", "TOGETHER",
                      "IN UNISON", "(IN CHORUS)", "THE GROUP FROM TOWN", "A MAN IN BLACK (DUAL)",
                      "ANN OF YORK AND BOB", "ANN OF YORK / BOB",
                      "ANN OF YORK & BOB", "ANN OF YORK + BOB",
                      "THE IN-HOUSE CHORUS", "THE IN-CROWD", "THE OUT-OF-TOWN CROWD",
                      "AN ON-STAGE CHORUS", "THE STAND-IN CHORUS",
                      "TWO MEN IN THE CROWD", "THE HIKERS IN THE GROUP", "ALL IN UNISON",
                      "THE CO-EDS IN THE GROUP", "THE HORSEMEN IN THE CROWD",
                      "CAPTAIN HOOK'S MEN IN THE CROWD", "THE KING'S KNIGHTS IN THE CROWD",
                      "OTHER HIKERS IN THE CROWD", "THE TWO IN THE CROWD",
                      "THE OLD DR. WATERS ADMIRERS IN THE CROWD"):
            with self.subTest(label=label):
                self.assertTrue(is_group_speaker_label(label))
                self.assertFalse(is_speaker_merge_allowed(label, "CLARA"))
                self.assertFalse(is_speaker_merge_allowed("CLARA", label))

    def test_compound_boundaries_before_and_after_the_head(self):
        self.assertIs(False, _is_compound_modifier_preposition("THE CREW ON-CALL", 9, 11))
        self.assertIs(False, _is_compound_modifier_preposition("-OF-THE-GROUP", 1, 3))
        self.assertIs(False, _is_compound_modifier_preposition("THE NAVIGATOR-OF-THE-GROUP JUST OUTSIDE TOWN", 14, 16))
        self.assertEqual(("THE ", "in"), get_speaker_label_head("THE IN"))
        self.assertEqual(("THE OFF DUTY CREW ", "in"), get_speaker_label_head("THE OFF DUTY CREW IN THE CROWD"))
        self.assertEqual(("AN INSIDE CHORUS", None), get_speaker_label_head("AN INSIDE CHORUS"))
        self.assertEqual(("A BY THE BOOK COMMITTEE", None), get_speaker_label_head("A BY THE BOOK COMMITTEE"))
        self.assertEqual(("THE OUTSIDE CROWD", None), get_speaker_label_head("THE OUTSIDE CROWD"))
        self.assertEqual(("THE INSIDE CHORUS", None), get_speaker_label_head("THE INSIDE CHORUS"))
        self.assertEqual(("THE CREW ", "off"), get_speaker_label_head("THE CREW OFF DUTY IN THE CROWD"))
        self.assertEqual(("THE CREW ", "outside"), get_speaker_label_head("THE CREW OUTSIDE IN THE CROWD"))
        self.assertEqual(("A GUARD ", "off"), get_speaker_label_head("A GUARD OFF-DUTY IN THE CROWD"))
        self.assertEqual(("THE STAND-", "in"), get_speaker_label_head("THE STAND-IN OF THE GROUP"))
        self.assertEqual(("TWO-", "in"), get_speaker_label_head("TWO-IN"))
        self.assertEqual(("THE LAST TWO ", "of"), get_speaker_label_head("THE LAST TWO OF-AGE CHORUS"))
        self.assertEqual(("ALICE'S DR. VANCE FANS ", "on"),
                         get_speaker_label_head("ALICE'S DR. VANCE FANS ON-CALL TONIGHT IN THE CROWD"))
        self.assertEqual(("THE UP-TO-DATE CHORUS", None), get_speaker_label_head("THE UP-TO-DATE CHORUS"))
        self.assertEqual(("THE DOWN-TO-EARTH LEADER ", "of"),
                         get_speaker_label_head("THE DOWN-TO-EARTH LEADER OF THE CHORUS"))
        for hyphen in ("-", "\u2010", "\u2011", "\u2012", "\u2013", "\u2212"):
            for label, head, prep in (
                ("THE IN-HOUSE CHORUS", "THE IN-HOUSE CHORUS", None),
                ("THE OLD IN-HOUSE CHORUS", "THE OLD IN-HOUSE CHORUS", None),
                ("THE IN-CROWD FROM TOWN", "THE IN-CROWD ", "from"),
                ("AN IN-CROWD", "AN IN-CROWD", None),
                ("A BY-STANDER", "A BY-STANDER", None),
                ("TWO IN-GROUPS", "TWO IN-GROUPS", None),
                ("TWO-OF-THE-GROUP", "TWO-", "of"),
                ("THE CREW ON-CALL TONIGHT IN THE CROWD", "THE CREW ", "on"),
                ("THE CREW OFF-DUTY IN THE CROWD", "THE CREW ", "off"),
                ("THE OFF-DUTY CREW IN THE CROWD", "THE OFF-DUTY CREW ", "in"),
                ("THE OUT-OF-TOWN CROWD", "THE OUT-OF-TOWN CROWD", None),
                ("THE CREW ON-CALL IN THE CROWD", "THE CREW ", "on"),
                ("THE CREW-IN-RESIDENCE OF THE GROUP", "THE CREW-", "in"),
                ("THE CREW-IN-RESIDENCE JUST OUTSIDE THE CROWD", "THE CREW-", "in"),
                ("THE NAVIGATOR-OF-THE-GROUP FROM TOWN", "THE NAVIGATOR-", "of"),
                ("THE NAVIGATOR-OF-THE-GROUP JUST OUTSIDE TOWN", "THE NAVIGATOR-", "of"),
                ("THE CREW ON-CALL", "THE CREW ", "on"),
                ("THE HIKERS ON-CALL IN THE GROUP", "THE HIKERS ", "on"),
                ("THE HIKERS ON-CALL TONIGHT IN THE GROUP", "THE HIKERS ", "on"),
                ("HIKERS OFF-DUTY TONIGHT IN THE GROUP", "HIKERS ", "off"),
                ("THE HIKERS' ON-CALL CREW IN THE CROWD", "THE HIKERS' ON-CALL CREW ", "in"),
                ("THE HIKERS' CREW ON-CALL IN THE CROWD", "THE HIKERS' CREW ", "on"),
                ("THE PILOT-IN-TRAINING FROM THE GROUP", "THE PILOT-", "in"),
                ("THE PILOT-IN-TRAINING JUST OUTSIDE THE GROUP", "THE PILOT-", "in"),
            ):
                with self.subTest(label=label, hyphen=hyphen):
                    self.assertEqual((head.replace("-", hyphen), prep),
                                     get_speaker_label_head(label.replace("-", hyphen)))
            if hyphen in ("-", "\u2010", "\u2011", "\u2212"):
                self.assertTrue(is_plural_speaker_head(f"THE CO{hyphen}EDS{hyphen}"))
            else:
                # Figure and en dashes separate names per #3577 (e.g. AIDE‒WES).
                self.assertFalse(is_plural_speaker_head(f"THE CO{hyphen}EDS{hyphen}"))
            self.assertFalse(is_plural_speaker_head(f"THE WES{hyphen}"))
            self.assertFalse(is_plural_speaker_head(f"THE AB{hyphen}S"))

    def test_postnominal_modifiers_and_titled_full_names_before_complements(self):
        for modifier in ("backstage", "upstairs", "downstairs", "abroad", "nearby",
                         "present", "available", "tonight", "today", "asleep", "awake",
                         "waiting", "seated", "still"):
            with self.subTest(postnominal=modifier):
                self.assertTrue(is_group_speaker_label(f"THE CREW {modifier.upper()} IN THE CROWD"))
                self.assertTrue(is_plural_speaker_head(f"THE CREW {modifier.upper()}"))
                self.assertFalse(is_group_speaker_label(f"A GUARD {modifier.upper()} IN THE CROWD"))
        self.assertTrue(is_group_speaker_label("THE CREW BACKSTAGE TONIGHT IN THE CROWD"))
        self.assertTrue(is_group_speaker_label("THE CREW STILL ASLEEP IN THE CROWD"))
        self.assertTrue(is_plural_speaker_head("CREW BACKSTAGE"))
        self.assertTrue(is_plural_speaker_head("THE CO-EDS BACKSTAGE"))
        self.assertFalse(is_plural_speaker_head("BACKSTAGE"))
        self.assertFalse(is_group_speaker_label("THE NAVIGATOR-OF-THE-GROUP JUST OUTSIDE TOWN"))
        self.assertFalse(is_group_speaker_label("THE PILOT-IN-TRAINING JUST OUTSIDE THE GROUP"))
        self.assertFalse(is_group_speaker_label("A GUIDE-FOR-THE-GROUP BACKSTAGE"))
        for label in (
            "THE CREW OFF-DUTY IN THE CROWD", "THE CREW OFF DUTY IN THE CROWD",
            "THE OFF-DUTY CREW IN THE CROWD", "THE OFF DUTY CREW IN THE CROWD",
            "THE CREW OUTSIDE IN THE CROWD", "THE OUTSIDE CROWD",
            "THE INSIDE CHORUS", "THE HIKERS ON-CALL TONIGHT IN THE GROUP",
            "THE HIKERS OFF-DUTY TONIGHT IN THE GROUP", "THE HIKERS BACKSTAGE IN THE GROUP",
            "THE HIKERS' ON-CALL CREW IN THE CROWD", "THE HIKERS' CREW ON-CALL IN THE CROWD",
            "THE DR. ELIAS WATERS FANS IN THE CROWD", "ALICE'S DR. VANCE FANS IN THE CROWD",
            "THE DOCTORS IN THE CROWD", "TWO DOCTORS IN THE CROWD",
        ):
            with self.subTest(group=label):
                self.assertTrue(is_group_speaker_label(label))
        for label in (
            "DR. ELIAS WATERS IN THE CROWD", "DR. WATERS IN THE CROWD",
            "MR. JOHN WATERS IN THE CROWD", "MRS. ANNA WATERS IN THE CROWD",
            "PROF. CHARLES DAVIS IN THE CROWD", "CAPT. ELIAS WATERS IN THE CROWD",
            "LADY ANNA WATERS IN THE CROWD", "LORD HENRY WATERS IN THE CROWD",
            "EX-MRS. ANNA WATERS IN THE CROWD", "REV. DR. ELIAS WATERS IN THE CROWD",
            "EX IN THE CROWD", "A GUARD OFF-DUTY IN THE CROWD",
            "A GUARD OFF DUTY IN THE CROWD", "THE OFF-DUTY GUARD IN THE CROWD",
            "A MAN OUTSIDE THE CROWD", "THE POLICE OFFICER IN THE CROWD",
            "THE FAMILY DOCTOR IN THE CROWD", "THE CREW MEMBER IN THE CROWD",
            "THE CREW MEMBER ASLEEP IN THE CROWD",
            "THE CREW CAPTAIN IN THE CROWD", "THE TEAM LEADER IN THE CROWD",
            "THE HIKERS' ON-CALL GUIDE IN THE CROWD",
        ):
            with self.subTest(singular=label):
                self.assertFalse(is_group_speaker_label(label))
        for head in ("DR. ELIAS WATERS", "MR. JOHN WATERS", "MRS. ANNA WATERS",
                     "PROF. CHARLES DAVIS", "LADY ANNA WATERS", "LORD HENRY WATERS",
                     "EX-MRS. ANNA WATERS", "REV. DR. ELIAS WATERS",
                     "THE OLD DR. A. B. WATERS", "LADY HANDS", "MR. COURT", "DR. CREW"):
            with self.subTest(titled_head=head):
                self.assertFalse(is_plural_speaker_head(head, preposition="from"))
        self.assertTrue(is_plural_speaker_head("EX-HIKERS", preposition="in"))
        self.assertTrue(is_plural_speaker_head("DR. VANCE FANS", preposition="in", has_possessive=True))

    def test_compound_scope_depends_on_the_following_phrase(self):
        for mark in "-‐‑‒–−":
            for compound in ("ONE-OF-A-KIND", "ON-AGAIN-OFF-AGAIN", "RUN-OF-THE-MILL", "DAY-TO-DAY"):
                prefix = "THE " + compound.replace("-", mark)
                with self.subTest(prefix=prefix):
                    self.assertEqual((prefix + " CHORUS ", "in"),
                                     get_speaker_label_head(prefix + " CHORUS IN THE HALL"))
                    self.assertTrue(is_group_speaker_label(prefix + " CHORUS"))
                    self.assertTrue(is_group_speaker_label(prefix + " COUPLE IN THE CROWD"))
                    self.assertFalse(is_group_speaker_label(prefix + " GUIDE IN THE CROWD"))
            for tail in ("JUST OUTSIDE TOWN", "RIGHT INSIDE TOWN", "STILL OUTSIDE TOWN", "FAR OUTSIDE TOWN",
                         "DIRECTLY BEHIND TOWN", "NEARBY", "FROM TOWN", "BACKSTAGE"):
                label = "THE GUIDE-FOR-THE-GROUP".replace("-", mark) + " " + tail
                with self.subTest(label=label):
                    self.assertEqual(("THE GUIDE" + mark, "for"), get_speaker_label_head(label))
                    self.assertFalse(is_group_speaker_label(label))
            self.assertFalse(is_group_speaker_label("THE CO-EDS-OF-THE-WEST".replace("-", mark)))
        # The possessive determines LAST FEW. Only OF introduces the partitive.
        self.assertEqual(("ALICE'S LAST FEW ", "of"),
                         get_speaker_label_head("ALICE'S LAST FEW OF-AGE SAILORS"))
        self.assertEqual(("ALICE'S LAST FEW ON-CALL SAILORS", None),
                         get_speaker_label_head("ALICE'S LAST FEW ON-CALL SAILORS"))
        self.assertEqual(("THE ONE-OF-A-KIND FAMILY ", "in"),
                         get_speaker_label_head("THE ONE-OF-A-KIND FAMILY IN TOWN"))
        self.assertTrue(is_group_speaker_label("THE ONE-OF-A-KIND FAMILY IN THE CROWD"))
        self.assertEqual(("THE ONE-OF-A-KIND RIGHT GUARD", None),
                         get_speaker_label_head("THE ONE-OF-A-KIND RIGHT GUARD"))

    def test_keyword_gate_enforces_strict_monotonicity_against_base(self):
        # Every label lacking /, &, +, AND, and the 10 group keywords must return False,
        # preventing regressions on occupations, titled surnames, and non-keyword plurals.
        for label in (
            "THE JURY FOREPERSON", "THE POLICE DETECTIVE",
            "THE CHOIR ORGANIST", "THE CLASS CLOWN",
            "LADY HANDS", "LADY ADA HANDS IN TOWN",
            "THE OLD DR. A. B. WATERS FROM TOWN", "DR. A. B. WATERS FROM TOWN",
            "DR. ADA JANE WATERS FROM TOWN", "THE OLD DR. WATERS FROM TOWN",
            "THE OLD DR. WATERS ADMIRERS IN TOWN", "THE OLD DR. WATERS FANS IN TOWN",
            "THE MEN.", "THE GUARDS.", "THE CLASS.", "THE WOMEN.", "THE FAMILY.", "THE PUPILS.",
            "TWO MEN IN TOWN", "THE GUARDS OF THE GATE",
            "THE GUARDS OUTSIDE-THE-GATE", "THE SQUAD INSIDE-THE-HALL",
            "THE SAILORS ABOARD-THE-SHIP", "THE FRIENDS OF THE MAYOR",
            "THE BOYS IN THE HALL", "THE LADIES OF THE TOWN", "TWO DOCTORS IN THE HALL",
            "THE SQUAD WAITING OUTSIDE", "THE CREW ASLEEP IN TOWN",
            "THE ONE-OF-A-KIND SQUAD", "OFF-DUTY GUARDS", "AN ON-STAGE CHOIR",
            "AT-LARGE PANEL", "LADY GUARDS", "TWO GUARDS", "THE EX-GUARDS",
            "THE", "", "ALICE",
        ):
            with self.subTest(non_keyword=label):
                self.assertIs(False, is_group_speaker_label(label))
                self.assertTrue(is_speaker_merge_allowed(label, "NORA"))
                self.assertTrue(is_speaker_merge_allowed("NORA", label))

    def test_modified_title_ends_before_a_plural_role(self):
        for person in ("THE LATE DR. ELIAS WATERS", "THE OLD MR. THOMAS WOODS",
                       "THE GOOD REV. ANNA BANKS", "THE DEAR LADY CLARA WATERS",
                       "THE YOUNG PROF. ELIAS WATERS", "A FORMER PROF. IVAN WOODS",
                       "AN ELDER DR. ALICE BANKS", "THE OTHER DR. WATERS",
                       "THE OLD DR. A. B. WATERS"):
            for tail in ("", " FROM TOWN", " IN THE CROWD", " FROM THE CROWD"):
                with self.subTest(person=person, tail=tail):
                    self.assertFalse(is_group_speaker_label(person + tail))
                    self.assertFalse(is_plural_speaker_head(person, preposition="from"))
                    self.assertTrue(is_speaker_merge_allowed("IVO", person + tail))
            for noun in ("FANS", "SUPPORTERS", "GUARDS", "FOLLOWERS", "ADMIRERS", "STUDENTS", "DOCTORS"):
                expect_group = not (person == "THE OTHER DR. WATERS"
                                    and noun in ("GUARDS", "STUDENTS", "DOCTORS"))
                with self.subTest(person=person, noun=noun):
                    self.assertIs(expect_group, is_plural_speaker_head(f"{person} {noun}"))
                    self.assertIs(expect_group, is_group_speaker_label(f"{person} {noun} IN THE CROWD"))
                    self.assertFalse(is_group_speaker_label(f"{person} {noun} FROM TOWN"))
        self.assertTrue(is_group_speaker_label("THE LATE DR. WATERS AND DR. LIN"))

    def test_bare_and_titled_heads_before_complements(self):
        for head in ("THE LADY GUARDS", "LADY GUARDS", "LORD GUARDS", "THE LADY KNIGHTS",
                     "HIKERS", "HORSEMEN", "THE DR. VANCE FANS", "THE OLD DR. WATERS ADMIRERS"):
            with self.subTest(plural=head):
                self.assertTrue(is_plural_speaker_head(head, preposition="in"))
                self.assertTrue(is_group_speaker_label(f"{head} IN THE CROWD"))
        for head in ("GUIDE", "GUARD", "CAPTAIN", "BOSS", "PRINCESS", "LADY CLARA",
                     "THE LADY", "LADY VANCE", "LADY HANDS", "MRS. VANCE", "DR. SMITH", "EX-MRS. VANCE",
                     "MR. HOLMES", "MR. JONES", "DR. ADAMS", "LADY ADAMS", "DR. WELLS",
                     "MR. COURT", "DR. CREW", "ELIAS WATERS", "JOHN BENNETS",
                     "HOLMES", "JONES", "DAVIS",
                     "VES", "WES", "MRS.", "MS.", "THE EX-MRS.", "THE LADY FRIENDS", "THE DR. WELLS"):
            with self.subTest(singular=head):
                self.assertFalse(is_plural_speaker_head(head, preposition="in"))
                self.assertFalse(is_group_speaker_label(f"{head} IN THE CROWD"))
        self.assertTrue(is_plural_speaker_head("LADY GUARDS"))
        self.assertTrue(is_plural_speaker_head("LORD KNIGHTS"))
        self.assertTrue(is_plural_speaker_head("FARMERS", has_possessive=True))
        self.assertFalse(is_plural_speaker_head("MR. O'SULLIVAN BOYS"))
        self.assertFalse(is_plural_speaker_head("HIKERS"))

    def test_plural_and_quantified_heads_before_group_prepositional_phrase(self):
        self.assertTrue(is_group_speaker_label("ALICE'S LAST TWO IN THE CROWD"))
        self.assertFalse(is_group_speaker_label("ALICE'S LAST GUIDE IN THE CROWD"))
        for word in (
            "family", "families", "couple", "couples", "pair", "pairs", "duo", "trio", "quartet",
            "quintet", "people", "folk", "folks", "men", "women", "gentlemen", "ladies",
            "children", "kids", "boys", "girls", "parents", "siblings", "brothers", "sisters",
            "sons", "daughters", "cousins", "relatives", "friends", "neighbors", "neighbours",
            "strangers", "visitors", "guests", "servants", "maids", "workers", "soldiers",
            "guards", "officers", "sailors", "students", "pupils", "villagers", "citizens",
            "others", "elders", "members", "passengers", "prisoners", "witnesses", "speakers",
            "onlookers", "bystanders", "triplets", "quadruplets", "team", "crew", "gang", "band",
            "party", "committee", "council", "court", "jury", "audience", "mob", "staff", "class",
            "clan", "tribe", "household", "troop", "troops", "squad", "company", "assembly",
            "congregation", "clergy", "police", "priests", "bandits", "choir", "panel",
            "knights", "fans", "supporters", "followers", "admirers", "doctors",
        ):
            with self.subTest(collective=word):
                self.assertTrue(is_group_speaker_label(f"{word.upper()} IN THE CROWD"))
        for quantifier in ("all", "two", "three", "four", "five", "some", "several",
                           "many", "most", "few", "these", "those"):
            with self.subTest(quantifier=quantifier):
                self.assertTrue(is_group_speaker_label(f"{quantifier.upper()} IN THE CROWD"))
        for title in ("mr", "mrs", "miss", "ms", "dr", "sir", "lady", "lord", "captain", "capt",
                      "major", "colonel", "col", "general", "gen", "professor", "prof", "rev",
                      "lt", "sgt", "fr", "st", "father", "mother", "uncle", "aunt"):
            with self.subTest(title=title):
                self.assertFalse(is_group_speaker_label(f"THE {title.upper()} FRIENDS IN THE CROWD"))
                self.assertFalse(is_plural_speaker_head(f"{title.upper()}. ELIAS WATERS", preposition="from"))
        for singular_men in ("specimen", "abdomen", "regimen", "stamen", "acumen", "bitumen",
                             "cyclamen", "dolmen", "foramen", "albumen", "brahmen", "carmen"):
            with self.subTest(singular_men=singular_men):
                self.assertFalse(is_group_speaker_label(f"THE {singular_men.upper()} IN THE CROWD"))
        for singular_s in ("corps", "series", "species", "news", "lens",
                           "charles", "james", "agnes", "giles", "miles", "jules", "frances",
                           "moses", "jacques", "georges", "hans", "lars", "niels", "jens", "anders",
                           "holmes", "jones", "adams"):
            with self.subTest(singular_s=singular_s):
                self.assertFalse(is_group_speaker_label(f"THE {singular_s.upper()} IN THE CROWD"))

    def test_round7_boundary_repairs_for_adjuncts_participles_titles_quantifiers_and_adverbs(self):
        # Medium 1: collective noun adjuncts modifying singular role heads stay singular;
        # predicates, plurals, and non-adjunct keywords stay protected.
        for label in (
            "THE CHORUS LEADER", "THE CHORUS DIRECTOR IN TOWN",
            "THE CHORUS MEMBER WAITING", "THE CHORUS LEADER FROM THE GROUP",
            "THE CHORUS MONITOR IN THE CROWD", "THE CHORUS'S SOLOIST",
            "THE CHORUS CONDUCTOR", "THE CHORUS SINGER", "THE CHORUS LEAD SINGER",
            "THE CHORUS-LEADER", "THE GROUP LEADER", "THE GROUP GUIDE",
            "THE GROUP THERAPIST", "THE CROWD CONTROL OFFICER", "THE CROWD MEDIC",
            "THE CHORUS MEMBER SINGING IN UNISON",
        ):
            with self.subTest(m1_singular=label):
                self.assertIs(False, is_group_speaker_label(label))
        for label in (
            "THE CHORUS AUDITIONING A NEW MEMBER", "THE CHORUS SURROUNDING THE CONDUCTOR",
            "THE CHORUS STANDING IN THE HALL", "THE CHORUS SINGING",
            "THE CHORUS LEADERS", "THE CHORUS MEMBERS", "THE CHORUS WHISPER",
            "THE CHORUS LOUDER", "THE CHORUS SILENT", "THE CHORUS PRESENT",
            "THE CHORUS ONE", "THE CHORUS GATHERED", "THE CHORUS LED BY ALICE",
            "THE CHORUS WHO ANSWERED", "BOTH CHORUS LEADERS", "THE CHORUS GROUP",
            "THE CHORUS AUDITIONING MEMBER",
        ):
            with self.subTest(m1_group=label):
                self.assertIs(True, is_group_speaker_label(label))

        # Medium 2: trailing participles (and adverbs beside them) preserve the subject.
        for label in (
            "THE TRIO SINGING IN UNISON", "THE CREW REHEARSING IN THE GROUP",
            "THE NURSES STANDING IN THE CROWD", "THE TRIO SINGING SOFTLY IN UNISON",
            "THE CREW REHEARSING QUIETLY IN THE GROUP", "THE BAND PLAYING IN THE CROWD",
            "THE TWINS LAUGHING IN THE HALL", "THE CREW APPARENTLY ASLEEP IN THE CROWD",
            "THE CREW STILL APPARENTLY ASLEEP IN THE CROWD",
            "THE LADY GUARDS STANDING IN THE CROWD", "THE CREW, SINGING, IN UNISON",
        ):
            with self.subTest(m2_group=label):
                self.assertIs(True, is_group_speaker_label(label))
        for label in (
            "THE NURSE STANDING IN THE CROWD", "THE GUARD MARCHING IN THE CROWD",
            "THE HIKER RESTING IN THE GROUP", "THE NURSE SINGING SOFTLY IN THE CROWD",
            "THE NURSE APPARENTLY ASLEEP IN THE CROWD", "THE OLD KING IN THE CROWD",
            "THE OLD DARLING IN THE CROWD", "THE YOUNG VIKING IN THE CROWD",
            "THE OLD SIBLING IN THE CROWD", "THE OLD SALLY IN THE CROWD",
            "THE OLD ALLY IN THE CROWD", "THE SINGING IN THE CROWD",
            "THE EX-BROWNING IN THE CROWD",
        ):
            with self.subTest(m2_singular=label):
                self.assertIs(False, is_group_speaker_label(label))
        self.assertIs(True, is_plural_speaker_head("THE GUARDS MARCHING", preposition="in"))
        self.assertIs(True, is_plural_speaker_head("TWO MARY-JONES"))
        self.assertIs(False, is_plural_speaker_head("MARY-JONES"))

        # Medium 3: titled full names (given + surname or initials + surname) keep aliases;
        # associate plurals and bare lady/lord plural roles stay protected.
        for label in (
            "DR. ELEANOR KNIGHTS FROM TOWN", "DR. ELEANOR KNIGHTS IN THE CROWD",
            "DR. ELEANOR KNIGHTS", "DR. SEBASTIAN GUARDS IN THE CROWD",
            "DR. SEBASTIAN GUARDS FROM TOWN", "LADY ADA GUARDS IN THE CROWD",
            "LADY ELEANOR KNIGHTS IN THE CROWD", "DR. A. B. KNIGHTS FROM TOWN",
            "DR. JOHN DOCTORS IN THE CROWD", "DR. KNIGHTS FROM TOWN",
            "THE TWO DR. SMITHS", "THE TWO MR. SMITHS", "THE DR. WATERS FRIENDS",
            "THE LADY FRIENDS", "MR. COURT", "DR. CREW",
        ):
            head_only = label.replace(" FROM TOWN", "").replace(" IN THE CROWD", "")
            with self.subTest(m3_singular=label):
                self.assertIs(False, is_group_speaker_label(label))
                self.assertIs(False, is_plural_speaker_head(head_only, preposition="in"))
        for label in (
            "THE TWO KNIGHTS IN THE CROWD", "THE LADY KNIGHTS IN THE CROWD",
            "LADY GUARDS IN THE CROWD", "THE OLD LADY GUARDS IN THE CROWD",
            "THE OLD DR. WATERS ADMIRERS IN THE CROWD", "THE OLD DR. WATERS FANS IN THE CROWD",
            "THE DR. ELIAS WATERS FANS IN THE CROWD",
            "THE LATE DR. ELIAS WATERS SUPPORTERS IN THE CROWD",
            "THE OLD DR. WATERS FOLLOWERS IN THE CROWD",
        ):
            with self.subTest(m3_group=label):
                self.assertIs(True, is_group_speaker_label(label))

        # Medium 4: bare plural cardinals and quantifiers from two upward keep protection.
        for label in (
            "FIVE IN THE CROWD", "SIX IN THE CROWD", "SIX OF THE CHORUS",
            "SEVEN IN THE CROWD", "TEN IN THE CROWD", "TWELVE IN THE CROWD",
            "TWENTY-TWO IN THE CROWD", "NINETY-NINE IN THE CROWD",
            "6 IN THE CROWD", "12 OF THE CHORUS", "100 IN THE CROWD", "1,000 OF THE CROWD",
            "DOZEN IN THE CROWD", "A DOZEN IN THE CROWD", "TWO DOZEN OF THE CHORUS",
            "SCORE IN THE CROWD", "A SCORE IN THE CROWD", "A HUNDRED IN THE CROWD",
            "A THOUSAND IN THE CROWD", "SEVERAL IN THE CROWD", "MANY IN THE CROWD",
            "FEW IN THE CROWD", "MOST IN THE CROWD", "SOME IN THE CROWD",
            "THESE IN THE CROWD", "THOSE IN THE CROWD", "BOTH IN THE CROWD",
            "ALL IN THE CROWD", "COUPLE IN THE CROWD", "PAIR IN THE CROWD",
            "THE LAST SIX IN THE CROWD", "THE REMAINING TWO IN THE CROWD",
            "SIX MEN IN THE CROWD",
        ):
            with self.subTest(m4_group=label):
                self.assertIs(True, is_group_speaker_label(label))
        for label in (
            "ONE IN THE CROWD", "1 IN THE CROWD", "MAN TWO IN THE CROWD",
            "NUMBER 6 IN THE CROWD", "UNIT 6 IN THE CROWD", "THE NUMBER TWO IN THE CROWD",
            "THE NUMBER TWO OF THE CHORUS", "THE OTHER OF THE TWINS",
            "THE SECOND IN THE CROWD", "THE 20-YEAR-OLD IN THE CROWD",
            "THE TWO-FACED IN THE CROWD", "THE TWENTY-FIRST IN THE CROWD",
            "THE SCORE",
        ):
            with self.subTest(m4_singular=label):
                self.assertIs(False, is_group_speaker_label(label))

        # Medium 5: adverbs after a hyphenated tail before postnominal modifiers,
        # participles, or clause end stop skipping past the tail preposition.
        for label in (
            "THE GUIDE-FOR-THE-GROUP ASLEEP", "THE GUIDE-FOR-THE-GROUP APPARENTLY ASLEEP",
            "THE GUIDE FOR THE GROUP APPARENTLY ASLEEP",
            "THE GUIDE-FOR-THE-GROUP QUIETLY WAITING",
            "THE GUIDE-FOR-THE-GROUP QUIETLY SLEEPING",
            "THE GUIDE-FOR-THE-GROUP SEEMINGLY ALMOST ASLEEP",
            "THE GUIDE-FOR-THE-GROUP APPARENTLY READY",
            "THE GUIDE-FOR-THE-GROUP APPARENTLY READY IN TOWN",
            "THE GUIDE-FOR-THE-GROUP APPARENTLY IN TOWN",
            "THE GUIDE-FOR-THE-GROUP APPARENTLY",
            "THE GUIDE-FOR-THE-GROUP ALMOST ASLEEP",
            "THE GUIDE-FOR-THE-GROUP SLEEPING IN TOWN",
            "THE GUIDE-FOR-THE-GROUP AUDITIONING A NEW MEMBER",
            "THE NAVIGATOR-OF-THE-GROUP JUST OUTSIDE TOWN",
            "THE NAVIGATOR-OF-THE-GROUP APPARENTLY AWAKE",
            "THE GUIDE-FOR-THE-GROUP, APPARENTLY ASLEEP",
        ):
            with self.subTest(m5_singular=label):
                self.assertIs(False, is_group_speaker_label(label))
        for label in (
            "THE OLD IN-HOUSE REALLY TALL CHORUS", "THE OLD IN-HOUSE SINGING CHORUS",
            "THE GUIDE-FOR-THE-GROUP REALLY TALL CHORUS", "THE IN-HOUSE CHORUS",
            "THE CREW-IN-RESIDENCE OF THE GROUP",
        ):
            with self.subTest(m5_group=label):
                self.assertIs(True, is_group_speaker_label(label))
        self.assertEqual(("THE ONE-OF-A-KIND RIGHT GUARD", None),
                         get_speaker_label_head("THE ONE-OF-A-KIND RIGHT GUARD"))
        self.assertEqual(("THE ", "of"), get_speaker_label_head("THE OF THE MEN"))
        # Direct helper assertions to pin mutation boundaries.
        self.assertEqual(("THE GUIDE-", "for"), get_speaker_label_head("THE GUIDE-FOR-THE-GROUP APPARENTLY ASLEEP"))
        self.assertEqual(("THE GUIDE-", "for"), get_speaker_label_head("THE GUIDE-FOR-THE-GROUP APPARENTLY"))
        self.assertEqual(("THE GUIDE-", "for"), get_speaker_label_head("THE GUIDE-FOR-THE-GROUP RIGHT BEHIND"))
        self.assertEqual(("THE GUIDE-FOR-THE-GROUP RIGHT HAND", None),
                         get_speaker_label_head("THE GUIDE-FOR-THE-GROUP RIGHT HAND"))
        self.assertEqual(("THE OLD IN-HOUSE FAMILY", None),
                         get_speaker_label_head("THE OLD IN-HOUSE FAMILY"))
        self.assertEqual(("THE OLD IN-HOUSE SINGING CHORUS", None),
                         get_speaker_label_head("THE OLD IN-HOUSE SINGING CHORUS"))
        self.assertIs(False, is_group_speaker_label("THE CHORUS'S SOLOIST"))
        self.assertIs(True, is_group_speaker_label("THE TWO CHORUS"))
        self.assertIs(False, is_group_speaker_label("TWO IN-GROUPS"))
        self.assertIs(True, is_plural_speaker_head("TWO IN-GROUPS"))
        self.assertEqual(("TWO IN-GROUPS", None), get_speaker_label_head("TWO IN-GROUPS"))
        self.assertIs(False, is_group_speaker_label("THE OLD SALLY WAITING IN THE CROWD"))
        self.assertIs(False, is_plural_speaker_head(
            "THE TWO SALLY WAITING", preposition="in", any_preposition_quantifier=True))
        self.assertIs(False, is_plural_speaker_head(
            "THE TWO DARLING", preposition="in", any_preposition_quantifier=True))
        self.assertIs(True, is_group_speaker_label("BOTH LEADER"))
        self.assertIs(False, _is_trailing_participle(
            list(_GROUP_WORD_TOKEN_RE.finditer("THE SINGING")), "THE SINGING"))
        self.assertIs(True, _is_trailing_participle(
            list(_GROUP_WORD_TOKEN_RE.finditer("THE TRIO SINGING")), "THE TRIO SINGING"))
        self.assertIs(False, is_plural_speaker_head("THE SCORE"))
        self.assertIs(True, is_plural_speaker_head("A SCORE", preposition="of"))
        self.assertIs(True, is_plural_speaker_head("THE SCORE", preposition="of"))
        self.assertIs(True, is_plural_speaker_head("TWO SCORE", preposition="in", any_preposition_quantifier=True))
        self.assertIs(False, is_plural_speaker_head("THE 1", preposition="in", any_preposition_quantifier=True))
        self.assertIs(True, is_plural_speaker_head("THE 2", preposition="in", any_preposition_quantifier=True))
        self.assertIs(True, is_plural_speaker_head("THE FAMILY", preposition="in", any_preposition_quantifier=False))
        self.assertIs(True, is_plural_speaker_head("THE CREW FAMILY"))
        self.assertIs(True, is_plural_speaker_head("THE TWO LADY GUARDS"))
        self.assertIs(True, is_plural_speaker_head("THE OLD LADY GUARDS"))
        self.assertIs(False, is_plural_speaker_head("LADY GUARD"))
        self.assertIs(False, is_plural_speaker_head("THE CHORUS", preposition=None))
        self.assertIs(True, is_plural_speaker_head("SIX", preposition="in", any_preposition_quantifier=True))
        self.assertIs(False, is_plural_speaker_head("SIX", preposition="in", any_preposition_quantifier=False))
        self.assertIs(True, is_plural_speaker_head("MOST", preposition="in", any_preposition_quantifier=True))
        self.assertIs(True, is_plural_speaker_head("THE MOST", preposition="in", any_preposition_quantifier=True))
        self.assertIs(False, is_plural_speaker_head("THE GUIDE-FOR-THE-GROUP APPARENTLY READY"))
        self.assertIs(True, is_group_speaker_label("THE GUIDE-FOR-THE-GROUP REALLY CHORUS"))
        self.assertIs(True, is_group_speaker_label("THE GUIDE-FOR-THE-GROUP APPARENTLY CHORUS"))
        self.assertIs(True, is_group_speaker_label("THE CREW STILL ASLEEP IN THE CROWD"))
        self.assertIs(True, is_group_speaker_label("THE CHORUS MEMBER'S TWINS"))
        self.assertIs(False, is_group_speaker_label("THE CHORUS MEMBER'S GUIDE"))
        self.assertIs(True, is_group_speaker_label("THE CHORUS WHOSE LEADER"))
        self.assertIs(True, is_group_speaker_label("THE CHORUS RETIRED MEMBER"))
        self.assertIs(False, is_group_speaker_label("THE CHORUS SPOKESPERSON"))
        self.assertIs(False, is_group_speaker_label("THE CHORUS CHOIRMASTER"))
        self.assertIs(False, is_group_speaker_label("THE OLD DR. A. B. WATERS FROM TOWN"))
        self.assertIs(True, is_group_speaker_label("THE OLD DR. A. B. WATERS GUARDS IN THE CROWD"))
        self.assertIs(True, is_plural_speaker_head("DR. WATERS ADMIRERS"))
        self.assertIs(True, is_plural_speaker_head("DR. WATERS FANS"))
        self.assertIs(True, is_plural_speaker_head("DR. WATERS FOLLOWERS"))
        self.assertIs(True, is_plural_speaker_head("DR. WATERS SUPPORTERS"))
        self.assertIs(False, is_plural_speaker_head("DR. ELEANOR KNIGHTS"))
        self.assertIs(False, is_plural_speaker_head("MR. ARTHUR KNIGHTS"))
        self.assertIs(False, is_plural_speaker_head("LADY ADA GUARDS"))
        self.assertIs(False, is_plural_speaker_head("THE DR. WELLS"))
        self.assertIs(True, is_plural_speaker_head("THE TWO EX-MRS"))
        self.assertIs(False, is_plural_speaker_head("THE EX-MRS"))

    def test_round8_compound_participle_adjunct_short_adverb_and_coverage_pins(self):
        # Bug 1: compound-modifier prepositions stop before trailing participle/adverb,
        # participle/postnominal, location-intensifier, and skipped-modifier tails.
        for label, expected_head in (
            ("THE GUIDE-FOR-THE-GROUP SINGING LOUDLY", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP SINGING VERY LOUDLY", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP SINGING LOUDLY IN TOWN", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP QUICKLY SINGING LOUDLY", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP STANDING NEARBY", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP STANDING STILL", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP JUST ASLEEP", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP JUST SINGING", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP JUST SINGING LOUDLY", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP JUST APPARENTLY ASLEEP", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP JUST ALMOST ASLEEP", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP RIGHT BEHIND", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP RIGHT ASLEEP", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP RIGHT SINGING", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP SINGING QUIETLY", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP SINGING SOFTLY", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP SINGING IDLY", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP SINGING QUIETLY IN TOWN", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP SINGING ALONE", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP SINGING QUICKLY A SONG", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP SINGING READY A SONG", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP AUDITIONING A NEW MEMBER", ("THE GUIDE-", "for")),
            ("THE GUIDE-FOR-THE-GROUP APPARENTLY A GUARD", ("THE GUIDE-", "for")),
            ("THE NURSE-OF-THE-CROWD SINGING LOUDLY", ("THE NURSE-", "of")),
            ("THE AIDE-TO-THE-CROWD WALKING SLOWLY", ("THE AIDE-", "to")),
        ):
            with self.subTest(bug1_singular=label):
                self.assertEqual(expected_head, get_speaker_label_head(label))
                self.assertIs(False, is_group_speaker_label(label))
        for label in (
            "THE OLD IN-HOUSE SINGING CHORUS",
            "THE OLD IN-HOUSE JUST STANDING CHORUS",
            "THE GUIDE-FOR-THE-GROUP SINGING VERY GOOD CHORUS",
            "THE GUIDE-FOR-THE-GROUP SINGING CHORUS",
            "THE GUIDE-FOR-THE-GROUP APPARENTLY CHORUS",
            "THE GUIDE-FOR-THE-GROUP REALLY TALL CHORUS",
        ):
            with self.subTest(bug1_group=label):
                self.assertEqual((label, None), get_speaker_label_head(label))
                self.assertIs(True, is_group_speaker_label(label))
        for label in (
            "THE GUIDE-FOR-THE-GROUP RIGHT HAND",
            "THE ONE-OF-A-KIND RIGHT GUARD",
            "THE GUIDE-FOR-THE-GROUP JUST RIGHT HAND",
        ):
            with self.subTest(bug1_kept_singular=label):
                self.assertEqual((label, None), get_speaker_label_head(label))
                self.assertIs(False, is_group_speaker_label(label))

        # Bug 2: compound-modifier prepositions (and articles inside those compounds)
        # do not turn a collective adjunct + singular role head into a group.
        for label in (
            "THE CHORUS IN-HOUSE LEADER",
            "THE CHORUS ON-CALL LEADER",
            "THE CHORUS OF-THE-YEAR LEADER",
            "THE CHORUS OLD IN-HOUSE LEADER",
            "THE CHORUS ONE-OF-A-KIND LEADER",
            "THE CHORUS OUT-OF-TOWN LEADER",
            "THE CHORUS UP-TO-DATE LEADER",
            "THE CHORUS RUN-OF-THE-MILL LEADER",
            "THE CHORUS IN-HOUSE LEADER OF THE GROUP",
            "THE CHORUS IN-HOUSE-OF-THE-YEAR LEADER",
            "THE CHORUS-IN-RESIDENCE LEADER",
            "THE CHORUS OF\u2011THE\u2011YEAR LEADER",
        ):
            with self.subTest(bug2_singular=label):
                self.assertIs(False, is_group_speaker_label(label))
        self.assertIs(False, _is_compound_modifier_preposition(
            "THE GUIDE-FOR-THE-GROUP SINGING ALONE", 10, 13))
        for label in (
            "THE CHORUS A LEADER",
            "THE CHORUS OF THE YEAR LEADER",
            "THE CHORUS IN HOUSE LEADER",
            "THE CHORUS A-CLASS LEADER",
            "THE CHORUS IN-HOUSE A LEADER",
            "THE CHORUS ON-CALL A LEADER",
            "THE CHORUS OLD IN-HOUSE A LEADER",
            "THE CHORUS IN-HOUSE ASLEEP LEADER",
            "THE CHORUS IN-HOUSE SINGING LEADER",
            "THE CHORUS IN-HOUSE RETIRED LEADER",
            "THE CHORUS IN-HOUSE",
            "THE CHORUS ON-CALL",
            "THE CHORUS OF-THE-YEAR",
        ):
            with self.subTest(bug2_group=label):
                self.assertIs(True, is_group_speaker_label(label))
        self.assertIs(True, _has_non_modifier_group_keyword(
            list(_GROUP_WORD_TOKEN_RE.finditer("THE CHORUS IN HOUSE LEADER")),
            "THE CHORUS IN HOUSE LEADER",
        ))
        self.assertIs(True, _has_non_modifier_group_keyword(
            list(_GROUP_WORD_TOKEN_RE.finditer("THE CHORUS OF THE YEAR LEADER")),
            "THE CHORUS OF THE YEAR LEADER",
        ))
        self.assertIs(True, _has_non_modifier_group_keyword(
            list(_GROUP_WORD_TOKEN_RE.finditer("THE CHORUS IN-HOUSE A LEADER")),
            "THE CHORUS IN-HOUSE A LEADER",
        ))
        self.assertIs(False, _has_non_modifier_group_keyword(
            list(_GROUP_WORD_TOKEN_RE.finditer("THE CHORUS IN-HOUSE LEADER")),
            "THE CHORUS IN-HOUSE LEADER",
        ))

        # Bug 3: allow valid 4-letter -ly adverbs while rejecting short non-adverbs.
        for word in ("ably", "duly", "idly", "sadly", "softly"):
            with self.subTest(adverb=word):
                self.assertIs(True, _is_adverb_modifier(word))
                self.assertIs(True, is_plural_speaker_head(f"THE TRIO SINGING {word.upper()}"))
                self.assertIs(True, is_group_speaker_label(f"THE TRIO SINGING {word.upper()} IN UNISON"))
        for word in ("ally", "lily", "only", "holy", "ugly", "oily", "wily", "july", "rely", "daly",
                     "fly", "ply", "sly"):
            with self.subTest(non_adverb=word):
                self.assertIs(False, _is_adverb_modifier(word))
                self.assertIs(False, is_plural_speaker_head(f"THE TRIO SINGING {word.upper()}"))

        # Coverage pins for all Round 7 GAP/MIX lines in survivor_triage.md.
        # Lines 1026 and 1207: score arithmetic and scale combination rules.
        self.assertEqual((20, 1), _consume_cardinal_span(["score"], 0))
        self.assertEqual((40000, 3), _consume_cardinal_span(["two", "score", "thousand"], 0))
        self.assertEqual(20, _eval_cardinal_atoms(("score",)))
        self.assertEqual(40, _eval_cardinal_atoms(("two", "score")))
        self.assertEqual(40000, _eval_cardinal_atoms(("two", "score", "thousand")))
        self.assertIsNone(_eval_cardinal_atoms((100, "score")))
        self.assertIsNone(_eval_cardinal_atoms(("score", "score")))
        self.assertIs(True, is_group_speaker_label("TWO SCORE THOUSAND IN THE CROWD"))

        # Line 1335: 4-letter -ing words versus 5-letter+ participles.
        self.assertIs(False, _is_present_participle("sing"))
        self.assertIs(False, _is_present_participle("king"))
        self.assertIs(True, _is_present_participle("going"))
        self.assertIs(True, _is_present_participle("singing"))
        self.assertIs(False, is_plural_speaker_head("THE TRIO SING"))
        self.assertIs(False, is_group_speaker_label("THE CHORUS KING LEADER"))
        self.assertIs(True, is_plural_speaker_head("THE TRIO GOING"))
        self.assertIs(True, is_group_speaker_label("THE TRIO GOING IN UNISON"))

        # Line 1352: hyphen-attached trailing participle and start boundaries 0 and 1.
        self.assertIs(False, is_plural_speaker_head("THE TRIO LONG-RUNNING"))
        self.assertIs(False, is_plural_speaker_head("SOME TRIO-RUNNING"))
        self.assertIs(True, is_plural_speaker_head("THE TRIO RUNNING"))
        self.assertIs(True, is_group_speaker_label("THE CHORUS HARD-WORKING"))
        start_zero = _GROUP_WORD_TOKEN_RE.search("SINGING-")
        start_one = _GROUP_WORD_TOKEN_RE.search("-SINGING")
        self.assertIs(True, _is_trailing_participle([start_zero, start_zero], "SINGING-"))
        self.assertIs(False, _is_trailing_participle([start_zero, start_one], "-SINGING"))
        self.assertIs(False, _is_trailing_participle(
            list(_GROUP_WORD_TOKEN_RE.finditer("THE SING")), "THE SING"))

        # Lines 1363, 1367, 1369, 1373, 1374: _strip_trailing_modifiers boundaries.
        self.assertIs(True, is_plural_speaker_head("TRIO SOFTLY WAITING"))
        self.assertIs(False, is_plural_speaker_head("SOFTLY WAITING"))
        sw_matches, sw_trimmed = _strip_trailing_modifiers(
            "SOFTLY WAITING", list(_GROUP_WORD_TOKEN_RE.finditer("SOFTLY WAITING")))
        self.assertEqual((1, True), (len(sw_matches), sw_trimmed))
        self.assertIs(False, is_plural_speaker_head("WAITING SOFTLY"))
        ws_matches, ws_trimmed = _strip_trailing_modifiers(
            "WAITING SOFTLY", list(_GROUP_WORD_TOKEN_RE.finditer("WAITING SOFTLY")))
        self.assertEqual((2, False), (len(ws_matches), ws_trimmed))
        self.assertIs(True, is_plural_speaker_head("TRIO WAITING SOFTLY"))
        self.assertIs(False, is_group_speaker_label("THE CHORUS LEADER ASLEEP QUIETLY"))
        self.assertIs(True, is_plural_speaker_head("THE TRIO ASLEEP QUIETLY"))
        self.assertIs(True, is_group_speaker_label("THE CHORUS LEADER QUIETLY"))
        self.assertIs(False, is_plural_speaker_head("THE TRIO LEADER QUIETLY"))
        self.assertIs(True, is_plural_speaker_head("THE CO-EDS ASLEEP QUIETLY"))
        self.assertIs(False, is_group_speaker_label("THE CHORUS LEADER STANDING STILL QUIETLY"))
        self.assertIs(True, is_plural_speaker_head("THE CO-EDS STANDING STILL QUIETLY"))
        aq_matches, aq_trimmed = _strip_trailing_modifiers(
            "THE TRIO ASLEEP QUIETLY",
            list(_GROUP_WORD_TOKEN_RE.finditer("THE TRIO ASLEEP QUIETLY")),
        )
        self.assertEqual((2, True), (len(aq_matches), aq_trimmed))

        # Lines 1382, 1397, 1400, 1404: role heads, between slice, postnominal, and -ed length.
        self.assertIs(False, _is_singular_role_head("members"))
        self.assertIs(False, _is_singular_role_head("chorus"))
        self.assertIs(True, _is_singular_role_head("leader"))
        self.assertIs(True, is_group_speaker_label("THE CHORUS"))
        self.assertIs(False, is_group_speaker_label("THE OLD RETIRED CHORUS LEADER"))
        self.assertIs(True, is_group_speaker_label("THE OLD CHORUS ASLEEP LEADER"))
        self.assertIs(True, is_group_speaker_label("THE CHORUS ASLEEP LEADER"))
        self.assertIs(False, is_group_speaker_label("THE CHORUS RED LEADER"))
        self.assertIs(True, is_group_speaker_label("THE CHORUS AGED LEADER"))

        # Lines 1416, 1419, 1423: titled head boundaries.
        self.assertIs(False, is_group_speaker_label("THE LADY ADA GUARDS IN THE CROWD"))
        self.assertIs(False, is_plural_speaker_head("THE LADY ADA GUARDS"))
        self.assertIs(True, is_plural_speaker_head("DR. JO A. GUARDS"))
        self.assertIs(True, is_group_speaker_label("DR. JO A. GUARDS IN THE CROWD"))
        self.assertIs(True, is_plural_speaker_head("DR. ELIAS A. GUARDS"))
        self.assertIs(False, is_plural_speaker_head("DR. ELIAS WATERS CREW"))
        self.assertIs(False, is_group_speaker_label("DR. ELIAS WATERS CREW IN THE CROWD"))

        # Lines 1443-1444: possessive flag forwarded before compound preposition.
        self.assertEqual(("ALICE'S OLD AIDES ", "on"),
                         get_speaker_label_head("ALICE'S OLD AIDES ON-CALL IN THE CROWD"))
        self.assertEqual(("ALICE'S OLD AIDES ", "on"),
                         get_speaker_label_head("ALICE'S OLD AIDES ON-CALL NURSE"))

        # Lines 1527-1530, 1534-1535, 1537, 1550, 1552, 1555: quantifier and plural-head guards.
        self.assertIs(False, is_group_speaker_label("OLD MOST IN THE CROWD"))
        self.assertIs(False, is_plural_speaker_head("OLD MOST", preposition="in",
                                                    any_preposition_quantifier=True))
        self.assertIs(False, is_plural_speaker_head("VERY MOST", preposition="with",
                                                    any_preposition_quantifier=True))
        self.assertIs(True, is_group_speaker_label("OLD MOST OF THE CROWD"))
        self.assertIs(True, is_plural_speaker_head("OLD MOST", preposition="".join(["o", "f"]),
                                                   any_preposition_quantifier=True))
        self.assertIs(True, is_group_speaker_label("SOME OLD MOST IN THE CROWD"))
        self.assertIs(True, is_group_speaker_label("THE MOST IN THE CROWD"))
        self.assertIs(False, is_plural_speaker_head("VERY TWO", preposition="with",
                                                    any_preposition_quantifier=True))
        self.assertIs(True, is_group_speaker_label("SOME OLD TWO IN THE CROWD"))
        self.assertIs(False, is_group_speaker_label("OLD DOZEN IN THE CROWD"))
        self.assertIs(False, is_group_speaker_label("A TWO IN THE CROWD"))
        self.assertIs(False, is_group_speaker_label("THE WES- IN THE CROWD"))
        self.assertIs(False, is_plural_speaker_head("THE WES-", preposition="in"))
        self.assertIs(True, is_group_speaker_label("TWO AIDES- IN THE CROWD"))
        self.assertIs(True, is_group_speaker_label("MOST RUNNERS IN THE CROWD"))
        self.assertIs(True, is_plural_speaker_head("MOST RUNNERS"))
        self.assertIs(False, is_plural_speaker_head("OLD-AIDES"))
        self.assertIs(False, is_group_speaker_label("OLD OLD-AIDES IN THE CROWD"))
        self.assertIs(True, is_plural_speaker_head("TWO OLD-AIDES"))
        self.assertIs(True, is_plural_speaker_head("SOME OLD-AIDES"))

    def test_group_labels_and_protected_narration_merge_rules(self):
        for label in ("ALICE/BOB", "ALICE & BOB", "ALICE + BOB",
                      "RAM AND REM", "TWINS", "EMILIA (DUAL)", "CROWD"):
            with self.subTest(group_label=label):
                self.assertTrue(is_group_speaker_label(label))
        for label in ("ALICE", "ANDREW", "", None):
            with self.subTest(single_label=label):
                self.assertIs(False, is_group_speaker_label(label))

        for protected in ("NARRATOR", "NARRATION", "NARRATIVE", "UNKNOWN"):
            with self.subTest(protected=protected):
                self.assertFalse(is_speaker_merge_allowed(protected, "ALICE"))
                self.assertFalse(is_speaker_merge_allowed("ALICE", protected))

        # Group-to-single is refused on both sides; same-group spelling/NFC/spacing
        # variants are allowed; distinct group labels are refused.
        self.assertFalse(is_speaker_merge_allowed("RAM AND REM", "RAM"))
        self.assertFalse(is_speaker_merge_allowed("RAM", "RAM AND REM"))
        self.assertTrue(is_speaker_merge_allowed("RAM  AND  REM", "ram and rem"))
        self.assertTrue(is_speaker_merge_allowed("JOSÉ & ANA", "JOSE\u0301  &  ANA"))
        self.assertFalse(is_speaker_merge_allowed("RAM AND REM", "EMILIA AND PUCK"))


class AliasGraphAndProposalTests(unittest.TestCase):
    def test_alias_roots_handles_chains_diamonds_cycles_self_aliases_and_refused_edges(self):
        # Linear chain and reversed-order diamond hitting cached roots.
        roots, cyclic = _get_alias_roots({"B": "C", "A": "B", "D": "B"})
        self.assertEqual({"A": "C", "B": "C", "D": "C"}, roots)
        self.assertEqual(set(), cyclic)

        # Self-alias terminates without marking a cycle.
        roots, cyclic = _get_alias_roots({"A": "a"})
        self.assertEqual({"A": "a"}, roots)
        self.assertEqual(set(), cyclic)

        # Two-node cycle and tail leading into it (both orders).
        roots, cyclic = _get_alias_roots({"A": "B", "B": "A", "T": "A"})
        self.assertEqual({}, roots)
        self.assertEqual({"A", "B", "T"}, cyclic)

        # allowed_edge: allowed chain follows through; refused edge stops at terminal
        # (including when `following` exists with different casing than `canonical`).
        roots, cyclic = _get_alias_roots(
            {"A": "B", "B": "C"}, allowed_edge=is_speaker_merge_allowed)
        self.assertEqual({"A": "C", "B": "C"}, roots)
        self.assertEqual(set(), cyclic)

        roots, cyclic = _get_alias_roots(
            {"A": "NARRATOR"}, allowed_edge=is_speaker_merge_allowed)
        self.assertEqual({"A": "NARRATOR"}, roots)
        self.assertEqual(set(), cyclic)

        roots, cyclic = _get_alias_roots(
            {"A": "b", "B": "C"},
            allowed_edge=lambda u, v: (u, v) != ("A", "B"),
        )
        self.assertEqual({"A": "B", "B": "C"}, roots)
        self.assertEqual(set(), cyclic)

    def test_validated_and_saveable_alias_graph_rules(self):
        self.assertEqual({"A": "B", "B": "C"},
                         get_validated_alias_graph({" A ": " B ", "B": "C"}))
        with self.assertRaisesRegex(ValueError, r"A, B"):
            get_validated_alias_graph({"B": "A", "A": "B"})

        self.assertEqual({"A": "B"}, get_saveable_alias_graph({"A": "B"}))
        with self.assertRaises(ValueError):
            get_saveable_alias_graph({"A": "NARRATOR"})
        with self.assertRaises(ValueError):
            get_saveable_alias_graph({"RAM AND REM": "RAM"})

    def test_resolved_speaker_merge_map_flattens_chains_and_skips_cycles_and_protected_edges(self):
        with contextlib.redirect_stdout(io.StringIO()):
            # Cycle before valid chain still resolves the valid chain.
            resolved = get_resolved_speaker_merge_map(
                {"X": "Y", "Y": "X", "A": "B", "B": "C"})
            self.assertEqual({"A": "C", "B": "C"}, resolved)

            # Protected edge halts flattening while preserving the unprotected prefix.
            self.assertEqual(
                {"A": "B"},
                get_resolved_speaker_merge_map({"A": "B", "B": "NARRATOR"}),
            )

            # Self-alias produces no merge entry.
            self.assertEqual({}, get_resolved_speaker_merge_map({"ALICE": "ALICE"}))

    def test_safe_alias_proposals_flatten_conflicts_protection_cycles_and_roster_bounds(self):
        with contextlib.redirect_stdout(io.StringIO()):
            # Default flatten=True vs flatten=False over a human alias chain.
            self.assertEqual(
                {"A": "C"},
                get_safe_alias_proposals(
                    [{"A": "B"}], roster=["C"], existing_aliases={"B": "C"}),
            )
            self.assertEqual(
                {"A": "B"},
                get_safe_alias_proposals(
                    [{"A": "B"}], roster=["C"], existing_aliases={"B": "C"},
                    flatten=False),
            )

            # existing_aliases=None works; human-owned key/root and protected edge
            # are skipped without halting later valid proposals in the same map.
            self.assertEqual(
                {"NEW": "ROSTER"},
                get_safe_alias_proposals(
                    [{"H": "ROSTER", "NARRATOR": "ROSTER", "NEW": "ROSTER"}],
                    roster=["ROSTER"],
                    existing_aliases={"H": "OLD"},
                ),
            )
            self.assertEqual(
                {"NEW": "ROSTER"},
                get_safe_alias_proposals(
                    [{"NARRATOR": "ROSTER", "NEW": "ROSTER"}],
                    roster=["ROSTER"],
                ),
            )

            # Repeated same-target proposal is kept; conflicting target is dropped
            # (and stays conflicted in a 3rd map) without stopping later keys.
            self.assertEqual(
                {"AGREE": "R1", "AFTER": "R2"},
                get_safe_alias_proposals(
                    [{"AGREE": "R1", "CLASH": "R1"},
                     {"agree": "R1", "CLASH": "R2", "AFTER": "R2"},
                     {"CLASH": "R1"}],
                    roster=["R1", "R2"],
                ),
            )

            # Cycles and off-roster targets are skipped without stopping later keys.
            self.assertEqual(
                {"VALID": "R1"},
                get_safe_alias_proposals(
                    [{"C1": "C2", "C2": "C1", "OFF": "NOT_IN_ROSTER", "VALID": "R1"}],
                    roster=["R1"],
                ),
            )

            # Self-alias onto roster spelling is omitted, and a legacy protected
            # human edge cannot be laundered through an automatic proposal.
            self.assertEqual(
                {},
                get_safe_alias_proposals([{"ALICE": "alice"}], roster=["ALICE"]),
            )
            self.assertEqual(
                {},
                get_safe_alias_proposals(
                    [{"A": "B"}],
                    roster=["NARRATOR"],
                    existing_aliases={"B": "NARRATOR"},
                ),
            )

    def test_safe_alias_proposals_never_replace_a_human_root(self):
        # The terminal root of a human alias is human-owned even when it is not
        # itself a key in the registry, so no automatic edge may shadow it.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                {},
                get_safe_alias_proposals(
                    [{"B": "C"}],
                    roster=["B", "C"],
                    existing_aliases={"A": "B"},
                ),
            )
            # A different variant may still target the same root.
            self.assertEqual(
                {"D": "C"},
                get_safe_alias_proposals(
                    [{"B": "C", "D": "C"}],
                    roster=["B", "C", "D"],
                    existing_aliases={"A": "B"},
                ),
            )


class PrecomposedOptionalAccentTests(unittest.TestCase):
    """#2378: precomposed accents fold ONLY on Latin, Greek and Cyrillic bases."""

    def test_latin_greek_cyrillic_precomposed_accents_fold(self):
        pairs = [
            ("Latin acute", "José", "Jose"),
            ("Latin decomposed", "Jose\u0301", "Jose"),
            ("Latin tilde", "Aña", "Ana"),
            ("Latin Spanish", "Sofía", "Sofia"),
            ("Latin surname", "Martínez", "Martinez"),
            ("Latin umlaut", "Müller", "Muller"),
            ("Vietnamese stacked", "Nguyễn", "Nguyen"),
            ("Vietnamese multi-mark", "Lệ", "Le"),
            ("Vietnamese horn+tilde", "Thữ", "Thu"),
            ("Greek tonos", "Αλέξης", "Αλεξης"),
            ("Greek dialytika", "Μαΐου", "Μαιου"),
            ("Greek dialytika only", "ϊ", "ι"),
            ("Greek iota subscript", "ᾇ", "αι"),
            ("Cyrillic yo", "Фёдор", "Федор"),
            ("Cyrillic short i", "Дмитрий", "Дмитрии"),
            ("Cyrillic yi", "Їжак", "Іжак"),
        ]
        for label, accented, plain in pairs:
            with self.subTest(label=label):
                self.assertEqual(_identity_key(accented), _identity_key(plain))

    def test_other_scripts_and_distinct_base_letters_do_not_fold(self):
        distinct_pairs = [
            ("Katakana dakuten", "カ", "ガ"),
            ("Katakana decomposed dakuten", "カ", "カ\u3099"),
            ("Katakana handakuten", "ハ", "パ"),
            ("Katakana dakuten vs handakuten", "バ", "パ"),
            ("Hiragana dakuten", "か", "が"),
            ("Hiragana handakuten", "は", "ぱ"),
            ("Arabic alef hamza", "أحمد", "احمد"),
            ("Arabic alef madda", "آدم", "ادم"),
            ("Hangul syllables", "김", "감"),
            ("Devanagari matra", "राम", "रमा"),
            ("Thai vowel", "กิ", "ก"),
            ("CJK", "夜", "風"),
            ("Latin slashed o", "Søren", "Soren"),
            ("Latin d with stroke", "Đorđe", "Dorde"),
            ("Latin l with stroke", "Łukasz", "Lukasz"),
        ]
        for label, first, second in distinct_pairs:
            with self.subTest(label=label):
                self.assertNotEqual(_identity_key(first), _identity_key(second))
        # Decomposed and precomposed kana dakuten still compose to the same key.
        self.assertEqual(_identity_key("ガ"), _identity_key("カ\u3099"))
        # Dotted Turkish İ still folds with plain I/i (existing casefold fold).
        self.assertEqual(_identity_key("İbrahim"), _identity_key("Ibrahim"))
        # Dotless ı folds with I/i as well. This replaces the earlier pin that
        # kept them apart: `"ırmak".upper()` is `IRMAK`, so that pin split a
        # name from its own upper case (#2665). The owner decided on 2026-12-06
        # to merge ı with i, so `Kılıç`, `KILIÇ` and `Kiliç` are one speaker.
        self.assertEqual(_identity_key("Irmak"), _identity_key("ırmak"))
        self.assertEqual(_identity_key("ı"), _identity_key("i"))
        # Non-composing marks keep folding as before.
        self.assertEqual(_identity_key("q\u0301"), _identity_key("q"))

    def test_saved_voice_config_keys_resolve_through_identity_indexed_lookups(self):
        # Voice configs persist raw speaker labels (never _identity_key values).
        # `resolve_speaker_label` is the identity-indexed helper a saved config
        # key flows through; the render path `tts.get_resolved_speaker` is an
        # exact dict lookup and stays exact (unchanged on this branch). So an
        # old-format config keyed under "JOSÉ" resolves for every spelling
        # here, while the renderer only finds the exact key it stores.
        saved = json.loads(json.dumps({
            "JOSÉ": {"type": "custom", "voice": "Ryan", "seed": "42"},
            "NARRATOR": {"type": "custom", "voice": "Aiden", "seed": "1"},
        }))
        for query in ("JOSÉ", "José", "Jose", "Jose\u0301"):
            with self.subTest(query=query):
                resolved = resolve_speaker_label(query, saved.keys())
                self.assertEqual("JOSÉ", resolved)
                self.assertEqual("42", saved[resolved]["seed"])
        out = stabilize_speaker_identities(
            [_entry("José"), _entry("Jose"), _entry("Jose\u0301")],
            established_speakers=list(saved.keys()),
        )
        self.assertEqual(["JOSÉ", "JOSÉ", "JOSÉ"],
                         [entry["speaker"] for entry in out["entries"]])
        # An old alias file mapping accented -> plain remains valid (no cycle).
        old_aliases = json.loads(json.dumps({"JOSÉ": "JOSE"}))
        self.assertEqual({"JOSÉ": "JOSE"}, get_validated_alias_graph(old_aliases))
        self.assertEqual({"JOSÉ": "JOSE"}, get_resolved_speaker_merge_map(old_aliases))

    def test_roster_pairs_main_already_collapsed_still_canonicalise(self):
        # H1: a pair the accent fold NEWLY collapsed is reported but no longer
        # stops main's canonicalisation. Case, punctuation and spacing pairs
        # already shared a key on main and must keep canonicalising onto the
        # first roster spelling, with no review row.
        cases = [
            (["ALICE", "Alice"], "alice", "ALICE"),
            (["A-LICE", "ALICE"], "alice", "A-LICE"),
            (["A LICE", "ALICE"], "a lice", "A LICE"),
            (["Mrs Harville", "Mrs. Harville"], "mrs harville", "Mrs Harville"),
        ]
        for roster, entry, expected in cases:
            with self.subTest(roster=roster):
                out = stabilize_speaker_identities(
                    [_entry(entry)], established_speakers=roster)
                self.assertEqual([expected],
                                 [row["speaker"] for row in out["entries"]])
                self.assertEqual([], out["review"])

    def test_accent_fold_roster_collision_canonicalises_as_main_and_is_reported(self):
        # H1 + F1: JOSÉ/JOSE differ on main's key and only the accent fold joins
        # them, so one review row reports the collision. The entry still takes
        # the canonical of its own main-key group exactly as it did on main.
        out = stabilize_speaker_identities(
            [_entry("Jose")], established_speakers=["JOSÉ", "JOSE"])
        self.assertEqual(["JOSE"], [row["speaker"] for row in out["entries"]])
        self.assertEqual(1, len(out["changes"]))
        self.assertEqual(1, len(out["review"]))
        self.assertEqual("JOSE", out["review"][0]["speaker"])
        self.assertEqual(["JOSÉ"],
                         [cand["speaker"] for cand in out["review"][0]["candidates"]])

    def test_mixed_roster_key_keeps_each_main_group_canonical(self):
        # F1: a key holding both a pair main already collapsed (JOSE/Jose) and
        # an accent-only spelling (JOSÉ) is grouped by main's key first, so the
        # entry takes its own group's canonical and one row reports JOSÉ/JOSE.
        roster = ["JOSÉ", "JOSE", "Jose"]
        for entry, expected, report_speaker, candidates in (
                ("jose", "JOSE", "JOSE", ["JOSÉ"]),
                ("Jose", "JOSE", "JOSE", ["JOSÉ"]),
                ("José", "JOSÉ", "JOSÉ", ["JOSE"])):
            with self.subTest(entry=entry):
                out = stabilize_speaker_identities(
                    [_entry(entry)], established_speakers=roster)
                self.assertEqual([expected],
                                 [row["speaker"] for row in out["entries"]])
                self.assertEqual(1, len(out["review"]))
                self.assertEqual(report_speaker, out["review"][0]["speaker"])
                self.assertEqual(candidates,
                                 [cand["speaker"]
                                  for cand in out["review"][0]["candidates"]])
        # A spelling only the fold joins names no main-key group: it keeps its
        # own spelling and is still reported instead of silently rewritten.
        joined = "JOSÊ"
        out = stabilize_speaker_identities(
            [_entry(joined)], established_speakers=roster)
        self.assertEqual([joined], [row["speaker"] for row in out["entries"]])
        self.assertEqual(1, len(out["review"]))
        self.assertEqual(["JOSE", "JOSÉ"],
                         [cand["speaker"] for cand in out["review"][0]["candidates"]])

    def test_vietnamese_optional_accents_fold_as_documented(self):
        # N3: the limits name the common Vietnamese merges users will hit.
        for accented, plain in (("Lê", "Le"), ("Trần", "Tran"),
                                ("Đặng", "Đang"), ("Nguyễn", "Nguyen")):
            with self.subTest(accented=accented):
                self.assertEqual(_identity_key(accented), _identity_key(plain))
        # Đ/đ is a base letter with a stroke, not an optional accent.
        self.assertNotEqual(_identity_key("Đặng"), _identity_key("Dang"))

    def test_resolve_speaker_label_matches_main_when_a_main_key_match_exists(self):
        # B1: main's pre-#2378 key answers first. For a fold-only pair the two
        # main keys differ, so the query keeps its own spelling, exactly as
        # main did; for a pair main already collapsed, the sorted-first
        # spelling main chose still wins.
        self.assertEqual("JOSÉ", resolve_speaker_label("JOSÉ", ["JOSÉ", "JOSE"]))
        self.assertEqual("JOSE", resolve_speaker_label("JOSE", ["JOSÉ", "JOSE"]))
        self.assertEqual("JOSE", resolve_speaker_label("Jose", ["JOSÉ", "JOSE"]))
        self.assertEqual("JOSÉ", resolve_speaker_label("JOSÉ", ["JOSE", "JOSÉ"]))
        self.assertEqual("JOSÉ", resolve_speaker_label("Jose\u0301", ["JOSE", "JOSÉ"]))
        self.assertEqual("ALICE", resolve_speaker_label("Alice", ["ALICE", "Alice"]))
        self.assertEqual("ALICE", resolve_speaker_label("alice", ["ALICE", "Alice"]))
        # No main-key match and no fold match stays None.
        self.assertIsNone(resolve_speaker_label("NOBODY", ["JOSÉ", "JOSE"]))
        # An empty label never resolves onto a punctuation-only label whose
        # identity key is also empty.
        self.assertIsNone(resolve_speaker_label("", ["-", "ALICE"]))

    def test_old_alias_chain_across_the_fold_stays_readable_and_is_reported(self):
        # L2: main read {"JOSÉ": "JOSE", "JOSE": "ALICE"} as one chain to
        # ALICE. Keep that graph and report the redundant fold edge as a row.
        legacy = {"JOSÉ": "JOSE", "JOSE": "ALICE"}
        self.assertEqual(legacy, get_validated_alias_graph(legacy))
        self.assertEqual({"JOSÉ": "ALICE", "JOSE": "ALICE"},
                         get_resolved_speaker_merge_map(legacy))
        self.assertEqual([{"variants": ["JOSE", "JOSÉ"],
                           "targets": {"JOSE": "ALICE", "JOSÉ": "JOSE"}}],
                         get_alias_identity_review_rows(legacy))
        # Two different identities under one folded key are now refused (main
        # had two keys here and accepted it); `{"A": "B", "a": "C"}` is main's
        # own refusal and stays.
        with self.assertRaises(ValueError):
            get_validated_alias_graph({"JOSÉ": "ALICE", "JOSE": "BOB"})
        with self.assertRaises(ValueError):
            get_validated_alias_map({"A": "B", "a": "C"})
        # A registry with no fold collision reports no rows.
        self.assertEqual([], get_alias_identity_review_rows({"ALICE": "ALICIA"}))

    def test_alias_two_cycle_across_the_fold_still_raises(self):
        # F3: main raised a cycle for {"JOSÉ": "JOSE", "JOSE": "JOSÉ"}. The
        # graph is traversed on main's key, so the fold cannot turn the loop
        # into a self-edge or hide it.
        cycle = {"JOSÉ": "JOSE", "JOSE": "JOSÉ"}
        with self.assertRaisesRegex(ValueError, "cycle"):
            get_validated_alias_graph(cycle)
        with self.assertRaisesRegex(ValueError, "cycle"):
            get_saveable_alias_graph(cycle)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual({}, get_resolved_speaker_merge_map(cycle))

    def test_merge_map_follows_main_key_chain_across_the_fold(self):
        # F3: the flattening traversal uses the same main-key identity, so a
        # legacy chain through an accented spelling still reaches ALICE exactly
        # as on main. A new-key index would stop at JOSÉ.
        legacy = {"JOSÉ": "ALICE", "JOSE": "JOSÉ"}
        self.assertEqual(legacy, get_validated_alias_graph(legacy))
        self.assertEqual({"JOSÉ": "ALICE", "JOSE": "ALICE"},
                         get_resolved_speaker_merge_map(legacy))

    def test_alias_target_stops_a_fold_only_hop(self):
        # r6 B2: `JOSÉ` is a target spelling, so main's key finds it and the
        # fold must not move it onto the source `JOSE`'s edge. AL stays on
        # JOSÉ; only JOSE reaches BOB, exactly as on main.
        registry = {"AL": "JOSÉ", "JOSE": "BOB"}
        self.assertEqual(registry, get_validated_alias_graph(registry))
        self.assertEqual(registry, get_resolved_speaker_merge_map(registry))
        mirror = {"AL": "JOSE", "JOSÉ": "BOB"}
        self.assertEqual(mirror, get_resolved_speaker_merge_map(mirror))

    def test_graph_refused_cycle_stops_like_main(self):
        # rev5 N3: the helper is also called with an unvalidated registry in
        # tests. Its cycle stop is main's (a main key that comes round again),
        # so the terminal is ALICE, exactly as main, not the intermediate
        # spelling a label-level stop returned.
        from pass_quality import _resolve_alias_canonical
        self.assertEqual(
            "ALICE",
            _resolve_alias_canonical(
                "Alice", {"Alice": "Элла", "Элла": "ALICE"}))

    def test_alias_review_reports_a_target_source_fold_collision(self):
        # r6 B2: validation passes a target/source fold collision without
        # moving either name, so the review row is the only report. The
        # "two distinct targets" filter still keeps a shared target silent.
        self.assertEqual(
            [{"variants": ["JOSE", "JOSÉ"],
              "targets": {"JOSE": "BOB", "JOSÉ": "JOSÉ"}}],
            get_alias_identity_review_rows({"AL": "JOSÉ", "JOSE": "BOB"}))
        self.assertEqual(
            [{"variants": ["JOSE", "JOSÉ"],
              "targets": {"JOSE": "JOSE", "JOSÉ": "BOB"}}],
            get_alias_identity_review_rows({"AL": "JOSE", "JOSÉ": "BOB"}))
        self.assertEqual(
            [], get_alias_identity_review_rows({"JOSÉ": "ALICE", "JOSE": "ALICE"}))

    def test_cast_canonical_stops_a_fold_only_alias_edge(self):
        # r6 B1: `JOSE` is an exact cast canonical, so main's key finds it in
        # the known set and the alias edge {"JOSÉ": "ANNA"} is not followed.
        # Without the cast the same registry is the allowed fold-only link.
        from pass_quality import _resolve_alias_canonical
        from speaker_identity import get_alias_resolution_index
        aliases = {"JOSÉ": "ANNA"}
        index = get_alias_resolution_index(aliases, {"ANNA", "JOSE"})
        self.assertEqual("JOSE", _resolve_alias_canonical("JOSE", aliases, index))
        self.assertEqual("ANNA", _resolve_alias_canonical("JOSÉ", aliases, index))
        self.assertEqual("ANNA", _resolve_alias_canonical("JOSE", aliases))
        # The known-name set alone is enough for the helper to build the same
        # index; dropping it reintroduces the fold-only hop (r6 mutant).
        self.assertEqual(
            "JOSE",
            _resolve_alias_canonical("JOSE", aliases,
                                     known_names={"ANNA", "JOSE"}))

    def test_alias_index_target_stops_a_fold_only_hop_without_a_cast(self):
        # The same decision without a cast: the registry's own target spelling
        # is a known name, so the mirror registry does not move it either.
        from pass_quality import _resolve_alias_canonical
        from speaker_identity import get_alias_resolution_index
        aliases = {"AL": "JOSÉ", "JOSE": "BOB"}
        index = get_alias_resolution_index(aliases)
        self.assertEqual(["JOSÉ", "JOSÉ", "BOB"],
                         [_resolve_alias_canonical(name, aliases, index)
                          for name in ("AL", "JOSÉ", "JOSE")])

    def test_colliding_roster_entries_canonicalise_as_main_and_report_once(self):
        # F1: two entries that fold to one key are each rewritten onto the
        # canonical of their own main-key group, exactly as on main, while one
        # review record for the colliding key still reports the fold.
        entries = [_entry("Jose"), _entry("José")]
        out = stabilize_speaker_identities(entries, established_speakers=["JOSÉ", "JOSE"])
        self.assertEqual(["JOSE", "JOSÉ"],
                         [entry["speaker"] for entry in out["entries"]])
        self.assertEqual(2, len(out["changes"]))
        self.assertEqual(1, len(out["review"]))
        self.assertEqual(1, out["review"][0]["entry_number"])
        self.assertEqual("JOSE", out["review"][0]["speaker"])
        self.assertEqual(["JOSÉ"],
                         [cand["speaker"] for cand in out["review"][0]["candidates"]])
        self.assertEqual(1.0, out["review"][0]["candidates"][0]["similarity"])

        exact_entries = [_entry("JOSE"), _entry("JOSÉ")]
        exact_out = stabilize_speaker_identities(
            exact_entries, established_speakers=["JOSÉ", "JOSE"])
        self.assertEqual(["JOSE", "JOSÉ"],
                         [entry["speaker"] for entry in exact_out["entries"]])
        self.assertEqual([], exact_out["changes"])
        self.assertEqual(1, len(exact_out["review"]))
        self.assertEqual("JOSE", exact_out["review"][0]["speaker"])
        self.assertEqual(["JOSÉ"],
                         [c["speaker"] for c in exact_out["review"][0]["candidates"]])

        # Conflicting alias registry targets fail loud with ValueError.
        with self.assertRaises(ValueError):
            get_validated_alias_map({"JOSÉ": "ALICE", "JOSE": "BOB"})

        # Tag proofs resolve the tag by main's key first, so the colliding
        # roster still answers main's label instead of dropping the proof
        # (#2464 F1). The quotation text must match the source for a proof.
        from pass_quality import get_attribution_tag_proofs
        proofs, _ = get_attribution_tag_proofs(
            [{"type": "SPOKEN", "text": "Hello."}],
            '\u201cHello.\u201d said Jose.',
            established_names={"JOSÉ", "JOSE"},
        )
        self.assertEqual({"JOSE"}, {proof["speaker"] for proof in proofs.values()})


class FoldPairResolutionAndZwjNameTests(unittest.TestCase):
    """#2464 B1/B2: shared resolution order and byte-identical ZWJ names."""

    ROSTER = ["JOSE", "JOSÉ", "ALICE"]

    # Real spellings: the ZWJ is orthographic, not decoration.
    ZWJ_NAMES = (
        "\u0dc1\u0dca\u200d\u0dbb\u0dd3 \u0dbd\u0d82\u0d9a\u0dcf",  # Sinhala
        "\u0d05\u0d35\u0d28\u0d4d\u200d",                          # Malayalam
        "\u0915\u094d\u200d\u0937",                                # Devanagari
    )

    def test_safe_alias_proposals_keep_a_fold_pair_in_both_directions(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                {"JOSE": "JOSÉ"},
                get_safe_alias_proposals([{"JOSE": "JOSÉ"}], self.ROSTER))
            self.assertEqual(
                {"JOSÉ": "JOSE"},
                get_safe_alias_proposals([{"JOSÉ": "JOSE"}], self.ROSTER))

    def test_parse_alias_response_keeps_a_fold_pair_in_both_directions(self):
        import find_nicknames
        with contextlib.redirect_stdout(io.StringIO()):
            for alias, canonical in (("JOSE", "JOSÉ"), ("JOSÉ", "JOSE")):
                with self.subTest(alias=alias, canonical=canonical):
                    aliases, evidence = find_nicknames._parse_alias_response(
                        json.dumps({"aliases": {alias: canonical}}), self.ROSTER)
                    self.assertEqual({alias: canonical}, aliases)
                    self.assertEqual({}, evidence)

    def test_review_dedupe_merges_a_fold_pair_in_both_directions(self):
        from unittest import mock
        import review_script
        for index, alias, canonical in (
                (0, "JOSÉ", "JOSE"), (1, "JOSE", "JOSÉ")):
            with self.subTest(alias=alias, canonical=canonical):
                entries = [{"speaker": "JOSÉ", "text": "Hello there, friend."},
                           {"speaker": "JOSE", "text": "Good morning to you."},
                           {"speaker": "ALICE", "text": "Hi."}]
                with contextlib.redirect_stdout(io.StringIO()), \
                        mock.patch.object(review_script, "call_llm_for_object",
                                          return_value={alias: canonical}):
                    mapping, renamed, changes = review_script.dedupe_speakers(
                        None, "CPU stand-in", entries)
                self.assertEqual({alias: canonical}, mapping)
                self.assertEqual(1, renamed)
                self.assertEqual([(index, "speaker", canonical)], changes)

    def test_label_index_lookup_uses_main_key_first(self):
        # F2: the index's own lookup is the one resolution order, so a direct
        # consumer answers like `resolve_speaker_label` and main.
        from speaker_identity import get_speaker_label_index
        index = get_speaker_label_index(["JOSÉ", "JOSE"])
        self.assertEqual(1, len(index))
        self.assertEqual(["jose"], list(index))
        self.assertEqual("JOSÉ", index["JOSÉ"])
        self.assertEqual("JOSÉ", index.get("JOSÉ"))
        self.assertEqual("JOSE", index["JOSE"])
        self.assertEqual("JOSE", index.get("JOSE"))
        self.assertIsNone(index.resolve("NOBODY"))
        self.assertIsNone(index.get("NOBODY"))
        self.assertNotIn("NOBODY", index)
        self.assertIn("JOSÉ", index)
        self.assertIn("JOSE", index)
        # Iteration still yields one folded-key group with the sorted-first
        # label, for callers that group rather than resolve.
        self.assertEqual(["JOSE"], list(index.values()))
        case_pair = get_speaker_label_index(["ALICE", "Alice"])
        self.assertEqual("ALICE", case_pair["Alice"])
        # N2: iteration and lookup are different views, deliberately. A group's
        # value may be a different spelling from the one main's key chooses.
        mixed = get_speaker_label_index(["JOSÉ", "Jose"])
        self.assertEqual([("jose", "JOSÉ")], list(mixed.items()))
        self.assertEqual("Jose", mixed["jose"])
        self.assertEqual("JOSÉ", mixed["JOSÉ"])

    def test_every_category_cf_code_point_counts_as_invisible(self):
        # E: Cf is derived from the running Unicode at first use, not pinned to
        # the interpreter the list was written on. Scan every code point so a
        # future Cf addition cannot leave a silent-only "name" visible.
        import unicodedata
        from speaker_identity import (
            _get_cf_speaker_codepoints, _is_invisible_speaker_character,
            get_normalized_speaker_label)
        cf = [codepoint for codepoint in range(0x110000)
              if unicodedata.category(chr(codepoint)) == "Cf"]
        self.assertTrue(cf)
        self.assertEqual(frozenset(cf), _get_cf_speaker_codepoints())
        for codepoint in cf:
            with self.subTest(codepoint=hex(codepoint)):
                self.assertTrue(_is_invisible_speaker_character(chr(codepoint)))
                self.assertEqual("", get_normalized_speaker_label(chr(codepoint)))

    def test_normalization_stabilize_and_voice_lookup_preserve_zwj_names(self):
        from silent_word_characters import remove_silent_word_characters
        import tts
        from speaker_identity import get_normalized_speaker_label
        for label in self.ZWJ_NAMES:
            with self.subTest(label=label):
                # B2: main's exact formula, byte for byte, ZWJ included.
                main_normalized = " ".join(
                    remove_silent_word_characters(label).split())
                self.assertEqual(main_normalized,
                                 get_normalized_speaker_label(label))
                self.assertEqual(label, get_normalized_speaker_label(label))
                self.assertIn("\u200d", get_normalized_speaker_label(label))
                out = stabilize_speaker_identities([_entry(label)], [])
                self.assertEqual([label],
                                 [e["speaker"] for e in out["entries"]])
                self.assertEqual([], out["changes"])
                self.assertEqual([label], out["speakers"])
                # The renderer is an exact lookup, so the stored key must match.
                config = {label: {"type": "custom", "voice": "v"}}
                self.assertEqual(label, tts.get_resolved_speaker(label, config))
                self.assertIn(label, config)

    def test_zwsp_inside_a_name_is_kept_not_turned_into_a_space(self):
        from speaker_identity import get_normalized_speaker_label
        self.assertEqual("Ali\u200bBaba", get_normalized_speaker_label("Ali\u200bBaba"))
        out = stabilize_speaker_identities([_entry("Ali\u200bBaba")], [])
        self.assertEqual(["Ali\u200bBaba"], [e["speaker"] for e in out["entries"]])
        self.assertEqual([], out["changes"])

    def test_main_key_alias_conflict_is_still_refused(self):
        # L1: main refused two targets for one main key; the fold must not
        # soften it (`{"JOSE": "ALICE", "jose": "JOSE"}`).
        with self.assertRaisesRegex(
                ValueError, "conflicting normalized targets for 'jose'"):
            get_validated_alias_map({"JOSE": "ALICE", "jose": "JOSE"})
        with self.assertRaises(ValueError):
            get_validated_alias_map({"A": "B", "a": "C"})

    def test_three_way_fold_registry_main_refused_is_still_refused(self):
        # L2: main raised for 'jose' here; the fold must not accept it.
        with self.assertRaisesRegex(
                ValueError, "conflicting normalized targets for 'jose'"):
            get_validated_alias_map(
                {"JOSE": "ALICE", "jose": "JOSÉ", "JOSÉ": "ALICE"})
        # The decided legacy chain still reads, and two different targets for
        # one folded identity are now refused (not main's refusal).
        self.assertEqual({"JOSÉ": "JOSE", "JOSE": "ALICE"},
                         get_validated_alias_map({"JOSÉ": "JOSE", "JOSE": "ALICE"}))
        with self.assertRaises(ValueError):
            get_validated_alias_map({"JOSÉ": "ALICE", "JOSE": "BOB"})


    def test_proposal_guard_refuses_only_the_folds_own_links(self):
        # B3 (#2464 r7): the human-key guard refuses an automatic alias the fold
        # made (`JOSE -> JOSÉ` against a human `JOSÉ` source), so the persona
        # path designs JOSE. A proposal main's own key already made
        # (`Jose -> JOSE`) is not refused because an unrelated human root
        # (`Josè`) happens to fold onto it.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual({}, get_safe_alias_proposals(
                [{"JOSE": "JOSÉ"}], ["ANNA", "JOSÉ", "JOSE"],
                {"JOSÉ": "ANNA"}))
            self.assertEqual({"Jose": "JOSE"}, get_safe_alias_proposals(
                [{"Jose": "JOSE"}], ["JOSE", "Josè", "Sofía", "AL"],
                {"Sofía": "Josè"}))
            # The human root is still protected when the proposal is not a
            # main-key pair.
            self.assertEqual({}, get_safe_alias_proposals(
                [{"B": "C"}], ["B", "C"], {"A": "B"}))

    def test_conflicting_fold_proposals_do_not_refuse_the_whole_run(self):
        # Two fold-equal spellings may reach the automatic proposal map with
        # two targets (a script with JOSÈ, Jose and Josè). The saved registry's
        # conflict rule must not abort persona generation; the guard keeps the
        # main-key proposal and drops the other.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual({"Jose": "JOSE"}, get_safe_alias_proposals(
                [{"Jose": "JOSE", "JOSÈ": "JOSE", "Josè": "JOSÈ"}],
                ["JOSE", "JOSÈ", "Josè", "MARÍA"]))
            # A shape error is still a shape error.
            for bad in ([], "BOB", {"JOSE": None}, {"JOSE": ""},
                        {"JOSE": "ALICE", " JOSE ": "BOB"}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    get_safe_alias_proposals([bad], ["JOSE"])


    def test_a_main_key_proposal_wins_over_a_fold_only_one_in_either_order(self):
        # `Jose -> JOSE` is main's own key link; `JOSÉ -> JOSE` is the fold's.
        # When both propose the same character, the main-key proposal wins
        # regardless of arrival order, so the alias lands on the spelling the
        # script actually used (#2464 r7 B3).
        with contextlib.redirect_stdout(io.StringIO()):
            for mapping in ({"JOS\u00c9": "JOSE", "Jose": "JOSE"},
                            {"Jose": "JOSE", "JOS\u00c9": "JOSE"}):
                with self.subTest(mapping=mapping):
                    self.assertEqual({"Jose": "JOSE"}, get_safe_alias_proposals(
                        [mapping], ["JOSE", "JOS\u00c9", "Jose"]))

    def test_a_main_key_proposal_onto_a_human_source_is_refused(self):
        # Main's own guard: a spelling a human decision already covers may not
        # be re-decided by an automatic proposal, even when the fold adds
        # nothing. This is kept from main (#2464 r7 B3, Rule 9).
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual({}, get_safe_alias_proposals(
                [{"ALICE": "alice"}], ["ALICE", "alice"], {"ALICE": "BOB"}))
            self.assertEqual({}, get_safe_alias_proposals(
                [{"ALICE": "BOB"}], ["ALICE", "BOB"], {"ALICE": "BOB"}))


class SilentLabelSiteBranchTests(unittest.TestCase):
    """One discriminating test per routed #2408 site the gate flagged (L1)."""

    def test_cast_alias_filter_drops_a_silent_only_alias(self):
        from three_pass_generate import get_cast_from_data
        cast = get_cast_from_data([
            {"name": "ALICE", "aliases": ["\u200b", "ALLY"]},
            {"name": "BOB", "aliases": []},
        ])
        self.assertEqual(["ALLY"], cast["alias_groups"][0][1:])
        self.assertEqual({"ALLY": "ALICE"}, cast["alias_to_name"])
        # A silent-only canonical name is still a bad entry.
        with self.assertRaises(ValueError):
            get_cast_from_data([{"name": "\u200b", "aliases": []}])

    def test_review_dedupe_drops_a_silent_only_alias_target(self):
        from unittest import mock
        import review_script
        entries = [{"speaker": "ALICE", "text": "Hello."},
                   {"speaker": "BOB", "text": "Hi."}]
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(review_script, "call_llm_for_object",
                                  return_value={"ALICE": "\u200b"}):
            mapping, renamed, changes = review_script.dedupe_speakers(
                None, "CPU stand-in", entries)
        self.assertEqual({}, mapping)
        self.assertEqual(0, renamed)
        self.assertEqual([], changes)

    def test_speaker_samples_drop_a_silent_only_speaker(self):
        import review_script
        samples = review_script._collect_speaker_samples([
            {"speaker": "\u200b", "text": "Hidden."},
            {"speaker": "ALICE", "text": "Hello."},
        ])
        self.assertEqual(["ALICE"], list(samples))

    def test_traits_timeline_and_established_traits_drop_silent_speakers(self):
        import speaker_traits
        entries = [
            {"speaker": "\u200b", "speaker_gender": "female",
             "speaker_age_group": "adult"},
        ] * 10 + [
            {"speaker": "\u200b", "speaker_gender": "male",
             "speaker_age_group": "adult"},
        ] * 10 + [
            {"speaker": "ALICE", "speaker_gender": "female",
             "speaker_age_group": "adult"},
        ]
        # Ten lines of one state then ten of another is a settled change for a
        # real speaker, so a silent-only speaker would surface here if the
        # routed filter were the old `.strip()`.
        self.assertEqual({}, speaker_traits.get_state_timeline(entries))
        self.assertEqual({"ALICE": "female, adult"},
                         speaker_traits.get_established_traits(entries))

    def test_dialogue_spans_speaker_labels_ignores_silent_names(self):
        # Equivalence note: the regex capture must start with a visible word
        # character, so a captured label is never silent-only. This pins the
        # routed filter with a name that `.strip()` would have kept.
        import dialogue_spans
        source = "\u200b \u201cOne.\u201d \u200b \u201cTwo.\u201d \u200b \u201cThree.\u201d"
        self.assertEqual([], dialogue_spans.speaker_labels(
            source, minimum_repeats=1, speaker_names=["\u200b"]))

    def test_tag_characters_and_arabic_number_signs_count_as_empty(self):
        from speaker_identity import get_normalized_speaker_label
        for label in ("\U000e0041", "\U000e0054\U000e0041\U000e0047",
                      "\u0600", "\u0605", "\u06dd"):
            with self.subTest(label=repr(label)):
                self.assertEqual("", get_normalized_speaker_label(label))
                with self.assertRaises(ValueError):
                    get_validated_alias_map({label: "ALICE"})

    def test_invisible_characters_split_by_spaces_count_as_empty(self):
        # N1: the body promises "invisible or whitespace", and the key already
        # says empty; the normalizer must agree.
        from speaker_identity import get_normalized_speaker_label
        for label in ("\ufe0f \ufe0f", "\u200b \u200b", "\u034f\u200b \u2060"):
            with self.subTest(label=repr(label)):
                self.assertEqual("", get_normalized_speaker_label(label))
                self.assertEqual("", _identity_key(label))

    def test_voice_asset_summary_treats_a_silent_only_alias_as_no_alias(self):
        # N5: the voices API now uses the runtime's own alias decision.
        from routers import voices as voices_router
        self.assertIsNone(
            voices_router._voice_asset_summary({"alias_of": "\u00ad"})["alias_of"])
        self.assertEqual(
            "ALICE",
            voices_router._voice_asset_summary({"alias_of": "ALICE"})["alias_of"])


class UnifiedSpeakerEmptinessTests(unittest.TestCase):
    """#2408: every speaker-emptiness check routes through get_normalized_speaker_label."""

    EMPTY_LABELS = ("\u00ad", "\u200b", "\u200d", "\u2060", " \u00ad \u200b \u200d ", "   ")

    def test_normalized_speaker_label_and_alias_map_reject_silent_only_labels(self):
        from speaker_identity import get_normalized_speaker_label
        for label in self.EMPTY_LABELS:
            with self.subTest(label=repr(label)):
                self.assertEqual("", get_normalized_speaker_label(label))
                with self.assertRaises(ValueError):
                    get_validated_alias_map({label: "ALICE"})
                with self.assertRaises(ValueError):
                    get_validated_alias_map({"ALICE": label})
                out = stabilize_speaker_identities(
                    [_entry(label)], established_speakers=[label, "ALICE"])
                self.assertEqual(["ALICE"], out["speakers"])
        self.assertEqual("ALICE\u200bBOB", get_normalized_speaker_label("ALICE\u200bBOB"))

    def test_format_character_only_labels_count_as_empty(self):
        # N2: Unicode category Cf is a display hint, never a name. ZWNJ, BOM,
        # bidi controls and the other default-ignorables take the same
        # emptiness answer as whitespace, so they cannot be a speaker or a key.
        from speaker_identity import get_normalized_speaker_label
        labels = ("\u200c", "\ufeff", "\u200e", "\u200f", "\u202a", "\u202e",
                  "\u2066", "\u2069", "\u180e", "\u2062", "\u2063",
                  "\u200c\ufeff\u200e")
        for label in labels:
            with self.subTest(label=repr(label)):
                self.assertEqual("", get_normalized_speaker_label(label))
                with self.assertRaises(ValueError):
                    get_validated_alias_map({label: "ALICE"})
                with self.assertRaises(ValueError):
                    get_validated_alias_map({"ALICE": label})
        # A format character inside a real name stays part of that name.
        self.assertEqual("A\u200cB", get_normalized_speaker_label("A\u200cB"))
        self.assertEqual("ALICE\ufeffBOB", get_normalized_speaker_label("ALICE\ufeffBOB"))
        # The empty-key roster label no longer captures a punctuation-only line.
        out = stabilize_speaker_identities(
            [_entry("-")], established_speakers=["\u200c"])
        self.assertEqual(["-"], [row["speaker"] for row in out["entries"]])
        self.assertEqual([], out["changes"])

    def test_default_ignorable_mn_labels_count_as_empty(self):
        # F4: VS16 and CGJ are category Mn, not Cf, but they render as nothing
        # and are Default_Ignorable. The one shared set makes them empty exactly
        # like whitespace and Cf, so they can neither name a speaker nor capture
        # a punctuation-only line.
        from speaker_identity import get_normalized_speaker_label
        labels = ("\ufe0f", "\u034f", "\ufe0f\u034f", "\u180b", "\u180f",
                  "\u115f", "\u3164", "\ufe00", " \ufe0f\u034f ",
                  "\U000e0100", "\u17b4")
        for label in labels:
            with self.subTest(label=repr(label)):
                self.assertEqual("", get_normalized_speaker_label(label))
                with self.assertRaises(ValueError):
                    get_validated_alias_map({label: "ALICE"})
                with self.assertRaises(ValueError):
                    get_validated_alias_map({"ALICE": label})
        # Punctuation is a visible label, not an invisible name.
        self.assertEqual("-", get_normalized_speaker_label("-"))
        self.assertEqual("...", get_normalized_speaker_label("..."))
        # An invisible character inside a real name stays part of that name.
        self.assertEqual("A\ufe0fB", get_normalized_speaker_label("A\ufe0fB"))
        # The invisible-only roster label can no longer capture "-".
        for label in ("\ufe0f", "\u034f"):
            with self.subTest(roster=repr(label)):
                out = stabilize_speaker_identities(
                    [_entry("-")], established_speakers=[label])
                self.assertEqual(["-"], [row["speaker"] for row in out["entries"]])
                self.assertEqual([], out["changes"])

    def test_core_line_counts_and_known_labels_ignore_silent_only_speakers(self):
        import core
        for label in self.EMPTY_LABELS:
            with self.subTest(label=repr(label)):
                counts = core.get_script_line_counts([
                    {"speaker": label, "text": "Spoken line."},
                    {"speaker": "ALICE", "text": "Hello."},
                ])
                self.assertEqual({"ALICE": 1}, counts)
                self.assertEqual(["ALICE"], core.add_known_label(["ALICE", label], label))

    def test_speaker_review_and_benchmark_validation_reject_silent_only_speakers(self):
        import benchmark_validation
        import speaker_review
        for label in self.EMPTY_LABELS:
            with self.subTest(label=repr(label)):
                with self.assertRaises(ValueError):
                    speaker_review.validate_entries(
                        [{"type": "SPOKEN", "text": "Hello.", "speaker": label}],
                        labelled=True,
                    )
                with self.assertRaises(ValueError):
                    benchmark_validation.validate_persona_speakers([label])
        speaker_review.validate_entries(
            [{"type": "SPOKEN", "text": "Hello.", "speaker": "ALICE"}], labelled=True)
        benchmark_validation.validate_persona_speakers(["ALICE"])

    def test_review_script_validators_and_samples_reject_silent_only_speakers(self):
        import review_script
        batch = [{"speaker": "ALICE", "text": "Hello.", "instruct": "Calm."}]
        for label in self.EMPTY_LABELS:
            with self.subTest(label=repr(label)):
                _, report = review_script.get_review_label_binding(
                    batch, [{"n": 0, "speaker": label, "instruct": "Calm."}])
                self.assertFalse(report["passed"])
                self.assertIn("review_label_value",
                              [f["code"] for f in report["findings"]])
                field_report = review_script.get_review_field_report(
                    [{"speaker": label, "text": "Hello.", "instruct": "Calm."}])
                self.assertFalse(field_report["passed"])
                self.assertIn("invalid_field",
                              [f["code"] for f in field_report["findings"]])
                samples = review_script._collect_speaker_samples([
                    {"speaker": label, "text": "Hidden."},
                    {"speaker": "ALICE", "text": "Hello."},
                ])
                self.assertEqual(["ALICE"], list(samples.keys()))

    def test_extra_discovered_speaker_emptiness_sites_use_shared_rule(self):
        import attribution_accuracy
        import cast_list
        import dialogue_spans
        import find_nicknames
        import speaker_repair
        import speaker_traits
        import tts

        for label in self.EMPTY_LABELS:
            with self.subTest(label=repr(label)):
                with self.assertRaises(ValueError):
                    speaker_repair.apply_speaker_selections(
                        [{"speaker": "ALICE", "text": "Hello."}],
                        [{"entry_number": 1, "expected_speaker": "ALICE",
                          "new_speaker": label}],
                    )
                with self.assertRaises(ValueError):
                    attribution_accuracy.validate_gold_entry(
                        {"id": "g1", "entry_index": 0, "line": "Hello.",
                         "expected_speaker": label}, 0)
                with self.assertRaises(ValueError):
                    cast_list.parse_cast_list(json.dumps([{"name": label, "aliases": []}]))
                parsed = cast_list.parse_cast_list(
                    json.dumps([{"name": "ALICE", "aliases": [label, "ALLY"]}]))
                self.assertEqual(["ALLY"], parsed[0]["aliases"])
                speakers, samples, _ = find_nicknames.collect_context([
                    {"speaker": label, "text": "Hidden."},
                    {"speaker": "ALICE", "text": "Hello."},
                ])
                self.assertEqual(["ALICE"], speakers)
                self.assertEqual(["ALICE"], list(samples.keys()))
                aliases, _ = find_nicknames._parse_alias_response(
                    json.dumps({"aliases": {label: "ALICE", "ALICE": label}}),
                    ["ALICE"],
                )
                self.assertEqual({}, aliases)
                self.assertEqual("", speaker_traits.get_entry_speaker({"speaker": label}))
                self.assertEqual(
                    {},
                    speaker_traits.get_state_timeline([
                        {"speaker": label, "speaker_gender": "female", "speaker_age_group": "adult"},
                        {"speaker": label, "speaker_gender": "male", "speaker_age_group": "adult"},
                    ]),
                )
                self.assertEqual(
                    [],
                    dialogue_spans.speaker_labels(
                        f'{label} "One." {label} "Two." {label} "Three."',
                        minimum_repeats=1, speaker_names=[label]),
                )
                self.assertIsNone(tts.get_voice_alias({"alias_of": label}))
                from fastapi import HTTPException
                from routers import script as script_router
                with self.assertRaises(HTTPException):
                    script_router._ensure_failed_unit_shape({
                        "failed": {
                            "pass": "attribute",
                            "entries": [{"type": "SPOKEN", "text": "Hello."}],
                            "roster": [label],
                        }
                    })
        self.assertEqual("ALICE", tts.get_voice_alias({"alias_of": "ALICE"}))
        self.assertEqual("ALICE", speaker_traits.get_entry_speaker({"speaker": " ALICE "}))


class DotlessIIdentityTests(unittest.TestCase):
    """#2665: Turkish/Azerbaijani dotless `ı` folds like its upper case `I`.

    Synthetic names. `"Kılıç".upper()` is `KILIÇ`, and `cast_list` upper-cases
    every cast name, so before the fix the two spellings were two speakers.
    """

    def test_a_name_and_its_upper_case_share_both_keys(self):
        for name in ("Kılıç", "Işık", "Yıldız Aydın"):
            for variant in (name.upper(), name.swapcase()):
                with self.subTest(name=name, variant=variant):
                    self.assertEqual(_identity_key(name), _identity_key(variant))
                    self.assertEqual(_main_identity_key(name), _main_identity_key(variant))

    def test_the_upper_case_spelling_is_one_speaker_and_resolves(self):
        out = stabilize_speaker_identities(
            [{"speaker": "Kılıç", "text": "one"}, {"speaker": "KILIÇ", "text": "two"}],
            established_speakers=["Kılıç"])
        self.assertEqual(["Kılıç"], out["speakers"])
        self.assertEqual(["Kılıç", "Kılıç"], [e["speaker"] for e in out["entries"]])
        self.assertEqual("KILIÇ", resolve_speaker_label("Kılıç", ["KILIÇ"]))
        self.assertEqual("Kılıç", resolve_speaker_label("KILIÇ", ["Kılıç"]))

    def test_dotted_and_dotless_spellings_join_because_upper_case_already_did(self):
        # KILIÇ and Kiliç shared main's key before the fix, so Kılıç joining
        # KILIÇ joins Kiliç too; the documented consequence.
        self.assertEqual(_identity_key("Kiliç"), _identity_key("Kılıç"))
        self.assertEqual(_identity_key("KILIÇ"), _identity_key("Kiliç"))

    def test_different_names_with_i_letters_stay_apart(self):
        for first, second in (("Kılıç", "Kalıç"), ("Işık", "Işın"), ("Iris", "Irma"),
                              ("Ian", "Ivan"), ("Ivy", "Eve"), ("İlker", "Ilkay")):
            with self.subTest(first=first, second=second):
                self.assertNotEqual(_identity_key(first), _identity_key(second))
                self.assertIsNone(resolve_speaker_label(first, [second]))

    def test_english_and_latin_i_names_keep_their_keys(self):
        for name, key in (("Iris", "iris"), ("IRIS", "iris"), ("ian", "ian"),
                          ("İbrahim", "ibrahim"), ("Ibrahim", "ibrahim"), ("Isaac", "isaac")):
            with self.subTest(name=name):
                self.assertEqual(key, _identity_key(name))

    # Each atomic chillu and the older consonant, virama and ZWJ spelling.
    CHILLUS = (("\u0d54", "\u0d2e"), ("\u0d55", "\u0d2f"), ("\u0d56", "\u0d34"),
               ("\u0d7a", "\u0d23"), ("\u0d7b", "\u0d28"), ("\u0d7c", "\u0d30"),
               ("\u0d7d", "\u0d32"), ("\u0d7e", "\u0d33"), ("\u0d7f", "\u0d15"))

    def test_only_the_turkish_is_and_the_chillus_fold_differently_from_casefold(self):
        changed = [hex(code) for code in range(0x110000)
                   if get_case_folded(chr(code)) != chr(code).casefold()]
        self.assertEqual(["0x130", "0x131"] + [hex(ord(chillu)) for chillu, _ in self.CHILLUS],
                         sorted(changed, key=lambda value: int(value, 16)))

    def test_dotted_capital_i_folds_without_its_dot(self):
        # #2705: `İ`.casefold() and `İ`.lower() (the stored voice library key)
        # are `i` plus U+0307; the fold now drops that dot, as the key did.
        for spelling in ("İbrahim", "İBRAHİM", "IBRAHIM", "ibrahim", "İbrahim".lower(),
                         "I\u0307brahim", "ı\u0307brahim"):
            with self.subTest(spelling=spelling):
                self.assertEqual("ibrahim", get_case_folded(spelling))
                self.assertEqual("ibrahim", _identity_key(spelling))
        self.assertEqual("ii", get_case_folded("ii\u0307\u0307"))
        self.assertEqual(get_case_folded("ii\u0307\u0307"), get_case_folded(get_case_folded("ii\u0307\u0307")))
        # Only the dot on `i` goes: a dot above another letter stays.
        for first, second in (("İlker", "Ilkay"), ("İbrahim", "Ïbrahim"), ("İbrahim", "Abrahim"),
                              ("Z\u0307ofia", "Zofia"), ("Żofia", "Zofia")):
            with self.subTest(first=first, second=second):
                self.assertNotEqual(get_case_folded(first), get_case_folded(second))

    def test_an_atomic_chillu_is_the_same_letter_as_its_older_spelling(self):
        # #2705: Malayalam wrote a chillu as consonant, virama and ZWJ before
        # Unicode 5.1 gave it its own code point.
        for chillu, base in self.CHILLUS:
            older = base + "\u0d4d\u200d"
            with self.subTest(chillu=hex(ord(chillu))):
                self.assertEqual(get_case_folded("\u0d05\u0d35" + older),
                                 get_case_folded("\u0d05\u0d35" + chillu))
                self.assertEqual(_identity_key("\u0d30\u0d3e\u0d1c" + older),
                                 _identity_key("\u0d30\u0d3e\u0d1c" + chillu))
                self.assertEqual(_main_identity_key("\u0d30\u0d3e\u0d1c" + older),
                                 _main_identity_key("\u0d30\u0d3e\u0d1c" + chillu))
        self.assertEqual("\u0d30\u0d3e\u0d1c\u0d7b", resolve_speaker_label(
            "\u0d30\u0d3e\u0d1c\u0d28\u0d4d\u200d", ["\u0d30\u0d3e\u0d1c\u0d7b"]))

    def test_different_malayalam_endings_stay_apart(self):
        rajan = "\u0d30\u0d3e\u0d1c\u0d7b"
        for other in ("\u0d30\u0d3e\u0d1c", "\u0d30\u0d3e\u0d1c\u0d02",       # no ending, anusvara
                      "\u0d30\u0d3e\u0d1c\u0d7c", "\u0d30\u0d3e\u0d1c\u0d28",   # chillu rr, na
                      "\u0d30\u0d3e\u0d1c\u0d28\u0d41"):                       # na with u sign
            with self.subTest(other=other):
                self.assertNotEqual(_identity_key(rajan), _identity_key(other))
                self.assertNotEqual(get_case_folded(rajan), get_case_folded(other))
        # The identity key drops ZWJ, so on main the older chillu already shared
        # a key with the consonant plus a visible virama. The atomic chillu now
        # does too; the shared fold keeps the ZWJ and keeps them apart.
        virama = "\u0d30\u0d3e\u0d1c\u0d28\u0d4d"
        self.assertEqual(_identity_key(virama), _identity_key(rajan))
        self.assertNotEqual(get_case_folded(virama), get_case_folded(rajan))

    def test_an_upper_case_group_label_is_the_same_group(self):
        self.assertTrue(is_speaker_merge_allowed("KILIÇ AND AYŞE", "Kılıç and Ayşe"))
        self.assertTrue(is_speaker_merge_allowed("Kılıç and Ayşe", "KILIÇ AND AYŞE"))
        self.assertFalse(is_speaker_merge_allowed("KALIÇ AND AYŞE", "Kılıç and Ayşe"))

    def test_an_upper_case_first_name_extends_to_the_full_name(self):
        self.assertTrue(_is_extended_person_name("Kılıç", "KILIÇ Aydın"))
        self.assertFalse(_is_extended_person_name("Kalıç", "KILIÇ Aydın"))

    def test_a_split_upper_case_name_is_joined_when_the_prose_writes_it_with_dotless_i(self):
        # The repair only joins ASCII-lettered labels, which `KIRAN` (the upper
        # case of `Kıran`) is.
        out = stabilize_speaker_identities([
            {"speaker": "K IRAN", "text": "Kıran geldi."},
            {"speaker": "NARRATOR", "text": "Kıran sustu."}])
        self.assertEqual("KIRAN", out["entries"][0]["speaker"])
        out = stabilize_speaker_identities([
            {"speaker": "K ARAN", "text": "Kıran geldi."},
            {"speaker": "NARRATOR", "text": "Kıran sustu."}])
        self.assertEqual("K ARAN", out["entries"][0]["speaker"])

    def test_saved_voice_config_and_registry_with_dotless_i_pair_match_uppercase_control(self):
        # Saved data holding both spellings (for example from before #2665) must
        # keep every exact assignment and fail loudly on ambiguous third spellings
        # or conflicting alias targets, matching the existing Ayşe/AYŞE policy.
        import repair_voice_config
        import tts

        for lower_name, upper_name, ambiguous_spellings in (
            ("Ayşe", "AYŞE", ("ayşe", "AyŞe")),
            ("Kılıç", "KILIÇ", ("kılıç", "Kiliç", "KİLİÇ")),
        ):
            with self.subTest(pair=(lower_name, upper_name)):
                cfg = {
                    lower_name: {"type": "custom", "voice": "A"},
                    upper_name: {"type": "custom", "voice": "B"},
                }
                self.assertEqual(lower_name, tts.get_voice_config_key(lower_name, cfg))
                self.assertEqual(upper_name, tts.get_voice_config_key(upper_name, cfg))
                self.assertEqual(lower_name, tts.get_resolved_speaker(lower_name, cfg))
                self.assertEqual(upper_name, tts.get_resolved_speaker(upper_name, cfg))
                self.assertEqual("A", tts.get_custom_voice_request(cfg, lower_name, "").voice)
                self.assertEqual("B", tts.get_custom_voice_request(cfg, upper_name, "").voice)
                for third in ambiguous_spellings:
                    self.assertNotIn(third, cfg)
                    self.assertEqual(third, tts.get_voice_config_key(third, cfg))
                    self.assertEqual(third, tts.get_resolved_speaker(third, cfg))
                    self.assertIsNone(tts.get_custom_voice_request(cfg, third, ""))
                splits = repair_voice_config.find_splits(
                    cfg, {}, {lower_name: 5, upper_name: 3})
                self.assertEqual(1, len(splits))
                self.assertEqual({lower_name, upper_name}, set(splits[0]["keys"]))
                with self.assertRaisesRegex(ValueError, "conflicting normalized targets"):
                    get_validated_alias_graph({lower_name: "Ahmet", upper_name: "Mehmet"})
                entries = [
                    {"speaker": lower_name, "text": "Bir."},
                    {"speaker": upper_name, "text": "İki."},
                ]
                stabilized = stabilize_speaker_identities(
                    entries, established_speakers=[lower_name, upper_name])
                self.assertEqual([lower_name, lower_name],
                                 [row["speaker"] for row in stabilized["entries"]])


class RespellingAliasChainTests(unittest.TestCase):
    """#2717: a registry may chain two spellings that only the new fold joins.

    Main read `{"KILIÇ": "Kılıç", "Kılıç": "Hero"}` and its chillu twin as one
    chain to `Hero`. #2706 (`ı`) and #2705 (chillu) gave both spellings one
    main key, after which the main-key conflict rule refused the file.
    Synthetic names.
    """

    OLD, ATOMIC = "\u0d30\u0d3e\u0d1c\u0d28\u0d4d\u200d", "\u0d30\u0d3e\u0d1c\u0d7b"

    def chains(self):
        # (registry, the source whose edge leaves the name)
        return (({"KILIÇ": "Kılıç", "Kılıç": "Hero"}, "Kılıç"),
                ({"Kılıç": "KILIÇ", "KILIÇ": "Hero"}, "KILIÇ"),
                ({self.OLD: self.ATOMIC, self.ATOMIC: "Hero"}, self.ATOMIC),
                ({self.ATOMIC: self.OLD, self.OLD: "Hero"}, self.OLD))

    def test_terminal_respellings_keep_the_first_sources_target(self):
        from pass_quality import _resolve_alias_canonical
        from speaker_identity import get_alias_resolution_index
        edges = {"Kılıç": "kılıç", "Kiliç": "Kılıç"}
        for registry in (edges, dict(reversed(edges.items()))):
            index = get_alias_resolution_index(get_validated_alias_graph(registry))
            # A second hop can mask a wrong first choice for a folded query.
            self.assertEqual("Kılıç", registry[index.get_next_source("Kilic")])
            for spelling in ("Kiliç", "Kılıç", "KILIC"):
                self.assertEqual("Kılıç", _resolve_alias_canonical(spelling, registry, index))
            self.assertEqual({"Kiliç": "Kılıç"}, get_resolved_speaker_merge_map(registry))

    def test_respelling_cycle_keeps_its_single_exit(self):
        from pass_quality import _resolve_alias_canonical
        registry = {"KILIÇ": "Kılıç", "Kılıç": "KILIÇ", "kiliç": "Mara"}
        self.assertEqual(registry, get_validated_alias_graph(registry))
        self.assertEqual(dict.fromkeys(registry, "Mara"), get_resolved_speaker_merge_map(registry))
        for name in registry:
            self.assertEqual("Mara", _resolve_alias_canonical(name, registry))
        with self.assertRaisesRegex(ValueError, "conflicting normalized targets"):
            get_validated_alias_graph({**registry, "kılıç": "Bela"})

    def test_unrelated_sources_need_no_pre_fold_comparisons(self):
        from unittest.mock import patch
        import speaker_identity
        registry = {f"Alias{i}": f"Name{i}" for i in range(1000)}
        with patch.object(speaker_identity, "_get_pre_fold_key",
                          wraps=speaker_identity._get_pre_fold_key) as legacy:
            index = speaker_identity.get_alias_resolution_index(get_validated_alias_map(registry))
            self.assertEqual("Alias999", index.get_next_source("alias999"))
            legacy.assert_not_called()

    def test_a_respelling_chain_loads_and_every_spelling_reaches_its_target(self):
        from pass_quality import _resolve_alias_canonical
        from repair_voice_config import canonical
        from speaker_identity import get_alias_resolution_index, resolve_alias_source
        for registry, leaving in self.chains():
            with self.subTest(registry=ascii(registry)):
                self.assertEqual(registry, get_validated_alias_graph(registry))
                self.assertEqual(dict.fromkeys(registry, "Hero"),
                                 get_resolved_speaker_merge_map(registry))
                self.assertEqual([], get_alias_identity_review_rows(registry))
                index = get_alias_resolution_index(registry)
                for name in registry:
                    self.assertEqual(leaving, resolve_alias_source(name, registry))
                    self.assertEqual("Hero", _resolve_alias_canonical(name, registry, index))
                    self.assertEqual(canonical("Hero", registry), canonical(name, registry))

    def test_two_targets_across_a_respelling_still_refuse(self):
        for registry in ({"Kılıç": "Ahmet", "KILIÇ": "Mehmet"},
                         {self.ATOMIC: "Hero", self.OLD: "Mara"},
                         # `Kılıç` and `kılıç` were one key before the fold.
                         {"KILIÇ": "Kılıç", "Kılıç": "Hero", "kılıç": "Mara"},
                         {"kılıç": "KILIÇ", "Kiliç": "KILIÇ", "KILIÇ": "Hero"},
                         # Two main identities, though one folded one.
                         {"Kılıç": "JOSE", "KILIÇ": "JOSÉ"}):
            with self.subTest(registry=ascii(registry)):
                with self.assertRaisesRegex(ValueError, "conflicting normalized targets"):
                    get_validated_alias_graph(registry)

    def test_a_pair_plain_casefold_joined_is_not_a_respelling(self):
        # Main refused these: `casefold` alone already gave both one key.
        for registry in ({"JOSE": "ALICE", "jose": "JOSE"},
                         {"jose": "ALICE", "JOSE": "jose"},
                         {"İbrahim": "Ibrahim", "Ibrahim": "Hero"}):
            with self.subTest(registry=ascii(registry)):
                with self.assertRaisesRegex(ValueError, "conflicting normalized targets"):
                    get_validated_alias_graph(registry)

    def test_a_respelling_edge_that_ends_on_a_character_still_counts(self):
        # H1 (#2717 round 2): `KILIÇ -> Kılıç` names `Kılıç` as a character
        # when no edge leaves `Kılıç`. With `kiliç -> Mara` the one name then
        # points at two characters. Main and the tree before #2706 refused
        # these, so `Kılıç` lines must not quietly take Mara's voice.
        nfd = unicodedata.normalize("NFD", "Kılıç")
        for registry in ({"KILIÇ": "Kılıç", "kiliç": "Mara"},
                         {"kiliç": "Mara", "KILIÇ": "Kılıç"},
                         {"KILIÇ": "Kılıç", "Kiliç": "Hero"},
                         {"KILIÇ": nfd, "kiliç": "Mara"},
                         {"kiliç": "Mara", "KILIÇ": nfd},
                         # Three spellings: two of them reach Mara.
                         {"KILIÇ": "Kılıç", "kiliç": "Mara", "Kiliç": "Mara"},
                         {"Kiliç": "Mara", "kiliç": "Mara", "KILIÇ": "Kılıç"},
                         {"KILIÇ " + self.OLD: "Kılıç " + self.ATOMIC,
                          "kiliç " + self.OLD: "Mara"}):
            with self.subTest(registry=ascii(registry)):
                with self.assertRaisesRegex(ValueError, "conflicting normalized targets"):
                    get_validated_alias_graph(registry)
                with self.assertRaisesRegex(ValueError, "conflicting normalized targets"):
                    get_saveable_alias_graph(registry)

    def test_a_chain_target_matches_a_source_by_the_key_from_before_the_fold(self):
        # The target `Kılıç` is the source `Kılıç` in NFD or NFC form, or in
        # lower case. Before #2706 each was one name, so each is one chain.
        nfd = unicodedata.normalize("NFD", "Kılıç")
        for registry in ({"KILIÇ": nfd, "Kılıç": "Hero"},
                         {"KILIÇ": "Kılıç", nfd: "Hero"},
                         {"Kılıç": "Hero", "KILIÇ": nfd},
                         {"KILIÇ": "kılıç", "Kılıç": "Hero"},
                         # Three spellings, every one reaching Hero.
                         {"KILIÇ": "Kılıç", "kiliç": "Kılıç", "Kılıç": "Hero"}):
            with self.subTest(registry=ascii(registry)):
                self.assertEqual(registry, get_validated_alias_graph(registry))
                self.assertEqual(dict.fromkeys(registry, "Hero"),
                                 get_resolved_speaker_merge_map(registry))

    def test_a_respelling_whose_sibling_points_back_keeps_mains_target(self):
        # L1: main resolves every spelling to `Kılıç`. Round 1 sent them all to
        # `KILIÇ` and dropped the explicit `KILIÇ -> Kılıç` edge, so a batch
        # run relabelled `Kılıç` lines.
        from pass_quality import _resolve_alias_canonical
        from speaker_identity import get_alias_resolution_index
        for registry in ({"KILIÇ": "Kılıç", "kiliç": "KILIÇ"},
                         {"kiliç": "KILIÇ", "KILIÇ": "Kılıç"}):
            with self.subTest(registry=ascii(registry)):
                self.assertEqual(registry, get_validated_alias_graph(registry))
                self.assertEqual({"KILIÇ": "Kılıç", "kiliç": "Kılıç"},
                                 get_resolved_speaker_merge_map(registry))
                index = get_alias_resolution_index(registry)
                for name in ("KILIÇ", "Kılıç", "kiliç"):
                    self.assertEqual("Kılıç", _resolve_alias_canonical(name, registry, index))

    def test_a_registry_of_respelling_edges_only_resolves_each_spelling(self):
        # L2: the one-edge respelling registry, the most common kind. Its
        # source must stay in the alias index, or `KILIÇ` stops resolving.
        from pass_quality import _resolve_alias_canonical
        from repair_voice_config import canonical
        from speaker_identity import get_alias_resolution_index, resolve_alias_source
        for registry in ({"KILIÇ": "Kılıç"}, {self.OLD: self.ATOMIC}, {self.ATOMIC: self.OLD}):
            source, target = next(iter(registry.items()))
            with self.subTest(registry=ascii(registry)):
                self.assertEqual(registry, get_validated_alias_graph(registry))
                self.assertEqual(registry, get_resolved_speaker_merge_map(registry))
                index = get_alias_resolution_index(registry)
                for name in (source, target):
                    self.assertEqual(source, resolve_alias_source(name, registry))
                    self.assertEqual(target, _resolve_alias_canonical(name, registry, index))
                # `canonical` keeps a case-only fix on its source; that is older
                # than #2706. Both spellings still give one answer.
                self.assertEqual(canonical(source, registry), canonical(target, registry))

    def test_the_first_source_by_name_answers_for_a_shared_main_key(self):
        # N1: two sources main already read as one name, with two spellings
        # of one target. The index answers with the first source by name, as
        # main did, whatever order the file lists them in.
        from pass_quality import _resolve_alias_canonical
        from speaker_identity import get_alias_resolution_index, resolve_alias_source
        for registry in ({"jose": "Mara", "JOSE": "MARA"},
                         {"JOSE": "MARA", "jose": "Mara"}):
            with self.subTest(registry=registry):
                self.assertEqual(registry, get_validated_alias_graph(registry))
                index = get_alias_resolution_index(registry)
                for name in ("jose", "JOSE", "Jose"):
                    self.assertEqual("JOSE", resolve_alias_source(name, registry))
                    self.assertEqual("MARA", _resolve_alias_canonical(name, registry, index))


if __name__ == "__main__":
    unittest.main()
