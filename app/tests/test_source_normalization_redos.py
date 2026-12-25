"""Regression tests for linear-time regex matching in source_normalization (#4163)."""
import random
import re
import time
import unittest

import source_normalization as sn


# Reference patterns from before #4163, used only on small bounded inputs to
# verify exact behavioral parity across valid and edge cases.
_REF_ILLUSTRATION_CAPTION_RE = re.compile(
    r"Illustration from Volume\s+\d+\s*,\s*coloring by\s+[^\n]{1,100}?\s*"
    r"\(source\)\s*",
    re.IGNORECASE,
)
_REF_CYRILLIC_WORD_RE = re.compile(r"\w*[Ѐ-ӿ]\w*", re.UNICODE)
_REF_FRONT_MATTER_ANCHOR = re.compile(
    r"Original (?:Web Novel|Light Novel) Chapter\s*[―—-]\s*(?:In)?[Cc]omplete\.\s*\n+"
    r"Original Translation by [^\n]+\.\s*\n+"
)


def _reference_normalize_known(text):
    changes = []
    repair_start = 0

    def replace(match):
        before = match.group(0)
        after = sn.KNOWN_SOURCE_CORRUPTIONS[before.casefold()]
        if before[:1].isupper():
            after = after.capitalize()
        offset = repair_start + match.start()
        changes.append({"offset": offset, "before": before, "after": after})
        return after

    first = sn._KNOWN_RE.search(text) if type(text) is str else None
    needs_repair = type(text) is not str or first
    if needs_repair and sn.is_predominantly_latin_source(text):
        repair_start = first.start() if first is not None else 0
        normalized = (
            text[:repair_start] + sn._KNOWN_RE.sub(replace, text[repair_start:])
            if repair_start
            else sn._KNOWN_RE.sub(replace, text)
        )
    else:
        normalized = text

    caption_changes = []

    def remove_caption(match):
        caption_changes.append({
            "offset": match.start(),
            "before": match.group(0),
            "after": "",
            "rule": "illustration_caption",
        })
        return ""

    cleaned = _REF_ILLUSTRATION_CAPTION_RE.sub(remove_caption, normalized)
    return cleaned, (
        sn.get_located_source_changes(text, changes)
        + sn.get_located_source_changes(normalized, caption_changes)
    )


def _reference_normalize_homoglyphs(text):
    if type(text) is str and not sn._CYRILLIC_CHAR_RE.search(text):
        return text, []
    if not sn.is_predominantly_latin_source(text):
        return text, []

    changes = []

    def replace(match):
        word = match.group(0)
        if any(char not in sn._HOMOGLYPH_MAP
               for char in sn._CYRILLIC_CHAR_RE.findall(word)):
            return word
        after = "".join(sn._HOMOGLYPH_MAP.get(char, char) for char in word)
        changes.append({
            "offset": match.start(),
            "before": word,
            "after": after,
            "rule": "homoglyph",
        })
        return after

    normalized = _REF_CYRILLIC_WORD_RE.sub(replace, text)
    return normalized, sn.get_located_source_changes(text, changes)


def _reference_strip_front_matter(text):
    if not text.lstrip("\ufeff \t\r\n").startswith("Manifesto."):
        return text, None
    match = _REF_FRONT_MATTER_ANCHOR.search(text)
    if not match:
        return text, None
    return text[match.end():], {
        "removed_chars": match.end(),
        "removed_lines": text.count("\n", 0, match.end()),
    }


class _CountedStr(str):
    """Subclass of str to verify subclass behavior stays identical."""


class SourceNormalizationLinearTimeTests(unittest.TestCase):
    """Adversarial inputs must stay linear instead of backtracking quadratically."""

    def test_illustration_caption_issue_4163_repro_and_40k_adversarial_are_fast(self):
        # Check the exact issue #4163 size first so a quadratic regression fails
        # fast (~2 s CPU) instead of stalling on the 40,000-char payloads.
        repro = "Illustration from Volume 1, coloring by " + " " * 4000 + "x"
        started = time.process_time()
        cleaned, changes = sn.normalize_known_source_corruptions(repro)
        elapsed = time.process_time() - started
        self.assertEqual(repro, cleaned)
        self.assertEqual([], changes)
        self.assertLess(
            elapsed, 0.5,
            f"normalize_known_source_corruptions took {elapsed:.3f}s CPU on 4,000 spaces",
        )

        cases = [
            "Illustration from Volume 1, coloring by " + " " * 40000 + "x",
            "Illustration from Volume 1, coloring by " + "a" * 50 + " " * 40000 + "x",
            "Illustration from Volume 1, coloring by" + "\n" * 40000 + "x",
            "Illustration from Volume 1, coloring by" + " \n" * 20000 + "x",
            ("Illustration from Volume 1, coloring by " + " " * 100) * 300 + "x",
        ]
        for payload in cases:
            started = time.process_time()
            cleaned, changes = sn.normalize_known_source_corruptions(payload)
            elapsed = time.process_time() - started
            self.assertEqual(payload, cleaned)
            self.assertEqual([], changes)
            self.assertLess(
                elapsed, 0.5,
                f"normalize_known_source_corruptions took {elapsed:.3f}s CPU on {len(payload)} chars",
            )

            started = time.process_time()
            self.assertIsNone(sn._ILLUSTRATION_CAPTION_RE.fullmatch(payload))
            self.assertLess(time.process_time() - started, 0.5)

    def test_illustration_caption_40k_matching_variants_are_fast(self):
        cases = [
            "Illustration from Volume 1, coloring by" + "\t" * 40000 + "(source)",
            "Illustration from Volume 1, coloring by a" + " " * 40000 + "(source)",
            "Illustration from Volume 1, coloring by" + "\n" * 20000 + " " * 20000 + "(source)",
        ]
        for payload in cases:
            with self.subTest(length=len(payload)):
                started = time.process_time()
                cleaned, changes = sn.normalize_known_source_corruptions(payload)
                elapsed = time.process_time() - started
                self.assertEqual("", cleaned)
                self.assertEqual(1, len(changes))
                self.assertEqual("illustration_caption", changes[0]["rule"])
                self.assertLess(
                    elapsed, 0.5,
                    f"matching caption took {elapsed:.3f}s CPU on {len(payload)} chars",
                )

    def test_cyrillic_word_issue_4163_repro_and_40k_adversarial_are_fast(self):
        cases = [
            ("\u0430 " + "a" * 20000 + "!", "a " + "a" * 20000 + "!", 1),
            ("\u0430 " + "a" * 40000 + "!", "a " + "a" * 40000 + "!", 1),
            ("a" * 40000 + "\u0430", "a" * 40001, 1),
            ("a" * 20000 + "\u0430" + "a" * 20000, "a" * 40001, 1),
            (("a" * 100 + " ") * 400 + "\u0430", ("a" * 100 + " ") * 400 + "a", 1),
        ]
        for payload, expected, expected_changes in cases:
            started = time.process_time()
            cleaned, changes = sn.normalize_homoglyph_words(payload)
            elapsed = time.process_time() - started
            self.assertEqual(expected, cleaned)
            self.assertEqual(expected_changes, len(changes))
            self.assertLess(
                elapsed, 0.5,
                f"normalize_homoglyph_words took {elapsed:.3f}s CPU on {len(payload)} chars",
            )

    def test_front_matter_anchor_40k_adversarial_is_fast(self):
        cases = [
            "Manifesto.\nOriginal Web Novel Chapter - Complete." + "\n" * 40000 + "x",
            "Manifesto.\nOriginal Web Novel Chapter - Complete." + " \n" * 20000 + "x",
            "Manifesto.\nOriginal Web Novel Chapter - Complete.\n"
            + "Original Translation by " + ". " * 20000 + "x",
            "Manifesto.\nOriginal Web Novel Chapter - Complete." + " " * 40000 + "\n",
            "Manifesto.\nOriginal Web Novel Chapter - Complete.\n"
            + "Original Translation by a." + " " * 40000 + "x",
        ]
        for payload in cases:
            started = time.process_time()
            cleaned, meta = sn.strip_known_front_matter(payload)
            elapsed = time.process_time() - started
            self.assertEqual(payload, cleaned)
            self.assertIsNone(meta)
            self.assertLess(
                elapsed, 0.5,
                f"strip_known_front_matter took {elapsed:.3f}s CPU on {len(payload)} chars",
            )

        tail_payload = (
            "Original Web Novel Chapter - Complete.\n"
            "Original Translation by Someone." + "\n" * 40000 + "x"
        )
        started = time.process_time()
        self.assertIsNone(sn._FRONT_MATTER_ANCHOR.fullmatch(tail_payload))
        elapsed = time.process_time() - started
        self.assertLess(
            elapsed, 0.5,
            f"_FRONT_MATTER_ANCHOR.fullmatch took {elapsed:.3f}s CPU on {len(tail_payload)} chars",
        )

    def test_scaling_from_2k_to_40k_stays_subquadratic(self):
        # On the buggy quadratic regexes, a 20x length increase grows CPU time
        # by ~400x (2k -> 40k took > 200 s). Check the issue repro size first
        # so any quadratic regression fails fast before running 40k.
        for label, probe_n, builder, runner in (
            (
                "caption",
                4000,
                lambda n: "Illustration from Volume 1, coloring by " + " " * n + "x",
                sn.normalize_known_source_corruptions,
            ),
            (
                "cyrillic",
                20000,
                lambda n: "\u0430 " + "a" * n + "!",
                sn.normalize_homoglyph_words,
            ),
            (
                "front_matter",
                40000,
                lambda n: "Manifesto.\nOriginal Web Novel Chapter - Complete." + "\n" * n + "x",
                sn.strip_known_front_matter,
            ),
        ):
            mid = builder(probe_n)
            t0 = time.process_time()
            runner(mid)
            mid_s = time.process_time() - t0
            self.assertLess(
                mid_s, 0.5,
                f"{label} {probe_n} took {mid_s:.4f}s CPU",
            )
            large = builder(40000)
            t0 = time.process_time()
            runner(large)
            large_s = time.process_time() - t0
            self.assertLess(
                large_s, 0.5,
                f"{label} 40000 took {large_s:.4f}s CPU ({probe_n} took {mid_s:.4f}s CPU)",
            )


class IllustrationCaptionParityTests(unittest.TestCase):
    """Exact behavioral parity for _ILLUSTRATION_CAPTION_RE across all edge cases."""

    def test_valid_and_edge_illustration_captions_match_reference(self):
        padding = "The narrator continued quietly along the stone path. " * 20
        cases = [
            "",
            "   \n\t  ",
            "Illustration from Volume 1, coloring by Artist (source)",
            "ILLUSTRATION FROM VOLUME 12 , COLORING BY Artist-Name (SOURCE)   ",
            "Before. Illustration from Volume 1, coloring by O'Connor-Smith (source) After.",
            "Before.\nIllustration from Volume 3, coloring by\nArtist (source)\n\nAfter.",
            "Before.\nIllustration from Volume 3, coloring by Artist\n(source)\nAfter.",
            "Before.\nIllustration from Volume 3, coloring by\nArtist\n(source)\nAfter.",
            "Illustration from Volume 1, coloring by (source)",
            "Illustration from Volume 1, coloring by  (source)",
            "Illustration from Volume 1, coloring by   (source)",
            "Illustration from Volume 1, coloring by  (source) (source)",
            "Illustration from Volume 1, coloring by (source) (source)",
            "Illustration from Volume 1, coloring by   (source) " + "x" * 120 + " (source)",
            "Illustration from Volume 1, coloring by \n(source)",
            "Illustration from Volume 1, coloring by  \n(source)",
            "Illustration from Volume 1, coloring by \n (source)",
            "Illustration from Volume 1, coloring by \n\n(source)",
            "Illustration from Volume 1, coloring by \n\n (source)",
            "Illustration from Volume 1, coloring by \r\n(source)",
            "Illustration from Volume 1, coloring by\r\n(source)",
            "Illustration from Volume 1, coloring by\t(source)",
            "Illustration from Volume 1, coloring by\t\t(source)",
            "Illustration from Volume 1, coloring by\u00a0\u00a0(source)",
            "Illustration from Volume 1, coloring by\u2028\u2028(source)",
            "Illustration from Volume 1, coloring byArtist (source)",
            "Illustration from Volume 1, coloring by a b (source) c (source)",
            "Illustration from Volume 1, coloring by a\rb (source)",
            "Illustration from Volume 1, coloring by a(source) (source)",
            "Illustration from Volume 1, coloring by ab(source)",
            "Illustration from Volume 1, coloring by " + "a" * 99 + " (source)",
            "Illustration from Volume 1, coloring by " + "a" * 100 + " (source)",
            "Illustration from Volume 1, coloring by " + "a" * 101 + " (source)",
            "Illustration from Volume 1, coloring by a" + " " * 98 + "b (source)",
            "Illustration from Volume 1, coloring by a" + " " * 99 + "b (source)",
            "Illustration from Volume 1, coloring by A\nB (source)",
            "Illustration from Volume 1, coloring by  (source)\n(source)",
            "Illustration from Volume 1, coloring by  (source)  \n  (source)",
            "Illustration from Volume 1, coloring by " + " " * 150 + "(source)",
            "Illustration from Volume 1, coloring by " + " " * 150 + "A" + " " * 150 + "(source)",
            "Illustration from Volume 1, coloring by Illustration from Volume 2, coloring by Artist (source)",
            "Illustration from Volume 1, coloring by " + "x" * 101 + " Illustration from Volume 2, coloring by Artist (source)",
            padding + "саге. Illustration from Volume 4, coloring by Artist (source) пар.",
            _CountedStr("Illustration from Volume 1, coloring by Artist (source) Tail."),
        ]
        for text in cases:
            with self.subTest(text=repr(text[:80])):
                self.assertEqual(
                    [(m.span(), m.group(0)) for m in _REF_ILLUSTRATION_CAPTION_RE.finditer(text)],
                    [(m.span(), m.group(0)) for m in sn._ILLUSTRATION_CAPTION_RE.finditer(text)],
                )
                ref_full = _REF_ILLUSTRATION_CAPTION_RE.fullmatch(text)
                new_full = sn._ILLUSTRATION_CAPTION_RE.fullmatch(text)
                self.assertEqual(
                    ref_full.span() if ref_full else None,
                    new_full.span() if new_full else None,
                )
                ref_out, ref_changes = _reference_normalize_known(text)
                new_out, new_changes = sn.normalize_known_source_corruptions(text)
                self.assertEqual(ref_out, new_out)
                self.assertEqual(type(ref_out), type(new_out))
                self.assertEqual(ref_changes, new_changes)

    def test_recorded_illustration_caption_validation_and_mapping(self):
        caption = "Illustration from Volume 7, coloring by Artist-One (source)"
        cleaned, changes = sn.normalize_known_source_corruptions(f"Start. {caption} End.")
        self.assertEqual("Start. End.", cleaned)
        self.assertEqual(1, len(changes))
        valid = sn.get_valid_recorded_normalizations(changes)
        self.assertEqual(1, len(valid))
        mapped, used = sn.map_recorded_source_normalizations(f"Start. {caption} End.", changes)
        self.assertEqual("Start. End.", mapped)
        self.assertEqual((0,), used)

        # Over-length artist (>100 chars) and single-space empty artist stay rejected.
        for forged_before in (
            "Illustration from Volume 1, coloring by " + "a" * 101 + " (source)",
            "Illustration from Volume 1, coloring by (source)",
        ):
            forged = [{"offset": 0, "before": forged_before, "after": "", "rule": "illustration_caption"}]
            self.assertEqual([], sn.get_valid_recorded_normalizations(forged))

    def test_seeded_random_differential_caption_parity(self):
        rng = random.Random(4163)
        prefixes = (
            "Illustration from Volume ",
            "ILLUSTRATION FROM VOLUME ",
            "Illustration from Volume  ",
        )
        nums = ("1", "12", "42")
        commas = (", ", " , ", ",", ",\t")
        colorings = ("coloring by", "COLORING BY")
        ws_atoms = (" ", "  ", "\t", "\r", "\n", "\u00a0", "\u2028")
        body_atoms = (
            "", "A", "Artist", "O'Brien", "a-b", "a\rb", "a\nb",
            "a" * 50, "a" * 98, "a" * 99, "a" * 100, "a" * 101,
            "a" + " " * 98 + "b", "a" + " " * 99 + "b", " " * 15,
        )
        tails = ("(source)", "(SOURCE)", "(source) (source)", "(source) c (source)", "(source)\n(source)", "x")
        matched_count = 0
        for _ in range(400):
            lead_ws = "".join(rng.choices(ws_atoms, k=rng.randint(0, 4)))
            mid_ws = "".join(rng.choices(ws_atoms, k=rng.randint(0, 3)))
            end_ws = "".join(rng.choices(ws_atoms, k=rng.randint(0, 2)))
            sample = (
                rng.choice(("", "Before. ", "Intro\n"))
                + rng.choice(prefixes)
                + rng.choice(nums)
                + rng.choice(commas)
                + rng.choice(colorings)
                + lead_ws
                + rng.choice(body_atoms)
                + mid_ws
                + rng.choice(tails)
                + end_ws
                + rng.choice(("", " After.", "\nNext."))
            )
            ref_matches = [(m.span(), m.group(0)) for m in _REF_ILLUSTRATION_CAPTION_RE.finditer(sample)]
            new_matches = [(m.span(), m.group(0)) for m in sn._ILLUSTRATION_CAPTION_RE.finditer(sample)]
            if ref_matches:
                matched_count += 1
            self.assertEqual(ref_matches, new_matches, repr(sample))
            self.assertEqual(
                _REF_ILLUSTRATION_CAPTION_RE.fullmatch(sample) is not None,
                sn._ILLUSTRATION_CAPTION_RE.fullmatch(sample) is not None,
                repr(sample),
            )
        self.assertGreater(matched_count, 50)


class CyrillicWordParityTests(unittest.TestCase):
    """Exact behavioral parity for _CYRILLIC_WORD_RE and normalize_homoglyph_words."""

    def test_valid_and_edge_homoglyph_inputs_match_reference(self):
        latin_pad = "The quiet librarian walked carefully down the hallway. " * 25
        cases = [
            "",
            "   \t\n  ",
            "Pure ASCII text with don't, well-known, and punctuation!?",
            "Привет мир и горячий пар.",  # pure Cyrillic: untouched by Latin guard
            latin_pad + "c\u0430re's well-kn\u043ewn!",
            latin_pad + "don't-st\u043ep, re-\u0435nter, (Sub\u0430ru)!",
            latin_pad + "\u0430bc def\u0435 gh\u043eij \u0441\u0430\u0433\u0435",
            latin_pad + "mixed_\u0430_123 \u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0423\u0425",
            latin_pad + "Sub\u0436ru unmappable\u044fword",  # unmappable Cyrillic letter leaves whole word untouched
            # Non-\w Cyrillic code points U+0482..U+0489 adjacent to \w and Cyrillic chars
            latin_pad + "c\u0430\u0483re",
            latin_pad + "\u0430\u0483b",
            latin_pad + "\u0430\u0483\u0483b",
            latin_pad + "abc\u0483\u0430def",
            latin_pad + "a\u0430\u0482b\u0435",
            latin_pad + "word\u0489\u0430",
            latin_pad + "caf\u00e9 \u0441af\u00e9",
            _CountedStr(latin_pad + "Sub\u0430ru"),
            _CountedStr("Plain ASCII subclass text"),
        ]
        for text in cases:
            with self.subTest(text=repr(text[-50:])):
                self.assertEqual(
                    [(m.span(), m.group(0)) for m in _REF_CYRILLIC_WORD_RE.finditer(text)],
                    [(m.span(), m.group(0)) for m in sn._CYRILLIC_WORD_RE.finditer(text)],
                )
                ref_out, ref_changes = _reference_normalize_homoglyphs(text)
                new_out, new_changes = sn.normalize_homoglyph_words(text)
                self.assertEqual(ref_out, new_out)
                self.assertEqual(type(ref_out), type(new_out))
                self.assertEqual(ref_changes, new_changes)

    def test_is_predominantly_latin_ascii_fast_path_matches_unicodedata(self):
        import unicodedata

        def ref_is_predominantly_latin(text):
            letters = 0
            non_latin = 0
            for char in text:
                if char.isalpha():
                    letters += 1
                    if not unicodedata.name(char, "").startswith("LATIN "):
                        non_latin += 1
            return bool(letters and non_latin / letters < sn.MAX_HOMOGLYPH_CYRILLIC_RATIO)

        all_ascii = "".join(chr(cp) for cp in range(128))
        for sample in (
            "",
            "12345 !@#$%",
            all_ascii,
            all_ascii * 10 + "\u0430",
            all_ascii + "\u0430\u0435",
            "Émilie François " * 30 + "\u0430",
            "Привет мир",
            "Ελληνικά",
            "中文測試",
        ):
            with self.subTest(sample=repr(sample[:30])):
                self.assertEqual(
                    ref_is_predominantly_latin(sample),
                    sn.is_predominantly_latin_source(sample),
                )

    def test_all_cyrillic_block_code_points_match_reference(self):
        # Verify every code point in U+0400..U+04FF both standalone and framed
        # by Latin word characters, hyphens, apostrophes, and Cyrillic letters.
        for cp in range(0x0400, 0x0500):
            ch = chr(cp)
            sample = f"a{ch}b {ch}b a{ch} \u0430{ch}b a{ch}\u0430 '{ch}-{ch}!"
            self.assertEqual(
                [(m.span(), m.group(0)) for m in _REF_CYRILLIC_WORD_RE.finditer(sample)],
                [(m.span(), m.group(0)) for m in sn._CYRILLIC_WORD_RE.finditer(sample)],
                f"U+{cp:04X}",
            )

    def test_seeded_random_differential_cyrillic_parity(self):
        rng = random.Random(4163)
        alphabet = (
            "abcABC012_'-!. \t\n"
            "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0455\u0458\u0433\u043f"
            "\u0436\u0431\u0434\u044f\u0400\u04ff"
            "\u0482\u0483\u0484\u0488\u0489"
            "\u00e9\u0301"
        )
        for _ in range(500):
            sample = "".join(rng.choices(alphabet, k=rng.randint(0, 60)))
            self.assertEqual(
                [(m.span(), m.group(0)) for m in _REF_CYRILLIC_WORD_RE.finditer(sample)],
                [(m.span(), m.group(0)) for m in sn._CYRILLIC_WORD_RE.finditer(sample)],
                repr(sample),
            )
            self.assertEqual(
                _REF_CYRILLIC_WORD_RE.fullmatch(sample) is not None,
                sn._CYRILLIC_WORD_RE.fullmatch(sample) is not None,
                repr(sample),
            )


class FrontMatterAnchorParityTests(unittest.TestCase):
    """Exact behavioral parity for sibling regex _FRONT_MATTER_ANCHOR."""

    def test_valid_and_edge_front_matter_match_reference(self):
        cases = [
            "",
            "Manifesto.\nNo anchor here.",
            (
                "\ufeffManifesto.\n\nNotes.\n"
                "Original Web Novel Chapter ― Complete.\n\n"
                "Original Translation by Someone.\n\n"
                "Story begins."
            ),
            (
                "Manifesto.\n"
                "Original Light Novel Chapter - Incomplete.  \n \t \n"
                "Original Translation by Translator. \r\n \n"
                "Next line."
            ),
            (
                "Manifesto.\n"
                "Original Light Novel Chapter - Incomplete.\t\n"
                "Original Translation by Translator.\u00a0\n"
                "Next line."
            ),
            (
                "Manifesto.\r\n"
                "Original Web Novel Chapter - Complete.\r\n"
                "Original Translation by Translator.\r\n"
                "Next line."
            ),
            (
                "Manifesto.\n"
                "Original Web Novel Chapter - Complete.\n"
                "Original Translation by .\n"
                "Next line."
            ),
            (
                "Manifesto.\n"
                "Original Light Novel Chapter - incomplete.  \n \t \n"
                "Original Translation by Translator. \r\n \n"
                "Next line."
            ),
            (
                "Manifesto.\n"
                "Original Web Novel Chapter - Complete."
                "Original Translation by Someone.\n"
                "Story."
            ),
            (
                "Manifesto.\n"
                "Original Web Novel Chapter — Complete.   \n"
                "Original Translation by Someone.   "
            ),
        ]
        for text in cases:
            with self.subTest(text=repr(text[:60])):
                self.assertEqual(
                    [(m.span(), m.group(0)) for m in _REF_FRONT_MATTER_ANCHOR.finditer(text)],
                    [(m.span(), m.group(0)) for m in sn._FRONT_MATTER_ANCHOR.finditer(text)],
                )
                self.assertEqual(
                    _reference_strip_front_matter(text),
                    sn.strip_known_front_matter(text),
                )
        matched_case = (
            "Manifesto.\n"
            "Original Light Novel Chapter - Incomplete.  \n \t \n"
            "Original Translation by Translator. \r\n \n"
            "Next line."
        )
        self.assertEqual(
            ("Next line.", {"removed_chars": len(matched_case) - len("Next line."), "removed_lines": 5}),
            sn.strip_known_front_matter(matched_case),
        )
        crlf_case = (
            "Manifesto.\r\n"
            "Original Web Novel Chapter - Complete.\r\n"
            "Original Translation by Translator.\r\n"
            "Next line."
        )
        self.assertEqual(
            ("Next line.", {"removed_chars": len(crlf_case) - len("Next line."), "removed_lines": 3}),
            sn.strip_known_front_matter(crlf_case),
        )


if __name__ == "__main__":
    unittest.main()
