"""Hypothesis rules for speech policy (R01-R07) and text/take identity (T1-T3).

All inputs are synthetic and built from ``tests.property_rules_pools``. Expected
classes, words, and key distinctions come from how the test constructs each
input rather than from the modules under test. Bounded and deterministic in CI
via ``tests.hypothesis_profile``.
"""
import hashlib
import os
import re
import sys
import tempfile
import unicodedata
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import dialogue_spans as ds
import pass_quality as pq
import project
import speech_policy as sp
import speech_text as stext
import synthesis_windows as sw
import take_publication as tp
from synthesis_recovery_identity import get_recovery_digest
from tests import hypothesis_profile
from tests.property_rules_pools import (
    every_kind,
    known_bug,
    FIRST_NAMES,
    FULL_NAMES,
    REPORTING_VERBS,
    TEST_CHAR_CLASS_TABLE,
    TEST_DASH_SIGNS,
    TEST_ELONGATION_CHARS,
    TEST_KANA_CHARS,
    TEST_MUSIC_CHARS,
    TEST_NON_KANA_CHARS,
    TEST_PRESERVED_SIGNS,
    TEST_SCENE_BREAK_ORNAMENTS,
    WORDS,
)

WORD_ST = st.sampled_from(WORDS)
LONG_WORD_ST = st.sampled_from([w for w in WORDS if len(w) >= 4])
NAME_ST = st.sampled_from(FIRST_NAMES)
FULL_NAME_ST = st.sampled_from(FULL_NAMES)
VERB_ST = st.sampled_from(REPORTING_VERBS)
MUSIC_ST = st.sampled_from(TEST_MUSIC_CHARS)
ELONG_ST = st.sampled_from(TEST_ELONGATION_CHARS)
DASH_SIGN_ST = st.sampled_from(TEST_DASH_SIGNS)
ORNAMENT_ST = st.sampled_from(TEST_SCENE_BREAK_ORNAMENTS)
PRESERVED_SIGN_ST = st.sampled_from(TEST_PRESERVED_SIGNS)
SAFE_EMOJI_ST = st.sampled_from(["✨", "🌸", "🔥", "🌙", "💎", "🍂", "🌊"])
BMP_BUG_EMOJI_ST = st.sampled_from(["⭐", "❤"])
KANA_TAGGED_ST = st.one_of(
    st.sampled_from([(c, True) for c in TEST_KANA_CHARS]),
    st.sampled_from([(c, False) for c in TEST_NON_KANA_CHARS]),
)
KANA_ONLY_ST = st.sampled_from(TEST_KANA_CHARS)
NON_KANA_ONLY_ST = st.sampled_from(TEST_NON_KANA_CHARS)

_WORD_TOKEN_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)


def _extract_words(text: str) -> list[str]:
    return _WORD_TOKEN_RE.findall(text)


DELIVERY_CUE_KINDS = (
    "plain", "bracketed_music", "repeated_music",
    "nested_music", "lone_music", "elongation", "music_and_elongation",
)


@st.composite
def delivery_cue_cases(draw, kind):
    min_w = 2 if kind == "nested_music" else 1
    words = draw(st.lists(WORD_ST, min_size=min_w, max_size=5))
    body = " ".join(words)
    if kind == "plain":
        return kind, body, words
    if kind == "bracketed_music":
        m1, m2 = draw(MUSIC_ST), draw(MUSIC_ST)
        pad = draw(st.sampled_from(["", " "]))
        return kind, f"{m1}{pad}{body}{pad}{m2}", words
    if kind == "repeated_music":
        m1 = draw(MUSIC_ST) * draw(st.integers(2, 3))
        m2 = draw(MUSIC_ST) * draw(st.integers(2, 3))
        return kind, f"{m1} {body} {m2}", words
    if kind == "nested_music":
        m1, m2, m3 = draw(MUSIC_ST), draw(MUSIC_ST), draw(MUSIC_ST)
        mid = len(words) // 2
        inner = " ".join(words[:mid]) + f" {m3} " + " ".join(words[mid:])
        return kind, f"{m1} {inner} {m2}", words
    if kind == "lone_music":
        m = draw(MUSIC_ST)
        if len(words) >= 2:
            mid = len(words) // 2
            text = " ".join(words[:mid]) + f" {m} " + " ".join(words[mid:])
        else:
            pos = draw(st.sampled_from(["start", "end"]))
            text = f"{m} {body}" if pos == "start" else f"{body} {m}"
        return kind, text, words
    if kind == "elongation":
        e = draw(ELONG_ST) * draw(st.integers(1, 2))
        idx = draw(st.integers(0, len(words) - 1))
        mutated = list(words)
        mutated[idx] = mutated[idx] + e
        return kind, " ".join(mutated), words
    m1, m2, e = draw(MUSIC_ST), draw(MUSIC_ST), draw(ELONG_ST)
    return kind, f"{m1} {body}{e} {m2}", words


BRACKET_KINDS = (
    "plain", "single_span", "multi_span", "unclosed", "emoticon", "short_bracket", "adjacent",
)


@st.composite
def bracket_cases(draw, kind):
    if kind == "plain":
        words = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=6))
        return kind, " ".join(words), words, []
    if kind == "single_span":
        pre = draw(st.lists(LONG_WORD_ST, min_size=0, max_size=3))
        inner = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=18))
        post = draw(st.lists(LONG_WORD_ST, min_size=0, max_size=3))
        inner_str = " ".join(inner)
        text = " ".join(pre) + (" " if pre else "") + f"<{inner_str}>" + (" " if post else "") + " ".join(post)
        return kind, text, pre + inner + post, [inner_str]
    if kind == "multi_span":
        a = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=2))
        b = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=2))
        c = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=2))
        d = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=2))
        bs, ds_ = " ".join(b), " ".join(d)
        text = f"{' '.join(a)} <{bs}> {' '.join(c)} <{ds_}>"
        return kind, text, a + b + c + d, [bs, ds_]
    if kind == "unclosed":
        pre = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=3))
        post = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=3))
        mark = draw(st.sampled_from(["<", ">"]))
        text = f"{' '.join(pre)} {mark} {' '.join(post)}"
        return kind, text, pre + post, []
    if kind == "emoticon":
        pre = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=2))
        post = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=2))
        emo = draw(st.sampled_from(["<3", "><", "<_>"]))
        text = f"{' '.join(pre)} {emo} {' '.join(post)}"
        return kind, text, pre + post, []
    if kind == "short_bracket":
        pre = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=2))
        post = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=2))
        short = draw(st.sampled_from(["a", "ab", "run"]))
        text = f"{' '.join(pre)} <{short}> {' '.join(post)}"
        return kind, text, pre + [short] + post, []
    a = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=2))
    b = draw(st.lists(LONG_WORD_ST, min_size=1, max_size=2))
    as_, bs_ = " ".join(a), " ".join(b)
    text = f"<{as_}><{bs_}>"
    return kind, text, a + b, [as_, bs_]


EMOJI_KINDS = (
    "plain", "lone", "single_run", "spaced_run", "two_runs",
)


@st.composite
def emoji_cases(draw, kind):
    w1 = draw(st.lists(WORD_ST, min_size=1, max_size=3))
    w2 = draw(st.lists(WORD_ST, min_size=1, max_size=3))
    if kind == "plain":
        return kind, " ".join(w1 + w2), w1 + w2, 0
    if kind == "lone":
        e = draw(SAFE_EMOJI_ST)
        return kind, f"{' '.join(w1)} {e} {' '.join(w2)}", w1 + w2, 0
    if kind == "single_run":
        run = "".join(draw(st.lists(SAFE_EMOJI_ST, min_size=2, max_size=5)))
        return kind, f"{' '.join(w1)} {run} {' '.join(w2)}", w1 + w2, 1
    if kind == "spaced_run":
        items = draw(st.lists(SAFE_EMOJI_ST, min_size=2, max_size=4))
        sep = draw(st.sampled_from([" ", "  "]))
        run = sep.join(items)
        return kind, f"{' '.join(w1)} {run} {' '.join(w2)}", w1 + w2, 1
    r1 = "".join(draw(st.lists(SAFE_EMOJI_ST, min_size=2, max_size=4)))
    r2 = "".join(draw(st.lists(SAFE_EMOJI_ST, min_size=2, max_size=4)))
    w3 = draw(st.lists(WORD_ST, min_size=1, max_size=2))
    return kind, f"{' '.join(w1)} {r1} {' '.join(w2)} {r2} {' '.join(w3)}", w1 + w2 + w3, 2


SIGN_KINDS = (
    "pure_ornament", "framed_ornament",
    "title_dashes", "inline_dash_with_signs", "inline_bullet_with_signs", "multiline_with_signs",
)


@st.composite
def sign_cases(draw, kind):
    if kind == "pure_ornament":
        s = draw(ORNAMENT_ST)
        n = draw(st.integers(1, 5))
        pad = draw(st.sampled_from(["", " "]))
        return kind, pad.join([s] * n), []
    if kind == "framed_ornament":
        s = draw(ORNAMENT_ST)
        return kind, f"[{s}{s}{s}]", []
    if kind == "title_dashes":
        d = draw(DASH_SIGN_ST)
        n = draw(st.integers(1, 3))
        w = draw(WORD_ST).capitalize()
        title = draw(st.sampled_from([w, f"{w} 1", f"Chapter 3: {w}"]))
        pad = draw(st.sampled_from(["", " "]))
        kept = [c for c in title if c in TEST_PRESERVED_SIGNS]
        return kind, f"{d * n}{pad}{title}{pad}{d * n}", kept
    if kind == "inline_dash_with_signs":
        d = draw(DASH_SIGN_ST)
        n = draw(st.integers(1, 3))
        a, b = draw(WORD_ST), draw(WORD_ST)
        p1, p2 = draw(PRESERVED_SIGN_ST), draw(PRESERVED_SIGN_ST)
        return kind, f"{a}{p1} {a}{d * n}{b}{p2}", [p1, p2]
    if kind == "inline_bullet_with_signs":
        s = draw(st.sampled_from(["•", "·", "◆", "◇"]))
        a, b = draw(WORD_ST), draw(WORD_ST)
        p1 = draw(PRESERVED_SIGN_ST)
        return kind, f"{a} {s} {b}{p1}", [p1]
    d = draw(DASH_SIGN_ST)
    s = draw(ORNAMENT_ST)
    a, b = draw(WORD_ST), draw(WORD_ST)
    p1, p2 = draw(PRESERVED_SIGN_ST), draw(PRESERVED_SIGN_ST)
    return kind, f"{a}{d}{d}{b}{p1}\n{s}{s}{s}\n{b} {a}{p2}", [p1, p2]


MARKS_END_KINDS = (
    "attached_stop", "closing_quote", "closing_only", "spaced_ellipsis", "opening_ellipsis", "wide_stop",
    "quote_before_word", "at_letter", "at_end",
)


@st.composite
def marks_end_cases(draw, kind):
    prefix = " ".join(draw(st.lists(WORD_ST, min_size=1, max_size=3)))
    marks = ""
    if kind == "attached_stop":
        marks = draw(st.sampled_from([".", "!", "?", "...", "?!", ".,"]))
        tail = marks + " " + draw(WORD_ST)
    elif kind == "closing_quote":
        marks = draw(st.sampled_from(['."', ".”", "!”", "?)", "!»"]))
        tail = marks + " " + draw(WORD_ST)
    elif kind == "closing_only":
        marks = draw(st.sampled_from(["”", ")", "]", "»", "」"]))
        tail = marks + " " + draw(WORD_ST)
    elif kind == "spaced_ellipsis":
        marks = draw(st.sampled_from([" ...", " . . .", " …"]))
        tail = marks + " " + draw(WORD_ST)
    elif kind == "opening_ellipsis":  # "He left. … She stayed." It belongs to the next sentence.
        prefix += draw(st.sampled_from([".", "?", "!”"]))
        tail = draw(st.sampled_from([" …", " ..."])) + " " + draw(WORD_ST)
    elif kind == "wide_stop":
        marks = draw(st.sampled_from(["。", "！」", "？』", "。】", "！》"]))
        tail = marks + draw(WORD_ST)
    elif kind == "quote_before_word":
        tail = ' "' + draw(WORD_ST) + '"'
    elif kind == "at_letter":
        tail = draw(WORD_ST)
    else:
        tail = ""
    text = prefix + tail
    cut = len(prefix)
    return kind, text, cut, cut + len(marks)


@st.composite
def spacing_texts(draw):
    words = draw(st.lists(WORD_ST, min_size=2, max_size=5))
    tokens = words + [" ", "  ", "\t", " ,", " .", " ;", " :", " !", " ?", ",", ".", ";", ":", "!", "?", "”", "\n"]
    parts = draw(st.lists(st.sampled_from(tokens), min_size=2, max_size=18))
    return "".join(parts)


@st.composite
def t1_source_and_entries(draw):
    n_turns = draw(st.integers(5, 7))
    paras = []
    entries = []
    expected_words = []
    for _ in range(n_turns):
        sp_words = draw(st.lists(WORD_ST, min_size=2, max_size=5))
        sp_words[0] = sp_words[0].capitalize()
        sp_text = " ".join(sp_words) + draw(st.sampled_from([".", "!", "?", ","]))
        speaker = draw(NAME_ST)
        verb = draw(VERB_ST)
        n_words = draw(st.lists(WORD_ST, min_size=2, max_size=4))
        narr_text = f"{speaker} {verb} near the {' '.join(n_words)}."
        paras.append(f"“{sp_text}” {narr_text}")
        entries.append({"speaker": speaker.upper(), "text": sp_text})
        entries.append({"speaker": "NARRATOR", "text": narr_text})
        expected_words.extend(_extract_words(sp_text))
        expected_words.extend(_extract_words(narr_text))
    limit = draw(st.integers(60, 220))
    return "\n\n".join(paras), entries, expected_words, limit


@st.composite
def t2_long_line_case(draw):
    n_sents = draw(st.integers(4, 9))
    sents = []
    for _ in range(n_sents):
        ws = draw(st.lists(WORD_ST, min_size=5, max_size=9))
        ws[0] = ws[0].capitalize()
        mode = draw(st.sampled_from(["plain", "plain", "quoted", "number", "comma_clause"]))
        if mode == "quoted":
            q = " ".join(ws[:3]).capitalize() + "."
            tail = " ".join(ws[3:])
            sents.append(f"“{q}” {draw(NAME_ST)} {draw(VERB_ST)} near the {tail}.")
        elif mode == "number":
            num = draw(st.integers(2, 95))
            sents.append(f"{ws[0]} counted {num} {' '.join(ws[1:])}.")
        elif mode == "comma_clause":
            mid = len(ws) // 2
            sents.append(f"{' '.join(ws[:mid])}, {' '.join(ws[mid:])}.")
        else:
            sents.append(" ".join(ws) + draw(st.sampled_from([".", "!", "?"])))
    line = " ".join(sents)
    limit = draw(st.integers(60, min(180, max(60, len(line) // 2))))
    speaker = draw(FULL_NAME_ST).upper()
    return line, limit, speaker


DISTINCT_PAIR_KINDS = (
    "word_change", "punct_change", "case_change", "accent_change", "speaker_change",
    "instruct_change", "pronunciation_change", "voice_name_change", "seed_change", "design_description_change",
)


@st.composite
def t3_distinct_pair_case(draw, diff_kind):
    ws = draw(st.lists(WORD_ST, min_size=3, max_size=6))
    ws[0] = ws[0].capitalize()
    base_text = " ".join(ws) + "."
    pair_speakers = draw(st.lists(FULL_NAME_ST, min_size=2, max_size=2, unique=True))
    sp_a, sp_b = pair_speakers[0].upper(), pair_speakers[1].upper()
    base_chunk = {
        "uid": "chunk-001",
        "speaker": sp_a,
        "text": base_text,
        "instruct": "Calm and steady.",
    }
    other_chunk = dict(base_chunk)
    voice_a = {"type": "custom", "voice": "Ryan", "seed": 42, "language": "English", "description": "Old note."}
    voice_b = dict(voice_a)
    seed_a, seed_b = 42, 42

    if diff_kind == "word_change":
        alt = draw(st.sampled_from([w for w in WORDS if w != ws[-1]]))
        other_chunk["text"] = " ".join(ws[:-1] + [alt]) + "."
    elif diff_kind == "punct_change":
        other_chunk["text"] = base_text[:-1] + "?"
    elif diff_kind == "case_change":
        other_chunk["text"] = base_text.upper() if base_text != base_text.upper() else base_text.lower()
    elif diff_kind == "accent_change":
        other_chunk["text"] = base_text + " café"
        base_chunk["text"] = base_text + " cafe"
    elif diff_kind == "speaker_change":
        other_chunk["speaker"] = sp_b
    elif diff_kind == "instruct_change":
        other_chunk["instruct"] = "Urgent whisper."
    elif diff_kind == "pronunciation_change":
        digest = hashlib.sha256(base_text.encode("utf-8")).hexdigest()
        other_chunk["pronunciation_rules"] = [{
            "id": "rule-001",
            "state": "approved",
            "coordinate_space": "pre_lexicon_v1",
            "offset_unit": "unicode_codepoint",
            "uid": "chunk-001",
            "text_sha256": digest,
            "prepared_sha256": digest,
            "start": 0,
            "end": len(ws[0]),
            "original": ws[0],
            "replacement": "TEST_RESP",
        }]
    elif diff_kind == "voice_name_change":
        voice_b["voice"] = "Vivian"
    elif diff_kind == "seed_change":
        seed_b = draw(st.integers(0, 2**31 - 1).filter(lambda s: s != seed_a))
        voice_b["seed"] = seed_b
    elif diff_kind == "design_description_change":
        voice_a = {"type": "design", "description": "Warm baritone.", "seed": 42, "language": "English"}
        voice_b = {"type": "design", "description": "Crisp soprano.", "seed": 42, "language": "English"}

    return diff_kind, base_chunk, other_chunk, voice_a, voice_b, seed_a, seed_b


class SpeechPolicyAndTextRuleTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        """Every property test in this module stays on the shared CI profile."""
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(configured), 12)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @every_kind(delivery_cue_cases, DELIVERY_CUE_KINDS)
    def test_r01_extract_delivery_cues_preserves_words_and_sung_hint(self, case):
        """If this breaks, a sung line loses words, keeps music notes in speech, or loses its sung delivery hint.

        Promise: app/speech_policy.py (`extract_delivery_cues`).
        """
        kind, text, words = case
        cleaned, hints = sp.extract_delivery_cues(text)
        self.assertEqual(words, _extract_words(cleaned))
        cleaned2, hints2 = sp.extract_delivery_cues(cleaned)
        self.assertEqual(cleaned, cleaned2)
        self.assertEqual([], hints2)
        if kind in ("bracketed_music", "repeated_music", "nested_music", "music_and_elongation"):
            self.assertIn("Sung rather than spoken.", hints)
            self.assertFalse(cleaned.startswith(TEST_MUSIC_CHARS))
            self.assertFalse(cleaned.endswith(TEST_MUSIC_CHARS))
        if kind == "lone_music":
            self.assertNotIn("Sung rather than spoken.", hints)
            self.assertEqual(text, cleaned)
        if kind in ("elongation", "music_and_elongation"):
            self.assertIn("Drawn-out, elongated delivery.", hints)
        if kind == "plain":
            self.assertEqual(text, cleaned)
            self.assertEqual([], hints)

    @known_bug('True is not false')  # Open bug #3935: spaced repeated music notes keep inner ♪ in spoken text
    @given(WORD_ST, MUSIC_ST, MUSIC_ST)
    @example("harbor", "♪", "♪")
    def test_r01_spaced_repeated_music_notes_stripped_issue_3935(self, word, m1, m2):
        """If this breaks, spaced repeated music notes leave raw note glyphs inside a sung line (#3935).

        Promise: app/speech_policy.py (`extract_delivery_cues`).
        """
        text = f"{m1} {m1} {word} {m2} {m2}"
        cleaned, hints = sp.extract_delivery_cues(text)
        self.assertIn("Sung rather than spoken.", hints)
        self.assertFalse(cleaned.startswith(TEST_MUSIC_CHARS))
        self.assertFalse(cleaned.endswith(TEST_MUSIC_CHARS))
        cleaned2, hints2 = sp.extract_delivery_cues(cleaned)
        self.assertEqual(cleaned, cleaned2)
        self.assertEqual([], hints2)

    @every_kind(bracket_cases, BRACKET_KINDS)
    def test_r02_split_bracketed_spans_keeps_words_and_strips_brackets(self, case):
        """If this breaks, angle-bracketed system messages drop words or read raw angle brackets aloud.

        Promise: app/speech_policy.py (`split_bracketed_spans`).
        """
        kind, text, expected_words, expected_spans = case
        parts = sp.split_bracketed_spans(text)
        self.assertTrue(len(parts) >= 1)
        got_words = []
        set_apart_parts = []
        for frag, set_apart in parts:
            self.assertIsInstance(frag, str)
            self.assertIsInstance(set_apart, bool)
            if set_apart:
                self.assertNotIn("<", frag)
                self.assertNotIn(">", frag)
                set_apart_parts.append(frag)
            got_words.extend(_extract_words(frag))
        if kind != "emoticon":
            self.assertEqual(expected_words, got_words)
        self.assertEqual(expected_spans, set_apart_parts)
        if kind in ("plain", "unclosed", "emoticon", "short_bracket"):
            self.assertEqual([(text, False)], parts)

    @every_kind(emoji_cases, EMOJI_KINDS)
    def test_r03_strip_emoji_dividers_turns_runs_into_scene_breaks(self, case):
        """If this breaks, decorative emoji dividers lose scene-break pauses or drop surrounding words.

        Promise: app/speech_policy.py (`strip_emoji_dividers`).
        """
        kind, text, expected_words, expected_runs = case
        out, count = sp.strip_emoji_dividers(text)
        self.assertEqual(expected_words, _extract_words(out))
        self.assertEqual(expected_runs, count)
        marker = "\u25a0"
        self.assertEqual(expected_runs, out.count(marker) - text.count(marker))
        if expected_runs == 0:
            self.assertEqual(text, out)
        out2, count2 = sp.strip_emoji_dividers(out)
        self.assertEqual(out, out2)
        self.assertEqual(0, count2)

    @known_bug('1 != 0')  # Open bug #3934: BMP star/heart emoji runs (⭐, ❤) are not folded to scene breaks
    @given(WORD_ST, WORD_ST, BMP_BUG_EMOJI_ST, st.integers(2, 4))
    @example("harbor", "lantern", "⭐", 3)
    def test_r03_bmp_emoji_divider_runs_folded_issue_3934(self, w1, w2, emoji, count_n):
        """If this breaks, a row of ⭐ or ❤ gives no scene-break pause and stays in spoken text (#3934).

        Promise: app/speech_policy.py (`strip_emoji_dividers`).
        """
        text = f"{w1} {emoji * count_n} {w2}"
        out, count = sp.strip_emoji_dividers(text)
        self.assertEqual([w1, w2], _extract_words(out))
        self.assertEqual(1, count)
        self.assertIn("\u25a0", out)

    @every_kind(sign_cases, SIGN_KINDS)
    def test_r04_inline_signs_and_scene_breaks_keep_letters_and_punctuation(self, case):
        """If this breaks, decorative signs drop letters or punctuation, or inline dashes break a sentence into a scene pause.

        Promise: app/speech_policy.py (`get_inline_sign_text`, `get_scene_break_text`).
        """
        kind, text, expected_kept_signs = case
        inlined = sp.get_inline_sign_text(text)
        folded = sp.get_scene_break_text(text)
        orig_alnum = [c for c in text if c.isalnum()]
        self.assertEqual(orig_alnum, [c for c in inlined if c.isalnum()])
        self.assertEqual(orig_alnum, [c for c in folded if c.isalnum()])
        preserved_set = set(TEST_PRESERVED_SIGNS)
        if expected_kept_signs:
            self.assertEqual(expected_kept_signs, [c for c in inlined if c in preserved_set])
            self.assertEqual(expected_kept_signs, [c for c in folded if c in preserved_set])
        self.assertEqual(inlined, sp.get_inline_sign_text(inlined))
        marker = "\u25a0"
        if kind in ("pure_ornament", "framed_ornament", "title_dashes", "multiline_with_signs"):
            self.assertIn(marker, folded)
        if kind == "inline_dash_with_signs":
            self.assertNotIn(marker, folded)
            self.assertIn("—", inlined)

    @known_bug('star')  # Open bug #3877 (fixed on fix/spoken-signs): the voice reads the sign of a divider
    @given(DASH_SIGN_ST, st.sampled_from(["☆", "★"]))
    @example("―", "☆")
    def test_r04_star_in_a_divider_is_silent_issue_3877(self, dash, star):
        """If this breaks, the voice says "star" at a scene break drawn as ――☆―― (#3877).

        Promise: app/project.py (`group_into_chunks`); app/speech_policy.py (`get_inline_sign_text`).
        """
        line = dash * 2 + star + dash * 2
        chunks = project.group_into_chunks([{"speaker": "NARRATOR", "text": f"He left.\n{line}\nShe stayed.", "instruct": ""}])
        self.assertEqual(["He left.", "She stayed."], [chunk["text"] for chunk in chunks])

    @every_kind(marks_end_cases, MARKS_END_KINDS)
    def test_r05_get_marks_end_keeps_trailing_punctuation_with_its_word(self, case):
        """If this breaks, a long line splits before its period or closing quote, stranding punctuation in the next take.

        Promise: app/speech_policy.py (`get_marks_end`).
        """
        kind, text, cut, expected_end = case
        end = sp.get_marks_end(text, cut)
        self.assertEqual(expected_end, end, (kind, text, cut))
        self.assertEqual(end, sp.get_marks_end(text, end))

    @given(
        spacing_texts(),
        st.sampled_from(TEST_CHAR_CLASS_TABLE),
        st.sampled_from(("$", "£", "€", "¥", "₹", "₩")),
    )
    def test_r06_spacing_and_symbol_classification_match_table(self, text, table_row, currency_ch):
        """If this breaks, spaces before punctuation or verbalized symbols are misspoken or flagged wrongly for review.

        Promise: app/speech_policy.py (`get_spoken_text_spacing`, `classify`, `get_spoken_symbol`, `get_spoken_word_text`, `is_unspeakable_character`).
        """
        ch, expected_class, expected_spoken = table_row
        cleaned, removed = sp.get_spoken_text_spacing(text)
        self.assertEqual(re.sub(r"[ \t]+", "", text), re.sub(r"[ \t]+", "", cleaned))
        self.assertEqual(cleaned != text, removed > 0)
        self.assertLessEqual(removed, len(text) - len(cleaned))
        self.assertGreaterEqual(removed, 0)
        cleaned2, removed2 = sp.get_spoken_text_spacing(cleaned)
        self.assertEqual(cleaned, cleaned2)
        self.assertEqual(0, removed2)
        self.assertFalse(re.search(r"[ \t]+[,;:.!?]", cleaned))

        self.assertEqual(expected_class, sp.classify(ch), repr(ch))
        spoken = sp.get_spoken_symbol(ch)
        self.assertEqual(expected_spoken, spoken, repr(ch))
        if expected_class == "verbalize" and expected_spoken:
            rendered = sp.get_spoken_word_text(spoken)
            self.assertIn(f" {expected_spoken} ", f"a{rendered}b")
        self.assertEqual("Sc", unicodedata.category(currency_ch))
        self.assertFalse(sp.is_unspeakable_character(currency_ch), repr(currency_ch))

    @given(
        KANA_TAGGED_ST,
        st.lists(NON_KANA_ONLY_ST, min_size=0, max_size=4).map("".join),
        KANA_ONLY_ST,
    )
    def test_r07_is_pictographic_kana_separates_lone_kana_from_japanese_words(self, tagged, non_kana_ctx, extra_kana):
        """If this breaks, real Japanese words are flagged as pictographic glyphs or lone stray kana slips through unflagged.

        Promise: app/speech_policy.py (`is_kana`, `is_pictographic_kana`).
        """
        ch, expected_is_kana = tagged
        self.assertEqual(expected_is_kana, sp.is_kana(ch), repr(ch))
        if not expected_is_kana:
            self.assertFalse(sp.is_pictographic_kana(ch, non_kana_ctx))
            self.assertFalse(sp.is_pictographic_kana(ch, non_kana_ctx + extra_kana))
        else:
            self.assertTrue(sp.is_pictographic_kana(ch, non_kana_ctx))
            self.assertFalse(sp.is_pictographic_kana(ch, non_kana_ctx + extra_kana))
            self.assertFalse(sp.is_pictographic_kana(ch, extra_kana + non_kana_ctx))

    @given(t1_source_and_entries())
    def test_t1_joined_rows_recover_source_words_in_order(self, case):
        """If this breaks, the listener hears missing or doubled words compared with the book text.

        Promise: app/dialogue_spans.py (`apply_dialogue_map`); app/pass_quality.py (`analyze_outer_quote_regions`); app/project.py (`group_into_chunks`).
        """
        source, entries, expected_words, limit = case
        regions = pq.analyze_outer_quote_regions(source)["regions"]
        self.assertEqual(expected_words, _extract_words(" ".join(r["text"] for r in regions)))

        mapped = ds.apply_dialogue_map(entries, source)["entries"]
        self.assertEqual(expected_words, _extract_words(" ".join(e["text"] for e in mapped)))

        chunks = project.group_into_chunks(entries, max_chars=limit)
        self.assertEqual(expected_words, _extract_words(" ".join(c["text"] for c in chunks)))

    @given(
        FULL_NAME_ST,
        st.lists(WORD_ST, min_size=3, max_size=3),
        st.integers(100, 1500),
    )
    def test_t1_joined_rows_keep_trailing_pause_and_block_merge_past_it(self, speaker, words, pause_ms):
        """If this breaks, merging two rows drops the trailing pause or merges the next line past that pause.

        Promise: app/project.py (`group_into_chunks`).
        """
        sp_name = speaker.upper()
        entries = [
            {"speaker": sp_name, "text": f"{words[0].capitalize()} one."},
            {"speaker": sp_name, "text": f"{words[1].capitalize()} two.", "pause_after": pause_ms},
            {"speaker": sp_name, "text": f"{words[2].capitalize()} three."},
        ]
        chunks = project.group_into_chunks(entries, max_chars=500)
        self.assertEqual(2, len(chunks), chunks)
        self.assertEqual(pause_ms, chunks[0].get("pause_after"), chunks)
        self.assertIsNone(chunks[1].get("pause_after"), chunks)
        self.assertEqual(
            _extract_words(" ".join(e["text"] for e in entries)),
            _extract_words(" ".join(c["text"] for c in chunks)),
        )

    @given(t2_long_line_case())
    def test_t2_spoken_words_of_cut_takes_equal_whole_line(self, case):
        """If this breaks, cutting a long line into multiple takes alters or drops spoken words at the split boundary.

        Promise: app/project.py (`group_into_chunks`, `get_spoken_chunk_cut`); app/synthesis_windows.py (`plan_synthesis_windows`).
        """
        line, limit, speaker = case
        with tempfile.TemporaryDirectory(prefix="aa2-t2-data-") as d, patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": d}):
            whole_spoken = stext.normalize_for_speech(line)
            chunks = project.group_into_chunks([{"speaker": speaker, "text": line}], max_chars=limit)
            self.assertGreaterEqual(len(chunks), 2, (len(line), limit))
            takes_spoken = " ".join(stext.normalize_for_speech(c["text"]) for c in chunks)
        self.assertEqual(_extract_words(whole_spoken), _extract_words(takes_spoken), (line, limit, chunks))

        plan = sw.plan_synthesis_windows(whole_spoken, max_chars=limit)
        self.assertEqual(whole_spoken, "".join(w.text for w in plan.windows))
        self.assertEqual(whole_spoken, sw.get_synthesis_plan_text(plan))

    @every_kind(t3_distinct_pair_case, DISTINCT_PAIR_KINDS)
    def test_t3_different_lines_never_get_same_saved_take_key(self, case):
        """If this breaks, an edited line or changed voice reuses an old audio take and plays the wrong recording.

        Promise: app/project.py (`get_chunk_generation_inputs`, `get_chapter_text_digest`); app/synthesis_windows.py (`plan_synthesis_windows`); app/take_publication.py (`get_receipt_voice_digest`).
        """
        diff_kind, chunk_a, chunk_b, voice_a, voice_b, seed_a, seed_b = case
        if diff_kind in (
            "word_change", "punct_change", "case_change", "accent_change",
            "speaker_change", "instruct_change", "pronunciation_change",
        ):
            key_a = get_recovery_digest(project.get_chunk_generation_inputs(chunk_a))
            key_b = get_recovery_digest(project.get_chunk_generation_inputs(chunk_b))
            self.assertNotEqual(key_a, key_b, (diff_kind, chunk_a, chunk_b))
            if chunk_a["text"] != chunk_b["text"]:
                self.assertNotEqual(
                    project.get_chapter_text_digest(chunk_a["text"]),
                    project.get_chapter_text_digest(chunk_b["text"]),
                )
                self.assertNotEqual(
                    sw.plan_synthesis_windows(chunk_a["text"], max_chars=500).text_sha256,
                    sw.plan_synthesis_windows(chunk_b["text"], max_chars=500).text_sha256,
                )
        else:
            vkey_a = tp.get_receipt_voice_digest(3, voice_a, seed_a)
            vkey_b = tp.get_receipt_voice_digest(3, voice_b, seed_b)
            self.assertNotEqual(vkey_a, vkey_b, (diff_kind, voice_a, voice_b, seed_a, seed_b))


if __name__ == "__main__":
    unittest.main()
