"""Hypothesis rules for dialogue spans (R19-R23) and quotation marks (Q1-Q7, #2928, #3784, #3914, #3938).

Passages are built from synthetic pieces in ``tests.property_rules_pools`` so
the expected speeches and roles are known before the app runs. Bounded and
deterministic in CI via ``tests.hypothesis_profile``.
"""
import copy
import re
import sys
import unicodedata
import unittest

from hypothesis import example, given, strategies as st

import dialogue_spans as ds
import pass_quality as pq
from tests import hypothesis_profile
from tests.property_rules_pools import (
    every_kind,
    known_bug,
    ACCENTED_PEOPLE,
    DIALECT_APOSTROPHES,
    FIRST_NAMES,
    REPORTING_VERBS,
    SIGNS_AND_TITLES,
    WORDS,
)

WORD_ST = st.sampled_from(WORDS)
NAME_ST = st.sampled_from(FIRST_NAMES)
DASH_VERB_ST = st.sampled_from([v for v in REPORTING_VERBS if v != "warned"])
VERB_ST = st.sampled_from(REPORTING_VERBS)
DIALECT_ST = st.sampled_from(DIALECT_APOSTROPHES)
SIGN_ST = st.sampled_from(SIGNS_AND_TITLES)

DOUBLE_STYLES = (
    ("curly", "“", "”"),
    ("straight", '"', '"'),
    ("guillemet", "«", "»"),
    ("corner", "「", "」"),
)
BRITISH_SINGLE_STYLE = ("british_single", "‘", "’")
DOUBLE_STYLE_ST = st.sampled_from(DOUBLE_STYLES)

_WORD_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)
_SPEECH_WORD_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def _speech_words(text: str) -> list[str]:
    return _SPEECH_WORD_RE.findall(text)


def _spoken_from_dialogue_spans(text: str) -> list[str]:
    return [text[s:e] for s, e in ds.spoken_spans(text)]


def _spoken_from_pass_quality(text: str, *, auto_quote_roles: bool = False) -> list[str]:
    analysis = pq.analyze_outer_quote_regions(text, auto_quote_roles=auto_quote_roles)
    return [r["text"] for r in analysis.get("regions", []) if r.get("type") == "SPOKEN"]


def classify_speech_errors(expected: list[str], got: list[str]) -> dict[str, int]:
    """Count missed, false, split, and merged speeches independently of the app."""
    if expected == got:
        return {"missed": 0, "false": 0, "split": 0, "merged": 0}
    exp_words = [_speech_words(s) for s in expected]
    got_words = [_speech_words(s) for s in got]
    matched_exp: set[int] = set()
    matched_got: set[int] = set()
    for ei, ew in enumerate(exp_words):
        for gi, gw in enumerate(got_words):
            if gi not in matched_got and ew == gw:
                matched_exp.add(ei)
                matched_got.add(gi)
                break
    split_count = 0
    for ei in range(len(exp_words)):
        if ei in matched_exp:
            continue
        ew = exp_words[ei]
        for start in range(len(got_words)):
            if start in matched_got:
                continue
            acc: list[str] = []
            used: list[int] = []
            for gi in range(start, len(got_words)):
                if gi in matched_got:
                    break
                acc.extend(got_words[gi])
                used.append(gi)
                if len(used) >= 2 and acc == ew:
                    split_count += 1
                    matched_exp.add(ei)
                    matched_got.update(used)
                    break
                if len(acc) >= len(ew):
                    break
            if ei in matched_exp:
                break
    merged_count = 0
    for gi in range(len(got_words)):
        if gi in matched_got:
            continue
        gw = got_words[gi]
        for start in range(len(exp_words)):
            if start in matched_exp:
                continue
            acc = []
            used = []
            for ei in range(start, len(exp_words)):
                if ei in matched_exp:
                    break
                acc.extend(exp_words[ei])
                used.append(ei)
                if len(used) >= 2 and acc == gw:
                    merged_count += 1
                    matched_got.add(gi)
                    matched_exp.update(used)
                    break
                if len(acc) >= len(gw):
                    break
            if gi in matched_got:
                break
    return {
        "missed": len(exp_words) - len(matched_exp),
        "false": len(got_words) - len(matched_got),
        "split": split_count,
        "merged": merged_count,
    }


def _assert_q1_speeches_exact(test_case, expected: list[str], got: list[str], *, label: str = ""):
    counts = classify_speech_errors(expected, got)
    test_case.assertEqual(
        {"missed": 0, "false": 0, "split": 0, "merged": 0},
        counts,
        f"{label}: expected={expected!r} got={got!r} counts={counts}",
    )
    test_case.assertEqual(expected, got, f"{label}: exact text mismatch")


def _assert_q7_gate(test_case, gate_fn, source, right_reply, flip_speech_idx, flip_narr_idx, *, label: str = ""):
    ok_report = gate_fn(source, right_reply)
    test_case.assertTrue(ok_report.get("passed"), f"{label}: right reply refused: {ok_report.get('findings')}")
    bad_speech = copy.deepcopy(right_reply)
    bad_speech[flip_speech_idx]["type"] = "NARRATOR"
    rep_s = gate_fn(source, bad_speech)
    test_case.assertFalse(rep_s.get("passed"), f"{label}: speech->NARRATOR flip wrongly accepted")
    bad_narr = copy.deepcopy(right_reply)
    bad_narr[flip_narr_idx]["type"] = "SPOKEN"
    rep_n = gate_fn(source, bad_narr)
    test_case.assertFalse(rep_n.get("passed"), f"{label}: NARRATOR->SPOKEN flip wrongly accepted")


DASH_LINE_KINDS = (
    "plain_speech", "with_tag", "french_incise", "ambiguous_break", "multi_break",
)


@st.composite
def dash_line_cases(draw, kind):
    w1 = draw(WORD_ST).capitalize()
    w2 = draw(WORD_ST)
    w3 = draw(WORD_ST)
    name = draw(NAME_ST)
    verb = draw(DASH_VERB_ST)
    if kind == "plain_speech":
        body = f"{w1} {w2} {w3}."
        expected_speeches = [body]
    elif kind == "with_tag":
        s1 = f"{w1} {w2},"
        s2 = f"{w3} now."
        body = f"{s1} — {name} {verb}, — {s2}"
        expected_speeches = [s1, s2]
    elif kind == "french_incise":
        s1 = f"{w1}!"
        s2 = f"{w2.capitalize()} {w3}."
        body = f"{s1} dit {name}. {s2}"
        expected_speeches = [s1]
    elif kind == "ambiguous_break":
        s1 = f"{w1} {w2}"
        body = f"{s1} — a shadow crossed the {w3}."
        expected_speeches = [s1]
    else:
        s1 = f"{w1},"
        s2 = f"{w2}?"
        body = f"{s1} — {name} asked, — {s2} — Nobody answered."
        expected_speeches = [s1, s2]
    prefix = draw(st.sampled_from(["", "Preface.\n— ", "Chapter 1\n\n— ", "   — "]))
    suffix = draw(st.sampled_from(["", "\nNext line.", "\n\nAnother paragraph."]))
    return kind, prefix, body, suffix, expected_speeches


@st.composite
def span_fragment_cases(draw):
    n_frags = draw(st.integers(1, 4))
    frags = [" ".join(draw(st.lists(WORD_ST, min_size=1, max_size=3))) for _ in range(n_frags)]
    sep_in_source = draw(st.sampled_from([" ", "  ", "\n", " \xad"]))
    source_pieces = [sep_in_source.join(f.split()) for f in frags]
    span_body = draw(st.sampled_from([" ", "  ", "\n"])).join(source_pieces)
    prefix = draw(st.sampled_from(["", "Before text. ", "One two\n"]))
    suffix = draw(st.sampled_from(["", " After text.", "\nEnd."]))
    source_text = prefix + span_body + suffix
    source_span = [len(prefix), len(prefix) + len(span_body)]
    original_text = " ".join(frags)
    return source_text, original_text, source_span, frags


@st.composite
def match_position_cases(draw):
    if draw(st.booleans()):
        if draw(st.booleans()):  # "cd" ends inside two longer needles that both break off after it
            return draw(st.sampled_from(["abcdz", "abcdabcde"])), ["abcde", "bcdx", "cd"], "xyz"
        pat = draw(st.sampled_from(["aa", "aba", "aaa", "abab"]))
        source = draw(st.sampled_from(["a" * 8, "ababa" * 3, "aaabaaa", "bababab"]))
        needles = [pat] + draw(st.lists(st.sampled_from(["a", "b", "ab", "ba", "aa", "aba"]), min_size=0, max_size=3))
        extra = draw(st.sampled_from(["xyz", "aab", "bb"]))
        return source, needles, extra
    words = draw(st.lists(WORD_ST, min_size=3, max_size=8))
    source = " ".join(words)
    needles = draw(st.lists(st.sampled_from(words), min_size=1, max_size=5))
    extra = draw(WORD_ST)
    return source, needles, extra


MARK_ENTRIES_KINDS = (
    "paired_mixed", "repeated_short", "printed_labels", "unmatchable",
)


@st.composite
def mark_entries_cases(draw, mode):
    w1, w2, w3, w4 = draw(WORD_ST), draw(WORD_ST), draw(WORD_ST), draw(WORD_ST)
    names = draw(st.lists(NAME_ST, min_size=2, max_size=2, unique=True))
    n1, n2 = names[0], names[1]
    if mode == "paired_mixed":
        s1 = f"{n1} {w1} paused."
        s2 = f"Come {w2} inside."
        s3 = f"{n2} {w3} nodded."
        s4 = f"Wait {w4} outside."
        source = f"{s1} “{s2}” {s3} “{s4}”"
        entries = [
            {"speaker": "NARRATOR", "text": s1},
            {"speaker": n1.upper(), "text": s2},
            {"speaker": "NARRATOR", "text": s3},
            {"speaker": n2.upper(), "text": s4},
        ]
        return mode, source, entries, "paired_quotes", None, [False, True, False, True]
    if mode == "repeated_short":
        n = draw(st.integers(2, 4))
        short_reply = draw(st.sampled_from(["Oh.", "Yes.", "No."]))
        lines = []
        entries = []
        expected_spoken = []
        for i in range(n):
            n_pre = f"{n1} {w1} muttered {i}."
            n_post = f"Then corridor {i} {w2} settled."
            lines.append(f"{n_pre} “{short_reply}” {n_post}")
            entries.append({"speaker": "NARRATOR", "text": n_pre})
            entries.append({"speaker": n1.upper(), "text": short_reply})
            entries.append({"speaker": "NARRATOR", "text": n_post})
            expected_spoken.extend([False, True, False])
        return mode, "\n\n".join(lines), entries, "paired_quotes", None, expected_spoken
    if mode == "printed_labels":
        n = draw(st.integers(5, 7))
        label = draw(st.sampled_from([nm for nm in FIRST_NAMES if " " not in nm]))
        lines = [f"{label} “Line {i} {w1} {w2}.”" for i in range(n)]
        entries = [{"speaker": "NARRATOR", "text": f"Line {i} {w1} {w2}."} for i in range(n)]
        return mode, "\n".join(lines), entries, "paired_quotes", [label.upper()], [True] * n
    s1 = f"Hello {w1} there."
    s3 = f"{n1} {w2} smiled."
    source = f"“{s1}” {s3}"
    entries = [
        {"speaker": n1.upper(), "text": s1},
        {"speaker": n2.upper(), "text": f"Completely missing {w3} {w4} xyz."},
        {"speaker": "NARRATOR", "text": s3},
    ]
    return mode, source, entries, "paired_quotes", None, [True, None, False]


@st.composite
def speech_sentence(draw, *, with_dialect: bool = False):
    words = draw(st.lists(WORD_ST, min_size=2, max_size=5))
    words[0] = words[0].capitalize()
    if with_dialect:
        d = draw(DIALECT_ST)
        words.insert(draw(st.integers(1, len(words))), d)
    end = draw(st.sampled_from([".", "!", "?", ","]))
    return " ".join(words) + end


@st.composite
def narration_sentence(draw, *, with_dialect: bool = False):
    name = draw(NAME_ST)
    verb = draw(VERB_ST)
    words = draw(st.lists(WORD_ST, min_size=2, max_size=5))
    if with_dialect:
        d = draw(DIALECT_ST)
        words.insert(draw(st.integers(0, len(words))), d)
    if draw(st.booleans()):
        return f"{name} {verb} beside the {' '.join(words)}."
    return f"{name} {' '.join(words)}."


@st.composite
def abstract_passage(draw, *, min_speeches: int = 5, max_speeches: int = 7, allow_dialect: bool = True):
    n_speeches = draw(st.integers(min_speeches, max_speeches))
    pieces = []
    for _ in range(n_speeches):
        sp = draw(speech_sentence(with_dialect=allow_dialect and draw(st.booleans())))
        name = draw(NAME_ST)
        verb = draw(VERB_ST)
        pieces.append(("speech_tagged", sp, f"{name} {verb}."))
        if draw(st.booleans()):
            pieces.append(("narr_only", draw(narration_sentence(with_dialect=allow_dialect and draw(st.booleans()))), ""))
    return pieces


def render_passage(pieces, opener: str, closer: str):
    paras = []
    speeches = []
    rows = []
    for kind, content, extra in pieces:
        if kind == "speech_tagged":
            paras.append(f"{opener}{content}{closer} {extra}")
            speeches.append(content)
            rows.append({"type": "SPOKEN", "text": content})
            rows.append({"type": "NARRATOR", "text": extra})
        elif kind == "narr_only":
            paras.append(content)
            rows.append({"type": "NARRATOR", "text": content})
        elif kind == "sign_in_narr":
            lead = f"Over the pier {extra} read the painted sign,"
            tail = "in faded blue paint."
            paras.append(f"{lead} {opener}{content}{closer} {tail}")
            rows.append({"type": "NARRATOR", "text": lead})
            rows.append({"type": "NARRATOR", "text": content})
            rows.append({"type": "NARRATOR", "text": tail})
    return "\n\n".join(paras), speeches, rows


@st.composite
def q5_dialect_passage(draw):
    sname, o, c = draw(st.sampled_from([("curly", "“", "”"), ("straight", '"', '"')]))
    n_speeches = draw(st.integers(5, 7))
    paras = []
    speeches = []
    for _ in range(n_speeches):
        d1, d2, d3 = draw(DIALECT_ST), draw(DIALECT_ST), draw(DIALECT_ST)
        w1, w2, w3 = draw(WORD_ST), draw(WORD_ST), draw(WORD_ST)
        name, verb = draw(NAME_ST), draw(VERB_ST)
        sp = f"{w1.capitalize()} {d1} near the {w2} {d2}."
        narr = f"{d1} {name} {verb} about the {d2} {w3} from the {d3}."
        paras.append(f"{o}{sp}{c} {narr}")
        speeches.append(sp)
        if draw(st.booleans()):
            d4, d5 = draw(DIALECT_ST), draw(DIALECT_ST)
            paras.append(f"{d4} the {draw(WORD_ST)} {d5} stayed quiet all night.")
    return sname, "\n\n".join(paras), speeches


@st.composite
def q6_double_multiparagraph_case(draw):
    sname, o, c = draw(DOUBLE_STYLE_ST)
    n_paras = draw(st.integers(1, 5))
    speaker = draw(NAME_ST)
    other = draw(st.sampled_from([n for n in FIRST_NAMES if n != speaker]))
    verb = draw(VERB_ST)

    paras = []
    entries = []
    for _ in range(5):
        w1, w2 = draw(WORD_ST), draw(WORD_ST)
        sp = f"{w1.capitalize()} {w2} now."
        tag = f"{other} {verb}."
        paras.append(f"{o}{sp}{c} {tag}")
        entries.append({"speaker": other.upper(), "text": sp})
        entries.append({"speaker": "NARRATOR", "text": tag})

    mp_texts = []
    for idx in range(n_paras):
        ws = draw(st.lists(WORD_ST, min_size=4, max_size=7))
        ws[0] = ws[0].capitalize()
        mp_texts.append(" ".join(ws) + ("." if idx < n_paras - 1 else ","))
    for idx, sent in enumerate(mp_texts):
        if idx < n_paras - 1:
            paras.append(f"{o}{sent}")
        else:
            paras.append(f"{o}{sent}{c} {speaker} {verb}.")
    mp_start_idx = len(entries)
    for sent in mp_texts:
        entries.append({"speaker": speaker.upper(), "text": sent})
    entries.append({"speaker": "NARRATOR", "text": f"{speaker} {verb}."})
    closing_narr = f"{other} closed the {draw(WORD_ST)}."
    paras.append(closing_narr)
    entries.append({"speaker": "NARRATOR", "text": closing_narr})
    return sname, n_paras, speaker.upper(), "\n\n".join(paras), entries, mp_start_idx, mp_texts


@st.composite
def q7_clean_gate_case(draw):
    """Double-mark passages without cross-role substring overlap (overlap is pinned by #3938)."""
    sname, o, c = draw(DOUBLE_STYLE_ST)
    use_dialect = draw(st.booleans())
    pieces = draw(abstract_passage(min_speeches=3, max_speeches=5, allow_dialect=use_dialect))
    source, _speeches, rows = render_passage(pieces, o, c)
    all_narr_lower = " ".join(r["text"].lower() for r in rows if r["type"] == "NARRATOR")
    all_sp_lower = " ".join(r["text"].lower() for r in rows if r["type"] == "SPOKEN")
    speech_indices = [
        i for i, r in enumerate(rows)
        if r["type"] == "SPOKEN" and r["text"].lower().rstrip(".!?,") not in all_narr_lower
    ]
    narr_indices = [
        i for i, r in enumerate(rows)
        if r["type"] == "NARRATOR" and r["text"].lower().rstrip(".!?,") not in all_sp_lower
    ]
    if not speech_indices or not narr_indices:
        rows = [
            {"type": "SPOKEN", "text": "Unique lantern quay."},
            {"type": "NARRATOR", "text": "Clara said."},
            {"type": "SPOKEN", "text": "Steady harbor bridge."},
            {"type": "NARRATOR", "text": "Arthur replied."},
        ]
        source = f"{o}{rows[0]['text']}{c} {rows[1]['text']}\n\n{o}{rows[2]['text']}{c} {rows[3]['text']}"
        speech_indices, narr_indices = [0], [1]
    return sname, source, rows, draw(st.sampled_from(speech_indices)), draw(st.sampled_from(narr_indices))


class QuotesAndSpansRuleTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        """Every property test in this module stays on the shared CI profile."""
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(16, len(configured), sorted(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @every_kind(dash_line_cases, DASH_LINE_KINDS)
    def test_r19_split_dash_line_exact_speech_and_translation_invariance(self, case):
        """If this breaks, European dash-style dialogue is read by the narrator or cut at the wrong character offset.

        Promise: app/dialogue_spans.py:3382-3393.
        """
        kind, prefix, body, suffix, expected_speeches = case
        parts0, amb0 = ds.split_dash_line(body, 0, len(body))
        full = prefix + body + suffix
        start = len(prefix)
        end = start + len(body)
        parts1, amb1 = ds.split_dash_line(full, start, end)

        self.assertEqual(amb0, amb1)
        self.assertEqual([(t, s + start, e + start) for t, s, e in parts0], parts1)
        prev_e = 0
        for tag, s, e in parts0:
            self.assertIn(tag, ("SPOKEN", "NARRATOR"))
            self.assertGreaterEqual(s, prev_e)
            self.assertLess(s, e)
            self.assertLessEqual(e, len(body))
            self.assertTrue(body[s:e].strip())
            prev_e = e
        self.assertTrue(len(parts0) >= 1)
        self.assertEqual("SPOKEN", parts0[0][0])

        got_speeches = [body[s:e].strip() for tag, s, e in parts0 if tag == "SPOKEN"]
        if kind in ("plain_speech", "with_tag", "multi_break"):
            self.assertEqual(expected_speeches, got_speeches, (kind, body, parts0))
        elif kind == "french_incise":
            self.assertTrue(got_speeches in (expected_speeches, [body]), (kind, body, got_speeches))

    @given(span_fragment_cases())
    def test_r20_source_span_fragments_ordered_and_recover_words(self, case):
        """If this breaks, split fragments map to overlapping or wrong source offsets and misalign narration checks.

        Promise: app/dialogue_spans.py:4294-4329.
        """
        source_text, original_text, source_span, frags = case
        spans = ds.get_source_span_fragments(source_text, original_text, source_span, frags)
        self.assertEqual(len(frags), len(spans))
        prev_end = source_span[0]
        for frag, (s, e) in zip(frags, spans, strict=True):
            self.assertGreaterEqual(s, prev_end)
            self.assertLess(s, e)
            self.assertLessEqual(e, source_span[1])
            got_words = _WORD_RE.findall(source_text[s:e].replace("\xad", ""))
            self.assertEqual(_WORD_RE.findall(frag), got_words)
            prev_end = e
        if len(frags) > 1:  # a comma where the text has a gap is no part of either fragment
            glued = f"{frags[0]},{' '.join(frags[1:])}"
            with self.assertRaises(ds.SourceSpanError):
                ds.get_source_span_fragments(glued, glued, [0, len(glued)], [frags[0], " ".join(frags[1:])])

    @given(match_position_cases())
    def test_r21_source_match_positions_exact_complete_and_independent(self, case):
        """If this breaks, repeated or overlapping lines match the wrong place in the book and swap speech/narration roles.

        Promise: app/dialogue_spans.py:4332-4370.
        """
        source, needles, extra = case
        res = ds.get_source_match_positions(source, needles)
        res_with_extra = ds.get_source_match_positions(source, list(needles) + [extra])
        for needle in set(needles):
            positions = res.get(needle, [])
            self.assertEqual(sorted(set(positions)), positions)
            for pos in positions:
                self.assertEqual(needle, source[pos:pos + len(needle)])
            self.assertEqual(positions, res_with_extra.get(needle, []))
            expected = []
            cursor = 0
            while True:
                idx = source.find(needle, cursor)
                if idx < 0:
                    break
                expected.append(idx)
                cursor = idx + 1
            self.assertEqual(expected, positions)

    @every_kind(mark_entries_cases, MARK_ENTRIES_KINDS)
    def test_r22_mark_entries_exact_speech_text_pure_and_apply_source_speakers(self, case):
        """If this breaks, script lines are mapped to the wrong speech/narration role or printed speaker labels are ignored.

        Promise: app/dialogue_spans.py:4377-4511,4541-4544,4648-4668.
        """
        mode, source, entries, conv, speaker_names, expected_spoken = case
        before = copy.deepcopy(entries)
        marked = ds.mark_entries(entries, source, convention=conv, speaker_names=speaker_names)
        self.assertEqual(before, entries)
        self.assertEqual(len(entries), len(marked))
        self.assertEqual([e["text"] for e in entries], [e["text"] for e in marked])

        prev_start = -1
        for row, exp_sp in zip(marked, expected_spoken, strict=True):
            if exp_sp is None:
                self.assertNotIn("spoken", row)
                self.assertIsNone(ds.get_source_narration(row))
            else:
                self.assertIn("source_span", row, (mode, source, row))
                s, e = row["source_span"]
                self.assertGreaterEqual(s, 0)
                self.assertLess(s, e)
                self.assertLessEqual(e, len(source))
                self.assertGreaterEqual(s, prev_start)
                prev_start = s
                self.assertEqual(row["text"], source[s:e])
                self.assertEqual(exp_sp, row.get("spoken"), (mode, source, row))
                self.assertEqual(not exp_sp, ds.get_source_narration(row))

        marked_before = copy.deepcopy(marked)
        applied, changes = ds.apply_source_speakers(marked)
        self.assertEqual(marked_before, marked)
        applied2, changes2 = ds.apply_source_speakers(applied)
        self.assertEqual(applied, applied2)
        self.assertEqual([], changes2)
        for orig, after in zip(marked, applied, strict=True):
            if "source_speaker" not in orig:
                self.assertEqual(orig["speaker"], after["speaker"])
        if mode == "printed_labels":
            self.assertEqual(len(entries), len(changes))
            self.assertEqual({speaker_names[0]}, {row["speaker"] for row in applied})

    def test_r23_fixed_german_polish_examples(self):
        """If this breaks, German inch marks close a speech early or Polish quotes misread a closing mark.

        Promise: app/dialogue_spans.py:1105-1512.
        """
        self.assertEqual((set(), set(), set()), ds.classify_german_high_marks('Ein 6“ Brett.“'))
        inch_text = '„Ein 6“ Brett.“'
        _closes, _opens, inches = ds.classify_german_high_marks(inch_text)
        self.assertIn(inch_text.index("“"), inches)
        broken_text = '„Ein 6“ sagte er. Komm“'
        _, _, b_inches = ds.classify_german_high_marks(broken_text)
        self.assertNotIn(broken_text.index("“"), b_inches)
        polish = '„Tak” odparł. „Witaj” powiedział. „Zostań 6“.”'
        self.assertTrue(ds.low_high_closes_with_polish_quote(polish))
        self.assertFalse(ds.digit_ended_german_speech_closes(polish, polish.index("“")))

    @given(
        st.integers(1, 999),
        WORD_ST,
        WORD_ST,
        st.sampled_from([".", "!", "?", "…"]),
        st.lists(WORD_ST, min_size=4, max_size=6),
    )
    def test_r23_german_high_marks_and_other_speech_drawn(self, num, noun, tail_word, punct, extra_words):
        """If this breaks, German inch marks cut off dialogue mid-sentence or other-speech spans cross blank lines.

        Promise: app/dialogue_spans.py:1105-1512,4241-4249.
        """
        no_low = f"Ein {num}“ {noun}.“"
        self.assertEqual((set(), set(), set()), ds.classify_german_high_marks(no_low))
        inch_text = f"„Ein {num}“ {noun}.“"
        inch_pos = inch_text.index("“")
        closes, opens, inches = ds.classify_german_high_marks(inch_text)
        for pos in closes | opens | inches:
            self.assertEqual("“", inch_text[pos])
        self.assertIn(inch_pos, inches, (inch_text, closes, opens, inches))

        broken_text = f"„Ein {num}“ sagte er{punct} {tail_word.capitalize()}“"
        broken_pos = broken_text.index("“")
        b_closes, b_opens, b_inches = ds.classify_german_high_marks(broken_text)
        for pos in b_closes | b_opens | b_inches:
            self.assertEqual("“", broken_text[pos])
        self.assertNotIn(broken_pos, b_inches, (broken_text, b_closes, b_opens, b_inches))

        mixed_text = (
            f"“{extra_words[0].capitalize()} {extra_words[1]}.”\n\n"
            f"— {extra_words[2].capitalize()} {extra_words[3]}.\n\n"
            f"«{extra_words[0].capitalize()} {extra_words[2]}»\n\n"
            f"“Unclosed {extra_words[1]}\n\nPlain {extra_words[3]}."
        )
        self.assertEqual([], ds.get_other_speech_spans(mixed_text, None))
        for conv in ("paired_quotes", "dash_lines"):
            other = ds.get_other_speech_spans(mixed_text, conv)
            self.assertTrue(len(other) >= 1, (conv, mixed_text, other))
            for s, e in other:
                self.assertGreaterEqual(s, 0)
                self.assertLess(s, e)
                self.assertLessEqual(e, len(mixed_text))
                self.assertIsNone(ds.BLANK_LINE.search(mixed_text[s:e]), (mixed_text, (s, e)))

    @given(DOUBLE_STYLE_ST, abstract_passage(min_speeches=5, max_speeches=7, allow_dialect=True))
    def test_q1_every_speech_is_exact_whole_speech(self, style, pieces):
        """If this breaks, the narrator reads a character's quoted speech or cuts a speech into broken pieces.

        Promise: app/dialogue_spans.py:3480-3524; app/pass_quality.py:1928-1955.
        """
        sname, o, c = style
        text, expected_speeches, _ = render_passage(pieces, o, c)
        _assert_q1_speeches_exact(self, expected_speeches, _spoken_from_dialogue_spans(text), label=f"ds/{sname}")
        _assert_q1_speeches_exact(self, expected_speeches, _spoken_from_pass_quality(text), label=f"pq/{sname}")

    def test_q1_anti_triviality_empty_detector_fails(self):
        """Proves Q1 rejects a detector that leaves all dialogue as narration."""
        expected = ["Come inside now.", "Wait by the pier."]
        with self.assertRaises(AssertionError):
            _assert_q1_speeches_exact(self, expected, [], label="empty_stub")
        self.assertEqual({"missed": 2, "false": 0, "split": 0, "merged": 0}, classify_speech_errors(expected, []))

    @given(abstract_passage(min_speeches=5, max_speeches=7, allow_dialect=False))
    def test_q2_quote_styles_agree_and_british_single_matches(self, pieces):
        """If this breaks, a book formatted with guillemets, corner marks, straight, curly, or British single quotes loses speeches.

        Promise: app/dialogue_spans.py:2845-2861,3480-3524; app/pass_quality.py:1090-1105.
        """
        ref_ds = None
        ref_pq = None
        for sname, o, c in DOUBLE_STYLES:
            text, expected, _ = render_passage(pieces, o, c)
            got_ds = _spoken_from_dialogue_spans(text)
            got_pq = _spoken_from_pass_quality(text)
            self.assertEqual(expected, got_ds, f"dialogue_spans/{sname}")
            self.assertEqual(expected, got_pq, f"pass_quality/{sname}")
            if ref_ds is None:
                ref_ds, ref_pq = got_ds, got_pq
            else:
                self.assertEqual(ref_ds, got_ds)
                self.assertEqual(ref_pq, got_pq)

        _, so, sc = BRITISH_SINGLE_STYLE
        single_text, expected_single, _ = render_passage(pieces, so, sc)
        raw_single_spans = pq.get_single_quoted_speech_spans(single_text)
        got_single = [single_text[cs:ce] for _op, cs, ce, _cl in raw_single_spans]
        self.assertEqual(expected_single, got_single)

    @given(
        DOUBLE_STYLE_ST,
        abstract_passage(min_speeches=5, max_speeches=6, allow_dialect=True),
        narration_sentence(with_dialect=True),
        narration_sentence(with_dialect=False),
    )
    def test_q3_unmarked_narration_before_or_after_changes_nothing(self, style, pieces, pre_narr, post_narr):
        """If this breaks, adding plain narration before or after a scene alters which lines are spoken dialogue.

        Promise: locality of dialogue_spans.spoken_spans and pass_quality.analyze_outer_quote_regions.
        """
        _sname, o, c = style
        base, _expected, _ = render_passage(pieces, o, c)
        with_pre = f"{pre_narr}\n\n{base}"
        with_post = f"{base}\n\n{post_narr}"
        shift = len(pre_narr) + 2

        base_spans = ds.spoken_spans(base)
        self.assertEqual([(s + shift, e + shift) for s, e in base_spans], ds.spoken_spans(with_pre))
        self.assertEqual(base_spans, ds.spoken_spans(with_post))

        base_pq = _spoken_from_pass_quality(base)
        self.assertEqual(base_pq, _spoken_from_pass_quality(with_pre))
        self.assertEqual(base_pq, _spoken_from_pass_quality(with_post))

    @given(
        DOUBLE_STYLE_ST,
        abstract_passage(min_speeches=5, max_speeches=6, allow_dialect=True),
        narration_sentence(with_dialect=True),
        abstract_passage(min_speeches=5, max_speeches=6, allow_dialect=True),
    )
    def test_q4_passage_a_narration_passage_b_concatenates_speeches(self, style, pieces_a, mid_narr, pieces_b):
        """If this breaks, joining two scenes with narration drops or corrupts speeches in one of the scenes.

        Promise: compositionality of dialogue_spans.spoken_spans and pass_quality.analyze_outer_quote_regions.
        """
        _sname, o, c = style
        text_a, exp_a, _ = render_passage(pieces_a, o, c)
        text_b, exp_b, _ = render_passage(pieces_b, o, c)
        joined = f"{text_a}\n\n{mid_narr}\n\n{text_b}"

        self.assertEqual(
            _spoken_from_dialogue_spans(text_a) + _spoken_from_dialogue_spans(text_b),
            _spoken_from_dialogue_spans(joined),
        )
        self.assertEqual(
            _spoken_from_pass_quality(text_a) + _spoken_from_pass_quality(text_b),
            _spoken_from_pass_quality(joined),
        )
        self.assertEqual(exp_a + exp_b, _spoken_from_dialogue_spans(joined))

    @given(q5_dialect_passage())
    def test_q5_dialect_apostrophes_never_open_or_close_double_mark_speech(self, case):
        """If this breaks, dialect apostrophes like 'em or dogs' invert speech and narration across the rest of a scene.

        Promise: app/pass_quality.py:84-101,165-196; app/dialogue_spans.py:841,3749-3759.
        """
        _sname, text, expected = case
        self.assertEqual(expected, _spoken_from_dialogue_spans(text))
        self.assertEqual(expected, _spoken_from_pass_quality(text, auto_quote_roles=False))
        self.assertEqual(expected, _spoken_from_pass_quality(text, auto_quote_roles=True))

    @given(q6_double_multiparagraph_case())
    def test_q6_multiparagraph_speech_stays_with_one_speaker(self, case):
        """If this breaks, a character's multi-paragraph speech changes voice partway through.

        Promise: app/dialogue_spans.py:870-874,925-935.
        """
        sname, n_paras, speaker, text, entries, mp_start, mp_texts = case
        res = ds.apply_dialogue_map(entries, text)
        self.assertEqual("paired_quotes", res["convention"])
        mapped = res["entries"]
        for offset in range(n_paras):
            row = mapped[mp_start + offset]
            self.assertTrue(row.get("spoken"), (sname, n_paras, offset, row))
            self.assertEqual(speaker, row["speaker"], (sname, n_paras, offset, row))
        pq_spoken = _spoken_from_pass_quality(text, auto_quote_roles=False)
        for sent in mp_texts:
            self.assertTrue(any(sent in chunk for chunk in pq_spoken), (sname, n_paras, sent, pq_spoken))

    @known_bug('quote_region_misclassified')  # Open bug #3784 (fixed on fix/3784-3786-2928-auto-quotes): British single-quoted long (>500-char) or multi-paragraph speech forced to narration
    @given(WORD_ST, WORD_ST, WORD_ST, WORD_ST, NAME_ST, VERB_ST)
    @example("harbor", "lantern", "bridge", "corridor", "Clara", "said")
    def test_q6_british_single_long_speech_issue_3784(self, w1, w2, w3, w4, speaker, verb):
        """If this breaks, a British single-quoted speech over 500 characters or spanning paragraphs switches to the narrator voice (#3784).

        Promise: app/pass_quality.py (`iter_chunk_quote_analyses`, `validate_segment_quality`).
        """
        sentence = f"I walked past the {w1} and saw the {w2} near the {w3} pier."
        long_speech = " ".join([sentence] * 11)
        self.assertGreater(len(long_speech), 500)
        long_source = f"‘Good morning,’ {verb} {speaker}.\n\n‘{long_speech}’ Arthur asked."
        long_reply = [
            {"type": "SPOKEN", "text": "Good morning,"},
            {"type": "NARRATOR", "text": f"{verb} {speaker}."},
            {"type": "SPOKEN", "text": long_speech},
            {"type": "NARRATOR", "text": "Arthur asked."},
        ]
        long_analysis = next(pq.iter_chunk_quote_analyses([long_source]))
        long_rep = pq.validate_segment_quality(long_source, long_reply, quote_analysis=long_analysis, auto_quote_roles=True)
        self.assertTrue(long_rep["passed"], long_rep.get("findings"))

        p0 = f"‘{w1.capitalize()} {w2} now.’ Arthur asked."
        s1 = f"{w3.capitalize()} {w4} stood by the pier."
        s2 = f"{w2.capitalize()} {w1} waited near the ferry,"
        mp_source = f"{p0}\n\n‘{s1}\n\n‘{s2}’ {speaker} {verb}."
        mp_reply = [
            {"type": "SPOKEN", "text": f"{w1.capitalize()} {w2} now."},
            {"type": "NARRATOR", "text": "Arthur asked."},
            {"type": "SPOKEN", "text": s1},
            {"type": "SPOKEN", "text": s2},
            {"type": "NARRATOR", "text": f"{speaker} {verb}."},
        ]
        mp_analysis = next(pq.iter_chunk_quote_analyses([mp_source]))
        mp_rep = pq.validate_segment_quality(mp_source, mp_reply, quote_analysis=mp_analysis, auto_quote_roles=True)
        self.assertTrue(mp_rep["passed"], mp_rep.get("findings"))

    @given(q7_clean_gate_case())
    def test_q7_pass_quality_accepts_right_reply_and_refuses_single_flip(self, case):
        """If this breaks, Step 1 either rejects a valid segmentation or lets a mislabelled speech slip through to the wrong voice.

        Promise: app/pass_quality.py:9026-9255.
        """
        sname, source, right_reply, s_idx, n_idx = case

        def gate(src, reply):
            analysis = next(pq.iter_chunk_quote_analyses([src]))
            return pq.validate_segment_quality(src, reply, quote_analysis=analysis, auto_quote_roles=True)

        _assert_q7_gate(self, gate, source, right_reply, s_idx, n_idx, label=sname)

    def test_q7_anti_triviality_refuse_all_gate_fails(self):
        """Proves Q7 rejects a gate that blindly refuses every model reply."""
        source = "“Wait by the pier.” Clara nodded."
        reply = [{"type": "SPOKEN", "text": "Wait by the pier."}, {"type": "NARRATOR", "text": "Clara nodded."}]

        def refuse_all(_src, _rep):
            return {"passed": False, "findings": [{"code": "always_refuse"}]}

        with self.assertRaises(AssertionError):
            _assert_q7_gate(self, refuse_all, source, reply, 0, 1, label="refuse_all_stub")

    @known_bug('quote_region_misclassified')  # Open bug #2928 (fixed on fix/3784-3786-2928-auto-quotes): sign beside comma forced to SPOKEN
    @given(DOUBLE_STYLE_ST, SIGN_ST, NAME_ST)
    @example(("curly", "“", "”"), "Harbor Ferry", "Clara")
    def test_q7_sign_beside_comma_in_narration_accepted_issue_2928(self, style, sign, name):
        """If this breaks, a painted sign or motto beside a comma in narration is read by a character instead of the narrator (#2928).

        Promise: app/pass_quality.py (fix/3784-3786-2928-auto-quotes #2928).
        """
        _sname, o, c = style
        lead = f"Over the pier {name} read the painted sign,"
        tail = "in faded blue paint."
        source = f"{o}Harbor lantern.{c} Arthur said.\n\n{lead} {o}{sign}{c} {tail}"
        reply = [
            {"type": "SPOKEN", "text": "Harbor lantern."},
            {"type": "NARRATOR", "text": "Arthur said."},
            {"type": "NARRATOR", "text": lead},
            {"type": "NARRATOR", "text": sign},
            {"type": "NARRATOR", "text": tail},
        ]
        analysis = next(pq.iter_chunk_quote_analyses([source]))
        rep = pq.validate_segment_quality(source, reply, quote_analysis=analysis, auto_quote_roles=True)
        self.assertTrue(rep["passed"], rep.get("findings"))

    @known_bug('was wrongly accepted')  # Open bug #3938: non-positional quote gate accepts flipped role when same words appear in other role
    @given(WORD_ST, WORD_ST)
    @example("wait", "here")
    def test_q7_repeated_words_flip_refused_issue_3938(self, w1, w2):
        """If this breaks, Step 1 accepts dialogue labelled as narration when nearby narration repeats the same words (#3938).

        Promise: app/pass_quality.py:9026-9255.
        """
        phrase = f"{w1.capitalize()} {w2}."
        source = f"“{phrase}” Clara said.\n\nShe told him to {w1} {w2}.\n\n“Move on.” Arthur said."
        bad_reply = [
            {"type": "NARRATOR", "text": phrase},
            {"type": "NARRATOR", "text": "Clara said."},
            {"type": "NARRATOR", "text": f"She told him to {w1} {w2}."},
            {"type": "SPOKEN", "text": "Move on."},
            {"type": "NARRATOR", "text": "Arthur said."},
        ]
        rep = pq.validate_segment_quality(source, bad_reply)
        self.assertFalse(rep["passed"], "SPOKEN->NARRATOR flip with repeated words was wrongly accepted")

    @known_bug('!= None')  # Open bug #3914: "said José." before a full stop not matched to ASCII cast name JOSE
    @given(st.sampled_from([
        p for p in ACCENTED_PEOPLE
        if _strip_accents(p.first) != p.first
        and not any(c in p.first for c in ("Ł", "ł", "Ø", "ø", "İ", "ı", "ß", "-"))
    ]))
    @example(ACCENTED_PEOPLE[0])
    def test_issue_3914_accented_tag_name_before_full_stop_matches_ascii_cast(self, person):
        """If this breaks, a speaker tag like 'said José.' before a period misses cast member JOSE and accepts the wrong character (#3914).

        Promise: app/pass_quality.py (`get_attribution_tag_evidence`).
        """
        ascii_cast = _strip_accents(person.first).upper()
        source = f"“Yes,” said {person.first}."
        row = [{"type": "SPOKEN", "text": "Yes,"}]
        found = dict(pq.get_attribution_tag_evidence(row, source, {ascii_cast, "MIRA"}, {}))
        self.assertEqual(ascii_cast, found.get(0), (source, ascii_cast, found))


if __name__ == "__main__":
    unittest.main()
