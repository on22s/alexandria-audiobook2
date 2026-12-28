"""Hypothesis rules for spoken signs, ornaments, and dividers (#3831-#3834, #3877-#3881, #3926, #3934, #3935).

All inputs are synthetic across English, Chinese, and Japanese. Bounded and
deterministic in CI via ``tests.hypothesis_profile``.
"""
import sys
import unittest

from hypothesis import example, given, settings, strategies as st

import epub_readaloud as er
import project
import scene_breaks
import speech_policy as sp
import speech_text as stext
from tests import hypothesis_profile

EN_PARAS = st.sampled_from((
    "He left the hall.",
    "She stayed by the window.",
    "The lantern flickered once.",
    "They walked along the road.",
))
ZH_PARAS = st.sampled_from((
    "他离开了大厅。",
    "她留在窗边。",
    "那是一九○三年的事。",
    "哈利 · 波特笑了。",
))
JA_PARAS = st.sampled_from((
    "彼は静かに去った。",
    "彼女は窓辺に残った。",
    "彼は一九○三年に生まれた。",
    "三○一号室で待っている。",
))
ANY_PARA = st.one_of(EN_PARAS, ZH_PARAS, JA_PARAS)
CJK_WORDS = ("牛乳", "パン")
WORDS = st.sampled_from(("Milk", "Eggs", "Bread", "He drank", "the milk", "and left.", "3 lamps", *CJK_WORDS, "молоко", "“No”", "the end"))

ORNAMENT_LINES = st.sampled_from((
    "———", "—————", "--------", "- - -", "–––",
    "＊\u3000＊\u3000＊", "※", "⁂", "・・・", "❦", "✦ ✦ ✦", "◎", "▼",
    "═══════", "~~~~", "～～～～",
    "――☆――", "♥ ◆ ♥", "☆─☆─☆", "☆・☆ ─",
    "*:･ﾟ✧*:･ﾟ✧", "*｡ﾟ*", "*｡ﾞ*",
    "⭐⭐⭐", "❤️❤️❤️", "❤❤❤", "♥♥♥",
    "* * *", "──────", "◆ ◆ ◆", "🐉 🐉 🐉",
))

INLINE_SENTENCES = st.sampled_from((
    "Mr. *** was old.",
    "M. *** était vieux.",
    "Mr. ─── was old.",
    "Agent ███ was here.",
    "哈利 · 波特笑了。",
    "5 * 3 = 15.",
    "He read _Emma! _ and left.",
    "“Wait! ─── No!” he said.",
    "「待って！ ─── だめだ！」と彼は言った。",
    "“How kind!” * he said.",
    "He read □⁉ Then he left.",
    "He read □؟ Then he left.",
    "He read □। Then he left.",
    "（○○と○○）",
    "[██████ was killed by ██]",
    "(____ is the capital of ____)",
    "⚔️ The Storm ⚔️",
    "A 🧙‍♂️ walked.",
    "♪ ♪ La la ♪ ♪",
    "♫ ♪ らら ♪ ♫",
))


@st.composite
def generated_inline_sentences(draw):
    lang = draw(st.sampled_from(("en", "zh", "ja")))
    if lang == "en":
        w1 = draw(st.text(st.sampled_from("abcdefghijklmnopqrstuvwxyz"), min_size=2, max_size=8))
        w2 = draw(st.text(st.sampled_from("abcdefghijklmnopqrstuvwxyz"), min_size=2, max_size=8))
        num1 = draw(st.integers(1, 99))
        num2 = draw(st.integers(1, 99))
        template = draw(st.sampled_from((
            f"Mr. *** {w1} {w2}.",
            f"Agent ███ {w1} {w2}.",
            f"{num1} * {num2} = {num1 * num2}.",
            f"He read _{w1.capitalize()}! _ and {w2}.",
            f"“{w1.capitalize()}! ─── {w2.capitalize()}!” he said.",
            f"“{w1.capitalize()}!” * {w2} said.",
            f"He read □⁉ Then {w1} {w2}.",
            f"♪ ♪ {w1} {w2} ♪ ♪",
            f"A 🧙‍♂️ {w1} {w2}.",
            f"⚔️ {w1.capitalize()} {w2} ⚔️",
        )))
        return template
    if lang == "zh":
        a = draw(st.sampled_from(("哈利", "林峰", "陈明")))
        b = draw(st.sampled_from(("波特", "长安", "北方")))
        return draw(st.sampled_from((
            f"{a} · {b}笑了。",
            f"他读了□。{a}和{b}走了。",
            f"♪ ♪ {a}{b} ♪ ♪",
        )))
    w = draw(st.sampled_from(("東京", "京都", "花子", "太郎")))
    return draw(st.sampled_from((
        f"（○○と{w}）",
        f"「待って！ ─── {w}！」と言った。",
        f"♪\u3000♪ {w} ♪\u3000♪",
    )))


@st.composite
def generated_ornament_lines(draw):
    kind = draw(st.sampled_from(("fixed", "dashes", "named", "emoji", "repeat")))
    if kind == "fixed":
        return draw(ORNAMENT_LINES)
    if kind == "dashes":
        ch = draw(st.sampled_from(("—", "–", "-")))
        sep = draw(st.sampled_from(("", " ")))
        return sep.join([ch] * draw(st.integers(3, 6)))
    if kind == "named":
        ch = draw(st.sampled_from(("＊", "※", "⁂", "❦", "✦", "◎", "▼", "═", "☆", "♥")))
        sep = draw(st.sampled_from(("", " ", "\u3000")))
        return sep.join([ch] * draw(st.integers(1, 4)))
    if kind == "emoji":
        ch = draw(st.sampled_from(("⭐", "❤", "❤️", "✨", "♥", "♥️")))
        sep = draw(st.sampled_from(("", " ")))
        return sep.join([ch] * draw(st.integers(2, 4)))
    ch = draw(st.sampled_from(("・", "~", "～")))
    return ch * draw(st.integers(3, 6))


def _speakable_alnum(text):
    return [ch for ch in text if ch.isalnum() and ch not in "ﾞﾟ"]


class SpokenSignPropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(5, len(configured))
        for name, active in configured.items():
            self.assertIs(settings.default, active, name)

    @example(sentence="Mr. *** was old.")
    @example(sentence="Agent ███ was here.")
    @example(sentence="哈利 · 波特笑了。")
    @example(sentence="5 * 3 = 15.")
    @example(sentence="♪ ♪ La la ♪ ♪")
    @example(sentence="A 🧙‍♂️ walked.")
    @given(sentence=st.one_of(INLINE_SENTENCES, generated_inline_sentences()))
    def test_no_letter_or_digit_is_lost_or_added(self, sentence):
        """Real inline-sign preparation preserves every speakable letter and digit."""
        inlined = sp.get_inline_sign_text(sentence)
        spoken = stext.normalize_for_speech(sentence)
        expected = _speakable_alnum(sentence)
        self.assertEqual(expected, _speakable_alnum(inlined), sentence)
        self.assertEqual(expected, _speakable_alnum(spoken), sentence)
        self.assertNotIn("\ufe0e", spoken)
        self.assertNotIn("\ufe0f", spoken)
        self.assertNotIn("\u200d", spoken)

    @example(ornament="———")
    @example(ornament="＊\u3000＊\u3000＊")
    @example(ornament="――☆――")
    @example(ornament="♥ ◆ ♥")
    @example(ornament="*:･ﾟ✧*:･ﾟ✧")
    @example(ornament="⭐⭐⭐")
    @example(ornament="❤️❤️❤️")
    @example(ornament="~~~~")
    @given(ornament=generated_ornament_lines())
    def test_ornament_row_alone_gives_only_a_pause(self, ornament):
        """A standalone row of ornaments is recognized as a divider and produces no spoken words."""
        self.assertTrue(scene_breaks.is_scene_break_ornament(ornament), ornament)
        self.assertEqual([], er.get_spoken_words(ornament), ornament)
        self.assertEqual([], project.get_speakable_entries([{"speaker": "NARRATOR", "text": ornament}]), ornament)

    @example(p1="He left the hall.", ornament="――☆――", p2="She stayed by the window.")
    @example(p1="他离开了大厅。", ornament="＊\u3000＊\u3000＊", p2="那是一九○三年的事。")
    @example(p1="彼は静かに去った。", ornament="*:･ﾟ✧*:･ﾟ✧", p2="彼は一九○三年に生まれた。")
    @example(p1="He left the hall.", ornament="❤️❤️❤️", p2="She stayed by the window.")
    @example(p1="He left the hall.", ornament="~~~~", p2="She stayed by the window.")
    @given(p1=ANY_PARA, ornament=generated_ornament_lines(), p2=ANY_PARA)
    def test_adding_a_divider_between_paragraphs_preserves_spoken_words_and_pauses(self, p1, ornament, p2):
        """Inserting any divider between two paragraphs adds a pause and never alters their words."""
        combined = f"{p1}\n\n{ornament}\n\n{p2}"
        self.assertEqual(
            er.get_spoken_words(p1) + er.get_spoken_words(p2),
            er.get_spoken_words(combined),
            (p1, ornament, p2),
        )
        chunks = project.group_into_chunks([{"speaker": "NARRATOR", "text": combined}])
        self.assertEqual(2, len(chunks), (combined, chunks))
        self.assertEqual(project.EXPLICIT_SILENCE_MS, chunks[0].get("pause_after"), chunks)
        self.assertIsNone(chunks[1].get("pause_after"), chunks)
        self.assertEqual(
            [er.get_spoken_words(p1), er.get_spoken_words(p2)],
            [er.get_spoken_words(chunk["text"]) for chunk in chunks],
        )

    @example(text="He left.\n\n――☆――\n\nShe stayed.")
    @example(text="那是一九○三年的事。")
    @example(text="I ❤️ you!")
    @example(text="♪ ♪ La la ♪ ♪")
    @example(text="Mr. *** was old.")
    @given(text=st.one_of(INLINE_SENTENCES, ORNAMENT_LINES, ANY_PARA, st.sampled_from(("I ❤️ you!", "I ♥️ you!"))))
    def test_same_text_twice_gives_same_result(self, text):
        """Inline-sign folding, normalization, delivery cues, and spacing are idempotent."""
        once_inline = sp.get_inline_sign_text(text)
        self.assertEqual(once_inline, sp.get_inline_sign_text(once_inline))
        once_spoken = stext.normalize_for_speech(text)
        self.assertEqual(once_spoken, stext.normalize_for_speech(once_spoken))
        cued, _ = sp.extract_delivery_cues(once_inline)
        self.assertEqual((cued, []), sp.extract_delivery_cues(cued))
        spaced, _ = sp.get_spoken_text_spacing(text)
        self.assertEqual((spaced, 0), sp.get_spoken_text_spacing(spaced))

    @example(before="Milk", sign="●", after="Eggs")
    @example(before="Home", sign="·", after="About")
    @example(before="牛乳", sign="·", after="牛乳")
    @example(before="牛乳", sign="·", after="パン")
    @example(before="牛乳", sign="·", after="Milk")
    @example(before="He drank", sign="―", after="and left.")
    @given(before=WORDS, sign=st.sampled_from("●○◆■□•·☆★♥▲※✦*_~|─—"), after=WORDS)
    def test_a_sign_between_words_is_read_as_before(self, before, sign, after):
        """Only a CJK name dot joins these word pairs under the current policy (#3833)."""
        text = f"{before} {sign} {after}"
        saved, current = (
            [(row["text"], row.get("pause_after"), stext.get_speech_normalization(row["text"], policy)["text"])
             for row in project.group_into_chunks([{"speaker": "NARRATOR", "text": text}], contextual_breaks=policy)]
            for policy in (sp.SIGNS_OF_3768, True))
        if sign == "·" and before in CJK_WORDS and after in CJK_WORDS:
            self.assertEqual([(before, 1000, f"{before}."), (after, None, f"{after}.")], saved)
            self.assertEqual([(f"{before} {after}", None, f"{before} {after}.")], current)
        else:
            self.assertEqual(saved, current)


if __name__ == "__main__":
    unittest.main()
