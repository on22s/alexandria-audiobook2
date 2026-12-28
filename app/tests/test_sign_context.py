"""A sign is read with the text around it: a drawn dash, an italic mark, a divider (#3768, #3793, #3794)."""
import copy
import itertools
import json
from pathlib import Path
import tempfile
import time
import unittest

from pydub import AudioSegment

import project
from epub_readaloud import get_spoken_words, map_spine_to_chunks
from project import EXPLICIT_SILENCE_MS, ProjectManager, group_into_chunks
from scene_breaks import is_scene_break_ornament
from speaker_traits import get_persona_state_chunk_indices
from speech_policy import SIGNS_OF_3768, SPEECH_BREAKS, get_inline_sign_text, get_scene_break_text, has_former_scene_break
from speech_text import get_speech_risks, normalize_for_speech
import stored_company_grouping
from tts import compute_timeline


def entry(text, **fields):
    return {"speaker": "NARRATOR", "instruct": "", "text": text, **fields}


def get_takes(text, **options):
    return [(row["text"], row.get("pause_after")) for row in group_into_chunks([entry(text)], **options)]


# (written, spoken). Each of these is one take. Before, the sign cut it and left a pause of a second.
DASHES = [
    ("It was─a lamp in the hall.", "It was—a lamp in the hall."),
    ("It was━a lamp in the hall.", "It was—a lamp in the hall."),
    ("It was――a lamp in the hall.", "It was—a lamp in the hall."),
    ("It was ─ a lamp in the hall.", "It was — a lamp in the hall."),
    ("It was──── a lamp in the hall.", "It was— a lamp in the hall."),
    ("It was ────a lamp in the hall.", "It was —a lamp in the hall."),
    ("“No──” she said.", "“No—” she said."),
    ("“─and then?” she said.", "“—and then?” she said."),
    # Speech between dashes ends like a sentence, or has a comma, a second dash or a quotation mark.
    ("―No, 3 lamps.―\nHe left.", "—No, 3 lamps.— He left."),
    ("──Wait, he said──\nHe left.", "—Wait, he said— He left."),
    ("──Wait!──\nHe left.", "—Wait!— He left."),
    ("── Wait. ──\nHe left.", "— Wait. — He left."),
    ("──Wait──, he said.\nHe left.", "—Wait—, he said. He left."),
    ("── Wait, he said──\nHe left.", "— Wait, he said— He left."),
    ("  ──Wait, he said ──\nHe left.", "—Wait, he said — He left."),
    ("──Wait──.\nHe left.", "—Wait—. He left."),
    ("Emma said ──wait──\nHe left.", "Emma said —wait— He left."),
    ("“──Wait──”\nHe left.", "“—Wait—” He left."),
    ("─ Insomma ─ disse lui ridendo ─\nHe left.", "— Insomma — disse lui ridendo — He left."),
    ("―No ―dijo él ―;\nHe left.", "—No —dijo él —; He left."),
    ("――一体、何が起きている――\n彼は笑った。", "—一体、何が起きている— 彼は笑った。"),
    ("── Chapter 3\nHe left.", "— Chapter 3 He left."),
    ("“You were──?” she said.", "“You were—?” she said."),
    ("He said it was──. Then he left.", "He said it was—. Then he left."),
    ("It was ───. Then he left.", "It was —. Then he left."),
    ("It was──… a lamp.", "It was—… a lamp."),
    ("The hall (dark─very dark) was empty.", "The hall (dark—very dark) was empty."),
    ("He left. ─ She stayed.", "He left. — She stayed."),
    ("He left. ── She stayed.", "He left. — She stayed."),
    ("He left. ─ ─ She stayed.", "He left. — — She stayed."),
    ("He left.──── She stayed.", "He left.— She stayed."),
    ("He left. ────She stayed.", "He left. —She stayed."),
    ("Il partit. ─── ! Elle resta.", "Il partit. — ! Elle resta."),
    ("Prince ─── is not at home.", "Prince — is not at home."),
    ("I ─── went home.", "I — went home."),
    ("Prince ─── Andrew is not at home.", "Prince — Andrew is not at home."),
    ("He stopped──\nThen he left.", "He stopped— Then he left."),
    ("Es war─eine Lampe. „Nein──“, sagte sie.", "Es war—eine Lampe. „Nein—“, sagte sie."),
    ("― Bonjour, dit-il.\n― Salut !", "— Bonjour, dit-il. — Salut !"),
    ("―No ―dijo él―. Mañana.", "—No —dijo él—. Mañana."),
    ("― Uno! Due! Tre! ―", "— Uno! Due! Tre! —"),
    ("―No, no ―\nHe left.", "—No, no — He left."),
    ("― Нет, ― сказала она. ― Завтра.", "— Нет, — сказала она. — Завтра."),
    ("彼は――いや、彼女は笑った。", "彼は—いや、彼女は笑った。"),
    ("――そうだ。彼は笑った。", "—そうだ。彼は笑った。"),
    ("他说──。她笑了。", "他说—。她笑了。"),
    ("그것은─램프였다. 그는 웃었다.", "그것은—램프였다. 그는 웃었다."),
]
SILENT_MARKS = [
    # The mark that closes italic text, #3794.
    ("He read _Emma!_ and left.", "He read _Emma! and left."),
    ("He read *Emma!* and left.", "He read *Emma! and left."),
    ("He read ***Emma!*** and left.", "He read ***Emma! and left."),
    ("He read ***Emma!*** Then he left.", "He read ***Emma! Then he left."),
    ("She wrote _The end._ He left.", "She wrote _The end. He left."),
    ("“_Come back!_” he said.", "“_Come back!” he said."),
    ("He said **_stop!_** and left.", "He said **_stop! and left."),
    ("He said _**stop!**_ and left.", "He said _**stop! and left."),
    ("**He said _stop!_** Then he left.", "**He said _stop! Then he left."),
    ("**He said *stop!*** Then he left.", "**He said *stop! Then he left."),
    ("***Stop _it_ now!*** Then he left.", "***Stop _it_ now! Then he left."),
    ("***“—Stop!”*** Then he left.", "“—Stop!” Then he left."),
    ("He said _“Come back!”_ and left.", "He said “Come back!” and left."),
    ("***“Come back!”*** he said.", "“Come back!” he said."),
    ("He read the _Times:_—it was old.", "He read the _Times:—it was old."),
    ("_He left at once!_\nShe stayed.", "_He left at once! She stayed."),
    ("Er rief „_Komm!_“ und ging.", "Er rief „_Komm!“ und ging."),
    ("Il lut _Viens !_ et partit.", "Il lut _Viens ! et partit."),
    # A mark that points to a note, or stands for a hidden name.
    ("“How kind of you,” * she said.", "“How kind of you,” she said."),
    ("On page thirty,* he stopped.", "On page thirty, he stopped."),
    ("The man from *** was old.", "The man from was old."),
    ("He said * “and then” softly.", "He said “and then” softly."),
    ("She sang “Home,”*** Emma said.", "She sang “Home,” Emma said."),
    ("Il cria « Viens » * ! Elle partit.", "Il cria « Viens » ! Elle partit."),
    # A sign before a stop or a closing mark, #3793.
    ("He read the last word □. Then he left.", "He read the last word. Then he left."),
    ("He read the last word□. Then he left.", "He read the last word. Then he left."),
    ("He read □, then he left.", "He read, then he left."),
    ("“He read □” she said.", "“He read” she said."),
    ("He read (the word □) and left.", "He read (the word) and left."),
    ("The end * * *. Then he left.", "The end. Then he left."),
    ("He smiled 😀😀. Then he left.", "He smiled. Then he left."),
    ("他读了那个□。她笑了。", "他读了那个。她笑了。"),
    # A sign inside a sentence that it touches.
    ("Jean·Luc came in.", "Jean Luc came in."),
    ("He read “No,”□_Go_ and left.", "He read “No,” _Go_ and left."),
    ("He smiled😀😀 and left.", "He smiled and left."),
    ("他读了那个□字。她笑了。", "他读了那个 字。她笑了。"),
    ("He chose “□ or nothing” and left.", "He chose “ or nothing” and left."),
]
# (written, takes). A pause of a second follows every take but the last, as before.
DIVIDERS = [
    *[(f"He left.\n\n{row}\n\nShe stayed.", ["He left.", "She stayed."]) for row in (
        "──────", "─", "――", "─ ─ ─", "* * *", "*", "***", "___", "◆", "■", "◆ ◆ ◆", "── ◆ ──", "🐉 🐉 🐉", "(* * *)", "[◆]",
        # A dash that touches another mark. The marks are part of the ornament.
        "──✦──", "――※――", "~────~", "┌──────┐", "♪──♪", "─・─・─", "<──────>", "=─=─=", "[──────]", "(── ✦ ──)", "«──»",
        ".──.──.", "――……――", "――！？", "“──”", "「――」", "（――）", "──🌙──", "*─*", "[***]", "…●…", "───────-", "──†──")],
    *[(f"He left. {row} She stayed.", ["He left.", "She stayed."]) for row in (
        "──────", "───", "─ ─ ─", "* * *", "*", "___", "◆", "•", "🐉 🐉 🐉")],
    ("He waited… ────── She stayed.", ["He waited…", "She stayed."]),
    ("“Go!” ────── She stayed.", ["“Go!”", "She stayed."]),
    ("_He left!_ ────── She stayed.", ["_He left!", "She stayed."]),
    ("He left.\n────── she stayed.", ["He left.", "she stayed."]),
    ("He left. ──────\nShe stayed.", ["He left.", "She stayed."]),
    ("The Gate ──────\nShe stayed.", ["The Gate", "She stayed."]),
    ("He left.*** She stayed.*** He slept.", ["He left.", "She stayed.", "He slept."]),
    ("He read *Emma*, then he left.*** She stayed.", ["He read *Emma*, then he left.", "She stayed."]),
    ("He read ***Emma***, then he left.*** She stayed.", ["He read ***Emma***, then he left.", "She stayed."]),
    ("She left.*** He stayed.*** Emma slept.", ["She left.", "He stayed.", "Emma slept."]),
    ("He left.___ She stayed.", ["He left.", "She stayed."]),
    ("He left.* * * She stayed.", ["He left.", "She stayed."]),
    ("He left. *** and then she slept.", ["He left.", "and then she slept."]),
    ("He left🐉🐉\nShe stayed.", ["He left", "She stayed."]),
    ("He left. ■She stayed.", ["He left.", "She stayed."]),
    ("He left.■ She stayed.", ["He left.", "She stayed."]),
    ("He left. ◆ “Come in,” she said.", ["He left.", "“Come in,” she said."]),
    ("Il partit. ◆ « Viens », dit-elle.", ["Il partit.", "« Viens », dit-elle."]),
    ("Er ging. ◆ »Komm«, sagte sie.", ["Er ging.", "»Komm«, sagte sie."]),
    ("He left. ◆ …and she stayed.", ["He left.", "…and she stayed."]),
    ("He left. ◆ … She stayed.", ["He left.", "… She stayed."]),
    ("彼は去った。◆彼女は残った。", ["彼は去った。", "彼女は残った。"]),
    ("Apples • Oranges • Pears", ["Apples", "Oranges", "Pears"]),
    ("First part ■ second part.", ["First part", "second part."]),
    # Ornament lines with ☆ or ♥ divide silently instead of speaking "star"/"heart" (#3877).
    ("He left.\n♥ ◆ ♥\nShe stayed.", ["He left.", "She stayed."]),
    ("He left.\n――☆――\nShe stayed.", ["He left.", "She stayed."]),
    ("He left.\n☆─☆\nShe stayed.", ["He left.", "She stayed."]),
    ("He left.\n☆・☆ ─\nShe stayed.", ["He left.", "She stayed."]),
    ("He left.\n― 3 ―\nShe stayed.", ["He left.", "3", "She stayed."]),
    ("He left.\n────The Gate────\nShe stayed.", ["He left.", "The Gate", "She stayed."]),
    ("彼は去った。\n――第三章――\n彼女は残った。", ["彼は去った。", "第三章", "彼女は残った。"]),
    ("第三章.\n――第三章―帰還――\n彼女は残った。", ["第三章.", "第三章—帰還", "彼女は残った。"]),
    *[(f"He left.\n{row}\nShe stayed.", ["He left.", title, "She stayed."]) for row, title in (
        ("―3―", "3"), ("─ ─ 3 ─ ─", "3"), ("──Prologue──", "Prologue"), ("─fin─", "fin"), ("──Chapter 3──", "Chapter 3"),
        ("──Chapter 3: The Gate──", "Chapter 3: The Gate"), ("──Chapter 3, The Gate──", "Chapter 3, The Gate"),
        ("──Part Two: The Gate──", "Part Two: The Gate"), ("── Rome, Italy ──", "Rome, Italy"),
        ("───Rome, Italy───", "Rome, Italy"), ("*──Prologue──*", "Prologue"), ("_──Prologue──_", "Prologue"),
        ("~──Prologue──~", "Prologue"), ("  ──Prologue──", "Prologue"), ("　――第三章――", "第三章"), ("――数日後――", "数日後"),
        ("――第三章、帰還――", "第三章、帰還"))],
    ("He left.\n[──Chapter 3──]\nShe stayed.", ["He left. [", "Chapter 3", "] She stayed."]),
    ("He left.\n✦──Prologue──✦\nShe stayed.", ["He left. ✦", "Prologue", "✦ She stayed."]),
]
UNTOUCHED = [
    "It was—a lamp in the hall.", "Use _hello_ softly.", "Use **hello** softly.", "Use snake_case and A*B.",
    "He smiled✨ and left.", "He read “Emma…” and left.", "彼は*本当？*と言った。",
]


class SignContextTests(unittest.TestCase):
    def test_a_drawn_dash_is_the_usual_dash(self):
        for text, spoken in DASHES:
            with self.subTest(text=text):
                self.assertEqual([(spoken, None)], get_takes(text))
                self.assertNotIn("list_or_table", get_speech_risks(text))

    def test_a_mark_that_belongs_to_a_sentence_leaves_no_pause(self):
        for text, spoken in SILENT_MARKS:
            with self.subTest(text=text):
                self.assertEqual([(spoken, None)], get_takes(text))

    def test_a_divider_is_still_a_scene_break(self):
        for text, takes in DIVIDERS:
            with self.subTest(text=text):
                pauses = [EXPLICIT_SILENCE_MS] * (len(takes) - 1) + [None]
                self.assertEqual(list(zip(takes, pauses, strict=True)), get_takes(text))

    def test_text_without_such_a_sign_is_untouched(self):
        for text in UNTOUCHED:
            with self.subTest(text=text):
                self.assertEqual([(text, None)], get_takes(text))
                self.assertEqual(text, get_scene_break_text(text))

    def test_todays_rule_is_the_default(self):
        row = entry("It was─a lamp. He slept.")
        parts, _ = project.split_on_unspeakable(row, EXPLICIT_SILENCE_MS)
        for rows in (parts, project.get_speakable_entries([row])):
            self.assertEqual(["It was—a lamp. He slept."], [part["text"] for part in rows])

    def test_the_text_for_the_voice_model_agrees_with_the_takes(self):
        """The render, the read-along and the preflight prepare text on their own."""
        for text, takes in [*[(text, [spoken]) for text, spoken in DASHES + SILENT_MARKS], *DIVIDERS]:
            with self.subTest(text=text):
                self.assertEqual([word for take in takes for word in get_spoken_words(take)], get_spoken_words(text))
                for take in takes:
                    self.assertEqual(normalize_for_speech(take), normalize_for_speech(normalize_for_speech(take)))
                if len(takes) == 1:
                    self.assertEqual(normalize_for_speech(takes[0]), normalize_for_speech(text).replace("\n", " "))

    def test_emoji_rows_make_no_list(self):
        self.assertEqual([], get_speech_risks("He smiled 😀😀 and waved 🐉🐉 at her."))
        self.assertEqual(["list_or_table"], get_speech_risks("Apples • Oranges • Pears"))

    def test_an_ornament_line_is_read_like_a_divider(self):
        for line in ("──────", "─", "* * *", "(* * *)", "[◆]", "— ◆ —", "“***”", "──✦──", "┌──────┐", "“──”", "――？"):
            self.assertTrue(is_scene_break_ornament(line), line)
        for line in ("─ 3 ─", "──Prologue──", "—", "…", "“…”"):
            self.assertFalse(is_scene_break_ornament(line), line)

    def test_every_sign_on_a_line_without_words_divides(self):
        """Any mark can stand beside the sign, and none of them reaches the voice model."""
        for sign, mark in itertools.product(SPEECH_BREAKS, "[（“「«<~=.…,!？・※❖|-—\\†"):
            for line in (f"{mark}{sign}{sign}{mark}", f"{mark} {sign} {mark}", f"{sign}{mark}{sign}"):
                self.assertEqual([("He left.", EXPLICIT_SILENCE_MS), ("She stayed.", None)],
                                 get_takes(f"He left.\n{line}\nShe stayed."), line)

    def test_a_title_between_signs_and_other_marks_keeps_its_pauses(self):
        for frame in ("[◆ {} ◆]", "【◆{}◆】", "(■ {} ■)", "~*~ {} ~*~", "~*~{}~*~", "-*- {} -*-", "[* {} *]", "☆·{}·☆", "=◇= {} =◇="):
            for title in ("Chapter 3", "The Gate", "第三章", "Who Am I?"):
                with self.subTest(frame=frame, title=title):
                    pauses = [pause for _, pause in get_takes(f"He left.\n{frame.format(title)}\nShe stayed.")]
                    self.assertEqual(2, pauses.count(EXPLICIT_SILENCE_MS))
        for text in ("(*“Emma”*)", "“●●さんと●●”", "(He pressed ■)", "_‘Emma’_", "～*Emma*～", "*…sigh…*"):
            with self.subTest(text=text):
                self.assertEqual([None], [pause for _, pause in get_takes(f"He left. {text} She stayed.")])
        self.assertEqual([None], [pause for _, pause in get_takes("He left.\n(*“Emma”*)\n*…sigh…*\nShe stayed.")])

    def test_every_mark_that_sets_a_star_off_makes_a_frame(self):
        frames = [f"*{sign}* {{}} *{sign}*" for sign in "-~～〜=+:|•─☆"]
        frames += ["[*] {} [*]", "(*) {} (*)", "{{*}} {} {{*}}", "<*> {} <*>", "【*】{}【*】", "—*— {} —*—", "–_– {} –_–", "* {} *", "◆ {} *"]
        for frame in frames:
            with self.subTest(frame=frame):
                pauses = [pause for _, pause in get_takes(f"He left.\n{frame.format('The Gate!')}\nShe stayed.")]
                self.assertLessEqual(2, pauses.count(EXPLICIT_SILENCE_MS))
                self.assertIsNone(pauses[-1])

    def test_emoji_and_arrows_make_a_frame(self):
        """⚔️ ends in U+FE0F, which draws it in color (#3880)."""
        for sign in ("⚔️", "⚔", "❤️", "⭐", "⭐️", "⏳", "→", "🌸"):
            for frame in (f"**{sign} {{}} {sign}**", f"_{sign}{{}}{sign}_"):
                title = frame.format("The Storm")
                with self.subTest(title=title):
                    before, middle, after = (get_takes(f"He left.\n{title}\nShe stayed.") + [None] * 2)[:3]
                    self.assertEqual([("He left.", EXPLICIT_SILENCE_MS), ("She stayed.", None)], [before, after])
                    self.assertEqual(EXPLICIT_SILENCE_MS, middle[1])
                    self.assertIn("The Storm", middle[0])  # The voice reads "→" as "right arrow", with and without a frame.
        for text in ("**⚔️ The Storm**", "**The Storm ⭐**", "*“Help me!” ❤️*", "*♪️ La la! ♪️*", "**The Storm️**", "*He left → she stayed.*"):
            with self.subTest(text=text):
                self.assertEqual([None], [pause for _, pause in get_takes(f"He left.\n{text}\nShe stayed.")])

    def test_an_ornament_with_stars_makes_a_frame(self):
        frames = [f"{sign}*{sign} {{}} {sign}*{sign}" for sign in "°^#/✿♥═・"] + [f"*{sign}* {{}} *{sign}*" for sign in ".^✿—–/"]
        frames += ["*.*.* {} *.*.*", "*.*{}*.*", "*...* {} *...*", "*. . .* {} *. . .*", "_._ {} _._", "*—*—* {} *—*—*", "**❖ {} ❖**",
                   "*♡{}♡*", "**═══ {} ═══**", "*.: {} :.*", "****“{}”****", "____[{}]____", "* * *“{}”* * *", "*** *“{}”* ***", "* *“{}”* *"]
        for frame in frames:
            with self.subTest(frame=frame):
                takes = get_takes(f"He left.\n{frame.format('The Gate')}\nShe stayed.")
                self.assertEqual([EXPLICIT_SILENCE_MS] * 2, [pause for _, pause in takes if pause])
                self.assertEqual("She stayed.", takes[-1][0][-11:])

    def test_a_row_of_stars_beside_italics_stays_a_scene_break(self):
        for text in ("He cried _No!_ * * * She left.", "He cried *No!* *** She left.", "_No!_ * * * _“Yes!”_", "*“No!”* * * * *“Yes!”*", "**“No!”** *** **“Yes!”**",
                     "He left. * * * *“Yes!”*", "_No!_ * * *\nShe left.", "He left.\n* * * _“Yes!”_"):
            with self.subTest(text=text):
                self.assertEqual([EXPLICIT_SILENCE_MS, None], [pause for _, pause in get_takes(text)])
        for text in ("He cried *No!* * She left.", "_No!_ * * She left.", "*“No!”* *“Yes!”*", "**“No!”** **“Yes!”**", "“No!” ***“Yes!”***", "“No!” ** *“Yes!”*"):
            with self.subTest(text=text):  # one or two marks beside the italics are no row
                self.assertEqual([None], [pause for _, pause in get_takes(text)])

    def test_quotation_marks_and_brackets_between_stars_open_italics(self):
        for text in ("*”_Emma!_”*", "*°_Emma!_*", "/*…Emma!…*/", "~*“Emma!”*~", "°*° Emma!*", "*Emma! °*°", "* *“Emma!”*", "__**“Emma!”**__", "***_“Emma!”_***", "*“_Emma!_”*", "_(“*Emma!*”)_", "**“*Emma!*”**", "*'_Emma!_'*", '*"_Emma!_"*', "(*(Emma!)*)", "[_[Emma!]_]", "<*<Emma!>*>",
                     "***“Emma!”***", "*♥ Emma!*", "*Emma! ♥*", "*.No!.*", "°*“Emma!”*", "*.*“Emma!”*", "*“Emma!”*.*", "****“Emma!”*", "*“Emma!”****", "*“Emma!” °*° No! °*°", "°*° Emma! °*° No!*"):
            with self.subTest(text=text):
                self.assertNotIn(EXPLICIT_SILENCE_MS, [pause for _, pause in get_takes(f"He left.\n{text}\nShe stayed.")])

    def test_every_sign_in_a_frame_is_left_out_of_the_title(self):
        for frame in ("*-* {} *-*", "─*─ {} ─*─", "◆─◆ {} ◆─◆"):
            with self.subTest(frame=frame):
                takes = get_takes(f"He left.\n{frame.format('The Gate')}\nShe stayed.")
                self.assertEqual(["He left.", "The Gate", "She stayed."], [take for take, _ in takes])
        self.assertEqual([("He left. [", EXPLICIT_SILENCE_MS), ("A B C", EXPLICIT_SILENCE_MS), ("] She stayed.", None)],
                         get_takes("He left.\n[◆ A·B·C ◆]\nShe stayed."))  # a sign inside the title is no divider

    def test_a_whole_line_in_italics_or_quotation_marks_leaves_no_pause(self):
        for text in ("*»Nein!«*", "_« Non ! »_", "_— Нет!_", "*– Nej!*", "*—No!—*", "*”Nej!”*", "*♪ La la! ♪*", "*$5!*", "*-5 Health!*", "*~No!*",
                     "*<No!>*", "*【停！】*", "(*´ω｀*)", "[• He said, *“No!”*]",
                     "“●●さんと●●”", "“○○ and ○○.”", "Jean·Luc met Anne·Marie", "(◆Emma and Jean·Luc)"):
            with self.subTest(text=text):
                self.assertEqual([None], [pause for _, pause in get_takes(f"He left.\n{text}\nShe stayed.")])
        for text in ("• He said, *“No!”*", "■ Status: *Poisoned!*", "* Strength *(+3)*", "*“No!”* ◆"):
            with self.subTest(text=text):  # the bullet or the ◆ divides, and the italic marks do not
                self.assertEqual([EXPLICIT_SILENCE_MS, None], [pause for _, pause in get_takes(f"He left.\n{text}\nShe stayed.")])

    def test_a_numbered_title_with_a_stop_keeps_its_pauses(self):
        for title in ("3.", "III.", "I.", "Chapter 3.", "CHAPTER III.", "第三章。", "第12章。", "第十二章。", "第一百〇三章。", "第千零一夜。", "第两百回。", "第兩百回。", "Глава 3."):
            for frame in ("──{}──", "― {} ―"):
                takes = get_takes(f"He left.\n{frame.format(title)}\nShe stayed.")
                self.assertEqual(["He left.", title, "She stayed."], [take for take, _ in takes])
        for speech in ("Not I.", "Stop.", "He was 3.", "第二天他就走了。", "第一印象は悪くない。"):
            self.assertEqual(1, len(get_takes(f"He left.\n──{speech}──\nShe stayed.")), speech)

    def test_stars_and_halfwidth_marks_are_read_as_before(self):
        # Inline star runs keep their stars instead of collapsing into a silent emoji divider.
        self.assertEqual(get_takes("He was a ★·★·★ hero.", contextual_breaks=False), get_takes("He was a ★·★·★ hero."))
        # Halfwidth kana voicing-mark ornaments divide silently (#3878); old saved
        # takes with ･ﾟ remain supported by map_spine_to_chunks.
        for text in ("He left.\n*:･ﾟ✧*:･ﾟ✧\nShe stayed.", "He left.\n*｡ﾟ*\nShe stayed.", "He left.\n*｡ﾞ*\nShe stayed."):
            self.assertEqual([("He left.", EXPLICIT_SILENCE_MS), ("She stayed.", None)], get_takes(text), text)
        for text in ("The hotel has ★─★ on its door.", "She got ★·3 for it."):
            self.assertEqual(1, len(get_takes(text)), text)

    def test_nested_marks_leave_no_pause_in_any_order(self):
        for depth in (1, 2, 3):
            for marks in itertools.product(("*", "**", "_", "__"), repeat=depth):
                opening, closing = "".join(marks), "".join(reversed(marks))
                for text in (f"{opening}stop!{closing}", f"{marks[0]}He said {opening[len(marks[0]):]}stop!{closing}",
                             f"{opening}“Stop!”{closing}", f"{opening}stop _it_ or *go* now!{closing}"):
                    for rest in (" and left.", " Then he left.", "\nThen he left."):
                        with self.subTest(text=text + rest):
                            self.assertEqual([None], [pause for _, pause in get_takes("He turned. " + text + rest)])

    def test_a_script_becomes_takes_and_silence(self):
        script = [entry("It was─a lamp. He read _Emma!_ and left.\n\n──────\n\nThe last word □. Then he slept."),
                  {"speaker": "ANN", "instruct": "", "text": "“No──”"}, entry("she said.")]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "annotated_script.json")
            path.write_text(json.dumps(script), encoding="utf-8")
            rows = ProjectManager(root).load_chunks()
            self.assertEqual(script, json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(["It was—a lamp. He read _Emma! and left.", "The last word. Then he slept.", "“No—”",
                          "she said."], [row["text"] for row in rows])
        clip = AudioSegment.silent(duration=1000)
        starts = [line[2] for line in compute_timeline([(row, clip) for row in rows], 500, 250)]
        self.assertEqual([1000, 500, 500], [round(later - start) - 1000 for start, later in zip(starts, starts[1:], strict=False)])

    def test_a_heading_with_a_drawn_dash_is_found_like_one_with_the_usual_dash(self):
        for spoken in (False, True):
            with self.subTest(spoken=spoken):
                usual, drawn = (group_into_chunks([entry(
                    f"Chapter 3 {dash} The Gate\n\nHe walked in. She stayed.", spoken=spoken)]) for dash in "—─")
                self.assertEqual(usual, drawn)
                self.assertEqual([True, False], [row["chapter_origin"]["is_heading"] for row in drawn])
        # A title between two drawn rows keeps its chapter mark too.
        for title, text in (("─ The Gate ─", "The Gate"), ("───The Gate───", "The Gate"), ("The Gate ─────", "The Gate"),
                            ("―3―", "3"), ("──Chapter 3──", "Chapter 3"), ("*── Chapter 3 ──*", "Chapter 3"),
                            ("──Prologue──", "Prologue"), ("―― 第三章 ――", "第三章")):
            row, = group_into_chunks([entry(title)])
            self.assertEqual((text, True), (row["text"], row["chapter_origin"]["is_heading"]), title)

    def test_a_very_long_line_is_read_in_one_pass(self):
        lines = ["a ─ b *, " * 12000, "◆." * 50000, "He.*** " * 14000, " " * 60000 + "x", "─ x " * 25000, "─*" * 25000 + " x " + "*─" * 25000]
        started = time.perf_counter()
        for line in lines:
            get_inline_sign_text(line)
        self.assertLess(time.perf_counter() - started, 10)

    def test_a_long_run_of_spaces_takes_no_longer(self):
        started = time.perf_counter()
        for text, take in (("—" + " " * 1500 + "x", "— x"), ("─" + " " * 1500 + "x", "— x"), ("a" + " " * 20000 + "x", "a x"),
                           ("a\n" + " " * 20000 + "\nx", "a x")):
            self.assertEqual([(take, None)], get_takes(text))
        self.assertFalse(project.is_keyword_chapter_heading("-" * 1500 + "x"))
        self.assertLess(time.perf_counter() - started, 4)
        self.assertEqual("a ■ x", get_scene_break_text("a \n  *  x"))

    def test_a_chapter_keyword_between_dashes_is_a_heading(self):
        for text in ("Chapter 1", "- Chapter 1 -", "—第三章—", "~~ Chapter 1 ~~", "【— Prologue —】", "—\nChapter 1\n—"):
            self.assertTrue(project.is_keyword_chapter_heading(text), text)
        for text in ("— Chapter 1", "- -Chapter 1 -", "—Chapter 1\nHe left—", "x- Chapter 1 -", "—", "- -", ""):
            self.assertFalse(project.is_keyword_chapter_heading(text), text)
        self.assertEqual("The Gate —", project.get_heading_core("The Gate —"))

    def test_cjk_zero_sign_between_digits_is_spoken_as_zero(self):
        """○ (U+25CB) inside CJK numerals reads as 〇 (U+3007) without breaking hidden names (#3831)."""
        for source, expected in (
            ("那是一九○三年的事。", "那是一九〇三年的事。"),
            ("二○○三年，他回来了。", "二〇〇三年，他回来了。"),
            ("彼は一九○三年に生まれた。", "彼は一九〇三年に生まれた。"),
            ("一九八○年代の話。", "一九八〇年代の話。"),
            ("三○一号室で待っている。", "三〇一号室で待っている。"),
            ("二○○○年になった。", "二〇〇〇年になった。"),
            ("第一百○三章。", "第一百〇三章。"),
            ("他生于二○○○", "他生于二〇〇〇"),
            ("一九三○至一九四○", "一九三〇至一九四〇"),  # any word can follow one zero, or nothing
            ("他跑了三○公里。", "他跑了三〇公里。"),
            ("他二○岁。", "他二〇岁。"),
            ("五○○多人来了。", "五〇〇多人来了。"),
            ("三○○餘年。", "三〇〇餘年。"),
            ("一九○○到一九○五年。", "一九〇〇到一九〇五年。"),
            ("三○○至五○○人。", "三〇〇至五〇〇人。"),
        ):
            with self.subTest(source=source):
                self.assertEqual([(expected, None)], get_takes(source))
                self.assertEqual(expected, normalize_for_speech(source).removesuffix("." if expected[-1] == "〇" else ""))
        for guard in ("（○○と○○）", "ある○月○日に出会った。", "一 ○ 二", "第一○○中学", "他有二十○个。", "王五○○到了。"):
            with self.subTest(guard=guard):
                self.assertNotIn("〇", normalize_for_speech(guard))
        self.assertEqual([("He left.", EXPLICIT_SILENCE_MS), ("She stayed.", None)],
                         get_takes("He left.\n○\nShe stayed."))

    def test_bracketed_hidden_name_lines_give_no_title_pauses(self):
        """Bracketed lines with hidden-name runs do not become framed titles (#3879)."""
        for line in (
            "（○○と○○）",
            "[██████ was killed by ██]",
            "(____ is the capital of ____)",
            "(●´ω｀●)",
            "【○○は○○】",
            "（○小学校の○○）",
        ):
            with self.subTest(line=line):
                self.assertEqual([None], [pause for _, pause in get_takes(f"He left.\n{line}\nShe stayed.")])
        for framed in ("【◆第三章◆】", "[◆ Chapter 3 ◆]", "(■ Chapter 3 ■)", "【●●第一章●●】", "–_– The Gate –_–", "____[The Gate]____"):
            with self.subTest(framed=framed):
                pauses = [pause for _, pause in get_takes(f"He left.\n{framed}\nShe stayed.")]
                self.assertEqual(2, pauses.count(EXPLICIT_SILENCE_MS))

    def test_ornament_and_emoji_dividers_pause_without_speaking(self):
        """Standalone dashes, ornaments, halfwidth marks, stars/hearts and ⭐/❤ runs divide silently (#3832,#3834,#3877,#3878,#3934)."""
        for line in (
            "———", "—————", "--------", "- - -", "–––", "−−−", "－－－",
            "＊\u3000＊\u3000＊", "※", "⁂", "・・・", "❦", "✦ ✦ ✦", "◎", "▼", "═══════", "~~~~", "～～～～",
            "――☆――", "♥ ◆ ♥", "☆─☆─☆", "☆・☆ ─", "♪ ☆ ♪",
            "*:･ﾟ✧*:･ﾟ✧", "*｡ﾟ*", "*｡ﾞ*", "ﾞ", "｡ﾟ+.ﾟ｡",
            "⭐⭐⭐", "❤️❤️❤️", "❤❤❤", "♥♥♥",
        ):
            with self.subTest(line=line):
                text = f"He left.\n\n{line}\n\nShe stayed."
                self.assertEqual([("He left.", EXPLICIT_SILENCE_MS), ("She stayed.", None)], get_takes(text))
                self.assertTrue(is_scene_break_ornament(line), line)
                self.assertEqual([], get_spoken_words(line), line)
                self.assertEqual("He left. She stayed.".split(), normalize_for_speech(text).split())
                self.assertEqual([], project.get_speakable_entries([entry(line)]))
                self.assertEqual(["", ""], [row["instruct"] for row in group_into_chunks([entry(text)])])
        # Mid-line emoji runs of ⭐ and ❤ also divide.
        for mid in ("End. ⭐⭐⭐ Start.", "End. ❤❤❤ Start.", "End. ❤️❤️❤️ Start."):
            with self.subTest(mid=mid):
                self.assertEqual([("End.", EXPLICIT_SILENCE_MS), ("Start.", None)], get_takes(mid))
        # Framed titles with ♥/☆/❤️ pause without speaking 'heart'/'star'.
        for framed in ("*♥* The Storm *♥*", "**❤️ The Storm ❤️**", "☆·The Storm·☆"):
            with self.subTest(framed=framed):
                takes = get_takes(f"He left.\n{framed}\nShe stayed.")
                self.assertEqual([("He left.", EXPLICIT_SILENCE_MS), ("The Storm", EXPLICIT_SILENCE_MS), ("She stayed.", None)], takes)
        # Guards: single dash, silent replies, lone ♥/❤/⭐, elongation ~, inline ・, and real halfwidth kana words stay intact.
        for non_divider in ("—", "--", "——", "…", "“…”", "「……」", "・", "～", "・・", "👍", "♥?!", "…☆"):
            with self.subTest(non_divider=non_divider):
                self.assertFalse(is_scene_break_ornament(non_divider), non_divider)
                self.assertEqual(1, len(get_takes(f"He left.\n{non_divider}\nShe stayed.")))
        self.assertEqual([("I heart you!", None)], get_takes("I ❤︎ you!"))
        for line in ("“How kind!” ❤️❤️ she wrote.", "“Wait! ⭐⭐ No!” he said.", "He saw J. ⭐⭐ Smith.", "उसने डॉ. ⭐⭐ को देखा।"):
            with self.subTest(line=line):
                self.assertEqual(1, len(get_takes(line)))
        self.assertEqual("The family left.", normalize_for_speech("The 👩‍❤️‍👩 family left."))
        self.assertEqual([("good food", None)], get_takes("good⭐⭐⭐food"))  # a rating or a word next to it stays
        self.assertEqual([("He gave   to it.".split(), None)], [(text.split(), pause) for text, pause in get_takes("He gave ⭐⭐⭐ to it.")])
        self.assertEqual("I heart you!", normalize_for_speech("I ♥ you!"))
        self.assertEqual("I heart you!", normalize_for_speech("I ❤ you!"))
        self.assertEqual("I heart you!", normalize_for_speech("I ❤️ you!"))
        self.assertEqual([("彼はﾊﾟﾝを食べた。", None)], get_takes("彼はﾊﾟﾝを食べた。"))

    def test_inline_signs_inside_sentences_make_no_scene_break(self):
        """Abbreviations, redacted names, middle dots, math, spaced italic closers, quotes and script stops (#3833)."""
        for source, expected in (
            ("Mr. *** was old.", "Mr. was old."),
            ("Mr. *** Smith arrived.", "Mr. Smith arrived."),
            ("M. *** était vieux.", "M. était vieux."),
            ("Mr. ─── was old.", "Mr. — was old."),
            ("Agent ███ was here.", "Agent was here."),
            ("哈利 · 波特笑了。", "哈利 波特笑了。"),
            ("5 * 3 = 15.", "5 3 = 15."),
            ("He read _Emma! _ and left.", "He read _Emma! and left."),
            ("He read _Audacity! _ Then he left.", "He read _Audacity! Then he left."),
            ("“Wait! ─── No!” he said.", "“Wait! — No!” he said."),
            ("「待って！ ─── だめだ！」と彼は言った。", "「待って！ — だめだ！」と彼は言った。"),
            ("“How kind!” * he said.", "“How kind!” he said."),
            ("He read □⁉ Then he left.", "He read⁉ Then he left."),
            ("He read □‼ Then he left.", "He read‼ Then he left."),
            ("He read □؟ Then he left.", "He read؟ Then he left."),
            ("He read □। Then he left.", "He read। Then he left."),
        ):
            with self.subTest(source=source):
                self.assertEqual([(expected, None)], get_takes(source))
        # Guards: free signs between finished sentences, standalone bullets, and dashes outside quotes still divide.
        for source, takes in (
            ("He left. *** She stayed.", ["He left.", "She stayed."]),
            ("He left. ─── She stayed.", ["He left.", "She stayed."]),
            ("He left. █ She stayed.", ["He left.", "She stayed."]),
            ("He left. ███ She stayed.", ["He left.", "She stayed."]),
            ("He left. · She stayed.", ["He left.", "She stayed."]),
            ("“Go!” ────── She stayed.", ["“Go!”", "She stayed."]),
            ("He left. * She stayed.", ["He left.", "She stayed."]),
            ("* item one\n* item two", ["item one", "item two"]),
            # A sign between words, as in a list, pauses as before.
            ("Milk ● Eggs ● Bread", ["Milk", "Eggs", "Bread"]),
            ("Home · About", ["Home", "About"]),
            ("第一章 · 风起", ["第一章", "风起"]),
            ("The █ sign.", ["The", "sign."]),
            # These abbreviations also end a sentence.
            ("He was John Jones Jr. *** The next day it rained.", ["He was John Jones Jr.", "The next day it rained."]),
            ("Elm St. *** The next day it rained.", ["Elm St.", "The next day it rained."]),
            ("At 5 P.M. *** The next day it rained.", ["At 5 P.M.", "The next day it rained."]),
            ("He had seen the Rev. * * * The next day it rained.", ["He had seen the Rev.", "The next day it rained."]),
            # A paragraph without its closing mark is no open quotation.
            ("“It was late. ─── The scene changed. “Go,” he said.", ["“It was late.", "The scene changed. “Go,” he said."]),
            ("वह गया। ─── वह रुकी।", ["वह गया।", "वह रुकी।"]),
            ("“How kind!” * He left.", ["“How kind!”", "He left."]),
        ):
            with self.subTest(guard=source):
                pauses = [EXPLICIT_SILENCE_MS] * (len(takes) - 1) + [None]
                self.assertEqual(list(zip(takes, pauses, strict=True)), get_takes(source))

    def test_unambiguous_rare_title_frames_keep_both_pauses(self):
        """Unambiguous rare frames pause around the title while ambiguous bold/italic quotes stay as on main (#3880)."""
        for line in (
            ">*\x3c The Storm >*\x3c",
            "*'* The Storm *'*",
            "**※ The Storm ※**",
            "**[ The Storm ]**",
            "**⚔️ The Storm ⚔️**",
            "**⭐ The Storm ⭐**",
            "**※ 第三章 ※**",
        ):
            with self.subTest(line=line):
                chunks = group_into_chunks([entry(f"He left.\n{line}\nShe stayed.")])
                pauses = [row.get("pause_after") for row in chunks]
                self.assertEqual(2, pauses.count(EXPLICIT_SILENCE_MS), chunks)
                self.assertIsNone(pauses[-1])
                self.assertFalse(any("Set apart" in (row.get("instruct") or "") for row in chunks), chunks)
        # Ambiguous cases that text alone cannot separate from italic/bold speech stay as on main (0 pauses).
        for ambiguous in (
            "_“The Westminster Gazette,” 25 September._",
            "**“The Storm”**",
            "**【第一章】**",
            "**⚔️ The Storm**",
            "**[ System: Level up ]**",
            "**[ He left the house. ]**",
        ):
            with self.subTest(ambiguous=ambiguous):
                self.assertEqual([None], [pause for _, pause in get_takes(f"He left.\n{ambiguous}\nShe stayed.")])


class SavedBreakLayoutTests(unittest.TestCase):
    """A book saved before #3768 keeps its takes and pauses, and so its audio."""

    SCRIPT = [entry("It was─a lamp in the hall."), entry("He read _Emma!_ and left. The last word □. Then he slept."),
              entry("One.\n* * *\nTwo."), {"speaker": "ANN", "instruct": "", "text": "“No──” she said."}]
    FORMER = ["It was", "a lamp in the hall. He read _Emma!", "and left. The last word", ". Then he slept. One.", "Two.",
              "“No", "” she said."]
    TODAY = ["It was—a lamp in the hall. He read _Emma! and left. The last word. Then he slept. One.", "Two.",
             "“No—” she said."]

    def get_rows(self, script=SCRIPT, **options):
        rows = group_into_chunks(script, include_source_indices=True, **options)
        return [{**row, "id": i, "uid": f"row-{i}", "status": "done", "audio_path": f"{i}.wav"}
                for i, row in enumerate(rows)]

    def test_the_former_takes_are_reproduced(self):
        self.assertEqual(self.FORMER, [row["text"] for row in self.get_rows(contextual_breaks=False)])
        self.assertEqual([1000, 1000, 1000, 1000, None, 1000, None],
                         [row.get("pause_after") for row in self.get_rows(contextual_breaks=False)])
        self.assertEqual(self.TODAY, [row["text"] for row in self.get_rows()])
        # The rule before #2521 is older still, so it never reads a sign in its sentence.
        self.assertEqual(self.get_rows(coalesce_scene_breaks=False, contextual_breaks=False),
                         self.get_rows(coalesce_scene_breaks=False))

    def test_the_former_layout_is_recognised_right_after_todays(self):
        italic = [entry("He read _Emma!_ and left.")]  # Both rules leave the same letters and marks here.
        for script, contextual in itertools.product((self.SCRIPT, italic), (True, False)):
            saved = group_into_chunks(script, include_source_indices=True, contextual_breaks=contextual)
            tried = []
            profile, groups = project.find_stored_chunk_grouping(
                script, saved, lambda a, b, tried=tried: tried.append(a) or a == b)
            self.assertEqual((saved, contextual), (groups, profile.get("contextual_breaks", True)))
            self.assertEqual(1 if contextual else 2, len(tried))

    def test_an_older_layout_is_recognised_with_the_former_breaks(self):
        fill = "He walked along the lane until the light went. "
        script = [*self.SCRIPT, entry(fill * 10 + '"I will not go back there. Not for them. Not for anyone." He left.')]
        for options in ({"keep_together": False}, {"keep_together": False, "sentence_cuts": False}):
            with self.subTest(options=options):
                saved = group_into_chunks(script, include_source_indices=True, contextual_breaks=False, **options)
                profile, groups = project.find_stored_chunk_grouping(script, saved, lambda a, b: a == b)
                self.assertEqual(saved, groups)
                self.assertIs(False, profile.get("contextual_breaks"))
        plain = script[-1:]  # An older book without any sign is found too.
        saved = group_into_chunks(plain, include_source_indices=True, keep_together=False)
        self.assertNotEqual(saved, group_into_chunks(plain, include_source_indices=True))
        self.assertEqual(saved, project.find_stored_chunk_grouping(plain, saved, lambda a, b: a == b)[1])
        script.append(entry("◆ He slept."))  # Before #2521, this sign left no pause.
        saved = group_into_chunks(script, include_source_indices=True, coalesce_scene_breaks=False)
        profile, groups = project.find_stored_chunk_grouping(script, saved, lambda a, b: a == b)
        self.assertEqual(saved, groups)
        self.assertIs(False, profile.get("coalesce_scene_breaks"))

    def test_an_older_company_layout_keeps_its_former_breaks(self):
        # The second entry leaves no pause in the layout before #2521, so that one can't match instead.
        script = [entry("word " * 95 + "Vale Co. And Sons for a job. It was─a lamp."), entry("◆ He slept.")]
        saved = group_into_chunks(script, include_source_indices=True, contextual_breaks=False, keep_together=False,
                                  terminal_abbreviations=stored_company_grouping.TTS_UNGUARDED_COMPANY_SUFFIXES)
        self.assertTrue(saved[0]["text"].endswith("Vale Co. "), saved[0]["text"])
        profile, groups = stored_company_grouping.find_stored_chunk_grouping(script, saved, lambda a, b: a == b)
        self.assertEqual(saved, groups)
        self.assertEqual(saved, group_into_chunks(script, include_source_indices=True, **profile))

    def test_only_a_script_with_such_a_sign_has_a_former_layout(self):
        """Every layout costs seconds for a long novel."""
        former = {"contextual_breaks": False}
        older = {**former, "keep_together": False}
        for text in ("It was—a lamp.", "He left.\n* * *\nShe stayed.", "He left. ◆ She stayed.", "Use _hello_ softly.",
                     "He left.\n🐉 🐉 🐉\nShe stayed.", "He left.\n──────\nShe stayed."):
            self.assertFalse(has_former_scene_break(text), text)
            self.assertEqual([{}, older], list(project.get_saved_chunk_layouts([entry(text)])))
        for text in ("It was─a lamp.", "He read _Emma!_ and left.", "The word □. He left.", "One.\n(* * *)\nTwo."):
            self.assertTrue(has_former_scene_break(text), text)
            self.assertEqual([{}, former, older], list(project.get_saved_chunk_layouts([entry("One."), entry(text)])))

    def test_delivery_retry_and_scope_keep_the_former_takes(self):
        from delivery_review import get_delivery_retry_chunks
        from project_scope_partition import get_scope_partition
        for contextual in (True, False):
            with self.subTest(contextual=contextual):
                rows = self.get_rows(contextual_breaks=contextual)
                before = copy.deepcopy(rows)
                self.assertEqual(rows, get_delivery_retry_chunks(self.SCRIPT, self.SCRIPT, rows))
                plan = get_scope_partition(self.SCRIPT, rows, 3)
                self.assertEqual(len(self.TODAY if contextual else self.FORMER) - (1 if contextual else 2),
                                 plan["chunk_start"])
                self.assertEqual(before, rows)

    def test_a_persona_state_is_found_in_the_former_takes(self):
        script = [{"speaker": "ANN", "instruct": "", "text": "I was─here. He read □. I left."},
                  {"speaker": "ABE", "instruct": "", "text": "He slept."}, {"speaker": "ANN", "instruct": "", "text": "I am old."}]
        for contextual, expected in ((True, {0: 0, 2: 2}), (False, {0: 0, 2: 4})):
            rows = self.get_rows(script, contextual_breaks=contextual)
            self.assertEqual(expected, get_persona_state_chunk_indices(script, rows, "ANN", state_targets={}))
            for edited in ("Edited.", "You were here."):
                rows[0]["text"] = edited
                self.assertEqual({}, get_persona_state_chunk_indices(script, rows, "ANN", state_targets={}))

    def test_a_persona_state_is_found_in_takes_with_struck_words(self):
        """#4343: a book saved before it has takes that say the struck words."""
        script = [{"speaker": "ANN", "instruct": "", "text": "I ~~hate~~ love that."},
                  {"speaker": "ABE", "instruct": "", "text": "He slept."}, {"speaker": "ANN", "instruct": "", "text": "I am old."}]
        for struck, text in ((True, "I love that."), (False, "I hate love that.")):
            with self.subTest(struck=struck):
                rows = group_into_chunks(script, strip_struck_text=struck)
                self.assertEqual(text, rows[0]["text"])
                self.assertEqual({0: 0, 2: 2}, get_persona_state_chunk_indices(script, rows, "ANN", state_targets={}))

    def test_read_along_marks_fit_the_former_and_todays_takes(self):
        texts = ["It was─a lamp in the hall.", "He read _Emma!_ and left. The last word □. Then he slept.", "She stayed."]
        spine = [{"fragment": None, "text": text} for text in texts]
        for contextual in (True, False):
            rows = [row for text in texts for row in group_into_chunks([entry(text)], contextual_breaks=contextual)]
            spoken = [{"index": i, "prepared_text": normalize_for_speech(row["text"]), "start_frame": i * 24000,
                       "end_frame": (i + 1) * 24000, "sample_rate": 24000} for i, row in enumerate(rows)]
            mapping, cursor, _ = map_spine_to_chunks(spine, spoken, require_full_coverage=True)
            self.assertEqual((len(rows), [0, 1, 2]), (cursor, [row["segment_index"] for row in mapping]))

    def test_no_word_changes_between_the_rules(self):
        """The two former rules say the same words. Today only the star or heart of an ornament is silent (#3877)."""
        def get_words(text, **options):
            return [word for take, _ in get_takes(text, **options) for word in get_spoken_words(take)]
        for text in [text for text, _ in DASHES + SILENT_MARKS + DIVIDERS]:
            former = get_words(text, contextual_breaks=False)
            self.assertEqual(former, get_words(text, contextual_breaks=SIGNS_OF_3768), text)
            if any(set(line) & set("☆♥") and is_scene_break_ornament(line) for line in text.split("\n")):
                self.assertTrue({"star", "heart"} & set(former), text)
                former = [word for word in former if word not in ("star", "heart")]
            self.assertEqual(former, get_words(text), text)

    def test_the_first_heading_of_a_spoken_entry_is_cut_with_the_same_rule(self):
        script = [entry("Chapter 3: The Gate\n\nIt was─a lamp.\n\n──────\n\n“No──” she said.", spoken=True)]
        self.assertEqual(["Chapter 3: The Gate", "It was—a lamp.", "“No—” she said."],
                         [row["text"] for row in group_into_chunks(script)])
        self.assertEqual(["Chapter 3: The Gate", "It was", "a lamp.", "“No", "” she said."],
                         [row["text"] for row in group_into_chunks(script, contextual_breaks=False)])


if __name__ == "__main__":
    unittest.main()
