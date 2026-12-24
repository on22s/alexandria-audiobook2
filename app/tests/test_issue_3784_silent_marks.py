"""What nobody hears never refuses a right reply (#3784): the form of a mark, the marks inside a speech, `--` for `—`, `...` for `…`.

The reply decides words, roles and borders. The saved rows are the text of the book. The text is invented.
"""
import re
import unittest

import pass_quality as pq
import three_pass_generate as worker
from tests.test_issue_3784_long_single_quotes import Step1TestCase, put_straight, read_rows
from tests.test_text_check_growth import GrowthCase

TAG = "-said Mara."
MOTTO = "Over the door ran the old motto, “Waste not.”\n\n"
MOTTO_ROWS = ("-Over the door ran the old motto,", "+Waste not.")


def curl(text):
    return re.sub(r"'", "’", text)


class SilentMarksTests(Step1TestCase):
    def assert_book_text(self, chunk, right, *replies, later=()):
        """Each of the `replies` is taken, and the rows `right` are saved, which are the text of the book."""
        for reply in (right, *replies):
            with self.subTest(chunk=chunk[:70], reply=reply):
                self.assertEqual((read_rows(*right), True), self.run_step1(chunk, read_rows(*reply), later))

    def assert_refused(self, chunk, *replies):
        for reply in replies:
            with self.subTest(chunk=chunk[:70], refused=reply):
                self.assertFalse(self.run_step1(chunk, read_rows(*reply))[1])

    def test_an_apostrophe_may_be_typed_the_other_way(self):
        for said in ("I don’t know,", "I saw the boys’ hats today,", "I was goin’ home,", "I went to the top o’ the hill,",
                     "I saw ’em all,", "I saw ‘em all,", "I think ‘tis late,", "I was born in ’89,"):
            for lead, lead_rows, marks in (("", (), "‘’"), (MOTTO, MOTTO_ROWS, "“”")):
                self.assert_book_text(f"{lead}{marks[0]}{said}{marks[1]} said Mara.", (*lead_rows, "+" + said, TAG),
                                      (*lead_rows, "+" + put_straight(said), TAG))
                self.assert_refused(f"{lead}{marks[0]}{said}{marks[1]} said Mara.",
                                    (*lead_rows, "+" + re.sub("[‘’]", "", said), TAG),
                                    (*lead_rows, "+" + put_straight(said).replace("I ", "He "), TAG),
                                    (*lead_rows, "+" + put_straight(said), "+said Mara."),
                                    (*lead_rows, "+" + put_straight(said) + " said Mara."))
            typed = put_straight(said)
            self.assert_book_text(f"'{typed}' said Mara.", ("+" + typed, TAG), ("+" + curl(typed), TAG))

    def test_an_apostrophe_can_be_the_last_character_of_a_chunk(self):
        for spell in (str, put_straight):
            for last in ("It is the top o’", "They like rock ’n’"):
                chunk, later = spell(f"Mara said, ‘{last}"), (spell("the hill,’ and she sat down."),)
                right = ("-Mara said,", "+" + spell(last))
                self.assert_book_text(chunk, right, ("-Mara said,", "+" + put_straight(last)), ("-Mara said,", "+" + curl(last)), later=later)

    def test_no_space_follows_a_closer_in_chinese_japanese_and_korean(self):
        for spell in (str, put_straight):
            for chunk, *right in (
                    ("‘我们回家吧。’她说。", "+我们回家吧。", "-她说。"),
                    ("他说：‘我们回家吧。’她点点头。", "-他说：", "+我们回家吧。", "-她点点头。"),
                    ("‘天气很冷，’他回答。‘走吧！’", "+天气很冷，", "-他回答。", "+走吧！"),
                    ("‘船が遅れたそうですね’と彼は言った。", "+船が遅れたそうですね", "-と彼は言った。"),
                    ("‘배가 늦었다’고 그는 생각했다.", "+배가 늦었다", "-고 그는 생각했다."),
                    ("그는 ‘고향’이라는 책을 읽었다.", "-그는 ‘고향’이라는 책을 읽었다.")):
                self.assert_book_text(spell(chunk), tuple(map(spell, right)))

    def test_a_wrapped_line_can_start_with_a_closer(self):
        self.assert_book_text("他说：‘我们回家吧。\n’她点点头。", ("-他说：", "+我们回家吧。", "-她点点头。"))

    def test_a_line_break_can_follow_a_chinese_or_japanese_closer(self):
        for chunk, later, *right in (
                ("船夫喊道：‘\n橋修好了，快過來。’\n又對女兒說：‘你留在船上，看好行李，", "別走開。’",
                 "-船夫喊道：", "+橋修好了，快過來。", "-又對女兒說：", "+你留在船上，看好行李，"),
                ("少年は‘青い舟’\nの前で足を止めた。‘橋はこの先――いや、\n左の道かな？", "地図を貸して’",
                 "-少年は", "+青い舟", "-の前で足を止めた。", "+橋はこの先――いや、\n左の道かな？")):
            self.assert_book_text(chunk, right, later=(later,))

    def test_a_comma_can_follow_a_chinese_closer(self):
        self.assert_book_text("他读了‘道’，又说：‘我们走。", ("-他读了", "+道", "-，又说：", "+我们走。"), later=("天晚了。’",))

    def test_a_chinese_or_japanese_speech_can_have_two_paragraphs(self):
        for first, last, told in (("我们回家了。", "天很晚了。", "她关上了门。"), ("家に帰りました。", "もう遅いです。", "彼女は戸を閉めた。")):
            self.assert_book_text(f"‘{first}\n\n‘{last}’\n\n{told}\n\n‘{last}\n\n‘{first}’",
                                  ("+" + first, "+" + last, "-" + told, "+" + last, "+" + first))

    def test_a_chinese_word_changes_nothing_in_an_english_chunk(self):
        self.assert_book_text("He read ‘道’ aloud. ‘The boys’ hats,’ said Mara.", ("-He read ‘道’ aloud.", "+The boys’ hats,", TAG))
        self.assert_book_text("He read ‘道。’\nand sat.\n\n‘We went home.\n\n‘It was late,’ said Mara.",
                              ("-He read", "+道。", "-and sat.", "+We went home.", "+It was late,", "-said Mara."))
        self.assert_book_text("‘The boys’ hats,’ said Mara. The sign says ‘李’李.", ("+The boys’ hats,", "-said Mara. The sign says ‘李’李."))

    def test_a_closer_can_be_typed_the_wrong_way_round(self):
        self.assert_book_text("‘We left.‘, said Mara.\n\n‘The boys’ hats are wet,’ said Mara.",
                              ("+We left.", "-, said Mara.", "+The boys’ hats are wet,", "-said Mara."))

    def test_a_closer_of_the_wrong_kind_can_end_the_chunk(self):
        for said in ("We left.", "I don't know.", "We left…"):
            self.assert_book_text(f"‘{said}'", ("+" + said,))
            self.assert_book_text(f"She sat down. ‘{said}'", ("-She sat down.", "+" + said))

    def test_another_capital_letter_is_not_heard(self):
        for chunk, said, typed in (("‘I don’t know the alte Hof,’ said Mara.", "I don’t know the alte Hof,", "I don't know the Alte Hof,"),
                                   ("‘It’s the River Road,’ said Mara.", "It’s the River Road,", "It's the river road,")):
            self.assert_book_text(chunk, ("+" + said, TAG), ("+" + typed, TAG))
            self.assert_refused(chunk, ("+" + typed.replace("the ", ""), TAG))

    def test_a_lost_letter_is_heard(self):
        for said, *wrong in (("We’ll go home,", "Well go home,", "We go home,"), ("It’s late,", "Its late,"),
                             ("I was goin’ home,", "I was going home,", "I was goin home,"),
                             ("Give ’em the hats,", "Give them the hats,", "Give em the hats,"),
                             ("The boys’ hats are here,", "The boy’s hats are here,", "The boys hats are here,")):
            for spell in (str, put_straight):
                for text in wrong:
                    self.assert_refused(spell(f"‘{said}’ said Mara."), ("+" + text, TAG), ("+" + put_straight(text), TAG))

    def test_the_marks_inside_a_speech_may_be_left_out_or_typed_another_way(self):
        for spell in (str, put_straight):
            for said in ("He said “run” to me,", "“Run” is what he said,", "What he said was “run”,", "She cried, “Go home!” and I left,"):
                body = said.replace("“", "{").replace("”", "}")
                self.assert_book_text(spell(f"‘{said}’ said Mara."), ("+" + said, TAG),
                                      *(("+" + body.replace("{", first).replace("}", last), TAG)
                                        for first, last in ("  ", '""', "''", "‘’") for first, last in ((first.strip(), last.strip()),)))
                self.assert_refused(spell(f"‘{said}’ said Mara."), ("+" + re.sub("[{}]", "", body), "+said Mara."),
                                    ("-" + re.sub("[{}]", "", body), TAG), ("+So " + re.sub("[{}]", "", body), TAG))
        self.assert_book_text("‘He said ‘run’ to me,’ said Mara.", ("+He said ‘run’ to me,", TAG), ("+He said run to me,", TAG))
        for said in ("He told the boys’ dog ‘run’,", "He told the dog ‘run’,"):
            self.assert_book_text(f"‘{said}’ said Mara.", ("+" + said, TAG), ("+" + put_straight(said), TAG))
        self.assert_book_text("‘The girls’ aunt cried “Go home!” said Mara.", ("+The girls’ aunt cried “Go home!”", TAG), ("+The girls’ aunt cried Go home!", TAG))
        # The mark that a reply keeps can stand behind another one that it leaves out.
        motto = "-Over the door ran the motto, “The boys say ‘go.’”"
        self.assert_book_text(motto[1:], (motto,), ("-Over the door ran the motto, “The boys say go.”",))

    def test_a_reopened_paragraph_in_one_row(self):
        self.assert_book_text("‘We went home.\n\n‘The boys’ hats were gone,’ said Mara.", ("+We went home. The boys’ hats were gone,", TAG),
                              ("+We went home. The boys' hats were gone,", TAG))

    def test_without_the_quote_rules_a_reply_is_judged_as_it_is_typed(self):
        chunk = "The boys’ boat was old——‘I don’t know! ‘She cried, “Go home!” and I left…"
        rows = read_rows("-The boys' boat was old—", "+I don't know!", "+She cried, Go home! and I left…")
        analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True))
        self.assertIsNot(rows, pq.get_book_spelled_rows(chunk, rows, analysis))
        for rules in ({"auto_quote_roles": False}, {"auto_quote_roles": True, "unquoted_must_be_narrator": False}):
            self.assertFalse(pq.validate_segment_quality(chunk, rows, analysis, **rules)["passed"], rules)

    def test_a_row_of_its_own_for_a_quotation_is_saved_with_its_marks(self):
        # The later steps need the marks to see that Mara says this word too.
        right = ("+He said", "+“run”", "+to me,", TAG)
        self.assert_book_text("‘He said “run” to me,’ said Mara.", right, ("+He said", "+run", "+to me,", TAG))
        self.assert_refused("‘He said “run” to me,’ said Mara.", ("+He said", "-run", "+to me,", TAG), ("+He said", "-“run”", "+to me,", TAG))

    def test_dashes_and_dots_may_be_typed_another_way(self):
        for said, *typed in (("I went—no, I ran—home,", "I went--no, I ran--home,", "I went–no, I ran–home,", "I went — no, I ran — home,"),
                             ("I went--no, I ran--home,", "I went—no, I ran—home,"),
                             ("I went… home,", "I went... home,", "I went . . . home,"), ("I went . . . home,", "I went… home,", "I went... home,"),
                             ("Then… I don’t know,", "Then... I don't know,")):
            for spell in (str, put_straight):
                self.assert_book_text(spell(f"‘{said}’ said Mara."), (spell("+" + said), TAG), *(("+" + text, TAG) for text in typed))
        self.assert_book_text("‘I went—’ She sat… and then she slept.", ("+I went—", "-She sat… and then she slept."),
                              ("+I went--", "-She sat... and then she slept."))
        for typed in ("I don't know...", "I don't know ...", "I don't know . . .", "I don't know. . ."):
            self.assert_book_text("‘I don’t know…’ said Mara.", ("+I don’t know…", TAG), ("+" + typed, TAG))
        self.assert_refused("‘I don’t know…’ said Mara.", ("+I don't know .", TAG), ("+I don't know", TAG))
        self.assert_refused("‘I went—no, I ran… home,’ said Mara.", ("+I went no, I ran… home,", TAG), ("+I went—no, I ran home,", TAG),
                            ("+I went…no, I ran—home,", TAG), ("+I went—no I ran… home,", TAG))

    def test_the_space_beside_a_french_mark_may_be_left_out(self):
        lead = "Au mur on lit « pain, vin et sel »."
        chunk = f"{lead} « Viens ! Vite ; il est tard ! » dit-il. L’homme dort."
        right = ("-" + lead, "+Viens ! Vite ; il est tard !", "-dit-il. L’homme dort.")
        told = "-dit-il. L'homme dort."
        self.assert_book_text(chunk, right, (right[0], "+Viens! Vite; il est tard!", told))
        self.assert_refused(chunk, (right[0], "+Viens? Vite; il est tard!", told), (right[0], "+Viens! Vite; il est tard!", "-dit-il . L'homme dort."),
                            (right[0], "+Viens! Vite; il est tard!", "-dit-il. L'homme dort ."))
        self.assertTrue(self.run_step1(chunk, read_rows("-Au mur on lit «pain, vin et sel».", "+«Viens! Vite; il est tard!»", told))[1])

    def test_other_signs_stay_the_reply_s_to_copy(self):
        self.assert_refused("‘No, I don’t know! Is it *late*?’ said Mara.", ("+No I don't know! Is it *late*?", TAG), ("+No, I don't know. Is it *late*?", TAG),
                            ("+No, I don't know! Is it late?", TAG), ("+No , I don't know! Is it *late*?", TAG))
        # Also at the start and at the end of a row.
        self.assert_refused("‘*Late* or not, I don’t know!’ said Mara.", ("+Late* or not, I don't know!", TAG), ("+*Late* or not, I don't know.", TAG),
                            ("+*Late* or not, I don't know!", "-*said* Mara."))
        self.assert_refused("‘Hats o’ the boys’, goin’!’ said Mara.", ("+Hats o' the boys', goin!", TAG))

    def test_a_sign_behind_the_closing_mark_belongs_to_no_speech(self):
        """`„Geh“, sagte er.`: the row behind can begin without the comma, and a model can write it into the speech as American books do."""
        for lead, said, sign, told in (
                ((), "‘The boys’ hats are gone’", ",", "he said."), ((), "'The boys' hats are gone'", ",", "he said."),
                (("-He told us",), "‘the boys’ hats are gone’", ".", "Then he left."), (("-He told us",), "‘the boys’ hats are gone’", ".", ""),
                (MOTTO_ROWS, "“Go home”", ",", "he said."), (("-Auf dem Schild stand „Mehl, Brot und Salz“.",), "„Geh heim“", ",", "sagte er.")):
            text = said[1:-1]
            chunk = f"{MOTTO if lead == MOTTO_ROWS else ''.join(row[1:] + ' ' for row in lead)}{said}{sign} {told}".strip()
            self.assert_book_text(chunk, (*lead, "+" + text, f"-{sign} {told}".strip()))
            rest = ("-" + told,) if told else ()
            self.assert_book_text(chunk, (*lead, "+" + text, *rest), (*lead, "+" + text + sign, *rest),
                                  (*lead, f"+{said[0]}{text}{sign}{said[-1]}", *rest))
            self.assert_refused(chunk, (*lead, f"+{text}{sign} {told}x"), (*lead, "+" + text, "-so " + told),
                                *([(*lead, "-" + text, *rest), (*lead, f"+{text}{sign} {told}")] if sign == "," else ()))
        self.assert_book_text("Au mur on lit « pain, vin et sel ». « Va chez toi », dit-il.", ("-Au mur on lit « pain, vin et sel ».", "+Va chez toi", "-dit-il."))
        chunk = "‘The boys’ hats are gone’, he said."
        analysis = next(pq.iter_chunk_quote_analyses([chunk]))
        self.assertEqual(read_rows("+‘The boys’ hats are gone’", "-he said."),
                         pq.get_book_spelled_rows(chunk, read_rows("+‘The boys' hats are gone,’", "-he said."), analysis))
        # It stays with a term that the narrator reads. The point of a number is no such sign.
        self.assert_book_text("The boys’ dog was a ‘Queen’, ‘Go home!’ said Mara.", ("-The boys’ dog was a ‘Queen’,", "+Go home!", TAG),
                              ("-The boys' dog was a 'Queen',", "+Go home!", TAG))
        self.assert_book_text("The boys’ dog was a ‘Queen’, ‘Go home!’ said Mara.", ("-The boys’ dog was a Queen,", "+Go home!", TAG),
                              ("-The boys' dog was a Queen,", "+Go home!", TAG))
        # A quotation inside the speech has such a sign too, and that one is a part of the speech.
        self.assert_book_text("‘What he said was “run”,’ said Mara.", ("+What he said was “run”,", TAG), ('+What he said was "run,"', TAG))
        self.assert_refused("The boys’ price was ‘ten’ .5 he said. ‘Go.’", ("-The boys’ price was", "+ten", "-5 he said.", "+Go."))

    def test_a_right_reply_with_the_text_of_the_book_is_saved_as_it_is(self):
        chunk = "‘He said “run”\nto the boys’ dog,’ said Mara. The _Tern_ lay off--there."
        rows = ("+He said “run” to the boys’ dog,", "-said Mara. The _Tern_ lay off--there.")
        self.assert_book_text(chunk, rows)
        entries = read_rows(*rows)
        analysis = next(pq.iter_chunk_quote_analyses([chunk]))
        self.assertIs(entries, pq.get_book_spelled_rows(chunk, entries, analysis))
        for reply in (("+He said “run” to the boys’ cat,", rows[1]), ("+He said “run” to the boys’ dog,",)):
            entries = read_rows(*reply)
            self.assertIs(entries, pq.get_book_spelled_rows(chunk, entries, analysis))

    def test_a_quoted_pause_has_only_its_marks(self):
        chunk = "‘…—’\n\n‘I don’t know,’ said Mara."
        self.assert_book_text(chunk, ("+…—", "+I don’t know,", TAG), ("+…—", "+I don't know,", TAG))
        self.assert_refused(chunk, ("+…", "+I don't know,", TAG), ("+‘…’", "+I don't know,", TAG), ("+'…'", "+I don’t know,", TAG), ("+...—", "+I don't know,", TAG), ("+—…", "+I don't know,", TAG),
                            ("-…—", "+I don't know,", TAG), ("+I don't know,", TAG))
        self.assert_book_text("‘…’\n\n‘I don’t know,’ said Mara.", ("+‘…’", "+I don’t know,", TAG), ("+‘…’", "+I don't know,", TAG))

    def test_dots_between_an_apostrophe_and_a_closing_mark_are_no_quoted_pause(self):
        for spell in (str, put_straight):
            for text, right in (("‘We were goin’…’ said Mara.", "We were goin’…"), ("‘We were goin’ …’ said Mara.", "We were goin’ …"),
                                ("‘We were goin’...’ said Mara.", "We were goin’...")):
                self.assert_book_text(spell(text), *(("+" + row, "-said Mara.") for row in (
                    spell(right), right, put_straight(right), right.replace("...", "…"), put_straight(right).replace("…", "..."))))
        # The dots between two speeches: the mark behind the comma opens nothing.
        self.assert_book_text("‘Go home,’ … ‘and rest.’", ("+Go home,", "-…", "+and rest."), ("+Go home,", "-...", "+and rest."))
        self.assert_refused("‘Go home,’ … ‘and rest.’", ("+Go home,", "+...", "+and rest."))

    def test_a_row_beside_a_quoted_pause_can_have_other_marks(self):
        chunk = "‘Go to the boys’!’\n\n‘…’\n\n‘He called me “friend”—’ said Mara."
        for spell in (str, put_straight):
            pause = "+" + spell("…")
            right = ("+" + spell("Go to the boys’!"), pause, "+He called me “friend”—", "-said Mara.")
            self.assert_book_text(spell(chunk), right, ("+Go to the boys'!", *right[1:]),
                                  ("+Go to the boys’!", pause, "+He called me friend--", "-said Mara."))
            self.assert_refused(spell(chunk), ("+Go to the boys!", pause, "+He called me friend--", "-said Mara."),
                                ("+Go to the boys'!", "-…", "+He called me friend--", "-said Mara."))

    def test_a_pause_or_a_dash_in_a_row_of_its_own(self):
        self.assert_book_text("‘Wait—’ … ‘I can’t,’ said Mara.", ("+Wait—", "-…", "+I can’t,", TAG), ("+Wait—", "-…", "+I can't,", TAG))
        self.assert_book_text("‘I can’t.’—‘Then don’t,’ said Mara.", ("+I can’t.", "-—", "+Then don’t,", TAG), ("+I can't.", "---", "+Then don't,", TAG))
        self.assert_refused("‘I can’t.’—‘Then don’t,’ said Mara.", ("+I can't.", "-…", "+Then don't,", TAG), ("+I can't.", "+--", "+Then don't,", TAG))

    def test_a_dash_between_two_speeches_may_be_left_out(self):
        for spell in (str, put_straight):
            for dash in ("—", " — ", "--"):
                chunk = spell(f"‘I was not there.’{dash}‘Then I will go,’ said Mara.")
                right = ("+I was not there.", "+Then I will go,", TAG)
                self.assert_book_text(chunk, right)
                self.assert_book_text(chunk, (right[0], "-" + dash.strip(), *right[1:]))
                self.assert_refused(chunk, ("+I was not there.", "-Then I will go,", TAG), ("+I was not there. Then I will go,", TAG),
                                    (right[0], "+" + dash.strip(), *right[1:]))
            self.assert_book_text(spell("—‘Go home.’—"), ("+Go home.",))
            for dash in ("—", " … "):  # The second one belongs to the speech.
                self.assert_book_text(spell(f"‘Go home!’{dash}‘{dash.strip()}and be quick!’ said Mara."),
                                      ("+Go home!", f"+{dash.strip()}and be quick!", TAG))
            for dots in ("…", "..."):
                chunk = spell(f"‘Go home.’ {dots} ‘I will,’ said Mara.")
                self.assert_book_text(chunk, ("+Go home.", "+I will,", TAG))
                self.assert_book_text(chunk, ("+Go home.", "-" + dots, "+I will,", TAG))

    def test_a_dash_beside_a_quotation_may_be_left_out(self):
        for spell in (str, put_straight):
            for text, right, *shorter in (
                    ("‘I was goin’ home’—he sat down—‘and I slept.’", ("+I was goin’ home", "-—he sat down—", "+and I slept."),
                     "-he sat down", "-he sat down—", "-—he sat down"),
                    ("‘The boys’ boat!’ — asked Mara. — ‘Where?’", ("+The boys’ boat!", "-— asked Mara. —", "+Where?"), "-asked Mara.", "-— asked Mara."),
                    ("‘The boys’ boat!’ … asked Mara. … ‘Where?’", ("+The boys’ boat!", "-… asked Mara. …", "+Where?"), "-asked Mara.", "-… asked Mara.")):
                self.assert_book_text(spell(text), tuple(map(spell, right)))
                for told in shorter:
                    rows = tuple(map(spell, (right[0], told, right[2])))
                    self.assert_book_text(spell(text), rows)
                    self.assert_refused(spell(text), (rows[0], "+" + told[1:], rows[2]), (rows[0], told[:3], rows[2]), (rows[0], rows[2]))
        # Dots right behind a word, and a dash that no quotation stands beside, are the narrator's own. So is a minus.
        self.assert_refused("—he went home. ‘The boys’ hats!’ said Mara.", ("-he went home.", "+The boys’ hats!", TAG))
        for text, *rows in (("‘The boys’ boat!’ She waited… ‘Where?’", "+The boys’ boat!", "-She waited", "+Where?"),
                            ("‘The boys’ boat!’ She sat—", "+The boys’ boat!", "-She sat"),
                            ("‘The boys’ boat!’ -5 it was. ‘Where?’", "+The boys’ boat!", "-5 it was.", "+Where?")):
            self.assert_refused(text, rows)
        # Inside one row it is a pause that the narrator makes.
        motto = "Over the door ran the motto, “Waste not” — and he smiled."
        self.assert_book_text(motto, ("-" + motto,))
        self.assert_refused(motto, ("-" + motto.replace(" —", ""),))

    def test_a_typed_closer_without_a_space_behind_it(self):
        for text, *right in (("'I'll go!'He nodded. 'Now,' said Mara.", "+I'll go!", "-He nodded.", "+Now,", TAG),
                             ("'Go home.'He nodded. 'Now,' said Mara.", "+Go home.", "-He nodded.", "+Now,", TAG),
                             ("'I went,'Tom said, 'and slept.'", "+I went,", "-Tom said,", "+and slept.")):
            self.assert_book_text(text, tuple(right))
            self.assert_refused(text, (right[0], "+" + right[1][1:], *right[2:]), ("-" + right[0][1:], "+" + right[1][1:], *right[2:]))
        self.assert_book_text("'Run' Tom said,'Mara, wait!'", ("+Run", "-Tom said,", "+Mara, wait!"))
        self.assert_refused("'Run' Tom said,'Mara, wait!'", ("+Run' Tom said,'Mara, wait!",), ("-'Run' Tom said,'Mara, wait!'",))
        # Without a speech that is open, the same mark opens one.
        self.assert_book_text("Tom said,'Go home.' He nodded.", ("-Tom said,", "+Go home.", "-He nodded."))

    def test_a_typed_closer_behind_a_double_mark(self):
        """`'He said "run"', said Mara.`: the mark can't open anything before a comma, so it closes the speech."""
        for sign, told in ((",", "said the lad."), (";", "he sat down."), (".", "He sat down."), ("?", "She sat down."), ("!", "She sat down."), (")", "said the lad.")):
            chunk = f"'He called me a \"friend\"'{sign} {told}"
            self.assert_book_text(chunk, ('+He called me a "friend"', f"-{sign} {told}"))
            self.assert_refused(chunk, ("+He called me a", f'-"friend"\'{sign} {told}'), (f'+He called me a "friend"\'{sign} {told}',))
        # Dots or the point of a number can begin a speech.
        for first in ("...and so he left,", ".303 it was,"):
            self.assert_book_text(f"The boys' aunt ('{first}' said Mara) sat.", ("-The boys' aunt (", "+" + first, "-said Mara) sat."))

    def test_a_typed_speech_can_begin_with_dots(self):
        """`'. . . and so he left,' said Mara.`: the first dot of `. . .` is no full stop, so the mark opens."""
        for first in ("...and", "... and", ". . . and", ". . and", "… and", ".303 shells and"):
            speech = f"{first} so he left, and the boys' lamp was out. I don't know who took it." + " Nobody had seen the smiths' cart that day." * 14
            for lead in ("", "He waited. "):
                with self.subTest(first=first, lead=lead):
                    chunk = f"{lead}'{speech}' said Mara."
                    narration = ("-He waited.",) if lead else ()
                    self.assert_book_text(chunk, (*narration, "+" + speech, "-said Mara."))
                    self.assert_refused(chunk, (*narration, "-" + speech, "-said Mara."))
            short = f"Nobody spoke of the 'Tern' again. '{first} so he left,' said Mara."
            self.assert_book_text(short, ("-Nobody spoke of the 'Tern' again.", f"+{first} so he left,", "-said Mara."))


class LongRunTests(GrowthCase):
    def test_a_long_run_of_spaces_dots_or_dashes(self):
        """A run between two words or beside a quotation is read once (#3807)."""
        for unit in (" ", ".", "… ", "—", ". ", "— "):
            for text, *rows in (("‘The boys’ boat!’ {} ‘I don’t know,’ said Mara.", "+The boys' boat!", "+I don't know,", TAG),
                                ("‘The boys’ boat {} is gone,’ said Mara.", "+The boys' boat {} is gone,", TAG),
                                ("‘The boys’ boat {} is gone,’ said Mara.", "+The boys' boat is gone,", TAG)):
                def make(size, unit=unit, text=text, rows=tuple(rows)):
                    run = (unit * size)[:size]
                    chunk = text.replace("{}", run)
                    analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True))
                    return chunk, read_rows(*(row.replace("{}", run) for row in rows)), analysis
                with self.subTest(unit=unit, text=text):
                    self.check_growth(lambda case: pq.get_book_spelled_rows(*case), make)
                    self.check_growth(lambda case: pq.validate_segment_quality(*case, auto_quote_roles=True), make)


class LostCloserTests(Step1TestCase):
    """A speech that has lost its closing mark before a tag: the reply decides where it ends, alone and with other text around it."""

    def test_a_closer_lost_before_a_tag_costs_no_chunk(self):
        for text, right in (
                ("‘Bring the lantern here, said Mara, ‘or we shall lose the path.’",
                 ("+Bring the lantern here,", "-said Mara,", "+or we shall lose the path.")),
                ("‘The boys’ boat is gone, said Mara. ‘They took it out at dawn.’",
                 ("+The boys’ boat is gone,", "-said Mara.", "+They took it out at dawn.")),
                ("‘I was goin’ home, said the lad, ‘when I saw the light.’", ("+I was goin’ home,", "-said the lad,", "+when I saw the light.")),
                ("‘Three miles, sir, answered the carter. ‘Four by the road.’", ("+Three miles, sir,", "-answered the carter.", "+Four by the road.")),
                ("Then Mara spoke. ‘I saw him go, she said. ‘He had a bag.’", ("-Then Mara spoke.", "+I saw him go,", "-she said.", "+He had a bag.")),
                ("‘It is ‘late’ now, said Mara, ‘so go.’", ("+It is ‘late’ now,", "-said Mara,", "+so go.")),
                ("‘Father is asleep, whispered Anne, ‘so be quiet.’ She sat.", ("+Father is asleep,", "-whispered Anne,", "+so be quiet.", "-She sat.")),
                ("‘The gate is shut, growled Tom. ‘Go round.’", ("+The gate is shut,", "-growled Tom.", "+Go round.")),
                ("‘He is late, sighed Mara, ‘and it rains.’", ("+He is late,", "-sighed Mara,", "+and it rains."))):
            at = next(at for at, row in enumerate(right) if row[0] == "+")
            for before, after in (("", ""), ("‘Who is it?’ asked Tom.\n\n", ""), ("", "\n\n‘Nobody,’ said Idris."),
                                  ("‘Who is it?’ asked Tom.\n\n", "\n\n‘Nobody,’ said Idris.")):
                lead = ("+Who is it?", "-asked Tom.") if before else ()
                rest = ("+Nobody,", "-said Idris.") if after else ()
                for spell in (str, put_straight):
                    joined = "+" + " ".join(row[1:] for row in right[at:at + 3])
                    with self.subTest(text=text, before=bool(before), after=bool(after), spell=spell.__name__):
                        self.assert_replies(spell(before + text + after), tuple(map(spell, (*lead, *right, *rest))),
                                            tuple(map(spell, (*lead, *right[:at], joined, *right[at + 3:], *rest))),
                                            tuple(map(spell, (*lead, *right[:at], "-" + right[at][1:], *right[at + 1:], *rest))),
                                            *([tuple(map(spell, (*lead, *right, "-Nobody,", rest[1])))] if after else []))

    def test_a_tag_in_a_paragraph_without_a_closer(self):
        for spell in (str, put_straight):
            chunk = spell("‘I’ll come with you, said the boy, and he took his cap.\n\n‘Nobody,’ said Tom.")
            rest = ("+Nobody,", "-said Tom.")
            self.assert_replies(chunk, tuple(map(spell, ("+I’ll come with you,", "-said the boy, and he took his cap.", *rest))),
                                tuple(map(spell, ("-I’ll come with you,", "-said the boy, and he took his cap.", *rest))),
                                tuple(map(spell, ("+I’ll come", "-with you, said the boy, and he took his cap.", *rest))))

    def test_each_opener_with_its_closer_leaves_nothing_open(self):
        chunk = "'I went up to him, and says I, 'Go away,' and he went.'"
        rows = ("+I went up to him, and says I, 'Go away,' and he went.",)
        self.assert_replies(chunk, rows, ("+I went up to him,", "-and says I,", "+Go away, and he went."))
        story = "I saw the boys’ boat, said Tom, and ‘Go home,’ said Anne, and I went,"
        self.assert_replies(f"‘{story}’ {TAG[1:]}", ("+" + story, TAG),
                            ("+I saw the boys’ boat,", "-said Tom, and", "+Go home,", "-said Anne, and I went,’ said Mara."))
        # The mark of `girls’;` closes the term, the clause does not go on behind it.
        for spell in (str, put_straight):
            story = spell("He is kind, sister. And, sister, he said, ‘we all love the girls’; and I said, “I will.”")
            for end in ("’", " ’"):
                self.assert_replies(spell(f"‘{story}{end}"), ("+" + story,), ("-" + story,),
                                    ("+He is kind, sister. And, sister,", "-he said,", *(("+" + story.partition("he said, ")[2]),)))
        analysis = next(pq.iter_chunk_quote_analyses(["‘I went, and says I, ‘Go,’ and he went,’ said Mara."]))
        self.assertFalse(any(isinstance(role, pq.OpenSpeech) for *_, role in analysis["auto_quote_spans"]))


class OpenEndTests(Step1TestCase):
    """Three rules of the search that no other test holds."""

    def test_a_lone_apostrophe_can_still_end_the_speech(self):
        chunk = "‘We were goin’. She sat down.\n\n‘The girls’ hats were gone.\n\n‘So we left,’ said Mara."
        rest = ("+The girls’ hats were gone.", "+So we left,", TAG)
        self.assertTrue(self.run_step1(chunk, read_rows("+We were goin", "-. She sat down.", *rest))[1])
        self.assert_replies(chunk, ("+We were goin’. She sat down.", *rest))

    def test_a_mark_inside_a_double_quotation_ends_no_speech(self):
        chunk = "‘She cried “They called me 'Tom.' Go home!” and I left.' He nodded."
        self.assert_replies(chunk, ("+She cried “They called me 'Tom.' Go home!” and I left.", "-He nodded."),
                            ("+She cried “They called me 'Tom.", "-Go home!” and I left.' He nodded."))

    def test_the_narrator_may_read_a_whole_quotation_over_paragraphs(self):
        chunk = "This was on the page:\n\n‘I went home.\n\n‘Then I slept.’\n\nShe sat."
        for spell in (str, put_straight):
            self.assert_replies(spell(chunk), tuple(map(spell, ("-This was on the page:", "-‘I went home.", "-‘Then I slept.’", "-She sat."))),
                                tuple(map(spell, ("-This was on the page:", "-‘I went home.", "-‘Then I slept.’", "+She sat."))))


class ResumeTests(Step1TestCase):
    def is_resumed(self, chunks, rows, resolution="clean"):
        controls = dict(vars(self.params), auto_quote_roles=True)
        return pq.is_completed_prefix_matching(
            read_rows(*rows), chunks, len(chunks), auto_quote_roles=True, segment_controls=controls,
            quote_resolutions=worker.get_step1_quote_resolutions(chunks, controls, len(chunks)),
            resolutions=[resolution] * len(chunks), segment_chunk_counts=[len(rows)])

    def test_a_saved_book_with_swapped_voices_never_resumes(self):
        # The marks settled these chunks before #2928, so the earlier reading has to compare the roles too.
        turned = str.maketrans("+-", "-+")
        for chunk, right in ((MOTTO + "“Go home,” said Mara.", (*MOTTO_ROWS, "+Go home,", TAG)),
                             ("She began, “We must leave.”\n\n“Go home,” said Mara.", ("-She began,", "+We must leave.", "+Go home,", TAG))):
            for name, rows, expected in (
                    ("right", right, True), ("swapped", [row[0].translate(turned) + row[1:] for row in right], False),
                    ("told", ["-" + row[1:] for row in right], False), ("spoken", ["+" + row[1:] for row in right], False)):
                with self.subTest(chunk=chunk, rows=name):
                    self.assertIs(expected, self.is_resumed([chunk], rows))


if __name__ == "__main__":
    unittest.main()
