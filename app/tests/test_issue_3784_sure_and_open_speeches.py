"""One rule for a ‘…’ speech: where the marks show its end, one reading counts; where they do not, the reply decides (#3784).

Every case is a text, the right rows, and wrong rows that a listener would hear. The text is invented.
"""
import itertools
import time
import unittest

import pass_quality as pq
from tests.test_issue_3784_long_single_quotes import TAG, TAG_ROWS, WALK, Step1TestCase, put_straight, read_rows

LONG = (WALK * 7).strip()
GO = ("+Go,", "-said Mara.")


class SureAndOpenSpeechesTests(Step1TestCase):
    def assert_read(self, text, right, *wrong, spells=(str, put_straight)):
        for spell in spells:
            with self.subTest(text=text[:60], spell=spell.__name__):
                self.assert_replies(spell(text), *(tuple(map(spell, rows)) for rows in (right, *wrong)))

    def test_a_paragraph_that_the_next_one_explains_is_all_speech(self):
        self.assert_read("‘First. Second.\n\n‘Go,’ said Mara.", ("+First. Second.", *GO),
                         ("-First. Second.", *GO), ("+First.", "-Second.", *GO), ("-‘First. Second.", *GO))

    def test_an_apostrophe_is_never_lost(self):
        self.assert_read("‘’Tis late.\n\n‘Go,’ said Mara.", ("+’Tis late.", *GO), ("+Tis late.", *GO))
        # The last mark can also be the closer, so the row without it is the reply's own reading.
        self.assert_read("‘We were goin’\n\n‘Go,’ said Mara.", ("+We were goin’", *GO), ("+We were", "-goin’", *GO))
        self.assert_read("‘Tell the boys’ ’em again.\n\n‘Go,’ said Mara.", ("+Tell the boys’ ’em again.", *GO),
                         ("+Tell the boys ’em again.", *GO), ("+Tell the boys’ em again.", *GO))
        # The end of the next paragraph is open too.
        self.assert_read("‘We were goin’\n\n‘The boys’ boat sank. He sat.", ("+We were goin’", "+The boys’ boat sank. He sat."),
                         ("+We were", "-goin’", "+The boys’ boat sank. He sat."))
        self.assert_read(f"‘{LONG}’ said Mara.\n\n‘It is the boys’’\n\nHe left.",
                         (f"+{LONG}", "-said Mara.", "+It is the boys’", "-He left."),
                         (f"+{LONG}", "-said Mara.", "+It is the boys", "-He left."))

    def test_an_apostrophe_inside_a_sure_speech_is_no_border(self):
        for speech, *wrong in (
                ("I’m goin’ now.", ("+I’m goin’", "-now."), ("+I’m goin", "-now.")),
                ("Give ’em the boys’ boat.", ("+Give", "-em the boys’ boat."), ("+Give", "-’em the boys’ boat."),
                 ("+Give ’em the boys", "-boat.")),
                ("In the ’90s the boys’ boat sank.", ("+In the", "-90s the boys’ boat sank."))):
            self.assert_read(f"‘{speech}\n\n‘Go,’ said Mara.", ("+" + speech, *GO), *((*rows, *GO) for rows in wrong))

    def test_a_long_speech_is_no_narration_beside_another_speech(self):
        told = f"The boys’ father shouted, “Run!” while we stood on the quay. {LONG}"
        self.assert_read(f"‘{told}’ said Mara.\n\n‘And did you go?’ asked Idris.",
                         ("+" + told, "-said Mara.", "+And did you go?", "-asked Idris."),
                         (f"-‘{told}’ said Mara.", "+And did you go?", "-asked Idris."))
        plain = f"The boys’ boat was moored by the pier. {LONG}"
        self.assert_read(f"‘Go,’ said Mara.\n\n‘{plain}’ said Idris.", (*GO, "+" + plain, "-said Idris."),
                         (*GO, f"-‘{plain}’ said Idris."))

    def test_a_possessive_at_the_end_of_a_paragraph_ends_the_speech_or_not(self):
        # Both readings save every word and the apostrophe. The narrator reads a whole quotation without a tag by main's rule.
        self.assert_read("‘It is the boys’\n\n‘Go,’ said Mara.", ("+It is the boys’", *GO), ("+It is", "-the boys’", *GO))

    def test_a_quotation_told_inside_a_speech_keeps_its_marks(self):
        self.assert_read("‘ “Go,” he said.’", ("+“Go,” he said.",), ("-‘ “Go,” he said.’",), ("+Go,", "-he said."))
        self.assert_read("‘ “Go at once,” he told me, ’ said Idris.", ("+“Go at once,” he told me,", "-said Idris."),
                         ("-‘ “Go at once,” he told me, ’ said Idris.",))
        first, second = "“Hold fast!” cried the mate.", "The boys’ line parted a second later."
        self.assert_read(f"‘{first}\n\n‘{second}", ("+" + first, "+" + second), ("+" + first, "-‘" + second),
                         ("+Hold fast!", "-cried the mate.", "+" + second))
        self.assert_read("‘ “Go,” said I. “Now.”\n\n‘ “Stay,” said he.", ("+“Go,” said I. “Now.”", "+“Stay,” said he."))
        chunk = f"‘He said, “Drink the milk.”’\n\n‘{LONG}’ said Mara."
        self.assert_read(chunk, ("+He said, “Drink the milk.”", "+" + LONG, "-said Mara."), ("+He said,", "-Drink the milk.", "+" + LONG, "-said Mara."))
        # A reply that gives it a row without its marks gets them back.
        self.assertEqual((read_rows("+He said,", "+“Drink the milk.”", "+" + LONG, "-said Mara."), True),
                         self.run_step1(chunk, read_rows("+He said,", "+Drink the milk.", "+" + LONG, "-said Mara.")))

    def test_two_speeches_without_a_space_are_two_speeches(self):
        self.assert_read("‘Ready?’‘Always.’", ("+Ready?", "+Always."), ("+Ready?’‘Always.",), spells=(str,))

    def test_a_tag_behind_a_lost_closer_is_the_model_s_to_find(self):
        self.assert_read("‘Where is James’ hat? asked Clara.\n\n‘On the hall chair,’ said Arthur.",
                         ("+Where is James’ hat?", "-asked Clara.", "+On the hall chair,", "-said Arthur."),
                         ("+Where is James’ hat? asked Clara.", "+On the hall chair,", "+said Arthur."),
                         ("+Where is", "-James’ hat? asked Clara.", "+On the hall chair,", "-said Arthur."))

    def test_an_aside_between_dashes_does_not_change_another_paragraph(self):
        aside = ("+We had the worst time. My brother", "-—she looked at Idris—", "+never came home.")
        told = ("+He told me a story. “The boat leaks.” That was all.",)
        texts = {aside: "‘We had the worst time. My brother’—she looked at Idris—‘never came home.’",
                 told: "‘He told me a story. “The boat leaks.” That was all.’"}
        wrong_aside = ("+We had the worst time. My brother", "+—she looked at Idris—", "+never came home.")
        for pair in ((aside, told), (told, aside)):
            self.assert_read("\n\n".join(texts[rows] for rows in pair), pair[0] + pair[1],
                             sum((wrong_aside if rows is aside else rows for rows in pair), ()))
        self.assert_read("‘We lost the boat’—she looked at Idris—‘I said “no” and left.’",
                         ("+We lost the boat", "-—she looked at Idris—", "+I said “no” and left."))
        self.assert_read("It was the ‘Swallow’—an old boat.\n\n" + texts[told], ("-It was the ‘Swallow’—an old boat.", *told))

    def test_a_long_open_speech_with_a_quotation_passes(self):
        self.assert_read(f"‘{LONG} “Go,” she said to me.", (f"+{LONG} “Go,” she said to me.",),
                         (f"+{LONG}", "+Go,", "+she said to me."))

    def test_a_typed_quote_inside_a_speech_opens_a_word_or_stands_for_a_letter(self):
        only = (str,)
        self.assert_read("'She said 'no,' and left,' said Mara.", ("+She said 'no,' and left,", "-said Mara."),
                         ("+She said", "-no,", "+and left,", "-said Mara."), spells=only)
        self.assert_read("'We can't stop,' said Mara, 'and I won't. He thinks we're 'fraid.'",
                         ("+We can't stop,", "-said Mara,", "+and I won't. He thinks we're 'fraid."),
                         ("+We can't stop,", "-said Mara,", "+and I won't. He thinks we're", "-'fraid."), spells=only)
        self.assert_read("'Now o' 'em again'—she looked up—'and go.'", ("+Now o' 'em again", "-—she looked up—", "+and go."),
                         ("+Now o'", "-'em again'—she looked up—", "+and go."), spells=only)
        # The first mark stands for a letter, and it hides no speech behind it.
        self.assert_read("She paused, 'ere the door shut. 'Go,' said Mara. She left.",
                         ("-She paused, 'ere the door shut.", *GO[:1], "-said Mara. She left."),
                         ("-She paused,", "+ere the door shut.", "+Go,", "-said Mara. She left."), spells=only)

    def test_a_term_that_ends_like_a_speech_leaves_two_ends(self):
        # The marks come out even at the second mark, so the reply may end the speech at either.
        speech = "I would write 'please.' Can you spell 'thorough'?"
        self.assert_read(f"'{speech}'\n\n'Go,' said Mara.", ("+" + speech, *GO),
                         ("+I would write 'please.' Can you", "-spell 'thorough'?'", *GO), spells=(str,))
        speech = "I told 'em to write 'please.' Can you spell 'thorough'?"
        self.assert_read(f"'{speech}'\n\n'Go,' said Mara.", ("+" + speech, *GO), spells=(str,))
        speech = "I would write 'please.' Can you spell 'thorough'? 'Tis late."  # The mark of `'Tis` opens nothing.
        self.assert_read(f"'{speech}'\n\n'Go,' said Mara.", ("+" + speech, *GO), spells=(str,))
        # A tag behind the first mark shows that the speech ended there.
        self.assert_read("'It rained' he said, 'but the boys' hat is dry.'",
                         ("+It rained", "-he said,", "+but the boys' hat is dry."),
                         ("+It rained' he said, 'but the boys' hat is dry.",), spells=(str,))
        # The apostrophe of `goin'` is no closer in that count.
        self.assert_read("'He was goin' home. Well, she'—his hand rose—'she fell.'",
                         ("+He was goin' home. Well, she", "-—his hand rose—", "+she fell."),
                         ("+He was goin", "-home. Well, she'—his hand rose—", "+she fell."), spells=(str,))

    def test_a_mark_behind_a_letter_ends_the_term_before_the_speech(self):
        # The mark of `'Skipper'` has no punctuation before it, so the speech goes on behind it.
        speech = "Skipper taught me. 'Skipper' is my aunt. We can 'zamine the hull."
        self.assert_read(f"'Go,' said Mara. '{speech}'", (*GO, "+" + speech),
                         (*GO, "+Skipper taught me. 'Skipper' is my aunt. We can", "+zamine the hull."), spells=(str,))
        speech = "She could hardly say 'Yes'—and when it came it was hoarse."
        self.assert_read(f"'Was that the last?'\n\n'{speech}", ("+Was that the last?", "+" + speech),
                         ("+Was that the last?", "+She could hardly say 'Yes", "-—and when it came it was hoarse."), spells=(str,))

    def test_a_term_behind_a_word_does_not_go_on_in_the_next_paragraph(self):
        self.assert_read("The ‘boys’ sat. Mara left.\n\n‘Go,’ said Mara.", ("-The ‘boys’ sat. Mara left.", *GO),
                         ("-The", "+boys’ sat. Mara left.", *GO))

    def test_the_next_paragraph_can_explain_a_missing_closer(self):
        for speech in ("The wul’ was ready. He was loiterin’ in town.", "He was loiterin’ in town. ‘Terns’ are birds.",
                       "He was fond of the word ‘crusade.’ The wul’ was ready."):
            self.assert_read(f"‘{speech}\n\n‘Go,’ said Mara.", ("+" + speech, *GO),
                             ("+" + speech[:-5], "-" + speech[-5:], *GO), spells=(str,))

    def test_a_speech_behind_the_narration_is_saved_without_its_marks(self):
        text, rows = "‘The boys’ boat sank. He left. ‘Go,’ said Mara.", ["+The boys", "-boat sank. He left.", "+Go,", "-said Mara."]
        for go in ("+Go,", "+‘Go,’"):
            with self.subTest(go=go):
                self.assertEqual((read_rows(*rows), True), self.run_step1(text, read_rows(*rows[:2], go, rows[3])))

    def test_a_speech_may_have_lost_its_closer_before_the_next_one(self):
        rows = ("+It rained.", *GO, "+Then it stopped.")
        self.assert_read("‘It rained. ‘Go,’ said Mara.\n\n‘Then it stopped.’", rows,
                         ("-‘It rained. ‘Go,’ said Mara.", rows[-1]), ("+It rained.", "-‘Go,’ said Mara.", rows[-1]), spells=(str,))

    def test_a_letter_that_a_colon_announces_is_the_model_s_to_decide(self):
        text = "Mara read the letter:\n\n‘The boat is sold. Come home.’\n\n‘Go,’ said Mara."
        for sign in "+-":
            with self.subTest(sign=sign):
                self.assert_replies(text, ("-Mara read the letter:", sign + "The boat is sold. Come home.", *GO))

    def test_replies_that_stay_refused(self):
        """Each of them is right, but the marks show another reading. They were refused before #3784 as well."""
        for text, rows in (
                # The next paragraph reopens the speech, and that explains why the first one has no closer.
                ("‘I walked past the boys’ school. He nodded.\n\n‘Go,’ said Mara.",
                 ("+I walked past the boys’ school.", "-He nodded.", *GO)),
                # The closer stands behind the dash that belongs to the aside.
                ("‘We went home—’she looked up‘—and slept.’", ("+We went home—", "-she looked up", "+—and slept.")),
                # Typed marks do not show the border.
                ("'Ready?''Always.'", ("+Ready?", "+Always."))):
            with self.subTest(text=text):
                self.assertFalse(self.run_step1(text, read_rows(*rows))[1])
        # A typed mark before a word can be an apostrophe (`'It's late. 'Fraid so,' said Mara.`), so it stays in the row.
        self.assertEqual((read_rows("+It rained.", "+'Go,", "-said Mara.", "+Then it stopped."), True), self.run_step1(
            "'It rained. 'Go,' said Mara.\n\n'Then it stopped.'", read_rows("+It rained.", *GO, "+Then it stopped.")))

    def test_an_apostrophe_in_the_narration_opens_no_speech(self):
        for text in ("He saw the _Tern_'s crew.", "Smith & Co.'s boat sank.", "Mr. B—'s boat sank.", "_He_'ll go, he thought.",
                     "He wrote the I.O.U.‘s then.", "He rang on the 'phone. Mara sat.", "It is from the 'eighties, at least.",
                     "He set a light to ‘em. Mara sat.", "He sat. ‘Twas plain that she knew.", "He sat, 'stead of going.",
                     "He saw the 'Tern', 'mid the hills."):
            for go in ("‘Go,’ said Mara.", "'Go,' said Mara."):
                self.assert_read(f"{text}\n\n{go}", ("-" + text, *GO), spells=(str,))
            self.assert_read(text, ("-" + text,), spells=(str,))
        # Dutch starts a sentence or a name with `'t` and `'s`. A mark behind punctuation still shows a speech.
        for rows in (("-Mara wachtte in _'t Rode Huis_ bij de brug.",), ("-'t Was laat.", "-'t Regende nog."),
                     ("-'s Avonds kwam hij.", "-'s Morgens ging hij."), ("-‘t Was laat.", "-‘t Regende nog.")):
            with self.subTest(rows=rows):
                self.assert_read("\n\n".join(row[1:] for row in rows), rows, spells=(str,))
        self.assert_read("'t Is laat,' zei Mara. 'Ga!'", ("+t Is laat,", "-zei Mara.", "+Ga!"), spells=(str,))
        # The scan must not read `'s watched … and 'pumped` as the start of a quotation.
        self.assert_read("The Q.C.'s watched and 'pumped into' them. 'Go,' said Mara.", ("-The Q.C.'s watched and 'pumped into' them.", *GO),
                         ("-The Q.C.'s watched and 'pumped into' them. 'Go,' said Mara.",), spells=(str,))

    def test_a_german_closer_opens_no_speech(self):
        # `‚Komm!‘` ends with the sign that opens an English speech.
        for chunk, *right in (("‚Komm!‘, sagte er.", "+Komm!", "-, sagte er."),
                              ("Er rief: ‚Nein!‘, und ging hinaus.", "-Er rief:", "+Nein!", "-, und ging hinaus."),
                              ("‚Wo bist du?‘, fragte Anna. ‚Hier!‘, rief Karl.", "+Wo bist du?", "-, fragte Anna.", "+Hier!", "-, rief Karl."),
                              ("Warum denn nicht?‘, dachte Karl.", "+Warum denn nicht?", "-, dachte Karl."),
                              ("Aber ich –‘, dachte Karl.", "+Aber ich –", "-, dachte Karl."),
                              ("Er schwieg. _‚Nein!‘_, dachte er.", "-Er schwieg. _", "+Nein!", "-_, dachte er.")):
            self.assert_replies(chunk, right)
        for said, tail in itertools.product(("Aber ich!", "Aber ich?", "Aber ich.", "Aber ich …", "Aber ich –", "Aber ich–", "Aber ich—", "_Aber ich!_"),
                                            (", sagte er.", "; er ging.", " rief er.", "– er ging.", "—er ging.", ") Er ging.", "?", "/ Er ging.")):
            with self.subTest(said=said, tail=tail):
                self.assert_replies(f"Er stand auf. ‚{said}‘{tail}", ("-Er stand auf.", "+" + said, "-" + tail.strip()) if tail != "?"
                                    else ("-Er stand auf.", "+" + said))
        # Its opener can stand in the chunk before.
        for tail in (") Er ging.", "] Er ging.", "), und er ging.", ". Er ging.", "? Er ging."):
            with self.subTest(tail=tail):
                self.assert_replies("Wir gehen heim!‘" + tail, ("+Wir gehen heim!", "-" + tail))
        # In English this sign still opens before a pause, and also where the space before it is lost.
        self.assert_replies("‘...and the boys’ boat is gone.\n\n‘The boys’ hats too,’ said Mara.",
                            ("+...and the boys’ boat is gone.", "+The boys’ hats too,", "-said Mara."))
        self.assert_replies("‘Go.’ He sat down.‘We saw the boys’ boat, and it was gone,’ said Idris. ‘No.’",
                            ("+Go.", "-He sat down.", "+We saw the boys’ boat, and it was gone,", "-said Idris.", "+No."))
        self.assert_replies("‘Go.’ He sat down.‘...and the boys’ boat is gone,’ said Idris.",
                            ("+Go.", "-He sat down.", "+...and the boys’ boat is gone,", "-said Idris."))

    def test_the_narrator_may_quote_a_passage_that_the_chunk_edge_cuts(self):
        lead, passage = "The march went past the banners of the little King’s.", "‘In every street the boats lay under flags; and the best"
        later = (" of them lay by the bridge. The boys’ faces shone.’\n\nMara sat down.",)
        self.assert_replies(f"{lead} {passage}", (f"-{lead} {passage}",), later=later)
        self.assert_replies(f"{lead} {passage}", ("-" + lead, "+" + passage[1:]), later=later)
        # Beside another speech it is speech.
        self.assert_replies(f"{TAG}{passage}", (*TAG_ROWS, "+" + passage[1:]), (*TAG_ROWS, "-" + passage), later=later)
        self.assert_replies(f"‘Go,’ said Mara. {passage}", (*GO, "+" + passage[1:]), ("+Go,", f"-said Mara. {passage}"), later=later)

    def test_a_turned_apostrophe_opens_no_speech_at_the_end_of_a_chunk(self):
        # Automatic quotes turn the apostrophe of `'em` and `'89` into an opening mark. The paragraph can go on in the next chunk.
        for text in ("Get ‘em. Now. She turned.", "Back in ‘89 it was hot.", "The snow fell on ‘em.", "He walked in, ‘twas late.",
                     "They played rock ‘n’ roll. She turned."):
            for later in ("The watch went on.", "The watch went on. ‘Go,’ said Mara.", "‘Go,’ said Mara."):
                with self.subTest(text=text, later=later):
                    self.assert_replies(text, ("-" + text,), later=(later,))

    def test_a_capital_behind_a_comma_opens_a_speech(self):
        # `‘Till` is no turned apostrophe here.
        for word in ("Till then we wait.", "Twas a cold night.", "Round the back we wait."):
            for lead in ("He said, ", "He turned and said, "):
                self.assert_read(f"{lead}‘{word}\n\n‘Go,’ said Mara.", ("-" + lead.strip(), "+" + word, *GO), spells=(str,))
                with self.subTest(word=word, lead=lead):
                    self.assert_replies(f"{lead}‘{word}", ("-" + lead.strip(), "+" + word), later=("‘Then we go,’ said Mara.",))

    def test_a_closer_that_touches_the_next_word_ends_the_speech(self):
        for text in ("‘Wait for me,’she said. He left.", "‘Wait for me—’she said. He left.", "‘Wait for me!’she said. He left."):
            speech, tag = text[1:].split("’")
            self.assert_read(text, ("+" + speech, "-" + tag), (f"-{text}",))
            self.assert_read(f"{text}\n\n‘Go,’ said Mara.", ("+" + speech, "-" + tag, *GO), (f"-{text}", *GO))
        # Without a tag behind the dash the mark stands for a letter.
        self.assert_read("‘Well—’e won’t come,’ said Mara.", ("+Well—’e won’t come,", "-said Mara."), ("+Well—", "-’e won’t come,’ said Mara."))

    def test_a_closer_of_the_other_kind_leaves_the_end_to_the_reply(self):
        for text in ("‘I waited there. Nobody came.' He sighed.", "'I waited there. Nobody came.’ He sighed."):
            self.assert_read(text, ("+I waited there. Nobody came.", "-He sighed."), ("+I waited", "-there. Nobody came. He sighed."),
                             spells=(str,))

    def test_a_quoted_pause_behind_a_turned_apostrophe_is_read(self):
        # The mark of `‘Scuse` can open a speech, so the reply decides. The pause is a quotation of its own or part of the speech.
        text = "‘Scuse the mess. She turned. ‘…?’ He left."
        replies = (("-‘Scuse the mess. She turned.", "+…?", "-He left."), ("+Scuse the mess.", "-She turned.", "+…?", "-He left."),
                   ("+Scuse the mess. She turned. ‘…?’ He left.",))
        for later in ((), ("The watch went on.",), ("The watch went on. ‘Go,’ said Mara.",)):
            for rows in replies:
                with self.subTest(later=later, rows=rows):
                    self.assert_replies(text, rows, ("+Scuse the mess.", "+She turned.", "+…?", "+He left."), later=later)

    def test_the_first_half_of_a_cut_pause_is_speech(self):
        for text in ("He waited. ‘…", "They played rock ‘n’ roll. She turned. ‘…"):
            with self.subTest(text=text):
                self.assert_replies(text, ("-" + text[:-3], "+…"), ("-" + text,), later=("?’ He left.",))

    def test_a_speech_can_reopen_with_a_number(self):
        self.assert_read("‘Buy this:\n\n‘1 pound of salt.\n\n‘It costs 32 cents,’ said Mara.",
                         ("+Buy this:", "+1 pound of salt.", "+It costs 32 cents,", "-said Mara."),
                         ("+Buy this:", "-‘1 pound of salt.", "+It costs 32 cents,", "-said Mara."), spells=(str,))

    def test_a_quoted_word_beside_an_open_speech_is_no_speech_mark(self):
        for text in ("The feast was over.", "The witches’ feast was over."):
            self.assert_read(f"‘{text}\n\nHe saw “Tern” on the bow.\n\n‘Go,’ said Mara.",
                             ("+" + text, "-He saw “Tern” on the bow.", *GO), ("+" + text, "+He saw “Tern” on the bow.", *GO),
                             spells=(str,))

    def test_a_term_that_ends_with_a_letter_mark_does_not_settle_the_end(self):
        self.assert_read("‘He said ‘run’ to me.’ and all,’ said Idris.", ("+He said ‘run’ to me.’ and all,", "-said Idris."),
                         ("+He said ‘run’ to me.’ and all,", "+said Idris."))

    def test_a_later_end_does_not_prove_the_opener(self):
        # `boys'` makes the end of the speech sure, but it says nothing about the mark of `'phone`.
        text = "He rang on the 'phone. It was late."
        self.assert_read(f"{text}\n\n'The boys' hats fell,' said Mara.", ("-" + text, "+The boys' hats fell,", "-said Mara."), spells=(str,))
        # A `‘` before any other word is an opener, so the speech behind it is no narration.
        text = "He sat. ‘It was late."
        self.assert_read(f"{text}\n\n‘The boys’ hats fell,’ said Mara.", ("-He sat.", "+It was late.", "+The boys’ hats fell,", "-said Mara."),
                         ("-" + text, "+The boys’ hats fell,", "-said Mara."), spells=(str,))

    def test_the_second_speech_of_a_paragraph_is_no_narration(self):
        # The next paragraph explains the missing closer.
        for lead, tag in (("‘It rained,’ he went on.", "-he went on."), ("‘It rained,’ he went on,", "-he went on,")):
            self.assert_read(f"{lead} ‘Then it stopped.\n\n‘And we left.’", ("+It rained,", tag, "+Then it stopped.", "+And we left."),
                             ("+It rained,", f"{tag} ‘Then it stopped.", "+And we left."))

    def test_the_mark_of_a_dropped_letter_opens_nothing_inside_a_speech(self):
        # `rained,'` ends the first speech for sure, so the next paragraph goes on with the second one.
        self.assert_read("'It is late.\n\n'I told the boys' 'em it rained,' he went on. 'Then it stopped.\n\n'And we left.'",
                         ("+It is late.", "+I told the boys' 'em it rained,", "-he went on.", "+Then it stopped.", "+And we left."), spells=(str,))

    def test_no_quotation_leaves_a_speech_whose_end_is_open(self):
        # The scan reads `'s the _Tern_'` as a quotation, and its next one would hide the last speech from the gate.
        self.assert_read("'I told the boys' 'em the _Tern_'s the _Tern_'s crew,' said Mara, 'and nobody came.'",
                         ("+I told the boys' 'em the _Tern_'s the _Tern_'s crew,", "-said Mara,", "+and nobody came."), spells=(str,))

    def test_an_apostrophe_behind_a_speech_opens_no_speech(self):
        no = ("+No,", "-said Tom.")
        for text, *rows in (("'No,' said Tom.\n\nHe sat, 'stead of going.", *no, "-He sat, 'stead of going."),
                            ("‘No,’ said Tom. ‘Twas plain that she knew.", no[0], "-said Tom. ‘Twas plain that she knew."),
                            ("'No,' said Tom on the 'phone. Mara sat.", no[0], "-said Tom on the 'phone. Mara sat.")):
            self.assert_read(f"{text}\n\n'Go,' said Mara." if "'" in text else f"{text}\n\n‘Go,’ said Mara.", (*rows, *GO), spells=(str,))

    def test_a_typed_mark_between_a_dash_and_italics_opens(self):
        self.assert_read("It was 'more' than that—'_and then it stopped._' 'Go,' said Mara.",
                         ("-It was 'more' than that—", "+_and then it stopped._", *GO), spells=(str,))

    def test_a_speech_that_a_verb_announces_is_no_narration(self):
        for lead in ("She said,", "Mara turned to me and said:"):
            self.assert_read(f"{lead} ‘It rained. It was cold.\n\n‘Go,’ said Mara.", ("-" + lead, "+It rained. It was cold.", *GO),
                             (f"-{lead} ‘It rained. It was cold.", *GO))

    def test_the_second_speech_of_a_paragraph_can_go_on_in_the_next_one(self):
        # The mark behind `rained,` ends the first speech for sure, so the missing closer is the one of the second speech.
        rows = ("+No,", "-said Tom,", "+we must go.", "+It rained,", "-he went on.", "+Then it stopped.", "+And we left.")
        self.assert_read("‘No,’ said Tom, ‘we must go.\n\n‘It rained,’ he went on. ‘Then it stopped.\n\n‘And we left.’", rows,
                         (*rows[:3], "+It rained,’ he went on. ‘Then it stopped.", rows[-1]))

    def test_a_paragraph_that_starts_with_a_quoted_pause_is_read(self):
        # The search reads no quotation in `‘…’`, so the speech behind it starts the paragraph.
        self.assert_read("‘It rained.\n\n‘…’ ‘Go,’ said Mara.", ("+It rained.", "+…", *GO), ("+It rained.", "-‘…’", *GO))
        # Such a pause can also hold the paragraph break, and a speech opens right behind its closer.
        for text in ("‘‘‘—\n\n’‘‘", "‘No. ‘—\n\n’‘‘Go,’ said Mara."):
            with self.subTest(text=text):
                self.assertTrue(next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=True)))

    def test_an_opener_without_a_closer_does_not_reach_the_next_paragraph(self):
        # The marks come out even only behind the paragraph break.
        text = "'James' ''\n\n'"
        first, *_ = pq._get_single_turns([text], scanned={})
        self.assertLess(first[2], text.index("\n"))

    def test_double_quotes_around_a_quoted_pause_are_read_as_the_search_reads_them(self):
        # Without the marks of the pause `'!'`, the first double quote opens nothing. The search and the check must agree on that.
        for next_chunk in ("'", "Mara sat."):
            with self.subTest(next_chunk=next_chunk):
                first, second = pq.iter_chunk_quote_analyses(["\"'!''\"", next_chunk], auto_quote_roles=True)
                self.assertEqual(4, first["open_single_ranges"][0][0])
                self.assertIn("regions", second)

    def test_the_scan_never_goes_back(self):
        class Pieces(dict):
            reads = 0

            def get(self, at):
                self.reads += 1
                if self.reads > 20:
                    raise AssertionError("the scan reads the same mark again and again")
                return super().get(at)

        for piece in ((0, False), (0, True), (4, False), (3, True)):
            with self.subTest(piece=piece):
                pq._scan_single_quoted_speech_spans("Ada ‘Go.’", pieces=Pieces({4: piece}))

    def test_a_long_text_takes_a_time_in_step_with_its_length(self):
        texts = ("‘The boys’ tide came in. ‘Go,’ said Mara, ‘and it’s late.\n\n", "She sat. 'Go,' said Mara. ",
                 "'I would write 'please.' and go. ", "‘It rained. “Go,” she said. The boys’ boat left.\n\n")

        def get_seconds(text):
            start = time.process_time()
            next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=True))
            return time.process_time() - start

        for text in texts:
            text = (text * (40000 // len(text)))[:40000].strip()
            with self.subTest(text=text[:40]):
                short = min(get_seconds(text[:10000].strip()) for _ in range(3))
                # Four times the text: 4 when linear, 16 when each speech reads the whole text again.
                self.assertLess(min(get_seconds(text) for _ in range(3)), 10 * max(short, 0.01))


if __name__ == "__main__":
    unittest.main()
