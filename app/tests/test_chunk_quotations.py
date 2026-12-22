"""A chunk cut keeps a spoken quotation (#2491) and a company name (#2685) in one take."""
import unittest
from unittest.mock import patch

import dialogue_spans
import project
from project import MAX_CHUNK_CHARS, get_chunk_char_limit, group_into_chunks
from qwen_align import TTS_UNGUARDED_COMPANY_SUFFIXES, split_sentences
import stored_company_grouping


def entry(text, **fields):
    return {"speaker": "NARRATOR", "instruct": "", "text": text, **fields}


def get_cuts(*texts, limit=MAX_CHUNK_CHARS, **options):
    rows = [text if isinstance(text, dict) else entry(text) for text in texts]
    return [row["text"] for row in group_into_chunks(rows, max_chars=limit, **options)]


def get_letters(text):
    return "".join(filter(str.isalnum, text.replace("&", "and").casefold()))


# One plain sentence, and one quotation of several sentences, per shipped language.
LANGUAGES = {
    "en": ("He walked along the lane until the light went. ",
           "I will not go back there. Not for them. Not for anyone in that house."),
    "de": ("Er ging den Weg entlang, bis das Licht verschwand. ",
           "Ich gehe nicht zurück. Nicht für sie. Nicht für irgendwen in diesem Haus."),
    "fr": ("Il suivit le chemin jusqu’à la tombée du jour. ",
           "Je n’y retournerai pas. Pas pour eux. Pour personne dans cette maison."),
    "es": ("Siguió el camino hasta que se fue la luz. ",
           "No voy a volver allí. No por ellos. Por nadie de esa casa."),
    "it": ("Seguì il sentiero finché la luce non svanì. ",
           "Non tornerò laggiù. Non per loro. Per nessuno in quella casa."),
    "pt": ("Seguiu pelo caminho até a luz desaparecer. ",
           "Não vou voltar para lá. Não por eles. Por ninguém naquela casa."),
    "ru": ("Он шёл по дороге, пока не погас свет. ",
           "Я туда не вернусь. Не ради них. Ни ради кого в том доме."),
    "zh": ("他沿着小路一直走到天黑。", "我不会回到那里。不为他们。也不为那座房子里的任何人。"),
    "ja": ("彼は日が暮れるまで小道を歩いた。", "私はあそこへは戻らない。彼らのためでも。あの家の誰のためでもない。"),
    "ko": ("그는 해가 질 때까지 오솔길을 걸었다. ",
           "나는 그곳으로 돌아가지 않겠다. 그들을 위해서도. 그 집의 누구를 위해서도."),
}
MARKS = {
    "en": ('""', "“”", "‘’", "''"), "de": ("„“", "»«", "‚‘", "“”"),
    "fr": ("«»", "“”"), "es": ("«»", "“”", '""'), "it": ("«»", "“”", '""'),
    "pt": ("“”", "«»", '""'), "ru": ("«»", "„“", '""'),
    "zh": ("“”", "「」", "『』"), "ja": ("「」", "『』"), "ko": ("“”", '""', "‘’"),
}
# A dash line ends with the paragraph, and a reporting tag interrupts it.
DASH_TAGS = {
    "fr": ("Je n’ai rien vu ce jour-là", ", dit-il en se levant. — ", " — Il sortit. "),
    "es": ("No vi nada aquel día", " —dijo él al levantarse—. ", " —dijo ella. "),
    "it": ("Non ho visto niente quel giorno", ", disse lui alzandosi. — ", " — Uscì. "),
    "pt": ("Não vi nada naquele dia", ", disse ele ao levantar-se. — ", " — Saiu. "),
    "ru": ("Я ничего не видел в тот день", ", — сказал он, вставая. — ", " — Он вышел. "),
}
FILL, SPEECH = LANGUAGES["en"]
SPEECH_458 = " ".join(["We waited by the gate for the others to come home."] * 9)
LEAD_432 = "She read the sign above the door on the way in. " * 9
TAIL = "The road went on past the hills. " * 8


def get_leads(language, step=5):
    """Yield narration that makes the quotation start near, at and past the last fitting place."""
    fill, speech = LANGUAGES[language]
    limit = get_chunk_char_limit(fill + speech)
    for start in range(limit - len(speech) - 4, limit - 4, step):
        count, pad = divmod(start, len(fill))
        filler = "嗯" * pad if language in ("zh", "ja") else "x" * (pad - 1) + " " if pad else ""
        yield filler + fill * count


class ChunkQuotationTests(unittest.TestCase):
    def assert_whole(self, phrase, cuts, limit=MAX_CHUNK_CHARS):
        self.assertTrue(any(get_letters(phrase) in get_letters(cut) for cut in cuts), cuts)
        self.assertLessEqual(max(map(len, cuts)), limit)

    def test_the_example_from_the_issue_keeps_the_quotation_whole(self):
        text = 'He said, "Stop! Now." Then he left. ' + "The road went on past the hills. " * 20
        for limit in (18, 20, 24, 30, 40):
            with self.subTest(limit=limit):
                self.assert_whole("Stop! Now.", get_cuts(text, limit=limit), limit)
        self.assertEqual(["He said, ", '"Stop! Now." ', "Then he left. "], get_cuts(text, limit=20)[:3])

    def test_every_shipped_language_keeps_a_quotation_that_fits(self):
        for language, marks in MARKS.items():
            fill, speech = LANGUAGES[language]
            for opening, closing in marks:
                for lead in get_leads(language):
                    text = lead + opening + speech + closing + (" " if fill.endswith(" ") else "") + fill * 3
                    with self.subTest(language=language, marks=opening + closing, start=len(lead)):
                        cuts = get_cuts(text)
                        self.assert_whole(speech, cuts, get_chunk_char_limit(text))
                        self.assertEqual(get_letters(text), get_letters("".join(cuts)))

    def test_a_quotation_that_ends_before_the_limit_is_followed_by_the_cut(self):
        for language in ("en", "fr", "zh", "ja"):  # With and without a space after the mark.
            fill, speech = LANGUAGES[language]
            for opening, closing in MARKS[language]:
                first = next(get_leads(language)) + opening + speech + closing + (" " if fill.endswith(" ") else "")
                with self.subTest(language=language, marks=opening + closing):
                    self.assertEqual(first, get_cuts(first + fill * 3)[0])

    def test_reporting_words_stay_with_the_quotation_they_introduce(self):
        said = f"He put down the cup and said, “{SPEECH}” " + FILL.strip()
        self.assertEqual([FILL * 9, said], get_cuts(FILL * 9 + said))

    def test_a_quotation_past_the_limit_does_not_move_the_cut(self):
        text = "and we waited by the gate " * 19 + "when he said, “Stop. Now.” " + FILL * 3
        self.assertEqual("and we waited by the gate " * 19 + "when ", get_cuts(text)[0])
        self.assertEqual(get_cuts(text, keep_together=False), get_cuts(text))

    def test_french_spaces_inside_the_marks_belong_to_the_quotation(self):
        fill, speech = LANGUAGES["fr"]
        for space in (" ", "\u00a0", "\u202f"):
            for lead in get_leads("fr"):
                with self.subTest(space=space, start=len(lead)):
                    cuts = get_cuts(lead + "«" + space + speech + space + "» " + fill * 3)
                    self.assert_whole(speech, cuts)
                    self.assertFalse([cut for cut in cuts if cut.count("«") != cut.count("»")])

    def test_dash_speech_after_a_reporting_tag_stays_whole(self):
        for language, (first, tag, after) in DASH_TAGS.items():
            fill, speech = LANGUAGES[language]
            for size in range(330, 490, 20):
                lead = "— " + first
                while len(lead) + len(tag) < size:
                    lead += ", " + first[0].lower() + first[1:]
                with self.subTest(language=language, size=size):
                    self.assert_whole(speech, get_cuts(lead + tag + speech + after + fill * 3))

    def test_a_quotation_inside_a_quotation_belongs_to_the_outer_one(self):
        for quotation in ("“He told me, ‘Stay here. Do not move.’ Then he left us.” ",
                          "‘He told me, “Stay here. Do not move.” Then he left us.’ "):
            for lead in get_leads("en"):
                with self.subTest(quotation=quotation[:14], start=len(lead)):
                    self.assert_whole(quotation, get_cuts(lead + quotation + FILL * 3))

    def test_other_marks_later_in_the_chunk_change_nothing(self):
        later = FILL * 18 + "“Not now,” she said. ‘Later.’ 'Perhaps.' " + FILL
        for quotation in (f"'{SPEECH}' ", f"‘{SPEECH}’ ", f'"{SPEECH}" ', f"“{SPEECH}” "):
            for lead in get_leads("en"):
                with self.subTest(marks=quotation[0], start=len(lead)):
                    self.assert_whole(SPEECH, get_cuts(lead + quotation + later))

    def test_a_quotation_inside_a_story_longer_than_a_chunk_stays_whole(self):
        # Many books open each paragraph of a story with a mark and close only the last one.
        for before, opening, closing, after in ("“‘’”", "‘“”’", '"‘’"', "「『』」", ("“", "“", "”", ""), ("«", "«", "»", "")):
            language = "ja" if before == "「" else "en"
            fill, speech = LANGUAGES[language]
            quotation = opening + speech + closing
            for lead in get_leads(language):
                text = before + lead + quotation + (" " if language == "en" else "") + fill * 12 + after
                with self.subTest(marks=before + opening + closing + after, start=len(lead)):
                    cuts = get_cuts(text)
                    self.assertTrue([cut for cut in cuts if quotation in cut], cuts)
                    self.assertLessEqual(max(map(len, cuts)), get_chunk_char_limit(text))

    def test_a_quotation_inside_a_story_that_starts_late_is_found_where_it_is(self):
        inner = f"‘{SPEECH_458[:-1]},’"
        rest = "she said, walking slowly along the wall by the river towards the town. " + FILL * 9
        for before in ("Then he told it. ", "Then he told it once. "):  # The story starts at 17 and at 22.
            with self.subTest(before=before):
                cuts = get_cuts(f"{before}“Once, long ago, {inner} {rest}" + FILL * 2 + "”")
                self.assertEqual([before, "“Once, long ago, ", inner, rest], cuts[:4])

    def test_text_after_a_story_is_not_read_as_a_part_of_it(self):
        # “ closes a German quotation and opens an English one.
        fill, end = LANGUAGES["de"][0], "Dann ging er hinunter zum Fluss."
        self.assertEqual(["„" + fill * 9, fill * 2 + "“ " + fill * 7, fill + end],
                         get_cuts("„" + fill * 11 + "“ " + fill * 8 + end))

    def test_an_opening_mark_that_never_closes_marks_speech_to_the_end(self):
        lead = (FILL * 10).rstrip(" .") + ". "
        self.assertEqual([lead, "“" + SPEECH], get_cuts(lead + "“" + SPEECH))
        fits = "“" + FILL * 10 + "Not today and never tomorrow."
        self.assertEqual(MAX_CHUNK_CHARS, len(fits))
        self.assertEqual(["Oh. ", fits], get_cuts("Oh. " + fits))
        # Longer than one chunk: its sentence ends are the only good cuts, as before.
        long_tail = lead + "“" + FILL * 14
        self.assertEqual(get_cuts(long_tail, keep_together=False), get_cuts(long_tail))

    def test_the_cut_goes_right_before_or_after_when_no_sentence_ends_outside(self):
        for lead in ("She put down the cup and said to nobody in particular, ",
                     "Oh. She put down the cup and said to nobody in particular, ",
                     "When the last of the guests had gone home she turned to him and said: "):
            with self.subTest(lead=lead[:20]):
                self.assertEqual([lead, f'"{SPEECH_458}" '], get_cuts(f'{lead}"{SPEECH_458}" ' + FILL * 11)[:2])
        # The same goes for a quotation inside a story that is longer than a chunk.
        lead = "“She put down the cup and said to nobody in particular, "
        self.assertEqual([lead, f"‘{SPEECH_458}’ "], get_cuts(f"{lead}‘{SPEECH_458}’ " + FILL * 11 + "”")[:2])
        # The opening mark goes with its quotation, also when a space follows the mark.
        lead = "Elle posa la tasse et dit à personne en particulier : "
        for space in (" ", "\u00a0"):
            with self.subTest(space=space):
                text = f"{lead}«{space}{SPEECH_458}{space}» " + FILL * 11
                self.assertEqual([lead, f"« {SPEECH_458} »"], get_cuts(text)[:2])
        # So does the dash of a reply, which ends with its paragraph.
        lead, reply = "— Нет, — сказал он и, помолчав немного, добавил: ", "— " + " ".join([LANGUAGES["ru"][1]] * 8)
        self.assertEqual([lead, reply], get_cuts(lead + reply))
        reply = "— " + " ".join([LANGUAGES["ru"][1]] * 7) + " Я ни о чём не жалею, "
        tag = "— сказал он, медленно шагая вдоль старой каменной стены у самой реки к городу и глядя на огни."
        self.assertEqual([reply, tag], get_cuts(reply + tag))
        rest = "she said, walking slowly along the wall by the river towards the town. " + FILL.strip()
        for opening, closing in ('""', "''", "‘’"):
            speech = opening + SPEECH_458[:-1] + "," + closing
            with self.subTest(marks=opening + closing):
                self.assertEqual([speech, rest], get_cuts(speech + " " + rest))

        # A chunk that is full right after the closing mark needs no other cut.
        first = "彼は「" + "あ" * (get_chunk_char_limit("彼は言った") - 4) + "」"
        self.assertEqual(first, get_cuts(first + "と言って、" + "また道を歩いて" * 40)[0])

    def test_a_sentence_that_runs_on_across_a_tag_is_cut_at_a_sentence_end_inside(self):
        """Cutting `he said, | "that is all. Go."` would break a sentence in two."""
        for opening, closing in ("“”", '""', "«»"):
            first = f"{opening}Well,{closing} he said, {opening}that is all. " + FILL * 9
            rest = f"Go home now, all of you, and do not come back.{closing} " + FILL.strip()
            with self.subTest(marks=opening + closing, side="after the tag"):
                self.assertEqual([first, rest], get_cuts(first + rest))
            first = opening + FILL * 9
            rest = (f"Well,{closing} he said, walking slowly along the wall by the river towards the old town, "
                    f"{opening}that is all. Go.{closing} " + FILL.strip())
            with self.subTest(marks=opening + closing, side="before the tag"):
                self.assertEqual([first, rest], get_cuts(first + rest))
            # Without a sentence end inside, the cut before the quotation is still the best one.
            first = f"{opening}Well,{closing} he said, walking slowly along the wall by the river towards the old town, "
            rest = opening + "and we waited by the gate " * 17 + f"for you.{closing} " + FILL
            with self.subTest(marks=opening + closing, side="no sentence end inside"):
                self.assertEqual([first, rest], get_cuts(first + rest + FILL * 11)[:2])

    def test_i_continues_the_sentence_only_between_two_commas(self):
        """`I` is always a capital, so it does not show if `"If I had asked," he said, "I would know."` is one sentence."""
        speech = "“{0} should have been there. " + FILL * 9
        rest = "Go now, and do not come back.” " + FILL.strip()
        for before, tag, word, runs_on in (
                ("If I had asked,", "he said, ", "I", True), ("If I had asked,", "he said, ", "_I_", True),
                ("If I had asked,", "he said, ", "I’d say you", True), ("If I had asked,", "he said, ", "It", False),
                ("If I had asked,", "he said; ", "I", False), ("If I had asked—", "he said, ", "I", False)):
            with self.subTest(before=before, tag=tag, word=word):
                first, second = f"“{before}” {tag}", speech.format(word)
                self.assertEqual(first + second if runs_on else first, get_cuts(first + second + rest)[0])
        # An introduction is not the first half of a sentence.
        first, second = "She put down the cup and said, ", speech.format("I")
        self.assertEqual(first, get_cuts(first + second + rest)[0])

    def test_a_silent_reply_does_not_continue_the_sentence_before_it(self):
        first = f"“{SPEECH_458[:-1]},”"
        rest = "she said, walking slowly along the wall by the river, “…” and then she went home."
        self.assertEqual([first, rest], get_cuts(f"{first} {rest}"))

    def test_a_quotation_longer_than_a_chunk_is_cut_at_its_sentence_ends(self):
        long_speech = " ".join(["We waited by the gate for the others to come home."] * 24)
        for text in (f'"{long_speech}" ' + FILL * 3, f'He said, "{long_speech}"',
                     FILL * 4 + f"“{long_speech}” He left. " + FILL * 12):
            with self.subTest(text=text[:20]):
                cuts = get_cuts(text)
                self.assertLessEqual(max(map(len, cuts)), MAX_CHUNK_CHARS)
                self.assertFalse([cut for cut in cuts if not cut.rstrip(' "”').endswith(".")])
        # The rest of it is a quotation that fits, so that stays whole.
        rest, tag = FILL * 8 + "Not today,”", " said the old man who had walked all the way to the gate to tell them so" * 3
        self.assertEqual(["“" + FILL * 10, rest], get_cuts("“" + FILL * 10 + rest + tag)[:2])
        # With no sentence end at all, the bounded word cut remains.
        endless = '"' + "and we waited by the gate " * 60 + '" he said.'
        cuts = get_cuts(endless)
        self.assertLessEqual(max(map(len, cuts)), MAX_CHUNK_CHARS)
        self.assertEqual(get_letters(endless), get_letters("".join(cuts)))

    def test_apostrophes_and_measures_are_not_quotations(self):
        for text in ("'Twas the boys' own idea. They didn't ask the neighbours' leave, and it wasn't rock 'n' roll. ",
                     "’Twas the boys’ own idea. They didn’t ask the neighbours’ leave, and it wasn’t rock ’n’ roll. ",
                     "The door was 6' 2\" high and 30\" wide. He measured the 12\" board twice. Then he cut it. "):
            with self.subTest(text=text[:20]):
                self.assertEqual(get_cuts(text * 12, keep_together=False), get_cuts(text * 12))

    def test_quotations_as_long_as_a_chunk_follow_each_other_whole(self):
        for opening, closing in ("“”", '""', "‘’"):
            quotation = f"{opening}{FILL * 10}Not today, and not tomorrow.{closing}"
            self.assertEqual(MAX_CHUNK_CHARS, len(quotation))
            for space in (" ", "  "):  # A cut at the limit leaves the space to the next chunk.
                with self.subTest(marks=opening + closing, space=space):
                    takes = [quotation, quotation, quotation, FILL.strip()]
                    self.assertEqual(takes, get_cuts(space.join(takes)))

    def test_text_without_a_quotation_near_the_cut_is_cut_as_before(self):
        for language, (fill, _speech) in LANGUAGES.items():
            with self.subTest(language=language):
                self.assertEqual(get_cuts(fill * 40, keep_together=False), get_cuts(fill * 40))
        text = 'She said, "Come in. Sit down." He sat. ' + FILL * 20
        self.assertEqual(get_cuts(text, keep_together=False), get_cuts(text))

    def test_a_tiny_first_sentence_is_a_take_only_before_a_quotation_that_fits(self):
        fits = f'"{FILL * 10}Not today, and not tomorrow."'
        self.assertEqual(MAX_CHUNK_CHARS, len(fits))
        self.assertEqual(["Oh. ", fits, FILL.strip()], get_cuts(f"Oh. {fits} " + FILL.strip()))
        too_long = f'"{FILL * 24}Not today." '
        self.assertEqual('Oh. "' + FILL * 10, get_cuts("Oh. " + too_long + FILL)[0])
        # At limits this small, a sentence end is already the best cut.
        self.assertEqual("はい。", get_cuts("はい。今日は行きません。", limit=6, cjk_limits=False)[0])
        self.assertEqual("はい。今日は行き", get_cuts("はい。今日は行きません。", limit=8, cjk_limits=False)[0])
        # Eight characters are no longer tiny.
        endless = "and we waited by the gate " * 25
        self.assertEqual("He ran. ", get_cuts("He ran. " + endless)[0])
        self.assertTrue(get_cuts("Oh. " + endless)[0].startswith("Oh. and we waited"))

    def test_two_entries_share_a_chunk_up_to_the_limit_of_their_language(self):
        first = FILL * 5 + "She sat."
        second = (FILL * 5).ljust(MAX_CHUNK_CHARS - len(first) - 2, "x") + "."
        self.assertEqual([f"{first} {second}"], get_cuts(first, second))
        self.assertEqual([first, "x" + second], get_cuts(first, "x" + second))
        lines = LANGUAGES["zh"][0] * 10, LANGUAGES["zh"][0] * 9
        self.assertGreater(sum(map(len, lines)), get_chunk_char_limit(lines[0]))
        self.assertEqual(list(lines), get_cuts(*lines))

    def test_quotations_are_read_once_from_the_chunk_that_holds_them(self):
        """An edit in another line must not move this line's cuts, and long text stays affordable."""
        text = next(iter(get_leads("en"))) + f"“{SPEECH}” " + FILL * 60
        alone = get_cuts(text)
        # An unclosed mark elsewhere would change how a whole-book scan pairs the marks here.
        with_neighbour = group_into_chunks([entry("She read “the sign aloud.", speaker="Mara"), entry(text)])
        self.assertEqual(alone, [row["text"] for row in with_neighbour if row["speaker"] == "NARRATOR"])
        # A long story is read once more for the quotations inside it, however many marks stay open.
        for long_text, times in ((text, 1), (("“" + FILL * 4) * 30, 2)):
            with patch.object(dialogue_spans, "spoken_spans", wraps=dialogue_spans.spoken_spans) as reader:
                get_cuts(long_text, FILL)
            self.assertEqual(times, reader.call_count)


class LeftoverMarkTests(unittest.TestCase):
    """The voice model turns a take that is only "." or "—" into a stray sound, and so it does a stop at the start."""

    def get_checked_cuts(self, text, limit=MAX_CHUNK_CHARS):
        cuts = get_cuts(text, limit=limit)
        self.assertEqual("".join(text.split()), "".join("".join(cuts).split()))
        self.assertLessEqual(max(len(cut.strip()) for cut in cuts), get_chunk_char_limit(text, limit))
        self.assertFalse([cut for cut in cuts if not get_letters(cut)])
        return cuts

    @staticmethod
    def get_text(language, size, end):
        """Return ``size`` characters of narration."""
        fill = LANGUAGES[language][0]
        text = (fill * (size // len(fill) + 1))[:size - len(end)]
        return text[:-1] + ("嗯" if language in ("zh", "ja") else "x") + end

    def test_a_stop_after_the_closing_dash_of_a_tag_ends_that_take(self):
        for stop in (".", ",", ";", ":", "...", "!", "?", "…", "?!", "!…"):
            for dash in "—–":
                with self.subTest(dash + stop):
                    takes = [f"{dash}No {dash}dijo él{dash}{stop} ", "Mañana iré a verte. Adiós."]
                    self.assertEqual(takes, self.get_checked_cuts("".join(takes), 30))
        # A dash after a space opens speech.
        takes = ["—Hola —dijo él— ", "—…No sé si vendrá. Adiós."]
        self.assertEqual(takes, self.get_checked_cuts("".join(takes), 25))

    def test_a_stop_after_a_quotation_stays_with_it(self):
        for language, marks in MARKS.items():
            limit, is_wide = get_chunk_char_limit(LANGUAGES[language][0]), language in ("zh", "ja")
            for opening, closing in marks:
                for stop in "。，！…" if is_wide else (".", ",", "!", "…", "..."):
                    for size in range(limit - 4, limit + 1):
                        text = opening + self.get_text(language, size - 2, "！" if is_wide else "!") + closing + stop
                        with self.subTest(language=language, marks=opening + closing, stop=stop, size=size):
                            self.assertTrue(self.get_checked_cuts(text)[-1].endswith(closing + stop))
                            cuts = self.get_checked_cuts(text + ("" if is_wide else " ") + LANGUAGES[language][0] * 3)
                            self.assertFalse([cut for cut in cuts[1:] if cut.lstrip().startswith((closing, stop))])

    def test_marks_alone_are_never_a_take(self):
        for language, (fill, _speech) in LANGUAGES.items():
            limit, space = get_chunk_char_limit(fill), " " if fill.endswith(" ") else ""
            end = "." if space else "。"
            for mark in ("—", "…", "...", "–", "— …", "!"):
                full = self.get_text(language, limit, end)
                quotations = f"“{full[2:]}”"
                for name, text in (("after", f"{full} {mark}"), ("glued", full + mark), ("before", f"{mark} {full}"),
                                   ("between", f"{full}{space}{mark}{space}{full}"),
                                   ("before a quotation", f"{mark} {quotations} {fill}"),
                                   ("between quotations", f"{quotations} {mark} {quotations}"),
                                   ("without a sentence end", f"{full[:-1]}{full[-2]} {mark}")):
                    with self.subTest(language=language, mark=mark, place=name):
                        self.assertGreater(len(self.get_checked_cuts(text)), 1)

    def test_the_last_words_go_with_a_mark_that_does_not_fit(self):
        marks = " — — — —"
        fits = self.get_text("en", MAX_CHUNK_CHARS - len(marks), "that evening.") + marks
        self.assertEqual([fits], self.get_checked_cuts(fits))
        first, rest = self.get_checked_cuts("x" + fits)
        self.assertTrue(rest.endswith("that evening." + marks), rest)
        self.assertTrue(first.endswith("until the light went. "), first)
        # They may fill the take to the last character.
        self.assertEqual(["he left ", "A — — — — —!"], self.get_checked_cuts("he left A — — — — —!", 12))
        # Without spaces, one letter goes with the mark.
        self.assertEqual(["他很晚才回到家", "里。现在下雨"], self.get_checked_cuts("他很晚才回到家里。现在下雨", 24))

    def test_a_stop_after_a_space_ends_the_sentence_before_it(self):
        fill = "Il suivit le chemin , puis il s’arrêta ! Où allait-il ? « Je ne sais pas . » "
        for text in (fill * 20, "He waited all the time . . .and she did not mind . . . " * 30, "他沿着小路一直走 ，然後回家 。他很累 ．" * 30,
                     ("他沿着小路一直走" * 12 + " ，然後回家") * 6):
            for start in range(75):
                cuts = self.get_checked_cuts("x" * start + " " + text)
                with self.subTest(text=text[:12], start=start):
                    self.assertFalse([cut for cut in cuts[1:] if cut.lstrip()[0] in ".,!?。，．»"])

    def test_marks_after_a_quotation_and_a_space_stay_with_it(self):
        for limit, *takes in ((19, "“I left her ", "there” … ", "he went home."), (20, "“I left her there.” ", "… He went home."),
                              (21, "“I left her ", "there.” ?!? ", "He went home alone."),
                              (21, "« Où est-elle » ?!", "Il ne sait pas."), (21, "« Où est-elle » ! ?", "Il ne sait pas.")):
            with self.subTest(takes):
                text = " ".join(map(str.strip, takes))
                self.assertEqual([*map(str.strip, takes)], [cut.strip() for cut in self.get_checked_cuts(text, limit)])

    def test_a_mark_right_after_the_last_letter_that_fits_stays_with_it(self):
        full = "x" * MAX_CHUNK_CHARS
        for mark in "”’»)]}）」』】》。．，、；：！？.,;:!?…\"'“‘«":
            with self.subTest(mark):
                self.assertFalse([cut for cut in self.get_checked_cuts(f"{full}{mark} and then she left.") if cut.startswith(mark)])
        for mark in "\"'“‘«(":
            with self.subTest(mark, side="opens"):
                self.assertEqual([full, f"{mark}and then she left."], self.get_checked_cuts(f"{full}{mark}and then she left."))

    def test_an_ellipsis_in_an_unfinished_sentence_stays_with_the_text_before_it(self):
        for start in range(50):
            with self.subTest(start=start):
                cuts = self.get_checked_cuts("x" * start + " " + "and we waited by the gate … and she went on " * 30)
                self.assertFalse([cut for cut in cuts if cut.startswith("…")])

    def test_marks_that_open_a_sentence_stay_with_it(self):
        for text in ("Siguió el camino. … No sé si vendrá. ", "Siguió el camino. ...Y entonces se fue. ",
                     "Siguió el camino. ... Y entonces se fue. ", "The gap was small. .5 inches is not much. ",
                     "He left. (She stayed.) ", "Se fue. ¿Y ella? "):
            for start in range(45):
                with self.subTest(text=text, start=start):
                    book = "x" * start + " " + text * 30
                    self.assertEqual(get_cuts(book, keep_together=False), self.get_checked_cuts(book))

    def test_spaces_before_a_full_length_quotation_do_not_repeat_the_same_cut(self):
        quotation = f"“{self.get_text('en', MAX_CHUNK_CHARS - 2, '!')}”"
        for spaces in range(0, 20):
            text = " " * spaces + quotation + "."
            with self.subTest(spaces=spaces):
                cut = project.get_spoken_chunk_cut(text, MAX_CHUNK_CHARS, True, [(spaces, len(text) - 1)])
                self.assertTrue(text[:cut].endswith("until the light went. "))

    def test_a_run_of_marks_as_long_as_a_take_is_still_cut(self):
        for text in ("word " + "—" * 1200, "." * 700 + " word", "word" + "." * 900 + " and more",
                     "—" * 200 + "I" + "—" * 320):
            with self.subTest(text=text[:6]):
                cuts = get_cuts(text)
                self.assertEqual(get_cuts(text, keep_together=False), cuts)
                self.assertLessEqual(max(map(len, cuts)), MAX_CHUNK_CHARS)
        # One letter goes with as many marks as fit.
        lone = "I" + "!" * (MAX_CHUNK_CHARS - 1)
        self.assertEqual([FILL * 3, lone], get_cuts(FILL * 3 + lone))


class CompanyNameTests(unittest.TestCase):
    def assert_not_cut_after(self, name, cuts):
        self.assertFalse([cut for cut in cuts[:-1] if cut.rstrip().endswith(name)], cuts)
        self.assertLessEqual(max(map(len, cuts)), MAX_CHUNK_CHARS)

    def test_bros_is_a_company_suffix(self):
        for sign in ("Vale Bros. And Sons opened the shop again in the spring.",
                     "Vale Bros. and Sons opened the shop again in the spring.",
                     "Vale Bros. & Sons opened the shop again in the spring.",
                     "the old Vale Bros. supplies store on the corner of the street.",
                     "Vale Bros. Ltd. opened the shop again in the spring.",
                     "Vale Bros. Pictures opened the shop again in the spring.",
                     "VALE BROS. AND SONS OPENED THE SHOP again in the spring."):
            for lead in ("", "It said ", "It said that ", "It said there that "):
                with self.subTest(sign=sign[:20], lead=lead):
                    text = LEAD_432 + lead + sign + " " + TAIL
                    cuts = get_cuts(text)
                    self.assert_not_cut_after(sign.split(".")[0] + ".", cuts)
                    # The name keeps its own spelling: only the cutter reads another suffix.
                    self.assertEqual(get_letters(text), get_letters("".join(cuts)))
                    # The second cut of a longer line follows the same rule.
                    self.assertEqual([FILL * 10, *cuts], get_cuts(FILL * 10 + text))

    def test_bros_can_still_end_a_sentence(self):
        for lead in ("", "That day ", "Then that day "):
            with self.subTest(lead=lead):
                first = LEAD_432 + lead + "he met the Vale Bros. "
                rest = "The shop had closed for good that week, so nobody came to see it. " + TAIL.strip()
                self.assertEqual([first, rest], get_cuts(first + rest))

    def test_a_form_of_address_is_not_a_company(self):
        for lead in ("", "Then ", "And so "):
            for rest in ("The bus is here, and it will not wait for us if we are late again. ",
                         "And bring the ball with you, because the others have lost theirs. "):
                first = LEAD_432 + lead + "Come on, bros. "
                with self.subTest(lead=lead, rest=rest):
                    self.assertEqual([first, rest + TAIL.strip()], get_cuts(first + rest + TAIL))

    def test_the_aligner_still_reads_bros_as_a_plain_word(self):
        """Its sentence ranges are part of every saved Qwen timing, so this rule stays out of it."""
        text = "Vale Bros. And Sons opened the shop."
        self.assertEqual([text[:10], text[10:]], [text[start:end] for start, end in split_sentences(text)])

    def test_a_name_split_across_two_entries_stays_in_one_take(self):
        for suffix in ("Bros", "BROS", "Co", "Inc", "Ltd", "Corp"):
            for joiner in ("And", "and", "&"):
                first = LEAD_432 + f"The sign said Vale {suffix}."
                for ending in (", in gold letters. ", ", in tall gold letters over the door. "):
                    for rest in ([f"{joiner} Sons{ending}" + TAIL], [f"{joiner} Sons{ending.strip()}", TAIL]):
                        with self.subTest(suffix=suffix, joiner=joiner, ending=ending, entries=1 + len(rest)):
                            cuts = get_cuts(first, *rest)
                            self.assert_not_cut_after(suffix + ".", cuts)
                            self.assertEqual(get_letters("".join([first, *rest])), get_letters("".join(cuts)))

    def test_each_part_of_a_joined_name_knows_both_of_its_entries(self):
        rows = [entry(LEAD_432 + "The sign said Vale Bros."), entry("And Sons, in gold letters. " + TAIL)]
        chunks = group_into_chunks(rows, include_source_indices=True)
        self.assertEqual([[0, 1]] * len(chunks), [chunk["source_entry_indices"] for chunk in chunks])

    def test_only_one_name_joins_two_entries(self):
        sign, sons = LEAD_432 + "The sign said Vale Bros.", "And Sons, in gold letters. " + TAIL
        for name, rows in {
                "next entry starts a sentence": [entry(sign), entry("The shop had closed for good. " + TAIL)],
                "plain sentence before And": [entry(LEAD_432 + "He went out and on."), entry("And then he left. " + TAIL)],
                "short sentence before And": [entry("He went out."), entry("And then he left. " + TAIL * 2)],
                "company earlier in the entry": [entry(LEAD_432 + "Vale Bros. had closed."), entry("And then he left. " + TAIL)],
                "no full stop before And": [entry(LEAD_432 + "The sign was there and on"), entry(sons)],
                "closed quotation before And": [entry(LEAD_432 + "The sign said “Vale Bros.”"), entry(sons)],
                "next entry starts with a name": [entry(sign), entry("Andrew Hale ran it for years. " + TAIL)],
                "abbreviation before And": [entry(LEAD_432 + "He went on, and so on, etc."), entry("And then he left. " + TAIL)],
                "other speaker": [entry(sign), entry(sons, speaker="Mara")],
                "other delivery": [entry(sign), entry(sons, instruct="softly")],
                "pause between": [entry(sign, pause_after=700), entry(sons)],
                "heading": [entry(sign), entry("CHAPTER TWO"), entry(sons)]}.items():
            with self.subTest(name=name):
                self.assertEqual(group_into_chunks(rows, keep_together=False), group_into_chunks(rows))


class SavedChunkLayoutTests(unittest.TestCase):
    """A book saved before these rules keeps its cuts, and so its audio (#2491, #2685)."""

    QUOTED = FILL * 9 + f"Then he spoke. “{SPEECH}” " + FILL * 3
    SCRIPT = [entry(QUOTED), entry(LEAD_432 + "The sign said Vale Bros."), entry("And Sons, in gold letters. " + TAIL)]

    def test_the_former_layout_is_reproduced_exactly(self):
        old = get_cuts(*self.SCRIPT, keep_together=False)
        self.assertEqual(FILL * 9 + "Then he spoke. “I will not go back there. Not for them. ", old[0])
        self.assertEqual("Not for anyone in that house.” " + (FILL * 3).strip(), old[1])
        self.assertEqual(LEAD_432 + "The sign said Vale Bros.", old[2])
        self.assertTrue(old[3].startswith("And Sons, in gold letters. "))
        self.assertNotEqual(old, get_cuts(*self.SCRIPT))
        # Those cuts could also leave a mark alone.
        full = ("and we waited by the gate " * 20)[:MAX_CHUNK_CHARS - 5] + "went."
        self.assertEqual([full, "—"], get_cuts(full + " —", keep_together=False))
        self.assertEqual(["… ", full], get_cuts("… " + full, keep_together=False))

    def test_the_former_layout_is_recognised_right_after_the_current_one(self):
        for keep_together in (True, False):
            saved = group_into_chunks(self.SCRIPT, include_source_indices=True, keep_together=keep_together)
            profile, groups = project.find_stored_chunk_grouping(self.SCRIPT, saved, lambda a, b: a == b)
            self.assertEqual((keep_together, saved), (profile["keep_together"], groups))
        profiles = [tuple(profile[key] for key in ("sentence_cuts", "terminal_abbreviations", "keep_together"))
                    for profile in project.get_chunk_grouping_profiles([entry("One.", spoken=False)])]
        self.assertEqual([(True, True, True), (True, True, False), (True, False, False), (False, True, False)], profiles)

    def test_an_older_company_layout_is_found_with_the_former_cuts(self):
        """No build ever cut names in the way before #2546 and kept quotations together."""
        rows = [entry(LEAD_432 + "The sign on the wall said Vale Co. And Sons, in tall gold letters over the door. " + TAIL)]
        saved = group_into_chunks(rows, include_source_indices=True, keep_together=False,
                                  terminal_abbreviations=TTS_UNGUARDED_COMPANY_SUFFIXES)
        self.assertTrue(saved[0]["text"].endswith("Vale Co. "), saved[0]["text"])
        profile, groups = stored_company_grouping.find_stored_chunk_grouping(rows, saved, lambda a, b: a == b)
        self.assertEqual(saved, groups)
        self.assertFalse(profile["keep_together"])


if __name__ == "__main__":
    unittest.main()
