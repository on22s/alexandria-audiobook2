"""Exact source cuts for synthetic chat, game prompts and multilingual prose."""
import unittest

from hypothesis import example, given, strategies as st

import persona_validation as validation
from tests import hypothesis_profile  # noqa: F401 - activates the bounded profile


class PersonaSampleCutTests(unittest.TestCase):
    def assert_last_cut(self, expected, rest, extra):
        source = expected + rest
        cap = len(expected) + extra
        self.assertEqual(expected, validation.get_bounded_sample(source, cap, True))
        self.assertEqual([expected], validation.get_design_text_candidates([source], 1, cap, spoken_limit=True))
        self.assertEqual([expected], validation.get_ref_choice_candidates([source], 1, cap))

    def test_dialogue_keeps_closing_marks_and_stops_before_the_next_turn(self):
        for passage, rest in (
            ("先に行く。「待って……！」", "「今すぐ行くよ」"),
            ("好。她问：『真的吗？！』", "我没有回答。"),
            ("Attends. « Tu viens\u202f? »", " Il ouvre la porte."),
            ("Espera. ¿Vienes?", "¡Ya es tarde!"),
            ("Warte. „Kommst du?“", " Sie nickte."),
            ("Стой. Он крикнул: «Сюда!»", " Мы побежали."),
            ("تمهل. هل أنت مستعد؟", " لنذهب الآن."),
            ("रुको। हम आ गए हैं।", " चलो आगे।"),
            ("Wait. She asked, “Ready?”", "🙂 Then we ran."),
            ("Attends. Il répond «Oui !»", " — «À demain !»"),
            ('Wait. She asked, "Ready?"', "1️⃣ Next stage."),
            ("Wait. Ready🚀?", "Next stage."),
            ("Wait. Continue->?", "Next stage."),
            ("Wait. Continue=>!", "Next stage."),
            ("等一下。打开'https://a.test/page'再出发?", "3秒后走。"),
            ("先等等。请选择A/B?", "10秒后关闭。"),
            ("Wait. He called 'Now!'", " We ran."),
            ("Wait. **Run now!**", " We ran."),
            ("Wait. I thought…", " Maybe tomorrow."),
            ("等等。等等……", "「谁在说话？」"),
        ):
            with self.subTest(passage=passage):
                self.assert_last_cut(passage, rest, 2)
                self.assertEqual(passage, validation.get_bounded_sample(passage + rest, len(passage), True))

    def test_links_are_whole_in_the_word_fallback_and_can_end_a_sentence(self):
        for url in ("https://a.test/r.2?k=v", "<https://例.中国/D'東京?2!3>", "www.a.test/path?q=1"):
            with self.subTest(url=url):
                for position in range(1, len(url)):
                    self.assertEqual("Read", validation.get_bounded_sample("Read " + url, 5 + position))
                passage = "See " + url + "."
                self.assertEqual(passage, validation.get_bounded_sample(passage + " More text.", len(passage) + 4))
                self.assert_last_cut("Go. " + passage, " More text.", 4)

    def test_titles_and_enclosed_foreign_text_do_not_end_the_outer_clause(self):
        for stem, tail in (
            ("Спроси у проф.", " Иванова о книге."),
            ("Позвони доц.", " Петрову завтра."),
            ("Уточни у ПРОФ.", " Н. Иванова."),
            ("Ask Dr.", " Kim tomorrow."),
            ("Habla con la Sra.", " López esta noche."),
            ("Read «Πού πας;»;", " then leave."),
            ("Read («Πού πας;»);", " then leave."),
            ("Read «Πού πας;»", " and then leave."),
            ("Read the word λόγος;", " then leave."),
            ("Check 3.14;", " then leave."),
            ("Set A→?3/4", " and continue."),
            ("Test x!=y", " before saving."),
        ):
            with self.subTest(stem=stem):
                self.assert_last_cut("Wait.", " " + stem + tail, len(stem) + 3)
        self.assert_last_cut("Стой.", " Спроси у проф. Иванова о книге.", len(" Спроси у проф."))
        self.assert_last_cut("Стой.", " Спроси у проф. Н. Иванова о книге.", len(" Спроси у проф. Н. Ива"))
        self.assert_last_cut("Стой.", " Он стал доц. Завтра первая лекция.", len(" Он стал доц.") + 4)
        self.assert_last_cut("Wait.", " Enter A→?3/4 to start.", len(" Enter A→?"))
        self.assertEqual("Спроси у", validation.get_bounded_sample("Спроси у проф. Иванова", len("Спроси у проф. Ив")))
        self.assertEqual("Find Dr. Kim", validation.get_bounded_sample("Find Dr. Kim now", len("Find Dr. Kim")))
        self.assertEqual("Meet Dr. Kim at noon.", validation.get_bounded_sample(
            "Meet Dr. Kim at noon. Bring the letter.", 26))

    def test_greek_question_mark_ends_a_greek_sentence_but_not_the_clause_around_it(self):
        for mark in (";", "\u037e"):
            self.assert_last_cut("Περίμενε. Θέλεις τσάι" + mark, " Πάμε τώρα.", 4)
            self.assert_last_cut("Wait. She asked „Θέλεις τσάι" + mark + "“", " Then we left.", 4)
            self.assert_last_cut("Wait.", " Read («Πού πας" + mark + "»); then leave.", 16)

    def test_stat_boxes_keep_values_and_closing_brackets_together(self):
        for box in ("[Level up!]", "[HP: 3.5 → 4.0]", "【魔力 +5】", "[Continue? Y/N]"):
            with self.subTest(box=box):
                self.assert_last_cut("Go. " + box, "[Next reward: 12]", 6)
                self.assert_last_cut("Go.", " " + box + " later.", len(box))
        self.assertEqual("Stats", validation.get_bounded_sample("Stats [HP: 120 / 300]", 16))
        self.assert_last_cut("Wait.", " Use [any] word in the list.", 14)
        self.assert_last_cut("Wait.", " Read [the rules](https://example.test) first.", 21)

    def test_timestamps_are_prefixes_and_only_outer_stat_rows_end_a_sample(self):
        prefix = "[18:02] Mira: I left the"
        self.assert_last_cut(prefix, " spare keys at the station. Check there.", 30 - len(prefix))
        row = "Go. [Inventory: [Swords: 2] | Shields: 1]"
        self.assert_last_cut(row, "[Next reward: 12]", 45 - len(row))
        self.assert_last_cut("Go.", row[3:] + "[Next reward: 12]", 28)
        self.assert_last_cut("Go. 【HP: [Base: 2] + 1】", "［MP: 4］", 2)
        self.assert_last_cut("Go.", " Meet at [18:02] by the bridge.", 17)
        self.assert_last_cut("Go.", " [18:02][Mira] Come home now.", 10)

    def test_wrapped_prose_continues_until_a_paragraph_or_explicit_turn(self):
        prefix = "The boat lay low in the water\nand drifted out of"
        self.assert_last_cut(prefix, " sight. We stood on the pier.", 52 - len(prefix))
        for gap in ("\n", "\r\n", "\r", "\u2028"):
            with self.subTest(gap=gap):
                self.assert_last_cut("Wait.", " The boat" + gap + "was drifting away.", 16)
                self.assert_last_cut("Wait. The boat", gap + "  " + gap + "A new paragraph.", 10)
                self.assert_last_cut("Wait. The boat", gap + "[18:02] Mira: come back.", 6)
                self.assert_last_cut("Wait. The boat", gap + "[XP +10]", 4)

    def test_colon_in_a_continuation_does_not_make_it_a_speaker(self):
        prefix = "The harbor report listed two items\nunder repairs: the roof and the"
        self.assert_last_cut(prefix, " door. Then it was filed.", 68 - len(prefix))
        self.assert_last_cut("Wait.", " We still needed\r\ntwo things: paint and nails.", 32)
        self.assert_last_cut("The report listed\nrepairs: paint", " and nails.", 2)
        self.assert_last_cut("Nora: I am here", "\nmira: meet me now.", 12)
        for label in ("@mira", "[18:02] mira", "[18:02] Mira Lee"):
            with self.subTest(label=label):
                self.assert_last_cut("Wait. The boat", "\n" + label + ": come back.", len(label) + 6)
        for label in ("Mira", "Mira Lee", "Mira de León", "ALICE"):
            with self.subTest(label=label):
                rest = "\n" + label + ": come back."
                self.assert_last_cut("Nora: Wait. The boat", rest, len(label) + 6)
                self.assert_last_cut("Wait.", " The boat" + rest, len(" The boat") + len(label) + 6)

    def test_turn_labels_need_context_across_a_hard_wrap(self):
        first = "alice smith: I left the keys at home"
        for label in ("bob jones", "van Helsing", "Clara West"):
            with self.subTest(label=label):
                if label == "Clara West":  # Lowercase names look like a wrapped phrase, so the line goes on.
                    self.assert_last_cut(first, "\n" + label + ": Check your bag before you go.", 59 - len(first))
                self.assert_last_cut("The gallery listed pieces by\n" + label + ": a sketch", " and a print.", 2)
        self.assert_last_cut(first + "\nbob jones: Check your", " bag before you go.", 3)
        self.assert_last_cut("[17:20] van Helsing: I left the keys\non the table", "\nBob Jones: Check again.", 17)
        self.assert_last_cut("The harbor report listed two items\nunder repairs: the roof and the",
                             " door. Then it was filed.", 2)

    def test_wrapped_phrases_inside_a_speaker_turn_are_not_new_speakers(self):
        first = "Alice: We catalogued two pieces"
        for phrase in ("by Clara West", "from the gallery", "under repairs", "and three books", "the originals"):
            with self.subTest(phrase=phrase):
                prefix = first + "\n" + phrase + ": a sketch"
                self.assert_last_cut(prefix, " and a print.", 3)
                self.assert_last_cut(prefix + " and a print", "\nBob Jones: Where are they?", 15)
        for name in ("bob", "Bob Jones", "The Curator", "Mira de Winter", "[18:02] by Clara West"):
            with self.subTest(name=name):
                self.assert_last_cut(first, "\n" + name + ": Where are they?", len(name) + 10)
        self.assert_last_cut("Alice: I saw “Nightfall”", "\nThe Curator: Where was it?", 18)

    @given(st.sampled_from(("mira", "Clara West", "The Night Guard")),
           st.sampled_from(("\n", "\r\n", "\u2028")), st.sampled_from(("", "[18:02] ")))
    @example("The Night Guard", "\n", "")
    def test_established_speaker_returns_after_an_unfinished_turn(self, label, gap, stamp):
        first = stamp + label + ": Hold it there"
        passage = first + gap + "Alice Smith: I need another minute"
        rest = gap + label + ": We can wait a while."
        self.assert_last_cut(passage, rest, 20)
        self.assertEqual(first, validation.get_bounded_sample(passage + rest, len(passage) + 20))

    def test_only_recognized_turns_establish_labels(self):
        passage = "Alice: Wait\n[18:02] The\t Curator: Hold on\nBob: Just a minute"
        self.assert_last_cut(passage, "\nThe Curator: We can wait.", 16)
        prose = "Alice: Two pieces\nby Clara West: one print and two more\nby Clara West: a sketch"
        self.assert_last_cut(prose, " and a painting.", 3)

    def test_emphasis_closes_with_the_sentence_and_keeps_identifiers_literal(self):
        for marked in ("_Run now!_", "~~Run now!~~", "*Run now!*", "**Run now!**",
                       "**Run *now!***", "***Run now!***", "_Run **now!**_", "~~Run _now!_~~"):
            with self.subTest(marked=marked):
                self.assert_last_cut("Wait. " + marked, " We ran upstairs.", 3)
                self.assertEqual(marked, validation.get_bounded_sample(marked + " We ran upstairs.", len(marked)))
        self.assert_last_cut("Wait.", " Check user_name and user_id before continuing.", 22)
        self.assert_last_cut("Wait. Check user_name!", " We ran upstairs.", 3)
        self.assert_last_cut("Wait.", " Ready?_user_name follows.", 12)

    def test_leading_link_must_fit_in_full_or_drop_out_of_selection(self):
        url = "https://example.test/quest?mode=hard&step=2"
        for link in (url, "<" + url + ">", "www.example.test/quest?mode=hard&step=2"):
            line = link + " is the link for tonight."
            for cap in (1, 32, len(link) - 1):
                with self.subTest(link=link, cap=cap):
                    self.assertEqual("", validation.get_bounded_sample(line, cap))
                    self.assertEqual([], validation.get_ref_choice_candidates([line], min(12, cap), cap))
                    self.assertEqual([], validation.get_design_text_candidates([line], 1, cap))
            self.assert_last_cut(link, " is the link for tonight.", 0)
        self.assertEqual("", validation.get_bounded_sample("https://[2001:db8::1]/page", 14))

    @given(st.sampled_from(("[]", "()")), st.sampled_from((",", ";", ".")),
           st.sampled_from(("https://example.test/x", "https://en.wikipedia.org/wiki/Foo_(bar)",
                            "https://[2001:db8::1]/a[b]/x", "www.example.test/a(b(c)d)")))
    @example("[]", ",", "https://example.test/x")
    @example("()", ",", "https://example.test/x")
    def test_wrapped_link_fits_whole_or_drops_out(self, pair, mark, url):
        wrapped = pair[0] + url + pair[1]
        rest = mark + " then go outside."
        self.assert_last_cut(wrapped, rest, 0)
        for cap in (1, len(wrapped) - 2, len(wrapped) - 1):
            line = wrapped + rest
            self.assertEqual("", validation.get_bounded_sample(line, cap))
            self.assertEqual([], validation.get_ref_choice_candidates([line], min(12, cap), cap))
            self.assertEqual([], validation.get_design_text_candidates([line], 1, cap))

    def test_protected_span_keeps_only_a_meaningful_prefix(self):
        url = "https://en.wikipedia.org/wiki/Foo_(bar)"
        for mark in (",", ";", "."):
            self.assert_last_cut("See " + url, mark + " then go outside.", 0)
        self.assert_last_cut("See " + url + ".", " Then go outside.", 0)
        self.assert_last_cut("See", " (" + url + "), then go outside.", 15)
        for prefix in ("“", "  ( ", "[ ", "—  "):
            with self.subTest(prefix=prefix):
                self.assertEqual("", validation.get_bounded_sample(prefix + url, 12))

    @given(st.lists(st.sampled_from(("()", "[]", "{}", "<>", '""', "''", "“”")), max_size=4),
           st.sampled_from(("https://example.test/x", "https://example.test/go?q=(business))+ok",
                            "https://[2001:db8::1]/a(b)", "www.example.test/a[b]c")))
    @example([], "https://example.test/go?q=(business))+ok")
    @example(["()"], "https://example.test/go?q=(business))+ok")
    @example(["()", "<>"], "https://example.test/go?q=(business))+ok")
    @example(["()", "[]"], "https://example.test/x")
    @example(["[]"], "https://example.test/a[b]c")
    def test_only_the_complete_link_and_all_its_wrappers_can_fit(self, pairs, url):
        link = "".join(p[0] for p in pairs) + url + "".join(p[1] for p in reversed(pairs))
        rest = ", then go outside." if pairs else " and then go outside."
        self.assert_last_cut(link, rest, 0)
        self.assert_last_cut("See " + link, rest, 0)
        for cap in range(1, len(link)):
            self.assertEqual("", validation.get_bounded_sample(link + rest, cap))
            self.assertEqual("See", validation.get_bounded_sample("See " + link + rest, 4 + cap))
        self.assertEqual([], validation.get_ref_choice_candidates([link + rest], 1, len(link) - 1))

    @given(st.sampled_from(("https://example.test/x", "www.example.test/x?q=(business))+ok",
                            "https://例.test/東京%3E")), st.sampled_from(("", "See ")))
    @example("https://example.test/x", "")
    def test_link_ends_at_its_angle_bracket_or_adjacent_prose(self, url, intro):
        for link, rest in (("<" + url + ">", ">>Next stage unlocks."), (url, "<br>Next stage unlocks."),
                           (url, "。次の手順を確認してください。")):
            self.assert_last_cut(intro + link, rest, 0)
            self.assertEqual(intro.strip(), validation.get_bounded_sample(
                intro + link + rest, len(intro + link) - 1))
        self.assert_last_cut(intro + "<" + url + ">", ">>Next stage unlocks.", 4)
        self.assert_last_cut(intro + url + "。", "次の手順を確認してください。", 2)

    def test_cjk_punctuation_after_a_link_is_outside_the_url(self):
        for mark in "。、！？」』】），；：":
            with self.subTest(mark=mark):
                self.assert_last_cut("See https://example.test/x", mark + "次の手順を確認してください。", 0)
        self.assert_last_cut("https://example.test/x。", "次の手順を確認してください。", 0)
        self.assert_last_cut("「https://example.test/x」", "。次の手順を確認してください。", 0)
        self.assert_last_cut("See https://例.test/検索?q=東京！", "次の手順を確認してください。", 2)

        rest = "については Help をご覧ください。"
        for opener, closer in (("「", "」"), ("（", "）"), ("“", "”")):
            with self.subTest(opener=opener):
                inner = f"See {opener}https://example.test/wiki/{opener}東京{closer}"
                link = f"{inner}！案内{closer}"
                self.assertEqual("See", validation.get_bounded_sample(link + rest, len(inner), True))
                self.assert_last_cut(link, rest, 0)

    @given(st.sampled_from(("business", "業務")), st.integers(1, 3),
           st.sampled_from(("+ok", "&lang=ja", "/続き", "%2B続き")))
    @example("business", 1, "+ok")
    @example("業務", 2, "+ok")
    def test_wrapped_query_continuation_before_adjacent_prose(self, term, extra_closers, continuation):
        url = f"https://example.test/go?q=({term})" + ")" * extra_closers + continuation
        link = f"See ({url})"
        rest = "については Help をご覧ください。"
        self.assert_last_cut(link, rest, 0)
        for cap in range(4, len(link)):
            self.assertEqual("See", validation.get_bounded_sample(link + rest, cap, True))

    @given(st.sampled_from(("()", "（）")), st.sampled_from(("電子版", "digital")),
           st.sampled_from(("紙版", "print")), st.sampled_from(("", "については Help をご覧ください。")))
    @example("（）", "電子版", "紙版", "については Help をご覧ください。")
    def test_slash_between_labels_stays_outside_the_wrapped_link(self, pair, first, second, rest):
        opener, closer = pair
        intro = f"資料{opener}{first}"
        prefix = f"{intro} {opener}https://example.test/ebook{closer}"
        tail = f"/{second}{closer}{rest}"
        self.assert_last_cut(prefix, tail, 0)
        self.assertEqual(intro, validation.get_bounded_sample(prefix + tail, len(prefix) - 1))
        # Without an enclosing label the same slash continues the path.
        path = f"See {opener}https://example.test/ebook{closer}"
        self.assertEqual("See", validation.get_bounded_sample(path + tail, len(path)))
        self.assert_last_cut(f"{path}/{second}{closer}", rest + " More.", 0)

    @given(st.lists(st.integers(1, 5), min_size=1, max_size=4),
           st.sampled_from(("east", "東")), st.sampled_from(("", "See ")))
    @example([1], "east", "See ")
    def test_nested_query_values_fit_only_with_the_final_wrapper(self, depths, value, intro):
        params = ["&next=" + "(" * depth + value + ")" * depth for depth in depths]
        link = intro + "(https://example.test/go?q=(business))" + ")".join(params) + ")"
        rest = "については Help をご覧ください。"
        self.assert_last_cut(link, rest, 0)
        for cap in range(len(intro) + 1, len(link)):
            self.assertEqual(intro.strip(), validation.get_bounded_sample(link + rest, cap, True))

    def test_deep_query_values_do_not_split_at_an_earlier_closer(self):
        start = "See (https://example.test/go?q=(business))"
        incomplete = start + "&next=" + "(" * 4096 + "east"
        link = incomplete + ")" * 4097
        rest = "については Help をご覧ください。"
        for query in (incomplete, link[:-1], link):
            self.assertEqual("See", validation.get_bounded_sample(query + rest, len(start)))
        self.assertEqual(link, validation.get_bounded_sample(link + rest, len(link)))
        self.assertEqual("See", validation.get_bounded_sample(link + " More.", len(link) - 1))
        self.assertEqual(link, validation.get_bounded_sample(link + " More.", len(link)))

    def test_only_the_outer_label_takes_a_slash_from_a_path(self):
        intro = "Formats (digital "
        prefix = intro + "(https://example.test/guide)"
        link = prefix + "/chapter)"
        tail = "/print)については Help をご覧ください。"
        self.assertEqual(intro.strip(), validation.get_bounded_sample(link + tail, len(prefix)))
        self.assert_last_cut(link, tail, 0)
        # A closed label before the link cannot take its final parenthesis.
        link = "See (digital) (https://example.test/guide)/chapter)"
        self.assert_last_cut(link, "については Help をご覧ください。", 0)

    @given(st.sampled_from((("()", "."), ("()", "!"), ("()", "?"), ("()", "..."),
                            ("[]", "!"), ("“”", "!"), ("（）", "。"), ("「」", "。"))),
           st.sampled_from(("https://example.test/ebook", "https://en.wikipedia.org/wiki/Foo_(bar)",
                            "https://example.test/go?q=(a))&b=(c)")))
    @example(("()", "."), "https://example.test/ebook")
    @example(("（）", "。"), "https://example.test/ebook")
    def test_wrapped_link_keeps_terminal_sentence_stop_inside_its_wrapper(self, pair_stop, url):
        (opener, closer), stop = pair_stop
        first = f"See {opener}{url}{stop}{closer}"
        rest = " Next sentence." if stop.isascii() else " 次の文が続きます。"
        # At " Next" ordinary word wrapping can hide a swallowed sentence stop.
        for extra in ((5, 9) if stop.isascii() else (5,)):
            cap = len(first) + extra
            for latest in (False, True):
                self.assertEqual(first, validation.get_bounded_sample(first + rest, cap, latest))
            self.assertEqual([first], validation.get_design_text_candidates([first + rest], 1, cap))

    def test_slash_label_cuts_stay_monotonic_at_the_outer_closer(self):
        compact = "資料（電子版 （https://example.test/ebook）/紙版）"
        prefix = "Formats (digital (https://example.test/ebook)"
        english = prefix + "/print) later."
        for latest in (False, True):
            for cap in range(len(compact) - 2, len(compact) + 1):
                self.assertEqual(compact[:cap], validation.get_bounded_sample(compact, cap, latest))
            for cap in range(len(prefix), len(prefix + "/print)") + 1):
                self.assertEqual(prefix, validation.get_bounded_sample(english, cap, latest))
        stopped = "Formats (digital (https://example.test/ebook)/print!) Next sentence."
        self.assertEqual("Formats (digital (https://example.test/ebook)/print!)",
                         validation.get_bounded_sample(stopped, len(stopped) - 5, True))

    def test_slash_label_uses_only_unclosed_outer_labels_on_the_same_line(self):
        nested = "補足（資料（電子版 （https://example.test/ebook）/紙版））については Help をご覧ください。"
        nested_prefix = "補足（資料（電子版 （https://example.test/ebook）"
        self.assert_last_cut(nested_prefix, nested[len(nested_prefix):], 0)
        # An extra closer beyond the outer depth still belongs to the link.
        extra = "Formats (digital (https://example.test/guide)/chapter)) later."
        self.assertEqual("Formats (digital", validation.get_bounded_sample(extra, len("Formats (digital (https://example.test/guide)"), True))
        self.assertEqual("Formats (digital (https://example.test/guide)/chapter)",
                         validation.get_bounded_sample(extra, len("Formats (digital (https://example.test/guide)/chapter)"), True))
        # Outer wrappers do not cross line breaks, empty wrappers, or query segments.
        multiline = "Formats (digital\n(https://example.test/ebook)/print)については Help をご覧ください。"
        self.assertEqual("Formats (digital", validation.get_bounded_sample(multiline, len("Formats (digital\n(https://example.test/ebook)"), True))
        blank = "Formats ( (https://example.test/ebook)/print)については Help をご覧ください。"
        self.assertEqual("Formats (", validation.get_bounded_sample(blank, len("Formats ( (https://example.test/ebook)"), True))
        queried = "Formats (digital (https://example.test/ebook)/print?a=1)については Help をご覧ください。"
        self.assertEqual("Formats (digital", validation.get_bounded_sample(queried, len("Formats (digital (https://example.test/ebook)"), True))

    def test_adjacent_slash_separated_wrapped_links_stay_distinct(self):
        pair_jp = "資料（https://example.test/a）/（https://example.test/b）については Help をご覧ください。"
        self.assert_last_cut("資料（https://example.test/a）", pair_jp[len("資料（https://example.test/a）"):], 0)
        self.assert_last_cut("資料（https://example.test/a）/（https://example.test/b）", "については Help をご覧ください。", 0)
        labeled_jp = "資料（電子版（https://example.test/ebook）/紙版（https://example.test/print））については Help をご覧ください。"
        self.assert_last_cut("資料（電子版（https://example.test/ebook）", labeled_jp[len("資料（電子版（https://example.test/ebook）"):], 0)
        self.assert_last_cut("資料（電子版（https://example.test/ebook）/紙版（https://example.test/print）", "）については Help をご覧ください。", 0)
        self.assert_last_cut("See (https://example.test/a)", "/(https://example.test/b) next.", 0)
        self.assert_last_cut("See (https://example.test/a)/(https://example.test/b)", " next.", 0)
        # A nested URL inside a query after a slash path stays inside the first link.
        nested_query = "See (https://example.test/a(b))/go?next=(https://other.test/x))については Help をご覧ください。"
        self.assertEqual("See", validation.get_bounded_sample(nested_query, len("See (https://example.test/a(b))"), True))
        self.assert_last_cut("See (https://example.test/a(b))/go?next=(https://other.test/x))", "については Help をご覧ください。", 0)

    def test_adjacent_links_share_one_scan_of_the_trailing_punctuation(self):
        from unittest.mock import patch

        import regex

        chain = "/".join(["(https://example.test/a)"] * 32)
        first = chain + " (www.example.test/end!)"
        with patch.object(regex, "search", wraps=regex.search) as search:
            self.assertEqual(first, validation.get_bounded_sample(first + " Next sentence.", len(first) + 9))
        # Each of the two runs needs one backward scan, regardless of the link count.
        self.assertEqual(2, sum(call.args[0] == validation._LINK_LAST for call in search.call_args_list))

    @given(st.sampled_from(tuple("。、！？」』】），；：")), st.sampled_from(("&lang=zh", "/", "%20", "#more", "=")))
    @example("！", "&lang=zh")
    @example("！？", "&lang=zh")
    def test_iri_punctuation_inside_angle_links_and_query_values(self, mark, continuation):
        for link in ("<https://example.test/wiki/ほら" + mark + "大成功>",
                     "https://example.test/x?q=好" + mark + "呀" + continuation):
            rest = " Open this link."
            self.assert_last_cut(link, rest, 0)
            for cap in range(1, len(link)):
                self.assertEqual("", validation.get_bounded_sample(link + rest, cap))
                self.assertEqual("See", validation.get_bounded_sample("See " + link + rest, 4 + cap, True))

    def test_iri_continuation_ends_before_adjacent_prose(self):
        for link in ("<https://example.test/wiki/ほら！大成功>", "https://example.test/x?q=好！呀&lang=zh",
                     "https://example.test/wiki/ほら！/続き", "https://example.test/wiki/ほら！大成功",
                     "https://example.test/x?q=好！！&lang=zh"):
            with self.subTest(link=link):
                self.assert_last_cut(link, " Open this link.", 0)
                if link.endswith("大成功"):
                    continue  # Nothing marks where this path stops and unspaced prose starts.
                self.assert_last_cut(link, "。次の手順を確認してください。", 0)
                self.assert_last_cut(link + "。", "次の手順を確認してください。", 2)
        for link in ("https://example.test/x?q=好！呀&lang=zh", "https://example.test/wiki/ほら！/続き"):
            self.assert_last_cut(link, "。 Open this link.", 0)
            self.assert_last_cut(link + "。", " Open this link.", 2)

        for tail in ("、ここで登録できます。締切は明日です。", "、詳細はこちら", "。詳細はこちら"):
            link = "https://example.test/x"
            with self.subTest(tail=tail):
                self.assert_last_cut(link, tail, 0)
                self.assertEqual([link], validation.get_ref_choice_candidates([link + tail], 12, len(link)))

    def test_street_name_or_number_does_not_need_a_known_cue(self):
        self.assertEqual("Visit St. Paul at noon.", validation.get_bounded_sample(
            "Visit St. Paul at noon. Bring a map.", 26))
        for address in ("I live on Birch", "Meet at 12 Oak", "Walk along Elm", "Head down 5th",
                        "Just off Pine", "Stop near Cedar", "West of Lake", "Return from Oak", "123 Main"):
            with self.subTest(address=address):
                self.assert_last_cut(address + " St.", " Mary lives across the square.", 5)

    def test_street_suffix_ends_a_sentence_but_saint_stays_with_the_name(self):
        for street in ("Birch", "Oak", "Main", "5th"):
            with self.subTest(street=street):
                self.assert_last_cut("I live on " + street + " St.", " Mary lives across the square.", 5)
        for sentence in ("Meet me near St. Paul tonight.", "We live in St. Louis now.",
                         "Near St. Paul it gets cold.", "In St. Louis we went outside.",
                         "St. Paul is the next stop.", "St. Louis was quiet."):
            with self.subTest(sentence=sentence):
                self.assertEqual(sentence, validation.get_bounded_sample(sentence + " We left.", len(sentence) + 2))

    def test_numbered_and_multiword_streets_end_before_the_next_clause(self):
        for address in ("Turn onto 5th", "Turn onto West Main", "Follow 42nd", "Cross 12", "123 Main",
                        "Meet at 123 North Birch", "Walk up North Birch", "Drive toward Elm", "Go via South Oak"):
            with self.subTest(address=address):
                self.assert_last_cut(address + " St.", " Then take the second left.", 7)
                self.assert_last_cut(address + " St.", " Mary lives across the square.", 7)
        for sentence in ("Then turn left.", "Next take a right.", "Now head north.", "There we stopped.",
                         "Here we are.", "It was dark.", "He waved back.", "She saw us.", "They met there.",
                         "We went home.", "However it was closed.", "After that we left."):
            with self.subTest(sentence=sentence):
                self.assert_last_cut("Find Main St.", " " + sentence, sentence.index(" ") + 3)

        self.assert_last_cut("I live on 5th St.", " Mary's coming over tonight.", 10)
        self.assert_last_cut("I live on 5th St.", " Mary’s coming over tonight.", 0)
        self.assert_last_cut("Meet me at 24 Bay St.", " Bring the spare key.", 10)

    def test_street_can_end_the_last_sentence_but_the_first_waits_for_a_clear_end(self):
        for address, rest in (("Turn onto Bay St.", " Continue north for two blocks."),
                              ("Meet me at 24 Bay St.", " Bring Mary to the store."),
                              ("Turn onto West Main St.", " Then take the second left."),
                              ("I live on Birch St.", " Mary lives across the square.")):
            with self.subTest(address=address):
                self.assert_last_cut(address, rest, 10)
                self.assert_last_cut("Meet me at noon. " + address, rest, 10)
        for sentence in ("The Lord St. John was announced.", "We drove to Lake St. Clair at sunrise.",
                         "We walked past Old St. Mary's Church at noon.", "Go toward Fort St. John at dawn.",
                         "We called the 3rd St. Mary's Hospital on the list."):
            with self.subTest(sentence=sentence):
                self.assertEqual(sentence, validation.get_bounded_sample(sentence + " Fog hung low.", len(sentence) + 4))
        for cap in (7, 8):  # The limit falls inside the abbreviation.
            self.assertEqual("Go to", validation.get_bounded_sample("Go to St. Paul", cap))

    def test_numbers_and_abbreviations_preserve_real_sentence_boundaries(self):
        self.assert_last_cut("Wait.", " Please install v1.2 before testing.", 19)
        self.assert_last_cut("Wait.", " Set it to 3.14 before testing.", len(" Set it to 3."))
        for sentence in ("Meet me near St. Paul tonight.", "Pack a map, etc. before leaving.",
                         "Meet the U.S. team tonight.", "Позвони доц. Петрову завтра.",
                         "He works in the U.S.", "Bring paper, pens, etc."):
            with self.subTest(sentence=sentence):
                self.assertEqual(sentence, validation.get_bounded_sample(sentence + " We can wait.", len(sentence) + 2))
        self.assertEqual("Install", validation.get_bounded_sample("Install v1.2 and restart.", 11))

    def test_angle_separator_is_distinct_from_comparisons(self):
        for arrow in (">>>", "->", "=>"):
            self.assert_last_cut("Wait. Ready?", arrow + "Next stage unlocks.", 4)
        self.assert_last_cut("Wait. Ready.", ">>>Next stage unlocks.", 4)
        self.assert_last_cut("Wait.", " Keep HP <= 20 until morning.", 17)
        self.assert_last_cut("Wait.", " Check HP?<=20 before fighting.", 17)

    @given(st.sampled_from(("กำ", "ກຳ", "녕", "ᄀ가", "각", "각ᆨ", "क्षि", "नि", "क्",
                            "👩🏽‍🚀", "🇰🇷", "1️⃣", "\u0600ب")))
    @example("กำ")
    @example("녕")
    def test_spoken_and_character_caps_keep_extended_graphemes(self, cluster):
        for stem, tail in (("กลอง", "ลังจะดังมาก"), ("안", "하세요 반갑습니다.")):
            for offset in range(1, len(cluster)):
                self.assert_last_cut(stem, cluster + tail, offset)
        prefix = "灯" * 124 + "abc"  # One spoken unit remains.
        line = prefix + cluster + "灯" * 400
        self.assertEqual([prefix], validation.get_ref_choice_candidates([line]))
        self.assertEqual([prefix], validation.get_design_text_candidates([line], spoken_limit=True))

    def test_non_word_and_trimmed_cuts_also_respect_graphemes(self):
        self.assert_last_cut("好。\u0e33", "接着说下去。", 2)

    def test_long_flag_run_keeps_pairs(self):
        flags = "🇰🇷" * 25_000
        self.assertEqual(flags[:-2], validation.get_bounded_sample(flags, len(flags) - 1, True))

    def test_a_box_that_can_never_fit_is_read_as_prose(self):
        message = "[System: Welcome, player."
        rest = " The trial starts at dawn" + " and the gate stays shut" * 30 + ".]"
        self.assert_last_cut(message, rest, 90)
        self.assert_last_cut("Go. " + message, rest, 90)

    def test_ordinary_prose_keeps_the_cut_it_had_before(self):
        self.assert_last_cut("Attends. « Certes\u202f! »", " fait il en riant.", 6)
        self.assert_last_cut("Bom dia.", " O 5.° Batalhão marchou para o norte.", 14)
        self.assert_last_cut("一番目の行\n二番目の行はまだ", "続いています。", 0)

    def test_international_query_fits_whole_but_adjacent_prose_does_not_hide_the_link(self):
        link = "https://example.test/search?q=2026！春の祭り"
        self.assert_last_cut("See " + link, " Open the results.", 0)
        for iri in (link, "https://example.test/stations/東京駅", "https://example.test/stations/東京駅。案内はこちら。"):
            for cap in range(len("See https://example.test/"), len("See " + iri.split("。")[0])):
                self.assertEqual("See", validation.get_bounded_sample("See " + iri + " Open it.", cap, True))
        title = "https://example.test/wiki/ほら！大成功"
        for iri, rest in ((title, ""), (title, " Open it."), (link + "。", " Open it.")):
            prefix = "See "
            for cap in range(len(prefix + "https://example.test/"), len(prefix + iri.rstrip("。"))):
                with self.subTest(iri=iri, rest=rest, cap=cap):
                    self.assertEqual("See", validation.get_bounded_sample(prefix + iri + rest, cap, True))
        long_query = "https://example.test/x?q=" + "x" * 471 + "2026！春の祭り。"
        self.assertEqual([], validation.get_design_text_candidates([long_query + " Open it."], 1, 500))
        self.assert_last_cut("https://example.test/x", "、3月1日まで登録できます。締切は明日です。", 0)
        path = "https://example.test/" + "春" * 470 + "！祭りの日です"
        self.assertEqual([path], validation.get_design_text_candidates([path + " Open"], 1, len(path)))

    def test_fallback_keeps_complete_words_and_existing_hard_limits(self):
        for gap in (" ", "\t", "\u00a0", "\u2003"):
            self.assertEqual("One" + gap + "two", validation.get_bounded_sample(
                "One" + gap + "two" + gap + "three", 10))
        self.assertEqual("No change!", validation.get_bounded_sample("No change!  ", 14))
        self.assertEqual("abcd", validation.get_bounded_sample("abcdef", 4))
        self.assertEqual("", validation.get_bounded_sample("👩🏾‍🚀", 2))
        self.assertEqual("", validation.get_bounded_sample("One", 0))
        line = "حسنًا \u0600 "
        self.assertEqual("حسنًا", validation.get_bounded_sample(line, len(line)))
        self.assertEqual("حسنًا", validation.get_bounded_sample(line + "بعدها كلام", len(line)))
        self.assertEqual("Wait.", validation.get_bounded_sample("Wait. Go! More.", 11))
        self.assertEqual("Wait. Go!", validation.get_bounded_sample("Wait. Go! More.", 11, True))

    @given(st.sampled_from(("🚀", "👩🏽‍🚀", "🏳️‍🌈", "→", "->", "=>", "⬅️")),
           st.sampled_from(("?", "!", "?!")), st.sampled_from(("3秒后继续。", "然后出发。", "「下一个」")))
    @example("👩🏽‍🚀", "?", "3秒后继续。")
    @example("->", "!", "然后出发。")
    def test_compact_prompts_keep_the_symbol_and_stop(self, symbol, stop, tail):
        passage = "到站了。现在出发" + symbol + stop
        self.assert_last_cut(passage, tail, 2)
        self.assert_last_cut("Wait. Ready" + stop, symbol + "Next stage.", len(symbol) + 2)

    @given(st.sampled_from(("?", "!", "?!")), st.sampled_from(("*", "**", "~~")),
           st.sampled_from(("Next", "Next stage", "走吧", "Next stage.", "all eyes turn to the door")))
    @example("?", "*", "Next stage.")
    @example("?", "*", "all eyes turn to the door")
    def test_paired_emphasis_starts_the_next_sentence(self, stop, stars, words):
        first = "Ready" + stop
        tail = stars + words + stars + " Follow the path."
        self.assertEqual(first, validation.get_bounded_sample(first + tail, len(first) + len(stars) + 1))
        self.assert_last_cut("Wait. " + first, tail, len(stars) + 1)

    @given(st.sampled_from(("https://", "HTTP://", "www.")), st.booleans(),
           st.sampled_from(("a.b?2/3", "x?lang=ja", "O'東京?2!3", "a?b?c=4", "x?q=中文.例子")))
    @example("https://", True, "O'東京?2!3")
    @example("https://", False, "a.b?2/3")
    def test_no_internal_url_stop_at_either_limit(self, scheme, angled, path):
        url = scheme + "例.test/" + path
        if angled:
            url = "<" + url + ">"
        stem = "先看。打开"
        source = stem + url + " 再继续。"
        for index, char in enumerate(url):
            if char in ".?!":
                cap = len(stem) + index + 1
                for window in (cap, len(source)):
                    self.assertEqual("先看。", validation.get_bounded_sample(
                        source, cap, True, sentence_limit=window))

    @given(st.sampled_from(("\n", "\r\n", "\r", "\u2028", "\u2029")),
           st.sampled_from(("Nia: wait", "[XP +15]", "第七章", "Le matin…", "No sé...")))
    @example("\r\n", "Nia: wait")
    def test_line_breaks_separate_turns_and_stat_rows(self, gap, turn):
        rest = gap + "@Mika: come home"
        self.assert_last_cut("Hi. " + turn, rest, 0)
        self.assert_last_cut("Hi. " + turn, rest, len(gap) + 5)
        self.assertEqual([turn], validation.get_reference_samples({"sample_lines": [turn + rest]}, len(turn) + 6))
        bare = gap + "Mika: come home"
        if turn == "第七章" and gap != "\u2029":  # Unlabelled fragment with no sentence end.
            self.assert_last_cut("Hi.", " " + turn + bare, len(turn) + 1)
            self.assert_last_cut("Hi.", " " + turn + bare, len(turn) + 1 + len(gap) + 5)
        else:
            self.assert_last_cut("Hi. " + turn, bare, 0)
            self.assert_last_cut("Hi. " + turn, bare, len(gap) + 5)
        self.assertEqual([turn], validation.get_reference_samples({"sample_lines": [turn + bare]}, len(turn) + 6))

    @given(st.sampled_from(("「行こう！」", "『真的吗？』", "« Ça va\u202f? »", "¿Listos?",
                            "„Kommst du?“", "«Идём?»", "هل نذهب؟", "Έρχεσαι;")),
           st.sampled_from((" ", "\t", "\u00a0")), st.integers(0, 7))
    @example("« Ça va\u202f? »", "\u00a0", 1)
    @example("هل نذهب؟", " ", 4)
    def test_first_and_latest_complete_turns_keep_their_source_offsets(self, turn, gap, extra):
        first = "Stop."
        passage = first + gap + turn
        rest = gap + "More dialogue follows."
        self.assert_last_cut(passage, rest, extra)
        self.assertEqual(first, validation.get_bounded_sample(passage + rest, len(passage) + extra))
        self.assertEqual(turn, validation.get_bounded_sample(turn + rest, len(turn) + extra))

    @given(st.sampled_from(("👩🏽‍🚀", "👨‍👩‍👧‍👦", "🇫🇷", "🏳️‍🌈", "1️⃣", "e\u0301", "👍🏽")),
           st.integers(1, 4), st.booleans())
    @example("👩🏽‍🚀", 2, True)
    def test_hard_cuts_never_split_a_cluster_or_change_source_bytes(self, cluster, count, latest):
        stem = "猫" * count
        line = stem + cluster + "尾巴"
        for cap in range(count, count + len(cluster) + 1):
            expected = stem if cap < count + len(cluster) else stem + cluster
            actual = validation.get_bounded_sample(line, cap, latest)
            self.assertEqual(expected.encode("utf-8"), actual.encode("utf-8"))
        long_line = "灯" * 124 + "ab" + cluster + "灯" * 500
        passage = validation.get_ref_choice_candidates([long_line])[0]
        self.assertLessEqual(validation.get_spoken_length(passage), 500)
        self.assertIn(passage, ("灯" * 124 + "ab", "灯" * 124 + "ab" + cluster))


class PersonaProseCutTests(unittest.TestCase):
    def test_terminal_pronoun_can_end_a_sentence_but_initials_keep_their_names(self):
        for sample, following in (
            ("She was older than I.", " She took the keys downstairs."),
            ("“I know the route,” said I.", " He turned back to the gate."),
            ("The caretaker knows, and so do I.", " It was in yesterday's report."),
            ("So did I.", " A lamp flickered in the hall."),
            ("“The lamps are lit,” thought I.", " But the hall stayed dark."),
            ("“I know the route,” said I.", " “I can go alone.”"),
            ("“I know the route,” said I.", " ‘I’ll bring a light,’ I added."),
        ):
            for cap in (len(sample), len(sample) + 5):
                with self.subTest(sample=sample, cap=cap):
                    self.assertEqual([sample], validation.get_reference_samples(
                        {"sample_lines": [sample + following]}, cap))
                    self.assertEqual([sample], validation.get_ref_choice_candidates(
                        [sample + following], 1, cap))
        for sample, following in (
            ("Ask", " I. He to bring the keys."),
            ("Tell", " J. I. Reed to bring the keys."),
            ("“All clear,” said", " I. A. Reed on the radio."),
            ("The guest was", " I. He-Chen, our tutor."),
            ("The guest was", " I. Reed, our tutor."),
            ("The guide was", " I. “The Lantern” He, our tutor."),
            ("We thought", " I. He had locked the gate."),
        ):
            for latest in (False, True):
                self.assertEqual(sample, validation.get_bounded_sample(
                    sample + following, following.index(".") + len(sample) + 1, latest))

    @given(st.sampled_from(("…", "……", "...")), st.sampled_from((" ", "\n", "\r\n")))
    @example("…", "\n")
    def test_cut_at_a_continuing_pause_keeps_the_whole_word_before_it(self, pause, gap):
        prefix = "All of us waited"
        line = prefix + pause + gap + "—then the door opened."
        for cap in range(len(prefix), len(prefix + pause) + 1):
            for latest in (False, True):
                self.assertEqual(prefix, validation.get_bounded_sample(line, cap, latest))

    def test_first_and_latest_samples_keep_names_and_numbered_references(self):
        for phrase in ("Mr. Reed", "Mrs. Reed", "Dr. Reed", "St. Paul", "A. Reed", "J. A. Reed",
                       "Capt. Reed", "Vol. 4", "No. 7", "Fig. 2", "Gray vs. Green"):
            sentence = f"Look for {phrase} before noon."
            line = sentence + " Bring a map."
            with self.subTest(phrase=phrase):
                self.assertEqual([sentence], validation.get_reference_samples(
                    {"sample_lines": [line]}, len(sentence) + 3))
                stem = "Wait. Look for " + phrase
                source = "Wait. " + line
                for cap in range(stem.index(".", len("Wait.")) + 1, len(stem) + 1):
                    self.assertEqual(["Wait."], validation.get_design_text_candidates([source], 1, cap))
                    self.assertEqual(["Wait."], validation.get_ref_choice_candidates([source], 1, cap))

    @given(st.sampled_from(("Mr.", "Mrs.", "Dr.", "St.", "A.", "B.", "Lt.", "Gen.")),
           st.sampled_from((" ", "\t", "\u00a0")), st.booleans())
    @example("A.", " ", True)
    @example("St.", " ", False)
    def test_word_wrap_does_not_leave_a_title_or_initial_at_the_end(self, title, space, latest):
        stem = "Look for " + title
        line = stem + space + "Green before noon."
        for extra in range(4):
            self.assertEqual("Look for", validation.get_bounded_sample(line, len(stem) + extra, latest))

    def test_word_wrap_backs_over_a_chain_of_initials(self):
        line = "Ask J. A. Green to stay."
        for cap in range(len("Ask J."), len("Ask J. A. Gre")):
            self.assertEqual("Ask", validation.get_bounded_sample(line, cap))
        for stem in ("Ask J. A. Green", "Find St. Paul", "Check Fig. 4"):
            self.assertEqual(stem, validation.get_bounded_sample(stem + " today.", len(stem)))

    def test_explicit_turns_and_paragraphs_take_priority_over_word_wrap(self):
        for stem, tail in (("Nora: Wait…", "\nmira: come home."),
                           ("The speaker paused…", "\n\n— Who is there?"),
                           ("We chose option A.", "\n\nthen came the storm.")):
            for latest in (False, True):
                self.assertEqual(stem, validation.get_bounded_sample(stem + tail, len(stem) + 3, latest))

    @given(st.sampled_from(("…", "……", "...")), st.sampled_from(("", " ", "\t", "\u202f")),
           st.sampled_from(("and wait", "étonné", "—go on", "– listen", "-stop")))
    @example("…", " ", "and wait")
    @example("…", "", "—go on")
    @example("...", " ", "and wait")
    def test_pause_before_lowercase_or_dash_continues_the_same_sentence(self, pause, gap, continuation):
        stem = "Stay" + pause
        sentence = stem + gap + continuation + " for me."
        self.assertEqual(sentence, validation.get_bounded_sample(sentence + " Come back.", len(sentence) + 2))
        for offset in range(1, len(pause) + 1):
            self.assertEqual("Stay", validation.get_bounded_sample(sentence, len("Stay") + offset))
        first = "Listen. "
        line = first + sentence
        for extra in (0, len(gap) + 2):
            cap = len(first + stem) + extra
            self.assertEqual("Listen.", validation.get_bounded_sample(line, cap, True))

    def test_ellipsis_before_capital_opens_a_new_sentence(self):
        for ending in ("…", "...", "……"):
            sentence = "I wonder" + ending
            line = sentence + " Maybe we should wait."
            self.assertEqual(sentence, validation.get_bounded_sample(line, len(sentence) + 6))
            self.assertEqual("Go. " + sentence, validation.get_bounded_sample("Go. " + line, len(sentence) + 10, True))

    @given(st.sampled_from(("...", "?!", "!?", ".”", "?”", "!”", "?!”", "...”")), st.booleans())
    @example("...", False)
    @example("?!", True)
    @example(".”", False)
    def test_partial_endings_are_not_sentence_boundaries(self, ending, latest):
        stem = "She said, “Wait" if ending.endswith("”") else "We should wait"
        line = stem + ending + " Then we went home."
        for offset in range(1, len(ending)):
            cap = len(stem) + offset
            self.assertEqual(stem, validation.get_bounded_sample(line, cap, latest))
            # A spoken limit inside the run can still use the previous sentence.
            self.assertEqual("Go.", validation.get_bounded_sample(
                "Go. " + line, cap + 4, True, sentence_limit=len(line)))
        self.assertEqual(stem + ending, validation.get_bounded_sample(line, len(stem + ending), latest))

    @given(st.text(alphabet="猫本门", min_size=1, max_size=6), st.booleans())
    @example("猫", False)
    @example("门", True)
    def test_every_interior_cut_of_twelve_graphemes_keeps_the_source_prefix(self, stem, latest):
        for cluster in ("👨‍👩‍👧‍👦", "👩‍🚒", "👋🏽", "🇯🇵", "🇺🇸", "क्‍ष", "각", "กำ", "\r\n", "e\u0301", "1️⃣", "✈️"):
            line = stem + cluster + "本棚"
            for cap in range(len(stem), len(stem + cluster)):
                self.assertEqual(stem, validation.get_bounded_sample(line, cap, latest), repr(cluster))
            self.assertEqual((stem + cluster).rstrip(), validation.get_bounded_sample(line, len(stem + cluster), latest))
