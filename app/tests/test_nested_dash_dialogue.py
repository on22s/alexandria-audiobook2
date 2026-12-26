"""Step 1 keeps quoted words inside a dash turn and defers interrupted guillemets."""
import re
import unittest

from hypothesis import example, given, strategies as st

import dialogue_spans as ds
import pass_quality as pq
import three_pass_generate as tp
from tests import hypothesis_profile  # noqa: F401
from tests.test_issue_3938_monotonic_role_match import _auto_params, _llm_params, _stub_client
from tests.test_text_check_growth import count_reads


def _turn(speech, tag):
    return [{"type": "SPOKEN", "text": speech}, {"type": "NARRATOR", "text": tag}]


def _resumes(source, rows, params, resolution):
    return pq.is_completed_prefix_matching(
        rows, [source], 1, auto_quote_roles=tp.get_segment_auto_quote_policy(params),
        segment_controls=params,
        quote_resolutions=tp.get_step1_quote_resolutions([source], params),
        resolutions=[resolution], segment_chunk_counts=[len(rows)])


def _passes_step_one(source, rows):
    params = _auto_params()
    return pq.get_segment_chunk_quality(source, rows, tp.get_segment_analysis(source, params), params)["passed"]


class NestedDashTests(unittest.TestCase):
    def test_dash_turn_keeps_the_quote_and_rejects_the_inside_out_reply(self):
        for opening, lead, quote, tail, separator, tag in (
                ("— ", "Il a crié ", "«\xa0Au feu\u202f!\xa0»", " avant de fuir,", " ", "expliqua Paul."),
                ("— ", "Ha letto ", "«Partenza»", " sul tabellone", " — ", "spiegò Matteo."),
                ("— ", "Ela escreveu ", "“Volto logo”", " no bilhete", " — ", "explicou Pedro."),
                ("— ", "Он прямо сказал: ", "«Не уходи»", ",", " — ", "пояснил Дмитрий."),
                ("—", "Me gritó ", "«¡Corre!»", " desde la esquina", " —", "contó Diego."),
                ("– ", "Czytał ", "„Lalkę”", "", " – ", "wyjaśniła Anna."),
                ("— ", "Er rief ", "„Hilfe!“", "", " — ", "sagte sie."),
                ("— ", "Él dijo ", "«No — dijo Pedro — iré»", "", " — ", "respondió Ana.")):
            speech = lead + quote + tail
            line = opening + speech + separator + tag
            truth = _turn(speech, tag)
            inverted = [{"type": "NARRATOR", "text": opening + lead.rstrip()},
                        *_turn(quote[1:-1].strip(), (tail + separator + tag).strip())]
            for mode in ("auto", "lexical", "quotes", "llm"):
                with self.subTest(line=line, mode=mode):
                    auto = mode == "auto"
                    analysis = pq.analyze_outer_quote_regions(line, auto_quote_roles=auto)
                    self.assertEqual(truth, analysis["regions"])
                    if mode != "llm":
                        self.assertEqual((truth, "quote_presegmented"), tp.quote_regions_decision(mode, line, analysis))
                    options = dict(quote_analysis=analysis, auto_quote_roles=auto)
                    self.assertTrue(pq.validate_segment_quality(line, truth, **options)["passed"])
                    self.assertFalse(pq.validate_segment_quality(line, inverted, **options)["passed"])
            self.assertFalse(pq.validate_segment_quality(line, inverted)["passed"])

    @given(st.sampled_from(ds.PAIRED + [("‹", "›"), ("›", "‹"), ("‘", "’"), ("‚", "‘")]),
           st.sampled_from(["No — dijo Pedro — iré", "Sí, dijo Ana.", "A – B", "¡Vamos!"]))
    @example(("«", "»"), "No — dijo Pedro — iré")
    def test_inner_tags_do_not_move_outer_offsets(self, pair, body):
        speech = f"Él dijo {pair[0]}{body}{pair[1]}"
        source = f"— Hola, dijo Ana.\r\n\u202f— {speech} — respondió Ana."
        answer = pq.analyze_outer_quote_regions(source)
        self.assertEqual(_turn("Hola,", "dijo Ana.") + _turn(speech, "respondió Ana."), answer["regions"])
        self.assertEqual([0, source.index("— Él"), source.rindex("—")], answer.get("dialogue_dashes"))
        self.assertEqual(["Hola,", speech], [source[a:b] for a, b in ds.spoken_spans(source, "dash_lines")])

    def test_mask_is_full_width_and_keeps_measurements(self):
        for item in ('«¡"Corre"!»', '«A «B» C»', '“A “B” C”', '「a『b「c」』」', '„Er rief “Hi” laut“',
                     '«l’homme»', '‘don’t’', '"Room 12"', '»Ja«'):
            with self.subTest(item=item):
                lead = 'Mide 6" por 8" y '
                self.assertEqual((lead + 'x' * len(item) + '.', [(len(lead), len(lead + item))]),
                                 ds.get_masked_inner_quotes(lead + item + '.'))
        for speech in ('Mide 6" por 8"', 'Mide 8”', '«¡Corre!»', 'Dijo «¡"Corre"!»,'):
            line = f"— {speech} — dijo Ana."
            self.assertEqual(_turn(speech, "dijo Ana."), pq.analyze_outer_quote_regions(line)["regions"])

    def test_unbalanced_turn_leaves_the_next_line_enforced(self):
        for broken in ('Él gritó: «¡Corre!', 'Mira “esto', 'Mira 「esto』', 'Mira esto”'):
            with self.subTest(broken=broken):
                line = f"— {broken} — dijo Ana."
                source = line + "\n— Vamos — dijo Pablo."
                answer = pq.analyze_outer_quote_regions(source)
                self.assertEqual([(min(i for i, c in enumerate(line) if c in "«“「”"), len(line))],
                                 answer.get("unverified_quote_ranges"))
                self.assertNotIn("unverified_carried_ranges", answer)
                self.assertEqual((None, None), tp.quote_regions_decision("auto", source, answer))
                self.assertEqual("quote_forced", tp.quote_regions_decision("quotes", source, answer)[1])
                rows = _turn(broken, "dijo Ana.") + _turn("Vamos", "dijo Pablo.")
                self.assertTrue(pq.validate_segment_quality(source, rows, answer, auto_quote_roles=True)["passed"])
                rows[-1]["type"] = "SPOKEN"
                self.assertFalse(pq.validate_segment_quality(source, rows, answer, auto_quote_roles=True)["passed"])

    def test_a_title_elsewhere_cannot_turn_dash_speech_into_narration(self):
        line = "— Ela escreveu “Volto” — explicou Pedro."
        title = "She read “The Gate” aloud."
        for before in (True, False):
            source = title + "\n" + line if before else line + "\n" + title
            analysis = pq.analyze_outer_quote_regions(source, earlier_reading=False)
            self.assertTrue(analysis.get("auto_quote_spans"))
            for other in ([{"type": "NARRATOR", "text": title}],
                          [{"type": "NARRATOR", "text": "She read"}, *_turn("The Gate", "aloud.")]):
                for expected, turn in ((True, _turn("Ela escreveu “Volto”", "explicou Pedro.")),
                                       (False, [{"type": "NARRATOR", "text": line}])):
                    rows = other + turn if before else turn + other
                    report = pq.validate_segment_quality(source, rows, analysis, auto_quote_roles=True)
                    self.assertEqual(expected, report["passed"], report["findings"])

    def test_mask_growth_on_unclosed_and_repeated_pairs(self):
        for unit in ("“a ", "„“ ", "「«a»", "“a” «b» "):
            small, large = (count_reads(ds.get_masked_inner_quotes, unit * size) for size in (100, 200))
            self.assertLess(large, 3 * small)

    def test_padded_title_and_ordinary_quoted_prose(self):
        title = "  — Il a lu «\xa0Un titre\xa0», dit Luc."
        analysis = pq.analyze_outer_quote_regions(title)
        self.assertTrue(analysis.get("unverified_dash"))
        self.assertEqual((None, None), tp.quote_regions_decision("auto", title, analysis))
        source = '"He said — I think — no."'
        self.assertEqual([{"type": "SPOKEN", "text": source[1:-1]}], pq.analyze_outer_quote_regions(source)["regions"])


def _rows(*rows):
    return [{"type": "SPOKEN" if kind == "S" else "NARRATOR", "text": text} for kind, text in rows]


class DashTurnEvidenceTests(unittest.TestCase):
    """A dash line is a dialogue turn only where the source proves it, and its tag stays outside the speech."""

    def check(self, source, truth, wrong, *, certified=True, modes=("auto", "lexical", "llm")):
        for mode in modes:
            with self.subTest(mode=mode, source=source):
                auto = mode == "auto"
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=auto)
                if mode != "llm":
                    self.assertEqual("quote_presegmented" if certified else None,
                                     tp.quote_regions_decision(mode, source, analysis)[1])
                options = dict(quote_analysis=analysis, auto_quote_roles=auto)
                report = pq.validate_segment_quality(source, truth, **options)
                self.assertTrue(report["passed"], report["findings"])
                if wrong:
                    self.assertFalse(pq.validate_segment_quality(source, wrong, **options)["passed"])

    def test_a_stop_inside_the_closing_mark_ends_the_speech_before_its_tag(self):
        for quote, tag in (("«\xa0Va\u202f!\xa0»", "dit Paul."), ("«¡Corre!»", "dijo Ana."),
                           ("«Va bene,»", "disse Marco."), ("“Go,”", "he said."), ("“Vamos!”", "disse Pedro."),
                           ("„Komm!“", "sagte Anna.")):
            speech = quote[1:-1].strip()
            self.check(f"— {quote} {tag}", _turn(speech, tag), _rows(("S", f"{quote} {tag}")))
        speech, tag = "Il a crié «\xa0Au feu\u202f!\xa0»", "dit Paul."
        self.check(f"— {speech} {tag}", _turn(speech, tag), _rows(("S", f"{speech} {tag}")))
        self.assertEqual([{"type": "SPOKEN", "text": "“Go,”"}, {"type": "NARRATOR", "text": "he said."}],
                         pq.analyze_outer_quote_regions("— “Go,” he said.")["regions"])
        self.assertEqual([{"type": "SPOKEN", "text": "«Go,»"},
                          {"type": "NARRATOR", "text": "he said, and ran."}],
                         pq.analyze_outer_quote_regions("— «Go,» he said, and ran.")["regions"])

    def test_a_tag_that_the_marks_cannot_prove_is_left_to_the_reply(self):
        source = "— «\xa0Va\u202f!\xa0» glapit Paul.\n— Non\u202f!"
        self.check(source, _rows(("S", "Va\u202f!"), ("N", "glapit Paul."), ("S", "Non\u202f!")),
                   _rows(("S", "Va\u202f!"), ("N", "glapit Paul."), ("N", "— Non\u202f!")), certified=False)
        # A later dash can resume the speech.
        source = "— «\xa0Va\u202f!\xa0» dit Paul. — Et vite\u202f!"
        self.check(source, _rows(("S", "Va\u202f!"), ("N", "dit Paul."), ("S", "Et vite\u202f!")), None, certified=False)
        source = "She waited.\n\n—“Go away!” he said, and shut the door."
        self.check(source, _rows(("N", "She waited."), ("S", "Go away!"), ("N", "he said, and shut the door.")),
                   None, certified=False)
        # A stop inside the opening quotation leaves a following clause ambiguous before the dash.
        self.check("— “Go.” Now watch — said Ann.",
                   _turn("Go.” Now watch", "said Ann."), None, certified=False)
        for source, truth in (
                ("— “Go,” he said, “I mean it.”", _rows(("S", "Go,"), ("N", "he said,"), ("S", "I mean it."))),
                ("— “Go,” he said, remembering “The Gate.”",
                 _rows(("S", "Go,"), ("N", "he said, remembering “The Gate.”"))),
                ("— \"Go,\" he said, \"now.\"", _rows(("S", "Go,"), ("N", "he said,"), ("S", "now."))),
                ("— «\xa0Va\u202f!\xa0» dit Paul, «\xa0viens\u202f!\xa0»",
                 _rows(("S", "Va\u202f!"), ("N", "dit Paul,"), ("S", "viens\u202f!"))),
                ("— „Komm!“ sagte Anna, „sofort!“",
                 _rows(("S", "Komm!"), ("N", "sagte Anna,"), ("S", "sofort!"))),
                ("— „Chodź,” powiedział Piotr, „szybko!”",
                 _rows(("S", "Chodź,"), ("N", "powiedział Piotr,"), ("S", "szybko!"))),
                ("— «Vai,» disse Marco, «subito!»",
                 _rows(("S", "Vai,"), ("N", "disse Marco,"), ("S", "subito!"))),
                ("— “Vai,” disse Pedro, “rápido!”",
                 _rows(("S", "Vai,"), ("N", "disse Pedro,"), ("S", "rápido!"))),
                ("— «¡Corre,» dijo Ana, «¡rápido!»",
                 _rows(("S", "¡Corre,"), ("N", "dijo Ana,"), ("S", "¡rápido!")))):
            self.check(source, truth, _rows(("N", source)), certified=False)
        for source, truth in (
                ("—“Go away!” she cried, laughing.", _turn("Go away!", "she cried, laughing.")),
                ("— «Va bene.» disse Marco.", _turn("Va bene.", "disse Marco."))):
            self.check(source, truth, _rows(("N", source)), certified=False)

    def test_credits_and_lists_in_a_book_with_quotation_marks_stay_narration(self):
        for credit in ("— Alexander Pope", "— Pope’s Essay on Criticism", "— Pope’s Essay\n— Dryden, Fables"):
            quote = "“To err is human.”"
            self.check(f"{quote}\n{credit}", _rows(("S", quote[1:-1]), ("N", credit)),
                       _rows(("S", quote[1:-1]), ("S", credit[2:])))
        source = "“I will go,” said Ann, and she took her hat\n—her mother’s hat—and went."
        tag, rest = "said Ann, and she took her hat", "her mother’s hat—and went."
        self.check(source, _rows(("S", "I will go,"), ("N", f"{tag}\n—{rest}")),
                   _rows(("S", "I will go,"), ("N", tag), ("S", rest)))
        # A quoted title in the credit contradicts the quotation marks, so nothing is certified.
        for source, truth in (
                ("“All happy families are alike.”\n— Leo Tolstoy, “Anna Karenina”",
                 _rows(("S", "All happy families are alike."), ("N", "— Leo Tolstoy, “Anna Karenina”"))),
                ("“Bring these,” said Ann.\n— a copy of “The Times”\n— a lamp",
                 _rows(("S", "Bring these,"), ("N", "said Ann.\n— a copy of “The Times”\n— a lamp")))):
            self.check(source, truth, None, certified=False)

    def test_a_credit_beside_a_real_dash_turn_is_not_certified_as_speech(self):
        for source, truth in (
                ("“Wait.”\n— He said “No” — said Ann.\n— Pope’s Essay on Criticism",
                 _rows(("S", "Wait."), ("S", "He said “No”"), ("N", "said Ann."),
                       ("N", "— Pope’s Essay on Criticism"))),
                ("“Wait.”\n— He said “No” — said Ann.\n— Leo Tolstoy, “Anna Karenina”",
                 _rows(("S", "Wait."), ("S", "He said “No”"), ("N", "said Ann."),
                       ("N", "— Leo Tolstoy, “Anna Karenina”"))),
                ("“Wait.”\n— Él dijo «No» — respondió Ana.\n— Leo Tolstoy, “Anna Karenina”",
                 _rows(("S", "Wait."), ("S", "Él dijo «No»"), ("N", "respondió Ana."),
                       ("N", "— Leo Tolstoy, “Anna Karenina”")))):
            self.check(source, truth, None, certified=False)

    def test_the_tag_of_a_quotation_does_not_turn_a_wrapped_narration_line_into_speech(self):
        for lead, line in (
                ("“I will go,” said Ann, and she took her hat", "—her mother’s hat—and went. “Good-bye,” she said, “for ever.”"),
                ("“I will go,” said Ann, and she took her hat", "—her mother’s hat—and turned. “Good-bye!” said Ann. Nobody spoke."),
                ("“I will go,” said Ann.", "—She went—and “never,” she said, “shall I return.”"),
                ("She took her hat", "—her mother’s hat—and turned. “Good-bye,” she said."),
                ("She looked at the door", "—it was shut—and then at John. “Who is it?” she asked, trembling."),
                ("«Oui,» dit-elle en prenant son chapeau", "— celui de sa mère — avant de sortir. «Adieu,» dit-elle."),
                ("«Да», — сказала Анна и взяла шляпу", "— шляпу матери — и вышла. «Прощай», — сказала она.")):
            truth, narrated = [], ""
            for part in re.split("([“«][^”»]+[”»])", f"{lead}\n{line}"):
                if part[:1] in ("“", "«"):
                    truth += [("N", narrated.strip()), ("S", part[1:-1])]
                    narrated = ""
                else:
                    narrated += part
            truth = [row for row in (*truth, ("N", narrated.strip())) if row[1]]
            self.check(f"{lead}\n{line}", _rows(*truth), None, certified=False)

    def test_an_unproved_line_does_not_certify_a_credit_in_the_same_chunk(self):
        story = "“I will go,” said Ann, and she took her hat\n—her mother’s hat—and turned. “Good-bye,” she said."
        source = f"{story}\n\n— Alexander Pope"
        self.check(source, _rows(("S", "I will go,"), ("N", "said Ann, and she took her hat\n—her mother’s hat—and turned."),
                                 ("S", "Good-bye,"), ("N", "she said."), ("N", "— Alexander Pope")), None, certified=False)

    def test_a_dash_before_a_whole_quotation_does_not_prove_dash_dialogue(self):
        source = "“Yes.”\n\n— “Go” — said Ann.\n— Alexander Pope"
        truth = _rows(("S", "Yes."), ("S", "Go"), ("N", "— said Ann.\n— Alexander Pope"))
        wrong = _rows(("S", "Yes."), ("S", "Go"), ("N", "— said Ann."), ("S", "Alexander Pope"))
        self.check(source, truth, wrong, modes=("lexical",))
        self.assertTrue(_passes_step_one(source, truth))
        self.assertFalse(_passes_step_one(source, wrong))

    def test_a_quotation_without_its_own_clause_keeps_the_turn_whole(self):
        for source, rows in (
                ("— Leí el cartel. «¡Peligro!» ponía — dijo Ana.", _turn("Leí el cartel. «¡Peligro!» ponía", "dijo Ana.")),
                ("— Vi el cartel. «Peligro» ponía allí.", _rows(("S", "Vi el cartel. «Peligro» ponía allí."))),
                ("— Vi el cartel. «¡Peligro!» Nadie lo leyó.", _rows(("S", "Vi el cartel. «¡Peligro!» Nadie lo leyó."))),
                ("— “Vamos”\n— “No”\n\nSalieron.", _rows(("S", "“Vamos”"), ("S", "“No”"), ("N", "Salieron.")))):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source)
                self.assertEqual(rows, analysis["regions"])
                self.assertNotIn("unverified_quote_ranges", analysis)
        self.assertEqual("quote_presegmented", tp.get_step1_quote_resolutions([source], _auto_params())[0])

    def test_a_clause_outside_the_quotation_still_proves_dash_dialogue(self):
        for line, speech, tag in (("— Il a crié «\xa0Au feu\u202f!\xa0» avant de fuir, expliqua Paul.",
                                   "Il a crié «\xa0Au feu\u202f!\xa0» avant de fuir,", "expliqua Paul."),
                                  ("— ¿Leíste «La Celestina»? — preguntó Ana.", "¿Leíste «La Celestina»?", "preguntó Ana."),
                                  ("— Me gritó «¡Corre!» — dijo Ana.", "Me gritó «¡Corre!»", "dijo Ana.")):
            source = f"{line}\n\nLuis cerró «El Quijote» y salió."
            self.check(source, [*_turn(speech, tag), *_rows(("N", "Luis cerró «El Quijote» y salió."))],
                       _rows(("N", source)), certified=False, modes=("auto",))

    def test_a_credit_or_list_with_a_title_and_no_other_marks_stays_narration(self):
        for source in ("All happy families are alike.\n— Leo Tolstoy, “Anna Karenina”\n\nIt was raining.",
                       "All happy families are alike.\n— Leo Tolstoy, “Anna Karenina.”\n\nIt was raining.",
                       "All happy families are alike.\r\n— Leo Tolstoy, “Anna Karenina,” 1878\r\n\r\nIt was raining.",
                       "All happy families are alike.\n— Leo Tolstoy, “Anna Karenina”",
                       "Все счастливые семьи похожи друг на друга.\n— Лев Толстой, «Анна Каренина»\n\nШёл дождь.",
                       "He carried three things:\n— a lamp\n— a copy of “The Times”\n— a hat",
                       "CHAPTER ONE\n— The “Nautilus” —\n\nIt was raining."):
            with self.subTest(source=source):
                self.assertEqual([None], tp.get_step1_quote_resolutions([source], _auto_params()))
                self.assertTrue(_passes_step_one(source, _rows(("N", source))))
        # In dash dialogue, only the credit is left to the reply.
        credit = "All happy families are alike.\n— Leo Tolstoy, “Anna Karenina”"
        source = f"{credit}\n\n— Hola — dijo Ana.\n— Adiós — dijo Luis."
        turns = _turn("Hola", "dijo Ana.") + _turn("Adiós", "dijo Luis.")
        self.check(source, [*_rows(("N", credit)), *turns], _rows(("N", source)), certified=False)

    def test_speech_with_a_title_is_not_a_credit(self):
        for line in ("— Leí «El Quijote».", "— ¡Vaya! He leído a Cervantes, «El Quijote»", "— He leído mucho. Ahora, «El Quijote».",
                     "— Chi ruba non gode: «Ora mi sento meglio!» —", "— Leí «El Quijote»"):
            source = f"{line}\n— ¿Y? — dijo Ana." if line[-1] != "»" else line
            rows = pq.analyze_outer_quote_regions(source)["regions"]
            with self.subTest(source=source):
                self.assertEqual("SPOKEN", rows[0]["type"])
                self.assertTrue(rows[0]["text"].startswith(line[2:9]))
                self.assertNotIn("unverified_quote_ranges", pq.analyze_outer_quote_regions(source))
        # The sentence of a wrapped line goes on below, so its missing stop proves nothing.
        source = "— Az egyik neve «Laila», a másiké «Feri». Az első\nanyáról is nővére.\n\n— A fiam beteg."
        self.assertFalse(_passes_step_one(source, _rows(("N", source))))

    def test_a_quotation_that_closes_on_a_later_line_keeps_its_marks(self):
        for source, truth in (
                ("— «Hola,\nque tal», dijo Ana.", _rows(("S", "Hola,\nque tal"), ("N", ", dijo Ana."))),
                ("—“You are\nlate,” he said.", _rows(("S", "You are\nlate,"), ("N", "he said."))),
                ("— «Не уходи,\nпожалуйста», — сказал он.",
                 _rows(("S", "Не уходи,\nпожалуйста"), ("N", ", — сказал он.")))):
            with self.subTest(source=source):
                source += "\n\nShe waited. “Come in,” said Ann. She closed the door."
                rows = truth + _rows(("N", "She waited."), ("S", "Come in,"), ("N", "said Ann. She closed the door."))
                analysis = pq.analyze_outer_quote_regions(source)
                self.assertEqual(0, analysis["final_depth"])
                self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", source, analysis)[1])
                self.assertEqual([row["text"] for row in rows if row["type"] == "SPOKEN"],
                                 [row["text"] for row in analysis["regions"] if row["type"] == "SPOKEN"])
                report = pq.validate_segment_quality(source, rows, analysis, auto_quote_roles=True)
                self.assertTrue(report["passed"], report["findings"])
        source = "— Il a dit\u202f: «\xa0viens\nici\xa0» hier, expliqua Paul."
        self.check(source, _turn("Il a dit\u202f: «\xa0viens\nici\xa0» hier,", "expliqua Paul."), None, certified=False)

    def test_a_quotation_that_the_chunk_end_cuts_carries_into_the_next_chunk(self):
        for auto in (True, False):
            for head, blank in ((_rows(("N", "Llegó el moro.")), "\n"), (_turn("Hola", "dijo Ana."), "\n"),
                                (_rows(("S", "Hola.")), "\n\n")):
                opening = "Llegó el moro." if head[0]["type"] == "NARRATOR" else "— " + " —".join(r["text"] for r in head)
                speech = f"Bien sabes, amigo mío, como el pregón{blank}que el rey mandó publicar puso terror y"
                chunks = [f"{opening}\n\n— «{speech}", "espanto en todos nosotros», dijo Ricote. Calló."]
                first, second = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=auto)
                with self.subTest(auto=auto, chunk=chunks[0]):
                    self.assertEqual(1, first["final_depth"])
                    # A blank line inside the open quotation can also be the end of a speech without its closer.
                    self.assertEqual("quote_presegmented_continuation" if blank == "\n" else None,
                                     tp.quote_regions_decision("auto" if auto else "lexical", chunks[0], first)[1])
                    for chunk, rows, analysis in (
                            (chunks[0], head + _rows(("S", speech)), first),
                            (chunks[1], _rows(("S", "espanto en todos nosotros"), ("N", ", dijo Ricote. Calló.")), second)):
                        report = pq.validate_segment_quality(chunk, rows, analysis, auto_quote_roles=auto)
                        self.assertTrue(report["passed"], report["findings"])

        # A dash behind the open quotation can begin the tag, so the closer can be missing.
        lost = next(pq.iter_chunk_quote_analyses(["— «¡Corre! —dijo Ana.\n\nElla salió.", "Calló."]))
        self.assertEqual((0, [(9, 21)]), (lost["final_depth"], lost.get("unverified_quote_ranges")))

    def test_a_turn_with_a_quote_does_not_certify_the_wrapped_line_below_it(self):
        source = "— Az egyiknek a neve «Laila», a másiké «Feri». Az első\nanyáról is nővére.\n\n— A fiam beteg."
        for mode in ("auto", "lexical"):
            analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=mode == "auto")
            self.assertEqual((None, None), tp.quote_regions_decision(mode, source, analysis))

    def test_a_deferred_turn_keeps_the_role_of_a_title_elsewhere(self):
        source = "Он читал «Войну и мир» вслух. «Он, — как мне кажется, — прав»."
        analysis = pq.analyze_outer_quote_regions(source)
        self.assertEqual((None, None), tp.quote_regions_decision("auto", source, analysis))
        rows = _rows(("N", "Он читал «Войну и мир» вслух."), ("S", "Он, — как мне кажется, — прав."))
        report = pq.validate_segment_quality(source, rows, analysis, auto_quote_roles=True)
        self.assertTrue(report["passed"], report["findings"])

    def test_a_deferred_speech_cannot_begin_as_narration(self):
        source = "Он вошёл. «Я приду, — сказал он, — но ненадолго». Он ушёл."
        analysis = pq.analyze_outer_quote_regions(source)
        for passed, middle in ((True, (("S", "Я приду,"), ("N", "— сказал он, —"), ("S", "но ненадолго."))),
                               (False, (("N", "«Я приду, — сказал он, — но ненадолго»."),)),
                               (False, (("N", "Я приду,"), ("S", "сказал он,"), ("N", "но ненадолго.")))):
            rows = _rows(("N", "Он вошёл."), *middle, ("N", "Он ушёл."))
            with self.subTest(rows=rows):
                report = pq.validate_segment_quality(source, rows, analysis, auto_quote_roles=True)
                self.assertEqual(passed, report["passed"], report["findings"])

    def test_auto_gives_a_single_quotation_on_a_dash_line_one_role(self):
        for source, truth, wrong in (
                ("—‘Go home,’ said Ann.", _turn("Go home,", "said Ann."), _rows(("S", "‘Go home,’ said Ann."))),
                ("— You wrote ‘Go home’ on it — said Ann.", _turn("You wrote ‘Go home’ on it", "said Ann."),
                 _rows(("N", "— You wrote"), ("S", "Go home"), ("N", "on it — said Ann."))),
                ("— Dijo ‘no’ y ‘sí’ — respondió Ana.", _turn("Dijo ‘no’ y ‘sí’", "respondió Ana."),
                 _rows(("N", "— Dijo"), ("S", "no"), ("N", "y ‘sí’ — respondió Ana.")))):
            analysis = pq.analyze_outer_quote_regions(source)
            for expected, rows in ((True, truth), (False, wrong)):
                with self.subTest(source=source, rows=rows):
                    report = pq.validate_segment_quality(source, rows, analysis, auto_quote_roles=True)
                    self.assertEqual(expected, report["passed"], report["findings"])

    def test_a_lone_apostrophe_does_not_unbalance_the_turn(self):
        self.check("— Get ‘em now — said Ann.", _turn("Get ‘em now", "said Ann."),
                   _rows(("N", "Get ‘em now — said Ann.")))
        for source, truth, wrong in (
                ("— Get ‘em out — said the boys’.", _turn("Get ‘em out", "said the boys’."),
                 _rows(("S", "Get ‘em out — said the boys’."))),
                ("— Get ‘em out — said the boys’ father.", _turn("Get ‘em out", "said the boys’ father."),
                 _rows(("S", "Get ‘em out — said the boys’ father."))),
                ("— Rock ‘n roll — said the boys’.", _turn("Rock ‘n roll", "said the boys’."),
                 _rows(("S", "Rock ‘n roll — said the boys’."))),
                ("— Get ‘em out, said the boys’.", _turn("Get ‘em out,", "said the boys’."),
                 _rows(("S", "Get ‘em out, said the boys’."))),
                ("— Get ‘em — said the boys’.", _turn("Get ‘em", "said the boys’."),
                 _rows(("S", "Get ‘em — said the boys’."))),
                ("— Get ‘em! — said the boys’.", _turn("Get ‘em!", "said the boys’."),
                 _rows(("S", "Get ‘em! — said the boys’.")))):
            self.check(source, truth, wrong)
        self.check("— He said “Give ‘em hell” — said Ann.", _turn("He said “Give ‘em hell”", "said Ann."),
                   _rows(("N", "— He said"), ("S", "Give ‘em hell"), ("N", "— said Ann.")))
        self.check("— He said “I saw ‘em” — said Ann.", _turn("He said “I saw ‘em”", "said Ann."),
                   _rows(("N", "— He said"), ("S", "I saw ‘em"), ("N", "— said Ann.")))
        self.check("— He said “I saw ‘em” — said the boys’.", _turn("He said “I saw ‘em”", "said the boys’."),
                   _rows(("N", "— He said"), ("S", "I saw ‘em"), ("N", "— said the boys’.")))
        self.check("— Él dijo «Get ‘em now» — dijo Ana.", _turn("Él dijo «Get ‘em now»", "dijo Ana."),
                   _rows(("N", "— Él dijo"), ("S", "Get ‘em now"), ("N", "— dijo Ana.")))
        # A word closed by `’` stays a quoted word, not an elision.
        quoted = "He whispered ‘em’ — said Ann."
        self.assertEqual([(quoted.index("‘"), quoted.index("’") + 1)], ds.get_masked_inner_quotes(quoted)[1])

    @given(st.sampled_from(("«", "“", "「", "„")),
           st.sampled_from(("Él gritó", "Diego insistió", "Pablo gritó de nuevo")))
    @example("«", "Él gritó")
    def test_broken_quote_keeps_the_spoken_opening_during_step_one_and_resume(self, opener, lead):
        source = f"— {lead} {opener}No — dijo Pedro."
        correct = _turn(f"{lead} {opener}No", "dijo Pedro.")
        inverted = [{"type": "NARRATOR", "text": f"— {lead}"},
                    *_turn("No", "— dijo Pedro.")]
        whole_narrated = [{"type": "NARRATOR", "text": source}]
        for params in (_auto_params(), _llm_params()):
            with self.subTest(mode=params.segmentation):
                resolutions = []
                result = tp.segment_chunk_adaptively(
                    _stub_client([correct]), "stub", source, params, resolution_sink=resolutions)
                self.assertEqual(correct, result)
                self.assertEqual(["clean"], resolutions)
                self.assertTrue(_resumes(source, result, params, resolutions[0]))
                for wrong in (inverted, whole_narrated):
                    analysis = tp.get_segment_analysis(source, params)
                    self.assertFalse(pq.get_segment_chunk_quality(source, wrong, analysis, params)["passed"])
                    self.assertFalse(_resumes(source, wrong, params, "clean"))
        for source, good, bad in (
                ("‘He said:\n— I read “Book”.’ Silence fell.\n\n— Chapter Two.",
                 _rows(("S", "He said:\n— I read “Book”."), ("N", "Silence fell."), ("N", "— Chapter Two.")),
                 _rows(("S", "He said:\n— I read “Book”."), ("N", "Silence fell."), ("S", "— Chapter Two."))),
                ("‘He said:\n— I read «Book».’ Silence fell.\n\n— Chapter Two.",
                 _rows(("S", "He said:\n— I read «Book»."), ("N", "Silence fell."), ("N", "— Chapter Two.")),
                 _rows(("S", "He said:\n— I read «Book»."), ("N", "Silence fell."), ("S", "— Chapter Two."))),
                ("'He said:\n— I read \"Book\".' Silence fell.\n\n— Chapter Two.",
                 _rows(("S", 'He said:\n— I read "Book".'), ("N", "Silence fell."), ("N", "— Chapter Two.")),
                 _rows(("S", 'He said:\n— I read "Book".'), ("N", "Silence fell."), ("S", "— Chapter Two.")))):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                self.assertTrue(pq.validate_segment_quality(source, good, analysis, auto_quote_roles=True)["passed"])
                self.assertFalse(pq.validate_segment_quality(source, bad, analysis, auto_quote_roles=True)["passed"])

    def test_llm_resume_rechecks_an_inversion_with_retained_dash_marks(self):
        source = "— Él dijo «Corre» — respondió Ana."
        params = _llm_params()
        inverted = [{"type": "NARRATOR", "text": "— Él dijo"}, *_turn("Corre", "— respondió Ana.")]
        analysis = tp.get_segment_analysis(source, params)
        self.assertFalse(pq.get_segment_chunk_quality(source, inverted, analysis, params)["passed"])
        self.assertFalse(_resumes(source, inverted, params, "clean"))
        self.assertTrue(_resumes(source, _turn("Él dijo «Corre»", "respondió Ana."), params, "clean"))


class EarlierProgressTests(unittest.TestCase):
    """Rows that an earlier version certified from the marks alone resume when the current gate accepts them."""

    def test_rows_certified_before_the_reading_was_deferred_resume(self):
        for source, rows in (
                ("«Он, — как мне кажется, — прав».", _rows(("S", "Он, — как мне кажется, — прав"), ("N", "."))),
                ("—“Go away!” he cried, laughing.", _turn("Go away!", "he cried, laughing.")),
                ("She waited.\n\n—“Go away!” he said, and shut the door.",
                 _rows(("N", "She waited."), ("S", "Go away!"), ("N", "he said, and shut the door.")))):
            for params in (_auto_params(), _llm_params()):
                for label in ("quote_presegmented", "clean"):
                    with self.subTest(source=source, mode=params.segmentation, label=label):
                        self.assertIsNone(tp.get_step1_quote_resolutions([source], params)[0])
                        self.assertTrue(_resumes(source, rows, params, label))
        # Outside #3067/#3069 chunks, the accepted-prefix check still refuses a quote-mark label.
        plain, plain_rows = "‘Go home,’ said Ann.", _turn("Go home,", "said Ann.")
        for params in (_auto_params(), _llm_params()):
            self.assertFalse(pq._matches_accepted_completed_prefix(
                plain_rows, [plain], 1, auto_quote_roles=tp.get_segment_auto_quote_policy(params),
                segment_controls=params, quote_resolutions=tp.get_step1_quote_resolutions([plain], params),
                resolutions=["quote_presegmented"], segment_chunk_counts=[len(plain_rows)]))
            self.assertTrue(pq._matches_accepted_completed_prefix(
                plain_rows, [plain], 1, auto_quote_roles=tp.get_segment_auto_quote_policy(params),
                segment_controls=params, quote_resolutions=tp.get_step1_quote_resolutions([plain], params),
                resolutions=["clean"], segment_chunk_counts=[len(plain_rows)]))

    def test_the_saved_label_does_not_excuse_an_inversion(self):
        for source, rows in (
                ("«Я приду, — сказал он, — но ненадолго».", _rows(("N", "«Я приду, — сказал он, — но ненадолго»."))),
                ("«Я приду, — сказал он, — но ненадолго».",
                 _rows(("N", "Я приду,"), ("S", "сказал он,"), ("N", "но ненадолго."))),
                ("— Él dijo «Corre» — respondió Ana.",
                 _rows(("N", "— Él dijo"), ("S", "Corre"), ("N", "— respondió Ana."))),
                ("— Él gritó «No — dijo Pedro.", _rows(("N", "— Él gritó «No — dijo Pedro.")))):
            for label in ("quote_presegmented", "clean"):
                with self.subTest(source=source, label=label):
                    self.assertFalse(_resumes(source, rows, _auto_params(), label))


class InterruptedGuillemetTests(unittest.TestCase):
    def check_deferred(self, source, rows):
        for mode in ("auto", "lexical", "quotes", "llm"):
            with self.subTest(mode=mode, source=source):
                auto = mode == "auto"
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=auto)
                self.assertEqual([(0, source.rindex("»") + 1)], analysis.get("unverified_quote_ranges"))
                self.assertNotIn("unverified_carried_ranges", analysis)
                self.assertTrue(analysis.get("unverified_quote_split"))
                if auto:
                    self.assertTrue(analysis.get("auto_quote_unverified"))
                self.assertEqual("quote_forced" if mode == "quotes" else None,
                                 tp.quote_regions_decision(mode, source, analysis)[1])
                report = pq.validate_segment_quality(source, rows, analysis, auto_quote_roles=auto)
                self.assertTrue(report["passed"], report["findings"])

    def test_russian_remarks_and_french_turns_allow_the_reply_to_split(self):
        for source, rows in (
                ("«Я приду завтра, — пообещала Анна, — но ненадолго».",
                 _turn("Я приду завтра,", "пообещала Анна,") + [{"type": "SPOKEN", "text": "но ненадолго."}]),
                ("«Пойдём! — сказал он. — Уже поздно».",
                 _turn("Пойдём!", "сказал он.") + [{"type": "SPOKEN", "text": "Уже поздно."}]),
                ("«Пойдёшь? — спросил он, — или останешься».",
                 _turn("Пойдёшь?", "спросил он,") + [{"type": "SPOKEN", "text": "или останешься."}]),
                ("«Я знаю, — начал он: — всё будет хорошо».",
                 _turn("Я знаю,", "начал он:") + [{"type": "SPOKEN", "text": "всё будет хорошо."}]),
                ("«Я приду… — начал он, — но позже».",
                 _turn("Я приду…", "начал он,") + [{"type": "SPOKEN", "text": "но позже."}]),
                ("«\xa0Tu viens\u202f?\xa0demanda Luc.\n—\xa0Oui, répondit Anne.\xa0»",
                 _turn("Tu viens\u202f?", "demanda Luc.") + _turn("Oui,", "répondit Anne."))):
            self.check_deferred(source, rows)
            for params in (_auto_params(), _llm_params()):
                attempts = []
                result = tp.segment_chunk_adaptively(_stub_client([rows]), "stub", source, params, attempt_sink=attempts)
                self.assertEqual(1, len(attempts))
                self.assertEqual(rows, result)

    def test_interruptions_after_a_nested_quote_or_a_stop(self):
        for term in ("„Книгу“", "«Книгу»"):
            for mark in ",.!?…":
                speech = f"Она читала {term}{mark}"
                self.check_deferred(f"«{speech}\u202f– сказал он. — Потом ушла».",
                                    _turn(speech, "– сказал он. —") + [{"type": "SPOKEN", "text": "Потом ушла."}])
        self.check_deferred("«Oui, dit Luc.\r\n\u202f– Non, dit Anne.»", _turn("Oui,", "dit Luc.") + _turn("Non,", "dit Anne."))
        self.check_deferred("«Oui, dit Luc.\r\u202f– Non, dit Anne.»", _turn("Oui,", "dit Luc.") + _turn("Non,", "dit Anne."))
        self.check_deferred("«Он, — как мне кажется, — прав».", [{"type": "SPOKEN", "text": "Он, — как мне кажется, — прав."}])

    def test_an_enclosed_dash_does_not_set_the_role_of_a_later_heading(self):
        source = '«Она сказала:\n— Я прочла “Книгу”.» После этого наступила тишина.\n\n— Конец главы.'
        heading = "— Конец главы."
        rows = [*_turn("Она сказала:\n— Я прочла Книгу.", "После этого наступила тишина."),
                {"type": "NARRATOR", "text": heading}]
        params = _auto_params()
        resolutions = []
        accepted = tp.segment_chunk_adaptively(
            _stub_client([rows]), "stub", source, params, resolution_sink=resolutions)
        self.assertEqual(rows, accepted)
        self.assertTrue(_resumes(source, accepted, params, resolutions[0]))
        wrong = [*rows[:-1], {"type": "SPOKEN", "text": heading}]
        analysis = tp.get_segment_analysis(source, params)
        self.assertFalse(pq.get_segment_chunk_quality(source, wrong, analysis, params)["passed"])
        self.assertFalse(_resumes(source, wrong, params, "clean"))
        for source, good, bad in (
                ("‘He said:\n— I read “Book”.’ Silence fell.\n\n— Chapter Two.",
                 _rows(("S", "He said:\n— I read “Book”."), ("N", "Silence fell."), ("N", "— Chapter Two.")),
                 _rows(("S", "He said:\n— I read “Book”."), ("N", "Silence fell."), ("S", "— Chapter Two."))),
                ("‘He said:\n— I read «Book».’ Silence fell.\n\n— Chapter Two.",
                 _rows(("S", "He said:\n— I read «Book»."), ("N", "Silence fell."), ("N", "— Chapter Two.")),
                 _rows(("S", "He said:\n— I read «Book»."), ("N", "Silence fell."), ("S", "— Chapter Two."))),
                ("'He said:\n— I read \"Book\".' Silence fell.\n\n— Chapter Two.",
                 _rows(("S", 'He said:\n— I read "Book".'), ("N", "Silence fell."), ("N", "— Chapter Two.")),
                 _rows(("S", 'He said:\n— I read "Book".'), ("N", "Silence fell."), ("S", "— Chapter Two.")))):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                self.assertTrue(pq.validate_segment_quality(source, good, analysis, auto_quote_roles=True)["passed"])
                self.assertFalse(pq.validate_segment_quality(source, bad, analysis, auto_quote_roles=True)["passed"])

    def test_only_the_interrupted_turn_is_exempt_even_when_words_recur(self):
        turn = "«Да, — сказал он, — нет»"
        source = "До этого. " + turn + ". Сказал он. «Стой!»"
        analysis = pq.analyze_outer_quote_regions(source)
        start = source.index("«")
        self.assertEqual([(start, start + len(turn))], analysis.get("unverified_quote_ranges"))
        truth = [{"type": "NARRATOR", "text": "До этого."}, *_turn("Да,", "сказал он,"),
                 *_turn("нет.", "Сказал он."), {"type": "SPOKEN", "text": "Стой!"}]
        self.assertTrue(pq.validate_segment_quality(source, truth, analysis, auto_quote_roles=True)["passed"])
        for i in (0, 4, 5):
            wrong = truth.copy()
            wrong[i] = dict(truth[i], type="NARRATOR" if i == 5 else "SPOKEN")
            self.assertFalse(pq.validate_segment_quality(source, wrong, analysis, auto_quote_roles=True)["passed"])
            self.assertFalse(pq.validate_segment_quality(source, wrong)["passed"])

    def test_spoken_dashes_and_remarks_inside_inner_quotes_stay_spoken(self):
        for body in ("Он — мой брат — придёт завтра", "Москва — столица России",
                     "Он сказал: „А — Б“", "Он сказал: „Да, — сказал он, — нет“",
                     "Она сказала: „Я — дома“", "Она читала «Да! — сказал он. — Нет!»",
                     "Это был он, — тот самый человек"):
            source = f"«{body}»."
            with self.subTest(body=body):
                analysis = pq.analyze_outer_quote_regions(source)
                self.assertNotIn("unverified_quote_ranges", analysis)
                self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", source, analysis)[1])
                self.assertEqual("SPOKEN", analysis["regions"][0]["type"])
        source = "«Это правда — он сам говорил», — сказала Анна."
        self.assertEqual(_turn("Это правда — он сам говорил", ", — сказала Анна."),
                         pq.analyze_outer_quote_regions(source)["regions"])

    def test_cjk_nested_quotes_and_narration_controls_match_the_base_reading(self):
        for source, speech in (("「彼は「行け」と言った」。", "彼は行けと言った"),
                               ("「彼は『行け』と言った」。", "彼は行けと言った"),
                               ("「彼は「行け」と「来い」と言った」。", "彼は行けと来いと言った")):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source)
                self.assertEqual([{"type": "SPOKEN", "text": speech},
                                  {"type": "NARRATOR", "text": "。"}], analysis["regions"])
                self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", source, analysis)[1])
        source = '"She read “The Gate” aloud."\nThe door — it creaked — opened.'
        self.assertEqual([{"type": "SPOKEN", "text": "She read The Gate aloud."},
                          {"type": "NARRATOR", "text": "The door — it creaked — opened."}],
                         pq.analyze_outer_quote_regions(source)["regions"])
