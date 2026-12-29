"""Step 1 keeps quoted words inside a dash turn and defers interrupted guillemets."""
import itertools
import re
import time
import unittest
from unittest import mock

from hypothesis import example, given, strategies as st

import aisha_dash_dialogue
import dialogue_spans as ds
import generate_script as gs
import pass_quality as pq
import three_pass_generate as tp
from tests import hypothesis_profile  # noqa: F401
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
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

    def test_a_lower_case_name_does_not_make_a_cjk_pause_dash_a_dialogue_dash(self):
        for line, lead, quote, tail in (
                ("——de Gaulle说“走吧。”", "——de Gaulle说", "走吧。", ""),
                ("——de Gaulle 说“走吧。”", "——de Gaulle 说", "走吧。", ""),
                ("——de Gaulle 说， “走吧。”", "——de Gaulle 说，", "走吧。", ""),
                ("——de Gaulle 说，\u202f“走吧。”", "——de Gaulle 说，", "走吧。", ""),
                ("——de Gaulle 说：\u3000“走吧。”", "——de Gaulle 说：", "走吧。", ""),
                ("——tom说:“走吧。”", "——tom说:", "走吧。", ""),
                ("—tom：“走吧。”", "—tom：", "走吧。", ""),
                ("—tom： “走吧。”", "—tom：", "走吧。", ""),
                ("——iPhone说“走吧。”", "——iPhone说", "走吧。", ""),
                ("——eBay说“走吧。”", "——eBay说", "走吧。", ""),
                ("——alice说“走吧。”", "——alice说", "走吧。", ""),
                ("——“走吧。”van Gogh 说。", "——", "走吧。", "van Gogh 说。"),
                ("——“走吧。”van Gogh说。", "——", "走吧。", "van Gogh说。"),
                ("—iPhone은 “가자.”", "—iPhone은", "가자.", ""),
                ("— van Gogh는 “가자.”", "— van Gogh는", "가자.", ""),
                ("—van Goghは「行こう」と言った。", "—van Goghは", "行こう", "と言った。")):
            for source, truth in ((line, [("N", lead), ("S", quote)] + ([("N", tail)] if tail else [])),
                                  (f"天黑了。\n{line}", [("N", f"天黑了。\n{lead}"), ("S", quote)] + ([("N", tail)] if tail else []))):
                with self.subTest(source=source):
                    self.check(source, _rows(*truth), _rows(("S", line.lstrip("— "))) if source == line
                               else _rows(("N", "天黑了。"), ("S", line.lstrip("— "))))
                    self.assertTrue(_resumes(source, _rows(*truth), _auto_params(), "quote_presegmented"))
        # A corner bracket that touches the name shows it when nothing else does. Auto still asks the model.
        for lead in ("—kei", "—kei："):
            truth, wrong = _rows(("N", lead), ("S", "行こう")), _rows(("S", f"{lead[1:]}「行こう」"))
            self.check(f"{lead}「行こう」", truth, wrong, modes=("lexical", "llm"))
            self.check(f"{lead}「行こう」", truth, wrong, certified=False, modes=("auto",))
            self.assertTrue(_resumes(f"{lead}「行こう」", truth, _auto_params(), "clean"))
        # Unadopted curly single quotes before a Latin name keep the dash-line fallback matching base.
        for source, truth in (
                ("——‘走吧。’Tom说。", _rows(("N", "——"), ("S", "走吧。"), ("N", "Tom说。"))),
                ("天黑了。\n——‘走吧。’Tom说。\n没有人回答。",
                 _rows(("N", "天黑了。\n——"), ("S", "走吧。"), ("N", "Tom说。\n没有人回答。"))),
                ("— 그는 ‘Hello world’라고 말했다.",
                 _rows(("N", "— 그는"), ("S", "Hello world"), ("N", "라고 말했다.")))):
            with self.subTest(source=source):
                self.assertTrue(_passes_step_one(source, truth))
        self.assertFalse(pq._has_lower_case_word("iPhone说"))
        self.assertTrue(pq._has_lower_case_word("iPhone says"))
        # A dash line without its own single marks stays a pause beside a line that has them.
        for source, truth in (
                ("天黑了。\n——风很大。\n‘走吧。’他说。", _rows(("N", "天黑了。\n——风很大。"), ("S", "走吧。"), ("N", "他说。"))),
                ("夜が来た。\n—彼はTom’sへ行った。\n—‘行こう。’と彼は言った。",
                 _rows(("N", "夜が来た。\n—彼はTom’sへ行った。\n—"), ("S", "行こう。"), ("N", "と彼は言った。"))),
                ("밤이 왔다.\n— 바람이 불었다.\n— 그는 ‘Hello world’라고 말했다.\n아무도 없었다.",
                 _rows(("N", "밤이 왔다.\n— 바람이 불었다.\n— 그는"), ("S", "Hello world"), ("N", "라고 말했다.\n아무도 없었다.")))):
            with self.subTest(source=source):
                self.assertTrue(_passes_step_one(source, truth))
                self.assertTrue(_resumes(source, truth, _auto_params(), "clean"))

    def test_the_words_beside_the_quotation_show_a_spaced_cjk_pause_dash(self):
        for lead, quote, tail in (
                ("— e-mail 제목은", "안녕.", ""),
                ("— wi-fi 이름은", "우리집.", ""),
                ("— app store 리뷰는", "최고.", ""),
                ("— de Gaulle 장군이", "가자.", ""),
                ("— van Gogh 편지에는", "사랑하는 테오에게.", ""),
                ("— Vincent van Gogh 씨는 다시", "가자.", ""),
                ("— van Gogh 씨는", "가자.", ""),
                ("— de Gaulle 장군:", "가자.", ""),
                ("— e-mail 제목은", "Hello.", ""),
                ("——de Gaulle 说", "走吧。", ""),
                ("——", "走吧。", "van Gogh 说。")):
            line = f"{lead} “{quote}” {tail}".strip()
            for before, after in (("밤이 왔다. 바람이 불었다.", "아무도 대답하지 않았다."), ("밤이 왔다. 바람이 불었다.", "")):
                source = f"{before}\n{line}" + (f"\n{after}" if after else "")
                rest = "\n".join(filter(None, (tail, after)))
                truth = _rows(("N", f"{before}\n{lead}"), ("S", quote), *([("N", rest)] if rest else []))
                wrong = _rows(("N", before), ("S", line.lstrip("— ")), *([("N", after)] if after else []))
                self.check(source, truth, wrong, modes=("llm",))
                self.check(source, truth, wrong, modes=("lexical",))
                with self.subTest(source=source):
                    self.assertTrue(_resumes(source, truth, _auto_params(), "quote_presegmented"))
                    self.assertFalse(_resumes(source, wrong, _auto_params(), "clean"))
        # With no other line, the script inside the marks is the sign.
        alone = "— e-mail 제목은 “안녕.”"
        self.check(alone, _rows(("N", "— e-mail 제목은"), ("S", "안녕.")), _rows(("S", alone[2:])), modes=("lexical",))
        # The clause between two quotations on one line decides too (kills the between-quotes mutant).
        self.assertTrue(pq._is_quotation_framed_by_cjk("e-mail 제목은 “안녕” 그리고 “가자.”", False))
        self.assertFalse(pq._is_quotation_framed_by_cjk("e-mail 제목은 “안녕” 그리고 and “가자.”", False))
        self.assertTrue(pq._is_quotation_framed_by_cjk("“Hello.” 说。", False, True))
        self.assertTrue(pq._is_quotation_framed_by_cjk("“Hello.” van Gogh 说。", False, True))
        self.assertFalse(pq._is_quotation_framed_by_cjk("e-mail 제목는 “Hello.”", False, False))
        # A Western word on either side, or no other sign of the script, keeps the dash turn.
        for speech in ("She wrote 北京 “Peking” on the map.", "She wrote 北京 “首都” on the map.",
                       "I love 서울 “a lot.”", "The word 서울 means “수도” here."):
            with self.subTest(speech=speech):
                self.assertEqual(_rows(("S", speech)), pq.analyze_outer_quote_regions(f"— {speech}")["regions"])

    def test_a_foreign_word_of_any_length_keeps_a_western_dash_turn(self):
        for speech in ("The sign 東京都庁舎前駅 means “metro”", "Yesterday I read 「東京」 in 渋谷",
                       "走吧！ I said “Go!”", "I read “The Gate” at 北京大学图书馆",
                       "I read “The Gate” at 東京国立博物館",
                       "The kanji 山 and 川 mean “hill” and “river”"):
            for before in ("", "Ann sat down.\n", "天黑了，他站起来，走到窗前。\n"):
                source = f"{before}— {speech} — said Ann."
                with self.subTest(source=source):
                    turn = _turn(speech, "said Ann.")
                    self.check(source, [*(_rows(("N", before.strip())) if before else []), *turn], _rows(("N", source)))
        mixed = "— 你好吗 — said Ann. “Go.”"
        mixed_a = pq.analyze_outer_quote_regions(mixed, auto_quote_roles=True)
        self.assertEqual(_turn("你好吗", "said Ann. “Go.”"), mixed_a["regions"])
        self.assertTrue(mixed_a.get("dash_quote_marks"))
        # An explicit reporting tag after a dash overrides CJK quote-colon adjacency too.
        tagged_colon = "— The sign 東京都庁舎前駅：「metro」 — said Ann."
        self.assertEqual(_turn("The sign 東京都庁舎前駅：「metro」", "said Ann."),
                         pq.analyze_outer_quote_regions(tagged_colon, auto_quote_roles=True)["regions"])
        padded_colon = "— The sign 東京都庁舎前駅： 「metro」 — said Ann."
        self.assertEqual(_turn("The sign 東京都庁舎前駅： 「metro」", "said Ann."),
                         pq.analyze_outer_quote_regions(padded_colon, auto_quote_roles=True)["regions"])

    @given(st.sampled_from(("e-mail 제목은", "app store 이름은", "van Gogh 편지에는", "Wi-Fi 이름은")))
    @example("e-mail 제목은")
    def test_a_korean_topic_frames_a_foreign_quote_without_neighboring_lines(self, lead):
        source = f"— {lead} “Hello.”"
        truth = _rows(("N", f"— {lead}"), ("S", "Hello."))
        wrong = _rows(("S", source[2:]))
        self.assertTrue(_passes_step_one(source, truth))
        self.assertFalse(_passes_step_one(source, wrong))
        self.assertTrue(_resumes(source, truth, _auto_params(), "quote_presegmented"))
        self.assertFalse(_resumes(source, wrong, _auto_params(), "clean"))

    def test_foreign_punctuation_and_names_do_not_invert_a_western_turn(self):
        for speech in ("I called 박성은 “my friend.”",
                       "We call it “the old road” near 東京都庁舎前駅。",
                       "On the sign I can read 東京都庁舎前駅： 「metro」 is underneath.",
                       "She shouted “stop” and then 走れ。"):
            with self.subTest(speech=speech):
                source = f"— {speech}"
                truth = _rows(("S", speech))
                self.assertTrue(_passes_step_one(source, truth))
                self.assertTrue(_resumes(source, truth, _auto_params(), "clean"))

    @given(st.sampled_from(("제목 e-mail", "문의 SMS", "안내 Wi-Fi", "작가가 e-mail")),
           st.sampled_from((":", "：")), st.sampled_from(("안녕.", "See you.", "Привет.")))
    @example("제목 e-mail", ":", "안녕.")
    @example("제목 e-mail", "：", "안녕.")
    @example("작가가 e-mail", ":", "Привет.")
    @example("제목 e-mail", ":", "Hello.")
    def test_a_hangul_label_with_a_borrowed_word_sets_the_quote_roles(self, label, colon, quote):
        source = f"— {label}{colon} “{quote}”"
        truth = _rows(("N", f"— {label}{colon}"), ("S", quote))
        wrong = _rows(("S", source[2:]))
        self.check(source, truth, wrong)
        for resolution in ("clean", "quote_presegmented"):
            self.assertTrue(_resumes(source, truth, _auto_params(), resolution))
            self.assertFalse(_resumes(source, wrong, _auto_params(), resolution))

    def test_standalone_western_turn_keeps_a_reading_in_its_script(self):
        for lead, quoted, tail in (("It is written 東京 ", "とうきょう.", ""),
                                   ("You write it 東京 (", "とうきょう", ")."),
                                   ("My name is 山田 ", "山", " 太郎."),
                                   ("I copied 제목 e-mail: ", "안녕.", ""),
                                   ("We copied 제목 app store: ", "안녕.", ""),
                                   ("I copied 제목: ", "안녕.", "")):
            line = f"{lead}“{quoted}”{tail}"
            source = f"— {line}"
            with self.subTest(source=source):
                wrong = _rows(("N", f"— {lead}".rstrip()), ("S", quoted))
                if tail:
                    wrong.append({"type": "NARRATOR", "text": tail})
                self.check(source, _rows(("S", line)), wrong, certified=False)
                self.assertTrue(_resumes(source, _rows(("S", line)), _auto_params(), "clean"))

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

    def test_author_first_credit_shape_cannot_hide_a_spoken_sentence(self):
        for speech in ("Meet Nora Moss, in “Studio Two,” after lunch.",
                       "Was Nora Moss, in “The Gate,” the editor?",
                       "Nora Moss, in “Studio Two” or “Studio Three”?",
                       "Nora Moss, in “Studio Two,” please!",
                       "Leo Tolstoy, in “War and Peace,” wrote about Russia.",
                       "Mary Jane, in “The Gate,” found a key.",
                       "Émile Zola, dans «Germinal», décrit la mine.",
                       "Gabriel García Márquez, en «Cien años de soledad», cuenta una historia.",
                       "Johann Wolfgang von Goethe, in „Faust“, beschreibt eine Wette.",
                       "Лев Толстой, в «Войне и мире», описал войну.",
                       "Extrait de « Germinal » d’Émile Zola ?",
                       "Trecho de “Dom Casmurro” de Machado de Assis?",
                       "Tratto da «I promessi sposi» di Manzoni?",
                       "One of “The Gate” chapters is missing.",
                       "Stories of “War and Peace” are long.",
                       "I read a passage from “The Gate,” Aunt May.",
                       "I read a chapter from “War and Peace” by Leo Tolstoy.",
                       "I read a poem from “Leaves of Grass” by Walt Whitman.",
                       "J’ai lu un extrait de « Germinal » par Émile Zola.",
                       "Leí un fragmento de «Cien años de soledad» de Gabriel García Márquez.",
                       "Eu li um trecho de “Dom Casmurro” de Machado de Assis.",
                       "Ho letto un brano da “I promessi sposi” di Alessandro Manzoni."):
            with self.subTest(speech=speech):
                source = f"— {speech}"
                self.assertTrue(_passes_step_one(source, _rows(("S", speech))))
                narration = _rows(("N", source))
                self.assertFalse(_passes_step_one(source, narration))
                self.assertFalse(_resumes(source, narration, _auto_params(), "clean"))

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

    def test_a_certified_split_resumes_when_the_reply_now_decides_the_dash_turns(self):
        lexical = gs.LLMGenParams(segmentation="lexical", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        shown = "Ana leyó el cartel ‘Cerrado’ en voz alta."
        turn = _turn("Vámonos", "dijo Luis.")
        for source, truth, params in (
                # Single quotation marks beside a dash turn, and a verb that became a reporting verb.
                (f"{shown}\n— Vámonos — dijo Luis.", [*_rows(("N", shown)), *turn], lexical),
                ("— Se llamaba —dijo el cura— Ruy Pérez, el cual me contó un caso.",
                 [*_turn("Se llamaba", "dijo el cura"), *_rows(("S", "Ruy Pérez, el cual me contó un caso."))],
                 _auto_params())):
            with self.subTest(source=source):
                self.assertEqual([None], tp.get_step1_quote_resolutions([source], params))
                for label in ("quote_presegmented", "clean"):
                    self.assertTrue(_resumes(source, truth, params, label))
                    swapped = [dict(row, type="NARRATOR" if row["type"] == "SPOKEN" else "SPOKEN") for row in truth]
                    self.assertFalse(_resumes(source, swapped, params, label))


class ReplyRangeTests(unittest.TestCase):
    """The marks of these lines decide, or the reply does. The correct split passes in every mode and on resume."""

    def get_words(self, rows):
        return [(row["type"], re.findall(r"\w+", row["text"])) for row in rows]

    def assert_router_accepts_saved_rows(self, source, rows, rejected):
        from fastapi import HTTPException
        from routers import script

        records = [{"text": source}]
        params = _auto_params()
        spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        for label in ("clean", "quote_presegmented"):
            with self.subTest(label=label):
                checkpoint = dict(stage="segment", chunks_done=1, segmented=rows, resolutions=[label],
                                  segment_chunk_counts=[len(rows)])
                self.assertIsNone(script._get_verified_checkpoint_cut(checkpoint, records, spec))
                checkpoint.update(segmented=rejected, segment_chunk_counts=[len(rejected)])
                with self.assertRaises(HTTPException) as error:
                    script._get_verified_checkpoint_cut(checkpoint, records, spec)
                self.assertEqual(409, error.exception.status_code)

    @given(st.sampled_from(("제목", "标题", "表紙")), st.sampled_from(("app store", "help desk", "café notes")),
           st.booleans())
    @example("제목", "app store", True)
    @example("제목", "café notes", False)
    def test_mixed_labels_accept_multiword_and_accented_borrowings(self, cjk, latin, latin_first):
        label = f"{latin} {cjk}" if latin_first else f"{cjk} {latin}"
        source = f"— {label}: “Hello.”"
        rows = _rows(("N", f"— {label}:"), ("S", "Hello."))
        inverted = _rows(("S", f"— {label}:"), ("N", "Hello."))
        self.assert_certified(source, rows, inverted)
        self.assert_router_accepts_saved_rows(source, rows, inverted)
        western = f"— We copied {cjk}: “Hello.”"
        self.assertTrue(_passes_step_one(western, _rows(("S", western))))
        self.assertFalse(_passes_step_one(western, _rows(("N", f"— We copied {cjk}:"), ("S", "Hello."))))

    def test_latin_first_particle_labels_and_trailing_tags_split_cleanly(self):
        for lead, quote in (("eBay seller 김씨가", "Hello."), ("eBay seller 김씨:", "Hello."),
                            ("eBay seller 王先生:", "Hello."), ("eBay seller 田中さん:", "Hello."),
                            ("eBay seller Kim 씨가", "가자."), ("van Gogh 씨는", "Hello.")):
            with self.subTest(lead=lead):
                source = f"— {lead} “{quote}”"
                truth = _rows(("N", f"— {lead}"), ("S", quote))
                wrong = _rows(("S", source[2:]))
                self.assertTrue(_passes_step_one(source, truth))
                self.assertFalse(_passes_step_one(source, wrong))
                self.assert_router_accepts_saved_rows(source, truth, wrong)
        for lead, quote, tag in (("제목 e-mail:", "Hello.", "he said."),
                                 ("表紙 back cover:", "Hello.", "he said."),
                                 ("제목 e-mail:", "Hello.", "he left."),
                                 ("제목 e-mail:", "Hello.", "it works."),
                                 ("제목 e-mail:", "Hello.", "she smiled.")):
            with self.subTest(lead=lead, tag=tag):
                source = f"— {lead} “{quote}” {tag}"
                truth = _rows(("N", f"— {lead}"), ("S", quote), ("N", tag))
                wrong = _rows(("S", source[2:]))
                self.assertTrue(_passes_step_one(source, truth))
                self.assertFalse(_passes_step_one(source, wrong))

    def test_a_russian_editorial_credit_can_resume_as_narration(self):
        for lead in ("Указатель", "Предисловие", "Примечания"):
            source = f"— {lead} к «Северным огням», русский перевод."
            rows = _rows(("N", source))
            self.assertEqual([None], tp.get_step1_quote_resolutions([source], _auto_params()))
            self.assertEqual(rows, tp.segment_chunk_adaptively(_stub_client([rows]), "stub", source, _auto_params()))
            wrong_title = _rows(("N", f"— {lead} к «Маленькой деревне», русский перевод."))
            self.assertFalse(_passes_step_one(source, wrong_title))
            self.assert_router_accepts_saved_rows(source, rows, wrong_title)
        source = "Nobody spoke.\n— Указатель к «Северным огням».\nIt was cold."
        truth = _rows(("N", "Nobody spoke."), ("N", "— Указатель к «Северным огням»."), ("N", "It was cold."))
        self.assertTrue(_passes_step_one(source, truth))
        self.assertTrue(_resumes(source, truth, _auto_params(), "clean"))

    def test_cjk_naming_and_reference_verbs_do_not_split_out_speech(self):
        for line in ("— ‘서울’이라고 부른다.", "— ‘가자’라고 적혀 있다.", "— ‘별’이라고 불러.",
                     "— ‘別’と言う名前。", "— ‘別’と言われている。", "— ‘英雄’说的是谁？"):
            with self.subTest(line=line):
                narrated = _rows(("N", line))
                self.assertTrue(_passes_step_one(line, narrated))
                self.assertTrue(_resumes(line, narrated, _auto_params(), "clean"))

    def test_a_glued_japanese_reporting_clause_defers_to_the_reply(self):
        source = "雨が降った。\n— ‘Please wait’と彼女が言った。\n誰も動かなかった。"
        split = _rows(("N", "雨が降った。"), ("S", "Please wait"), ("N", "と彼女が言った。\n誰も動かなかった。"))
        old = _rows(("N", "雨が降った。"), ("S", "‘Please wait’と彼女が言った。"), ("N", "誰も動かなかった。"))
        self.assertEqual([None], tp.get_step1_quote_resolutions([source], _auto_params()))
        self.assertTrue(_passes_step_one(source, split))
        self.assert_router_accepts_saved_rows(source, old, _rows(("N", source)))

    def test_doubled_dash_quote_preserves_the_older_narrator_rows(self):
        source = "——“Let’s go”——said Tom。"
        old = _rows(("N", "——"), ("S", "Let’s go"), ("N", "——said Tom。"))
        swapped = _rows(("N", "——"), ("N", "Let’s go"), ("S", "——said Tom。"))
        self.assert_router_accepts_saved_rows(source, old, swapped)

    @given(st.sampled_from(("——", "––")), st.sampled_from((("“", "”"), ("«", "»"), ('"', '"'))),
           st.sampled_from(("indent", "narration", "second_turn")))
    @example("——", ("“", "”"), "narration")
    def test_earlier_doubled_dash_rows_resume_with_neighbouring_text(self, dash, pair, layout):
        opener, closer = pair
        source = f"{dash}{opener}Wait here{closer}{dash}said Tom。"
        old = _rows(("N", dash), ("S", "Wait here"), ("N", f"{dash}said Tom。"))
        if layout == "indent":
            source = "  " + source
        elif layout == "narration":
            source += "\nThe lamp fell."
            old[-1]["text"] += "\nThe lamp fell."
        else:
            source += f"\n{dash}{opener}Look out{closer}{dash}said May。"
            old[-1]["text"] += f"\n{dash}"
            old.extend(_rows(("S", "Look out"), ("N", f"{dash}said May。")))
        swapped = [dict(row, type="NARRATOR") if index == 1 else row for index, row in enumerate(old)]
        self.assert_router_accepts_saved_rows(source, old, swapped)

    @given(st.sampled_from(["——", "–—", "––", "———"]), st.sampled_from(["", " "]),
           st.sampled_from(["“Let’s go”", "“Go!”", "«Va !»"]),
           st.sampled_from(["", "——", " —— "]), st.sampled_from(["said Tom.", "Tom said.", "dit Paul."]),
           st.sampled_from(["\nIt was dark.", "\n\nIt was dark. Nobody spoke."]))
    @example("——", "", "“Let’s go”", "——", "said Tom.", "\nIt was dark.")
    @example("——", "", "“Let’s go”", "", "said Tom.", "\nIt was dark.")
    def test_a_doubled_dash_turn_in_a_longer_chunk_keeps_its_saved_rows(self, dash, gap, quote, join, tag, below):
        """The earlier reader put both dashes in narrator rows. Those rows give every word the right role."""
        source = f"{dash}{gap}{quote}{join or ' '}{tag}{below}"
        old = _rows(("N", dash), ("S", quote[1:-1].strip()),
                    ("N", f"{join.strip()}{' ' if join == ' —— ' else ''}{tag}{below}"))
        swapped = _rows(("N", dash), ("N", quote[1:-1].strip()), ("S", old[2]["text"]))
        self.assert_router_accepts_saved_rows(source, old, swapped)

    @given(st.sampled_from(["——", "–—", "––", "———"]), st.sampled_from(["", " "]),
           st.sampled_from(["“Let’s go,”", "“Let’s go!”", "“Let’s go”", "« Va ! »", "„Geh!“"]),
           st.sampled_from(["{d}said Tom.", " {d} said Tom.", " said Tom.", " Tom said.", "", "{d}said Tom,{d}“now.”"]),
           st.sampled_from(["", "It was dark.\n", "“Hello,” said Ann.\n"]), st.sampled_from(["", "\nIt was dark."]))
    @example("——", "", "“Let’s go,”", "{d}said Tom.", "", "")
    @example("——", "", "« Va ! »", "{d}said Tom.", "", "\nIt was dark.")
    @example("——", "", "«Va»", " dit Paul.", "", "")
    @example("———", "", "«Иди»", " сказал он.", "", "")
    @example("––", " ", "«Vete»", " dijo Ana.", "", "")
    @example("– —", "", "« Va ! »", " dit Paul.", "", "")
    @example("——", "", "“Let’s go”", "", "", "")
    @example("——", "", "“Let’s go,”", "{d}said Tom,{d}“now.”", "“Hello,” said Ann.\n", "\nIt was dark.")
    def test_a_doubled_dash_turn_reads_like_a_single_dash(self, dash, gap, quote, tail, above, below):
        def read(mark):
            source = f"{above}{mark}{gap}{quote}{tail.format(d=mark)}{below}"
            analysis = tp.get_segment_analysis(source, _auto_params())
            return (tp.get_step1_quote_resolutions([source], _auto_params()),
                    [(row["type"], char) for row in analysis["regions"] for char in row["text"] if char.isalnum()],
                    [first for _, _, first in analysis.get("reply_ranges", ())])

        self.assertEqual(read("—"), read(dash))

    def test_ambiguous_padded_guillemets_after_repeated_dashes_defer(self):
        params = _auto_params()
        for dash in ("—", "–", "——", "———", "––", "– —"):
            source = f"{dash}« Va ! » Tom said."
            with self.subTest(source=source):
                self.assertEqual([None], tp.get_step1_quote_resolutions([source], params))

    def test_a_reporting_clause_keeps_an_unpunctuated_quote_spoken(self):
        from fastapi import HTTPException
        from routers import script

        params = _auto_params()
        for dash in ("—", "–", "——", "———", "––", "– —"):
            source = f"{dash}“Let’s go” said Tom."
            correct = _rows(("S", "“Let’s go”"), ("N", "said Tom."))
            swapped = _rows(("N", dash), ("N", "Let’s go"), ("S", "said Tom."))
            with self.subTest(dash=dash):
                labels = []
                self.assertEqual(correct, tp.segment_chunk_adaptively(
                    _stub_client([swapped]), "stub", source, params, resolution_sink=labels))
                self.assertEqual(["quote_presegmented"], labels)
                records = [{"text": source}]
                spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                            **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
                checkpoint = dict(stage="segment", chunks_done=1, segmented=swapped, resolutions=["clean"])
                with self.assertRaises(HTTPException) as error:
                    script._get_verified_checkpoint_cut(checkpoint, records, spec)
                self.assertEqual(409, error.exception.status_code)

    def test_a_doubled_dash_save_with_only_the_turn_swapped_is_refused(self):
        """The neighbouring narration keeps its role, so only the turn itself can show the fault."""
        for source, saved, flips in (
                ("——“Go,”——said Tom.", (("N", "——"), ("S", "Go,"), ("N", "——said Tom.")), ((1,), (2,), (1, 2))),
                ("——“Go,”——said Tom.\n——“No,”——said Ann.",
                 (("N", "——"), ("S", "Go,"), ("N", "——said Tom.\n——"), ("S", "No,"), ("N", "——said Ann.")),
                 ((1,), (3,), (0, 1, 2, 3, 4))),
                ("“Come in,” said Ann.\n——“Go,”——said Tom.",
                 (("S", "Come in,"), ("N", "said Ann.\n——"), ("S", "Go,"), ("N", "——said Tom.")), ((1,), (2,), (3,))),
                ("——“Go,”——said Tom,——“now.”",
                 (("N", "——"), ("S", "Go,"), ("N", "——said Tom,——"), ("S", "now.")), ((1,), (3,)))):
            for flipped in flips:
                with self.subTest(source=source, flipped=flipped):
                    rejected = [({"N": "S", "S": "N"}[kind] if index in flipped else kind, text)
                                for index, (kind, text) in enumerate(saved)]
                    self.assert_router_accepts_saved_rows(source, _rows(*saved), _rows(*rejected))

    def test_doubled_dash_western_turns_keep_dashes_out_of_spoken_rows(self):
        for source in (
                "——« Va !» dit Paul.",
                "——„Geh!“ sagte Tom.",
                "——«Уходи!» сказал Том.",
                "——“Go!” said Tom.",
                "—— « Va ! » — dit Paul."):
            with self.subTest(source=source):
                single = source[1:]
                rows = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)["regions"]
                single_rows = pq.analyze_outer_quote_regions(single, auto_quote_roles=True)["regions"]
                spoken_rows = [row["text"] for row in rows if row["type"] == "SPOKEN"]
                self.assertEqual([row["text"] for row in single_rows if row["type"] == "SPOKEN"], spoken_rows, rows)
                self.assertTrue(spoken_rows and not any(ch in "—–" for text in spoken_rows for ch in text), rows)

    @given(st.sampled_from(("——", "––")), st.sampled_from(("——", " ", " – ")))
    @example("——", " ")
    def test_earlier_doubled_dash_rows_resume_before_another_chunk_without_counts(self, opening, closing):
        from fastapi import HTTPException
        from routers import script

        params = _auto_params()
        source = f"{opening}“Wait here,”{closing}said Tom.\nThe lantern fell."
        records = [{"text": source}, {"text": "May opened the door."}]
        spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        old = _rows(("N", opening), ("S", "Wait here,"),
                    ("N", f"{closing.lstrip()}said Tom.\nThe lantern fell."), ("N", "May opened the door."))
        for label in ("quote_presegmented", "clean"):
            with self.subTest(label=label):
                checkpoint = dict(stage="segment", chunks_done=2, segmented=old, resolutions=[label, "clean"])
                self.assertIsNone(script._get_verified_checkpoint_cut(checkpoint, records, spec))
                checkpoint["segmented"] = [old[0], dict(old[1], type="NARRATOR"), *old[2:]]
                with self.assertRaises(HTTPException) as error:
                    script._get_verified_checkpoint_cut(checkpoint, records, spec)
                self.assertEqual(409, error.exception.status_code)

    @given(st.sampled_from(("—", "–", "——", "———", "––", "– —")), st.sampled_from(("——", " ", " – ")))
    @example("—", " ")
    @example("———", "——")
    @example("– —", " ")
    def test_earlier_doubled_dash_model_rows_keep_the_tag_with_the_next_sentence(self, dash, join):
        from fastapi import HTTPException
        from routers import script

        params = _llm_params()
        source = f"{dash}“Wait here,”{join}said Tom.\nThe lantern fell."
        old = _rows(("N", dash), ("S", "Wait here,"), ("N", f"{join.strip()}said Tom.\nThe lantern fell."))
        labels = []
        self.assertEqual(old, tp.segment_chunk_adaptively(
            _stub_client([old]), "stub", source, params, resolution_sink=labels))
        self.assertEqual(["clean"], labels)
        records = [{"text": source}]
        spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        checkpoint = dict(stage="segment", chunks_done=1, segmented=old, resolutions=labels)
        self.assertIsNone(script._get_verified_checkpoint_cut(checkpoint, records, spec))
        checkpoint["segmented"] = [old[0], dict(old[1], type="NARRATOR"), old[2]]
        with self.assertRaises(HTTPException) as error:
            script._get_verified_checkpoint_cut(checkpoint, records, spec)
        self.assertEqual(409, error.exception.status_code)

    @given(st.sampled_from(("—", "–", "——", "———", "––", "– —")), st.sampled_from(("{d}", " {d} ", " ")),
           st.sampled_from((("“Wait here,”", "said Tom."), ("« Va ! »", "dit Paul."), ("«Иди!»", "сказал он."))),
           st.sampled_from(("\n", "\n\n")), st.booleans(), st.sampled_from(("auto", "lexical", "llm")))
    @example("—", " {d} ", ("“Wait here,”", "said Tom."), "\n", True, "llm")
    @example("———", "{d}", ("“Wait here,”", "said Tom."), "\n", True, "llm")
    @example("– —", " {d} ", ("“Wait here,”", "said Tom."), "\n", False, "llm")
    @example("———", "{d}", ("“Wait here,”", "said Tom."), "\n", False, "auto")
    def test_model_rows_can_keep_the_tag_with_the_next_sentence_behind_any_dash(self, dash, join, turn, gap, keep, mode):
        """One narrator row holds the tag and the narration below it across all dash styles and modes."""
        from fastapi import HTTPException
        from routers import script

        (quote, tag), join = turn, join.format(d=dash)
        source = f"{dash} {quote}{join}{tag}{gap}The lantern fell."
        speech = quote.strip("“”«» ")
        rows = (_rows(("N", dash), ("S", speech), ("N", f"{join}{tag}{gap}The lantern fell.".strip())) if keep
                else _rows(("S", speech), ("N", f"{tag}{gap}The lantern fell.")))
        params = _llm_params() if mode == "llm" else _auto_params()
        if mode == "lexical":
            params.segmentation = "lexical"
        labels = []
        if mode == "llm":
            self.assertEqual(rows, tp.segment_chunk_adaptively(
                _stub_client([rows]), "stub", source, params, resolution_sink=labels))
            self.assertEqual(["clean"], labels)
            spec = dict(chunk_digests=tp.get_segment_chunk_digests([{"text": source}]), params=vars(params),
                        **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
            checkpoint = dict(stage="segment", chunks_done=1, segmented=rows, resolutions=labels)
            self.assertIsNone(script._get_verified_checkpoint_cut(checkpoint, [{"text": source}], spec))
            for role, wrong in (("SPOKEN", "NARRATOR"), ("NARRATOR", "SPOKEN")):
                at = max(index for index, row in enumerate(rows) if row["type"] == role)
                checkpoint["segmented"] = [*rows[:at], dict(rows[at], type=wrong), *rows[at + 1:]]
                with self.subTest(swapped=role), self.assertRaises(HTTPException) as error:
                    script._get_verified_checkpoint_cut(checkpoint, [{"text": source}], spec)
                self.assertEqual(409, error.exception.status_code)
        else:
            analysis = tp.get_segment_analysis(source, params)
            self.assertTrue(pq.get_segment_chunk_quality(source, rows, analysis, params)["passed"], (mode, source, rows))
            # The marks settle these turns, so an Auto or Lexical save has their rows, with the leading dash.
            if keep:
                self.assertTrue(pq.is_completed_prefix_matching(
                    rows, [source], 1, auto_quote_roles=tp.get_segment_auto_quote_policy(params),
                    segment_controls=params, quote_resolutions=["clean"]))

    def _check_saves(self, chunks, rows, params, label, admitted):
        """The router's verdict on one completed chunk, with and without the saved row counts."""
        from fastapi import HTTPException
        from routers import script

        records = [{"text": chunk} for chunk in chunks]
        done = len(rows)
        spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        checkpoint = dict(stage="segment", chunks_done=done, segmented=[row for part in rows for row in part],
                          resolutions=[label, *["clean"] * (done - 1)])
        for counts in ({}, {"segment_chunk_counts": [len(part) for part in rows]}):
            with self.subTest(chunk=chunks[0], rows=rows[0], label=label, counts=counts):
                if admitted:
                    self.assertIsNone(script._get_verified_checkpoint_cut({**checkpoint, **counts}, records, spec))
                    continue
                with self.assertRaises(HTTPException) as error:
                    script._get_verified_checkpoint_cut({**checkpoint, **counts}, records, spec)
                self.assertEqual(409, error.exception.status_code)

    @given(st.sampled_from(("auto", "lexical")), st.sampled_from(("—", "——", "– —")))
    @example("auto", "—")
    def test_a_legacy_dash_checkpoint_preserves_word_boundaries(self, mode, dash):
        source = f"{dash} “Carry the lantern,” said Jo."
        chunks = [source, "Nobody moved.", "The door opened."]
        params = _auto_params()
        params.segmentation = mode
        label = tp.get_step1_quote_resolutions(chunks, params)[0]
        self.assertEqual("quote_presegmented", label)
        following = _rows(("N", chunks[1]))
        for words, admitted in (([("S", "Carry the lantern,")], True),
                                ([("S", "Carry the lan"), ("S", "tern,")], False),
                                ([("S", "Carry thelantern,")], False)):
            rows = _rows(("N", dash), *words, ("N", "said Jo."))
            self._check_saves(chunks, [rows, following], params, label, admitted)

    def test_a_legacy_dash_checkpoint_requires_a_printed_speaker_label(self):
        chunks = ["— “Carry the lantern,” said Jo.", "Nobody moved.", "The door opened."]
        params = _auto_params()
        label = tp.get_step1_quote_resolutions(chunks, params)[0]
        self.assertEqual("quote_presegmented", label)
        rows = _rows(("N", "—"), ("S", "Carry the lantern,"), ("N", "said Jo."))
        following = _rows(("N", chunks[1]))
        self._check_saves(chunks, [rows, following], params, label, True)
        rows[1]["source_label"] = "May:"
        self._check_saves(chunks, [rows, following], params, label, False)

    def test_a_legacy_dash_checkpoint_preserves_a_split_before_the_comma(self):
        chunks = ["— «Иди», — сказал он, — «живо».", "Nobody moved.", "The door opened."]
        params = _auto_params()
        label = tp.get_step1_quote_resolutions(chunks, params)[0]
        self.assertEqual("quote_presegmented", label)
        rows = _rows(("N", "—"), ("S", "Иди"), ("N", ", — сказал он, —"), ("S", "живо."))
        self._check_saves(chunks, [rows, _rows(("N", chunks[1]))], params, label, True)

    @given(st.sampled_from(("auto", "lexical")), st.sampled_from((" ", "\n", "\u00a0")),
           st.sampled_from((("1", ",", "000"), ("12", "–", "34"), ("Red", "–", "Blue"))))
    @example("auto", " ", ("1", ",", "000"))
    def test_a_legacy_dash_checkpoint_keeps_internal_punctuation_attached(self, mode, space, parts):
        left, mark, right = parts
        original = f"{left}{mark}{right}"
        chunks = [f'— “Bring {original} lanterns,” — said Jo.', "Nobody moved.", "The door opened."]
        params = _auto_params()
        params.segmentation = mode
        label = tp.get_step1_quote_resolutions(chunks, params)[0]
        self.assertEqual("quote_presegmented", label)
        following = _rows(("N", chunks[1]))
        for value in (original, f"{left}{mark}{space}{right}", f"{left}{space}{mark}{right}"):
            rows = _rows(("N", "—"), ("S", f"Bring {value} lanterns,"), ("N", "— said Jo."))
            self._check_saves(chunks, [rows, following], params, label, value == original)

    @given(st.sampled_from(("—", "–", "——", "———", "––", "– —")), st.sampled_from(("{d}", " {d} ", " {d}")),
           st.sampled_from((("«Иди»", ",", "сказал он."), ("«Vete»", "", "dijo Ana."), ("“Go”", "", "said Tom."),
                            ("„Geh“", ",", "sagte Paul."))),
           st.sampled_from(("", "\nThe lantern fell.")), st.sampled_from(("clean", "compact", "adaptive_split")))
    @example("—", " {d} ", ("«Иди»", ",", "сказал он."), "", "clean")
    @example("—", " {d}", ("«Vete»", "", "dijo Ana."), "\nThe lantern fell.", "clean")
    def test_a_model_save_resumes_where_the_marks_now_settle_the_turn(self, dash, join, turn, below, label):
        """The marks left `— «Иди», — сказал он.` to the model before #3069. The model drops the dashes and the marks."""
        quote, comma, tag = turn
        source = f"{dash} {quote}{comma}{join.format(d=dash)}{tag}{below}"
        params = _auto_params()
        chunks = [source, "Nobody moved.", "The door opened."]
        self.assertEqual("quote_presegmented", tp.get_step1_quote_resolutions(chunks, params)[0])
        speech = quote.strip("“”«»„")
        narration = [("N", below.strip())] if below else []
        after = _rows(("N", "Nobody moved."))
        for rows, admitted in (([("S", speech), ("N", tag), *narration], True),
                               ([("S", speech), ("N", f"{tag}{below}")], True),
                               ([("N", speech), ("S", tag), *narration], False),
                               ([("S", f"{speech}{comma} {tag}"), *narration], False),
                               ([("N", f"{speech}{comma} {tag}"), *narration], False)):
            for more in ([], [after]):
                self._check_saves(chunks, [_rows(*rows), *more], params, label, admitted)

    @given(st.sampled_from(("—", "–", "——", "———", "––", "– —")), st.sampled_from(("{d}", " {d} ", " {d}")),
           st.sampled_from((",", ".")), st.sampled_from(("auto", "lexical")))
    @example("—", " {d} ", ",", "auto")
    @example("—", " {d} ", ",", "lexical")
    def test_an_interrupted_turn_that_the_marks_settled_before_can_resume(self, dash, join, stop, mode):
        """The earlier rows keep the dashes and the comma behind the quotation with the narrator."""
        params = _auto_params()
        params.segmentation = mode
        join = join.format(d=dash)
        source = f"{dash} «Пора домой»,{join}сказал он{stop} {dash} «Пора домой»."
        rows = [("N", dash), ("S", "Пора домой"), ("N", f",{join}сказал он{stop} {dash}"), ("S", "Пора домой"), ("N", ".")]
        chunks = [source, "Nobody moved.", "The door opened."]
        # Spaced repeated dashes (`– —`) read identically to `——`, so the marks settle the turn.
        settled = tp.get_step1_quote_resolutions(chunks, params)[0] == "quote_presegmented"
        self.assertTrue(settled)
        for role, at, admitted in (("N", 2, True), ("S", 2, False), ("N", 1, False), ("N", 3, False)):
            part = [(role, text) if index == at else (kind, text) for index, (kind, text) in enumerate(rows)]
            for more in ([], [_rows(("N", "Nobody moved."))]):
                self._check_saves(chunks, [_rows(*part), *more], params, "quote_presegmented", admitted)

    def test_a_reply_is_still_refused_where_no_dash_turn_changed(self):
        """The marks settled `“Go,” said Tom.` before too, so a run cannot have saved a reply without its comma."""
        chunks = ["“Go,” said Tom.", "Nobody moved.", "The door opened."]
        for mode in ("auto", "lexical"):
            params = _auto_params()
            params.segmentation = mode
            for speech in ("Go,", "Go"):
                self._check_saves(chunks, [_rows(("S", speech), ("N", "said Tom."))], params, "clean", speech == "Go,")

    def test_the_comma_behind_a_quotation_does_not_make_the_tag_speech(self):
        for dash, join, mode in itertools.product(("—", "——", "– —"), ("{d}", " {d} ", " {d}"), ("auto", "lexical")):
            join = join.format(d=dash)
            params = _auto_params()
            params.segmentation = mode
            chunks = [f"{dash} «Иди»,{join}сказал он.", "Nobody moved.", "The door opened."]
            for role in ("N", "S"):
                rows = _rows(("N", dash), ("S", "Иди"), (role, f",{join}сказал он."))
                for more in ([], [_rows(("N", "Nobody moved."))]):
                    self._check_saves(chunks, [rows, *more], params, "quote_presegmented", role == "N")

    def test_earlier_doubled_dash_rows_resume_beside_a_title_the_reply_decides(self):
        title = 'She read “The Blue Lantern” aloud.'
        source = f"——“Wait here”——said Tom。\n\n{title}"
        old = _rows(("N", "——"), ("S", "Wait here"), ("N", f"——said Tom。\n\n{title}"))
        params = _auto_params()
        self.assertEqual([None], tp.get_step1_quote_resolutions([source], params))
        labels = []
        self.assertEqual(old, tp.segment_chunk_adaptively(
            _stub_client([old]), "stub", source, params, resolution_sink=labels))
        self.assertEqual(["clean"], labels)
        for label in ("clean", "quote_presegmented"):
            with self.subTest(label=label):
                self.assertTrue(_resumes(source, old, params, label))
        # Single and doubled dash behave identically beside a title (matching base `cf5f71643`,
        # where `auto_quote_defaults` frees the quote when the reply decides the title).
        single = f"—“Wait here”—said Tom。\n\n{title}"
        self.assertEqual(tp.get_step1_quote_resolutions([single], params),
                         tp.get_step1_quote_resolutions([source], params))
        self.assertEqual(
            [(r["type"], ch) for r in tp.get_segment_analysis(single, params)["regions"] for ch in r["text"] if ch.isalnum()],
            [(r["type"], ch) for r in tp.get_segment_analysis(source, params)["regions"] for ch in r["text"] if ch.isalnum()],
        )

    def check(self, source, truth, *wrong, certified=False, modes=("auto", "lexical", "llm")):
        for mode in modes:
            auto = mode == "auto"
            analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=auto)
            if mode != "llm":
                self.assertEqual("quote_presegmented" if certified else None,
                                 tp.quote_regions_decision(mode, source, analysis)[1], (mode, source))
            for expected, rows in ((True, truth), *((False, rows) for rows in wrong)):
                with self.subTest(mode=mode, source=source, rows=rows):
                    report = pq.validate_segment_quality(source, rows, analysis, auto_quote_roles=auto)
                    self.assertEqual(expected, report["passed"], report["findings"])
        for params in [_auto_params(), _llm_params()][:len(modes)]:
            with self.subTest(step=params.segmentation, source=source):
                attempts = []
                saved = tp.segment_chunk_adaptively(_stub_client([truth]), "stub", source, params, attempt_sink=attempts)
                self.assertLessEqual(len(attempts), 1)
                if params.segmentation == "auto":
                    # Step 1 can strip the quotation marks at the edge of a row.
                    self.assertEqual(self.get_words(truth), self.get_words(saved))
                self.assertTrue(_resumes(source, saved, params, "clean"))
                self.assertTrue(_resumes(source, truth, params, "quote_presegmented"))
                for rows in wrong:
                    self.assertFalse(_resumes(source, rows, params, "quote_presegmented"))

    def assert_certified(self, source, truth, wrong):
        """Step 1 certifies `truth` without a model call, and refuses `wrong`."""
        with self.subTest(source=source):
            self.assertEqual((truth, "quote_presegmented"), tp.quote_regions_decision(
                "auto", source, tp.get_segment_analysis(source, _auto_params())))
            self.assertTrue(_passes_step_one(source, truth))
            self.assertFalse(_passes_step_one(source, wrong))

    def test_a_credit_with_a_lower_case_place_in_the_work_is_left_to_the_reply(self):
        for credit in ("— William Shakespeare, “Hamlet,” act III, scene i.", "— Homer, “The Odyssey,” book IX, line 20.",
                       "— Dante, “Inferno,” canto III.", "— Leo Tolstoy, “War and Peace,” chapter four.",
                       "— Leo Tolstoy, “War and Peace” (epilogue).", "— Leo Tolstoy, “War and Peace,” ed. Aylmer Maude.",
                       "— Tolstoy, “War and Peace,” translated from the Russian by Aylmer Maude.",
                       "— Leo Tolstoy, “War and Peace,” tr. Aylmer Maude.",
                       "— Abraham Lincoln, “Gettysburg Address,” 19 November 1863.", "— Goethe, „Faust“, erster Teil.",
                       "— Л. Н. Толстой, «Война и мир», том первый.", "— Толстой, «Война и мир», часть первая.",
                       "— Dante, «Inferno», canto primo.", "— Manzoni, «I promessi sposi», parte prima.",
                       "— Hugo, «Les Misérables», tome premier.", "— Prus, „Lalka”, tom I.",
                       "— Prus, „Lalka”, część pierwsza.", "— Cervantes, «Don Quijote», capítulo I.",
                       "— Cervantes, «Don Quijote», capítulo primero.",
                       "— Machado de Assis, “Dom Casmurro”, parte primeira.",
                       "— Mark Twain, “The Awful German Language” in A Tramp Abroad.",
                       "— Mark Twain, “The Awful German Language” from “A Tramp Abroad.”",
                       "— Opening line of “Emma” by Jane Austen.", "— The first line of “Emma,” Jane Austen.",
                       "— The first chapter of “War and Peace” by Leo Tolstoy.",
                       "— Epigraph to “Emma,” Jane Austen.", "— From Jane Austen’s novel “Emma.”",
                       "— Extrait du roman « Germinal » d’Émile Zola.",
                       "— Dal romanzo «I promessi sposi» di Alessandro Manzoni.",
                       "— Tratto da «Il piacere» di Gabriele d’Annunzio.",
                       "— Fragmento de «Cien años de soledad» por Gabriel José de la Concordia García Márquez.",
                       "— Trecho de “Dom Casmurro” (anônimo).",
                       "— Fragmento de «Cien años de soledad» (anónima).",
                       "— Tratto da «I promessi sposi» (anonima).",
                       "— Из «Слова о полку Игореве» (анонимный)."):
            with self.subTest(credit=credit):
                source = f"Nobody spoke.\n{credit}\nIt was cold."
                truth = _rows(("N", "Nobody spoke."), ("N", credit), ("N", "It was cold."))
                self.assertEqual((None, None), tp.quote_regions_decision(
                    "auto", source, tp.get_segment_analysis(source, _auto_params())))
                self.assertTrue(_passes_step_one(source, truth))
                self.assertTrue(_resumes(source, truth, _auto_params(), "clean"))
        for speech in ("I like the first line of “Emma” by Jane Austen.", "Paul’s play “Hamlet” is good.",
                       "Aunt Mary, “The Gate” is closed.", "Mary, “The Gate,” come and read the last line."):
            with self.subTest(speech=speech):
                self.assertEqual(_rows(("S", speech)), pq.analyze_outer_quote_regions(f"— {speech}")["regions"])
        for speech in ("“The Gate,” act fast.", "“The Gate,” book a room.", "“The Gate,” line up now."):
            with self.subTest(not_credit=speech):
                line = f"— {speech}"
                nested = [(line.index("“"), line.index("”") + 1)]
                self.assertFalse(pq._is_credit_line(line, 1, len(line), nested))
        source = "Nobody spoke.\n— “Emma,” 1815.\nIt was cold."
        start = source.index("—") + 1
        end = source.index("\n", start)
        self.assertTrue(pq._is_credit_line(source, start, end, [(source.index("“"), source.index("”") + 1)]))

    @given(st.sampled_from(("Jane Austen", "Mary Ann Evans", "Л. Н. Толстой", "Miguel de Cervantes",
                            "Gabriele d’Annunzio")),
           st.sampled_from(("“Emma,”", "“Emma”,", "«Emma»,", "„Emma“,")),
           st.lists(st.sampled_from(("act", "iii", "zweiter", "Teil", "in", "the", "epilogue", "глава", "1869", "§4")),
                    min_size=1, max_size=5).map(" ".join))
    @example("Jane Austen", "“Emma,”", "act iii")
    def test_a_full_name_and_a_title_never_become_speech_without_a_reply(self, author, title, place):
        source = f"Nobody spoke.\n— {author}, {title} {place}.\nIt was cold."
        truth = _rows(*(("N", line) for line in source.split("\n")))
        self.assertIsNone(tp.quote_regions_decision("auto", source, tp.get_segment_analysis(source, _auto_params()))[0])
        self.assertTrue(_passes_step_one(source, truth))
        self.assertTrue(_resumes(source, truth, _auto_params(), "clean"))

    @given(st.sampled_from(("'97년에 태어났어.", "rock 'n' roll 좋아해?", "어제 '기생충'을 봤어.", "어제 ‘기생충’을 봤어.",
                            "'97,'98 좋아해?",
                            "그건 ‘사랑’이야.", "'90年代の歌だよ。", "他是 '97年出生的。",
                            "你看过‘英雄’吗？", "'Tis late.")), st.integers(0, 3))
    @example("'97년에 태어났어.", 1)
    @example("어제 '기생충'을 봤어.", 1)
    def test_an_elision_or_a_title_in_single_marks_keeps_dash_dialogue_spoken(self, line, at):
        turns = ["안녕, 잘 지냈어?", "元気かい？", "那我们走吧。"]
        turns.insert(at, line)
        source = "\n".join(f"— {turn}" for turn in turns)
        truth = _rows(*(("S", turn) for turn in turns))
        self.assertEqual((truth, "quote_presegmented"), tp.quote_regions_decision(
            "auto", source, tp.get_segment_analysis(source, _auto_params())))
        self.assertTrue(_resumes(source, truth, _auto_params(), "quote_presegmented"))
        self.assertTrue(_resumes(source, truth, _auto_params(), "clean"))

    def test_a_korean_particle_or_label_frames_a_foreign_quote(self):
        for source, lead in (("— e-mail 제목이 “Hello.”", "— e-mail 제목이"), ("— app store 이름을 “Hello.”", "— app store 이름을"),
                             ("— van Gogh 편지에서 “Hello.”", "— van Gogh 편지에서")):
            with self.subTest(source=source):
                self.assertTrue(_passes_step_one(source, _rows(("N", lead), ("S", "Hello."))))
                self.assertFalse(_passes_step_one(source, _rows(("S", source[2:]))))
        for source in ("— e-mail 제목가 “Hello.”", "— app store 이름를 “Hello.”", "— e-mail 리뷰이 “Hello.”"):
            with self.subTest(invalid_batchim=source):
                self.assertTrue(_passes_step_one(source, _rows(("S", source[2:]))))
        source = "— 제목 e-mail: “안녕.”"
        self.assertTrue(_passes_step_one(source, _rows(("N", "— 제목 e-mail:"), ("S", "안녕."))))
        self.assertFalse(_passes_step_one(source, _rows(("S", source[2:]))))
        source = "— 그는 ‘가자’ 했다."  # The scan adopts this speech, although no listed word of saying follows it.
        self.assertTrue(_passes_step_one(source, _rows(("N", "— 그는"), ("S", "가자"), ("N", "했다."))))
        self.assertFalse(_passes_step_one(source, _rows(("S", source[2:]))))
        self.assert_certified("밤이 왔다.\n— 제목 e-mail: “Hello.”\n아무도 없었다.",
                              _rows(("N", "밤이 왔다.\n— 제목 e-mail:"), ("S", "Hello."), ("N", "아무도 없었다.")),
                              _rows(("N", "밤이 왔다."), ("S", "제목 e-mail: “Hello.”"), ("N", "아무도 없었다.")))
        self.assert_certified("밤이 왔다.\n— 제목 e-mail note: “Hello.”\n아무도 없었다.",
                              _rows(("N", "밤이 왔다.\n— 제목 e-mail note:"), ("S", "Hello."), ("N", "아무도 없었다.")),
                              _rows(("N", "밤이 왔다."), ("S", "제목 e-mail note: “Hello.”"), ("N", "아무도 없었다.")))

    def test_a_credit_with_any_other_tail_is_left_to_the_reply(self):
        for credit in ("— Shakespeare, “Hamlet,” III. i.", "— From “The Raven,” a poem by Edgar Allan Poe.",
                       "— From “Leaves of Grass,” first published in 1855.",
                       "— Yeats, “The Second Coming,” written in 1919.",
                       "— Homer, “The Odyssey,” in the translation of Alexander Pope.",
                       "— Hamlet, in “Hamlet,” Act III.",
                       "— Homer, “The Iliad,” the end of book I in prose.",
                       "— Shakespeare, “Hamlet,” act I scene i.",
                       "— Preface to the second edition of “Lyrical Ballads,” William Wordsworth.",
                       "— Chapter 3 of “War and Peace” by Leo Tolstoy.", "— Old song, “Greensleeves,” Verse Two.",
                       "— from the last chapter of “Emma.”", "— Jane Austen, author of “Emma.”",
                       "— the poem “Ozymandias,” by Percy Bysshe Shelley.",
                       "— Пушкин, «Евгений Онегин», гл. I.", "— Из поэмы А. С. Пушкина «Медный всадник».",
                       "— Cervantes, «Don Quijote», cap. I.", "— Aus „Faust“, einer Tragödie von Goethe.",
                       "— The opening of “Emma,” 1815.", "— From a letter in “The Times,” 1905.",
                       "— The first chapter of “Genesis,” 1:3.",
                       "— The first chapter of “Beowulf” (anonymous).",
                       "— From a letter in “Beowulf” (anonymous).",
                       "— The opening of “Emma” 1815.", "— The first chapter of “Genesis” 1:3.",
                       "— Das erste Kapitel von „Faust“, 1808.", "— Первая глава «Войны и мира», 1869.",
                       "— Primer capítulo de «Don Quijote», 1605.",
                       "— Primo capitolo di «I promessi sposi», 1840.",
                       "— Primeiro capítulo de “Dom Casmurro”, 1899.",
                       "— Pierwszy rozdział „Lalki”, 1890.", "— Premier chapitre de «Germinal», 1885.",
                       "— Vorwort zu „Faust“, Goethe.", "— Goethe, „Faust“, am Anfang.",
                       "— Heine, „Die Lorelei“, was jeder kennt.",
                       "— Prefácio do “Dom Casmurro”, primeira edição.", "— Pessoa, “Mensagem”, poema do mar.",
                       "— Motto do „Lalki”, Bolesław Prus.", "— Początek powieści „Lalka”, Prus.",
                       "— Prólogo a «Don Quijote», Cervantes.", "— Prefazione a «Pinocchio», Collodi.",
                       "— Manzoni, «I promessi sposi», come nella prima edizione.",
                       "— Эпиграф к «Капитанской дочке», глава первая.", "— Начало повести «Нос», Гоголь.",
                       "— Voorwoord bij “Max Havelaar”, Eduard Dekker.",
                       "— Chap. IV of “Emma,” by Jane Austen.", "— Prof. Huxley, “Evolution and Ethics,” 1893.",
                       "— Don Quixote in “Don Quixote,” chapter the first.",
                       "— From “The Raven,” as it was first printed."):
            with self.subTest(credit=credit):
                source = f"Nobody spoke.\n{credit}\nIt was cold."
                truth = _rows(("N", "Nobody spoke."), ("N", credit), ("N", "It was cold."))
                self.assertIsNone(tp.quote_regions_decision(
                    "auto", source, tp.get_segment_analysis(source, _auto_params()))[0])
                self.assertTrue(_passes_step_one(source, truth))
                self.assertTrue(_resumes(source, truth, _auto_params(), "clean"))
        for speech in ("Paul, “The Gate,” is it yours?", "Mary, “The Gate,” come and see.", "Paul, “The Gate,” I think.",
                       "He said, “Go,” and left.", "de Gaulle said “Go.”", "Dear Paul said “Go.”",
                       "Come, “The Gate,” now.", "Don’t say, “Go,” Paul.", "Yelled “Go,” and left.", "Say “Go,” Paul.",
                       "Il a lu « Le Petit Prince » de Saint-Exupéry.", "Czytałem „Lalkę”, Jan.",
                       "Leggo il primo capitolo di «I promessi sposi» di Manzoni."):
            with self.subTest(speech=speech):
                self.assertEqual(_rows(("S", speech)), pq.analyze_outer_quote_regions(f"— {speech}")["regions"])

    def test_what_stands_below_a_credit_does_not_make_it_speech(self):
        for below in ("1. The arrival", "* * *", "1845 was a hard year.", "(The curtain rises.)", "[Exit Ann.]",
                      "’Twas the night before Christmas."):
            for credit in ("— Shakespeare, “Hamlet,” III. i.", "— From “The Raven,” a poem by Edgar Allan Poe."):
                with self.subTest(below=below, credit=credit):
                    source = f"{credit}\n{below}"
                    truth = _rows(("N", credit), ("N", below))
                    self.assertIsNone(tp.quote_regions_decision(
                        "auto", source, tp.get_segment_analysis(source, _auto_params()))[0])
                    self.assertTrue(_passes_step_one(source, truth))
                    self.assertTrue(_resumes(source, truth, _auto_params(), "clean"))
        self.assertFalse(_passes_step_one("— I read “The Times” and\nthen went home.",
                                          _rows(("N", "— I read “The Times” and\nthen went home."))))

    @given(st.sampled_from((
        "Vorwort zu", "Schluss von", "Aus dem Vorwort zu", "Prefácio do", "Começo do romance", "Wstęp do", "Koniec",
        "Prólogo a", "Portada de", "Prefazione a", "Inizio del romanzo", "Предисловие к", "Конец", "Voorwoord bij",
        "Chap. II of", "Hfdst. II van", "Préface à", "Début du roman")),
        st.sampled_from(("“{}”", "„{}“", "«{}»")),
        st.sampled_from(("Prus", "Goethe", "1890", "Л. Н. Толстой", "primeira edição")),
        st.sampled_from(("It was cold.", "1. The arrival", "* * *")))
    @example("Vorwort zu", "„{}“", "Goethe", "It was cold.")
    @example("Prefácio do", "“{}”", "primeira edição", "1. The arrival")
    def test_a_named_part_of_a_work_never_becomes_speech_without_a_reply(self, part, marks, tail, below):
        source = f"Nobody spoke.\n— {part} {marks.format('Emma')}, {tail}.\n{below}"
        truth = _rows(*(("N", line) for line in source.split("\n")))
        self.assertIsNone(tp.quote_regions_decision("auto", source, tp.get_segment_analysis(source, _auto_params()))[0])
        self.assertTrue(_passes_step_one(source, truth))
        self.assertTrue(_resumes(source, truth, _auto_params(), "clean"))

    @given(st.sampled_from(("Homer", "Old song", "Л. Н. Толстой", "Mark Twain (Samuel Clemens)")),
           st.lists(st.sampled_from(("III", "i", "first", "published", "in", "1855", "гл", "cap", "the", "lines", "by")),
                    min_size=1, max_size=5).map(" ".join))
    @example("Shakespeare", "III. i")
    @example("Old song", "Verse Two")
    def test_a_name_and_a_title_without_a_clause_never_become_speech_without_a_reply(self, author, tail):
        source = f"Nobody spoke.\n— {author}, “Emma,” {tail}.\nIt was cold."
        truth = _rows(*(("N", line) for line in source.split("\n")))
        self.assertIsNone(tp.quote_regions_decision("auto", source, tp.get_segment_analysis(source, _auto_params()))[0])
        self.assertTrue(_passes_step_one(source, truth))
        self.assertTrue(_resumes(source, truth, _auto_params(), "clean"))

    @given(st.lists(st.sampled_from((
        "엄마가 '빨리 와'라고 했어.", "'미안해'라고 전해 줘.", "답: '모른다'가 맞아.", "rock 'n' roll 좋아해.", "'Let it be' 틀어 줘.",
        "妈妈说‘快来’。", "你说'好'就行。", "母が'早く来て'と言った。", "비가 온다.", "그럼 가자.")), min_size=2, max_size=4),
        st.booleans())
    @example(["rock 'n' roll 좋아해.", "엄마가 '빨리 와'라고 했어."], True)
    @example(["妈妈说‘快来’。", "그럼 가자."], True)
    @example(["비가 온다.", "'미안해'라고 전해 줘."], False)
    def test_words_quoted_in_single_marks_never_turn_dash_dialogue_into_narration(self, turns, asks):
        turns = ["안녕, 잘 지냈어?", *turns] if asks else turns
        source = "\n".join(f"— {turn}" for turn in turns)
        truth = _rows(*(("S", turn) for turn in turns))
        rows = tp.quote_regions_decision("auto", source, tp.get_segment_analysis(source, _auto_params()))[0]
        self.assertIn(rows, (truth, None))
        self.assertTrue(_passes_step_one(source, truth))
        for label in ("quote_presegmented", "clean"):
            self.assertTrue(_resumes(source, truth, _auto_params(), label))

    def test_a_question_without_marks_shows_that_dashes_open_speech(self):
        lines = ["안녕, 잘 지냈어?", "엄마가 '빨리 와'라고 했어.", "그럼 가자."]
        source = "\n".join(f"— {line}" for line in lines)
        self.assert_certified(source, _rows(*(("S", line) for line in lines)), _rows(("N", source)))
        lines = ["안녕, 잘 지냈어?", "'미안해'라고 전해 줘.", "그럼 가자."]
        source = "\n".join(f"— {line}" for line in lines)
        self.assert_certified(source, _rows(*(("S", line) for line in lines)), _rows(("N", source)))

    def test_latin_words_before_a_word_of_saying_or_a_label_keep_the_pause_dash(self):
        for lead, quote in (("——de Gaulle 说", "走吧。"), ("——Tom and Jerry 说:", "走吧。"),
                            ("— e-mail 제목:", "Hello."), ("——tom：", "走吧。")):
            source = f"{lead} “{quote}”"
            self.assert_certified(source, _rows(("N", lead), ("S", quote)), _rows(("S", source.lstrip("— "))))
        self.assertTrue(_passes_step_one("— eBay seller 김씨가 “가자.”", _rows(("N", "— eBay seller 김씨가"), ("S", "가자."))))

    @given(st.sampled_from(("제목 e-mail note", "표지 back cover", "标题 help desk", "表紙 app store",
                            "안내 Wi-Fi password", "e-mail 제목")),
           st.sampled_from((":", "：")), st.sampled_from(("Hello.", "Привет.", "안녕.")))
    @example("제목 e-mail note", ":", "Hello.")
    @example("e-mail 제목", ":", "Hello.")
    @example("안내 Wi-Fi password", ":", "Hello.")
    def test_standalone_cjk_label_can_end_in_a_borrowed_phrase(self, label, colon, quotation):
        source = f"— {label}{colon} “{quotation}”"
        truth = _rows(("N", f"— {label}{colon}"), ("S", quotation))
        inverted = _rows(("S", source[2:]))
        self.assert_certified(source, truth, inverted)
        for resolution in ("clean", "quote_presegmented"):
            self.assertTrue(_resumes(source, truth, _auto_params(), resolution))
            self.assertFalse(_resumes(source, inverted, _auto_params(), resolution))

    @given(st.sampled_from((("‘", "’"), ("'", "'"))),
           st.sampled_from((("Please wait", "라고 그녀가 말했다."), ("잠깐", "이라며 손을 흔들었다."),
                            ("走吧", "他低声说。"), ("行こう", "と言った。"))))
    @example(("‘", "’"), ("Please wait", "라고 그녀가 말했다."))
    def test_single_quote_before_a_glued_cjk_tag_keeps_saved_speech(self, marks, speech):
        quoted, tag = speech
        before, after = "밤이 왔다.", "아무도 움직이지 않았다."
        line = f"{marks[0]}{quoted}{marks[1]}{tag}"
        source = f"{before}\n— {line}\n{after}"
        saved = _rows(("N", before), ("S", line), ("N", after))
        split = _rows(("N", f"{before}\n—"), ("S", quoted), ("N", f"{tag}\n{after}"))
        narrated = _rows(("N", source))
        analysis = tp.get_segment_analysis(source, _auto_params())
        self.assertEqual((None, None), tp.quote_regions_decision("auto", source, analysis))
        self.assertTrue(any(entry[2] for entry in analysis["reply_ranges"]))
        self.assertTrue(_passes_step_one(source, split))
        self.assertFalse(_passes_step_one(source, narrated))
        for resolution in ("clean", "quote_presegmented"):
            self.assertTrue(_resumes(source, saved, _auto_params(), resolution))
            self.assertFalse(_resumes(source, narrated, _auto_params(), resolution))

    def test_an_apostrophe_does_not_turn_cjk_dash_dialogue_into_narration(self):
        for source, truth in (
                ("— 안녕, 잘 지냈어?\n— Tom's Diner에서 만나자.\n— 그럼 가자.",
                 _rows(("S", "안녕, 잘 지냈어?"), ("S", "Tom's Diner에서 만나자."), ("S", "그럼 가자."))),
                ("그들은 McDonald's 앞에서 만났다.\n— 안녕, 잘 지냈어?\n그는 웃었다.",
                 _rows(("N", "그들은 McDonald's 앞에서 만났다."), ("S", "안녕, 잘 지냈어?"), ("N", "그는 웃었다."))),
                ("O'Brien打开了门。\n—你好吗？\n他笑了。",
                 _rows(("N", "O'Brien打开了门。"), ("S", "你好吗？"), ("N", "他笑了。")))):
            self.assert_certified(source, truth, _rows(("N", source)))

    def test_a_quotation_in_the_script_of_the_chunk_decides_the_dash(self):
        for line in ("It is written 東京 “とうきょう.”", "You write it 東京 (“とうきょう”).", "My name is 山田 “山” 太郎."):
            source = f"Ann sat down.\n— {line}"
            self.assert_certified(source, _rows(("N", "Ann sat down."), ("S", line)), _rows(("N", source)))
        self.assert_certified("밤이 왔다.\n— 제목 e-mail: “안녕.”\n아무도 없었다.",
                              _rows(("N", "밤이 왔다.\n— 제목 e-mail:"), ("S", "안녕."), ("N", "아무도 없었다.")),
                              _rows(("N", "밤이 왔다."), ("S", "제목 e-mail: “안녕.”"), ("N", "아무도 없었다.")))

    def test_a_dash_before_cjk_text_is_a_pause_and_the_marks_decide(self):
        for source, truth, wrong in (
                ("天黑了。\n——他说：“走吧。”\n没有人回答。",
                 _rows(("N", "天黑了。\n——他说："), ("S", "走吧。"), ("N", "没有人回答。")),
                 _rows(("N", "天黑了。"), ("S", "他说：走吧。"), ("N", "没有人回答。"))),
                ("天黑了。\n\n——他说：“走吧。”\n\n没有人回答。",
                 _rows(("N", "天黑了。\n\n——他说："), ("S", "走吧。"), ("N", "没有人回答。")),
                 _rows(("N", "天黑了。"), ("S", "他说：走吧。"), ("N", "没有人回答。"))),
                ("—だが、彼は「行く」と言った。",
                 _rows(("N", "—だが、彼は"), ("S", "行く"), ("N", "と言った。")),
                 _rows(("S", "だが、彼は「行く」と言った。"))),
                ("——“走吧。”他说。", _rows(("N", "——"), ("S", "走吧。"), ("N", "他说。")),
                 _rows(("N", "——走吧。"), ("S", "他说。"))),
                ("— 그는 “가자”라고 말했다.", _rows(("N", "— 그는"), ("S", "가자"), ("N", "라고 말했다.")),
                 _rows(("S", "그는 “가자”라고 말했다.")))):
            self.check(source, truth, wrong, certified=True)

    def test_foreign_words_inside_the_quotation_do_not_make_a_cjk_line_a_dash_turn(self):
        for source, truth, wrong in (
                ("他站起来。\n——她说：“Yes。”\n没有人回答。",
                 _rows(("N", "他站起来。\n——她说："), ("S", "Yes。"), ("N", "没有人回答。")),
                 _rows(("N", "他站起来。"), ("S", "她说：“Yes。”"), ("N", "没有人回答。"))),
                ("天黑了。\n——“I love you，”他说。\n没有人回答。",
                 _rows(("N", "天黑了。\n——"), ("S", "I love you，"), ("N", "他说。\n没有人回答。")),
                 _rows(("N", "天黑了。"), ("S", "“I love you，”他说。"), ("N", "没有人回答。"))),
                ("——“1945年8月15日，”他说。", _rows(("N", "——"), ("S", "1945年8月15日，"), ("N", "他说。")),
                 _rows(("S", "1945年8月15日，他说。"))),
                ("—彼は「Hello, everyone」と言った。",
                 _rows(("N", "—彼は"), ("S", "Hello, everyone"), ("N", "と言った。")),
                 _rows(("S", "彼は「Hello, everyone」と言った。"))),
                ("— 그는 “Good morning, everyone”라고 말했다.",
                 _rows(("N", "— 그는"), ("S", "Good morning, everyone"), ("N", "라고 말했다.")),
                 _rows(("S", "그는 “Good morning, everyone”라고 말했다."))),
                ("——『OK。』", _rows(("N", "——"), ("S", "OK。")), _rows(("S", "—『OK。』"))),
                ("他站起来。\n——“OK。”\n没有人回答。",
                 _rows(("N", "他站起来。\n——"), ("S", "OK。"), ("N", "没有人回答。")),
                 _rows(("N", "他站起来。"), ("S", "“OK。”"), ("N", "没有人回答。")))):
            self.check(source, truth, wrong, certified=True)
        # A European turn that quotes a Chinese word stays dash dialogue, also in a Chinese chunk.
        for above in ("", "天黑了。没有人回答。他站起来，走到门口。\n"):
            source = f"{above}— Me gritó «走吧» — dijo Ana."
            self.assertEqual(_turn("Me gritó «走吧»", "dijo Ana."), pq.analyze_outer_quote_regions(source)["regions"][-2:])

    @given(st.lists(st.sampled_from(("天黑了。", "——他说：“走吧。”", "——她说：“Yes。”", "——“3:20，”他说。", "——“谁？”他问。", "—だが、彼は「行く」と言った。",
                                     "——「待て」", "「うん」と私は答えた。", "— 그는 “가자”라고 말했다.")),
                    min_size=1, max_size=4), st.sampled_from(("\n", "\n\n")))
    @example(["天黑了。", "——他说：“走吧。”"], "\n")
    def test_a_line_dash_never_changes_the_roles_of_cjk_quotations(self, lines, separator):
        def get_speech(source):
            return [row["text"] for row in pq.analyze_outer_quote_regions(source)["regions"] if row["type"] == "SPOKEN"]

        self.assertEqual(get_speech(separator.join(line.lstrip("—– ") for line in lines)), get_speech(separator.join(lines)))

    def test_a_possessive_never_certifies_the_tag_as_speech(self):
        # Known English elisions certify cleanly without model calls.
        for speech, separator in (("I like ‘im", " — "), ("Come ‘round", " — "), ("I went ‘cause I had to", " — "),
                                  ("Back in ‘98", " — "), ("Get ‘im “now”", " — "), ("Get ‘em (all)", " — "),
                                  ("‘Tis late", " — "), ("Get ‘em,", " "), ("Go ‘bout it", " — "),
                                  ("Wait ‘til dark", " — ")):
            for tag in ("said the boys’ father.", "said the boys’."):
                source = f"— {speech}{separator}{tag}"
                truth = _turn(speech, tag)
                wrong_all = _rows(("N", source))
                wrong_inv = _rows(("N", f"— {speech}"), ("S", tag))
                for mode in ("auto", "lexical", "llm"):
                    auto = mode == "auto"
                    analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=auto)
                    if mode != "llm":
                        self.assertEqual("quote_presegmented",
                                         tp.quote_regions_decision(mode, source, analysis)[1], (mode, source))
                    self.assertEqual(truth, analysis["regions"], (mode, source))
                    with self.subTest(mode=mode, source=source):
                        self.assertTrue(pq.validate_segment_quality(
                            source, truth, analysis, auto_quote_roles=auto)["passed"])
                        self.assertFalse(pq.validate_segment_quality(
                            source, wrong_all, analysis, auto_quote_roles=auto)["passed"])
                        self.assertFalse(pq.validate_segment_quality(
                            source, wrong_inv, analysis, auto_quote_roles=auto)["passed"])
                self.assertTrue(_resumes(source, truth, _auto_params(), "quote_presegmented"))
                self.assertTrue(_resumes(source, truth, _llm_params(), "clean"))
                self.assertFalse(_resumes(source, wrong_inv, _auto_params(), "quote_presegmented"))
        # Unlisted or capitalized elisions fall back to `singles=False` and defer the tail.
        for speech, tag in (("I went ‘way back", "said the boys’ father."),
                            ("Tell ‘Em now", "said the boys’."),
                            ("I lean ‘gainst the wall", "said the boys’.")):
            source = f"— {speech} — {tag}"
            self.check(source, _turn(speech, tag), _rows(("N", source)),
                       _rows(("N", f"— {speech}"), ("S", tag)), certified=False)
        # The opening that both readings share ends at the first comma.
        source = "— Well, ‘Go — home’ he said."
        self.check(source, _turn("Well,", "‘Go — home’ he said."), _rows(("N", source)))
        # A closing mark that no letter precedes stays a closing mark.
        source = "— He wrote ‘(No — not today)’ on it — said Ann."
        self.assertEqual((_turn("He wrote ‘(No — not today)’ on it", "said Ann."), "quote_presegmented"),
                         tp.quote_regions_decision("auto", source, pq.analyze_outer_quote_regions(source)))
        # The other lines keep their reading.
        source = "— Hola — dijo Ana.\n— I like ‘im — said the boys’ father."
        truth = [*_turn("Hola", "dijo Ana."), *_turn("I like ‘im", "said the boys’ father.")]
        wrong = [*_turn("Hola", "dijo Ana."), *_rows(("N", "— I like ‘im — said the boys’ father."))]
        for mode in ("auto", "lexical", "llm"):
            auto = mode == "auto"
            analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=auto)
            if mode != "llm":
                self.assertEqual("quote_presegmented", tp.quote_regions_decision(mode, source, analysis)[1])
            self.assertTrue(pq.validate_segment_quality(source, truth, analysis, auto_quote_roles=auto)["passed"])
            self.assertFalse(pq.validate_segment_quality(source, wrong, analysis, auto_quote_roles=auto)["passed"])
        self.assertTrue(_resumes(source, truth, _auto_params(), "quote_presegmented"))
        self.assertTrue(_resumes(source, truth, _llm_params(), "clean"))
        source = "“Wait.”\n— He said “No” — said Ann.\n— Tell ‘Em now — said the boys’ father."
        self.check(source, [*_rows(("S", "Wait.")), *_turn("He said “No”", "said Ann."),
                            *_turn("Tell ‘Em now", "said the boys’ father.")])

    def test_speech_shaped_like_a_credit_is_left_to_the_reply_in_auto(self):
        for line, reply, tag in (
                ("— Y él contestó, «No».", "¿Y tú?", "dijo Ana."),
                ("— Il a répondu, «\xa0Non\xa0».", "Et toi\u202f?", "demanda Luc."),
                ("— Он сказал, «Нет».", "А ты?", "спросил Иван."),
                ("— I love Tolstoy, “Anna Karenina.”", "Me too", "said Bob.")):
            turn = _turn(reply, tag)
            source = f"{line}\n— {reply} — {tag}"
            self.check(source, [*_rows(("S", line[2:])), *turn])
            self.check(source, [*_rows(("N", line)), *turn])
            # The turn below the line keeps its roles.
            self.check(source, [*_rows(("S", line[2:])), *turn], [*_rows(("S", line[2:]), ("N", reply), ("S", tag))])

    def test_a_padded_title_before_the_tag_does_not_turn_the_speech_into_narration(self):
        for pad in (" ", "\xa0"):
            title = f"«{pad}Germinal{pad}»"
            turn = _turn(f"Il a lu {title},", "dit Paul.")
            wrong = _rows(("N", "— Il a lu"), ("S", "Germinal"), ("N", ", dit Paul."))
            tag_spoken = _rows(("S", f"Il a lu {title}, dit Paul."))
            for below, rows in (("", []), ("\n— Vraiment ? demanda Anne.", _turn("Vraiment ?", "demanda Anne."))):
                source = f"— Il a lu {title}, dit Paul.{below}"
                for mode in ("auto", "lexical", "llm"):
                    auto = mode == "auto"
                    analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=auto)
                    with self.subTest(source=source, mode=mode):
                        self.assertEqual(None, tp.quote_regions_decision(mode, source, analysis)[1])
                        for expected, reply in (
                                (True, turn + rows), (False, wrong + rows), (False, tag_spoken + rows)):
                            report = pq.validate_segment_quality(source, reply, analysis, auto_quote_roles=auto)
                            self.assertEqual(expected, report["passed"], report["findings"])
                for params in (_auto_params(), _llm_params()):
                    self.assertTrue(_resumes(source, turn + rows, params, "clean"))
            # Without a tag the line can be a credit, which stays narration.
            source = f"Tout finit bien.\n— Extrait de {title}, Émile Zola."
            analysis = pq.analyze_outer_quote_regions(source)
            report = pq.validate_segment_quality(
                source, _rows(*(("N", line) for line in source.split("\n"))), analysis, auto_quote_roles=True)
            self.assertTrue(report["passed"], report["findings"])

    def test_a_named_work_with_an_imprint_is_a_credit(self):
        for credit in ("— Leo Tolstoy, “Anna Karenina,” Part One.", "— William Shakespeare, “Henry V.” Act IV.",
                       "— Leo Tolstoy, “Anna Karenina,” trans. Constance Garnett."):
            source = f"All happy families are alike.\n{credit}\n\nIt was raining."
            with self.subTest(source=source):
                self.assertEqual([None], tp.get_step1_quote_resolutions([source], _auto_params()))
                self.assertTrue(_passes_step_one(source, _rows(("N", source))))

    def test_a_title_elsewhere_does_not_fix_the_role_of_a_deferred_range(self):
        for source, truth, wrong in (
                ("Он читал «Войну и мир» вслух. «Я приду, — сказал он, — но ненадолго». Он ушёл.",
                 _rows(("N", "Он читал «Войну и мир» вслух."), ("S", "Я приду,"), ("N", "сказал он,"),
                       ("S", "но ненадолго."), ("N", "Он ушёл.")),
                 [_rows(("N", "Он читал «Войну и мир» вслух."), ("N", "Я приду,"), ("S", "сказал он,"),
                        ("N", "но ненадолго."), ("N", "Он ушёл.")),
                  _rows(("N", "Он читал «Войну и мир» вслух. «Я приду, — сказал он, — но ненадолго». Он ушёл."))]),
                ("Il lisait «Le Monde» en silence.\n\n«Tu viens? demanda Luc.\n— Oui, répondit Anne.» Il pleuvait.",
                 _rows(("N", "Il lisait «Le Monde» en silence."), ("S", "Tu viens?"), ("N", "demanda Luc."), ("S", "Oui,"),
                       ("N", "répondit Anne."), ("N", "Il pleuvait.")),
                 [_rows(("N", "Il lisait «Le Monde» en silence."), ("N", "Tu viens?"), ("S", "demanda Luc."),
                        ("N", "Oui, répondit Anne."), ("N", "Il pleuvait."))])):
            self.check(source, truth, *wrong, modes=("auto",))
        # The reply can keep the marks and the sign behind them.
        source = "Он читал «Мир» вслух.\n\n«Я приду, — сказал он, — но ненадолго». Он ушёл."
        self.check(source, _rows(("N", "Он читал «Мир» вслух."), ("S", "«Я приду,"), ("N", "— сказал он, —"),
                                 ("S", "но ненадолго»."), ("N", "Он ушёл.")), modes=("auto",))

    def test_a_quotation_that_opens_the_turn_stays_speech_below_narration(self):
        for source, truth, wrong in (
                ("She waited.\n— “Go,” he said, “I mean it.”",
                 _rows(("N", "She waited."), ("S", "Go,"), ("N", "he said,"), ("S", "I mean it.")),
                 [_rows(("N", "She waited.\n— “Go,” he said, “I mean it.”")),
                  _rows(("N", "She waited."), ("N", "Go,"), ("S", "he said,"), ("N", "I mean it."))]),
                ("She waited.\n—“Go away!” he cried, laughing.",
                 _rows(("N", "She waited."), ("S", "Go away!"), ("N", "he cried, laughing.")),
                 [_rows(("N", "She waited.\n—“Go away!” he cried, laughing."))]),
                ("“Wait.”\n— “Go,” he said, “now.”",
                 _rows(("S", "Wait."), ("S", "Go,"), ("N", "he said,"), ("S", "now.")),
                 [_rows(("S", "Wait."), ("N", "— “Go,” he said, “now.”"))]),
                ("“Wait.”\nHe turned.\n—“Go away!” she cried, laughing.",
                 _rows(("S", "Wait."), ("N", "He turned."), ("S", "Go away!"), ("N", "she cried, laughing.")),
                 [_rows(("S", "Wait."), ("N", "He turned.\n—“Go away!” she cried, laughing."))]),
                ("«Attends.»\n— «Va !» dit Paul, «viens !»",
                 _rows(("S", "Attends."), ("S", "Va !"), ("N", "dit Paul,"), ("S", "viens !")),
                 [_rows(("S", "Attends."), ("N", "— «Va !» dit Paul, «viens !»"))]),
                ("— “Go,” he said, “I mean it.”", _rows(("S", "Go,"), ("N", "he said,"), ("S", "I mean it.")),
                 [_rows(("N", "— “Go,” he said, “I mean it.”"))])):
            self.check(source, truth, *wrong)

    def test_a_lower_case_line_goes_on_with_the_narration_above_it(self):
        for source, truth in (
                ("Ann spoke at last\n— in a whisper: “Go,” she said.",
                 _rows(("N", "Ann spoke at last\n— in a whisper:"), ("S", "Go,"), ("N", "she said."))),
                ("He opened the letter and read it\n—twice, in fact—and then, “My God,” he said, “she is gone.”",
                 _rows(("N", "He opened the letter and read it\n—twice, in fact—and then,"), ("S", "My God,"),
                       ("N", "he said,"), ("S", "she is gone."))),
                ("He looked at the ship\n— the “Nautilus” — and said nothing.",
                 _rows(("N", "He looked at the ship\n— the “Nautilus” — and said nothing."))),
                ("He looked up at the sign\n— it read “Closed” — said nothing and left.",
                 _rows(("N", "He looked up at the sign\n— it read “Closed” — said nothing and left."))),
                ("“I will go,” said Ann, and looked at the ship\n— the “Nautilus” — said to be lost.",
                 _rows(("S", "I will go,"), ("N", "said Ann, and looked at the ship\n— the “Nautilus” — said to be lost."))),
                ("She took her hat,\r\n—her “Sunday” hat—and went.",
                 _rows(("N", "She took her hat,\r\n—her “Sunday” hat—and went."))),
                ("She took her hat\n—her mother’s hat—and turned. “Who is it?” Mary trembled.",
                 _rows(("N", "She took her hat\n—her mother’s hat—and turned."), ("S", "Who is it?"), ("N", "Mary trembled."))),
                ("She took her hat\n—her mother’s hat—and went. “Good-bye.” Nobody spoke.",
                 _rows(("N", "She took her hat\n—her mother’s hat—and went."), ("S", "Good-bye."), ("N", "Nobody spoke."))),
                ("She took her hat\n—her mother’s hat—and asked: “Who is it?” she trembled.",
                 _rows(("N", "She took her hat\n—her mother’s hat—and asked:"), ("S", "Who is it?"), ("N", "she trembled."))),
                ("“Wait.”\nHe said to her\n— softly: “No,” — and went.",
                 _rows(("S", "Wait."), ("N", "He said to her\n— softly:"), ("S", "No,"), ("N", "— and went.")))):
            self.check(source, truth)
        # `_merge_dash_speeches` keeps a standalone single-quoted turn narrow and widens mixed turns.
        self.assertEqual([(1, 10, "SPOKEN")],
                         pq._merge_dash_speeches("—‘Go home.’", [(1, 10, "SPOKEN")],
                                                 [(0, 10, pq.DashSpeech(1))]))
        self.assertEqual([(0, 21, pq.DashSpeech(2))],
                         pq._merge_dash_speeches("— You wrote ‘Go’ here.", [(12, 16, "SPOKEN")],
                                                 [(0, 21, pq.DashSpeech(2))]))
        # A finished sentence, a colon, a blank line, a dash line or a heading above it does not go on.
        for above in ("Ana entró.\n", "Ana dijo:\n", "Ana entró\n\n", "— Hola — dijo Luis\n"):
            source = f"{above}— vi «El Quijote» allí — dijo Ana."
            with self.subTest(source=source):
                self.assertEqual(_turn("vi «El Quijote» allí", "dijo Ana."),
                                 pq.analyze_outer_quote_regions(source)["regions"][-2:])
        source = "Capítulo uno\n— Vi «El Quijote» allí — dijo Ana."
        self.assertEqual([*_rows(("N", "Capítulo uno")), *_turn("Vi «El Quijote» allí", "dijo Ana.")],
                         pq.analyze_outer_quote_regions(source)["regions"])

    def test_narration_above_a_deferred_line_cannot_become_speech(self):
        source = "“Wait,” said Ann.\nShe sat down. Nobody spoke.\n— a copy of “The Times”\n— a lamp"
        wrong = _rows(("S", "Wait,"), ("N", "said Ann."), ("S", "She sat down. Nobody spoke."),
                      ("N", "— a copy of “The Times”\n— a lamp"))
        truth = _rows(("S", "Wait,"), ("N", "said Ann.\nShe sat down. Nobody spoke.\n— a copy of “The Times”\n— a lamp"))
        self.check(source, truth, wrong)

    def test_a_range_inside_another_range_does_not_split_it(self):
        inner = "«Я приду, — сказал он, — но ненадолго»."
        source = f"— Y él contestó, «No».\n\n— Tell ‘Em now — said the boys’ father. {inner}"
        rows = _rows(("S", "Y él contestó, «No»."), ("S", "Tell ‘Em now"), ("N", "said the boys’ father."),
                     ("S", "Я приду,"), ("N", "сказал он,"), ("S", "но ненадолго."))
        self.check(source, rows)


class DashTurnGrowthTests(unittest.TestCase):
    def test_stopped_lead_near_misses_are_read_once(self):
        def get_seconds(fragment, count):
            source = "— " + fragment * count + 'still here “Go,” Paul said.'
            times = []
            for _ in range(3):
                start = time.process_time()
                pq.analyze_outer_quote_regions(source)
                times.append(time.process_time() - start)
            return min(times)

        for fragment in (". ", "7"):
            with self.subTest(fragment=fragment):
                self.assertLess(get_seconds(fragment, 6000), 9 * get_seconds(fragment, 1500))

    def test_spaces_behind_a_word_for_a_work_are_read_once(self):
        def get_seconds(count):
            source = "— “Go,” — said Jo. The book called" + " " * count + "x “Emma”"
            times = []
            for _ in range(3):
                start = time.process_time()
                pq.analyze_outer_quote_regions(source)
                times.append(time.process_time() - start)
            return min(times)

        self.assertLess(get_seconds(12000), 9 * get_seconds(3000))

    def test_spaces_and_clauses_between_later_quotations_are_read_once(self):
        def get_seconds(build, count):
            source = build(count)
            times = []
            for _ in range(3):
                start = time.process_time()
                pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                times.append(time.process_time() - start)
            return min(times)

        for name, build in (
                ("clause", lambda count: "— “Go!” said Jo. “Run!”" + " " * count + "she teased. “Now!”"),
                ("quotation", lambda count: "— “Go!” said Jo. “Run!”" + " " * count + "“Now!”"),
                ("turns", lambda count: "— “Go!” Tom said. " + "“Run!” she teased. " * (count // 20) + "“Now!”")):
            with self.subTest(name=name):
                self.assertLess(get_seconds(build, 12000), 9 * get_seconds(build, 3000))

    def test_a_long_tail_of_roman_numerals_is_read_once(self):
        def get_seconds(count):
            text = "act I scene " * count
            times = []
            for _ in range(3):
                start = time.process_time()
                self.assertFalse(pq._has_clause_word(text))
                times.append(time.process_time() - start)
            return min(times)

        # Four times the text takes about 4 times as long, and 16 times as long when each numeral reads the line again.
        self.assertLess(get_seconds(8000), 9 * get_seconds(2000))
        self.assertTrue(pq._has_clause_word("book I introduction, I think"))
        self.assertTrue(pq._has_clause_word("book is open"))
        self.assertFalse(pq._has_clause_word("book I introduction, act I scene i"))

    def test_a_quotation_that_closes_in_a_later_dash_turn_is_walked_once(self):
        def find_all(text):
            find_close = ds.get_nested_quote_matcher(text)
            return [find_close(pos) for pos in range(len(text)) if text[pos] == "«"]

        def get_text(size):
            return "— «a\n" * size + "— »\n" * size

        self.assertEqual([len(get_text(3)) - 2 - 4 * i for i in range(3)], find_all(get_text(3)))
        self.assertLess(count_reads(find_all, get_text(200)), 3 * count_reads(find_all, get_text(100)))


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

    def test_unclosed_single_word_dash_quote_at_eof_does_not_crash(self):
        for source, open_end, rows in (
                ("— «a", False, _rows(("S", "«a"))),
                ("— «Hola", False, _rows(("S", "«Hola"))),
                ("— “No", False, _rows(("S", "“No"))),
                ('— "Wait', False, _rows(("S", '"Wait'))),
                ("— ”Go", False, _rows(("S", "”Go"))),
                ("— «—Hola", True, _rows(("S", "«—Hola"))),
                ("— “—Hello", True, _rows(("S", "“—Hello"))),
                ("— Hola.\n— «Adiós", False, _rows(("S", "Hola."), ("S", "«Adiós")))):
            with self.subTest(source=source, open_end=open_end):
                analysis = pq.analyze_outer_quote_regions(source, allow_open_end=open_end, auto_quote_roles=True)
                for low, high in analysis.get("unverified_quote_ranges", ()):
                    self.assertLess(low, high)
                self.assertTrue(analysis.get("auto_quote_unverified"))
                self.assertTrue(analysis.get("reply_ranges"))
                self.assertIsNone(tp.quote_regions_decision("auto", source, analysis)[1])
                report = pq.validate_segment_quality(source, rows, analysis, auto_quote_roles=True)
                self.assertTrue(report["passed"], report["findings"])
        paste = pq.validate_segment_quality("— «—Hola", _rows(("S", "«—Hola")))
        self.assertTrue(paste["passed"], paste["findings"])

    def test_single_quoted_enclosing_speech_and_lists_without_double_quotes_keep_roles(self):
        for source, good, bad in (
                ("‘He said:\n— I read it.’ Silence fell.\n\n— Chapter Two.",
                 _rows(("S", "He said:\n— I read it."), ("N", "Silence fell."), ("N", "— Chapter Two.")),
                 _rows(("S", "He said:\n— I read it."), ("N", "Silence fell."), ("S", "— Chapter Two."))),
                ("‘He said:\n— I read ‘Book’.’ Silence fell.\n\n— Chapter Two.",
                 _rows(("S", "He said:\n— I read ‘Book’."), ("N", "Silence fell."), ("N", "— Chapter Two.")),
                 _rows(("S", "He said:\n— I read ‘Book’."), ("N", "Silence fell."), ("S", "— Chapter Two."))),
                ("'He said:\n— I read it.' Silence fell.\n\n— Chapter Two.",
                 _rows(("S", "He said:\n— I read it."), ("N", "Silence fell."), ("N", "— Chapter Two.")),
                 _rows(("S", "He said:\n— I read it."), ("N", "Silence fell."), ("S", "— Chapter Two."))),
                ("‘I will go,’ said Ann, and she took her hat\n—her mother’s hat—and went. ‘Good-bye,’ she said, ‘for ever.’",
                 _rows(("S", "I will go,"), ("N", "said Ann, and she took her hat\n—her mother’s hat—and went."),
                       ("S", "Good-bye,"), ("N", "she said,"), ("S", "for ever.")),
                 _rows(("S", "I will go,"), ("N", "said Ann, and she took her hat"),
                       ("S", "her mother’s hat—and went. ‘Good-bye,’"), ("N", "she said, ‘for ever.’")))):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                self.assertTrue(pq.validate_segment_quality(source, good, analysis, auto_quote_roles=True)["passed"])
                self.assertFalse(pq.validate_segment_quality(source, bad, analysis, auto_quote_roles=True)["passed"])
        for source in ("He carried three things:\n— a lamp\n— a copy of ‘The Times’\n— a hat",
                       "All happy families are alike.\n— Leo Tolstoy, ‘Anna Karenina’\n\nIt was raining."):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                self.assertIsNone(tp.quote_regions_decision("auto", source, analysis)[1])
                self.assertTrue(pq.validate_segment_quality(
                    source, _rows(("N", source)), analysis, auto_quote_roles=True)["passed"])

    def test_curly_elisions_with_punctuation_tight_dash_and_archaic_forms_before_possessive(self):
        for source, speech, tag in (
                ("— Get ‘em, said the boys’.", "Get ‘em,", "said the boys’."),
                ("— Get ‘em! said the boys’.", "Get ‘em!", "said the boys’."),
                ("— Get ‘em? asked the boys’.", "Get ‘em?", "asked the boys’."),
                ("— Get ‘em—said the boys’.", "Get ‘em", "said the boys’."),
                ("— Get ‘em, said the boys’ father.", "Get ‘em,", "said the boys’ father."),
                ("— ‘Tis true — said the boys’.", "‘Tis true", "said the boys’."),
                ("— ‘Twas dark — said the boys’.", "‘Twas dark", "said the boys’."),
                ("— Tell ‘im — said the boys’.", "Tell ‘im", "said the boys’."),
                ("— Ask ‘er — said the boys’.", "Ask ‘er", "said the boys’."),
                ("— Done ‘cause I can — said the boys’.", "Done ‘cause I can", "said the boys’."),
                ("— He said “Give ‘em, Joe” — said Ann.", "He said “Give ‘em, Joe”", "said Ann."),
                ("— He said “Oh ‘tis true” — said Ann.", "He said “Oh ‘tis true”", "said Ann."),
                ("— He said “Back in ‘95” — said Ann.", "He said “Back in ‘95”", "said Ann.")):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", source, analysis)[1])
                self.assertEqual(_turn(speech, tag), analysis["regions"])
                self.assertTrue(pq.validate_segment_quality(
                    source, _turn(speech, tag), analysis, auto_quote_roles=True)["passed"])
                self.assertFalse(pq.validate_segment_quality(
                    source, _rows(("S", source[2:])), analysis, auto_quote_roles=True)["passed"])

    def test_credit_or_list_with_quoted_title_at_chunk_end_defers(self):
        for source, open_end in (
                ("He carried three things:\n— a lamp\n— a hat\n— a copy of “The Times”", False),
                ("He carried three things:\n— a lamp\n— a hat\n— a copy of “The Times”", True),
                ("All happy families are alike.\n— a copy of “The Times”", False)):
            with self.subTest(source=source, open_end=open_end):
                analysis = pq.analyze_outer_quote_regions(source, allow_open_end=open_end, auto_quote_roles=True)
                self.assertIsNone(tp.quote_regions_decision("auto", source, analysis)[1])
                self.assertTrue(pq.validate_segment_quality(
                    source, _rows(("N", source)), analysis, auto_quote_roles=True)["passed"])

    def test_chunk_spanning_interrupted_guillemets_defer_on_both_sides(self):
        for chunks, idx, truth in (
                (["«Я приду завтра, — пообещала Анна, — но", "ненадолго»."], 0,
                 _rows(("S", "Я приду завтра,"), ("N", "пообещала Анна,"), ("S", "но"))),
                (["«Я приду", "завтра, — пообещала Анна, — но ненадолго»."], 1,
                 _rows(("S", "завтра,"), ("N", "пообещала Анна,"), ("S", "но ненадолго."))),
                (["«\xa0Tu viens\u202f?\xa0demanda Luc.\n—\xa0Oui, répondit", "Anne.\xa0»"], 0,
                 _rows(("S", "Tu viens\u202f?"), ("N", "demanda Luc."), ("S", "Oui,"), ("N", "répondit")))):
            analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))
            with self.subTest(chunks=chunks, idx=idx):
                self.assertEqual(1, analyses[0]["final_depth"])
                self.assertIsNone(tp.quote_regions_decision("auto", chunks[idx], analyses[idx])[1])
                self.assertTrue(pq.validate_segment_quality(
                    chunks[idx], truth, analyses[idx], auto_quote_roles=True)["passed"])
        plain = ["«Я приду завтра и расскажу всё", "тебе лично»."]
        plain_a = list(pq.iter_chunk_quote_analyses(plain, auto_quote_roles=True))
        self.assertEqual("quote_presegmented_continuation", tp.quote_regions_decision("auto", plain[0], plain_a[0])[1])

    @given(st.sampled_from(("Hello world.", "OK!", "YES", "20260101", "No. 1")))
    @example("Hello world.")
    def test_cjk_dash_line_with_embedded_latin_or_digits_keeps_quote_roles(self, inner):
        for source, truth in (
                (f"天黑了。\n——他说：“{inner}”\n没有人回答。",
                 _rows(("N", "天黑了。\n——他说："), ("S", inner), ("N", "没有人回答。"))),
                (f"夜が来た。\n—だが、彼は「{inner}」と言った。\n誰も答えなかった。",
                 _rows(("N", "夜が来た。\n—だが、彼は"), ("S", inner), ("N", "と言った。\n誰も答えなかった。"))),
                (f"밤이 왔다.\n— 그는 “{inner}”라고 말했다.\n아무도 대답하지 않았다.",
                 _rows(("N", "밤이 왔다.\n— 그는"), ("S", inner), ("N", "라고 말했다.\n아무도 대답하지 않았다."))),
                (f"天黑了。\n——“{inner}”\n没有人回答。",
                 _rows(("N", "天黑了。\n——"), ("S", inner), ("N", "没有人回答。")))):
            analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
            self.assertEqual(truth, analysis["regions"])
            self.assertTrue(pq.validate_segment_quality(source, truth, analysis, auto_quote_roles=True)["passed"])
            self.assertTrue(_resumes(source, truth, _auto_params(), "quote_presegmented"))
        # A Western dash turn quoting CJK text still stays European dash dialogue.
        western = "— He read “你好世界” — said Ann."
        self.assertEqual(_turn("He read “你好世界”", "said Ann."),
                         pq.analyze_outer_quote_regions(western, auto_quote_roles=True)["regions"])

    def test_dash_speeches_preserve_tight_tags_and_resumed_clauses_beside_titles(self):
        for source, truth in (
                ("She read “The Gate” aloud.\n— Él gritó «¡Corre!»,dijo Ana.",
                 _rows(("N", "She read “The Gate” aloud."), ("S", "Él gritó «¡Corre!»,"), ("N", "dijo Ana."))),
                ("She read “The Gate” aloud.\n— He yelled “Go!”,said Ann.",
                 _rows(("N", "She read “The Gate” aloud."), ("S", "He yelled “Go!”,"), ("N", "said Ann."))),
                ("She read “The Gate” aloud.\n—Me gritó «¡Corre!»—contó Diego.",
                 _rows(("N", "She read “The Gate” aloud."), ("S", "Me gritó «¡Corre!»"), ("N", "—contó Diego."))),
                ("She read “The Gate” aloud.\n—Me gritó «¡Corre!»—contó Diego.",
                 _rows(("N", "She read “The Gate” aloud."), ("S", "Me gritó «¡Corre!»"), ("N", "contó Diego."))),
                ("She read “The Gate” aloud.\n— Ela escreveu “Volto”,disse Pedro,e saiu.",
                 _rows(("N", "She read “The Gate” aloud."), ("S", "Ela escreveu “Volto”,"),
                       ("N", "disse Pedro,"), ("S", "e saiu.")))):
            with self.subTest(source=source, truth=truth):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                report = pq.validate_segment_quality(source, truth, analysis, auto_quote_roles=True)
                self.assertTrue(report["passed"], report["findings"])
                accepted = tp.segment_chunk_adaptively(_stub_client([truth]), "stub", source, _auto_params())
                self.assertEqual(truth, accepted)
        # Merging a dash speech into the preceding row must fail cleanly (never raise).
        merged_src = "She read “The Gate” aloud.\n— Él gritó «¡Corre!»,dijo Ana."
        merged_a = pq.analyze_outer_quote_regions(merged_src, auto_quote_roles=True)
        merged_bad = _rows(("N", "She read “The Gate” aloud. Él gritó «¡Corre!»,"), ("N", "dijo Ana."))
        self.assertFalse(pq.validate_segment_quality(merged_src, merged_bad, merged_a, auto_quote_roles=True)["passed"])
        merged_s = _rows(("S", "She read “The Gate” aloud. Él gritó «¡Corre!»,"), ("N", "dijo Ana."))
        self.assertFalse(pq.validate_segment_quality(merged_src, merged_s, merged_a, auto_quote_roles=True)["passed"])
        # Direct `DashSpeech` contracts for merging, silent marks, and span word tokens.
        self.assertEqual([(0, 8, pq.DashSpeech(2))],
                         pq._merge_dash_speeches("— x ‘a\nb’", [(4, 8, "SPOKEN")], [(0, 5, pq.DashSpeech(2))]))
        self.assertEqual([2, 6], sorted(pq._get_silent_marks("— “Go!”", [(0, 6, pq.DashSpeech(2))], (), lambda i: False)))
        self.assertEqual([("—", "SPOKEN", 0, True, False), ("Go", "SPOKEN", 2, False, True),
                          ("!", "SPOKEN", 4, False, False)],
                         pq._get_auto_span_words("— Go!", [(0, 4, pq.DashSpeech(2))]))

    def test_multiline_single_quote_in_dash_line_and_elision_beside_outside_quote_defer(self):
        source = "— He said ‘Hello\nworld.’ She left."
        analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
        for truth in (_rows(("S", "He said ‘Hello\nworld.’"), ("N", "She left.")),
                      _rows(("N", "— He said"), ("S", "Hello\nworld."), ("N", "She left."))):
            report = pq.validate_segment_quality(source, truth, analysis, auto_quote_roles=True)
            self.assertTrue(report["passed"], report["findings"])
        for outside in ("‘Wait.’", "“Wait.”"):
            mixed = f"{outside}\n— Tell ‘Em now — said the boys’ father."
            mixed_a = pq.analyze_outer_quote_regions(mixed, auto_quote_roles=True)
            truth = _rows(("S", "Wait."), ("S", "Tell ‘Em now"), ("N", "said the boys’ father."))
            report = pq.validate_segment_quality(mixed, truth, mixed_a, auto_quote_roles=True)
            self.assertTrue(report["passed"], report["findings"])
        # `_merge_reply_ranges` never truncates a partially covered span and scales linearly.
        self.assertEqual([(10, 30, pq.ReplyRange(False))],
                         pq._merge_reply_ranges([(12, 30, "SPOKEN")], [(10, 20, False)]))

    def test_resume_rechecks_chunk_spanning_guillemet_tail_and_broken_single_guillemet(self):
        chunks = ["«Я приду", "завтра, — пообещала Анна, — но ненадолго»."]
        inverted = _rows(("S", "Я приду"), ("N", "завтра, — пообещала Анна, — но ненадолго»."))
        for params in (_auto_params(), _llm_params()):
            self.assertFalse(pq.is_completed_prefix_matching(
                inverted, chunks, 2, auto_quote_roles=tp.get_segment_auto_quote_policy(params),
                segment_controls=params, quote_resolutions=tp.get_step1_quote_resolutions(chunks, params),
                resolutions=["clean", "clean"], segment_chunk_counts=[1, 1]))
        broken_sg = "— Hola.\n— ‹a"
        self.assertTrue(_resumes(broken_sg, _rows(("S", "Hola."), ("S", "‹a")),
                                 _auto_params(), "quote_presegmented"))

    def test_paste_mode_accepts_truthful_split_beside_quoted_title_and_rejects_inversion(self):
        for source, truth, bad in (
                ("Он читал «Войну и мир» вслух.\n— Он сказал «Нет» — ответил Иван.",
                 _rows(("N", "Он читал «Войну и мир» вслух."), ("S", "Он сказал «Нет»"), ("N", "ответил Иван.")),
                 _rows(("N", "Он читал «Войну и мир» вслух."), ("N", "— Он сказал"),
                       ("S", "Нет"), ("N", "— ответил Иван."))),
                ("Он читал «Войну и мир» вслух. «Я приду, — сказал он, — но ненадолго».",
                 _rows(("N", "Он читал «Войну и мир» вслух."), ("S", "Я приду,"),
                       ("N", "сказал он,"), ("S", "но ненадолго.")),
                 _rows(("N", "Он читал «Войну и мир» вслух."), ("N", "Я приду,"),
                       ("S", "сказал он,"), ("N", "но ненадолго."))),
                ("Он читал «Войну и мир» вслух.\n— Он прямо сказал: «Не уходи», — пояснил Дмитрий.",
                 _rows(("N", "Он читал «Войну и мир» вслух."), ("S", "Он прямо сказал: «Не уходи»,"),
                       ("N", "пояснил Дмитрий.")),
                 _rows(("N", "Он читал «Войну и мир» вслух."), ("N", "— Он прямо сказал:"),
                       ("S", "Не уходи"), ("N", ", — пояснил Дмитрий."))),
                ("She read “The Gate” aloud.\n— Él gritó «¡Corre!»,dijo Ana.",
                 _rows(("N", "She read “The Gate” aloud."), ("S", "Él gritó «¡Corre!»,"), ("N", "dijo Ana.")),
                 _rows(("N", "She read “The Gate” aloud."), ("N", "— Él gritó"),
                       ("S", "¡Corre!"), ("N", ",dijo Ana."))),
                ("— Он читал «Войну и мир» вслух.",
                 _rows(("S", "Он читал «Войну и мир» вслух.")),
                 _rows(("N", "— Он читал «Войну и мир» вслух.")))):
            with self.subTest(source=source):
                good_report = pq.validate_segment_quality(source, truth)
                self.assertTrue(good_report["passed"], good_report["findings"])
                bad_report = pq.validate_segment_quality(source, bad)
                self.assertFalse(bad_report["passed"], bad_report["findings"])

    @given(st.sampled_from(("Tom", "K", "Harry Potter", "VIP", "Christopher", "Émile", "iPhone", "alice", "eBay")),
           st.sampled_from((("天黑了。\n——{}说：", "“走吧。”", "没有人回答。"), ("天黑了。\n——{}：", "“你是谁？”", "没有人回答。"),
                            ("天黑了。\n——{}说", "“走吧。”", "没有人回答。"),
                            ("天黑了。\n——", "“走吧。”", "{}说。\n没有人回答。"), ("夜が来た。\n—{}は", "「行こう」", "と言った。"),
                            ("밤이 왔다.\n— {}이", "“가자.”", "라고 했다."), ("Ann closed the door.\n——{}说：", "“走吧。”", ""))),
           st.booleans())
    @example("Tom", ("天黑了。\n——{}说：", "“走吧。”", "没有人回答。"), False)
    @example("iPhone", ("天黑了。\n——{}说", "“走吧。”", "没有人回答。"), False)
    @example("Alice", ("夜が来た。\n—{}は", "「もう行こう、遅れてしまうよ」", "と言った。"), False)
    def test_a_latin_name_does_not_make_a_cjk_line_a_dash_turn(self, name, line, alone):
        before, quote, after = (part.format(name) for part in line)
        if alone:
            before, after = before.rpartition("\n")[2], ""
        source = before + quote + ("\n" if after == "没有人回答。" else "") + after
        truth = _rows(("N", before), ("S", quote[1:-1]), *([("N", after)] if after else []))
        wrong = _rows(("S", source))
        for params in (_auto_params(), _llm_params()):
            analysis = tp.get_segment_analysis(source, params)
            self.assertFalse(analysis.get("dash_quote_marks") or analysis.get("reply_ranges"))
            self.assertTrue(pq.get_segment_chunk_quality(source, truth, analysis, params)["passed"])
            self.assertFalse(pq.get_segment_chunk_quality(source, wrong, analysis, params)["passed"])

    def test_a_sentence_with_a_cjk_word_stays_a_dash_turn(self):
        for source, truth in (
                ("— The sign 出口 means “exit” — said Ann.", _turn("The sign 出口 means “exit”", "said Ann.")),
                ("— Das Schild 出口 heißt „Ausgang“ — sagte Anna.", _turn("Das Schild 出口 heißt „Ausgang“", "sagte Anna.")),
                ("天黑了。\n— He read “The Gate” — said Ann.",
                 _rows(("N", "天黑了。"), ("S", "He read “The Gate”"), ("N", "said Ann."))),
                ("天黑了，风很大，没有人说话，路上的灯也全灭了，街角非常安静。\n— The sign 出口 means “exit” — said Ann.",
                 _rows(("N", "天黑了，风很大，没有人说话，路上的灯也全灭了，街角非常安静。"),
                       ("S", "The sign 出口 means “exit”"), ("N", "said Ann."))),
                ("天黑了，没人回答。\n— I read “The Gate” at 北京大学图书馆 — said Ann.",
                 _rows(("N", "天黑了，没人回答。"), ("S", "I read “The Gate” at 北京大学图书馆"),
                       ("N", "said Ann.")))):
            self.assertEqual(truth, pq.analyze_outer_quote_regions(source)["regions"])
            self.assertTrue(_passes_step_one(source, truth))
        # A Chinese line with a small Latin word follows its marks, also below English text without CJK punctuation.
        for line in ("Ann closed the door.\n——他打开wifi以后低声说：“走吧。”",
                     "Ann closed the door.\n——他打开wifi说“走吧”"):
            analysis = pq.analyze_outer_quote_regions(line)
            self.assertFalse(analysis.get("dash_quote_marks") or analysis.get("reply_ranges"))
        self.assertEqual("他说。", pq._text_outside_nested_quotes("“Tell ‘Em hello world，”他说。"))

    @given(st.sampled_from(("Alice", "Bob", "AI", "Michael", "VIP", "Mr. Li")))
    @example("Alice")
    def test_cjk_dash_line_with_latin_subject_or_elision_keeps_quote_roles(self, name):
        for source, truth, wrong in (
                (f"夜が来た。\n—{name}は「行こう」と言った。\n誰も答えなかった。",
                 _rows(("N", f"夜が来た。\n—{name}は"), ("S", "行こう"), ("N", "と言った。\n誰も答えなかった。")),
                 _rows(("N", "夜が来た。"), ("S", f"{name}は「行こう」と言った。"), ("N", "誰も答えなかった。"))),
                (f"他站起来。\n——{name}说：“走吧。”\n没有人回答。",
                 _rows(("N", f"他站起来。\n——{name}说："), ("S", "走吧。"), ("N", "没有人回答。")),
                 _rows(("N", "他站起来。"), ("S", f"{name}说：“走吧。”"), ("N", "没有人回答。"))),
                (f"— {name}은 “가자”라고 말했다.",
                 _rows(("N", f"— {name}은"), ("S", "가자"), ("N", "라고 말했다.")),
                 _rows(("S", f"{name}은 “가자”라고 말했다."))),
                ("——“Tell ‘Em hello world，”他说。",
                 _rows(("N", "——"), ("S", "Tell ‘Em hello world，"), ("N", "他说。")),
                 _rows(("S", "“Tell ‘Em hello world，”他说。")))):
            analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
            self.assertEqual(truth, analysis["regions"])
            self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", source, analysis)[1])
            self.assertTrue(pq.validate_segment_quality(source, truth, analysis, auto_quote_roles=True)["passed"])
            self.assertFalse(pq.validate_segment_quality(source, wrong, analysis, auto_quote_roles=True)["passed"])
            self.assertTrue(_resumes(source, truth, _auto_params(), "quote_presegmented"))
        western = "— That kanji 山 is tricky — said Ann."
        self.assertEqual(_turn("That kanji 山 is tricky", "said Ann."),
                         pq.analyze_outer_quote_regions(western, auto_quote_roles=True)["regions"])

    def test_a_credit_with_the_author_after_the_title_is_left_to_the_reply(self):
        for credit in ("— Excerpt from “War and Peace,” Leo Tolstoy.",
                       "— Excerpt from “War and Peace”, Leo Tolstoy, 1869.",
                       "— Отрывок из «Войны и мира», Лев Толстой.",
                       "— Из «Войны и мира», Лев Толстой.",
                       "— Отрывок из «Войны и мира», Л. Н. Толстой.",
                       "— Auszug aus „Faust“, Johann Wolfgang von Goethe.",
                       "— Fragment z „Lalki”, Bolesław Prus.",
                       "— From “War and Peace” by Leo Tolstoy.",
                       "— Excerpt from “War and Peace” (Leo Tolstoy).",
                       "— Excerpt from “Germinal,” Zola.",
                       "— From “The Odyssey,” Homer, translated by Samuel Butler.",
                       "— From “The Gate”.",
                       "—From “The Bard of the Dimbovitza.”",
                       "— Из «Войны и мира» Льва Толстого.",
                       "— Отрывок из «Войны и мира» Л. Н. Толстого.",
                       "— Aus „Faust“ von Johann Wolfgang von Goethe.",
                       "— Fragment „Lalki” Bolesława Prusa.",
                       "— The opening of “War and Peace” by Leo Tolstoy.",
                       "— Tolstoy’s “War and Peace.”",
                       "— Tolstoy’s “War and Peace” (1869).",
                       "— Quoted in “The Times,” 1905.",
                       "— From “Genesis,” 1:3.",
                       "— From “Beowulf” (anonymous).",
                       "— Leo Tolstoy, in “War and Peace.”",
                       "— Taken from “War and Peace.”",
                       "— Orwell’s “1984.”",
                       "— Émile Zola, dans «Germinal».",
                       "— Adapted from “The Gate” by Tolstoy.",
                       "— Цитата из «Войны и мира» Толстого.",
                       "— Cytat z „Lalki” Prusa."):
            for before, after in (("", ""), ("Ann closed the book.\n", ""), ("Ann closed the book.\n", "\nThe wind blew.")):
                source = before + credit + after
                with self.subTest(source=source):
                    analysis = pq.analyze_outer_quote_regions(source)
                    self.assertEqual((None, None), tp.quote_regions_decision("auto", source, analysis))
                    self.assertTrue(_passes_step_one(source, _rows(("N", source))))
                    self.assertTrue(_resumes(source, _rows(("N", source)), _auto_params(), "clean"))
        ru_beside = "Всё кончилось хорошо.\n— Отрывок из «Войны и мира», Лев Толстой.\n— Я приду — сказал он."
        ru_truth = _rows(("N", "Всё кончилось хорошо.\n— Отрывок из «Войны и мира», Лев Толстой."),
                         ("S", "Я приду"), ("N", "сказал он."))
        self.assertTrue(_passes_step_one(ru_beside, ru_truth))
        for speech in ("— I read “The Gate,” Paul.", "— I read “The Gate,” and Leo Tolstoy.",
                       "— It is from “The Gate”.", "— I bought “The Gate” in New York.",
                       "— It’s “Tuesday.”", "— John’s “late.”", "— From “The Times”?",
                       "— From “Start” to “Finish!”", "— Read “The Gate” Aunt May.",
                       "— I read “War and Peace” by Leo Tolstoy.",
                       "— J’ai lu « Germinal » d’Émile Zola.",
                       "— Ich las „Faust“ von Johann Wolfgang von Goethe.",
                       "— Leí «Cien años de soledad» de Gabriel García Márquez.",
                       "— Eu li “Dom Casmurro” de Machado de Assis.",
                       "— Ho letto “I promessi sposi” di Alessandro Manzoni.",
                       "— Я прочитал «Войну и мир» Льва Толстого.",
                       "— Czytałem „Lalkę” Bolesława Prusa.",
                       "— From “The Gate” by Leo Tolstoy?",
                       "— From “The Gate” (Leo Tolstoy)?",
                       "— Leo Tolstoy, “Anna Karenina,”?",
                       "— The opening of “The Gate” Aunt May.",
                       "— Tolstoy’s “War” and “Peace.”",
                       "— J’ai lu «Germinal», Paul."):
            self.assertEqual(_rows(("S", speech[2:])), pq.analyze_outer_quote_regions(speech)["regions"])
            self.assertFalse(_passes_step_one(speech, _rows(("N", speech))))

    def test_a_credit_with_a_place_in_the_work_is_left_to_the_reply(self):
        for credit in ("— Shakespeare, “Hamlet,” Act III.", "— Shakespeare, “Hamlet,” Act III, Scene 1.",
                       "— Shakespeare, “Hamlet” (1603).", "— Shakespeare, “Hamlet,” 3.1.",
                       "— Homer, “The Odyssey,” Book One.", "— Homer, “The Odyssey” — Book One.",
                       "— Homer, “The Odyssey,” translated by Samuel Butler.", "— Shakespeare, “Hamlet” and “Macbeth.”",
                       "— Goethe, „Faust“, Erster Teil.", "— Толстой, «Война и мир», Часть Первая.",
                       "— Cervantes, «Don Quijote», Capítulo Primero.", "— Shakespeare’s “Hamlet,” Act III.",
                       "— Homer’s “Odyssey,” Book Nine.", "— From the novel “Emma” by Jane Austen.",
                       "— from the poem “The Raven,” Edgar Allan Poe.", "— Из романа «Война и мир» Л. Н. Толстого.",
                       "— From “Hamlet” and “Macbeth,” William Shakespeare.", "— Uit „Max Havelaar” van Multatuli.",
                       "— Introduction to “War and Peace,” Leo Tolstoy.",
                       "— Machado de Assis, em “Dom Casmurro”.", "— Bolesław Prus, w „Lalce”.",
                       "— Auszug aus „Faust“ (anonym).", "— Из «Слова о полку Игореве» (аноним).",
                       "— Fragment z „Lalki” (anonim)."):
            for before, after in (("", ""), ("Nobody spoke.\n", ""), ("Nobody spoke.\n", "\nIt was cold."),
                                  ("Nobody spoke.\n", "\n— Qui est là ? demanda Paul.")):
                with self.subTest(credit=credit, before=before, after=after):
                    source = before + credit + after
                    self.assertEqual((None, None), tp.quote_regions_decision(
                        "auto", source, pq.analyze_outer_quote_regions(source)))
                    if "\n—" not in after:
                        rows = [("N", part.strip()) for part in (before, credit, after) if part]
                        self.assertTrue(_passes_step_one(source, _rows(*rows)))
                        self.assertTrue(_resumes(source, _rows(*rows), _auto_params(), "clean"))
        for speech in ("— Paul, “The Gate” is closed.", "— Paul, “The Gate,” Act III?", "— Read “The Gate,” Aunt May.",
                       "— You know, “The Gate,” Aunt May.", "— From the street “go” sounds odd.",
                       "— It is from the novel “Emma.”", "— Mom’s “Busy” again.",
                       "— de Gaulle 장군이 “가자.”", "— de Gaulle said “Go.”"):
            with self.subTest(speech=speech):
                if speech == "— de Gaulle 장군이 “가자.”":
                    nested = [(speech.index("“"), speech.index("”") + 1)]
                    self.assertFalse(pq._is_credit_line(speech, 2, len(speech), nested))
                    continue
                self.assertEqual(_rows(("S", speech[2:])), pq.analyze_outer_quote_regions(speech)["regions"])
                self.assertFalse(_passes_step_one(speech, _rows(("N", speech))))

    def assert_credit_is_left_to_the_reply(self, credit, below="It was cold."):
        source = f"Nobody spoke.\n{credit}\n{below}"
        with self.subTest(credit=credit, below=below):
            self.assertEqual((None, None), tp.quote_regions_decision(
                "auto", source, pq.analyze_outer_quote_regions(source)))
            rows = _rows(("N", "Nobody spoke."), ("N", credit), ("N", below))
            self.assertTrue(_passes_step_one(source, rows))
            self.assertTrue(_resumes(source, rows, _auto_params(), "clean"))

    @given(st.sampled_from(["Эпиграф к «Чайке»,", "Конец «Грозы»,", "Motto zu „Undine“,", "Nota a «Myricae»,",
                            "Wstęp do „Bajek”,", "Motto for “Howards End,”", "Prefácio ao “Guarani”,"]),
           st.sampled_from("АИЕAEIOY"), st.sampled_from(["", " П.", " M.", " T. A."]),
           st.sampled_from(["Чехов", "Forster", "De Amicis"]))
    @example("Эпиграф к «Чайке»,", "А", " П.", "Чехов")
    @example("Motto for “Howards End,”", "E", " M.", "Forster")
    def test_an_initial_after_the_title_is_not_a_conjunction(self, lead, first, more, name):
        self.assert_credit_is_left_to_the_reply(f"— {lead} {first}.{more} {name}.")

    def test_a_short_form_or_a_numeral_does_not_make_a_credit_speech(self):
        for credit in ("— See Chap. II of “Emma,” Austen.", "— Introd. to “Bleak House,” Dickens.",
                       "— Sir Thos. Browne, “Religio Medici,” first part.",
                       "— Rev. Chas. Kingsley, “Westward Ho,” chapter the first.",
                       "— Queen Elizabeth I in “The Golden Speech,” 1601.",
                       "— Charles I in “The Trial,” last act.",
                       "— Sonnet I from “Astrophil and Stella,” Sidney.",
                       "— Pope, “An Essay on Man,” Epistle I to Lord Bolingbroke.",
                       "— Lee, “The Recess,” chapter the first.",
                       "— Lee, “The Gate,” first published in 1815.",
                       "— Li, “The Gate,” first published in 1815.",
                       "— Read, “The Gate,” first published in 1815.",
                       "— Lis, „Brama”, wydane w 1890.",
                       "— Say, “The Gate,” first published in 1815.",
                       "— Он же, «Полтава», песнь первая.",
                       "— Она же, «Рассказы», часть первая.",
                       "— Начало «Обломова» по изданию 1862 года.",
                       "— Эпиграф из «Полтавы» к седьмой главе.",
                       "— Final de «La Regenta» en la edición de 1885.",
                       "— Zakończenie „Faraona” w wydaniu z 1897.",
                       "— Prof. Smith, “The Gate.”",
                       "— Capt. Smith, “The Gate.”",
                       "— Chap. III, “The Gate.”",
                       "— Prof. Smith, “The Gate”",
                       "— Prof. Smith, “The Gate.” 1850.",
                       "— Old carol, “’Tis the Season,” first verse.",
                       "— Opening lines of “Emma” in the first edition.",
                       "— From “Emma” as first printed.",
                       "— Tennyson, “Ulysses” in the 1842 text.",
                       "— Premier chapitre de «Germinal», en 1885.",
                       "— Premier chapitre de «Germinal», en français.",
                       "— Premier chapitre de «Germinal», et notes de Zola.",
                       "— Primer capítulo de «Don Quijote», en 1605.",
                       "— Prólogo a «Don Quijote», y notas de Cervantes.",
                       "— Prefazione a «Pinocchio», e note di Collodi.",
                       "— Primeiro capítulo de “Dom Casmurro”, e notas.",
                       "— Das erste Kapitel von „Faust“, und Anmerkungen.",
                       "— Pierwszy rozdział „Lalki”, i przypisy.",
                       "— Первая глава «Войны и мира», и примечания.",
                       "— Primer capítulo de «Don Quijote», y anónimo.",
                       "— The final scene of “Hamlet” III. i.",
                       "— Das erste Kapitel von „Faust“, I.",
                       "— Первая глава «Войны и мира», I."):
            self.assert_credit_is_left_to_the_reply(credit)
        self.assert_credit_is_left_to_the_reply("— Shakespeare, “Hamlet,” III. i.", "van Helsing opened the door.")
        self.assert_credit_is_left_to_the_reply("— From “The Raven,” a poem by Edgar Allan Poe.",
                                                "van Helsing opened the door.")
        for speech in ("— Yesterday I read “The Gate,” Tom.", "— Она читала «Чайку», а я спал.",
                       "— I went to “The Crown” in town.", "— Read “The Gate” in bed."):
            with self.subTest(speech=speech):
                self.assertEqual(_rows(("S", speech[2:])), pq.analyze_outer_quote_regions(speech)["regions"])
        self.assertEqual(
            _rows(("S", "Wait here. “The Gate”"), ("N", "Ann stood up.")),
            pq.analyze_outer_quote_regions("— Wait here. “The Gate”\nAnn stood up.")["regions"],
        )

    def test_russian_title_credits_with_a_publisher_or_alias_can_resume(self):
        from routers import script

        params = _auto_params()
        for source in ("— Финч, «Ворота», издательство «Маяк».",
                       "— Стихи под псевдонимом «Ночь», она же «Тень»."):
            with self.subTest(source=source):
                truth = _rows(("N", source))
                labels = []
                self.assertEqual(truth, tp.segment_chunk_adaptively(
                    _stub_client([truth]), "stub", source, params, resolution_sink=labels))
                self.assertEqual(["clean"], labels)
                records = [{"text": source}]
                spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                            **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
                checkpoint = dict(stage="segment", chunks_done=1, segmented=truth, resolutions=labels)
                self.assertIsNone(script._get_verified_checkpoint_cut(checkpoint, records, spec))

    def test_a_list_item_above_a_new_sentence_is_left_to_the_reply(self):
        for source in ("— a copy of “The Times”\nAnn closed the door.",
                       "He carried:\n— a copy of “The Times”\nAnn closed the door."):
            with self.subTest(source=source):
                self.assertTrue(_passes_step_one(source, _rows(("N", source))))
        # Trade-off: an unpunctuated line above a capitalized sentence defers to the reply.
        unpunct = "— Did you read “The Times”\nAnn closed the door."
        self.assertTrue(_passes_step_one(unpunct, _rows(("N", unpunct))))
        self.assertTrue(_passes_step_one(unpunct, _rows(("S", "Did you read “The Times”"), ("N", "Ann closed the door."))))

    @given(st.sampled_from(("Stop.", "No.", "Go on.", "Wait here.", "Stay back.", "The room went dark.")),
           st.sampled_from(("Paul.", "Paul said.", "Nora whispered.")),
           st.sampled_from((("“", "”"), ("«", "»"))))
    @example("Wait here.", "Paul.", ("“", "”"))
    @example("Stop.", "Paul said.", ("“", "”"))
    @example("Go on.", "Paul.", ("“", "”"))
    @example("No.", "Paul said.", ("“", "”"))
    def test_a_stopped_line_before_its_own_quotation_keeps_the_speech_roles(self, lead, tail, marks):
        from fastapi import HTTPException
        from routers import script

        source = f"— {lead} {marks[0]}Go,{marks[1]} {tail}"
        params = _auto_params()
        truth = _rows(("N", f"— {lead}"), ("S", "Go,"), ("N", tail))
        wrong = _rows(("S", source))
        labels = []
        self.assertEqual(truth, tp.segment_chunk_adaptively(
            _stub_client([wrong]), "stub", source, params, resolution_sink=labels))
        self.assertEqual(["quote_presegmented"], labels)
        self.assertFalse(_passes_step_one(source, wrong))
        records = [{"text": source}]
        spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        checkpoint = dict(stage="segment", chunks_done=1, segmented=truth, resolutions=labels)
        self.assertIsNone(script._get_verified_checkpoint_cut(checkpoint, records, spec))
        checkpoint["segmented"] = _rows(("S", f"— {lead}"), ("N", "Go,"), ("S", tail))
        with self.assertRaises(HTTPException) as error:
            script._get_verified_checkpoint_cut(checkpoint, records, spec)
        self.assertEqual(409, error.exception.status_code)

    def test_a_stopped_line_beside_a_proven_dash_turn_is_not_certified_as_narration(self):
        """`— ¿Leíste «Emma»? —preguntó Luis.` proves dash dialogue, so the dash above it speaks `Se fue.` too."""
        for stopped, tag, proof, proof_tag in (
                ("Wait here. “Go,”", "said Tom.", "Did you read “Emma” yet?", "asked Ann."),
                ("Se fue. «Vete»,", "dijo Ana.", "¿Leíste «Emma»?", "—preguntó Luis."),
                ("Il est parti. « Va ! »", "dit Paul.", "J’ai lu « Emma » hier,", "dit Luc."),
                ("Он ушёл. «Иди!»", "сказал Иван.", "Я читал «Чайку» вчера,", "— сказал Олег.")):
            turns = ((stopped, tag), (proof, proof_tag))
            for order in (turns, turns[::-1]):
                source = "\n".join(f"— {speech} {clause}" for speech, clause in order)
                truth = _rows(*[row for speech, clause in order for row in (("S", speech), ("N", clause.lstrip("— ")))])
                with self.subTest(source=source):
                    params, labels = _auto_params(), []
                    kept = tp.segment_chunk_adaptively(
                        _stub_client([truth]), "stub", source, params, resolution_sink=labels)
                    self.assertEqual(["clean"], labels)
                    # The worker can trim a quote mark at the edge of a row.
                    self.assertEqual([row["type"] for row in truth], [row["type"] for row in kept])
                    for rows in (truth, kept):
                        self.assertTrue(_resumes(source, rows, params, "clean"))

    def test_abbreviations_before_a_quote_stay_inside_the_dash_turn(self):
        for source in ("— Dr. “Go,” Paul.", "— Mr. “Go,” Paul.", "— A. “Go,” Paul.",
                       "— The sign read No. “Go,” Paul."):
            with self.subTest(source=source):
                parts, _, _, _, nested = ds.get_dash_line_reading(source, 1, len(source))
                self.assertEqual([("SPOKEN", 2, len(source))], parts)
                self.assertTrue(nested)
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                self.assertIsNone(tp.quote_regions_decision("auto", source, analysis)[1])
                self.assertTrue(_passes_step_one(source, _rows(("S", source[2:]))))

    def test_dash_speech_accepts_closing_dash_on_narrator_tag_and_double_dash_prefix(self):
        for source, valid_rows, merged_bad in (
                ("She read “The Gate” aloud.\n— Él gritó «¡Corre!» — dijo Ana — y salió.",
                 (_rows(("N", "She read “The Gate” aloud."), ("S", "Él gritó «¡Corre!»"),
                        ("N", "— dijo Ana —"), ("S", "y salió.")),
                  _rows(("N", "She read “The Gate” aloud."), ("S", "Él gritó «¡Corre!»"),
                        ("N", "dijo Ana —"), ("S", "y salió.")),
                  _rows(("N", "She read “The Gate” aloud."), ("S", "Él gritó «¡Corre!»"),
                        ("N", "— dijo Ana"), ("S", "— y salió."))),
                 _rows(("N", "She read “The Gate” aloud."), ("S", "Él gritó «¡Corre!»"),
                       ("N", "— dijo Ana — y salió."))),
                ("She read “The Gate” aloud.\n—Él gritó «¡Corre!»—dijo Ana—y salió.",
                 (_rows(("N", "She read “The Gate” aloud."), ("S", "Él gritó «¡Corre!»"),
                        ("N", "—dijo Ana—"), ("S", "y salió.")),
                  _rows(("N", "She read “The Gate” aloud."), ("S", "Él gritó «¡Corre!»"),
                        ("N", "dijo Ana—"), ("S", "y salió."))),
                 _rows(("N", "She read “The Gate” aloud."), ("S", "Él gritó «¡Corre!»"),
                       ("N", "—dijo Ana—y salió."))),
                ("She read “The Gate” aloud.\n——Él gritó «¡Corre!» — dijo Ana.",
                 (_rows(("N", "She read “The Gate” aloud."), ("S", "Él gritó «¡Corre!»"), ("N", "dijo Ana.")),
                  _rows(("N", "She read “The Gate” aloud."), ("S", "——Él gritó «¡Corre!»"), ("N", "dijo Ana."))),
                 _rows(("N", "She read “The Gate” aloud. Él gritó «¡Corre!»"), ("N", "dijo Ana.")))):
            analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
            for rows in valid_rows:
                with self.subTest(source=source, rows=rows):
                    report = pq.validate_segment_quality(source, rows, analysis, auto_quote_roles=True)
                    self.assertTrue(report["passed"], report["findings"])
            self.assertFalse(pq.validate_segment_quality(source, merged_bad, analysis, auto_quote_roles=True)["passed"])

    def test_padded_french_title_with_resumed_clause_accepts_truth_and_rejects_inversion(self):
        for source, truth, inverted in (
                ("— Il a lu « Germinal », dit Paul — et il a pleuré.",
                 _rows(("S", "Il a lu « Germinal »,"), ("N", "dit Paul"), ("S", "et il a pleuré.")),
                 _rows(("N", "— Il a lu"), ("S", "Germinal"), ("N", ", dit Paul — et il a pleuré."))),
                ("— Il a lu « Germinal », dit Paul, et il sortit.",
                 _rows(("S", "Il a lu « Germinal »,"), ("N", "dit Paul, et il sortit.")),
                 _rows(("N", "— Il a lu"), ("S", "Germinal"), ("N", ", dit Paul, et il sortit.")))):
            all_n = _rows(("N", source))
            all_s = _rows(("S", source[2:]))
            for mode in ("auto", "lexical", "llm"):
                auto = mode == "auto"
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=auto)
                with self.subTest(source=source, mode=mode):
                    self.assertIsNone(tp.quote_regions_decision(mode, source, analysis)[1])
                    self.assertTrue(pq.validate_segment_quality(source, truth, analysis, auto_quote_roles=auto)["passed"])
                    self.assertFalse(pq.validate_segment_quality(source, inverted, analysis, auto_quote_roles=auto)["passed"])
                    self.assertFalse(pq.validate_segment_quality(source, all_n, analysis, auto_quote_roles=auto)["passed"])
                    self.assertFalse(pq.validate_segment_quality(source, all_s, analysis, auto_quote_roles=auto)["passed"])
            self.assertTrue(pq.validate_segment_quality(source, truth)["passed"])
            self.assertFalse(pq.validate_segment_quality(source, inverted)["passed"])
            self.assertFalse(pq.validate_segment_quality(source, all_s)["passed"])

    def test_spanish_conto_polish_wyjasnil_and_pronoun_tag_after_ellipsis(self):
        for spoken in ("— No, contó hasta tres.", "— Sí, contó una historia.", "— Sí, contó hasta diez.",
                       "— Él contó las monedas.", "— Ana contó una historia.", "— Me contó que vendría."):
            with self.subTest(spoken=spoken):
                self.assertEqual(_rows(("S", spoken[2:])), pq.analyze_outer_quote_regions(spoken)["regions"])
        for source, truth in (
                ("— Me gritó «¡Corre!» — contó Diego.", _turn("Me gritó «¡Corre!»", "contó Diego.")),
                ("— ¡Corre!, contó Diego.", _rows(("S", "¡Corre!,"), ("N", "contó Diego."))),
                ("— ¡Corre!, contó él.", _rows(("S", "¡Corre!,"), ("N", "contó él."))),
                ("—Me gritó «¡Corre!»—contó.", _turn("Me gritó «¡Corre!»", "contó.")),
                ("— Czytał „Lalkę” – wyjaśnił Jan.", _turn("Czytał „Lalkę”", "wyjaśnił Jan.")),
                ("– He yelled “Never again…” she replied.\n— She told me “Go”.",
                 _rows(("S", "He yelled “Never again…”"), ("N", "she replied."), ("S", "She told me “Go”.")))):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                self.assertEqual(truth, analysis["regions"])
                self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", source, analysis)[1])
        for spoken in ("— Tak, wyjaśnił wszystko.", "— Jan wyjaśnił zadanie.", "— On wyjaśnił, że przyjdzie.",
                       "— Wszystko wyjaśnił.", "— Już wyjaśnił.", "— Jan wszystko wyjaśnił.",
                       "— He yelled “Never again…” she replied, laughing.",
                       "— Vi el cartel. «¡Peligro!» Nadie lo leyó."):
            with self.subTest(spoken=spoken):
                self.assertEqual(_rows(("S", spoken[2:])), pq.analyze_outer_quote_regions(spoken)["regions"])


class ContextualDashResumeTests(unittest.TestCase):
    def check_worker_and_resume(self, mode, source, truth, wrong, *, keep_reply=False):
        from fastapi import HTTPException
        from routers import script

        params = _auto_params() if mode == "auto" else _llm_params()
        params.segmentation = mode
        params.quotation_style = ""
        follow = "The lantern was still burning."
        chunks = [source, follow, "Someone had opened the door."]
        analysis = next(pq.iter_chunk_quote_analyses(
            chunks, auto_quote_roles=tp.get_segment_auto_quote_policy(params), style=""))
        labels = []
        saved = tp.segment_chunk_adaptively(
            _stub_client([truth]), "stub", source, params, quote_analysis=analysis, resolution_sink=labels)
        self.assertTrue(saved, (source, mode))
        if keep_reply:
            self.assertEqual(truth, saved)
        # Exercise the earlier completed chunk in a checkpoint both with and
        # without row counts, while a third chunk remains to be processed.
        records = [{"text": chunk} for chunk in chunks]
        spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        following = _rows(("N", follow))
        for counts in (True, False):
            checkpoint = dict(stage="segment", chunks_done=2,
                              segmented=saved + following, resolutions=labels + ["clean"])
            if counts:
                checkpoint["segment_chunk_counts"] = [len(saved), 1]
            self.assertIsNone(script._get_verified_checkpoint_cut(checkpoint, records, spec))
            checkpoint["segmented"] = truth + following
            checkpoint["resolutions"][0] = "clean"
            if counts:
                checkpoint["segment_chunk_counts"][0] = len(truth)
            self.assertIsNone(script._get_verified_checkpoint_cut(checkpoint, records, spec))
            checkpoint["segmented"] = wrong + following
            if counts:
                checkpoint["segment_chunk_counts"][0] = len(wrong)
            with self.assertRaises(HTTPException) as error:
                script._get_verified_checkpoint_cut(checkpoint, records, spec)
            self.assertEqual(409, error.exception.status_code)
        wrong_labels = []
        corrected = tp.segment_chunk_adaptively(
            _stub_client([wrong]), "stub", source, params, quote_analysis=analysis, resolution_sink=wrong_labels)
        self.assertIn(corrected, ([], saved))

    def test_a_padded_quote_and_its_reporting_clause_survive_a_partial_checkpoint(self):
        for dash in ("—", "–", "——", "———", "––", "– —"):
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(dash=dash, mode=mode):
                    source = f"{dash}« Va ! » Tom said.\nThe blue lantern fell."
                    truth = _rows(("N", dash), ("S", "Va !"), ("N", "Tom said.\nThe blue lantern fell."))
                    wrong = [*truth[:2], dict(truth[2], type="SPOKEN")]
                    self.check_worker_and_resume(mode, source, truth, wrong)

    def test_a_tight_mixed_dash_separator_does_not_make_the_tag_speech(self):
        source = "– —“Come now,” – — said Jo.\nThe blue lantern fell."
        truth = _rows(("N", "– —"), ("S", "Come now,"), ("N", "– — said Jo.\nThe blue lantern fell."))
        wrong = [*truth[:2], dict(truth[2], type="SPOKEN")]
        for mode in ("auto", "lexical", "llm"):
            with self.subTest(mode=mode):
                self.check_worker_and_resume(mode, source, truth, wrong)

    def test_a_year_or_exclamation_before_a_quotation_ends_the_first_sentence(self):
        for lead in ("It was 1815.", "Wait here!", "Wait here…"):
            for mode in ("auto", "lexical"):
                with self.subTest(lead=lead, mode=mode):
                    source = f"— {lead} “Go,” Paul said."
                    truth = _rows(("N", f"— {lead}"), ("S", "Go,"), ("N", "Paul said."))
                    wrong = _rows(("S", f"— {lead}"), ("N", "Go,"), ("S", "Paul said."))
                    self.check_worker_and_resume(mode, source, truth, wrong, keep_reply=True)

    def test_deferral_does_not_leave_an_explicit_reporting_clause_spoken(self):
        for source, truth, wrong in (
                ("— The sign read No. “Go,” Paul said.",
                 _rows(("S", "The sign read No. “Go,”"), ("N", "Paul said.")),
                 _rows(("N", "The sign read No."), ("S", "Go,"), ("S", "Paul said."))),
                ("— Wait here. “Go,” Paul said.\n— Did you read “North Steps” yet? asked Ann.",
                 _rows(("S", "Wait here. “Go,”"), ("N", "Paul said."),
                       ("S", "Did you read “North Steps” yet?"), ("N", "asked Ann.")),
                 _rows(("N", "Wait here."), ("S", "Go,"), ("S", "Paul said."),
                       ("S", "Did you read “North Steps” yet?"), ("N", "asked Ann.")))):
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(source=source, mode=mode):
                    self.check_worker_and_resume(mode, source, truth, wrong)

    def test_explicit_russian_credits_preserve_narration_and_the_quoted_names(self):
        for source in (
                "— Финч, «Ворота», издательство «Маяк».",
                "–– Финч, «Ворота», издательский дом «Маяк».",
                "— Стихи под псевдонимом «ночь», она же «тень».",
                "– — Стихи под псевдонимом «Полночь», он же «Тень».",
                "— Роман вышел под псевдонимом «Ночь», она же «Тень»."):
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(source=source, mode=mode):
                    self.check_worker_and_resume(
                        mode, source, _rows(("N", source)), _rows(("S", source)), keep_reply=True)
        for speech in (
                "— Пишу под псевдонимом «Ночь», она же «Тень».",
                "— Купил «Ворота», издательство «Маяк».",
                "— Прочитал «Ворота», издательство «Маяк»."):
            with self.subTest(speech=speech):
                self.assertEqual(_rows(("S", speech[2:])),
                                 pq.analyze_outer_quote_regions(speech, auto_quote_roles=True)["regions"])

    def test_russian_alias_credits_do_not_narrate_a_dialogue_clause(self):
        for lead in ("Сейчас пишу", "Публикуй", "Опубликуйте стихи", "Работает",
                     "Читаю", "Взял", "Писал", "Говорил", "Выступаю", "Работаю",
                     "Печатаюсь", "Пишет", "Пишут", "Беру", "Играю", "Мой друг пишет",
                     "Дождь. Стихи"):
            source = f"— {lead} под псевдонимом «Ночь», она же «Тень»."
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(lead=lead, mode=mode):
                    self.check_worker_and_resume(
                        mode, source, _rows(("S", source)), _rows(("N", source)), keep_reply=True)

    @given(st.sampled_from(("auto", "lexical", "llm")),
           st.sampled_from(("Издаюсь", "Никогда не публиковался", "Сочиняю стихи", "Теперь перевожу романы",
                            "Печатаю стихи", "Печатает стихи", "Печатайся", "Опубликовал стихи",
                            "Выступил", "Работай", "Играй", "Возьми", "Подписываются",
                            "Публикуюсь", "Занимаюсь стихами", "Да. Стихи")))
    @example("auto", "Издаюсь")
    def test_an_unlisted_russian_verb_before_an_alias_stays_spoken(self, mode, lead):
        source = f"— {lead} под псевдонимом «Ночь», она же «Тень»."
        self.check_worker_and_resume(mode, source, _rows(("S", source)), _rows(("N", source)), keep_reply=True)

    @given(st.sampled_from((
        ("—“Go!” Tom said.", (("S", "Go!"), ("N", "Tom said."))),
        ("— «Иди!» Том сказал.", (("S", "Иди!"), ("N", "Том сказал."))),
        ("— Eso es raro, — dijo Ana, — y no me gusta... «Llega tarde», decían.",
         (("S", "Eso es raro,"), ("N", "dijo Ana,"), ("S", "y no me gusta... «Llega tarde», decían."))),
        ("— Regarde ! «\xa0Nana\xa0», — dit Paul.", (("S", "Regarde ! «\xa0Nana\xa0»,"), ("N", "dit Paul."))),
    )), st.sampled_from(("", "He is there — I saw him.", "Он там — я его видел.")), st.booleans())
    @example(("—“Go!” Tom said.", (("S", "Go!"), ("N", "Tom said."))), "He is there — I saw him.", False)
    @example(("— Regarde ! «\xa0Nana\xa0», — dit Paul.", (("S", "Regarde ! «\xa0Nana\xa0»,"), ("N", "dit Paul."))),
             "", False)
    def test_a_pause_dash_in_another_line_does_not_make_the_reporting_clause_speech(self, turn, other, above):
        line, rows = turn
        lines, right = [line], [rows]
        if other:
            lines.insert(0 if above else 1, f"— {other}")
            right.insert(0 if above else 1, (("S", other),))
        truth = _rows(*(row for part in right for row in part))
        clause = next(at for at, row in enumerate(truth) if row["type"] == "NARRATOR")
        wrong = [dict(row, type="SPOKEN") if at == clause else row for at, row in enumerate(truth)]
        for mode in ("auto", "lexical", "llm"):
            with self.subTest(mode=mode):
                self.check_worker_and_resume(mode, "\n".join(lines), truth, wrong, keep_reply=True)

    @given(st.sampled_from(("auto", "lexical", "llm")), st.sampled_from(("Mon père", "Paul", "Ta mère")),
           st.sampled_from(("lui", "hier", "au moins", "qui a tout vu")),
           st.sampled_from(("a dit non", "a dit la vérité", "a demandé pardon", "avait déclaré forfait",
                            "a répondu la première", "a remarqué Paul", "ont ajouté du sel")),
           st.sampled_from(("", "\n— Tais-toi, dit Anne.")))
    @example("auto", "Mon père", "lui", "a dit non", "")
    @example("llm", "Mon père", "lui", "a dit non", "")
    @example("auto", "Paul", "hier", "a demandé pardon", "\n— Tais-toi, dit Anne.")
    def test_a_french_perfect_in_an_unquoted_line_stays_speech(self, mode, subject, aside, words, below):
        line = f"{subject}, {aside}, {words}."
        rest = (("S", "Tais-toi,"), ("N", "dit Anne.")) if below else ()
        self.check_worker_and_resume(
            mode, f"— {line}{below}", _rows(("S", line), *rest),
            _rows(("N", line), *rest), keep_reply=True)

    def test_a_title_can_be_the_subject_of_a_french_perfect(self):
        for words in ("a déclaré la guerre à l’ennui.", "a répondu à ma question.", "avait conclu la soirée."):
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(words=words, mode=mode):
                    source = f"— « Au feu ! » {words}"
                    self.assertNotEqual("quote_presegmented", tp.quote_regions_decision(
                        mode, source, pq.analyze_outer_quote_regions(source, auto_quote_roles=mode == "auto"))[1])
                    self.assertTrue(_passes_step_one(source, _rows(("S", f"« Au feu ! » {words}"))))

    def test_a_french_perfect_that_names_no_speaker_stays_with_the_speech(self):
        for line in (
                "« Le Monde » l’a dit.", "« Le Monde » m’a répondu.", "« Les Échos » l’ont répété.",
                "« Stop ! » l’a interrompu.", "« Emma » lui a répondu.",
                "« Au feu ! » Qui a crié ?", "« Au feu ! » Paul a crié ?", "« Au feu ! » On a crié.",
                "« Au feu ! » Personne a répondu.",
                "« Le Monde » a-t-il répondu ?", "« Le Monde » a-t-il répondu à ta lettre ?",
                "« Le Monde » avait-il conclu la vente ?",
                "« Le Monde » a déclaré le professeur persona non grata.",
                "« Les Échos » ont interrompu les débats.",
                "« Le Monde » a interrompu le directeur.", "« Emma » a demandé un médecin.",
                "« Le Monde » a déclaré le roi coupable.", "« Nana » a remarqué la femme du capitaine.",
                "« Les Échos » ont expliqué les causes de la guerre.", "« Les Misérables » ont interrompu les cours.",
                "« Les Débats » avaient répété les mensonges du ministre.",
                "« Les Échos » ont interrompu les élèves dans la classe.",
                "« Au voleur ! » a interrompu le roi.",
                "« Stop ! » ont expliqué les causes de la guerre."):
            for below, rest in (("", ()), ("\n— Tais-toi, dit Anne.", (("S", "Tais-toi,"), ("N", "dit Anne.")))):
                source, truth = f"— {line}{below}", _rows(("S", line), *rest)
                for mode in ("auto", "lexical", "llm"):
                    with self.subTest(source=source, mode=mode):
                        params = _auto_params() if mode == "auto" else _llm_params()
                        params.segmentation = mode
                        analysis = tp.get_segment_analysis(source, params)
                        self.assertNotEqual("quote_presegmented", tp.quote_regions_decision(mode, source, analysis)[1])
                        kept = tp.segment_chunk_adaptively(_stub_client([truth]), "stub", source, params)
                        self.assertEqual([row["type"] for row in truth], [row["type"] for row in kept])

    @given(st.sampled_from(("Quand j’ai dit « Non », ", "Quand j’ai crié « Au feu ! », ", "Après « Bonjour », ")),
           st.sampled_from(("il a crié", "elle a continué", "Paul a répondu", "les voisins ont crié")),
           st.sampled_from((".", ", et je suis parti.")), st.sampled_from(("auto", "lexical", "llm")))
    @example("Quand j’ai dit « Non », ", "il a crié", ".", "auto")
    @example("Quand j’ai dit « Non », ", "il a crié", ", et je suis parti.", "llm")
    def test_a_quotation_inside_a_french_sentence_has_no_clause_of_its_own(self, lead, words, last, mode):
        source = f"— {lead}{words}{last}"
        parts, _ = ds.split_dash_line(source, 1, len(source))
        self.assertEqual([("SPOKEN", 2, len(source))], parts)
        params = _auto_params() if mode == "auto" else _llm_params()
        params.segmentation = mode
        wrong = _rows(("S", lead.strip()), ("N", f"{words}{last}"))
        self.assertFalse(tp.segment_chunk_adaptively(_stub_client([wrong]), "stub", source, params))

    @given(st.sampled_from((
               ("“", "”", "Halt!", ("Tom said.", "said Tom."), "Run!",
                ("she teased.", "she said.", "and he ran.", "Ann laughed.", "He left."), "Now!"),
               ("«\xa0", "\xa0»", "Va\xa0!", ("Paul a dit.", "dit Paul."), "Cours\xa0!",
                ("supplia-t-elle.", "dit-elle.", "et il partit.", "Il partit."), "Vite\xa0!"),
               ("«", "»", "Иди!", ("Он сказал.", "сказал он."), "Беги!",
                ("взмолилась она.", "сказала она.", "и он ушёл.", "Он ушёл."), "Скорее!"),
               ("„", "“", "Halt!", ("Tom sagte.", "sagte Tom."), "Lauf!",
                ("flehte sie.", "sagte sie.", "und er ging.", "Er ging."), "Jetzt!"),
               ("«", "»", "Alt!", ("Marco disse.", "disse Marco."), "Corri!",
                ("supplicò lei.", "disse lei.", "e andò via.", "Andò via."), "Subito!"))),
           st.integers(0, 1), st.integers(0, 4), st.integers(0, 2), st.sampled_from(("auto", "lexical", "llm")))
    @example(("“", "”", "Halt!", ("Tom said.",), "Run!", ("she teased.",), "Now!"), 0, 0, 0, "auto")
    @example(("“", "”", "Halt.", ("said Tom.",), "Run!", ("she teased.",), "Now!"), 0, 0, 1, "llm")
    def test_each_later_quotation_with_its_own_stop_is_speech(self, turn, tag, clause, more, mode):
        opener, closer, first, tags, again, clauses, last = turn
        tag, clause = tags[tag % len(tags)], clauses[clause % len(clauses)]
        source = (f"— {opener}{first}{closer} {tag} {opener}{again}{closer} {clause}"
                  + f" {opener}{last}{closer} {clause}" * more)
        truth = _rows(("S", first), ("N", tag), ("S", again), ("N", clause), *(("S", last), ("N", clause)) * more)
        wrong = _rows(("S", first), ("N", source[source.index(tag):]))
        self.check_worker_and_resume(mode, source, truth, wrong)
        if mode == "auto":
            self.assertEqual(["quote_presegmented"], tp.get_step1_quote_resolutions([source], _auto_params()))

    def test_sign_after_a_spoken_quote_survives_the_worker_and_resume(self):
        source = "— “Go!” said Jo. “Welcome!” read the sign."
        for mode in ("auto", "lexical", "quotes", "llm"):
            with self.subTest(mode=mode):
                first = "“Go!”" if mode == "quotes" else "Go!"
                truth = _rows(("S", first), ("N", "said Jo. “Welcome!” read the sign."))
                wrong = _rows(("S", first), ("N", "said Jo."), ("S", "Welcome!"), ("N", "read the sign."))
                self.check_worker_and_resume(mode, source, truth, wrong)

    def test_comma_tail_accepts_narration_and_resumes_an_earlier_marks_split(self):
        from fastapi import HTTPException
        from routers import script
        from tests.test_dash_tag_tails import _COMMA_TAGS

        for opening, tag, tail in _COMMA_TAGS:
            source = f"— {opening} {tag} {tail}"
            old = _rows(("S", opening), ("N", tag), ("S", tail))
            narrated = _turn(opening, f"{tag} {tail}")
            for mode in ("auto", "lexical"):
                with self.subTest(source=source, mode=mode):
                    self.check_worker_and_resume(mode, source, narrated, _rows(("S", source[2:])), keep_reply=True)
                    params = _auto_params()
                    params.segmentation = mode
                    params.quotation_style = ""
                    records = [{"text": chunk} for chunk in (source, "A bell rang.", "It was noon.")]
                    spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                                **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
                    for counted in (True, False):
                        checkpoint = dict(stage="segment", chunks_done=2, resolutions=["quote_presegmented", "clean"],
                                          segmented=old + _rows(("N", "A bell rang.")))
                        if counted:
                            checkpoint["segment_chunk_counts"] = [3, 1]
                        self.assertIsNone(script._get_verified_checkpoint_cut(checkpoint, records, spec))
                        checkpoint["segmented"][1] = dict(old[1], type="SPOKEN")
                        with self.assertRaises(HTTPException) as error:
                            script._get_verified_checkpoint_cut(checkpoint, records, spec)
                        self.assertEqual(409, error.exception.status_code)

    def test_nested_title_in_comma_tail_stays_narrated_across_modes(self):
        source = "— Yes, he said, reading “Emma.”"
        truth = _turn("Yes,", "he said, reading “Emma.”")
        wrong = _rows(("S", "Yes, he said,"), ("N", "reading “Emma.”"))
        for mode in ("auto", "lexical", "llm"):
            with self.subTest(mode=mode):
                self.check_worker_and_resume(mode, source, truth, wrong, keep_reply=True)

    def test_an_inscription_after_a_reporting_clause_stays_narrated(self):
        for sentence in ('“Keep out!” was painted on the wall.', '“Look out!” is the book’s title.',
                         '“Time’s up.” became the school motto.'):
            for ending in ("", ' “Turn around!”'):
                source = f'— “Halt!” Tom said. {sentence}{ending}'
                quote, predicate = sentence.split("” ", 1)
                for mode in ("auto", "lexical", "quotes", "llm"):
                    with self.subTest(source=source, mode=mode):
                        first = "“Halt!”" if mode == "quotes" else "Halt!"
                        resumed = "“Turn around!”" if mode == "quotes" else "Turn around!"
                        tail = (("S", resumed),) if ending else ()
                        truth = _rows(("S", first), ("N", f"Tom said. {sentence}"), *tail)
                        wrong = _rows(("S", first), ("N", "Tom said."), ("S", quote[1:]), ("N", predicate), *tail)
                        self.check_worker_and_resume(mode, source, truth, wrong)

    def test_a_quotation_that_fits_a_sign_and_a_voice_is_left_to_the_reply(self):
        for first, tag, quote, clause in (
                ("“Go!”", "said Jo.", "“Never!”", "were the last words of the captain."),
                ("“Go!”", "said Jo.", "“Never!”", "were his last words on earth."),
                ("“Go!”", "said Jo.", "“Forward!”", "was the sign for the attack."),
                ("“Go!”", "said Jo.", "“Never!”", "became the cry of the crowd."),
                ("“Go!”", "said Jo.", "“Never!”", "hung on her lips."),
                ("“Halt!”", "Tom said.", "“Come back!”", "had faded into the distance."),
                ("“Halt!”", "Tom said.", "“Keep out.”", "hung above the gate."),
                ("“Stop!”", "Ada said.", "“Keep clear!”", "was still visible above the gate."),
                ("“Stop!”", "Ada said.", "“Keep clear!”", "was above the locked door."),
                ("“Stop!”", "Ada said.", "“Keep clear!”", "was glowing red above the door."),
                ("“Stop!”", "Ada said.", "“Keep clear!”", "was spelled out in red letters."),
                ("“Stop!”", "Ada said.", "“Keep clear!”", "had been visible above the gate."),
                ("« Partez ! »", "dit Paul.", "« Jamais ! »", "étaient les derniers mots du roi.")):
            for ending in ("", f" {first}"):
                source = f"— {first} {tag} {quote} {clause}{ending}"
                tail = [("S", first)] if ending else []
                voiced = _rows(("S", first), ("N", tag), ("S", quote), ("N", clause), *tail)
                narrated = _rows(("S", first), ("N", f"{tag} {quote} {clause}"), *tail)
                for mode in ("auto", "lexical", "llm"):
                    with self.subTest(source=source, mode=mode):
                        params = _auto_params() if mode == "auto" else _llm_params()
                        params.segmentation = mode
                        analysis = tp.get_segment_analysis(source, params)
                        self.assertIsNone(tp.quote_regions_decision(mode, source, analysis)[0])
                        kept = tp.segment_chunk_adaptively(_stub_client([voiced]), "stub", source, params)
                        self.assertEqual([(row["type"], row["text"].strip("“”«» ")) for row in voiced],
                                         [(row["type"], row["text"].strip("“”«» ")) for row in kept])
                        for rows in (voiced, narrated):
                            self.assertTrue(pq.is_completed_prefix_matching(
                                rows, [source], 1, auto_quote_roles=tp.get_segment_auto_quote_policy(params), segment_controls=params,
                                quote_resolutions=tp.get_step1_quote_resolutions([source], params), resolutions=["clean"],
                                segment_chunk_counts=[len(rows)]))

    def test_words_behind_the_tag_of_a_later_quotation_stay_narrated(self):
        for first, tag, quote, clause, rest in (
                ("“Go!”", "said Jo.", "“Who is that man?”", "said he,", "looking sternly at Pierre."),
                ("“Thank you,”", "answered the porter.", "“It’s late,”", "she said,", "when she had gone through the doorway."),
                ("« Partez ! »", "dit Paul.", "« Restez ! »", "dit-il,", "en regardant la porte."),
                ("«Иди!»", "сказал Пётр.", "«Стой!»", "крикнул он,", "глядя на дверь."),
                ("«¡Vete!»", "dijo Juan.", "«¡Nunca!»", "gritó la madre,", "que estaba con la boca abierta.")):
            source = f"— {first} {tag} {quote} {clause} {rest}"
            truth = _rows(("S", first), ("N", tag), ("S", quote), ("N", f"{clause} {rest}"))
            wrong = _rows(("S", first), ("N", tag), ("S", quote), ("N", clause), ("S", rest))
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(source=source, mode=mode):
                    params = _auto_params() if mode == "auto" else _llm_params()
                    params.segmentation = mode
                    if mode != "llm":
                        self.assertEqual(["quote_presegmented"], tp.get_step1_quote_resolutions([source], params))
                        self.assertEqual(truth, tp.segment_chunk_adaptively(_stub_client([wrong]), "stub", source, params))
                    self.check_worker_and_resume(mode, source, truth, wrong)

    def test_a_typographic_space_behind_a_dash_reads_like_a_plain_one(self):
        # Russian Wikisource prints `—\u2007Не думаю,\u202f—\u2009ответил он.`
        for lines in (
                [("—_Не думаю,\u202f—~", "S", "Не думаю,", "ответил Бернет."), ("—_Хорошо, идите.", "S", "Хорошо, идите.", "")],
                [("—_Je ne crois pas, ", "S", "Je ne crois pas,", "dit Paul."), ("—_Allez-y.", "S", "Allez-y.", "")],
                [("—_Повтори: «Стрекоза!»\u202f—~", "S", "Повтори: «Стрекоза!»", "сказала Гусеница.")],
                [("—_«Стой!»\u202f—~", "S", "«Стой!»", "крикнул он."), ("—_Хорошо, идите.", "S", "Хорошо, идите.", "")]):
            rows = [row for _, role, speech, tag in lines for row in ((role, speech), ("N", tag)) if row[1]]
            truth = _rows(*rows)
            swapped = _rows(*(("N" if role == "S" else "S", text) for role, text in rows))
            for space, mode in itertools.product(" \u2002\u2003\u2007\u2009\u200a", ("auto", "lexical", "llm")):
                source = "\n".join(line + tag for line, _, _, tag in lines).replace("_", space).replace("~", space)
                with self.subTest(source=source, mode=mode):
                    params = _auto_params() if mode == "auto" else _llm_params()
                    params.segmentation = mode
                    if mode != "llm":
                        self.assertEqual(["quote_presegmented"], tp.get_step1_quote_resolutions([source], params))
                    self.check_worker_and_resume(mode, source, truth, swapped)

    def test_words_outside_a_quoted_speech_are_left_to_the_reply_when_unsettled(self):
        for source, truth in (
                # A later dash can go on with the narration or with the speech.
                ("— “Go!” said Jo. “Now!” — he shouted — and the door closed.",
                 _rows(("S", "“Go!”"), ("N", "said Jo."), ("S", "“Now!”"), ("N", "he shouted — and the door closed."))),
                ("—«¡Ahora, ahora!»—gritó Mesía—; y volvió atrás furioso.",
                 _rows(("S", "«¡Ahora, ahora!»"), ("N", "gritó Mesía—; y volvió atrás furioso."))),
                ("—«Cosas de ese»—respondía—aludiendo a su marido.",
                 _rows(("S", "«Cosas de ese»"), ("N", "respondía—aludiendo a su marido."))),
                # The tag reports the later quotation alone.
                ("— “I know—” She paused in the doorway. “Let us go down!” she murmured.",
                 _rows(("S", "“I know—”"), ("N", "She paused in the doorway."), ("S", "“Let us go down!”"), ("N", "she murmured."))),
                ("— «Adoraban la cebolla». «¡Risum teneatis!» repetía encarándose con el perro, que estaba en el altar.",
                 _rows(("S", "«Adoraban la cebolla»."), ("S", "«¡Risum teneatis!»"),
                       ("N", "repetía encarándose con el perro, que estaba en el altar.")))):
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(source=source, mode=mode):
                    params = _auto_params() if mode == "auto" else _llm_params()
                    params.segmentation = mode
                    analysis = tp.get_segment_analysis(source, params)
                    self.assertIsNone(tp.quote_regions_decision(mode, source, analysis)[0])
                    kept = tp.segment_chunk_adaptively(_stub_client([truth]), "stub", source, params)
                    self.assertTrue(kept)
                    self.assertEqual([row["type"] for row in truth], [row["type"] for row in kept])

    def test_a_french_plural_nominal_title_defers_while_plural_speakers_certify(self):
        for source in (
                "— « Les Échos ! » ont murmuré les noms des témoins.",
                "— « Les Messagers ! » ont crié les noms des disparus."):
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(source=source, mode=mode):
                    params = _auto_params() if mode == "auto" else _llm_params()
                    params.segmentation = mode
                    analysis = tp.get_segment_analysis(source, params)
                    self.assertIsNone(tp.quote_regions_decision(mode, source, analysis)[0])
        source = "— « Taisez-vous ! » ont crié les étudiants."
        self.assertEqual(["quote_presegmented"], tp.get_step1_quote_resolutions([source], _auto_params()))

    def test_a_later_dash_behind_an_inscription_keeps_the_inscription_and_accepts_the_tail(self):
        for source, truth, wrong in (
                ("— “Stop!” Ada said. “Keep clear!” was painted on the gate — by my father.",
                 _rows(("S", "“Stop!”"), ("N", "Ada said. “Keep clear!” was painted on the gate — by my father.")),
                 _rows(("S", "“Stop!”"), ("N", "Ada said."), ("S", "“Keep clear!”"),
                       ("N", "was painted on the gate — by my father."))),
                ("— “Stop!” Ada said. “Keep clear!” was painted on the gate. — Run!",
                 _rows(("S", "“Stop!”"), ("N", "Ada said. “Keep clear!” was painted on the gate."), ("S", "Run!")),
                 _rows(("S", "“Stop!”"), ("N", "Ada said."), ("S", "“Keep clear!”"),
                       ("N", "was painted on the gate."), ("S", "Run!")))):
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(source=source, mode=mode):
                    params = _auto_params() if mode == "auto" else _llm_params()
                    params.segmentation = mode
                    saved = tp.segment_chunk_adaptively(_stub_client([truth]), "stub", source, params)
                    self.assertTrue(saved, (source, mode))
                    self.assertEqual([r["type"] for r in truth], [r["type"] for r in saved])
                    if mode == "llm":
                        self.assertFalse(tp.segment_chunk_adaptively(_stub_client([wrong]), "stub", source, params))

    def test_a_reply_before_was_stays_spoken_after_a_reporting_clause(self):
        for first, tag, quote, clause, last in (
                ("“Go!”", "said Jo.", "“Never!”", "was the reply.", None),
                ("“Go!”", "Tom said.", "“No,”", "was all she said.", None),
                ("“Go!”", "said Jo.", "“Never.”", "had been her last word.", None),
                ("“Go!”", "said Jo.", "“Fire!”", "was shouted from the deck.", "“Run!”"),
                ("“Go!”", "said Jo.", "“No!”", "was her written reply.", "“Run!”"),
                ("“Go!”", "said Jo.", "“Never!”", "became the reply.", None),
                ("“Go!”", "said Jo.", "“Never!”", "became her reply.", None),
                ("“Go!”", "said Jo.", "“Yes!”", "became his answer.", None),
                ("“Go!”", "said Jo.", "“Never!”", "became her answer.", None),
                ("« Partez ! »", "dit Paul.", "« Jamais ! »", "était sa seule réponse.", None)):
            source = " ".join(("—", first, tag, quote, clause, *([last] if last else [])))
            tail = [("S", last)] if last else []
            truth = _rows(("S", first), ("N", tag), ("S", quote), ("N", clause), *tail)
            wrong = _rows(("S", first), ("N", f"{tag} {quote} {clause}"), *tail)
            for mode in ("auto", "lexical"):
                with self.subTest(source=source, mode=mode):
                    params = _auto_params() if mode == "auto" else _llm_params()
                    params.segmentation = mode
                    self.assertEqual(["quote_presegmented"], tp.get_step1_quote_resolutions([source], params))
                    self.assertEqual(truth, tp.segment_chunk_adaptively(_stub_client([wrong]), "stub", source, params))
            if first.startswith("“"):
                with self.subTest(source=source, mode="llm"):
                    self.check_worker_and_resume("llm", source, truth, wrong)

    def test_many_quoted_subjects_are_read_in_linear_time(self):
        row = "“No!” was painted there. "
        for count in (3, 40):
            line = f"“Go!” Tom said. {row * count}“Now!”"
            parts, ambiguous, _, _, _ = pq._get_dash_line_reading(line, 0, len(line))
            self.assertFalse(ambiguous)
            self.assertEqual(["“Go!”", f"Tom said. {row * count}".strip(), "“Now!”"], [line[a:b] for _, a, b in parts])

        read = []
        pattern = aisha_dash_dialogue._DASH_WORK_TITLE_LEAD

        class Lead:
            def search(self, text, start=0, end=None):
                read.append((len(text) if end is None else end) - start)
                return pattern.search(text, start, len(text) if end is None else end)

        with mock.patch.object(aisha_dash_dialogue, "_DASH_WORK_TITLE_LEAD", Lead()):
            pq._get_dash_line_reading(line, 0, len(line))
        self.assertLess(sum(read), 3 * len(line))

    def test_later_words_after_was_are_left_to_the_reply(self):
        for clause in ("Tom said. “Emma” was his book.", "Tom said. “No” was the reply.",
                       "Tom said. “Keep out!” was painted there. — Run!", "said Tom. “Keep out!” was painted there — run!"):
            source = f"— “Halt!” {clause}"
            for mode in ("auto", "lexical"):
                with self.subTest(source=source, mode=mode):
                    params = _auto_params() if mode == "auto" else _llm_params()
                    params.segmentation = mode
                    analysis = tp.get_segment_analysis(source, params)
                    self.assertIsNone(tp.quote_regions_decision(mode, source, analysis)[0])

    def test_an_unstopped_french_quotation_can_be_the_subject_of_a_perfect(self):
        for line in ("« Le Monde » a déclaré le professeur persona non grata.",
                     "« Le Monde » a interrompu le professeur.",
                     "« Les Échos » ont interrompu les débats.",
                     "« Le Monde » a dit le docteur.",
                     "« Le Monde » a interrompu Paul.",
                     "« Le Monde » a demandé Paul.",
                     "« Les Échos » ont interrompu Paul.",
                     "« Le Figaro » a répondu Paul.",
                     "« Le Monde » a déclaré Paul coupable.",
                     "« Le Monde » a repris Paul."):
            source = f"— {line}"
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(source=source, mode=mode):
                    params = _auto_params() if mode == "auto" else _llm_params()
                    params.segmentation = mode
                    analysis = tp.get_segment_analysis(source, params)
                    self.assertIsNone(tp.quote_regions_decision(mode, source, analysis)[1])
                    kept = tp.segment_chunk_adaptively(
                        _stub_client([_rows(("S", line))]), "stub", source, params, quote_analysis=analysis)
                    # The deferred Auto reply can omit its opening mark, as it did on Fix 19.
                    self.assertEqual(1, len(kept))
                    self.assertEqual("SPOKEN", kept[0]["type"])
                    self.assertEqual(line.lstrip("« "), kept[0]["text"].lstrip("« "))

    def test_a_russian_pseudonym_addressed_to_the_listener_stays_spoken(self):
        for lead in ("Твой роман вышел", "Твой первый роман был напечатан"):
            line = f"{lead} под псевдонимом «Ночь», она же «Тень»."
            for mode in ("auto", "lexical", "quotes", "llm"):
                with self.subTest(line=line, mode=mode):
                    self.check_worker_and_resume(mode, f"— {line}", _rows(("S", line)),
                                                 _rows(("N", line)), keep_reply=True)

    def test_a_later_quotation_without_a_stop_is_left_to_the_reply(self):
        source = "— “Halt!” Tom said. “Emma” fell from his hand."
        clause = "Tom said. “Emma” fell from his hand."
        self.assertNotEqual(["quote_presegmented"], tp.get_step1_quote_resolutions([source], _auto_params()))
        self.assertTrue(_passes_step_one(source, _rows(("S", "Halt!"), ("N", clause))))
        self.assertTrue(_passes_step_one(source, _rows(
            ("S", "Halt!"), ("N", "Tom said."), ("S", "Emma"), ("N", "fell from his hand."))))

    @given(st.sampled_from((("— ", " — "), ("—", "—"), ("– ", " – "))),
           st.sampled_from((
               ("“", "”", "Come,", "said Jo,", "stay,", "she added,", "here."),
               ("“", "”", "Come,", "said Jo,", "stay,", "she teased,", "here."),
               ("«", "»", "Vete,", "dijo Ana,", "ya,", "añadió ella,", "ahora."),
               ("„", "“", "Geh,", "sagte Paul,", "schnell,", "fügte er hinzu,", "jetzt."))),
           st.integers(1, 3))
    @example(("— ", " — "), ("“", "”", "Come,", "said Jo,", "stay,", "she added,", "here."), 1)
    def test_each_later_quotation_with_a_comma_clause_is_speech(self, dashes, turn, middle):
        (lead, dash), (opener, closer, first, tag, again, clause, last) = dashes, turn
        source = (f"{lead}{opener}{first}{closer}{dash}{tag} "
                  + f"{opener}{again}{closer} {clause} " * middle + f"{opener}{last}{closer}")
        truth = _rows(("S", first), ("N", tag), *(("S", again), ("N", clause)) * middle, ("S", last))
        narrated = source.split(tag, 1)[1].strip()
        for mode in ("auto", "lexical", "llm"):
            with self.subTest(mode=mode):
                self.check_worker_and_resume(mode, source, truth, _rows(("S", first), ("N", f"{tag} {narrated}")))
        self.assertEqual(["quote_presegmented"], tp.get_step1_quote_resolutions([source], _auto_params()))

    def test_a_clause_behind_the_last_quotation_is_narration(self):
        for source, first, clause, second, last in (
                ("— “Come,” — said Jo, “stay,” she added.", "Come,", "said Jo,", "stay,", "she added."),
                ("— “Go!” said Tom. “And hurry!” He left.", "Go!", "said Tom.", "And hurry!", "He left."),
                ("— «Иди!» сказал он. «И живо!» Он ушёл.", "Иди!", "сказал он.", "И живо!", "Он ушёл.")):
            truth = _rows(("S", first), ("N", clause), ("S", second), ("N", last))
            wrong = _rows(("S", first), ("N", source[source.index(clause):]))
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(source=source, mode=mode):
                    self.check_worker_and_resume(mode, source, truth, wrong)

    def test_speech_resumes_behind_a_clause_that_holds_a_title(self):
        for source, first, clause, second in (
                ("— Go, — said Tom, “Emma” in hand, — and stay away.", "Go,", "said Tom, “Emma” in hand,", "and stay away."),
                ("— Иди, — сказал он, «Чайку» закрывая, — и молчи.", "Иди,", "сказал он, «Чайку» закрывая,", "и молчи.")):
            truth = _rows(("S", first), ("N", clause), ("S", second))
            wrong = _rows(("S", first), ("N", f"{clause} — {second}"))
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(source=source, mode=mode):
                    self.check_worker_and_resume(mode, source, truth, wrong)

    def test_a_title_in_the_narrators_clause_keeps_the_role_of_the_reply(self):
        for source, speech, clause in (
                ("— «Иди», — сказал он, открыв «Чайку».", "Иди", "сказал он, открыв «Чайку»."),
                ("— «Иди», — сказал он, открыв книгу: «Чайка».", "Иди", "сказал он, открыв книгу: «Чайка»."),
                ("— “Go,” — said Tom, reading “Emma” aloud.", "Go,", "said Tom, reading “Emma” aloud."),
                ("— Go, — said Tom, reading “Emma” aloud.", "Go,", "said Tom, reading “Emma” aloud."),
                ("—Vete —dijo Ana, leyendo «Emma».", "Vete", "dijo Ana, leyendo «Emma».")):
            with self.subTest(source=source):
                truth = _turn(speech, clause)
                wrong = [dict(truth[0], type="NARRATOR"), dict(truth[1], type="SPOKEN")]
                self.check_worker_and_resume("auto", source, truth, wrong, keep_reply=True)

    def test_a_reply_can_pass_where_the_marks_settle_a_title_in_the_clause(self):
        source = "— «\xa0Va\xa0», — dit Paul en ouvrant «\xa0Germinal\xa0»."
        truth = _turn("Va", "dit Paul en ouvrant «\xa0Germinal\xa0».")
        wrong = [dict(truth[0], type="NARRATOR"), dict(truth[1], type="SPOKEN")]
        self.check_worker_and_resume("llm", source, truth, wrong, keep_reply=True)

    def test_a_credit_without_a_stop_does_not_change_the_line_below_it(self):
        credit = "— Финч, «Ворота», издательство «Маяк»"
        for below in ("Она читала «Чайку» вслух.", "Она открыла «Чайку», и всё стихло.", "Было темно."):
            source = f"{credit}\n{below}"
            wrong = _rows(("S", credit), ("N", below))
            for truth in (_rows(("N", credit), ("N", below)), _rows(("N", source))):
                with self.subTest(below=below, rows=len(truth)):
                    self.check_worker_and_resume("auto", source, truth, wrong, keep_reply=len(truth) == 2)

    @given(st.sampled_from(("«Va%s»", "« Va%s »", "“Va%s”")), st.sampled_from(("!", "?", "…", "...", "!..", ".", "")),
           st.sampled_from(("dit Paul.", "Tom said.", "said Tom.", "сказал он.")), st.sampled_from(("—", "– —")))
    @example("“Va%s”", "!", "Tom said.", "—")
    @example("«Va%s»", "!..", "сказал он.", "—")
    @example("« Va%s »", "…", "Tom said.", "—")
    def test_the_clause_behind_a_quotation_that_opens_the_turn_is_never_speech(self, marks, stop, tag, dash):
        source = f"{dash}{marks % stop} {tag}"
        wrong = _rows(("S", f"Va{stop}"), ("S", tag))
        for params in (_auto_params(), _llm_params()):
            self.assertFalse(pq.get_segment_chunk_quality(
                source, wrong, tp.get_segment_analysis(source, params), params)["passed"], source)
            self.assertFalse(_resumes(source, wrong, params, "clean"), source)

    def test_a_tight_dash_behind_a_padded_quotation_begins_the_tag(self):
        for dash in ("—", "——", "– —"):
            for lead, speech in (("Il est parti. ", "Va !"), ("Il est parti. ", "Va"), ("", "Va !")):
                source = f"{dash}{lead}« {speech} »{dash}dit Paul."
                truth = _rows(("N", f"{dash}{lead}".strip()), ("S", speech), ("N", f"{dash}dit Paul."))
                wrong = _rows(("S", f"{lead}« {speech} »"), ("S", "dit Paul."))
                for mode in ("auto", "lexical"):
                    with self.subTest(source=source, mode=mode):
                        self.check_worker_and_resume(mode, source, truth, wrong)

    def test_a_turn_with_its_own_clause_goes_on_behind_a_stop(self):
        for stop in (".", "!", "?", "…", "...", "!..", "?.."):
            words = f"y no me gusta{stop} «Llega tarde», decían. Luego callaron."
            source = f"—Eso es raro —dijo Ana—, {words}"
            truth = _rows(("S", "Eso es raro"), ("N", "dijo Ana"), ("S", words))
            wrong = _rows(("S", "Eso es raro"), ("S", "dijo Ana"), ("S", words))
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(stop=stop, mode=mode):
                    self.check_worker_and_resume(mode, source, truth, wrong, keep_reply=True)

    def test_a_refused_save_without_counts_is_not_read_again_for_every_start(self):
        chunks = ["—“Go!” Tom said."] * 24
        params = _auto_params()
        rows = _rows(("S", "Go!"), ("N", "Tom said.")) * 23 + _rows(("N", "Go!"), ("S", "Tom said."))
        with patch_family(PASS_QUALITY_FAMILY, "get_segment_chunk_quality", wraps=pq.get_segment_chunk_quality) as gate:
            self.assertFalse(pq.is_completed_prefix_matching(
                rows, chunks, len(chunks), auto_quote_roles=tp.get_segment_auto_quote_policy(params),
                segment_controls=params, quote_resolutions=tp.get_step1_quote_resolutions(chunks, params),
                resolutions=["clean"] * len(chunks)))
        self.assertLessEqual(sum(len(call.args[1]) for call in gate.call_args_list), 2 * len(rows))

    def test_mixed_dash_multi_span_turns_keep_second_quote_spoken(self):
        for source, expected in (
                ("– —“Come now,” – — said Jo, “and stay.”",
                 [("SPOKEN", "“Come now,”"), ("NARRATOR", "said Jo,"), ("SPOKEN", "“and stay.”")]),
                ("— “Come now,” — said Jo, “and stay.”",
                 [("SPOKEN", "“Come now,”"), ("NARRATOR", "said Jo,"), ("SPOKEN", "“and stay.”")]),
                ("——“Come now,” —— said Jo, “and stay.”",
                 [("SPOKEN", "“Come now,”"), ("NARRATOR", "said Jo,"), ("SPOKEN", "“and stay.”")]),
                ("– —“Come now,” – — said Jo, “and stay,” – — added Ann, “please.”",
                 [("SPOKEN", "“Come now,”"), ("NARRATOR", "said Jo,"), ("SPOKEN", "“and stay,”"),
                  ("NARRATOR", "added Ann,"), ("SPOKEN", "“please.”")]),
                ("– —« Va ! » – — dit Paul. « Et vite ! »",
                 [("SPOKEN", "« Va ! »"), ("NARRATOR", "dit Paul."), ("SPOKEN", "« Et vite ! »")]),
                ("– —« Va ! » – — dit Paul. « Et vite ! » – — cria Anne. « Non ! »",
                 [("SPOKEN", "« Va ! »"), ("NARRATOR", "dit Paul."), ("SPOKEN", "« Et vite ! »"),
                  ("NARRATOR", "cria Anne."), ("SPOKEN", "« Non ! »")]),
                ("– —« Va ! » – — dit Paul. « Et vite ! »\nIl faisait froid.",
                 [("SPOKEN", "« Va ! »"), ("NARRATOR", "dit Paul."), ("SPOKEN", "« Et vite ! »"),
                  ("NARRATOR", "Il faisait froid.")]),
                ("— « Va ! » dit Paul. « Et vite ! »",
                 [("SPOKEN", "« Va ! »"), ("NARRATOR", "dit Paul."), ("SPOKEN", "« Et vite ! »")]),
                ("— „Geh!“ sagte Paul. „Und schnell!“",
                 [("SPOKEN", "„Geh!“"), ("NARRATOR", "sagte Paul."), ("SPOKEN", "„Und schnell!“")]),
                ("— «¡Corre!» dijo Ana. «Y espera.»",
                 [("SPOKEN", "«¡Corre!»"), ("NARRATOR", "dijo Ana."), ("SPOKEN", "«Y espera.»")]),
                ("— «Иди!» сказал он. «И быстро!»",
                 [("SPOKEN", "«Иди!»"), ("NARRATOR", "сказал он."), ("SPOKEN", "«И быстро!»")]),
                ("— „Idź!” powiedział Jan. „I szybko!”",
                 [("SPOKEN", "„Idź!”"), ("NARRATOR", "powiedział Jan."), ("SPOKEN", "„I szybko!”")]),
                ("— «Vai!» disse Marco. «E presto!»",
                 [("SPOKEN", "«Vai!»"), ("NARRATOR", "disse Marco."), ("SPOKEN", "«E presto!»")]),
                ("— «Vai!» disse Paulo. «E depressa!»",
                 [("SPOKEN", "«Vai!»"), ("NARRATOR", "disse Paulo."), ("SPOKEN", "«E depressa!»")])):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                rows = analysis["regions"]
                self.assertEqual([(r, t) for r, t in expected], [(x["type"], x["text"]) for x in rows])
                self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", source, analysis)[1])
                quotes_rows, quotes_label = tp.quote_regions_decision("quotes", source, analysis)
                self.assertEqual("quote_presegmented", quotes_label)
                want_spoken = sum(1 for r, _ in expected if r == "SPOKEN")
                self.assertEqual(want_spoken, sum(1 for row in quotes_rows if row["type"] == "SPOKEN"))

    def test_nominal_russian_credits_stay_narrated_with_determiners_and_passives(self):
        for source in (
                "— Его стихи под псевдонимом «Ночь», она же «Тень».",
                "— Её роман вышел под псевдонимом «Ночь», она же «Тень».",
                "— Первый роман вышел под псевдонимом «Ночь», она же «Тень».",
                "— Все стихи под псевдонимом «Ночь», она же «Тень».",
                "— Его ранние стихи под псевдонимом «Ночь», она же «Тень».",
                "— Стихи были написаны под псевдонимом «Ночь», она же «Тень».",
                "— Роман был опубликован под псевдонимом «Ночь», она же «Тень».",
                "— Рассказы печатались под псевдонимом «Ночь», они же «Тени».",
                "— Роман вышел под этим псевдонимом «Ночь», она же «Тень».",
                "— Повесть была опубликована под псевдонимом «Ночь», она же «Тень».",
                "— Книга была написана под псевдонимом «Ночь», она же «Тень».",
                "— Поэма была напечатана под псевдонимом «Ночь», она же «Тень».",
                "— Произведение было опубликовано под псевдонимом «Ночь», она же «Тень».",
                "— Стихотворение было напечатано под псевдонимом «Ночь», она же «Тень».",
                "— Повесть была написана под псевдонимом «Ночь», она же «Тень».",
                "— Роман будет опубликован под псевдонимом «Ночь», она же «Тень».",
                "— Его большой роман вышел под псевдонимом «Ночь», она же «Тень».",
                "— Его стихотворения под псевдонимом «Ночь», она же «Тень».",
                "— Все его ранние стихи под псевдонимом «Ночь», она же «Тень».",
                "— Его стихи вышли из печати под псевдонимом «Ночь», она же «Тень».",
                "— Его сборник рассказов вышел под псевдонимом «Ночь», он же «Тень».",
                "— Роман опубликован под псевдонимом «Ночь», она же «Тень».",
                "— Его новые повести вышли под псевдонимом «Ночь», они же «Тени».",
                "— Пьеса была написана под псевдонимом «Ночь», она же «Тень».",
                "— Его поэмы печатались под псевдонимом «Ночь», они же «Тени».",
                "— Иная книга вышла под псевдонимом «Ян», он же «Мартин».",
                "— Такой роман вышел под псевдонимом «Ночь», она же «Тень».",
                "— Произведение было опубликовано под псевдонимом «Ночь», оно же «Тень».",
                "— Стихотворение напечатано под псевдонимом «Ночь», оно же «Тень».",
                "— Произведение издано под псевдонимом «Ночь», оно же «Тень».",
                "— Его стихотворение вышло под псевдонимом «Ночь», оно же «Тень».",
                "— Сказка вышла под псевдонимом «Ночь», она же «Тень».",
                "— Его сказки публиковались под псевдонимом «Ночь», они же «Тени».",
                "— Его сборник сказок вышел под псевдонимом «Ночь», он же «Тень».",
                "— Сборник произведений вышел под псевдонимом «Ночь», он же «Тень».",
                "— Его дневник вышел под псевдонимом «Ночь», он же «Тень».",
                "— Его мемуары вышли под псевдонимом «Ночь», они же «Тени».",
                "— Его эссе публиковались под псевдонимом «Ночь», они же «Тени»."):
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(source=source, mode=mode):
                    self.check_worker_and_resume(
                        mode, source, _rows(("N", source)), _rows(("S", source)), keep_reply=True)

    def test_a_speaker_who_names_a_pseudonym_for_their_own_work_is_speech(self):
        for line in ("Мой роман вышел под псевдонимом «Ночь», она же «Тень».",
                     "Мои стихи печатались под псевдонимом «Ночь», она же «Тень».",
                     "Моя первая книга была издана под псевдонимом «Ночь», она же «Тень».",
                     "Наша книга была написана под этим псевдонимом «Ночь», она же «Тень».",
                     "Моё стихотворение было напечатано под псевдонимом «Ночь», она же «Тень».",
                     "Мое стихотворение было напечатано под псевдонимом «Ночь», она же «Тень».",
                     "Мое первое произведение под псевдонимом «Ночь», она же «Тень».",
                     "Написанный мной роман вышел под псевдонимом «Ночь», она же «Тень».",
                     "Твой роман вышел под псевдонимом «Ночь», она же «Тень».",
                     "Твой большой роман был издан под псевдонимом «Ночь», она же «Тень».",
                     "Твое стихотворение было напечатано под псевдонимом «Ночь», она же «Тень».",
                     "Ваше произведение было издано под псевдонимом «Ночь», она же «Тень».",
                     "Какой роман вышел под псевдонимом «Ночь», она же «Тень».",
                     "Свой роман вышел под псевдонимом «Ночь», она же «Тень»."):
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(line=line, mode=mode):
                    source = f"— {line}"
                    self.check_worker_and_resume(
                        mode, source, _rows(("S", line)), _rows(("N", line)), keep_reply=True)

    def test_period_stopped_and_subject_first_multi_quote_turns(self):
        for source, expected in (
                ("— “Halt!” Tom said. “Run.” Ann cried. “Now!”",
                 [("SPOKEN", "“Halt!”"), ("NARRATOR", "Tom said."), ("SPOKEN", "“Run.”"),
                  ("NARRATOR", "Ann cried."), ("SPOKEN", "“Now!”")]),
                ("— « Va ! » dit Paul. « Et vite. » cria Anne. « Non ! »",
                 [("SPOKEN", "« Va ! »"), ("NARRATOR", "dit Paul."), ("SPOKEN", "« Et vite. »"),
                  ("NARRATOR", "cria Anne."), ("SPOKEN", "« Non ! »")]),
                ("— „Geh!“ sagte Paul. „Und schnell.“ fragte Anna. „Wirklich?“",
                 [("SPOKEN", "„Geh!“"), ("NARRATOR", "sagte Paul."), ("SPOKEN", "„Und schnell.“"),
                  ("NARRATOR", "fragte Anna."), ("SPOKEN", "„Wirklich?“")]),
                ("— «¡Corre!» dijo Ana. «¡Y espera.» añadió Luis. «¡Ahora!»",
                 [("SPOKEN", "«¡Corre!»"), ("NARRATOR", "dijo Ana."), ("SPOKEN", "«¡Y espera.»"),
                  ("NARRATOR", "añadió Luis."), ("SPOKEN", "«¡Ahora!»")]),
                ("— «Иди!» сказал он. «И быстро.» добавила она. «Нет!»",
                 [("SPOKEN", "«Иди!»"), ("NARRATOR", "сказал он."), ("SPOKEN", "«И быстро.»"),
                  ("NARRATOR", "добавила она."), ("SPOKEN", "«Нет!»")]),
                ("— „Idź!” powiedział Jan. „I szybko.” dodała Anna. „Teraz!”",
                 [("SPOKEN", "„Idź!”"), ("NARRATOR", "powiedział Jan."), ("SPOKEN", "„I szybko.”"),
                  ("NARRATOR", "dodała Anna."), ("SPOKEN", "„Teraz!”")]),
                ("— «Vai!» disse Marco. «E presto.» aggiunse Luca. «Ora!»",
                 [("SPOKEN", "«Vai!»"), ("NARRATOR", "disse Marco."), ("SPOKEN", "«E presto.»"),
                  ("NARRATOR", "aggiunse Luca."), ("SPOKEN", "«Ora!»")]),
                ("— «Vai!» disse Paulo. «E depressa.» acrescentou João. «Agora!»",
                 [("SPOKEN", "«Vai!»"), ("NARRATOR", "disse Paulo."), ("SPOKEN", "«E depressa.»"),
                  ("NARRATOR", "acrescentou João."), ("SPOKEN", "«Agora!»")]),
                ("— “Halt!” Tom said. “Run!”",
                 [("SPOKEN", "“Halt!”"), ("NARRATOR", "Tom said."), ("SPOKEN", "“Run!”")]),
                ("— “Halt!” Tom said. “Run!” Ann cried. “Now!”",
                 [("SPOKEN", "“Halt!”"), ("NARRATOR", "Tom said."), ("SPOKEN", "“Run!”"),
                  ("NARRATOR", "Ann cried."), ("SPOKEN", "“Now!”")]),
                ("— “Halt.” said Tom. “Run!”",
                 [("SPOKEN", "“Halt.”"), ("NARRATOR", "said Tom."), ("SPOKEN", "“Run!”")]),
                ("— “Halt!” Tom said. “Run!” cried Ann. “Now!”",
                 [("SPOKEN", "“Halt!”"), ("NARRATOR", "Tom said."), ("SPOKEN", "“Run!”"),
                  ("NARRATOR", "cried Ann."), ("SPOKEN", "“Now!”")]),
                ("— “One!” Tom said. “Two!” Ann added. “Three!” cried Bob. “Four!”",
                 [("SPOKEN", "“One!”"), ("NARRATOR", "Tom said."), ("SPOKEN", "“Two!”"),
                  ("NARRATOR", "Ann added."), ("SPOKEN", "“Three!”"), ("NARRATOR", "cried Bob."),
                  ("SPOKEN", "“Four!”")]),
                ("— “One!” said Tom. “Two!” Ann added. “Three!” cried Bob. “Four!”",
                 [("SPOKEN", "“One!”"), ("NARRATOR", "said Tom."), ("SPOKEN", "“Two!”"),
                  ("NARRATOR", "Ann added."), ("SPOKEN", "“Three!”"), ("NARRATOR", "cried Bob."),
                  ("SPOKEN", "“Four!”")]),
                ("— “Halt!” Tom said. “Run.” she teased. “Now!”",
                 [("SPOKEN", "“Halt!”"), ("NARRATOR", "Tom said."), ("SPOKEN", "“Run.”"),
                  ("NARRATOR", "she teased."), ("SPOKEN", "“Now!”")]),
                ("— “Halt!” Tom said. “Run.” she kept running.",
                 [("SPOKEN", "“Halt!”"), ("NARRATOR", "Tom said."), ("SPOKEN", "“Run.”"),
                  ("NARRATOR", "she kept running.")]),
                ("— “One!” Tom said. “Two.” Ann added. “Three.” she teased. “Four.” Bob laughed. “Five!”",
                 [("SPOKEN", "“One!”"), ("NARRATOR", "Tom said."), ("SPOKEN", "“Two.”"),
                  ("NARRATOR", "Ann added."), ("SPOKEN", "“Three.”"), ("NARRATOR", "she teased."),
                  ("SPOKEN", "“Four.”"), ("NARRATOR", "Bob laughed."), ("SPOKEN", "“Five!”")])):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                self.assertEqual([(r, t) for r, t in expected], [(x["type"], x["text"]) for x in analysis["regions"]])
                self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", source, analysis)[1])

    def test_french_compound_past_inversion_and_subject_first_behind_quotes(self):
        for source, speech, tag in (
                ("— « Va ! » avait-elle répondu.", "« Va ! »", "avait-elle répondu."),
                ("— « Va ! » ont-ils crié.", "« Va ! »", "ont-ils crié."),
                ("— « Va ! » a-t-il dit.", "« Va ! »", "a-t-il dit."),
                ("— « Va ! » ont crié les enfants.", "« Va ! »", "ont crié les enfants."),
                ("— « Va ! » avaient murmuré les voisins.", "« Va ! »", "avaient murmuré les voisins."),
                ("— « Va ! » Paul a dit.", "« Va ! »", "Paul a dit."),
                ("— « Va ! » Anne avait répondu.", "« Va ! »", "Anne avait répondu."),
                ("— « Va ! » les enfants ont crié.", "« Va ! »", "les enfants ont crié."),
                ("— « Va ! » les voisins avaient murmuré.", "« Va ! »", "les voisins avaient murmuré."),
                ("— « Va ! » a dit le docteur.", "« Va ! »", "a dit le docteur."),
                ("— « Va ! » avait répondu le professeur.", "« Va ! »", "avait répondu le professeur."),
                ("— « Va ! » ont crié les petits enfants.", "« Va ! »", "ont crié les petits enfants."),
                ("— « Va ! » ont crié les enfants dans la rue.", "« Va ! »", "ont crié les enfants dans la rue."),
                ("— « Va ! » ont ajouté les enfants du village.", "« Va ! »", "ont ajouté les enfants du village."),
                ("— « Va ! » avaient répondu les enfants hier.", "« Va ! »", "avaient répondu les enfants hier."),
                ("— « Va ! » ont crié les enfants fort.", "« Va ! »", "ont crié les enfants fort."),
                ("— « Va ! » a crié une femme.", "« Va ! »", "a crié une femme."),
                ("— « Va ! » ont répété les vieux soldats.", "« Va ! »", "ont répété les vieux soldats."),
                ("— « Va ! » ont crié les étudiants.", "« Va ! »", "ont crié les étudiants."),
                ("— « Va ! » ont crié les manifestants.", "« Va ! »", "ont crié les manifestants."),
                ("— « Va ! » ont crié les journalistes.", "« Va ! »", "ont crié les journalistes."),
                ("— « Va ! » ont crié les villageois.", "« Va ! »", "ont crié les villageois."),
                ("— « Va ! » ont crié les passants.", "« Va ! »", "ont crié les passants."),
                ("— « Va ! » ont crié les dames.", "« Va ! »", "ont crié les dames."),
                ("— « Va ! » ont murmuré les invités.", "« Va ! »", "ont murmuré les invités."),
                ("— « Va ! » ont répondu les collègues.", "« Va ! »", "ont répondu les collègues.")):
            with self.subTest(source=source):
                self.assertEqual(["quote_presegmented"], tp.get_step1_quote_resolutions([source], _auto_params()))
                kept = tp.segment_chunk_adaptively(
                    _stub_client([_rows(("N", speech), ("S", tag))]), "stub", source, _auto_params())
                self.assertEqual(_rows(("S", speech), ("N", tag)), kept)
        for source, expected in (
                ("— « Va ! » Paul a dit. « Et vite ! »",
                 [("SPOKEN", "« Va ! »"), ("NARRATOR", "Paul a dit."), ("SPOKEN", "« Et vite ! »")]),
                ("— « Va ! » Anne avait répondu. « Et vite ! »",
                 [("SPOKEN", "« Va ! »"), ("NARRATOR", "Anne avait répondu."), ("SPOKEN", "« Et vite ! »")])):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                self.assertEqual([(r, t) for r, t in expected], [(x["type"], x["text"]) for x in analysis["regions"]])
                self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", source, analysis)[1])
        self.assertTrue(_passes_step_one("— « Va ! » Paul a dit non.", _rows(("S", "« Va ! » Paul a dit non."))))

    def test_spaced_single_dash_french_guillemets_keep_auto_certification(self):
        for source, speech, tag in (
                ("— « Va ! » dit Paul.", "« Va ! »", "dit Paul."),
                ("— « Va ? » dit Paul.", "« Va ? »", "dit Paul."),
                ("— « Va ! » cria Paul.", "« Va ! »", "cria Paul."),
                ("—— « Va ! » dit Paul.", "« Va ! »", "dit Paul."),
                ("– — « Va ! » dit Paul.", "« Va ! »", "dit Paul."),
                ("——— « Va ! » dit Paul.", "« Va ! »", "dit Paul."),
                ("—« Va ! » dit Paul.", "« Va ! »", "dit Paul."),
                ("— « Va ! » expliqua Paul.", "« Va ! »", "expliqua Paul."),
                ("— « Va ! » déclara Paul.", "« Va ! »", "déclara Paul."),
                ("— « Va ! » a dit Paul.", "« Va ! »", "a dit Paul."),
                ("— « Va ! » Paul dit.", "« Va ! »", "Paul dit."),
                ("— « Va ! »", "« Va ! »", None),
                ("—— « Va ! »", "« Va ! »", None)):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
                self.assertFalse(analysis.get("dash_title_hint"))
                if tag is None:
                    # Single-region chunks intentionally stay model-decided in Auto (three_pass_generate.quote_regions_decision).
                    self.assertEqual(_rows(("S", speech)), analysis["regions"])
                    self.assertTrue(_passes_step_one(source, _rows(("S", speech))))
                    self.assertFalse(_passes_step_one(source, _rows(("N", speech))))
                else:
                    self.assertEqual(["quote_presegmented"], tp.get_step1_quote_resolutions([source], _auto_params()))
                    kept = tp.segment_chunk_adaptively(
                        _stub_client([_rows(("N", speech), ("S", tag))]), "stub", source, _auto_params())
                    self.assertEqual(_rows(("S", speech), ("N", tag)), kept)

    def test_a_quoted_book_title_after_a_dash_reporting_clause_stays_narrated(self):
        for tail in ('said Jo. The book was titled “Far Shore”',
                     'said Jo, pointing to the book titled: “Far Shore”'):
            source = f'— “Come now,” — {tail}'
            truth = _rows(("S", "Come now,"), ("N", tail))
            wrong = _rows(("S", "Come now,"), ("N", tail.split(" “", 1)[0]), ("S", "Far Shore"))
            for mode in ("auto", "lexical", "llm"):
                with self.subTest(mode=mode, tail=tail):
                    self.check_worker_and_resume(mode, source, truth, wrong)

    def test_ascii_ellipsis_and_ordinals_end_stopped_leads(self):
        for source, lead, speech, tag in (
                ("— Wait here... “Go,” Paul said.", "— Wait here...", "Go,", "Paul said."),
                ("— Wait here.. “Go,” Paul said.", "— Wait here..", "Go,", "Paul said."),
                ("— Wait . . . “Go,” Paul said.", "— Wait . . .", "Go,", "Paul said."),
                ("— Он ушёл... «Иди!» сказал Иван.", "— Он ушёл...", "Иди!", "сказал Иван."),
                ("— Il est parti... « Va ! » dit Paul.", "— Il est parti...", "Va !", "dit Paul."),
                ("— Er ging... „Geh!“ sagte Paul.", "— Er ging...", "Geh!", "sagte Paul."),
                ("— 3rd. “Go,” Paul said.", "— 3rd.", "Go,", "Paul said."),
                ("— 1st. “Go,” Paul said.", "— 1st.", "Go,", "Paul said."),
                ("— 21st. “Go,” Paul said.", "— 21st.", "Go,", "Paul said."),
                ("— 1er. « Va ! » dit Paul.", "— 1er.", "Va !", "dit Paul."),
                ("— 2e. « Va ! » dit Paul.", "— 2e.", "Va !", "dit Paul."),
                ("— 1re. « Va ! » dit Paul.", "— 1re.", "Va !", "dit Paul."),
                ("— 1º. «Vete», dijo Ana.", "— 1º.", "Vete", ", dijo Ana."),
                ("— 2ª. «Vete», dijo Ana.", "— 2ª.", "Vete", ", dijo Ana."),
                ("— 1900-е. «Иди!» сказал он.", "— 1900-е.", "Иди!", "сказал он.")):
            with self.subTest(source=source):
                truth = _rows(("N", lead), ("S", speech), ("N", tag))
                wrong = _rows(("S", f"{lead.lstrip('— ')} {speech}"), ("N", tag))
                self.check_worker_and_resume("auto", source, truth, wrong, keep_reply=True)
                self.check_worker_and_resume(
                    "auto", source, truth, _rows(("S", lead), ("S", speech), ("N", tag)), keep_reply=True)
                self.assertEqual(["quote_presegmented"], tp.get_step1_quote_resolutions([source], _auto_params()))
