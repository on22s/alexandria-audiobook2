"""Auto defers uncertain mentions. Pass 1 preserves the model's choice and the source marks."""
import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import pass_quality as pq
import three_pass_generate as tp
from dialogue_spans import PAIRED
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY


def narrator(text):
    return {"type": "NARRATOR", "text": text}


def spoken(text):
    return {"type": "SPOKEN", "text": text}


class AutoQuoteMentionTests(unittest.TestCase):
    def assert_saved(self, text, draft, expected):
        calls = []

        def create(**request):
            calls.append(request)
            message = SimpleNamespace(content=json.dumps(draft, ensure_ascii=False))
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with redirect_stdout(io.StringIO()):
            saved = tp.segment_chunk(client, "stub", text, tp.LLMGenParams(segmentation="auto"), max_retries=0)
        self.assertEqual(expected, saved)
        self.assertEqual(1, len(calls))

    def assert_hint(self, text, expected):
        analysis = pq.analyze_outer_quote_regions(text)
        self.assertEqual((None, None, "auto_quote_role_undecided"),
                         tp.quote_regions_decision("auto", text, analysis, with_reason=True))
        for rows in (expected, analysis["regions"]):
            report = pq.validate_segment_quality(text, rows, quote_analysis=analysis, auto_quote_roles=True)
            self.assertTrue(report["passed"], report["findings"])
            self.assertTrue(pq.is_completed_prefix_matching(rows, [text], 1, auto_quote_roles=True))
            self.assert_saved(text, rows, rows)

    def test_mentions_keep_tagged_speech_bound_but_allow_a_second_guess(self):
        text = '«A,» he said. “B” is a word, «C,» Ma said.'
        self.assert_hint(text, [spoken("A,"), narrator("he said. “B” is a word,"), spoken("C,"), narrator("Ma said.")])
        self.assertFalse(pq.validate_segment_quality(text, [narrator(text)], auto_quote_roles=True)["passed"])

        text = 'Er las „Faust“ gestern. „Gut“, sagte sie.'
        self.assert_hint(text, [narrator('Er las „Faust“ gestern.'), spoken("Gut"), narrator(", sagte sie.")])
        analysis = pq.analyze_outer_quote_regions(text)
        self.assertIn((text.index("„Gut"), text.rindex("“"), "SPOKEN"), analysis["auto_quote_defaults"])
        self.assert_saved(text, [narrator(text)], [narrator(text)])

    def test_mid_sentence_mentions_in_any_script_can_go_either_way(self):
        for text in ('她看见“出口”的牌子。', '彼は「出口」や『青い空』を見た。', '그는 “푸른 하늘”을 읽었다.',
                     'Он читал «Война и мир» вчера.', 'She studied “The road home” yesterday.'):
            with self.subTest(text):
                self.assert_hint(text, [narrator(text)])
                self.assertFalse(pq.is_completed_prefix_matching(
                    [narrator(text.replace(text[0], "X"))], [text], 1, auto_quote_roles=True))
                old = pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES
                prior = pq.analyze_outer_quote_regions(text, auto_quote_roles=old)
                self.assertIsNotNone(tp.quote_regions_decision("auto", text, prior, auto_quote_roles=old)[0])
                self.assertIsNotNone(tp.quote_regions_decision("quotes", text, pq.analyze_outer_quote_regions(text))[0])
        for text in ('彼は「行こう。」と言った。', '他喊“快走！”然后跑了。', 'She called “Run!”', 'She said “Run” now.'):
            with self.subTest(text):
                self.assertIsNotNone(tp.quote_regions_decision("auto", text, pq.analyze_outer_quote_regions(text))[0])

    def test_written_leads_can_introduce_punctuated_mentions(self):
        for text in ('The words “Life is real” were written for him.', 'The words “Hold fast!” were carved in stone.',
                     'She saw these words appended, "North wall."', 'A sermon called in the printed volume, “Light.”',
                     'It was called “Daybreak.”', 'I saw the title--it was "Snow;" I left.',
                     'I saw the title, it was “Snow.”',
                     'I pondered the signification of "Rain," then saw the title--it was "Snow;" I left.'):
            with self.subTest(text):
                self.assert_saved(text, [narrator(text)], [narrator(text)])
                self.assert_hint(text, [narrator(text)])

    def test_a_hint_survives_repair_of_a_different_spoken_row(self):
        for line in ('「行こう。」', '『行こう。』', '＂行こう。＂', '“行こう。”'):
            with self.subTest(line):
                lead = '彼は「出口」を見た。'
                text = lead + line
                self.assert_saved(text, [narrator(lead), spoken(line)], [narrator(lead), spoken("行こう。")])
                analysis = pq.analyze_outer_quote_regions(text)
                self.assertIn((len(lead), len(text) - 1, "SPOKEN"), analysis["auto_quote_defaults"])
                self.assert_saved(text, [narrator(text)], [narrator(text)])
                self.assert_saved(text + "と言った。", [narrator(text + "と言った。")], [])

    def test_pass_one_repairs_mixed_rows_with_shared_pairs(self):
        lead = "太郎は言った。"
        for left, right in PAIRED:
            with self.subTest(left=left, right=right):
                text = lead + left + "こんにちは。" + right
                self.assert_saved(text, [narrator(text)], [narrator(lead), spoken("こんにちは。")])

    def test_pass_one_strips_only_the_outer_pair(self):
        lead = "太郎は言った。"
        for left, right in PAIRED:
            with self.subTest(left=left, right=right):
                line = left + "こんにちは。" + right
                self.assert_saved(lead + line, [narrator(lead), spoken(line)], [narrator(lead), spoken("こんにちは。")])

    def test_nested_pair_is_content_in_adopted_single_speech(self):
        for line in ('“Run.”', '"Run."', '「Run.」'):
            with self.subTest(line):
                text = f'‘{line}’ said Mara. ‘And “go” now.’'
                rows = [spoken(line), narrator("said Mara."), spoken('And “go” now.')]
                self.assert_saved(text, rows, rows)
        # The two identical rows need opposite repairs in source order.
        draft = [spoken('“Run.”'), narrator("said Mara."), spoken('“Run.”'), narrator("said Jo.")]
        for text, outer in (('‘“Run.”’ said Mara. “Run.” said Jo.', 2), ('“Run.” said Mara. ‘“Run.”’ said Jo.', 0)):
            with self.subTest(text):
                expected = list(draft)
                expected[outer] = spoken("Run.")
                self.assert_saved(text, draft, expected)

    def test_quotative_particle_binds_beside_a_hint(self):
        sign = "彼は「出口」を見た。"
        for lead, line, tail in (("彼は", "「行こう」", "と言った。"),
                                 ("彼女は", "『待って』", "って叫んだ。"),
                                 ("그는", "“가자”", "라고 외쳤다.")):
            with self.subTest(line):
                text = lead + line + tail
                rows = [narrator(lead), spoken(line[1:-1]), narrator(tail)]
                self.assert_bound_speech(text, rows)
                mixed = sign + text
                mixed_rows = [narrator(sign + lead), *rows[1:]]
                self.assert_hint(mixed, mixed_rows)
                self.assertFalse(pq.validate_segment_quality(mixed, [narrator(mixed)], auto_quote_roles=True)["passed"])
        self.assert_hint(sign, [narrator(sign)])

    def test_particle_after_whitespace_and_short_korean_quotation(self):
        for space in (" ", "\t", "　", "\n"):
            with self.subTest(space=space):
                text = f"彼は「行こう」{space}と言った。"
                self.assert_bound_speech(text, [narrator("彼は"), spoken("行こう"), narrator("と言った。")])
        self.assert_bound_speech("그는 “가자”고 했다.", [narrator("그는"), spoken("가자"), narrator("고 했다.")])
        self.assert_bound_speech("그는 “가자”라고 했다.", [narrator("그는"), spoken("가자"), narrator("라고 했다.")])
        self.assert_bound_speech("그는 “가자” 고 했다.", [narrator("그는"), spoken("가자"), narrator("고 했다.")])
        text = "그는 “가자” 고양이를 보았다."
        self.assert_hint(text, [narrator(text)])

        self.assert_bound_speech("그는 “가자”고", [narrator("그는"), spoken("가자"), narrator("고")])
        for gap in ("\n", "\r\n", "　\n ", "\n\n", "\r\n　\r\n", "\u2029"):
            with self.subTest(gap=gap):
                text = f"그는 “영웅”{gap}고 김철수 선생의 책을 읽었다."
                self.assert_hint(text, [narrator(text)])

    def assert_bound_speech(self, text, rows):
        analysis = pq.analyze_outer_quote_regions(text)
        self.assertEqual(rows, tp.quote_regions_decision("auto", text, analysis)[0])
        self.assertFalse(pq.validate_segment_quality(text, [narrator(text)], auto_quote_roles=True)["passed"])
        self.assert_saved(text, rows, rows)

    def test_saved_policies_keep_an_ambiguous_reading_before_a_particle(self):
        text = "He read “Exit”と言った。"
        for policy in (pq.GROUNDED_AUTO_QUOTE_ROLES, pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES):
            with self.subTest(policy=policy):
                analysis = pq.analyze_outer_quote_regions(text, auto_quote_roles=policy)
                self.assertEqual([(8, 13, None)], pq.get_auto_quote_reply_spans(text, analysis, policy))
                self.assertIsNone(tp.quote_regions_decision("auto", text, analysis, auto_quote_roles=policy)[0])

    def test_japanese_names_and_examples_leave_the_reading_to_the_model(self):
        # Public-domain fragments from Kappa and Toshishun, plus the last
        # three synthetic controls for the other forms and paragraph starts.
        for text in ("彼はたとえば「驚いた」と言う時には", "そこに「河童橋」という橋がある。",
                     "僕に「静かに」という手真似をし、", "彼は「特別保護住民」として扱われた。",
                     "これは「然り」という意味を現わす。", "しかし「食ってしまう」というのはなんのことだ。",
                     "僕は「おや」とでも訳す。", "彼は「河童全体の利益」ということを標榜し、",
                     "僕に「驚くな」という手真似をした。", "この「生活教」という訳語は、",
                     "単に「生きる」というよりも、", "蛙を「河童」とせんか、", "思い出したのは「決して口を利くな」という鉄冠子の戒め。",
                     "彼は「青」といった色を選ぶ。", "名を「緑」とする。", "「青」　という色だ。"):
            with self.subTest(text):
                self.assert_hint(text, [narrator(text)])

    def test_hypothetical_examples_need_both_the_lead_and_time_phrase(self):
        for lead in ("たとえば、", "例えば　", "例えば、 ", "たとえば，"):
            for tail in ("と言う時、", "と言うとき、", "と言う場合、"):
                with self.subTest(lead=lead, tail=tail):
                    text = f"{lead}「おはよう」{tail}"
                    self.assert_hint(text, [narrator(text)])
        for lead, tail in (("彼が", "と言う時、"), ("彼が", "と言うとき、"), ("彼が", "と言う場合、"),
                           ("例えば、", "と言った。"), ("彼が", "と言う。")):
            with self.subTest(lead=lead, tail=tail):
                self.assert_bound_speech(f"{lead}「行こう」{tail}", [narrator(lead), spoken("行こう"), narrator(tail)])

    def test_inflected_names_and_colloquial_labels_allow_narration(self):
        for text in ("それは「河童」と呼ばれた生き物だ。", "それは「河童」と呼ばれている生き物だ。",
                     "彼は犬に「ポチ」と名づけた。", "犬は「ポチ」と名付けられた。",
                     "彼は「河童」と称する生き物を見た。", "男は「太郎」と名乗った。",
                     "彼は「河童橋」っていう橋を渡った。", "「河童橋」って橋を渡った。",
                     "「星」っていうお店だ。", "「星」ってお店だ。", "彼は「空」ってことばを選んだ。",
                     "「空」って名前だ。", "「空」っていう店だ。", "彼は「河童」と言った名前を選んだ。",
                     "「河童橋」と言う、古い橋がある。", "彼は「河童橋」と云う、古い橋を渡った。",
                     "그는 “바다”라고 불리는 곳에 갔다.", "“바다”라고 하는 곳에 갔다.",
                     "彼は「視察」と称して遊びに出かけた。", "男は「医者」と称した。",
                     "それは「名刀」と称される刀だ。", "それは「河童」とよばれる生き物だ。",
                     "それは「河童」となづけられた。", "그곳은 “바다”라고 불렸다.",
                     "그는 “바다”라고 불리던 곳에 갔다.", "それは「ポチ」っていうあだ名だ。",
                     "それは「河童」っていう呼び名だ。", "それは「ポチ」っていうかわいい犬だ。"):
            with self.subTest(text):
                self.assert_hint(text, [narrator(text)])

    def test_example_lead_can_introduce_a_subject_or_a_condition(self):
        for lead in ("例えば私が", "たとえば、朝に", "仮に", "仮に彼が"):
            for tail in ("と言う時、", "と言うとき、", "と言う場合、", "と言ったら、"):
                with self.subTest(lead=lead, tail=tail):
                    text = f"{lead}「おはよう」{tail}"
                    self.assert_hint(text, [narrator(text)])
        for lead, tail in (("彼が", "と言ったら、"), ("例えば雨だ。彼が", "と言う時、"),
                           ("仮にそうだ。彼が", "と言ったら、"), ("たとえば私が", "と言った。")):
            with self.subTest(lead=lead, tail=tail):
                self.assert_bound_speech(f"{lead}「行こう」{tail}", [narrator(lead), spoken("行こう"), narrator(tail)])

    def test_japanese_naming_variants_and_voice_compounds_are_hints(self):
        for tail in ("と言う橋だ。", "と云う橋だ。", "といふ橋だ。", "と云ふ橋だ。", "と呼ばれる。",
                     "と名付けた。", "という声優だ。", "という声の主だ。"):
            with self.subTest(tail=tail):
                text = f"それは「青」{tail}"
                self.assert_hint(text, [narrator(text)])

    def test_punctuated_speech_before_a_naming_prefix_stays_bound(self):
        for tail in ("という。", "といった。", "として残る。", "とする。", "とせがんだ。", "とせかした。", "とでも言え。"):
            with self.subTest(tail=tail):
                self.assert_bound_speech(f"彼は「おい、待て！」{tail}",
                                         [narrator("彼は"), spoken("おい、待て！"), narrator(tail)])
        self.assert_bound_speech("「ポチ！」と名付けた。", [spoken("ポチ！"), narrator("と名付けた。")])
        self.assert_bound_speech("「ポチ！　」と名づけた。", [spoken("ポチ！"), narrator("と名づけた。")])
        self.assert_bound_speech("「待て！ 」といった。", [spoken("待て！"), narrator("といった。")])
        self.assert_bound_speech("「赤！」として残る。", [spoken("赤！"), narrator("として残る。")])
        self.assert_bound_speech("「おい、待て！」といった。", [spoken("おい、待て！"), narrator("といった。")])

    def test_japanese_speech_tags_and_an_explicit_voice_stay_bound(self):
        # Speech shapes in Bocchan, Kappa and Toshishun. A voice can
        # explicitly report speech even with the naming form という.
        for body, tail in (("あなたは真っ直でよいご気性だ", "と賞める"), ("越後の笹飴が食べたい", "と云った"),
                           ("箱根のさきですか手前ですか", "と問う"), ("さっきのバッタを持ってこい", "と云ったら"),
                           ("マドンナに逢うのも精神的娯楽ですか", "と聞いてやった"), ("べらんめえの坊っちゃんた何だ", "と怒鳴り付けたら"),
                           ("もうたくさんだ", "と云った"), ("貴様もたくさんか", "と聞いたら"), ("無論たくさんだ", "と答えた"),
                           ("わたしはお前さんの隠しているのがおかしい", "と返事をしました"), ("演奏禁止", "という声です"),
                           ("演奏禁止", "と怒鳴りました"), ("警官横暴", "と叫んでいる"), ("群小詩人のひとり", "と言えり"),
                           ("その話はおよしなさい", "と注意をした"), ("はっ", "と答えながら"), ("お母さん", "と一声を叫びました"),
                           ("行こう", "と言った。"), ("待て", "と言う時もある。"),
                           ("おーい", "と呼んだ。"), ("おーい", "と呼ぶ。"), ("行こう", "って言った。"),
                           ("行こう", "っていうんだ。"), ("待て", "っていったが、"), ("待て", "っていう声が聞こえた。"),
                           ("待て", "って声が聞こえた。"), ("静かに", "と言う声が聞こえた。"),
                           ("静かに", "と云ふ声が聞こえた。"), ("静かに", "という声が聞こえた。"), ("待って", "という声"),
                           ("すぐ行こう", "と云うと皆が立った。"), ("早く戻れ", "と言うのです。"),
                           ("行こう", "って叫んだ。"), ("行こう", "っていうのです。"), ("行こう", "っていうと皆が立った。")):
            with self.subTest(body=body, tail=tail):
                self.assert_bound_speech(f"彼は「{body}」{tail}", [narrator("彼は"), spoken(body), narrator(tail)])

    def test_korean_speech_after_haneun_stays_bound(self):
        # 라고 하는 names only before a separate noun; 하는데 reports speech.
        self.assert_bound_speech("“가자”라고 하는데 그가 웃었다.",
                                 [spoken("가자"), narrator("라고 하는데 그가 웃었다.")])

    def test_noun_linking_particle_binds_only_the_first_quote(self):
        text = "彼は「出口」と『青い空』を見た。"
        self.assert_hint(text, [narrator("彼は"), spoken("出口"), narrator("と『青い空』を見た。")])
        self.assertFalse(pq.validate_segment_quality(text, [narrator(text)], auto_quote_roles=True)["passed"])

    def test_written_lead_does_not_reach_a_later_punctuated_utterance(self):
        text = 'It was called “Dawn.” Then came “Run!”'
        analysis = pq.analyze_outer_quote_regions(text)
        self.assertEqual([None, "SPOKEN"], [r for _, _, r in pq.get_auto_quote_reply_spans(text, analysis, True)])
        self.assert_hint(text, [narrator('It was called “Dawn.” Then came'), spoken("Run!")])
        self.assertIn((text.index("“Run"), len(text) - 1, "SPOKEN"), analysis["auto_quote_defaults"])
        self.assert_saved(text, [narrator(text)], [narrator(text)])

    def test_inner_closer_does_not_end_the_pass_one_split(self):
        # Inspect repair before the independent gate checks nested punctuation.
        # A hint elsewhere in the chunk would keep the model's roles instead.
        text = '彼は「『青い空』を読め」と言った。'

        def answer(*args, transform_entries, **kwargs):
            return transform_entries([narrator(text)])["entries"]

        with patch_family(THREE_PASS_FAMILY, "call_llm_for_entries", side_effect=answer):
            rows = tp.segment_chunk(None, "stub", text, tp.LLMGenParams(segmentation="auto"))
        self.assertEqual([narrator("彼は"), spoken("『青い空』を読め"), narrator("と言った。")], rows)
