"""Unspaced CJK sentences may occupy separate rows of an exact Step 1 prefix (#3049)."""
import unittest

from hypothesis import example, given, strategies as st

import pass_quality as pq
from tests import hypothesis_profile  # noqa: F401 - register the shared profile
from tests.test_issue_3250_3098_step1_recovery import (
    PARA_B, PARA_C, _Step1CancelHarness, _exact_regions, _refusal_fields,
)


def _n(text):
    return {"type": "NARRATOR", "text": text}


def _s(text):
    return {"type": "SPOKEN", "text": text}


_SOURCE = "夜色渐深。巷子里一片寂静。王明说：“走吧。”"
_ROWS = [_n("夜色渐深。"), _n("巷子里一片寂静。王明说："), _s("走吧。")]


class CjkCheckpointTests(unittest.TestCase):
    def check_prefix(self, chunks, rows, counts, expected):
        for auto in (False, True):
            with self.subTest(auto=auto, legacy=True):
                self.assertEqual(expected, pq.is_completed_prefix_matching(
                    rows, chunks, len(chunks), auto_quote_roles=auto))
            for label in ("quote_presegmented", "quote_forced", "quote_presegmented_repaired",
                          "quote_presegmented_continuation"):
                with self.subTest(auto=auto, label=label):
                    self.assertEqual(expected, pq.is_completed_prefix_matching(
                        rows, chunks, len(chunks), auto_quote_roles=auto,
                        segment_controls=dict(segmentation="auto", auto_quote_roles=auto),
                        quote_resolutions=[label] * len(chunks), resolutions=[label] * len(chunks),
                        segment_chunk_counts=counts))

    def test_narration_and_speech_resume_with_and_without_counts(self):
        for source, rows in (
                (_SOURCE, _ROWS),
                ("夜色漸深。小巷無聲。王明說：「走吧。」", [_n("夜色漸深。"), _n("小巷無聲。王明說："), _s("走吧。")]),
                ("「昨日は雨だった。今日は晴れだ。」と花子は言った。", [_s("昨日は雨だった。"), _s("今日は晴れだ。"), _n("と花子は言った。")]),
                ("민수가“가자!”라고 말했다.지수도 웃었다.", [_n("민수가"), _s("가자!"), _n("라고 말했다."), _n("지수도 웃었다.")]),
                ("밤이 깊었다. 골목은 조용했다.", [_n("밤이 깊었다."), _n("골목은 조용했다.")]),
                ("他叫 Tom Smith。他住在 New York。", [_n("他叫 Tom Smith。"), _n("他住在 New York。")])):
            with self.subTest(source=source):
                self.check_prefix([source], rows, [len(rows)], True)
        for counts in (None, [3, 2]):
            chunks = [_SOURCE, "「待って！行かないで。」"]
            self.check_prefix(chunks, _ROWS + [_s("待って！"), _s("行かないで。")], counts, True)
        # An attribution binds the second chunk's roles even for a legacy save.
        for counts in (None, [3, 3]):
            chunks = [_SOURCE, "「待って！行かないで。」と花子は言った。"]
            rows = _ROWS + [_s("待って！"), _s("行かないで。"), _n("と花子は言った。")]
            self.check_prefix(chunks, rows, counts, True)
            self.check_prefix(chunks, [*rows[:-2], _n("行かないで。"), rows[-1]], counts, False)

    def test_exact_rows_keep_characters_order_and_word_spaces(self):
        for first in ("夜渐深。", "夜色渐浅。", "夜渐色深。", "夜色渐渐深。", "夜色渐深"):
            with self.subTest(first=first):
                self.check_prefix([_SOURCE], [_n(first), *_ROWS[1:]], [3], False)
        for source, parts in (
                ("王明走进屋子。", ["王明", "走进屋子。"]),
                ("cat dog", ["catdog"]), ("catdog", ["cat", "dog"]),
                ("Tom Smith", ["TomSmith"]), ("Dr.Smith", ["Dr.", "Smith"]),
                ("猫和 Dr.Smith。", ["猫和 Dr.", "Smith。"]),
                ("ぜんぶ話した。Dr.・Smithが来た。", ["ぜんぶ話した。Dr.", "・Smithが来た。"]),
                ("他叫 Tom Smith。他住在 New York。", ["他叫 TomSmith。", "他住在 New York。"]),
                ("他叫 Tom Smith。他住在 New York。", ["他叫 Tom Smith。", "他住在 NewYork。"]),
                ("雨停。又下。", ["雨停。 又下。"]), ("雨停。 又下。", ["雨停。又下。"]),
                ("猫,狗", ["猫,", "狗"]), ("猫⋯狗", ["猫⋯", "狗"]), ("Hi—there", ["Hi—", "there"])):
            with self.subTest(source=source, parts=parts):
                self.check_prefix([source], list(map(_n, parts)), [len(parts)], False)

    def test_the_model_gate_still_takes_the_same_characters_with_other_spacing(self):
        # Step 1 stops the whole run when the model repeats a refused reply. A reply that keeps
        # every character passes, and so does the save it made. Only the exact check reads the cut.
        controls = dict(segmentation="auto", auto_quote_roles=True)
        for source, parts in (
                ("夜色渐深巷子里一片\n寂静。天黑了。", ["夜色渐深巷子里一片寂静。", "天黑了。"]),
                ("太郎は静かに歩いて\nいた。夜だった。", ["太郎は静かに歩いていた。", "夜だった。"]),
                ("그는 할 수있다. 밤이 깊었다.", ["그는 할 수 있다.", "밤이 깊었다."]),
                ("第一章夜色渐深。天黑了。", ["第一章", "夜色渐深。", "天黑了。"]),
                ("王明走进屋子。", ["王明", "走进屋子。"])):
            with self.subTest(source=source):
                rows = list(map(_n, parts))
                report = pq.validate_segment_for_controls(source, rows, auto_quote_roles=True)
                self.assertTrue(report["passed"], report["findings"])
                self.assertTrue(pq.is_completed_prefix_matching(
                    rows, [source], 1, auto_quote_roles=True, segment_controls=controls,
                    quote_resolutions=[None], resolutions=["clean"], segment_chunk_counts=[len(rows)]))
                self.assertFalse(pq.is_completed_prefix_matching(rows, [source], 1, auto_quote_roles=True))

    def test_checkpoint_variants_stop_at_the_exact_row(self):
        rows = [_n("Before"), *_ROWS, _n("After")]
        for model_system in (False, True):
            self.assertEqual(4, pq._get_checkpoint_word_end(rows, 1, _SOURCE, model_system))
        self.assertEqual(4, pq._get_saved_range_end(rows, 1, _SOURCE, False))
        self.assertIsNone(pq._get_saved_range_end(rows, 1, _SOURCE, True))
        self.assertEqual(4, pq._get_saved_range_end(rows[:-1], 1, _SOURCE, True))
        # A single word spans three rows.
        parts = [_n("甲。"), _n("乙。"), _n("丙。")]
        self.assertEqual(3, pq._get_checkpoint_word_end(parts, 0, "甲。乙。丙。", False))
        self.assertIsNone(pq._get_checkpoint_word_end(parts, 0, "甲。乙。丙。丁。", False))
        # Removing the delimiters must not let a row join separate quoted pauses.
        joined = [_n("雨だ。"), _s("待って…………？"), _n("と彼は言った。")]
        self.assertIsNone(pq._get_checkpoint_word_end(joined, 0, "雨だ。「待って……」「……？」と彼は言った。", False))

    def test_known_roles_still_compare_delimiters_and_each_split_row(self):
        regions = [_s("出发。别等。")]
        rows = [_s("出发。"), _s("别等。")]
        kept = [_s("“出发。"), _s("别等。”")]
        self.assertEqual((2, True), pq._get_region_checkpoint_match(rows, 0, regions))
        self.assertEqual((2, False), pq._get_region_checkpoint_match([_n("出发。"), rows[1]], 0, regions))
        self.assertEqual((None, False), pq._get_region_checkpoint_match(kept, 0, regions))
        self.assertEqual((2, True), pq._get_region_checkpoint_match(kept, 0, [dict(regions[0], type=None)]))

    def test_attached_closers_and_protected_reports(self):
        for tail in ('」', '』', '”', '’', '）', '】', '》', '〉', '〕', '"', '」』】', ')', '］', '｝'):
            with self.subTest(tail=tail):
                region = [_n("走！" + tail + "次だ。")]
                rows = [_n("走！" + tail), _n("次だ。")]
                self.assertTrue(pq._matches_region_partition(region, rows))
                self.assertEqual((2, True), pq._get_region_checkpoint_match(rows, 0, region))
                self.assertFalse(pq._matches_region_partition(region, [_n("走！"), _n(tail + "次だ。")]))
                self.assertFalse(pq._matches_region_partition([_n("走" + tail + "次だ。")], [_n("走" + tail), rows[1]]))
                self.assertFalse(pq._matches_region_partition([_s("前"), *region], [_s("前"), *rows],
                                                              protected_report=[(0, len(region[0]["text"]))]))

    def test_a_row_can_end_with_a_protected_span_but_not_inside_a_run_of_stops(self):
        region = [_s("前"), _n("他看「标。」走了。")]
        rows = [_s("前"), _n("他看「标。」"), _n("走了。")]
        self.assertTrue(pq._matches_region_partition(region, rows, protected_report=[(2, 6)]))
        for source, parts in (("来了！？走吧。", ["来了！", "？走吧。"]), ("雨……停了。", ["雨…", "…停了。"])):
            with self.subTest(source=source):
                self.assertFalse(pq._matches_region_partition([_n(source)], list(map(_n, parts))))
                self.assertFalse(pq.is_completed_prefix_matching(list(map(_n, parts)), [source], 1))

    def test_sentence_and_clause_marks_require_local_cjk_context(self):
        for mark in "。！？，；：、…—–―.!?":
            for before, after in (("か", "A"), ("A", "カ"), ("한", "글"), ("甲", "乙")):
                with self.subTest(mark=mark, before=before, after=after):
                    text = before + mark + after
                    rows = [_n(before + mark), _n(after)]
                    self.assertTrue(pq._matches_region_partition([_n(text)], rows))
                    self.assertTrue(pq.is_completed_prefix_matching(rows, [text], 1))
        self.assertFalse(pq._matches_region_partition([_n("王明走进屋子。")], [_n("王明"), _n("走进屋子。")]))
        self.assertFalse(pq._matches_region_partition([_n("Dr.Smith")], [_n("Dr."), _n("Smith")]))
        for left in ("甲……", "乙——", "한?!", "𠀀。", "ｶ？", "가!", "時々。"):
            with self.subTest(left=left):
                self.assertTrue(pq._matches_region_partition([_n(left + "Tom")], [_n(left), _n("Tom")]))
        # A full-width stop needs no CJK letter beside it. The marks English shares still do.
        for mark in "。！？，；：、…—–―.!?":
            with self.subTest(mark=mark, latin=True):
                rows = [_n("他叫 Tom" + mark), _n("Jerry 也来了。")]
                source = rows[0]["text"] + rows[1]["text"]
                self.assertEqual(mark in "。！？，；：、", pq._matches_region_partition([_n(source)], rows))
                self.assertEqual(mark in "。！？，；：、", pq.is_completed_prefix_matching(rows, [source], 1))

    def test_horizontal_bar_dash_splits_like_the_em_dash(self):
        for source, parts in (
                ("彼が選んだ道――それは誰も予想していないものだった。",
                 ["彼が選んだ道――", "それは誰も予想していないものだった。"]),
                ("他選擇了道路――那是沒人預料到的。",
                 ["他選擇了道路――", "那是沒人預料到的。"])):
            with self.subTest(source=source):
                rows = list(map(_n, parts))
                self.assertTrue(pq._matches_region_partition([_n(source)], rows))
                self.assertTrue(pq.is_completed_prefix_matching(rows, [source], 1))
                self.assertEqual((2, True), pq._get_region_checkpoint_match(rows, 0, [_n(source)]))

    def test_long_unspaced_paragraph_only_reads_each_closer_run_once(self):
        class Counted(str):
            reads = 0

            def __getitem__(self, key):
                value = super().__getitem__(key)
                self.reads += len(value)
                return value

        part = "来た！" + "】" * 12
        source = Counted(part * 512)
        rows = [_n(part)] * 512
        self.assertTrue(pq._matches_region_partition([_n(source)], rows))
        self.assertLess(source.reads, 4 * len(source))
        self.assertTrue(pq.is_completed_prefix_matching(rows, [source], 1))
        self.assertFalse(pq.is_completed_prefix_matching(rows[:-1], [source], 1))

    @example(["夜色渐深。", "巷子里一片寂静。"])
    @given(st.lists(st.builds(str.__add__, st.text("春夏秋冬あウ한글", min_size=1, max_size=8),
                              st.sampled_from(("。", "，", "……", "——", "――", "！", "？", ".", "!", "?"))),
                    min_size=2, max_size=10))
    def test_every_sentence_is_preserved_once(self, parts):
        source = "".join(parts)
        rows = list(map(_n, parts))
        self.assertTrue(pq.is_completed_prefix_matching(rows, [source], 1))
        self.assertFalse(pq.is_completed_prefix_matching([*rows, rows[-1]], [source], 1))
        self.assertFalse(pq.is_completed_prefix_matching(rows[1:], [source], 1))

    def test_recovery_offers_the_split_and_refuses_a_changed_row(self):
        harness = _Step1CancelHarness("\n\n".join([_SOURCE, PARA_B, PARA_C]), chunk_size=500)
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(_exact_regions)
        self.assertTrue(cancelled)
        self.assertEqual(["quote_presegmented"], checkpoint["resolutions"])
        rows = [*_ROWS[:2], *checkpoint["segmented"][1:]]
        saved = dict(checkpoint, segmented=rows, segment_chunk_counts=[len(rows)])
        self.assertEqual([], _refusal_fields(harness, saved))
        changed = dict(saved, segmented=[_n("夜色渐浅。"), *rows[1:]])
        self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, changed))

    def test_region_comparison_checks_retained_marks_with_its_source(self):
        source = "“出发。别等。”"
        source_without_regions = "出发。别等。"
        regions = [{"type": None, "text": "出发。别等。"}]
        analyses = [{"checkpoint_regions": regions}]
        clean = [_s("出发。"), _s("别等。")]
        self.assertEqual((2, True), pq._get_region_checkpoint_match(clean, 0, regions, source=source))
        self.assertEqual(2, pq._get_ordinary_range_end(clean, 0, [source], analyses))
        for rows in (
                [_s("“出发。"), _s("别等。”")],
                [_s("“出发。"), _s("别等。")],
                [_s("出发。"), _s("别等。”")]):
            with self.subTest(rows=rows):
                self.assertEqual((None, False),
                                 pq._get_region_checkpoint_match(rows, 0, regions, source=source))
                self.assertIsNone(pq._get_ordinary_range_end(rows, 0, [source], analyses))
        # Without source the legacy region spelling still strips paired marks.
        self.assertEqual((2, True), pq._get_region_checkpoint_match(
            [_s("“出发。"), _s("别等。”")], 0, regions))
        self.assertFalse(pq._are_unspaced_checkpoint_marks_matching(
            [_n("出发。"), _n("别等。")], 0, 2, source))
        self.assertTrue(pq._are_unspaced_checkpoint_marks_matching(
            [_n("“出发。"), _n("别等。")], 0, 2, source_without_regions))

    def test_recovery_checks_retained_delimiters_when_a_speech_splits(self):
        source = "他一挥手。小王说：“走吧。明天见。”"
        harness = _Step1CancelHarness("\n\n".join([source, PARA_B, PARA_C]), chunk_size=500)
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(_exact_regions)
        self.assertTrue(cancelled)
        self.assertEqual(["quote_presegmented"], checkpoint["resolutions"])
        self.assertEqual([_n("他一挥手。小王说："), _s("走吧。明天见。")], checkpoint["segmented"][:2])
        tail = checkpoint["segmented"][2:]
        narrator = [_n("他一挥手。"), _n("小王说：")]
        clean = [*narrator, _s("走吧。"), _s("明天见。")]
        for rows, expected in (
                (clean, []),
                ([*narrator, _s("“走吧。"), clean[-1]], ["checkpoint.segmented"]),
                ([*clean[:-1], _s("明天见。”")], ["checkpoint.segmented"]),
                ([clean[0], _n("小王说：“走吧。"), clean[-1]], ["checkpoint.segmented"]),
                ([clean[0], _s("小王说：“走吧。"), clean[-1]], ["checkpoint.segmented"]),
                ([clean[0], _n("小王说：“走吧。明天见。”")], ["checkpoint.segmented"])):
            with self.subTest(rows=rows):
                saved = dict(checkpoint, segmented=[*rows, *tail], segment_chunk_counts=[len(rows) + len(tail)])
                self.assertEqual(expected, _refusal_fields(harness, saved))
