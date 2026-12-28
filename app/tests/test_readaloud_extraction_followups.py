"""Read-aloud vs. script extraction: ruby, inserted TOC titles, split files.

Synthetic EPUBs only. The script for each case is made the way AA2 makes
it: routers.script.extract_epub_text, one entry per paragraph (dialogue
split from narration), project.group_into_chunks, speech preparation.
Qwen mode uses one simulated aligner token per spoken word, or per
character for Han/kana: these tests check mapping and SMIL timing, not the
model. Each case here refused on main at c675b04f (ruby was read twice).
"""
import io
import os
import re
import sys
import tempfile
import unicodedata
import unittest
import xml.etree.ElementTree as ET
import zipfile
from unittest import mock

from hypothesis import example, given, strategies as st

import alexandria_alignment
import epub_readaloud
import project
from epub_readaloud import build_epub_readaloud, get_spoken_text, get_xhtml_segments, validate_epub_readaloud
from routers.script import extract_epub_text
from ruby_text import RubyCollector, _is_kana_reading, get_ruby_spoken_text
from tests import hypothesis_profile

SMIL = "{http://www.w3.org/ns/SMIL}"
QUOTE = re.compile(r"(“[^”]*”|「[^」]*」)")
HAN_OR_KANA = re.compile(r"[぀-ヿ㐀-鿿]")


def _epub(bodies, toc_label="Chapter One", lang="en", *, svg=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        archive.writestr("META-INF/container.xml",
                         '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:'
                         'opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/'
                         'content.opf"/></rootfiles></container>')
        items = "".join(f'<item id="c{i}" href="ch{i}.xhtml" media-type="application/xhtml+xml"/>'
                        for i in range(len(bodies)))
        spine = "".join(f'<itemref idref="c{i}"/>' for i in range(len(bodies)))
        if svg is not None:
            items += '<item id="pic" href="pic.svg" media-type="image/svg+xml"/>'
            spine += '<itemref idref="pic"/>'
        archive.writestr("OEBPS/content.opf",
                         '<?xml version="1.0" encoding="UTF-8"?><package xmlns="http://www.idpf.org/'
                         '2007/opf" version="3.0" unique-identifier="id"><metadata xmlns:dc="http://'
                         'purl.org/dc/elements/1.1/"><dc:identifier id="id">urn:test:ra</dc:identifier>'
                         f'<dc:title>Synthetic</dc:title><dc:language>{lang}</dc:language></metadata>'
                         '<manifest><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" '
                         f'properties="nav"/>{items}</manifest><spine>{spine}</spine></package>')
        archive.writestr("OEBPS/nav.xhtml",
                         '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub='
                         '"http://www.idpf.org/2007/ops"><head><title>Nav</title></head><body><nav '
                         f'epub:type="toc"><ol><li><a href="ch0.xhtml">{toc_label}</a></li></ol></nav>'
                         '</body></html>')
        for i, body in enumerate(bodies):
            archive.writestr(f"OEBPS/ch{i}.xhtml",
                             '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><head>'
                             f'<title>c</title></head><body>{body}</body></html>')
        if svg is not None:
            archive.writestr("OEBPS/pic.svg", svg)
    return buffer.getvalue()


def _script(epub):
    text = extract_epub_text("synthetic.epub", archive_bytes=epub)
    text = text if isinstance(text, str) else text[0]
    entries = []
    for paragraph in (line.strip() for line in text.splitlines()):
        for piece in QUOTE.split(paragraph):
            if piece.strip():
                speaker = "ALICE" if QUOTE.fullmatch(piece.strip()) else "NARRATOR"
                entries.append({"speaker": speaker, "text": piece.strip(), "instruct": ""})
    return text, project.group_into_chunks(entries)


def _tokens(prepared, seconds=0.25):
    words = []
    for word in re.findall(r"[\w']+", prepared.replace("’", "")):
        words.extend(word if HAN_OR_KANA.search(word) else [word])
    return [{"text": w, "start_time": i * seconds, "end_time": (i + 1) * seconds}
            for i, w in enumerate(words)]


def _build(epub, *, qwen, cancel_check=None):
    _text, chunks = _script(epub)
    entries, aligned, frame, rate = [], [], 0, 24000
    for index, chunk in enumerate(chunks):
        prepared = get_spoken_text(chunk["text"])
        tokens = _tokens(prepared)
        length = int((len(tokens) * 0.25 + 0.05) * rate)
        entries.append({"index": index, "prepared_text": prepared, "start_frame": frame,
                        "end_frame": frame + length, "sample_rate": rate})
        aligned.append({"tokens": tokens})
        frame += length + rate // 10
    result, _report = build_epub_readaloud(
        retained_epub_bytes=epub, audio_bytes=b"\xff\xfbmp3", audio_filename="audiobook.mp3",
        script_entries=entries, aligned_rows=aligned if qwen else None, cancel_check=cancel_check)
    validate_epub_readaloud(result)
    return result


def _clips(result, name):
    with zipfile.ZipFile(io.BytesIO(result)) as archive:
        smil = ET.fromstring(archive.read(f"OEBPS/{name}.smil"))
    return [(par.find(SMIL + "text").get("src").split("#")[1],
             par.find(SMIL + "audio").get("clipBegin"), par.find(SMIL + "audio").get("clipEnd"))
            for par in smil.iter(SMIL + "par")]


class RubyTests(unittest.TestCase):
    """A kana reading is spoken in place of its base, once, on both sides."""

    def test_spoken_form_rule(self):
        self.assertEqual("かんじ", get_ruby_spoken_text([("漢字", "かんじ")]))
        self.assertEqual("マジ", get_ruby_spoken_text([("本気", "マジ")]))
        self.assertEqual("かんじ", get_ruby_spoken_text([("漢", "かん"), ("字", "じ")]))
        # A non-kana reading (pinyin, a gloss) is dropped; the base is kept.
        self.assertEqual("中国", get_ruby_spoken_text([("中国", "zhōngguó")]))
        self.assertEqual("後", get_ruby_spoken_text([("後", None)]))

    def test_extraction_reads_the_kana_once(self):
        body = '<h1>第一章</h1><p><ruby><rb>本気</rb><rp>(</rp><rt>マジ</rt><rp>)</rp></ruby>だ。</p>'
        text, _chunks = _script(_epub([body], toc_label="第一章", lang="ja"))
        self.assertIn("マジだ。", text)
        self.assertNotIn("本気", text)
        self.assertNotIn("(", text)

    def test_read_aloud_builds_in_both_modes(self):
        body = ('<h1>第一章</h1><p><ruby>漢字<rt>かんじ</rt></ruby>を読んだ。それから寝た。</p>'
                '<p>朝が来た。</p>')
        epub = _epub([body], toc_label="第一章", lang="ja")
        _build(epub, qwen=False)
        clips = _clips(_build(epub, qwen=True), "ch0")
        # Heading, the ruby paragraph as one clip (its spoken text differs
        # from its characters), and the plain paragraph.
        self.assertEqual(3, len(clips), clips)

    def test_nfd_kana_readings_replace_base_and_return_nfc(self):
        # Issue #4019: decomposed kana with U+3099 / U+309A must count as kana
        # and normalize to NFC so alignment, pronunciation, and read-aloud agree.
        cases = (
            ("漢字", "か\u3099", "が"),
            ("漢字", unicodedata.normalize("NFD", "がぎぐげご"), "がぎぐげご"),
            ("漢字", unicodedata.normalize("NFD", "ぱぴぷぺぽ"), "ぱぴぷぺぽ"),
            ("本気", unicodedata.normalize("NFD", "バビブベボ"), "バビブベボ"),
            ("本気", unicodedata.normalize("NFD", "パピプペポ"), "パピプペポ"),
            ("漢字", "ウ\u3099", "ヴ"),
            ("漢字", "う\u3099", "ゔ"),
            ("漢字", "ワ\u3099", "ヷ"),
            ("漢字", "あゝ\u3099カヽ\u3099", "あゞカヾ"),
            ("漢字", "  か\u3099んし\u3099  ", "がんじ"),
        )
        for base, reading, expected in cases:
            with self.subTest(reading=reading):
                self.assertTrue(_is_kana_reading(reading))
                self.assertEqual(expected, get_ruby_spoken_text([(base, reading)]))

        # Non-kana glosses and malformed combining sequences stay rejected.
        for reading in (
            "",
            "   ",
            "zhōngguó",
            "English gloss",
            "123",
            "漢字",
            "か\u30991",
            "\u3099",
            "\u309a",
            "か \u3099",
            "か\u3099\u3099",
            "a\u3099",
            "漢\u3099",
            "あ\u3099",
            "ん\u3099",
            "カ\u309a",
            "ｶﾞ",
            "ﾊﾟ",
            "ｳﾞ",
            "ｶ\u3099",
            "㋐",
            "㌀",
        ):
            with self.subTest(rejected=reading):
                self.assertFalse(_is_kana_reading(reading))
                self.assertEqual("漢字", get_ruby_spoken_text([("漢字", reading)]))

        # A combining mark split across collector chunks still composes, and <rp> stays dropped.
        collector = RubyCollector()
        collector.add("漢字")
        collector.start_tag("rp")
        collector.add("(")
        collector.end_tag("rp")
        collector.start_tag("rt")
        collector.add("か")
        collector.add("\u3099")
        collector.end_tag("rt")
        collector.start_tag("rp")
        collector.add(")")
        collector.end_tag("rp")
        self.assertEqual("が", collector.finish())

    def test_nfd_ruby_end_to_end_extraction_and_read_aloud(self):
        body = (
            '<h1>第一章</h1>'
            '<p><ruby><rb>漢字</rb><rp>(</rp><rt>か\u3099んし\u3099</rt><rp>)</rp></ruby>を読んだ。'
            '<ruby>本気<rp>(</rp><rt>マシ\u3099</rt><rp>)</rp></ruby>だ。</p>'
            '<p><ruby>中国<rp>(</rp><rt>China</rt><rp>)</rp></ruby>に行った。</p>'
        )
        epub = _epub([body], toc_label="第一章", lang="ja")
        text, _chunks = _script(epub)
        self.assertIn("がんじを読んだ。マジだ。", text)
        self.assertIn("中国に行った。", text)
        self.assertNotIn("漢字", text)
        self.assertNotIn("本気", text)
        self.assertNotIn("China", text)
        self.assertNotIn("(", text)
        self.assertNotIn("\u3099", text)
        _build(epub, qwen=False)
        clips = _clips(_build(epub, qwen=True), "ch0")
        self.assertEqual(3, len(clips), clips)

    def test_script_saved_before_nfd_readings_still_exports(self):
        # Before #4019 a decomposed reading was dropped, so an older script speaks the base.
        ruby = "<ruby>漢<rt>か\u3099ん</rt>字<rt>じ</rt></ruby>"
        for extra, older_words in (("", ""), ("<center>one</center><center>two</center>", "onetwo")):
            body = f"<h1>第一章</h1><p>{ruby}を読んだ。</p>{extra}<p>次の行。</p>"
            epub = _epub([body], toc_label="第一章", lang="ja")
            for older, exports in (("漢じを読んだ。", True), ("漢字を読んだ。", False), ("感じを読んだ。", False)):
                lines = [line for line in ("第一章", older, older_words, "次の行。") if line]
                chunks = project.group_into_chunks(
                    [{"speaker": "NARRATOR", "text": line, "instruct": ""} for line in lines])
                for qwen in (False, True):
                    with self.subTest(older=older, extra=extra, qwen=qwen), \
                            mock.patch(f"{__name__}._script", return_value=("", chunks)):
                        if exports:
                            with zipfile.ZipFile(io.BytesIO(_build(epub, qwen=qwen))) as archive:
                                published = archive.read("OEBPS/ch0.xhtml").decode()
                            self.assertIn("か\u3099ん", published)
                        else:
                            with self.assertRaisesRegex(ValueError, "No unambiguous synchronization"):
                                _build(epub, qwen=qwen)

    def test_older_script_with_an_inserted_title_in_a_chunk_still_exports(self):
        # A contents label that the chapter lacks is spoken before its paragraph,
        # and a label that ends a sentence shares a chunk with it.
        ruby = "<ruby>漢字<rt>か\u3099んし\u3099</rt></ruby>"
        cases = (  # chapter, contents label, script from before #4019
            (f"<p>{ruby}を読んだ。</p>", "朝は来る。", "朝は来る。 漢字を読んだ。"),
            (f"<p>{ruby}だ。</p><center>一</center><center>二</center>", "朝は来る。", "朝は来る。 漢字だ。 一二"),
            # The reading now carries the label; the older words did not.
            (f"<h1>{ruby}</h1><p>次の行。</p>", "がんじ", "がんじ 漢字 次の行。"),
        )
        for body, label, older in cases:
            epub = _epub([body], toc_label=label, lang="ja")
            for text, exports in ((older, True), (older.replace("漢字", "感じ"), False)):
                chunks = project.group_into_chunks([{"speaker": "NARRATOR", "text": text, "instruct": ""}])
                self.assertEqual(1, len(chunks))
                for qwen in (False, True):
                    with self.subTest(text=text, qwen=qwen), \
                            mock.patch(f"{__name__}._script", return_value=("", chunks)):
                        if exports:
                            _build(epub, qwen=qwen)
                        else:
                            with self.assertRaises(ValueError):
                                _build(epub, qwen=qwen)

    def test_an_older_title_page_listed_by_its_reading_still_exports(self):
        # The new reading of the title page equals its contents label, which the
        # older script speaks before the old words. Only the next file shows that.
        ruby = "<ruby>学校<rt>がっこう</rt></ruby>"
        split = "<ruby>学校<rt>か<span>゙</span>っこう</rt></ruby>"  # no part of it can be composed alone
        rest = f'<p id="here">{split}だ。<select><option>一</option><option>二</option></select></p>'
        cases = (
            ([f"<h1>{ruby}</h1>", "<p>朝が来た。</p>"], "がっこう", ("がっこう", "学校", "朝が来た。")),
            (["<p>朝が来た。</p>", f"<p>{ruby}</p>"], 'がっこう</a></li><li><a href="ch1.xhtml">がっこう',
             ("がっこう", "朝が来た。", "がっこう", "学校")),
            ([f"<p>朝が来た。</p>{rest}", rest], "朝が来た。", ("朝が来た。", "学校だ。一二", "学校だ。一二")),
        )
        for bodies, label, lines in cases:
            chunks = [{"speaker": "NARRATOR", "text": line, "instruct": ""} for line in lines]
            for qwen in (False, True):
                with self.subTest(lines=lines, qwen=qwen), \
                        mock.patch(f"{__name__}._script", return_value=("", chunks)):
                    result = _build(_epub(bodies, toc_label=label, lang="ja"), qwen=qwen)
                    with zipfile.ZipFile(io.BytesIO(result)) as archive:
                        chapters = [archive.read(f"OEBPS/ch{i}.xhtml").decode() for i in (0, 1)]
                    self.assertEqual("".join(bodies).count('id="here"'), "".join(chapters).count('id="here"'))

    def test_an_older_script_that_does_not_fit_names_the_real_place(self):
        # The refusal of the new reading stops at the first decomposed reading.
        ruby = "<ruby>漢字<rt>がんじ</rt></ruby>"
        cases = (  # chapters, script from before #4019, what the refusal must name
            ([f"<p>{ruby}だ。</p><p>次の行。</p>"], ("漢字だ。", "次の章。"), "EPUB '行', spoken '章'"),
            ([f"<p>{ruby}だ。次の行。</p>"], ("漢字だ。次の章。",), "EPUB '行', spoken '章'"),
            ([f"<p>{ruby}だ。</p><p>次の行。</p>"], ("漢字だ。",), "script exhausted"),
            ([f'<p>{ruby}だ。<b hidden="hidden">{ruby}と秘密。</b>次の行。</p>'],
             ("漢字だ。漢字と秘密。次の行。",), "The EPUB hides '漢 字 と 秘 密' in audio chunk 1"),
            ([f"<p>{ruby}だ。</p>", "<p>次の行。</p>"], ("漢字だ。次の行。",), "build in Qwen mode"),
        )
        for bodies, lines, place in cases:
            chunks = [{"speaker": "NARRATOR", "text": line, "instruct": ""} for line in lines]
            with self.subTest(place=place), mock.patch(f"{__name__}._script", return_value=("", chunks)), \
                    self.assertRaises(ValueError) as refused:
                _build(_epub(bodies, toc_label="", lang="ja"), qwen=False)
            with self.subTest(place=place):
                self.assertIn(place, str(refused.exception))
        # A new script is refused by the words of the new reading.
        chunks = [{"speaker": "NARRATOR", "text": "がんじだ。次の章。", "instruct": ""}]
        with mock.patch(f"{__name__}._script", return_value=("", chunks)), \
                self.assertRaisesRegex(ValueError, "'がんじだ。次の行。'.*EPUB '行', spoken '章'"):
            _build(_epub([f"<p>{ruby}だ。次の行。</p>"], toc_label="", lang="ja"), qwen=False)
        # Cancelling during either try reports cancellation instead of a mismatch refusal.
        cancel_cases = (
            ([f"<h1>第一章</h1><p>{ruby}だ。</p><p>次の行。</p>"], "第一章", ("第一章", "漢字だ。", "次の行。"), True),
            ([f"<p>{ruby}だ。</p>", "<p>次の行。</p>"], "", ("がんじだ。次の行。",), False),
        )
        for bodies, label, lines, succeeds in cancel_cases:
            epub = _epub(bodies, toc_label=label, lang="ja")
            entries = [{"index": i, "prepared_text": get_spoken_text(line),
                        "start_frame": i * 24000, "end_frame": (i + 1) * 24000, "sample_rate": 24000}
                       for i, line in enumerate(lines)]
            checks = []
            try:
                build_epub_readaloud(
                    retained_epub_bytes=epub, audio_bytes=b"\xff\xfbmp3", audio_filename="audiobook.mp3",
                    script_entries=entries, cancel_check=lambda c=checks: c.append(1) and False)
            except ValueError:
                self.assertFalse(succeeds)
            self.assertGreater(len(checks), 1)
            for stop in range(1, len(checks) + 1):
                seen = []
                with self.subTest(lines=lines, cancel_at=stop), \
                        self.assertRaisesRegex(ValueError, "^EPUB read-aloud cancelled.$"):
                    build_epub_readaloud(
                        retained_epub_bytes=epub, audio_bytes=b"\xff\xfbmp3", audio_filename="audiobook.mp3",
                        script_entries=entries, cancel_check=lambda s=stop, c=seen: c.append(1) or len(c) == s)

    def test_only_the_reading_is_normalized(self):
        # A name's variant character and a base in NFD stay as the book has them.
        for base in ("\ufa19", "か\u3099"):
            self.assertEqual(base * 2, get_ruby_spoken_text([(base, "gloss"), (base, None)]))
        # NFKC would split these four accepted kana signs into other characters.
        for reading in "゛゜ゟヿ":
            self.assertEqual("が" + reading, get_ruby_spoken_text([("漢", "か\u3099" + reading)]))

    def test_bouten_and_standalone_marks_keep_base_and_preserve_real_furigana(self):
        # Issue #4338: bouten emphasis dots and standalone iteration, voicing,
        # prolonged-sound, or punctuation marks carry no kana letter (Lo), so
        # they must keep the base text instead of replacing kanji.
        for reading in (
            "・",
            "・・",
            " ・ ",
            "ヽ",
            "ヾ",
            "ゝ",
            "ゞ",
            "ゝゞ",
            "ヽヾ",
            "ゝ\u3099ヽ\u3099",
            "゛",
            "゜",
            "゛゜",
            "ー",
            "ーー",
            "゠",
            "・ー",
            "・゛",
            "ゝ・",
            "﹅",
            "﹆",
            "◦",
            "●",
            "◎",
            "▲",
            "△",
            "◉",
            "○",
            "·",
            "•",
            "･",
            "ｰ",
            "〱",
            "〲",
            "々",
        ):
            with self.subTest(rejected=reading):
                self.assertFalse(_is_kana_reading(reading))
                self.assertEqual("絶対", get_ruby_spoken_text([("絶対", reading)]))
                self.assertEqual("絶対", get_ruby_spoken_text([("絶", reading), ("対", reading)]))

        # Genuine furigana containing prolonged marks, iteration marks, middle
        # dots, double hyphens, voicing signs, or kana digraphs still replace
        # the base text.
        for base, reading, expected in (
            ("珈琲", "コーヒー", "コーヒー"),
            ("拉麺", "ラーメン", "ラーメン"),
            ("五十鈴", "いすゞ", "いすゞ"),
            ("心", "こゝろ", "こゝろ"),
            ("音", "ハヽ", "ハヽ"),
            ("悪魔", "デーモン・ロード", "デーモン・ロード"),
            ("名", "ジャン゠バルジャン", "ジャン゠バルジャン"),
            ("叫", "あ゛", "あ゛"),
            ("漢字", "か\u3099゛", "が゛"),
            ("より", "ゟ", "ゟ"),
            ("こと", "ヿ", "ヿ"),
        ):
            with self.subTest(accepted=reading):
                self.assertTrue(_is_kana_reading(reading))
                self.assertEqual(expected, get_ruby_spoken_text([(base, reading)]))

        # Mixed pair keeps the kanji for the bouten half and uses the real reading.
        self.assertEqual("かん字", get_ruby_spoken_text([("漢", "かん"), ("字", "・")]))

    def test_bouten_ruby_end_to_end_across_all_epub_readers(self):
        body = (
            "<h1>第一章</h1>"
            "<p>それは<ruby>絶<rt>・</rt></ruby><ruby>対<rt>・</rt></ruby>に無理だ。</p>"
            "<p><ruby>重要<rt>・・</rt></ruby>な<ruby>件<rt>゛</rt></ruby>だ。</p>"
            "<p><ruby>強調<rt>ゝゞ</rt></ruby>と<ruby>記号<rt>゠</rt></ruby>と<ruby>長音<rt>ー</rt></ruby>。</p>"
            "<p><ruby>珈琲<rt>コーヒー</rt></ruby>と<ruby>五十鈴<rt>いすゞ</rt></ruby>と<ruby>心<rt>こゝろ</rt></ruby>。</p>"
            "<p><ruby>悪魔<rt>デーモン・ロード</rt></ruby>。</p>"
            "<p><ruby>漢<rt>かん</rt><rp>(</rp><rt>じ</rt><rp>)</rp></ruby>？</p>"
        )
        # Include media-type on rootfile so ebooklib (alexandria_alignment.load_epub)
        # accepts the archive as well as epub_readaloud and routers.script.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
            archive.writestr(
                "META-INF/container.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                '<rootfiles><rootfile full-path="OEBPS/content.opf" '
                'media-type="application/oebps-package+xml"/></rootfiles></container>',
            )
            archive.writestr(
                "OEBPS/content.opf",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
                '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                '<dc:identifier id="id">urn:test:bouten</dc:identifier>'
                '<dc:title>Synthetic</dc:title><dc:language>ja</dc:language></metadata>'
                '<manifest><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
                '<item id="c0" href="ch0.xhtml" media-type="application/xhtml+xml"/></manifest>'
                '<spine><itemref idref="c0"/></spine></package>',
            )
            archive.writestr(
                "OEBPS/nav.xhtml",
                '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE html>'
                '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="ja">'
                '<head><title>Nav</title></head><body><nav epub:type="toc"><ol>'
                '<li><a href="ch0.xhtml">第一章</a></li></ol></nav></body></html>',
            )
            archive.writestr(
                "OEBPS/ch0.xhtml",
                '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE html>'
                '<html xmlns="http://www.w3.org/1999/xhtml" lang="ja">'
                f'<head><title>Ch</title></head><body>{body}</body></html>',
            )
        epub = buf.getvalue()
        expected_lines = [
            "第一章",
            "それは絶対に無理だ。",
            "重要な件だ。",
            "強調と記号と長音。",
            "コーヒーといすゞとこゝろ。",
            "デーモン・ロード。",
            "かんじ？",
        ]

        # 1. epub_readaloud segment extraction + both build modes.
        _root, segs, *_ = get_xhtml_segments(epub, "OEBPS/ch0.xhtml")
        self.assertEqual(expected_lines, [s["text"] for s in segs])
        _build(epub, qwen=False)
        clips = _clips(_build(epub, qwen=True), "ch0")
        self.assertEqual(len(expected_lines), len(clips), clips)

        # 2. routers.script EPUB extractor.
        script_text, _chunks = _script(epub)
        for line in expected_lines:
            self.assertIn(line, script_text)
        self.assertNotIn("・・", script_text)
        self.assertNotIn("珈琲", script_text)
        self.assertNotIn("五十鈴", script_text)

        # 3. alexandria_alignment EPUB loader.
        fd, path = tempfile.mkstemp(suffix=".epub")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(epub)
            aligned_text = alexandria_alignment.load_epub(path)
        finally:
            os.unlink(path)
        for line in expected_lines:
            self.assertIn(line, aligned_text)
        self.assertNotIn("・・", aligned_text)
        self.assertNotIn("珈琲", aligned_text)
        self.assertNotIn("五十鈴", aligned_text)

    def test_older_rule_preserves_pre_4019_bouten_and_standalone_marks(self):
        # older_rule=True must match pre-#4019 behavior on standalone marks
        # while still rejecting decomposed kana and whitespace-only readings.
        for reading in ("・", "・・", " ・ ", "ー", "ゝ", "ゞ", "ヽ", "ヾ", "゛", "゜", "゠"):
            with self.subTest(older_accepted=reading):
                self.assertTrue(_is_kana_reading(reading, older_rule=True))
                self.assertEqual(reading.strip(), get_ruby_spoken_text([("絶対", reading)], older_rule=True))
        for reading in ("", "   ", "か\u3099", "ゝ\u3099", "English"):
            with self.subTest(older_rejected=reading):
                self.assertFalse(_is_kana_reading(reading, older_rule=True))
                self.assertEqual("絶対", get_ruby_spoken_text([("絶対", reading)], older_rule=True))

        # A pre-#4019 saved script for a book with both NFD furigana and bouten
        # or standalone marks still exports via older_ruby=True.
        body = (
            "<h1>第一章</h1>"
            "<p><ruby>漢字<rt>か\u3099んし\u3099</rt></ruby>は"
            "<ruby>絶<rt>・</rt></ruby><ruby>対<rt>・</rt></ruby>に"
            "<ruby>強<rt>ー</rt></ruby>だ。</p>"
        )
        epub = _epub([body], toc_label="第一章", lang="ja")
        older_chunks = project.group_into_chunks([
            {"speaker": "NARRATOR", "text": "第一章", "instruct": ""},
            {"speaker": "NARRATOR", "text": "漢字は・・にーだ。", "instruct": ""},
        ])
        for qwen in (False, True):
            with self.subTest(older_export_qwen=qwen), \
                    mock.patch(f"{__name__}._script", return_value=("", older_chunks)):
                _build(epub, qwen=qwen)

        # Without decomposed readings, a pre-#4338 script whose kanji was
        # replaced by bouten dots fails closed instead of syncing dropped words.
        bouten_only = _epub(
            ["<h1>第一章</h1><p>それは<ruby>絶<rt>・</rt></ruby><ruby>対<rt>・</rt></ruby>に無理だ。</p>"],
            toc_label="第一章", lang="ja",
        )
        stale_chunks = project.group_into_chunks([
            {"speaker": "NARRATOR", "text": "第一章", "instruct": ""},
            {"speaker": "NARRATOR", "text": "それは・・に無理だ。", "instruct": ""},
        ])
        for qwen in (False, True):
            with self.subTest(stale_bouten_refused_qwen=qwen), \
                    mock.patch(f"{__name__}._script", return_value=("", stale_chunks)):
                with self.assertRaisesRegex(ValueError, "No unambiguous synchronization"):
                    _build(bouten_only, qwen=qwen)

    def test_older_script_with_bouten_chapter_before_nfd_chapter(self):
        # Issue #4338 (Low 1): a pre-#4019 script can refuse on an earlier
        # bouten-only chapter before the first chapter with an NFD reading.
        bouten_ch = "<h1>第一章</h1><p><ruby>絶<rt>・</rt></ruby><ruby>対<rt>・</rt></ruby>に。</p>"
        nfd_ch = "<p><ruby>漢字<rt>か\u3099んし\u3099</rt></ruby>だ。</p>"
        nfc_ch = "<p><ruby>漢字<rt>かんじ</rt></ruby>だ。</p>"
        epub = _epub([bouten_ch, nfd_ch], toc_label="第一章", lang="ja")
        older_chunks = [
            {"speaker": "NARRATOR", "text": line, "instruct": ""}
            for line in ("第一章", "・・に。", "漢字だ。")
        ]
        for qwen in (False, True):
            with self.subTest(case="positive_bouten_before_nfd", qwen=qwen), \
                    mock.patch(f"{__name__}._script", return_value=("", older_chunks)):
                result = _build(epub, qwen=qwen)
                with zipfile.ZipFile(io.BytesIO(result)) as archive:
                    published = archive.read("OEBPS/ch1.xhtml").decode()
                self.assertIn("か\u3099んし\u3099", published)

        # Negative: pre-#4338 bouten script with no NFD reading anywhere in the
        # book still fails closed in both timing modes.
        no_nfd_epub = _epub([bouten_ch, nfc_ch], toc_label="第一章", lang="ja")
        stale_chunks = [
            {"speaker": "NARRATOR", "text": line, "instruct": ""}
            for line in ("第一章", "・・に。", "かんじだ。")
        ]
        for qwen in (False, True):
            with self.subTest(case="negative_bouten_no_nfd", qwen=qwen), \
                    mock.patch(f"{__name__}._script", return_value=("", stale_chunks)):
                with self.assertRaisesRegex(ValueError, "No unambiguous synchronization"):
                    _build(no_nfd_epub, qwen=qwen)

        # Negative: an NFD reading in a non-narrated spine item (linear="no" or
        # navigation document) must not trigger the pre-#4019 retry.
        for label, item_attrs, ref_attrs in (
            ("non_linear", "", 'linear="no"'),
            ("nav_in_spine", 'properties="nav"', ""),
        ):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
                archive.writestr(
                    "META-INF/container.xml",
                    '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:'
                    'opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/'
                    'content.opf"/></rootfiles></container>')
                extra_manifest = (
                    '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
                    '<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
                    if not item_attrs else
                    f'<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml" {item_attrs}/>'
                )
                archive.writestr(
                    "OEBPS/content.opf",
                    '<?xml version="1.0" encoding="UTF-8"?><package xmlns="http://www.idpf.org/'
                    '2007/opf" version="3.0" unique-identifier="id"><metadata xmlns:dc="http://'
                    'purl.org/dc/elements/1.1/"><dc:identifier id="id">urn:test:ra</dc:identifier>'
                    '<dc:title>Synthetic</dc:title><dc:language>ja</dc:language></metadata>'
                    '<manifest><item id="c0" href="ch0.xhtml" media-type="application/xhtml+xml"/>'
                    f'{extra_manifest}</manifest>'
                    f'<spine><itemref idref="c0"/><itemref idref="c1" {ref_attrs}/></spine></package>')
                if not item_attrs:
                    archive.writestr(
                        "OEBPS/nav.xhtml",
                        '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub='
                        '"http://www.idpf.org/2007/ops"><head><title>Nav</title></head><body><nav '
                        'epub:type="toc"><ol><li><a href="ch0.xhtml">第一章</a></li></ol></nav>'
                        '</body></html>')
                archive.writestr(
                    "OEBPS/ch0.xhtml",
                    '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><head>'
                    f'<title>c</title></head><body>{bouten_ch}</body></html>')
                ch1_body = (
                    f'{nfd_ch}' if not item_attrs else
                    '<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">'
                    f'<ol><li><a href="ch0.xhtml">第一章</a></li></ol></nav>{nfd_ch}'
                )
                archive.writestr(
                    "OEBPS/ch1.xhtml",
                    '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><head>'
                    f'<title>c</title></head><body>{ch1_body}</body></html>')
            non_narrated_epub = buf.getvalue()
            for qwen in (False, True):
                with self.subTest(case=label, qwen=qwen), \
                        mock.patch(f"{__name__}._script", return_value=("", older_chunks)):
                    with self.assertRaisesRegex(ValueError, "No unambiguous synchronization"):
                        _build(non_narrated_epub, qwen=qwen)


class RubyRetryTests(unittest.TestCase):
    """A mismatch on bouten can justify a book-wide retry only with visible evidence."""

    bouten = "<h1>第一章</h1><p><ruby>絶<rt>・</rt></ruby><ruby>対<rt>・</rt></ruby>に。</p>"
    ruby = "<ruby>漢字<rt>か\u3099んし\u3099</rt></ruby>"
    plain = "<p>次だ。</p>"
    refusal = "No unambiguous synchronization for spine text: '絶対に。'.*EPUB '絶', spoken 'に'"

    def _export(self, epub, qwen, *tail, cancel_check=None):
        chunks = [{"text": line} for line in ("第一章", "・・に。", *tail)]
        with mock.patch(f"{__name__}._script", return_value=("", chunks)):
            return _build(epub, qwen=qwen, cancel_check=cancel_check)

    def _assert_no_retry(self, epub, qwen, *tail):
        with mock.patch.object(epub_readaloud, "_build_epub_readaloud",
                               wraps=epub_readaloud._build_epub_readaloud) as build:
            with self.assertRaisesRegex(ValueError, self.refusal):
                self._export(epub, qwen, *tail)
        self.assertFalse(any(call.kwargs.get("older_ruby") for call in build.call_args_list))

    def _damage_last_member(self, epub):
        # Flip the CRC of the last member in the central directory, leaving its data intact.
        damaged = bytearray(epub)
        damaged[damaged.rindex(b"PK\x01\x02") + 16] ^= 1
        with zipfile.ZipFile(io.BytesIO(damaged)) as archive:
            self.assertEqual(archive.namelist()[-1], archive.testzip())
        return bytes(damaged)

    def test_unreadable_chapter_preserves_first_mismatch(self):
        damaged = self._damage_last_member(_epub([self.bouten, self.plain], toc_label="第一章", lang="ja"))
        malformed = _epub([self.bouten, "<p>", f"<p>{self.ruby}だ。</p>"], toc_label="第一章", lang="ja")
        for qwen in (False, True):
            with self.subTest(qwen=qwen, error="CRC"):
                self._assert_no_retry(damaged, qwen, "次だ。")
            with self.subTest(qwen=qwen, error="malformed before visible ruby"):
                self._assert_no_retry(malformed, qwen, "漢字だ。")

    def test_archive_failures_never_replace_a_sync_refusal(self):
        epub = _epub([self.bouten, self.plain], toc_label="第一章", lang="ja")
        for error in (*alexandria_alignment.EPUB_CORRUPT_ARCHIVE_ERRORS, OSError, EOFError,
                      *epub_readaloud._EXTRA_CORRUPT_ZIP_ERRORS, epub_readaloud._ExportCancelledError):
            def read(book, path, failure=error, **kwargs):
                if path == "OEBPS/ch1.xhtml":
                    raise failure("interrupted read")
                return get_xhtml_segments(book, path, **kwargs)

            with self.subTest(error=error), mock.patch.object(epub_readaloud, "get_xhtml_segments", read):
                if error is epub_readaloud._ExportCancelledError:
                    with self.assertRaisesRegex(error, "interrupted read"):
                        self._export(epub, False, "次だ。")
                else:
                    self._assert_no_retry(epub, False, "次だ。")

    def test_damage_after_visible_ruby_still_preserves_first_mismatch(self):
        # The scan can find evidence before the retry reaches the damaged member.
        for body in (self.plain, "<p>"):
            data = _epub([self.bouten, f"<p>{self.ruby}だ。</p>", body], toc_label="第一章", lang="ja")
            if body == self.plain:
                data = self._damage_last_member(data)
            for qwen in (False, True):
                with self.subTest(body=body, qwen=qwen), self.assertRaisesRegex(ValueError, self.refusal):
                    self._export(data, qwen, "漢字だ。", "次だ。")

    def test_failed_svg_read_on_retry_preserves_mismatch_unless_cancelled(self):
        bodies = [self.bouten, f"<p>{self.ruby}だ。</p>"]
        epub = _epub(bodies, toc_label="第一章", lang="ja", svg='<svg xmlns="http://www.w3.org/2000/svg"/>')
        damaged = self._damage_last_member(epub)
        probe = epub_readaloud._svg_has_text

        def read(*args, **kwargs):
            nonlocal failed
            try:
                return probe(*args, **kwargs)
            except zipfile.BadZipFile:
                failed = True
                raise

        def cancel_check():
            return cancel and failed

        for qwen in (False, True):
            with self.subTest(qwen=qwen, intact=True):
                self._export(epub, qwen, "漢字だ。")
            for cancel in (False, True):
                failed = False
                error = epub_readaloud._ExportCancelledError if cancel else ValueError
                message = "EPUB read-aloud cancelled" if cancel else self.refusal
                with self.subTest(qwen=qwen, cancel=cancel), \
                        mock.patch.object(epub_readaloud, "_svg_has_text", read):
                    with self.assertRaisesRegex(error, message):
                        self._export(damaged, qwen, "漢字だ。", cancel_check=cancel_check)
                    self.assertTrue(failed)

    def test_malformed_svg_is_tolerated_only_on_the_primary_read(self):
        epub = _epub([self.bouten, f"<p>{self.ruby}だ。</p>"], toc_label="第一章", lang="ja", svg="<svg>")
        current = [{"text": line} for line in ("第一章", "絶対に。", "がんじだ。")]
        for qwen in (False, True):
            with self.subTest(qwen=qwen, older=False), mock.patch(f"{__name__}._script", return_value=("", current)):
                _build(epub, qwen=qwen)
            with self.subTest(qwen=qwen, older=True), self.assertRaisesRegex(ValueError, self.refusal):
                self._export(epub, qwen, "漢字だ。")

    def test_late_archive_errors_preserve_the_first_mismatch(self):
        epub = _epub([self.bouten, f"<p>{self.ruby}だ。</p>"], toc_label="第一章", lang="ja",
                     svg='<svg xmlns="http://www.w3.org/2000/svg"/>')
        for qwen in (False, True):
            for failure in (OSError, ValueError, ET.ParseError, epub_readaloud._ExportCancelledError):
                with self.subTest(qwen=qwen, failure=failure), mock.patch.object(
                        epub_readaloud, "_stream_retained_member", side_effect=failure("late failure")) as copy:
                    if failure is epub_readaloud._ExportCancelledError:
                        with self.assertRaisesRegex(failure, "late failure"):
                            self._export(epub, qwen, "漢字だ。")
                    else:
                        with self.assertRaisesRegex(ValueError, self.refusal):
                            self._export(epub, qwen, "漢字だ。")
                    copy.assert_called_once()

    def test_retry_still_reports_timing_and_coverage_errors_after_matching(self):
        epub = _epub([self.bouten, f"<p>{self.ruby}だ。</p>"], toc_label="第一章", lang="ja")
        for qwen in (False, True):
            with self.subTest(qwen=qwen), self.assertRaisesRegex(ValueError, "outside spine coverage"):
                self._export(epub, qwen, "漢字だ。", "余分だ。")
        tokens = _tokens
        with mock.patch(f"{__name__}._tokens", side_effect=lambda text: [] if "漢" in text else tokens(text)), \
                self.assertRaisesRegex(ValueError, "Alignment returned no tokens"):
            self._export(epub, True, "漢字だ。")

    def test_cancel_at_end_of_last_scan_read_wins_even_on_error(self):
        def read(book, path, **kwargs):
            nonlocal cancelled
            try:
                return get_xhtml_segments(book, path, **kwargs)
            finally:
                if path == "OEBPS/ch1.xhtml":
                    cancelled = True

        def cancel_check():
            return cancelled

        for body in (self.plain, "<p>", f"<p>{self.ruby}だ。</p>"):
            epub = _epub([self.bouten, body], toc_label="第一章", lang="ja")
            for qwen in (False, True):
                cancelled = False
                with self.subTest(body=body, qwen=qwen), \
                        mock.patch.object(epub_readaloud, "get_xhtml_segments", read), \
                        self.assertRaises(epub_readaloud._ExportCancelledError):
                    self._export(epub, qwen, "次だ。", cancel_check=cancel_check)

    @given(depth=st.integers(0, 5), attr=st.sampled_from((
        'hidden="hidden"', 'aria-hidden="true"', 'style="display: none !important"',
        'style="visibility: hidden"', 'style="visibility: collapse"')),
        qwen=st.booleans())
    @example(depth=0, attr='hidden="hidden"', qwen=False)
    @example(depth=1, attr='aria-hidden="true"', qwen=True)
    @example(depth=2, attr='style="display:none"', qwen=False)
    @example(depth=1, attr='style="visibility:hidden"', qwen=True)
    def test_hidden_ruby_never_authorizes_a_stale_bouten_script(self, depth, attr, qwen):
        nested = "<span>" * depth + self.ruby + "</span>" * depth
        hidden = f"<div {attr}><p>{nested}</p></div>"
        # Check evidence both in the mismatching chapter and in the unread one.
        for bodies in ([self.bouten + hidden, self.plain], [self.bouten, hidden + self.plain]):
            self._assert_no_retry(_epub(bodies, toc_label="第一章", lang="ja"), qwen, "次だ。")

    def test_visibility_inherits_but_visible_descendants_can_restore_readings(self):
        reading = "と&#x3099;り"
        visible = f'<ruby>鳥<rt style="visibility:visible">{reading}</rt></ruby>'
        for qwen in (False, True):
            for hidden in (
                f'<ruby>鳥<rt style="visibility:hidden">{reading}</rt></ruby>',
                f'<ruby style="visibility:collapse">鳥<rt>{reading}</rt></ruby>',
                f'<ruby>鳥<rt style="VISIBILITY: hidden !important; visibility:visible">{reading}</rt></ruby>',
                f'<ruby>鳥<rt style="visibility:hidden"><span style="visibility:visible"/>{reading}</rt></ruby>',
                f'<span style="display:none">{visible}</span>',
                f'<span hidden="">{visible}</span>',
                f'<span aria-hidden="true">{visible}</span>',
            ):
                with self.subTest(qwen=qwen, hidden=hidden):
                    epub = _epub([self.bouten, f"<p>{hidden}だ。</p>"], toc_label="第一章", lang="ja")
                    self._assert_no_retry(epub, qwen, "鳥だ。")
            for value in ("hidden", "collapse"):
                body = f'<div style="visibility:{value}"><p>{self.ruby}だ。</p></div>'
                with self.subTest(qwen=qwen, ancestor=value):
                    self._assert_no_retry(_epub([self.bouten, body], toc_label="第一章", lang="ja"), qwen, "漢字だ。")
            for ruby in (visible, f'<ruby>鳥<rt><span style="visibility:visible">{reading}</span></rt></ruby>'):
                with self.subTest(qwen=qwen, restored=ruby):
                    body = f'<div style="visibility:hidden"><p>{ruby}だ。</p></div>'
                    result = self._export(_epub([self.bouten, body], toc_label="第一章", lang="ja"), qwen, "鳥だ。")
                    with zipfile.ZipFile(io.BytesIO(result)) as archive:
                        self.assertEqual(2, sum(name.endswith(".smil") for name in archive.namelist()))

    def test_only_newly_recognized_kana_can_authorize_the_older_rule(self):
        for qwen in (False, True):
            for reading in ("oiseau e&#x301;", "ゝ&#x3099;", "ヽ&#x3099;", "と&#x3099;り gloss"):
                body = f"<p><ruby>鳥<rt>{reading}</rt></ruby>だ。</p>"
                for bodies in ([self.bouten + body], [self.bouten, body]):
                    with self.subTest(qwen=qwen, reading=reading, chapters=len(bodies)):
                        self._assert_no_retry(_epub(bodies, toc_label="第一章", lang="ja"), qwen, "鳥だ。")
            # The visible reading must actually change the narrated words.
            for base, reading in (("どり", "と&#x3099;り"),
                                  ("鳥", 'と&#x3099;り<span style="visibility:hidden">gloss</span>')):
                body = f"<p><ruby>{base}<rt>{reading}</rt></ruby>だ。</p>"
                with self.subTest(qwen=qwen, base=base):
                    self._assert_no_retry(_epub([self.bouten, body], toc_label="第一章", lang="ja"), qwen, base + "だ。")
            # A different pair in the same ruby cannot supply the change.
            for pairs, line in (
                ("どり<rt>と&#x3099;り</rt>強<rt>・</rt>", "どり・だ。"),
                ('どり<rt>と&#x3099;り</rt>鳥<rt style="visibility:hidden">と&#x3099;り</rt>', "どり鳥だ。"),
                (f"{self.ruby}<rt>あさ</rt>", "あさだ。"),
            ):
                with self.subTest(qwen=qwen, pairs=pairs):
                    body = f"<p><ruby>{pairs}</ruby>だ。</p>"
                    self._assert_no_retry(_epub([self.bouten, body], toc_label="第一章", lang="ja"), qwen, line)
            for pairs, line in (("鳥<rt>と&#x3099;り</rt>強<rt>・</rt>", "鳥・だ。"), (self.ruby, "漢字だ。")):
                with self.subTest(qwen=qwen, changed=pairs):
                    body = f"<p><ruby>{pairs}</ruby>だ。</p>"
                    self._export(_epub([self.bouten, body], toc_label="第一章", lang="ja"), qwen, line)

    def test_only_visible_parts_of_inline_readings_count(self):
        for qwen in (False, True):
            for ruby in (f'<span hidden="">{self.ruby}</span>次',
                         '<ruby>次<rt aria-hidden="true">か\u3099</rt></ruby>',
                         '<ruby>次<rt><span hidden="">か\u3099</span></rt></ruby>',
                         '<ruby>次<rt><span style="display:none">か\u3099</span></rt></ruby>'):
                with self.subTest(qwen=qwen, ruby=ruby):
                    epub = _epub([self.bouten, f"<p>{ruby}だ。</p>"], toc_label="第一章", lang="ja")
                    self._assert_no_retry(epub, qwen, "次だ。")
            # The tail of a hidden child still completes a visible reading.
            visible = '<p><ruby>漢字<rt>か<span hidden="">省</span>\u3099んじ</rt></ruby>だ。</p>'
            result = self._export(_epub([self.bouten, visible], toc_label="第一章", lang="ja"), qwen, "漢字だ。")
            with zipfile.ZipFile(io.BytesIO(result)) as archive:
                self.assertEqual(2, sum(name.endswith(".smil") for name in archive.namelist()))


_KANA_ALPHABET = "".join(
    chr(cp) for cp in range(0x3041, 0x3100)
    if unicodedata.name(chr(cp), "").startswith(("HIRAGANA", "KATAKANA"))
)
_KANA_LETTERS = "".join(
    ch for ch in _KANA_ALPHABET if unicodedata.category(ch) == "Lo"
)
_KANA_MARKS = "".join(
    ch for ch in _KANA_ALPHABET if unicodedata.category(ch) != "Lo"
)
_VOICED_KANA = "".join(
    ch for ch in _KANA_ALPHABET if len(unicodedata.normalize("NFD", ch)) > 1
)
_KANA_READING_WITH_VOICED = st.builds(
    lambda prefix, letter, voiced, suffix, lead, trail: f"{lead}{prefix}{letter}{voiced}{suffix}{trail}",
    prefix=st.text(alphabet=_KANA_ALPHABET + " ", max_size=6),
    letter=st.sampled_from(_KANA_LETTERS),
    voiced=st.text(alphabet=_VOICED_KANA, min_size=1, max_size=6),
    suffix=st.text(alphabet=_KANA_ALPHABET + " ", max_size=6),
    lead=st.sampled_from(("", " ", "\t", "\u3000")),
    trail=st.sampled_from(("", " ", "\t", "\u3000")),
)
_NON_KANA_READING = st.one_of(
    st.builds(
        lambda before, bad, after: f"{before}{bad}{after}",
        before=st.text(alphabet=_KANA_ALPHABET + " \u3099\u309a", max_size=4),
        bad=st.text(alphabet="abcdefghijklmnopqrstuvwxyzABC0123456789漢字ō", min_size=1, max_size=6),
        after=st.text(alphabet=_KANA_ALPHABET + " \u3099\u309a", max_size=4),
    ),
    st.builds(
        lambda prefix, mark, suffix: f"{prefix}{mark}{suffix}",
        prefix=st.sampled_from(("", " ", "か ", "ハ ", "a", "漢", "か\u3099", "あ")),
        mark=st.sampled_from(("\u3099", "\u309a")),
        suffix=st.text(alphabet=_KANA_ALPHABET, max_size=3),
    ),
)
_BASE_TEXT = st.text(alphabet="漢字本気中国語ABC", min_size=1, max_size=6)


class RubyPropertyTests(unittest.TestCase):
    """Property checks for NFC/NFD kana equivalence and non-kana rejection."""

    def test_property_tests_use_the_shared_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, item in configured.items():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item, name)

    @given(base=_BASE_TEXT, reading=_KANA_READING_WITH_VOICED)
    @example(base="漢字", reading="か\u3099")
    @example(base="本気", reading="ハ\u309aヒ\u309aフ\u309aヘ\u309aホ\u309a")
    @example(base="漢字", reading="ウ\u3099")
    @example(base="漢字", reading="  か\u3099んし\u3099  ")
    def test_property_nfc_nfd_kana_equivalence(self, base, reading):
        nfc = unicodedata.normalize("NFC", reading)
        nfd = unicodedata.normalize("NFD", reading)
        expected = nfc.strip()
        self.assertTrue(_is_kana_reading(nfc))
        self.assertTrue(_is_kana_reading(nfd))
        self.assertEqual(expected, get_ruby_spoken_text([(base, nfc)]))
        self.assertEqual(expected, get_ruby_spoken_text([(base, nfd)]))

        collector = RubyCollector()
        collector.add(base)
        collector.start_tag("rp")
        collector.add("(")
        collector.end_tag("rp")
        collector.start_tag("rt")
        collector.add(nfd)
        collector.end_tag("rt")
        collector.start_tag("rp")
        collector.add(")")
        collector.end_tag("rp")
        self.assertEqual(expected, collector.finish())

    @given(
        base=_BASE_TEXT,
        reading=_NON_KANA_READING,
        rp_open=st.sampled_from(("(", "（", "[")),
        rp_close=st.sampled_from((")", "）", "]")),
    )
    @example(base="中国", reading="zhōngguó", rp_open="(", rp_close=")")
    @example(base="漢字", reading="English gloss", rp_open="(", rp_close=")")
    @example(base="漢字", reading="\u3099", rp_open="（", rp_close="）")
    @example(base="漢字", reading="か \u3099", rp_open="(", rp_close=")")
    @example(base="漢字", reading="か\u30991", rp_open="(", rp_close=")")
    @example(base="漢字", reading="漢\u3099", rp_open="(", rp_close=")")
    def test_property_non_kana_readings_keep_base_and_rp_dropped(self, base, reading, rp_open, rp_close):
        self.assertFalse(_is_kana_reading(reading))
        self.assertEqual(base, get_ruby_spoken_text([(base, reading)]))

        collector = RubyCollector()
        collector.add(base)
        collector.start_tag("rp")
        collector.add(rp_open)
        collector.end_tag("rp")
        collector.start_tag("rt")
        collector.add(reading)
        collector.end_tag("rt")
        collector.start_tag("rp")
        collector.add(rp_close)
        collector.end_tag("rp")
        self.assertEqual(base, collector.finish())

    @given(
        base=_BASE_TEXT,
        reading=st.text(alphabet=_KANA_MARKS + " \t\u3000", min_size=1, max_size=8),
    )
    @example(base="絶対", reading="・")
    @example(base="絶対", reading="・・")
    @example(base="絶対", reading="ゝゞ")
    @example(base="絶対", reading="゛゜ー゠")
    def test_property_standalone_kana_marks_keep_base(self, base, reading):
        for form in (reading, unicodedata.normalize("NFD", reading)):
            self.assertFalse(_is_kana_reading(form))
            self.assertEqual(base, get_ruby_spoken_text([(base, form)]))


class InsertedTocTitleTests(unittest.TestCase):
    """Extraction speaks a TOC label the chapter body does not contain."""

    def test_title_is_spoken_but_not_highlighted(self):
        epub = _epub(["<p>The hall was quiet.</p><p>Nobody moved.</p>"])
        text, chunks = _script(epub)
        self.assertTrue(text.startswith("Chapter One"), text)  # the inserted label
        for qwen in (False, True):
            clips = _clips(_build(epub, qwen=qwen), "ch0")
            # No clip for the title: the first clip starts after its audio.
            self.assertNotEqual("00:00:00.000", clips[0][1], (qwen, clips))
        self.assertGreaterEqual(len(chunks), 2)

    def test_heading_in_the_text_still_gets_its_clip(self):
        epub = _epub(["<h1>Chapter One</h1><p>The hall was quiet.</p>"])
        clips = _clips(_build(epub, qwen=False), "ch0")
        self.assertEqual("00:00:00.000", clips[0][1], clips)
        self.assertEqual(2, len(clips), clips)


class ChapterSplitAcrossFilesTests(unittest.TestCase):
    """Calibre-style split: narration merges into one chunk across files."""

    EPUB = _epub(["<h1>Chapter One</h1><p>The hall was quiet.</p><p>Nobody moved.</p>",
                  "<p>Then the bell rang.</p><p>Everyone stood up.</p>"])

    def test_one_chunk_really_crosses_the_files(self):
        _text, chunks = _script(self.EPUB)
        self.assertTrue(any("Nobody moved. Then the bell rang." in c["text"] for c in chunks),
                        [c["text"] for c in chunks])

    def test_qwen_times_each_file_from_its_own_words(self):
        result = _build(self.EPUB, qwen=True)
        first, second = _clips(result, "ch0"), _clips(result, "ch1")
        self.assertEqual(3, len(first), first)
        self.assertEqual(2, len(second), second)
        # The second file starts where the first file's words end: no gap
        # invented, no overlap.
        self.assertLessEqual(first[-1][2], second[0][1], (first, second))

    def test_chunk_timed_mode_refuses_with_the_reason(self):
        with self.assertRaisesRegex(ValueError, "continues from one EPUB file into the next"):
            _build(self.EPUB, qwen=False)

    def test_next_file_with_different_words_refuses(self):
        epub = _epub(["<h1>Chapter One</h1><p>The hall was quiet.</p>",
                      "<p>Then the bell rang.</p>"])
        _text, chunks = _script(epub)
        tampered = _epub(["<h1>Chapter One</h1><p>The hall was quiet.</p>",
                          "<p>Then the gong rang.</p>"])
        entries = []
        for index, chunk in enumerate(chunks):
            prepared = get_spoken_text(chunk["text"])
            entries.append({"index": index, "prepared_text": prepared, "start_frame": index * 24000,
                            "end_frame": (index + 1) * 24000, "sample_rate": 24000})
        aligned = [{"tokens": _tokens(entry["prepared_text"], seconds=0.1)} for entry in entries]
        with self.assertRaises(ValueError):
            build_epub_readaloud(retained_epub_bytes=tampered, audio_bytes=b"\xff\xfbmp3",
                                 audio_filename="audiobook.mp3", script_entries=entries,
                                 aligned_rows=aligned)


if __name__ == "__main__":
    unittest.main()
