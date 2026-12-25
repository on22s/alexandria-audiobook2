"""Read-aloud vs. script extraction: ruby, inserted TOC titles, split files.

Synthetic EPUBs only. The script for each case is made the way AA2 makes
it: routers.script.extract_epub_text, one entry per paragraph (dialogue
split from narration), project.group_into_chunks, speech preparation.
Qwen mode uses one simulated aligner token per spoken word, or per
character for Han/kana: these tests check mapping and SMIL timing, not the
model. Each case here refused on main at c675b04f (ruby was read twice).
"""
import io
import re
import sys
import unicodedata
import unittest
import xml.etree.ElementTree as ET
import zipfile
from unittest import mock

from hypothesis import example, given, strategies as st

import project
from epub_readaloud import build_epub_readaloud, get_spoken_text, validate_epub_readaloud
from routers.script import extract_epub_text
from ruby_text import RubyCollector, _is_kana_reading, get_ruby_spoken_text
from tests import hypothesis_profile

SMIL = "{http://www.w3.org/ns/SMIL}"
QUOTE = re.compile(r"(“[^”]*”|「[^」]*」)")
HAN_OR_KANA = re.compile(r"[぀-ヿ㐀-鿿]")


def _epub(bodies, toc_label="Chapter One", lang="en"):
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


def _build(epub, *, qwen):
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
        script_entries=entries, aligned_rows=aligned if qwen else None)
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
            ("漢字", "ゝ\u3099ヽ\u3099", "ゞヾ"),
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


_KANA_ALPHABET = "".join(
    chr(cp) for cp in range(0x3041, 0x3100)
    if unicodedata.name(chr(cp), "").startswith(("HIRAGANA", "KATAKANA"))
)
_VOICED_KANA = "".join(
    ch for ch in _KANA_ALPHABET if len(unicodedata.normalize("NFD", ch)) > 1
)
_KANA_READING_WITH_VOICED = st.builds(
    lambda prefix, voiced, suffix, lead, trail: f"{lead}{prefix}{voiced}{suffix}{trail}",
    prefix=st.text(alphabet=_KANA_ALPHABET + " ", max_size=6),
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
