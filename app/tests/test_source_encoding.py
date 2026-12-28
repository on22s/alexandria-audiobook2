"""Whole-book decoding, repair and original byte identity on synthetic prose."""
import codecs
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401 - install the shared deterministic profile
from dialogue_spans import spoken_spans
from generation_completion import get_generation_input
from source_encoding import get_decoded_source_text
from three_pass_generate import get_prepared_source


_SIGNED = (
    (codecs.BOM_UTF8, "utf-8", "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16-le", "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16-be", "utf-16"),
    (codecs.BOM_UTF32_LE, "utf-32-le", "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32-be", "utf-32"),
)
_PROSE = "The tide came in and flooded the path by the lighthouse. Our little boat rose with the waves."
_JAPANESE = "小さな船が静かな海を渡っていきました。港では子どもたちが手を振っています。明日は何をしようかな。"
_RUSSIAN = "Сегодня ранним утром мы отправились в лес за грибами. Возле лесной тропинки дети увидели маленького ежа."
_CHINESE = "猫悄悄地爬上了屋顶，抬头望着满天的星星。小女孩在花园里寻找她心爱的猫。"
_CLEAN = "“It’s ﬁne,” she said. ＡＢＣ（本）？ &amp; &lt; &#65; ﬂower…\r\nCafé — déjà vu.\r"


class SourceEncodingTests(unittest.TestCase):
    def test_unicode_bypasses_the_detector_and_consumes_one_signature(self):
        detector = Mock()
        detector.from_bytes.return_value.best.return_value = None
        with patch.dict(sys.modules, charset_normalizer=detector):
            for text in ("", _PROSE, _JAPANESE, "“A café” 🐈\n", "Visible \ufffd damage"):
                self.assertEqual((text, "utf-8"), get_decoded_source_text(text.encode()))
                for bom, codec, label in _SIGNED:
                    with self.subTest(codec=codec, text=text):
                        self.assertEqual((text, label), get_decoded_source_text(bom + text.encode(codec)))
            for codec in ("utf-16-le", "utf-16-be"):
                self.assertEqual((_PROSE, codec), get_decoded_source_text(_PROSE.encode(codec)))
        detector.from_bytes.assert_not_called()

    def test_broken_signed_sources_never_fall_through_to_a_legacy_codec(self):
        for bom, codec, label in _SIGNED:
            with self.subTest(codec=codec):
                raw = bom + "Hé".encode(codec)[:-1]
                self.assertEqual(("H\ufffd", label + "/replace"), get_decoded_source_text(raw))

    def test_book_encodings_preserve_whole_sentences(self):
        for codec, text in (
            ("cp1252", "“Let’s go!”"),
            ("cp1252", ("“Let’s go to the café,” she said. " + _PROSE) * 6),
            ("latin1", "« Où est passée Élodie ? » Le garçon regardait la façade du café près du pont."),
            ("shift_jis", _JAPANESE),
            ("euc_jp", _JAPANESE),
            ("gb18030", _CHINESE),
            ("big5", "貓悄悄地爬上了屋頂，抬頭望著滿天的星星。小女孩在花園裡尋找她心愛的貓。她聽見了一陣聲音。"),
            ("cp1251", _RUSSIAN),
            ("koi8_r", _RUSSIAN),
        ):
            with self.subTest(codec=codec):
                raw = text.encode(codec)
                decoded, label = get_decoded_source_text(raw)
                self.assertEqual(text, decoded)
                self.assertEqual(raw, decoded.encode(label))
                if codec in ("cp1252", "latin1"):
                    self.assertEqual("cp1252", label)

    def test_missing_libraries_keep_the_old_fallback_and_damage_visible(self):
        with patch.dict(sys.modules, charset_normalizer=None, ftfy=None):
            self.assertEqual(("café", "cp1252"), get_decoded_source_text(b"caf\xe9"))
            self.assertEqual(("a\ufffdb", "utf-8/replace"), get_decoded_source_text(b"a\x81b"))
            self.assertEqual(("cafÃ©", "utf-8"), get_decoded_source_text("cafÃ©".encode()))
            self.assertEqual((_CLEAN, "utf-16"), get_decoded_source_text(_CLEAN.encode("utf-16")))

    def test_chapter_sampling_keeps_dense_dialogue_and_the_surrounding_prose(self):
        # Five short punctuation-heavy openings coincide with the detector's
        # default samples. EUC-JP here is also strictly decodable as CP1252.
        for codec, prose in (("euc_jp", _JAPANESE), ("shift_jis", _JAPANESE), ("gb18030", _CHINESE)):
            with self.subTest(codec=codec):
                section = ("「一、二、三、四。」" * 5 + prose * 120)[:3200]
                chapter = section * 5
                raw = chapter.encode(codec)
                if codec == "euc_jp":
                    self.assertNotEqual(chapter, raw.decode("cp1252"))
                decoded, label = get_decoded_source_text(raw)
                self.assertEqual(chapter, decoded)
                self.assertEqual(raw, decoded.encode(label))

    def test_a_chapter_detector_miss_requires_prose_and_a_complete_clean_decode(self):
        detector = Mock()
        detector.from_bytes.return_value.best.return_value = None
        with patch.dict(sys.modules, charset_normalizer=detector):
            western = ("Le café est fermé. " + _PROSE) * 80
            self.assertEqual((western, "cp1252"), get_decoded_source_text(western.encode("cp1252")))
            chapter = (_CHINESE * 500 + "🌙").encode("gb18030")
            self.assertEqual((_CHINESE * 500 + "🌙", "gb18030"), get_decoded_source_text(chapter))
            for damaged in (chapter[:-1], chapter + b"\x00", chapter + b"\x1b"):
                self.assertNotEqual("gb18030", get_decoded_source_text(damaged)[1])

    def test_no_match_and_ambiguous_bytes_keep_the_previous_policy(self):
        detector = Mock()
        detector.from_bytes.return_value.best.return_value = None
        with patch.dict(sys.modules, charset_normalizer=detector):
            self.assertEqual(("café", "cp1252"), get_decoded_source_text(b"caf\xe9"))
            detector.from_bytes.assert_called_once()
            # A short detector miss lacks the chapter evidence for an override.
            short = (_CHINESE + "🌙").encode("gb18030")
            self.assertNotEqual("gb18030", get_decoded_source_text(short)[1])
        for text in ("Café", "© 2025", "« Bonjour ! »", "£50", "author’s imagination", "ÅÄÖ åäö"):
            self.assertEqual((text, "cp1252"), get_decoded_source_text(text.encode("cp1252")))
        self.assertEqual(("hello\ufffdworld", "utf-8/replace"), get_decoded_source_text(b"hello\x81world"))

    def test_both_readers_pass_one_whole_document_before_splitting_and_keep_the_raw_hash(self):
        clean = "“It’s late,” she said.\n\n“Café?”\nHe nodded."
        damaged = clean.encode().decode("latin1")
        raw = damaged.encode()
        fixer = Mock()
        fixer.fix_and_explain.return_value.text = clean
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, ftfy=fixer):
            path = Path(tmp) / "book.txt"
            path.write_bytes(raw)
            single, digest = get_generation_input(path)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
            self.assertEqual(clean, single)
            self.assertEqual(clean, get_prepared_source(str(path))[0])
            self.assertEqual(raw, path.read_bytes())
            self.assertEqual(2, fixer.fix_and_explain.call_count)
            for call in fixer.fix_and_explain.call_args_list:
                self.assertEqual((damaged,), call.args)
                for flag in ("uncurl_quotes", "unescape_html", "fix_character_width", "fix_latin_ligatures"):
                    self.assertIs(False, call.kwargs[flag])
                self.assertEqual("NFC", call.kwargs["normalization"])

    def test_installed_repair_restores_quotes_and_spans_or_preserves_input_without_ftfy(self):
        clean = "“It’s late,” she said.\n\n“Café?”\nHe nodded."
        spans = spoken_spans(clean, "paired_quotes")
        self.assertEqual(2, len(spans))
        for prose, codec in ((clean, "latin1"), ("Café déjà vu.\nIt’s a long way…", "cp1252"),
                             ("Héloïse put the café sign away.\n™\n", "cp1252")):
            with self.subTest(codec=codec):
                damaged = prose.encode().decode(codec)
                self.assertNotEqual(prose, damaged)
                decoded, label = get_decoded_source_text(damaged.encode())
                self.assertEqual("utf-8", label)
                if importlib.util.find_spec("ftfy") is None:
                    self.assertEqual(damaged, decoded)
                else:
                    self.assertEqual(prose, decoded)
                    self.assertEqual(spoken_spans(prose, "paired_quotes"), spoken_spans(decoded, "paired_quotes"))

    def test_repair_keeps_controls_and_replacement_evidence_for_preflight(self):
        for damage in ("\x00", "\x1b[31m", "\x0b", "\x80", "\x85", "\u202e", "\ufffd", "\ufffd" * 3):
            text = "Café " + damage + " here."
            self.assertEqual((text, "utf-8"), get_decoded_source_text(text.encode()))
        # The existing quote repair knows this spelling. ftfy can turn it into U+FFFD.
        self.assertEqual(("It is here.â€?", "utf-8"), get_decoded_source_text("It is here.â€?".encode()))

    @given(st.text(alphabet=" abcXYZéüß水💡\r\n\t“”’Ａ？ﬁﬂ&;", max_size=100))
    @example(_CLEAN)
    @example("Synthetic “book” with a café and a decomposed e\u0301.")
    def test_clean_unicode_prose_survives_every_signed_encoding(self, text):
        for bom, codec, label in _SIGNED:
            self.assertEqual((text, label), get_decoded_source_text(bom + text.encode(codec)))

    @given(st.sampled_from((("cp1251", _RUSSIAN), ("koi8_r", _RUSSIAN), ("shift_jis", _JAPANESE),
                           ("euc_jp", _JAPANESE), ("gb18030", _CHINESE))),
           st.sampled_from(("\r\n", "\n", "\r")), st.integers(1, 10))
    @example(("shift_jis", _JAPANESE), "\r\n", 1)
    @example(("euc_jp", _JAPANESE), "\n", 1)
    def test_legacy_paragraphs_keep_all_text_and_separators(self, sample, separator, count):
        codec, paragraph = sample
        text = separator.join([paragraph] * count)
        self.assertEqual(text, get_decoded_source_text(text.encode(codec))[0])
