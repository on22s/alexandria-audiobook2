"""Whole-book decoding, repair and original byte identity on synthetic prose."""
import codecs
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unicodedata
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

    def test_implausible_mojibake_rewrites_leave_clean_utf8_unchanged(self):
        # Issue #4535: ftfy 6.3.1 proposes macroman -> utf-8 for "\u201d\u00df" -> "ӧ"
        # and similar punctuation + European-letter pairs. Verify both real ftfy (when
        # installed) and a deterministic fake ftfy so minimal environments exercise the gate.
        clean_samples = (
            "\u201d\u00df",
            "We saw \u201d\u00df in the note.",
            "\u201d\u00e9\u201d\u00fc",
            "\u00bb\u00fc",
            "\u00df\u201dbX",
            "\u201cCaf\u00e9\u201d\u201c",
        )
        for sample in clean_samples:
            with self.subTest(live=sample):
                self.assertEqual((sample, "utf-8"), get_decoded_source_text(sample.encode("utf-8")))
                self.assertEqual(
                    (sample, "utf-8-sig"),
                    get_decoded_source_text(codecs.BOM_UTF8 + sample.encode("utf-8")),
                )

        spurious_proposals = (
            ("\u201d\u00df", "\u04e7", [("encode", "macroman"), ("decode", "utf-8")]),
            (
                "We saw \u201d\u00df in the note.",
                "We saw \u04e7 in the note.",
                [("encode", "macroman"), ("decode", "utf-8")],
            ),
            ("\u201d\u00e9\u201d\u00fc", "\u04ce\u04df", [("encode", "macroman"), ("decode", "utf-8")]),
            ("\u201d\u00df \u201d\u00e9 \u201d\u00fc", "\u04e7 \u04ce \u04df", [("encode", "macroman"), ("decode", "utf-8")]),
            ("\u00bb\u00fc", "\u021f", [("encode", "macroman"), ("decode", "utf-8")]),
            ("\u00df\u201dbX", "\u07d4bX", [("encode", "sloppy-windows-1252"), ("decode", "utf-8")]),
            ("\u201cCaf\u00e9\u201d\u201c", "\u201cCaf\u9513", [("apply", "decode_inconsistent_utf8")]),
            ("\u00ef\u201d\u00a9", "\uf529", [("encode", "sloppy-windows-1252"), ("decode", "utf-8")]),
            (
                "caf\u00c3\u00a9 caf\u00c3\u00a9 caf\u00c3\u00a9 \u00ef\u201d\u00a9",
                "caf\u00e9 caf\u00e9 caf\u00e9 \uf529",
                [("encode", "sloppy-windows-1252"), ("decode", "utf-8")],
            ),
            ("\u00f7\u00ea", "\u0590", [("encode", "macroman"), ("decode", "utf-8")]),
            ("e\u0301 e\u0301 e\u0301 \u201d\u00df", "\u00e9 \u00e9 \u00e9 \u04e7", [("encode", "macroman"), ("decode", "utf-8")]),
            ("e\u0301 " * 8 + "\u201d\u00df", "\u00e9 " * 8 + "\u04e7", [("encode", "macroman"), ("decode", "utf-8")]),
            ("\u00df\u201d\u00c5\u00ab", "\u07d4\u016b", [("encode", "sloppy-windows-1252"), ("decode", "utf-8")]),
            (
                "caf\u00c3\u00a9 caf\u00c3\u00a9 caf\u00c3\u00a9 \u00df\u201d",
                "caf\u00e9 caf\u00e9 caf\u00e9 \u07d4",
                [("apply", "decode_inconsistent_utf8")],
            ),
        )
        for sample, mangled, explanation in spurious_proposals:
            fake = SimpleNamespace(
                fix_and_explain=Mock(return_value=SimpleNamespace(text=mangled, explanation=explanation))
            )
            with self.subTest(spurious=sample), patch.dict(sys.modules, ftfy=fake):
                self.assertEqual((sample, "utf-8"), get_decoded_source_text(sample.encode("utf-8")))
                self.assertEqual(
                    (sample, "utf-8-sig"),
                    get_decoded_source_text(codecs.BOM_UTF8 + sample.encode("utf-8")),
                )

        # Positive controls: genuine macroman, latin-1, cp1252, and multi-char non-Latin
        # repairs still pass through the acceptance check.
        genuine_proposals = (
            ("caf\u221a\u00a9", "caf\u00e9", [("encode", "macroman"), ("decode", "utf-8")]),
            ("\u201a\u00c4\u00faHello\u201a\u00c4\u00f9", "\u201cHello\u201d", [("encode", "macroman"), ("decode", "utf-8")]),
            ("caf\u00c3\u00a9", "caf\u00e9", [("encode", "latin-1"), ("decode", "utf-8")]),
            ("\u00d0\u0178\u00d1\u20ac\u00d0\u00b8\u00d0\u00b2\u00d0\u00b5\u00d1\u201a", "\u041f\u0440\u0438\u0432\u0435\u0442",
             [("encode", "sloppy-windows-1252"), ("decode", "utf-8")]),
            ("\u00e6\u2014\u00a5\u00e6\u0153\u00ac\u00e8\u00aa\u017e", "\u65e5\u672c\u8a9e",
             [("encode", "sloppy-windows-1252"), ("decode", "utf-8")]),
            ("\u0393\u03b5\u03b9\u03b1".encode("utf-8").decode("latin-1"), "\u0393\u03b5\u03b9\u03b1",
             [("encode", "latin-1"), ("decode", "utf-8")]),
            ("\u3042\u3044\u3046".encode("utf-8").decode("latin-1"), "\u3042\u3044\u3046",
             [("encode", "latin-1"), ("decode", "utf-8")]),
            ("\ud55c\uad6d\uc5b4".encode("utf-8").decode("latin-1"), "\ud55c\uad6d\uc5b4",
             [("encode", "latin-1"), ("decode", "utf-8")]),
            ("\u00ac\u00a8", "\u00ac", [("encode", "macroman"), ("decode", "utf-8")]),
        )
        for damaged, repaired, explanation in genuine_proposals:
            fake = SimpleNamespace(
                fix_and_explain=Mock(return_value=SimpleNamespace(text=repaired, explanation=explanation))
            )
            with self.subTest(genuine=damaged), patch.dict(sys.modules, ftfy=fake):
                self.assertEqual((repaired, "utf-8"), get_decoded_source_text(damaged.encode("utf-8")))

    def assert_damaged_book_is_repaired(self, book, codec):
        """Feed one double-encoded book through the reader with ftfy's proposal, and live when installed."""
        damaged = book.encode("utf-8").decode(codec)
        self.assertNotEqual(book, damaged)
        proposal = SimpleNamespace(
            text=book, explanation=[("encode", codec), ("decode", "utf-8")])
        fake = SimpleNamespace(fix_and_explain=Mock(return_value=proposal))
        with patch.dict(sys.modules, ftfy=fake):
            self.assertEqual((book, "utf-8"), get_decoded_source_text(damaged.encode("utf-8")))
        if importlib.util.find_spec("ftfy") is not None:
            self.assertEqual((book, "utf-8"), get_decoded_source_text(damaged.encode("utf-8")))

    def test_rare_marks_and_scripts_do_not_veto_the_repair_of_a_damaged_book(self):
        # The #4535 guard must judge the whole repair. One invisible mark, scene
        # break or rare letter used to leave every garbled line of a book in place.
        prose = "\u201cIt\u2019s late,\u201d she said. The caf\u00e9 \u2014 her caf\u00e9 \u2014 was shut.\n"
        books = {
            "byte order mark": "\ufeff" + prose,
            "byte order mark only": "\ufeffThe cafe was shut.\n",
            "direction marks": prose + "The word \u05ea\u05d5\u200f\u200e means whale.\n",
            "zero width space": prose + "One\u200bword.\n",
            "joined emoji": prose + "\U0001f468\u200d\U0001f469\u200d\U0001f467\n",
            "scene breaks": "He left.\n\n\u25c6\n\nShe stayed.\n\n\u25c6\n",
            "private use glyph": prose * 3 + "\ue010\n",
            "one emoji": "Great \U0001f600\n",
            "one rare letter": "It\u2019s the pho\u031b shop. " + "He\u2019s in. " * 20,
            "Romanian": "\u0218tiu c\u0103 e\u0219ti aici \u0219i a\u0219tept s\u0103 vii. \u00cen \u021bar\u0103 e bine.",
            "Vietnamese": "T\u00f4i kh\u00f4ng bi\u1ebft anh \u1ea5y \u0111\u00e3 \u0111i \u0111\u00e2u. Vi\u1ec7t Nam l\u00e0 m\u1ed9t n\u01b0\u1edbc \u0111\u1eb9p.",
            "Hindi": "\u0928\u092e\u0938\u094d\u0924\u0947, \u0906\u092a \u0915\u0948\u0938\u0947 \u0939\u0948\u0902?",
            "Thai": "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\u0e23\u0e31\u0e1a \u0e27\u0e31\u0e19\u0e19\u0e35\u0e49\u0e2d\u0e32\u0e01\u0e32\u0e28\u0e14\u0e35\u0e21\u0e32\u0e01",
        }
        for name, book in books.items():
            with self.subTest(book=name):
                self.assert_damaged_book_is_repaired(unicodedata.normalize("NFC", book), "latin-1")

    def test_accidental_pairs_stay_rejected_in_number_or_in_variety(self):
        book = "caf\u00e9 \u2014 \u201chi\u201d, it\u2019s " * 3
        cases = (
            # Four different accidents in one short text.
            ("the\u2014\u00e0 to\u201d\u00ec sat\u2018\u00e7and a\u2019\u00f2",
             "the\u0448 to\u04d3 sat\u050dand a\u0558"),
            # One accident repeated through a text.
            ("Spa\u201d\u00df. " * 9, "Spa\u04e7. " * 9),
            # A long repair that also guesses at lost bytes.
            (book.encode("utf-8").decode("latin-1") + "\u00e2\u20ac?", book + "\ufffd?"),
        )
        for sample, guess in cases:
            fake = SimpleNamespace(fix_and_explain=Mock(return_value=SimpleNamespace(text=guess)))
            with self.subTest(sample=sample), patch.dict(sys.modules, ftfy=fake):
                self.assertEqual((sample, "utf-8"), get_decoded_source_text(sample.encode("utf-8")))

    @given(rare=st.characters(min_codepoint=0xA0, exclude_categories=("Cs",),
                              exclude_characters="\ufffd"),
           position=st.integers(min_value=0, max_value=60))
    @example(rare="\ufeff", position=0)
    @example(rare="\u200e", position=30)
    @example(rare="\u25c6", position=30)
    @example(rare="\u1e5b", position=30)
    @example(rare="\ue010", position=30)
    def test_no_single_character_vetoes_the_repair_of_a_damaged_book(self, rare, position):
        prose = "\u201cIt\u2019s late,\u201d she said. The caf\u00e9 \u2014 her caf\u00e9 \u2014 was shut.\n" * 2
        book = unicodedata.normalize("NFC", prose[:position] + rare + prose[position:])
        proposal = SimpleNamespace(text=book, explanation=[("encode", "latin-1"), ("decode", "utf-8")])
        fake = SimpleNamespace(fix_and_explain=Mock(return_value=proposal))
        with patch.dict(sys.modules, ftfy=fake):
            damaged = book.encode("utf-8").decode("latin-1")
            self.assertEqual((book, "utf-8"), get_decoded_source_text(damaged.encode("utf-8")))

    @given(st.text(alphabet=" abcXYZéüß水💡\r\n\t“”’Ａ？ﬁﬂ&;", max_size=100))
    @example(_CLEAN)
    @example("Synthetic “book” with a café and a decomposed e\u0301.")
    @example("\u201d\u00df")
    @example("We saw \u201d\u00df in the note.")
    @example("\u201d\u00e9\u201d\u00fc")
    @example("\u00df\u201dbX")
    @example("\u201cCaf\u00e9\u201d\u201c")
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
