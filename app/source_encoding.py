"""One source decoding policy for single-pass and three-pass generation."""
import codecs
from collections import Counter
from pathlib import Path
import re
import unicodedata


# The little-endian UTF-32 signature starts with the UTF-16 signature.
_BOMS = (
    ((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE), "utf-32"),
    ((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE), "utf-16"),
    ((codecs.BOM_UTF8,), "utf-8-sig"),
)
_CJK_ENCODINGS = ("cp932", "euc_jp", "gb18030", "big5")
_CJK_SENTENCE_END = re.compile(r"[。！？]")


def _get_cjk_chapter_encodings(raw: bytes) -> list[str]:
    """Narrow a detector miss to strict full decodes with evidence of CJK prose."""
    from utils import get_unsafe_text_controls

    candidates = []
    for encoding in _CJK_ENCODINGS:
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        # A valid byte sequence alone is weak evidence. Require predominantly
        # Han or kana text with sentence punctuation in a bounded sample.
        sample = text[:16384]
        if (_CJK_SENTENCE_END.search(sample)
                and len(re.findall(r"[ぁ-ゖァ-ヺ㐀-䶿一-鿿]", sample)) > len(sample) // 2
                and not get_unsafe_text_controls(text)
                and text.encode(encoding) == raw):
            candidates.append(encoding)
    return candidates


def _detect_legacy_source(raw: bytes) -> tuple[str, str] | None:
    try:
        from charset_normalizer import from_bytes
    except ImportError:
        return None

    # Unrestricted guesses can read a short CP1252 word as UTF-16.
    matches = from_bytes(raw, cp_isolation=["cp1252", "cp1251", "koi8_r", *_CJK_ENCODINGS])
    match = matches.best()
    if len(raw) > 5 * 512 and (match is None or (
            match.encoding in _CJK_ENCODINGS and not _CJK_SENTENCE_END.search(str(match)))):
        # Two noisy 512-byte samples can exclude a whole multibyte chapter.
        # GB18030 can also read Shift-JIS as ideographs with no sentence ends.
        # Break ties on a contiguous sample at the original noise threshold.
        candidates = _get_cjk_chapter_encodings(raw)
        if len(candidates) == 1:
            return raw.decode(candidates[0]), candidates[0]
        if candidates:
            match = from_bytes(raw, cp_isolation=candidates, steps=1, chunk_size=32768).best() or match
    if match is None or "cp1252" in match.could_be_from_charset:
        return None
    # Short strings of accents can look equally good in both Cyrillic
    # code pages. Keep the old Western reading when the evidence is weak.
    if match.encoding in ("cp1251", "koi8_r") and not match.coherence and len(matches) > 1:
        return None
    # A stray undefined byte can look like Shift-JIS punctuation in English.
    # Require a run of non-ASCII letters before switching.
    text = str(match)
    if not re.search(r"[^\W\d_a-zA-Z]{3}", text):
        return None
    return text, match.encoding


def _get_unicode_encoding(raw: bytes) -> str:
    for signatures, encoding in _BOMS:
        if raw.startswith(signatures):
            return encoding

    # ASCII prose in BOM-less UTF-16 also passes strict UTF-8. Look for
    # a majority of zero high bytes on one side, never a lone embedded NUL.
    if b"\0" in raw and len(raw) >= 4 and len(raw) % 2 == 0:
        even, odd = raw[::2].count(0), raw[1::2].count(0)
        if min(even, odd) <= len(raw) // 4 < max(even, odd):
            return "utf-16-le" if odd > even else "utf-16-be"
    return "utf-8"


def _decode_source_bytes(raw: bytes) -> tuple[str, str]:
    encoding = _get_unicode_encoding(raw)
    try:
        return raw.decode(encoding), encoding
    except UnicodeDecodeError:
        if encoding != "utf-8":
            # Keep malformed Unicode visible to the existing damage gates.
            return raw.decode(encoding, errors="replace"), encoding + "/replace"

    detected = _detect_legacy_source(raw)
    if detected is not None:
        return detected
    try:
        return raw.decode("cp1252"), "cp1252"
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), "utf-8/replace"


def is_lossy_source_encoding(encoding: str) -> bool:
    """Distinguish a decoder substitution from a literal U+FFFD in the book."""
    return encoding.endswith("/replace")


def get_legacy_source_text(raw: bytes) -> tuple[str, str]:
    """Decode as the original worker did, exclusively for saved source proofs."""
    for encoding in ("utf-8", "cp1252"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8/replace"


def _is_common_western_or_symbol(ch: str) -> bool:
    codepoint = ord(ch)
    return (
        0x00A0 <= codepoint <= 0x017F
        or 0x2000 <= codepoint <= 0x206F
        or 0x20A0 <= codepoint <= 0x218F
        or codepoint >= 0x1F000
    )


def _is_standard_nonlatin_prose(ch: str) -> bool:
    codepoint = ord(ch)
    return (
        0x0370 <= codepoint <= 0x03CF
        or 0x0400 <= codepoint <= 0x045F
        or 0x05D0 <= codepoint <= 0x05EA
        or 0x0621 <= codepoint <= 0x064A
        or 0x3000 <= codepoint <= 0x30FF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xAC00 <= codepoint <= 0xD7AF
        or 0xFF01 <= codepoint <= 0xFF60
    )


def _is_plausible_mojibake_repair(text: str, fixed: str, explanation) -> bool:
    """Reject speculative ftfy re-encodings that turn clean UTF-8 into stray scripts (#4535)."""
    if fixed == text or fixed.count("\ufffd") != text.count("\ufffd"):
        return False
    nfc = unicodedata.normalize("NFC", text)
    if fixed == nfc:
        return False
    before_counts = Counter(ch for ch in nfc if ord(ch) >= 0x80)
    after_counts = Counter(ch for ch in fixed if ord(ch) >= 0x80)
    added = after_counts - before_counts
    if not added:
        return True
    for ch in added:
        if unicodedata.category(ch) in ("Cn", "Co", "Cs", "Cc", "Cf"):
            return False

    common_total = sum(count for ch, count in added.items() if _is_common_western_or_symbol(ch))
    prose_distinct = sum(1 for ch in added if _is_standard_nonlatin_prose(ch))
    prose_total = sum(count for ch, count in added.items() if _is_standard_nonlatin_prose(ch))
    obscure_total = sum(
        count for ch, count in added.items()
        if not _is_common_western_or_symbol(ch) and not _is_standard_nonlatin_prose(ch)
    )
    if common_total == 0 and prose_distinct < 3:
        return False
    if obscure_total:
        steps = explanation if isinstance(explanation, (list, tuple)) else ()
        uses_inconsistent = any(
            isinstance(step, (list, tuple)) and len(step) >= 2 and step[1] == "decode_inconsistent_utf8"
            for step in steps
        )
        if uses_inconsistent or obscure_total * 2 >= common_total + prose_total:
            return False
    return True


def get_decoded_source_text(raw: bytes) -> tuple[str, str]:
    """Decode one complete document and repair mojibake before any text cuts."""
    text, encoding = _decode_source_bytes(raw)
    if text.isascii() or is_lossy_source_encoding(encoding):
        return text, encoding
    # ftfy can turn standalone C1 controls into Windows punctuation even
    # with fix_c1_controls off. Allow those bytes only inside reversible
    # UTF-8 sequences, such as a curly quote misread as Latin-1.
    if re.search(r"[\x80-\x9f]", text):
        restored = text.encode("latin-1", "replace").decode("utf-8", "surrogateescape")
        if re.search(r"[\x80-\x9f\udc80-\udc9f]", restored):
            return text, encoding
    try:
        from ftfy import fix_and_explain
    except ImportError:
        return text, encoding

    # fix_text splits at line breaks inside ftfy. A single segment lets
    # short headings and isolated symbols share the document's evidence.
    explained = fix_and_explain(
        text, uncurl_quotes=False, unescape_html=False, fix_character_width=False,
        fix_latin_ligatures=False, normalization="NFC", fix_line_breaks=False,
        remove_control_chars=False, remove_terminal_escapes=False,
        explain=True,
    )
    fixed = explained.text
    # Preserve clean source offsets, including decomposed accents in DOCX.
    # Leave guesses about lost bytes to the existing source damage checks.
    if not _is_plausible_mojibake_repair(text, fixed, getattr(explained, "explanation", None)):
        return text, encoding
    return fixed, encoding


def read_source_text(path):
    """Read one byte snapshot using the shared source decoding policy."""
    from docx_publication import capture_docx_group
    group = capture_docx_group(path)
    if group is not None:
        return get_decoded_source_text(group['text_bytes'])
    return get_decoded_source_text(Path(path).read_bytes())


def get_normalized_source_newlines(text):
    """Give both generation paths the same LF paragraph boundaries."""
    return text.replace('\r\n', '\n').replace('\r', '\n')
