"""How ruby annotations are narrated: one rule for script extraction and read-aloud.

``<ruby>漢字<rt>かんじ</rt></ruby>`` carries a reading for its base text.
Reading both aloud says the word twice ("漢字かんじ"). A kana reading is how
the author wants the word pronounced, which matters most for names with
unusual readings, so it replaces its base; any other reading (pinyin,
romaji, an English gloss, emphasis dots, or standalone marks with no kana
letter) is dropped and the base is kept. ``<rp>``
fallback parentheses are never spoken.

The EPUB extractor (``routers/script.py``) and the read-aloud mapper
(``epub_readaloud.py``) must agree on this exactly, or every annotated
paragraph fails to synchronize, so both call :func:`get_ruby_spoken_text`.
"""
import unicodedata

RUBY_TAG = "ruby"
RUBY_BASE_TAGS = frozenset({"rb", "rtc"})
RUBY_READING_TAG = "rt"
RUBY_FALLBACK_TAG = "rp"


def _is_kana_reading(text, *, older_rule=False):
    if not older_rule:
        text = unicodedata.normalize("NFC", text)
    has_kana_letter = False
    for ch in text:
        if ch.isspace():
            continue
        if not unicodedata.name(ch, "").startswith(("HIRAGANA", "KATAKANA")):
            return False
        if older_rule or unicodedata.category(ch) == "Lo":
            has_kana_letter = True
    return has_kana_letter


def get_ruby_spoken_text(pairs, *, older_rule=False):
    """Spoken text of one ruby element from its (base, reading) pairs.

    ``reading`` is None for base text with no reading after it.
    ``older_rule`` reads as versions before #4019 did: a kana reading in
    decomposed Unicode keeps its base, and standalone kana marks still
    replace their base.
    """
    spoken = []
    for base, reading in pairs:
        if reading is not None and _is_kana_reading(reading, older_rule=older_rule):
            spoken.append(unicodedata.normalize("NFC", reading).strip())
        else:
            spoken.append(base)
    return "".join(spoken)


class RubyCollector:
    """Accumulates one ruby element's text as (base, reading) pairs.

    Callers feed text with the tag it sits inside; a reading closes the
    base text gathered since the previous reading.
    """

    def __init__(self, *, older_rule=False):
        self._older_rule = older_rule
        self.pairs = []
        self._base = []
        self._reading = None
        self._parents = []
        self._fallback = 0

    def start_tag(self, tag):
        """Open a descendant of the current ruby."""
        if tag == RUBY_FALLBACK_TAG:
            self._fallback += 1
        elif not self._fallback:
            if tag == RUBY_TAG:
                self._parents.append((self.pairs, self._base, self._reading))
                self.pairs, self._base, self._reading = [], [], None
            elif tag == RUBY_READING_TAG:
                self.start_reading()

    def end_tag(self, tag):
        """Fold a nested reading into its parent. Return true at the outer close."""
        if self._fallback:
            if tag == RUBY_FALLBACK_TAG:
                self._fallback -= 1
        elif tag == RUBY_READING_TAG:
            self.end_reading()
        elif tag == RUBY_TAG:
            self.end_reading()
            if not self._parents:
                return True
            spoken = self.get_spoken_text()
            self.pairs, self._base, self._reading = self._parents.pop()
            self.add(spoken)
        return False

    def finish(self):
        """Keep the spoken prefix when a tolerant HTML chapter ends early."""
        self._fallback = 0
        while not self.end_tag(RUBY_TAG):
            pass
        return self.get_spoken_text()

    def start_reading(self):
        self._reading = []

    def end_reading(self):
        if self._reading is not None:
            self.pairs.append(("".join(self._base), "".join(self._reading)))
            self._base, self._reading = [], None

    def add(self, text):
        if not self._fallback:
            (self._base if self._reading is None else self._reading).append(text)

    def get_spoken_text(self):
        pairs = list(self.pairs)
        if self._base:
            pairs.append(("".join(self._base), None))
        return get_ruby_spoken_text(pairs, older_rule=self._older_rule)
