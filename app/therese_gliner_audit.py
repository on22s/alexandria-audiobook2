"""Optional, build-time GLiNER check of the candidate list that seeds Pass 2."""

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Protocol
import unicodedata

from luke_identity_keys import _fold_optional_accent
from paul_cast_parsing import MAX_SOURCE_CHARS, _GROUP_HYPHENS
from roxy_quote_vocabulary import NAME_TITLE_PREFIXES, _AUTO_REPORTING_VERB, _AUTO_TAG_ADVERB
from speaker_identity import get_speaker_identity_key, remove_silent_word_characters
from zenith_text_normalization import _APOSTROPHE_VARIANTS

MODEL_ID = "urchade/gliner_small-v2.1"
_LABELS = ("person", "skill", "spell", "place", "title", "organization", "item")
_CONTEXT = 96
_MAX_LABEL_CHARS = 96
_BATCH = 8
_TITLE_PREFIX = (
    "(?:"
    + "|".join(sorted(re.escape(title) for title in NAME_TITLE_PREFIXES - {"the", "his", "her"}))
    + r")\.?"
)
_BEFORE = re.compile(rf"\b{_AUTO_REPORTING_VERB}{_AUTO_TAG_ADVERB}(?:\s+{_TITLE_PREFIX})?\s+$", re.I)
_AFTER = re.compile(rf"^{_AUTO_TAG_ADVERB}\s+{_AUTO_REPORTING_VERB}\b", re.I)
_NON_ASCII_SIGN_FOLD = {
    **{char: "'" for char in _APOSTROPHE_VARIANTS if ord(char) >= 128},
    **{char: "-" for char in _GROUP_HYPHENS if ord(char) >= 128},
    "\u0131": "i",
}


class Backend(Protocol):
    def inference(self, texts: list[str], labels: list[str], *, batch_size: int,
                  multi_label: bool, threshold: float) -> list[list[dict]]: ...


def _load_model(model_id: str) -> Backend:
    if TYPE_CHECKING:
        class GLiNER:
            @staticmethod
            def from_pretrained(name: str) -> Backend: ...
    else:
        from gliner import GLiNER

    return GLiNER.from_pretrained(model_id)


class _Unavailable(RuntimeError):
    pass


@contextmanager
def _open_model(loader: Callable[[str], Backend], model_id: str) -> Generator[Backend, None, None]:
    """Own one backend for the book. Never keep its weights in a module cache."""
    try:
        model = loader(model_id)
        try:
            yield model
        finally:
            close = getattr(model, "close", None)
            if close is not None:
                close()
    except ModuleNotFoundError as exc:
        reason = "gliner not installed" if exc.name == "gliner" else "dependency unavailable"
        raise _Unavailable(reason) from exc
    except Exception as exc:
        # Third-party failures can include paths and source text. Only expose the class.
        raise _Unavailable(f"model unavailable ({type(exc).__name__})") from exc


@dataclass(frozen=True, slots=True)
class Verdict:
    name: str
    person_score: float = 0
    label: str | None = None
    nonperson_score: float = 0

    @property
    def exclude(self) -> bool:
        # A person reading in either window vetoes even a stronger competing label.
        return self.nonperson_score >= .7 and self.person_score < .3


@dataclass(frozen=True, slots=True)
class Audit:
    status: str
    verdicts: tuple[Verdict, ...] = ()

    @property
    def excluded(self) -> tuple[str, ...]:
        return tuple(v.name for v in self.verdicts if v.exclude)


@dataclass(frozen=True, slots=True)
class _Mention:
    index: int
    text: str
    start: int
    end: int


def _fold_search_text(text: str) -> str:
    """Return a 1-to-1 search view with accents, apostrophes, and hyphens folded."""
    if text.isascii():
        return text
    table = {
        ord(char): _NON_ASCII_SIGN_FOLD.get(char, _fold_optional_accent(char))
        for char in set(text)
        if ord(char) >= 128
    }
    return text.translate(table)


def _get_mentions(text: str, search_text: str, index: int, name: str) -> list[_Mention]:
    search_name = _fold_search_text(unicodedata.normalize("NFC", remove_silent_word_characters(name)))
    parts = search_name.split()
    if not parts:
        return []
    pattern = r"\s+".join(re.escape(part) for part in parts)
    windows = []
    matches = re.finditer(rf"(?<!\w){pattern}(?!\w)", search_text, re.I)
    for number, match in enumerate(matches):
        if number >= 256:  # Too frequent to rule out a speaker from two samples.
            return []
        # Wrapped whitespace can make a short label span an entire book.
        if match.end() - match.start() > _MAX_LABEL_CHARS:
            return []
        left = max(0, match.start() - _CONTEXT)
        right = match.end() + _CONTEXT
        # A tag anywhere in the book protects the name, even beyond the two
        # mentions sent to the model. The builder runs before Pass 2 has rows.
        if _BEFORE.search(search_text[left:match.start()]) or _AFTER.match(search_text[match.end():right]):
            return []
        if len(windows) < 2:
            windows.append(_Mention(index, text[left:right], match.start() - left, match.end() - left))
    return windows


def _get_score(previous: Verdict, mention: _Mention, entities: list[dict]) -> Verdict:
    person, label, other = previous.person_score, previous.label, previous.nonperson_score
    if not isinstance(entities, list) or len(entities) > 512:
        raise ValueError("Invalid GLiNER result")
    for entity in entities:
        start, end = entity["start"], entity["end"]
        kind, score = entity["label"], entity["score"]
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(mention.text)
                or entity.get("text", mention.text[start:end]) != mention.text[start:end]
                or kind not in _LABELS or type(score) not in (float, int) or not 0 <= score <= 1):
            raise ValueError("Invalid GLiNER entity")
        if (start, end) != (mention.start, mention.end):
            continue
        if kind == "person":
            person = max(person, score)
        elif score > other:
            label, other = kind, score
    return Verdict(previous.name, person, label, other)


def _check_label(value: object) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= _MAX_LABEL_CHARS or not value.strip():
        raise ValueError("Invalid cast label")
    return value


def audit_candidates(text: str, cast: Sequence[Mapping], *, spoken_rows: Sequence[Mapping] = (),
                     model_id: str = MODEL_ID, loader: Callable[[str], Backend] = _load_model) -> Audit:
    """Audit new candidates only. Invalid inputs raise before loading any model.

    Callers with existing dialogue can supply those rows to protect their speakers.
    A backend failure invalidates the whole audit. No model survives between books.
    """
    if (not isinstance(text, str) or len(text) > MAX_SOURCE_CHARS
            or not isinstance(cast, (list, tuple)) or len(cast) > 128
            or not isinstance(spoken_rows, (list, tuple)) or len(spoken_rows) > 100_000):
        raise ValueError("Invalid or oversized GLiNER audit input")
    if not isinstance(model_id, str) or not 1 <= len(model_id) <= 512 or not model_id.strip():
        raise ValueError("Invalid GLiNER model ID")
    spoken = set()
    for entry in spoken_rows:
        if not isinstance(entry, Mapping):
            raise ValueError("Invalid dialogue row")
        if entry.get("type") == "SPOKEN":
            spoken.add(get_speaker_identity_key(_check_label(entry.get("speaker"))))
    cleaned_text = unicodedata.normalize("NFC", remove_silent_word_characters(text))
    search_text = _fold_search_text(cleaned_text)
    verdicts = []
    mentions = []
    seen = set()
    for index, row in enumerate(cast):
        if not isinstance(row, Mapping):
            raise ValueError("Invalid cast row")
        name = _check_label(row.get("name"))
        if name in seen:
            raise ValueError("Duplicate cast name")
        seen.add(name)
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list) or len(aliases) > 64:
            raise ValueError("Invalid cast aliases")
        for alias in aliases:
            _check_label(alias)
        verdicts.append(Verdict(name))
        # One label cannot disprove an entire alias group. Never orphan its aliases.
        if aliases or get_speaker_identity_key(name) in spoken:
            continue
        mentions.extend(_get_mentions(cleaned_text, search_text, index, name))
    if not mentions:
        return Audit("ok", tuple(verdicts))
    try:
        with _open_model(loader, model_id) as model:
            # AFTER-PY310: use itertools.batched (3.12)
            for offset in range(0, len(mentions), _BATCH):
                batch = mentions[offset:offset + _BATCH]
                results = model.inference([m.text for m in batch], list(_LABELS), batch_size=_BATCH,
                                          multi_label=True, threshold=.3)
                for mention, entities in zip(batch, results, strict=True):
                    index = mention.index
                    verdicts[index] = _get_score(verdicts[index], mention, entities)
    except _Unavailable as exc:
        return Audit(str(exc))
    return Audit("ok", tuple(verdicts))
