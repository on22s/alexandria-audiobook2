"""Single source of truth for Voice Lab dataset, training, and evaluation languages."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import unicodedata
import zipfile

# Verified against installed qwen_tts 0.1.1 (modeling_qwen3_tts.py:1831-1834)
# and Qwen3-TTS-12Hz-1.7B-Base/config.json talker_config.codec_language_id.
QWEN_TTS_LANGUAGES: tuple[str, ...] = (
    "chinese",
    "english",
    "french",
    "german",
    "italian",
    "japanese",
    "korean",
    "portuguese",
    "russian",
    "spanish",
)
QWEN_TRAINING_LANGUAGES: tuple[str, ...] = (*QWEN_TTS_LANGUAGES, "auto")

# Neutral synthetic evaluation sentences (no text from any book).
# English keeps the exact legacy probe text so English evaluations keep the
# same evaluation_spec_sha256, cache reuse, and scores.
# NOTE (Chinese reader review): the "chinese" entries below are machine-drafted
# and marked for review by a separate Chinese reader.
PROBES_BY_LANGUAGE: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
    "english": (
        ("narration", "The ancient library stood quietly beneath a sky filled with stars."),
        ("dialogue", "I understand the danger, but we cannot abandon them now."),
    ),
    "chinese": (
        ("narration", "清晨的微风吹过安静的街道，远处的屋顶渐渐被阳光照亮。"),
        ("dialogue", "我知道这件事并不容易，但我们还是得按计划继续前进。"),
    ),
    "french": (
        ("narration", "La petite gare restait calme sous la pluie fine du matin."),
        ("dialogue", "Je sais que le trajet sera long, mais nous devons partir maintenant."),
    ),
    "german": (
        ("narration", "Am frühen Morgen lag der ruhige Hafen noch im grauen Nebel."),
        ("dialogue", "Ich kenne das Risiko, aber wir können jetzt nicht umkehren."),
    ),
    "italian": (
        ("narration", "La vecchia piazza era silenziosa mentre il sole saliva sopra i tetti."),
        ("dialogue", "Capisco la tua preoccupazione, ma dobbiamo mantenere la nostra promessa."),
    ),
    "japanese": (
        ("narration", "静かな朝の光が、石畳の道と小さな橋をやわらかく照らしていた。"),
        ("dialogue", "大変な道のりになるのは分かっていますが、ここで諦めるわけにはいきません。"),
    ),
    "korean": (
        ("narration", "이른 아침의 맑은 바람이 조용한 강가와 작은 다리 위를 스쳐 지나갔다."),
        ("dialogue", "쉽지 않은 일이라는 건 알지만, 지금 멈출 수는 없습니다."),
    ),
    "portuguese": (
        ("narration", "A pequena estação permanecia tranquila sob a luz suave da manhã."),
        ("dialogue", "Eu sei que o caminho será difícil, mas não podemos desistir agora."),
    ),
    "russian": (
        ("narration", "Ранним утром тихая дорога к реке была ещё покрыта лёгким туманом."),
        ("dialogue", "Я понимаю, что это непросто, но мы не можем отступить сейчас."),
    ),
    "spanish": (
        ("narration", "La pequeña plaza permanecía en silencio bajo la suave luz de la mañana."),
        ("dialogue", "Entiendo que el camino es difícil, pero no podemos detenernos ahora."),
    ),
}

_QWEN_ALIASES: dict[str, str] = {
    "en": "english", "eng": "english", "english": "english",
    "zh": "chinese", "zho": "chinese", "chi": "chinese", "cmn": "chinese", "chinese": "chinese",
    "mandarin": "chinese",
    "fr": "french", "fra": "french", "fre": "french", "french": "french",
    "de": "german", "deu": "german", "ger": "german", "german": "german",
    "it": "italian", "ita": "italian", "italian": "italian",
    "ja": "japanese", "jpn": "japanese", "japanese": "japanese",
    "ko": "korean", "kor": "korean", "korean": "korean",
    "pt": "portuguese", "por": "portuguese", "portuguese": "portuguese",
    "ru": "russian", "rus": "russian", "russian": "russian",
    "es": "spanish", "spa": "spanish", "spanish": "spanish",
    "auto": "auto",
}

_NON_QWEN_ALIASES: dict[str, str] = {
    "arabic": "ar", "bulgarian": "bg", "cantonese": "yue", "catalan": "ca",
    "czech": "cs", "danish": "da", "dutch": "nl", "finnish": "fi",
    "greek": "el", "hebrew": "he", "hindi": "hi", "hungarian": "hu",
    "indonesian": "id", "norwegian": "no", "polish": "pl", "romanian": "ro",
    "serbian": "sr", "slovak": "sk", "swedish": "sv", "thai": "th",
    "turkish": "tr", "ukrainian": "uk", "vietnamese": "vi",
}

_BCP47_TAG_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8})*$")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# High-frequency closed-class words for conservative Latin transcript detection.
# Words that are shared across many languages (e.g., "a", "in", "no", "de", "la")
# are kept out or weighted lightly; distinctive function words carry the signal.
_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "english": frozenset({
        "the", "and", "that", "with", "from", "this", "have", "they", "were",
        "would", "there", "their", "which", "could", "about", "into", "your",
        "what", "when", "been", "will", "more", "than", "them", "then", "some",
        "only", "very", "just", "because", "through", "before", "after", "should",
        "where", "while", "between", "without", "she", "his", "her", "you", "are",
        "was", "not", "but", "for", "had", "has", "out", "who", "its", "our",
        "did", "does", "cannot", "never", "still", "down", "back", "over",
    }),
    "german": frozenset({
        "der", "die", "das", "und", "nicht", "ich", "sie", "ein", "eine", "einen",
        "einem", "einer", "ist", "sind", "war", "waren", "mit", "auf", "für",
        "von", "dem", "den", "des", "sich", "auch", "noch", "nach", "aber",
        "oder", "wie", "wenn", "dass", "wir", "ihr", "ihre", "mein", "meine",
        "sein", "seine", "durch", "unter", "über", "schon", "wieder", "immer",
        "doch", "hier", "jetzt", "heute", "kann", "können", "hatte", "haben",
        "wird", "wurde", "zum", "zur", "beim", "vom", "ohne", "gegen", "zwischen",
    }),
    "french": frozenset({
        "les", "des", "une", "dans", "pour", "avec", "plus", "mais", "comme",
        "tout", "tous", "cette", "sont", "était", "étaient", "elle", "nous",
        "vous", "ils", "elles", "leur", "leurs", "mon", "ton", "son", "notre",
        "votre", "qui", "que", "quoi", "dont", "où", "sur", "sous", "chez",
        "sans", "vers", "entre", "aussi", "très", "bien", "encore", "toujours",
        "jamais", "rien", "peut", "pouvait", "fait", "être", "avoir", "pas",
        "est", "aux", "ces", "par", "peu", "depuis", "avant", "après", "maintenant",
    }),
    "spanish": frozenset({
        "los", "las", "una", "unos", "unas", "del", "con", "por", "para", "pero",
        "como", "más", "muy", "todo", "toda", "todos", "todas", "esta", "este",
        "estos", "estas", "ese", "esa", "esos", "esas", "ella", "ellos", "ellas",
        "nosotros", "ustedes", "cuando", "donde", "porque", "aunque", "hasta",
        "desde", "sobre", "entre", "hacia", "también", "siempre", "nunca",
        "nada", "algo", "quien", "tiene", "tienen", "estaba", "estaban", "había",
        "puede", "pueden", "podemos", "ahora", "antes", "después", "mientras",
        "sin", "sus", "qué", "está", "están", "era", "fueron",
    }),
    "italian": frozenset({
        "gli", "delle", "degli", "della", "dello", "nella", "nello", "nelle",
        "negli", "sul", "sulla", "sulle", "sugli", "dalla", "dallo", "dalle",
        "dagli", "che", "chi", "cui", "dove", "quando", "perché", "mentre",
        "anche", "ancora", "sempre", "mai", "tutto", "tutta", "tutti", "tutte",
        "questo", "questa", "questi", "queste", "quello", "quella", "quelli",
        "quelle", "sono", "siamo", "siete", "era", "erano", "stata", "stato",
        "aveva", "avevano", "può", "possono", "dobbiamo", "nostra", "nostro",
        "vostra", "vostro", "loro", "però", "senza", "verso", "contro", "tra",
        "fra", "con", "non", "per", "una", "uno", "del", "nel", "dal", "più",
    }),
    "portuguese": frozenset({
        "uma", "uns", "umas", "dos", "das", "nos", "nas", "pelo", "pela", "pelos",
        "pelas", "com", "por", "para", "mas", "como", "mais", "muito", "muita",
        "muitos", "muitas", "tudo", "toda", "todos", "todas", "este", "esta",
        "estes", "estas", "esse", "essa", "esses", "essas", "aquele", "aquela",
        "ele", "ela", "eles", "elas", "nós", "você", "vocês", "quando", "onde",
        "porque", "embora", "até", "desde", "sobre", "entre", "também", "sempre",
        "nunca", "nada", "algo", "quem", "tem", "têm", "tinha", "estava",
        "estavam", "pode", "podem", "podemos", "agora", "antes", "depois",
        "enquanto", "sem", "seus", "suas", "não", "são", "era", "foram", "será",
    }),
    # Non-Qwen Latin guard languages so Dutch/Polish/Swedish/Turkish/Czech are
    # never misclassified as English or German.
    "_dutch": frozenset({
        "het", "een", "van", "zijn", "niet", "met", "voor", "ook", "maar",
        "naar", "hij", "zij", "wij", "jullie", "hun", "deze", "dat", "dit",
        "werd", "werden", "heeft", "hebben", "haar", "toen", "waar", "omdat",
        "geen", "veel", "nog", "wel", "uit", "bij", "aan", "over", "door",
    }),
    "_polish": frozenset({
        "nie", "się", "jest", "był", "była", "było", "byli", "oraz", "jego",
        "jej", "ich", "który", "która", "które", "tylko", "bardzo", "przez",
        "przed", "teraz", "jeszcze", "tutaj", "gdzie", "kiedy", "ponieważ",
        "wszystko", "można", "będzie", "mnie", "ciebie", "nasz", "wasz",
    }),
    "_swedish": frozenset({
        "och", "att", "det", "som", "för", "med", "inte", "är", "var", "hade",
        "har", "från", "eller", "men", "han", "hon", "dem", "deras", "också",
        "efter", "under", "mellan", "utan", "bara", "när", "där", "här", "skulle",
    }),
    "_danish or norwegian": frozenset({
        "og", "ikke", "jeg", "det", "hun", "han", "hvor", "der", "den", "var", "ved",
        "til", "af", "av", "på", "et", "som", "ned", "blive", "bli", "gik", "gikk",
        "sagde", "kom", "fra", "vi", "nu", "men", "havde", "hadde", "efter", "etter",
    }),
    "_turkish": frozenset({
        "bir", "ve", "bu", "için", "ile", "ama", "çok", "daha", "gibi", "olan",
        "olarak", "kadar", "sonra", "önce", "değil", "ancak", "çünkü", "şimdi",
        "burada", "orada", "biz", "onlar", "benim", "senin", "onun", "bizim",
    }),
    "_czech": frozenset({
        "není", "jsou", "byl", "byla", "bylo", "byli", "jeho", "její", "jejich",
        "který", "která", "které", "pouze", "velmi", "přes", "před", "nyní",
        "ještě", "tady", "kde", "kdy", "protože", "všechno", "může", "bude",
    }),
}

_LATIN_STRONG_DIACRITICS: dict[str, str] = {
    "german": "ßäöü",
    "french": "œæçêîôûàèù",
    "spanish": "ñ¿¡",
    "portuguese": "ãõ",
    "_polish": "łąęćńśźż",
    "_swedish": "å",
    "_turkish": "ğşı",
    "_czech": "řěůčšž",
}

_RUSSIAN_STOPWORDS: frozenset[str] = frozenset({
    "и", "в", "не", "на", "что", "это", "как", "но", "он", "она", "они",
    "мы", "вы", "его", "её", "их", "из", "по", "от", "для", "или", "был",
    "была", "было", "были", "быть", "чтобы", "когда", "только", "уже",
    "ещё", "еще", "очень", "меня", "тебя", "здесь", "сейчас", "потом",
    "можем", "может", "можно", "понимаю", "через", "после", "перед",
})
# Characters of written Mandarin that Japanese kanji text does not use, common ones
# that prove it only together, and characters only Cantonese uses.
_MANDARIN_ONLY = frozenset("你她這这們们很么麼没沒吗嗎呢吧我說说过为个时对还从让给问见开关门间长东车马风远")
_MANDARIN_COMMON = frozenset("的了不他在就是也那")
_CANTONESE_MARKERS = frozenset("佢喺嘅唔冇咗啲哋嚟")
_NON_RUSSIAN_CYRILLIC = frozenset("єіїґђјљњћџўқғңүұһәө")

_MAX_TRANSCRIPT_ROWS = 200
_MAX_TRANSCRIPT_CHARS = 40_000


@dataclass(frozen=True, slots=True)
class DatasetLanguageResolution:
    """Resolved language facts for a dataset or adapter."""

    dataset_language: str | None
    training_language: str | None
    source: str  # "override" | "fallback" | "recorded" | "detected" | "uncertain" | "conflict"
    reason: str | None = None
    candidates: tuple[str, ...] = ()

    @property
    def is_resolved(self) -> bool:
        return self.training_language is not None

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_language": self.dataset_language,
            "training_language": self.training_language,
            "source": self.source,
            "reason": self.reason,
            "candidates": list(self.candidates),
        }


def normalize_language_code(value: str | None) -> str | None:
    """Normalize a language name or BCP-47 code into a canonical lowercase key.

    Returns a canonical Qwen language name for the 10 supported languages and
    ``"auto"``, a normalized lowercase primary code for known/valid other tags
    (such as ``"pl"`` or ``"yue"``), or ``None`` for empty or invalid values.
    """
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower().replace("_", "-")
    if not cleaned:
        return None
    if cleaned in _QWEN_ALIASES:
        return _QWEN_ALIASES[cleaned]
    if cleaned in _NON_QWEN_ALIASES:
        return _NON_QWEN_ALIASES[cleaned]
    primary = cleaned.split("-", 1)[0]
    if primary in _QWEN_ALIASES and _BCP47_TAG_RE.fullmatch(cleaned):
        return _QWEN_ALIASES[primary]
    if primary in _NON_QWEN_ALIASES and _BCP47_TAG_RE.fullmatch(cleaned):
        return _NON_QWEN_ALIASES[primary]
    if _BCP47_TAG_RE.fullmatch(cleaned):
        return primary
    return None


def get_training_language(value: str | None) -> str | None:
    """Return the Qwen3-TTS training ``--language`` value for a dataset language.

    For the 10 languages in ``codec_language_id`` and ``"auto"``, returns the
    canonical lowercase name. For any other valid language code (e.g. ``"pl"``),
    returns ``"auto"`` so training omits the language token instead of injecting
    a wrong language ID. Returns ``None`` for empty or invalid inputs.
    """
    normalized = normalize_language_code(value)
    if normalized is None:
        return None
    if normalized in QWEN_TRAINING_LANGUAGES:
        return normalized
    return "auto"


def validate_training_language_override(value: str | None) -> str | None:
    """Validate an explicit UI/CLI training-language override.

    Returns ``None`` for empty/dataset-auto values (meaning "resolve from each
    dataset"), a canonical value in ``QWEN_TRAINING_LANGUAGES`` for valid
    overrides, or raises ``ValueError`` for unknown/typo values.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Unsupported training language: {value!r}")
    stripped = value.strip().lower()
    if not stripped or stripped in {"dataset", "from_dataset"}:
        return None
    normalized = normalize_language_code(stripped)
    if normalized in QWEN_TRAINING_LANGUAGES:
        return normalized
    supported = ", ".join(QWEN_TRAINING_LANGUAGES)
    raise ValueError(
        f"Unsupported training language {value!r}. Choose one of: {supported}."
    )


def get_tts_engine_language(value: str | None) -> str | None:
    """Return the Title-Case language name expected by TTSEngine/Qwen3-TTS."""
    training = get_training_language(value)
    if training is None:
        return None
    return training.capitalize()


def _letter_script(ch: str) -> str | None:
    if not unicodedata.category(ch).startswith("L"):
        return None
    name = unicodedata.name(ch, "")
    for prefix in (
        "LATIN", "CYRILLIC", "HIRAGANA", "KATAKANA", "CJK", "HANGUL",
        "ARABIC", "HEBREW", "GREEK", "THAI", "DEVANAGARI", "BENGALI",
        "TAMIL", "ARMENIAN", "GEORGIAN",
    ):
        if name.startswith(prefix):
            return prefix
    return "OTHER"


def detect_language_from_transcripts(texts: Iterable[str]) -> DatasetLanguageResolution:
    """Conservatively detect a dataset's language from transcript texts.

    Never falls back to English when evidence is short, mixed, or ambiguous:
    returns ``source="uncertain"`` with ``training_language=None`` so the UI
    or caller can ask the user instead of guessing.
    """
    chunks: list[str] = []
    total_chars = 0
    for index, raw in enumerate(texts):
        if index >= _MAX_TRANSCRIPT_ROWS or total_chars >= _MAX_TRANSCRIPT_CHARS:
            break
        if not isinstance(raw, str):
            continue
        piece = raw.strip()
        if not piece:
            continue
        remaining = _MAX_TRANSCRIPT_CHARS - total_chars
        chunks.append(piece[:remaining])
        total_chars += min(len(piece), remaining)

    combined = "\n".join(chunks)
    if not combined:
        return DatasetLanguageResolution(
            dataset_language=None,
            training_language=None,
            source="uncertain",
            reason="Transcripts are empty; choose the dataset language.",
        )

    scripts: Counter[str] = Counter()
    for ch in combined:
        script = _letter_script(ch)
        if script is not None:
            scripts[script] += 1

    total_letters = sum(scripts.values())
    if total_letters < 4:
        return DatasetLanguageResolution(
            dataset_language=None,
            training_language=None,
            source="uncertain",
            reason="Not enough transcript text to detect the language confidently.",
        )

    kana = scripts["HIRAGANA"] + scripts["KATAKANA"]
    han = scripts["CJK"]
    hangul = scripts["HANGUL"]
    cyrillic = scripts["CYRILLIC"]
    latin = scripts["LATIN"]

    if kana >= 2 and (kana + han) / total_letters >= 0.35 and kana / (kana + han) >= 0.02:
        return DatasetLanguageResolution("japanese", "japanese", "detected")
    if hangul >= 3 and hangul / total_letters >= 0.50:
        return DatasetLanguageResolution("korean", "korean", "detected")
    if han >= 4 and (han + kana) / total_letters >= 0.50 and (
        kana == 0 or (han >= 50 and kana / (han + kana) < 0.02)
    ):
        cantonese = sum(1 for ch in combined if ch in _CANTONESE_MARKERS)
        is_mandarin = (any(ch in _MANDARIN_ONLY for ch in combined)
                       or len(_MANDARIN_COMMON.intersection(combined)) >= 2)
        if not is_mandarin or (cantonese >= 2 and cantonese * 50 >= han):
            return DatasetLanguageResolution(
                dataset_language=None,
                training_language=None,
                source="uncertain",
                reason="Chinese characters alone could also be Japanese or Cantonese; choose the language.",
            )
        return DatasetLanguageResolution("chinese", "chinese", "detected")
    if cyrillic >= 6 and cyrillic / total_letters >= 0.50:
        lowered = combined.casefold()
        non_ru_chars = sum(1 for ch in lowered if ch in _NON_RUSSIAN_CYRILLIC)
        if non_ru_chars >= 2 or (non_ru_chars >= 1 and cyrillic < 40):
            return DatasetLanguageResolution(
                dataset_language=None,
                training_language=None,
                source="uncertain",
                reason="Cyrillic text contains non-Russian letters; choose 'auto' or confirm the language.",
            )
        words = _WORD_RE.findall(lowered)
        ru_hits = sum(1 for w in words if w in _RUSSIAN_STOPWORDS)
        has_ru_specific = any(ch in lowered for ch in "ыэё")  # absent from Bulgarian, Ukrainian, Macedonian
        if ru_hits >= 1 and has_ru_specific:
            return DatasetLanguageResolution("russian", "russian", "detected")
        return DatasetLanguageResolution(
            dataset_language=None,
            training_language=None,
            source="uncertain",
            reason="Cyrillic text did not match Russian strongly enough; confirm the language or choose 'auto'.",
        )

    dominant_script, dominant_count = scripts.most_common(1)[0]
    if dominant_script != "LATIN":
        if dominant_count / total_letters >= 0.50:
            return DatasetLanguageResolution(
                dataset_language=None,
                training_language=None,
                source="uncertain",
                reason=(
                    f"Transcripts use {dominant_script.title()} script, which is not one of the "
                    "10 named Qwen3-TTS languages; choose 'auto' or confirm the language."
                ),
            )
        return DatasetLanguageResolution(
            dataset_language=None,
            training_language=None,
            source="uncertain",
            reason="Transcripts mix multiple writing systems; choose the language explicitly.",
        )

    if latin / total_letters < 0.70:
        return DatasetLanguageResolution(
            dataset_language=None,
            training_language=None,
            source="uncertain",
            reason="Transcripts mix Latin and non-Latin scripts; choose the language explicitly.",
        )

    lowered = combined.casefold()
    words = [w for w in _WORD_RE.findall(lowered) if any("a" <= c <= "z" or ord(c) >= 128 for c in w)]
    if len(words) < 4:
        return DatasetLanguageResolution(
            dataset_language=None,
            training_language=None,
            source="uncertain",
            reason="Too few Latin-script words to distinguish English from other Latin languages.",
        )

    scores: dict[str, float] = {}
    stopword_hits: dict[str, int] = {}
    for lang, vocab in _LATIN_STOPWORDS.items():
        hits = sum(1 for w in words if w in vocab)
        stopword_hits[lang] = hits
        diacritics = _LATIN_STRONG_DIACRITICS.get(lang, "")
        diacritic_bonus = 0.0
        if diacritics:
            diacritic_count = sum(1 for ch in lowered if ch in diacritics)
            if diacritic_count:
                diacritic_bonus = min(3.0, diacritic_count * 0.75)
        scores[lang] = hits + diacritic_bonus

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_lang, best_score = ranked[0]
    second_lang, second_score = ranked[1]

    if best_score > 0 and best_lang.startswith("_"):
        pretty = best_lang.lstrip("_").title()
        return DatasetLanguageResolution(
            dataset_language=None,
            training_language=None,
            source="uncertain",
            reason=(
                f"Transcripts look like {pretty}, which is not one of the 10 named Qwen3-TTS "
                "languages; choose 'auto' or confirm the language."
            ),
        )

    best_hits = stopword_hits[best_lang]
    min_hits = 2 if (len(words) <= 15 and second_score == 0) or len(words) <= 10 else 3
    hit_ratio = best_hits / len(words)
    if best_hits < min_hits or hit_ratio < 0.10:
        candidates = tuple(
            lang for lang, sc in ranked[:3] if sc > 0 and not lang.startswith("_")
        )
        return DatasetLanguageResolution(
            dataset_language=None,
            training_language=None,
            source="uncertain",
            reason="Transcripts did not match a single language with enough confidence.",
            candidates=candidates,
        )

    if second_score > 0 and best_score < second_score * 1.8:
        candidates = tuple(
            lang for lang, sc in ranked[:3]
            if sc > 0 and not lang.startswith("_") and sc >= best_score / 1.8
        )
        return DatasetLanguageResolution(
            dataset_language=None,
            training_language=None,
            source="uncertain",
            reason="Transcripts match multiple languages closely; choose the language explicitly.",
            candidates=candidates,
        )

    return DatasetLanguageResolution(best_lang, best_lang, "detected")


def _parse_jsonl_bytes(raw: bytes) -> list[dict]:
    entries: list[dict] = []
    # Split on raw bytes so U+2028/U+2029 inside JSON strings stay intact (#3816).
    for line in raw.splitlines():
        text = line.decode("utf-8").strip()
        if not text:
            continue
        item = json.loads(text)
        if isinstance(item, dict):
            entries.append(item)
    return entries


def _read_entries_and_manifest_language_from_zip(
    zf: zipfile.ZipFile,
) -> tuple[list[dict], str | None]:
    names = set(zf.namelist())
    manifest_lang: str | None = None
    if "merge_manifest.json" in names:
        try:
            merge_manifest = json.loads(zf.read("merge_manifest.json").decode("utf-8"))
            if isinstance(merge_manifest, dict) and isinstance(merge_manifest.get("language"), str):
                manifest_lang = merge_manifest["language"]
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError):
            pass

    meta_member = None
    for candidate in ("train/metadata.jsonl", "metadata.jsonl"):
        if candidate in names:
            meta_member = candidate
            break
    if meta_member is None:
        nested = sorted(
            name for name in names
            if name.endswith("/metadata.jsonl") and name.count("/") == 1
        )
        if nested:
            meta_member = nested[0]
    if meta_member is None:
        return [], manifest_lang
    return _parse_jsonl_bytes(zf.read(meta_member)), manifest_lang


def _read_entries_and_manifest_language_from_dir(
    directory: Path,
) -> tuple[list[dict], str | None]:
    manifest_lang: str | None = None
    merge_path = directory / "merge_manifest.json"
    if merge_path.is_file():
        try:
            merge_manifest = json.loads(merge_path.read_text(encoding="utf-8"))
            if isinstance(merge_manifest, dict) and isinstance(merge_manifest.get("language"), str):
                manifest_lang = merge_manifest["language"]
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass

    for rel in ("train/metadata.jsonl", "metadata.jsonl"):
        meta_path = directory / rel
        if meta_path.is_file():
            return _parse_jsonl_bytes(meta_path.read_bytes()), manifest_lang
    return [], manifest_lang


def resolve_dataset_language(
    source: str | os.PathLike[str] | zipfile.ZipFile | Sequence[Mapping[str, object]],
    *,
    override: str | None = None,
    fallback: str | None = None,
) -> DatasetLanguageResolution:
    """Resolve one dataset's language from override, recorded metadata, or transcripts.

    This is the single dispatch point (Rule 15) shared by Preparer consumers,
    Voice Lab inspect/preflight, batch training, and the Training tab.
    ``override`` replaces every dataset's language. ``fallback`` is used only for
    a dataset whose own language is unknown or contradictory.
    """
    validated_fallback = validate_training_language_override(fallback)
    if validated_fallback is not None:
        resolution = resolve_dataset_language(source, override=override)
        if resolution.is_resolved:
            return resolution
        return DatasetLanguageResolution(validated_fallback, validated_fallback, "fallback")
    validated_override = validate_training_language_override(override)
    if validated_override is not None:
        return DatasetLanguageResolution(
            dataset_language=validated_override,
            training_language=validated_override,
            source="override",
        )

    manifest_lang: str | None = None
    if isinstance(source, zipfile.ZipFile):
        entries, manifest_lang = _read_entries_and_manifest_language_from_zip(source)
    elif isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.is_dir():
            entries, manifest_lang = _read_entries_and_manifest_language_from_dir(path)
        elif path.is_file() and path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                entries, manifest_lang = _read_entries_and_manifest_language_from_zip(zf)
        else:
            raise FileNotFoundError(f"Dataset path not found: {source}")
    else:
        entries = [dict(row) for row in source if isinstance(row, Mapping)]

    recorded_raw: list[str] = []
    for entry in entries:
        val = entry.get("language")
        if isinstance(val, str) and val.strip():
            recorded_raw.append(val.strip())

    if not recorded_raw and manifest_lang and manifest_lang.strip():
        recorded_raw.append(manifest_lang.strip())

    if recorded_raw:
        normalized_set: set[str] = set()
        invalid_values: list[str] = []
        for raw_val in recorded_raw:
            norm = normalize_language_code(raw_val)
            if norm is None:
                invalid_values.append(raw_val)
            else:
                normalized_set.add(norm)
        if invalid_values:
            bad = sorted(set(invalid_values))[0]
            return DatasetLanguageResolution(
                dataset_language=None,
                training_language=None,
                source="uncertain",
                reason=f"Dataset records an unrecognized language value {bad!r}; choose a language.",
            )
        if len(normalized_set) > 1:
            ordered = tuple(sorted(normalized_set))
            return DatasetLanguageResolution(
                dataset_language=None,
                training_language=None,
                source="conflict",
                reason=f"Dataset contains conflicting recorded languages: {', '.join(ordered)}.",
                candidates=ordered,
            )
        lang = next(iter(normalized_set))
        training_lang = get_training_language(lang)
        reason = None
        if training_lang == "auto" and lang != "auto":
            reason = (
                f"Language '{lang}' has no dedicated Qwen3-TTS token; "
                "using 'auto' avoids forcing a wrong language token."
            )
        return DatasetLanguageResolution(
            dataset_language=lang,
            training_language=training_lang,
            source="recorded",
            reason=reason,
        )

    return detect_language_from_transcripts(
        entry.get("text", "") for entry in entries if isinstance(entry.get("text"), str)
    )


def resolve_adapter_language(
    adapter_dir: str | os.PathLike[str],
    manifest_entry: Mapping[str, object] | None = None,
) -> DatasetLanguageResolution:
    """Resolve a trained adapter's language from training_meta.json or manifest."""
    meta: dict[str, object] = {}
    meta_path = Path(adapter_dir) / "training_meta.json"
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            meta = {}

    entry = manifest_entry if isinstance(manifest_entry, Mapping) else {}
    raw_dataset_lang = meta.get("dataset_language") or entry.get("dataset_language")
    raw_train_lang = meta.get("language") or entry.get("language")

    dataset_lang = normalize_language_code(raw_dataset_lang) if isinstance(raw_dataset_lang, str) else None
    train_lang = normalize_language_code(raw_train_lang) if isinstance(raw_train_lang, str) else None

    if dataset_lang is not None or train_lang is not None:
        effective_dataset = dataset_lang or train_lang
        effective_train = (
            train_lang if train_lang in QWEN_TRAINING_LANGUAGES
            else get_training_language(effective_dataset)
        )
        return DatasetLanguageResolution(
            dataset_language=effective_dataset,
            training_language=effective_train,
            source="recorded",
        )

    ref_text = meta.get("ref_sample_text")
    if isinstance(ref_text, str) and ref_text.strip():
        return detect_language_from_transcripts([ref_text])

    return DatasetLanguageResolution(
        dataset_language=None,
        training_language=None,
        source="uncertain",
        reason="Adapter metadata does not record a language.",
    )


def get_evaluation_probes(
    dataset_language: str | None,
    training_language: str | None = None,
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    """Return the two neutral evaluation probes for a language, or None if unsupported."""
    dataset_norm = normalize_language_code(dataset_language)
    if dataset_norm is not None:
        return PROBES_BY_LANGUAGE.get(dataset_norm)
    train_norm = normalize_language_code(training_language)
    if train_norm is not None and train_norm != "auto":
        return PROBES_BY_LANGUAGE.get(train_norm)
    return None


def get_evaluation_synthesis_settings(
    config: Mapping[str, object] | None,
    language: str | None,
) -> dict:
    """Return TTS synthesis settings adjusted for one adapter's evaluation language.

    For English adapters (matching the default TTS language), returns the exact
    same dict as ``lora_evidence.get_tts_model_settings(config)``.
    """
    from lora_evidence import get_tts_model_settings

    settings = get_tts_model_settings(config or {})
    engine_lang = get_tts_engine_language(language)
    if engine_lang is not None:
        settings["language"] = engine_lang
    return settings


def get_score_comparability(
    dataset_language: str | None,
    training_language: str | None,
    *,
    tested: bool,
) -> dict[str, object]:
    """Explain whether an evaluation's scores compare with prior English runs."""
    lang = normalize_language_code(dataset_language) or normalize_language_code(training_language) or "unknown"
    if not tested:
        return {
            "comparable_with_prior_english_evaluations": False,
            "note": (
                f"Not tested: no evaluation sentences exist for language '{lang}'. "
                "This voice was not scored on English."
            ),
        }
    if lang == "english":
        return {
            "comparable_with_prior_english_evaluations": True,
            "note": "Same English probes, seed, thresholds, and TTS language as prior evaluations.",
        }
    return {
        "comparable_with_prior_english_evaluations": False,
        "note": (
            f"Evaluated with {lang} probes and {get_tts_engine_language(lang)} TTS language; "
            "scores are not directly comparable to prior English-probe evaluations."
        ),
    }
