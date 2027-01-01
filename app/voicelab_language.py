"""Single source of truth for Voice Lab dataset, training, and evaluation languages."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, replace
import errno
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import unicodedata
import zipfile
import zlib

from archive_utils import read_zip_member_bounded
from link_check import is_link_or_junction
from voicelab_settings import get_deduped_zip_name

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

# Canonical key, then every other spelling a dataset may record: codes, names in English and in the
# language itself. A word that is not here is asked about; it never becomes "auto" on its own.
_LANGUAGE_SPELLINGS = """
english en eng
chinese zh zho chi cmn cn mandarin 中文 汉语 漢語 普通话 普通話 国语 國語
french fr fra fre français francais
german de deu ger deutsch
italian it ita italiano
japanese ja jpn jp 日本語
korean ko kor kr 한국어 조선말
portuguese pt por português portugues
russian ru rus русский
spanish es spa español espanol castellano castilian
af afrikaans
am amharic
ar ara arabic العربية
as assamese
az azerbaijani
ba bashkir
be bel belarusian беларуская
bg bul bulgarian български
bn ben bengali বাংলা
bo tibetan
bs bosnian bosanski
ca cat catalan català catala valencian
cs cze ces cz czech čeština cestina
cy welsh cymraeg
da dan danish dansk
el gre ell greek ελληνικά
eo epo esperanto
et est estonian eesti
eu baq eus basque euskara
fa per fas persian farsi فارسی
fi fin finnish suomi
fo faroese
ga irish gaeilge
gd scottish-gaelic
gl glg galician galego
gu gujarati
ha hausa
haw hawaiian
he heb iw hebrew עברית
hi hin hindi हिन्दी
hr hrv croatian hrvatski
ht haitian haitian-creole
hu hun hungarian magyar
hy armenian
id ind indonesian bahasa-indonesia
is ice isl icelandic íslenska
jv jw javanese
ka geo kat georgian ქართული
kk kaz kazakh
km khmer
kn kannada
la lat latin latina
lb luxembourgish lëtzebuergesch
ln lingala
lo lao
lt lit lithuanian lietuvių
lv lav latvian latviešu
mg malagasy
mi maori
mk mac mkd macedonian македонски
ml malayalam
mn mongolian
mr marathi
ms may msa malay bahasa-melayu
mt maltese
my burmese myanmar
ne nepali
nl dut nld dutch nederlands flemish vlaams
no nor nb nob nn nno norwegian norsk bokmål bokmal nynorsk
oc occitan
pa punjabi panjabi
pl pol polish polski
ps pashto
ro rum ron romanian română romana moldavian
sa sanskrit
sd sindhi
si sinhala
sk slo slk slovak slovenčina
sl slv slovenian slovenščina
sn shona
so somali
sq alb sqi albanian shqip
sr srp serbian српски srpski
su sundanese
sv swe swedish svenska
sw swa swahili kiswahili
ta tamil தமிழ்
te telugu తెలుగు
tg tajik
th tha thai ไทย
tk turkmen
tl fil tagalog filipino
tr tur turkish türkçe turkce
tt tatar
uk ukr ua ukrainian українська
ur urdu اردو
uz uzbek
vi vie vietnamese tiếng-việt
yi yiddish
yo yoruba
yue cantonese zh-yue 粵語 粤语 廣東話 广东话
auto
"""
_LANGUAGE_BY_SPELLING: dict[str, str] = {
    spelling: words[0]
    for words in (line.split() for line in _LANGUAGE_SPELLINGS.split("\n") if line)
    for spelling in words
}

_BCP47_TAG_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8})+$")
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
    # Non-Qwen Latin guard languages so Dutch/Polish/Swedish/Turkish/Czech/Catalan are
    # never misclassified as English, German or French.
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
    "_catalan": frozenset({
        "amb", "els", "és", "més", "aquest", "aquesta", "aquell", "aquella", "aquells", "aquelles",
        "dels", "seva", "seves", "seu", "molt", "quan", "què", "perquè", "tots", "totes", "sense",
        "fins", "doncs", "això", "també", "hi", "vaig", "vam", "ningú", "encara", "després", "ens",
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
MAX_DATASET_METADATA_BYTES = 32 * 1024 * 1024
MAX_TRAINING_META_BYTES = 1024 * 1024
MAX_JSON_DEPTH = 256
_JSON_STRUCT_RE = re.compile(r'[\[\]{}"\\]')

# A few clips in another language are normal in a book: at most 3.5% of the clips in 114 English
# and 44 other public-domain books read as another language. Above this share, ask.
_OTHER_LANGUAGE_SHARE = 0.05

# Which languages a guard of the detector can stand for.
_GUARD_LANGUAGES: dict[str, frozenset[str]] = {
    "_dutch": frozenset({"nl", "af"}),
    "_polish": frozenset({"pl"}),
    "_swedish": frozenset({"sv", "da", "no", "fo"}),
    "_danish or norwegian": frozenset({"da", "no", "sv", "fo"}),
    "_turkish": frozenset({"tr", "az"}),
    "_czech": frozenset({"cs", "sk"}),
}
# Writing systems of the languages where the wrong one proves a wrong label. A language that is
# not listed (Serbian uses two) is never contradicted by its letters.
_EXPECTED_SCRIPTS: dict[str, frozenset[str]] = {
    **dict.fromkeys(("japanese", "chinese", "yue"), frozenset({"CJK"})),
    "korean": frozenset({"HANGUL", "CJK"}),
    **dict.fromkeys(("russian", "uk", "bg", "be", "mk"), frozenset({"CYRILLIC"})),
    **dict.fromkeys(("ar", "fa", "ur"), frozenset({"ARABIC"})),
    **dict.fromkeys(("english", "german", "french", "spanish", "italian", "portuguese", "ca", "cs", "da", "et",
                     "fi", "gl", "hr", "hu", "id", "is", "lt", "lv", "nl", "no", "pl", "ro", "sk", "sl", "sv",
                     "tr", "vi"), frozenset({"LATIN"})),
    "el": frozenset({"GREEK"}), "he": frozenset({"HEBREW"}), "th": frozenset({"THAI"}),
    "hi": frozenset({"DEVANAGARI"}),
}


@dataclass(frozen=True, slots=True)
class DatasetLanguageResolution:
    """Resolved language facts for a dataset or adapter."""

    dataset_language: str | None
    training_language: str | None
    # Known: "choice" | "override" | "fallback" | "recorded" | "detected" | "trained".
    # To be asked: "uncertain" | "conflict" | "contradicted" | "unknown_name".
    source: str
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


def _build_known(language: str, source: str) -> DatasetLanguageResolution:
    """Describe a dataset whose language is settled."""
    training = get_training_language(language)
    reason = None
    if training == "auto" and language != "auto":
        reason = (f"Language '{language}' has no dedicated Qwen3-TTS token; "
                  "using 'auto' avoids forcing a wrong language token.")
    return DatasetLanguageResolution(language, training, source, reason)


def _build_question(reason: str, candidates: Iterable[str] = (), source: str = "uncertain") -> DatasetLanguageResolution:
    """Describe a dataset whose language only the user can settle."""
    return DatasetLanguageResolution(None, None, source, reason, tuple(candidates))


def normalize_language_code(value: str | None) -> str | None:
    """Return the canonical key of a language name or code, or None for one nobody knows.

    The 10 languages Qwen3-TTS has a token for, and ``"auto"``, keep their English name;
    any other known language is its short code (``"pl"``, ``"yue"``).
    """
    if not isinstance(value, str):
        return None
    cleaned = "-".join(re.split(r"[\s_-]+", unicodedata.normalize("NFC", value).strip().lower()))
    known = _LANGUAGE_BY_SPELLING.get(cleaned)
    if known is None and _BCP47_TAG_RE.fullmatch(cleaned):
        known = _LANGUAGE_BY_SPELLING.get(cleaned.split("-", 1)[0])  # en-US, pt-BR
    return known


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


def _get_transcript_sample(texts: Iterable[str]) -> str:
    """Join up to 200 transcripts from all over the dataset, not only its first chapter."""
    pieces = [text.strip() for text in texts if isinstance(text, str) and text.strip()]
    if len(pieces) > _MAX_TRANSCRIPT_ROWS:
        pieces = [pieces[index * len(pieces) // _MAX_TRANSCRIPT_ROWS] for index in range(_MAX_TRANSCRIPT_ROWS)]
    return "\n".join(pieces)[:_MAX_TRANSCRIPT_CHARS]


def _count_scripts(text: str) -> Counter[str]:
    return Counter(script for script in map(_letter_script, text) if script is not None)


def _detect_cjk(text: str, han: int, kana: int) -> DatasetLanguageResolution:
    """Tell Japanese, Mandarin and "cannot say" apart in text written mostly in kanji and kana."""
    kana_share = kana / (han + kana)
    if kana >= 2 and kana_share >= 0.10:
        return _build_known("japanese", "detected")
    if han >= 4 and (kana == 0 or (han >= 50 and kana_share < 0.02)):
        cantonese = sum(1 for ch in text if ch in _CANTONESE_MARKERS)
        is_mandarin = (any(ch in _MANDARIN_ONLY for ch in text)
                       or len(_MANDARIN_COMMON.intersection(text)) >= 2)
        if is_mandarin and not (cantonese >= 2 and cantonese * 50 >= han):
            return _build_known("chinese", "detected")
    return _build_question("Chinese characters alone could also be Japanese or Cantonese; choose the language.")


def _detect_cyrillic(text: str, letters: int) -> DatasetLanguageResolution:
    lowered = text.casefold()
    non_russian = sum(1 for ch in lowered if ch in _NON_RUSSIAN_CYRILLIC)
    if non_russian >= 2 or (non_russian >= 1 and letters < 40):
        return _build_question("Cyrillic text contains non-Russian letters; choose 'auto' or confirm the language.")
    # These three letters are absent from Bulgarian, Ukrainian and Macedonian.
    if any(ch in lowered for ch in "ыэё") and any(
            word in _RUSSIAN_STOPWORDS for word in _WORD_RE.findall(lowered)):
        return _build_known("russian", "detected")
    return _build_question(
        "Cyrillic text did not match Russian strongly enough; confirm the language or choose 'auto'.")


def _detect_latin(text: str) -> tuple[str | None, DatasetLanguageResolution]:
    """Return the best language of Latin text, also one Qwen3-TTS has no name for, and the public answer."""
    lowered = text.casefold()
    words = _WORD_RE.findall(lowered)
    if len(words) < 4:
        return None, _build_question("Too few Latin-script words to distinguish English from other Latin languages.")
    hits = {lang: sum(1 for word in words if word in vocab) for lang, vocab in _LATIN_STOPWORDS.items()}
    scores = {
        lang: count + min(3.0, 0.75 * sum(1 for ch in lowered if ch in _LATIN_STRONG_DIACRITICS.get(lang, "")))
        for lang, count in hits.items()
    }
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    (best, best_score), (_second, second_score) = ranked[:2]
    named = [(lang, score) for lang, score in ranked[:3] if score > 0 and not lang.startswith("_")]
    min_hits = 2 if (len(words) <= 15 and second_score == 0) or len(words) <= 10 else 3
    if hits[best] < min_hits or hits[best] / len(words) < 0.10:
        return None, _build_question("Transcripts did not match a single language with enough confidence.",
                                     (lang for lang, _score in named))
    if best_score < second_score * 1.8:
        return None, _build_question("Transcripts match multiple languages closely; choose the language explicitly.",
                                     (lang for lang, score in named if score >= best_score / 1.8))
    if best.startswith("_"):
        return best, _build_question(
            f"Transcripts look like {best.lstrip('_').title()}, which is not one of the 10 named Qwen3-TTS "
            "languages; choose 'auto' or confirm the language.")
    return best, _build_known(best, "detected")


def _detect_language(text: str) -> tuple[str | None, DatasetLanguageResolution]:
    """Return ``(language the text reads as or None, public answer)`` for one transcript sample."""
    if not text:
        return None, _build_question("Transcripts are empty; choose the dataset language.")
    scripts = _count_scripts(text)
    letters = sum(scripts.values())
    if letters < 4:
        return None, _build_question("Not enough transcript text to detect the language confidently.")
    kana = scripts["HIRAGANA"] + scripts["KATAKANA"]
    han = scripts["CJK"]
    answer = None
    if (kana + han) / letters >= (0.35 if kana >= 2 else 0.50):
        answer = _detect_cjk(text, han, kana)
    elif scripts["HANGUL"] >= 3 and scripts["HANGUL"] / letters >= 0.50:
        answer = _build_known("korean", "detected")
    elif scripts["CYRILLIC"] >= 6 and scripts["CYRILLIC"] / letters >= 0.50:
        answer = _detect_cyrillic(text, scripts["CYRILLIC"])
    elif scripts["LATIN"] / letters >= 0.70:
        return _detect_latin(text)
    if answer is not None:
        return answer.dataset_language, answer
    dominant, count = scripts.most_common(1)[0]
    if dominant != "LATIN" and count / letters >= 0.50:
        return None, _build_question(
            f"Transcripts use {dominant.title()} script, which is not one of the 10 named Qwen3-TTS "
            "languages; choose 'auto' or confirm the language.")
    return None, _build_question("Transcripts mix multiple writing systems; choose the language explicitly.")


def detect_language_from_transcripts(texts: Iterable[str]) -> DatasetLanguageResolution:
    """Conservatively detect a dataset's language from its transcripts.

    Short, mixed or ambiguous text is never taken for English: the answer is then a
    question for the user, with ``training_language=None``.
    """
    return _detect_language(_get_transcript_sample(texts))[1]


def _get_contradiction(language: str, texts: Iterable[str]) -> DatasetLanguageResolution | None:
    """Return the question to ask when the transcripts clearly are not in the recorded language.

    The Preparer records its ``--lang`` value, whose default is ``en``, so a wrong label is easy
    to make. Weak evidence never contradicts a label.
    """
    text = _get_transcript_sample(texts)
    scripts = _count_scripts(text)
    scripts["CJK"] += scripts.pop("HIRAGANA", 0) + scripts.pop("KATAKANA", 0)
    letters = sum(scripts.values())
    if letters < (20 if scripts["CJK"] * 2 > letters else 40):
        return None
    dominant, count = scripts.most_common(1)[0]
    found, _answer = _detect_language(text)
    expected = _EXPECTED_SCRIPTS.get(language)
    if expected is not None and dominant not in expected and count / letters >= 0.70:
        wrong = True
    elif found is not None:
        meant = _GUARD_LANGUAGES.get(found, {found})
        known_to_detector = language in _LATIN_STOPWORDS or language in ("japanese", "chinese", "korean", "russian")
        is_guarded = any(language in group for group in _GUARD_LANGUAGES.values())
        # A language the detector does not know well (Occitan, Luxembourgish) can read as its neighbour;
        # only English is never such a neighbour.
        wrong = language not in meant and (known_to_detector or is_guarded or found == "english")
    else:
        # None of the detector's languages: is it at least the recorded one? Finnish recorded as "en" is not.
        words = _WORD_RE.findall(text.casefold())
        vocabulary = _LATIN_STOPWORDS.get(language)
        wrong = (vocabulary is not None and len(words) >= 100
                 and sum(1 for word in words if word in vocabulary) / len(words) < 0.02)
    if not wrong:
        return None
    named = found if found in QWEN_TTS_LANGUAGES else None
    looks = f"look like {found.lstrip('_').title()}" if found else "do not look like it"
    return _build_question(f"Dataset is recorded as '{language}', but its transcripts {looks}; choose the language.",
                           (language, named) if named else (language,), "contradicted")


def _loads_json_bounded(text: str, max_depth: int = MAX_JSON_DEPTH) -> object:
    """Decode JSON with a fixed nesting cap so Python 3.10 and 3.14 behave alike."""
    if text.count("[") + text.count("{") > max_depth:
        depth = 0
        in_string = False
        pos = 0
        while (match := _JSON_STRUCT_RE.search(text, pos)) is not None:
            token = match.group()
            pos = match.end()
            if in_string:
                if token == "\\":
                    pos += 1
                elif token == '"':
                    in_string = False
            elif token == '"':
                in_string = True
            elif token in "[{":
                depth += 1
                if depth > max_depth:
                    raise RecursionError(f"JSON nesting exceeds {max_depth}-level limit")
            elif token in "]}":
                depth = max(0, depth - 1)
    return json.loads(text)


def _parse_jsonl_bytes(raw: bytes) -> list[dict]:
    entries: list[dict] = []
    raw = raw.removeprefix(b"\xef\xbb\xbf")
    # Split on raw bytes so U+2028/U+2029 inside JSON strings stay intact (#3816).
    for line in raw.splitlines():
        try:
            text = line.decode("utf-8").strip()
        except UnicodeDecodeError as error:
            raise ValueError("metadata.jsonl must be valid UTF-8") from error
        if not text:
            continue
        try:
            item = _loads_json_bounded(text)
        except RecursionError as error:
            raise ValueError(f"metadata.jsonl exceeds {MAX_JSON_DEPTH}-level JSON nesting limit") from error
        if isinstance(item, dict):
            entries.append(item)
    return entries


def _open_regular_file(path: Path) -> io.BufferedReader:
    """Open a regular file without following symlinks or blocking on special files."""
    if is_link_or_junction(path):
        raise ValueError(f"Refusing to follow symlink: {path.name}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ValueError(f"Refusing to follow symlink: {path.name}") from error
        raise
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError(f"Expected a regular file: {path.name}")
        handle = os.fdopen(descriptor, "rb")
        descriptor = None
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return handle


def _read_bounded_file(path: Path, max_bytes: int) -> bytes:
    """Read at most ``max_bytes`` from a regular file without following symlinks."""
    with _open_regular_file(path) as handle:
        if os.fstat(handle.fileno()).st_size > max_bytes:
            raise ValueError(f"File {path.name!r} exceeds {max_bytes}-byte limit")
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"File {path.name!r} exceeds {max_bytes}-byte limit")
    return data


def _read_zip_member(archive: zipfile.ZipFile, name: str, max_bytes: int) -> bytes:
    """Read a regular ZIP member with an upper byte cap."""
    member = archive.getinfo(name)
    file_type = stat.S_IFMT(member.external_attr >> 16)
    if file_type not in (0, stat.S_IFREG):
        raise ValueError(f"Archive member {name!r} is not a regular file")
    return read_zip_member_bounded(archive, name, max_bytes)


def _read_dataset(source: str | os.PathLike[str]) -> tuple[list[dict], dict]:
    """Return the metadata rows training will use and the merge manifest of one ZIP or folder.

    Raises OSError, BadZipFile or ValueError for a dataset nobody can read.
    """
    try:
        return _read_dataset_files(source)
    except (RuntimeError, EOFError, zlib.error) as error:  # encrypted, damaged or compressed in another way
        raise ValueError(f"The dataset cannot be read: {error}") from error


def _read_dataset_files(source: str | os.PathLike[str]) -> tuple[list[dict], dict]:
    path = Path(source)
    if is_link_or_junction(path):
        raise ValueError(f"Dataset path must not be a symlink: {path.name}")
    with contextlib.ExitStack() as stack:
        if path.is_dir():
            if is_link_or_junction(path / "train"):
                raise ValueError("Dataset path must not contain a symlink: train")
            names: set[str] = set()
            for name in ("metadata.jsonl", "train/metadata.jsonl", "merge_manifest.json"):
                candidate = path / name
                if is_link_or_junction(candidate):
                    raise ValueError(f"Dataset metadata must not be a symlink: {name}")
                if candidate.is_file():
                    names.add(name)

            def read(name: str) -> bytes:
                return _read_bounded_file(path / name, MAX_DATASET_METADATA_BYTES)
        elif path.is_file() and path.suffix.lower() == ".zip":
            handle = stack.enter_context(_open_regular_file(path))
            opened = stack.enter_context(zipfile.ZipFile(handle))
            names = set(opened.namelist())

            def read(name: str) -> bytes:
                return _read_zip_member(opened, name, MAX_DATASET_METADATA_BYTES)
        else:
            raise FileNotFoundError(f"Dataset path not found: {source}")
        # The trainer accepts one wrapping folder and prefers the train/ rows.
        roots = [""] if "metadata.jsonl" in names else ["", *sorted(
            name.removesuffix("metadata.jsonl") for name in names if re.fullmatch(r"[^/]+/metadata\.jsonl", name))]
        member = next((root + name for root in roots for name in ("train/metadata.jsonl", "metadata.jsonl")
                       if root + name in names), None)
        rows = _parse_jsonl_bytes(read(member)) if member else []
        merge_manifest: dict = {}
        if "merge_manifest.json" in names:
            manifest_raw = read("merge_manifest.json")
            try:
                loaded = _loads_json_bounded(manifest_raw.decode("utf-8-sig"))
            except (ValueError, RecursionError):
                loaded = None
            merge_manifest = loaded if isinstance(loaded, dict) else {}
    return rows, merge_manifest


def _get_source_label(source_path: str) -> str:
    """Return "narrator/file.zip", the name the Voice Lab page shows for a source ZIP."""
    cleaned = source_path.strip()
    if not cleaned:
        return ""
    is_windows = re.match(r"[A-Za-z]:[\\/]|\\\\", cleaned)
    parsed = (PureWindowsPath if is_windows else PurePosixPath)(cleaned)
    if not parsed.name or not parsed.name.strip("/\\"):
        return ""
    parts = [part for part in parsed.parts if part != parsed.anchor and part.strip("/\\")]
    return "/".join(parts[-2:])


def _get_merged_sources(merge_manifest: Mapping[str, object]) -> list[str]:
    """List the page's names of the source ZIPs that dedup merged into one dataset."""
    sources = merge_manifest.get("sources")
    labels: list[str] = []
    if isinstance(sources, list):
        for row in sources:
            if isinstance(row, dict) and isinstance(row.get("path"), str):
                label = _get_source_label(row["path"])
                if label:
                    labels.append(label)
    return labels


def get_merged_source_labels(zip_path: str | os.PathLike[str]) -> list[str]:
    """List the source ZIPs ("narrator/file.zip") of one deduplicated ZIP; empty when it is a plain copy."""
    return _get_merged_sources(_read_dataset(zip_path)[1])


def _get_choice(name: str, choices: Mapping[str, str], *, is_merged: bool) -> str | None:
    """Return the language chosen for a ZIP under its own name or, for a plain copy, its source's name."""
    if name in choices or is_merged:
        return choices.get(name)
    return next((language for label, language in choices.items()
                 if "/" in label and get_deduped_zip_name(*label.split("/", 1)) == name), None)


def get_unknown_dataset_choices(zip_paths: Iterable[str], choices: Mapping[str, str]) -> list[str]:
    """List the chosen dataset names that none of these ZIPs has."""
    known = set()
    for path in zip_paths:
        known.add(os.path.basename(path))
        known.update(get_merged_source_labels(path))
    return sorted(label for label in choices if label not in known
                  and not ("/" in label and get_deduped_zip_name(*label.split("/", 1)) in known))


def validate_dataset_language_choices(choices: Mapping[str, str] | None) -> dict[str, str]:
    """Validate choices made for single datasets; an empty language means "no choice"."""
    if choices is None:
        return {}
    if not isinstance(choices, Mapping):
        raise ValueError("Dataset language choices must be a mapping")
    validated = {str(name): validate_training_language_override(language)
                 for name, language in choices.items()}
    return {name: language for name, language in validated.items() if language is not None}


def _resolve_recorded_or_detected(rows: Sequence[Mapping[str, object]]) -> DatasetLanguageResolution:
    """Resolve one dataset from what it says itself: its recorded language, then its transcripts."""
    recorded: Counter[tuple[str | None, str]] = Counter()
    for row in rows:
        value = row.get("language")
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        language = normalize_language_code(value) if isinstance(value, str) else None
        if language != "auto":  # "auto" says that nobody knew
            recorded[(language, language or str(value).strip()[:40])] += 1
    texts = [text for row in rows if isinstance(text := row.get("text"), str)]
    if not recorded:
        return detect_language_from_transcripts(texts)
    (language, word), count = recorded.most_common(1)[0]
    if count < (1 - _OTHER_LANGUAGE_SHARE) * recorded.total():
        names = [name for (_language, name), _count in recorded.most_common()]
        return _build_question(f"Dataset contains conflicting recorded languages: {', '.join(names)}.",
                               (known for (known, _name), _count in recorded.most_common() if known), "conflict")
    if language is None:
        return _build_question(f"Dataset records an unrecognized language value {word!r}; choose a language.",
                               (word,), "unknown_name")
    return _get_contradiction(language, texts) or _build_known(language, "recorded")


def _resolve_rows(rows: Sequence[Mapping[str, object]], choice: str | None, override: str | None,
                  fallback: str | None) -> DatasetLanguageResolution:
    own = _resolve_recorded_or_detected(rows)
    source, language = (
        ("choice", choice) if choice is not None
        else ("override", override) if override is not None
        else ("fallback", fallback) if fallback is not None and not own.is_resolved
        else (None, None)
    )
    if source is None:
        return own
    # "auto" only leaves the language token out. The voice still speaks the dataset's own language.
    return DatasetLanguageResolution(own.dataset_language if language == "auto" else language, language, source)


def _resolve_merged(rows: Sequence[Mapping[str, object]], merge_manifest: Mapping[str, object],
                    choices: Mapping[str, str], override: str | None, fallback: str | None) -> DatasetLanguageResolution:
    """Resolve a voice that dedup merged, from the answers the page showed for its source ZIPs."""
    provenance = merge_manifest.get("provenance")
    source_of: dict[str, str] = {}
    if isinstance(provenance, list):
        for row in provenance:
            if not isinstance(row, dict):
                continue
            output_audio = row.get("output_audio")
            source_zip = row.get("source_zip")
            if isinstance(output_audio, str) and output_audio and isinstance(source_zip, str):
                label = _get_source_label(source_zip)
                if label:
                    source_of[output_audio] = label
    groups: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        audio_filepath = row.get("audio_filepath")
        label = source_of.get(audio_filepath, "") if isinstance(audio_filepath, str) else ""
        groups.setdefault(label, []).append(row)
    answers = {label: _resolve_rows(group, choices.get(label), override, fallback) for label, group in groups.items()}
    shares: Counter[tuple[str | None, str | None]] = Counter()
    for label, answer in answers.items():
        shares[(answer.dataset_language, answer.training_language)] += len(groups[label])
    labels = sorted(answers, key=lambda label: (-len(groups[label]), label))
    known = [answers[label] for label in labels if answers[label].is_resolved]
    if len({(answer.dataset_language, answer.training_language) for answer in known}) == 1:
        # Too little text in one volume to say anything: the other volumes of the same speaker decide.
        silent = all(answers[label].source == "uncertain"
                     and _detect_language(_get_transcript_sample(
                         text for row in groups[label] if isinstance(text := row.get("text"), str)))[0] is None
                     for label in labels if not answers[label].is_resolved)
        if silent:
            return known[0]
    if {(answer.source, answer.training_language) for answer in answers.values()} in (
            {("choice", "auto")}, {("override", "auto")}):
        # Somebody asked for no language token in every part, so the parts may differ in language.
        return DatasetLanguageResolution(None, "auto", known[0].source)
    pair, count = shares.most_common(1)[0]
    if pair[1] is not None and count >= (1 - _OTHER_LANGUAGE_SHARE) * len(rows):
        answer = next(answer for answer in known if (answer.dataset_language, answer.training_language) == pair)
        others = [f"{label or 'other clips'} ({answers[label].dataset_language or answers[label].training_language})"
                  for label in labels if answers[label].is_resolved
                  and (answers[label].dataset_language, answers[label].training_language) != pair]
        if others:
            return replace(answer, reason=f"{', '.join(others)} is too small a part of this voice to change its language.")
        return answer
    unsure = next((label for label in labels if not answers[label].is_resolved), None)
    if unsure is not None:
        question = answers[unsure]
        reason = question.reason or ""
        return _build_question(f"{unsure}: {reason}" if unsure else reason,
                               question.candidates, question.source)
    details = ", ".join(f"{label or 'other clips'} ({answers[label].dataset_language or answers[label].training_language})"
                        for label in labels)
    candidates = dict.fromkeys(
        lang for answer in known
        if (lang := answer.dataset_language or answer.training_language) is not None
    )
    return _build_question(f"The ZIPs merged into this voice are in different languages: {details}.",
                           candidates, "conflict")


def resolve_dataset_language(
    source: str | os.PathLike[str] | Sequence[Mapping[str, object]],
    *,
    name: str | None = None,
    choices: Mapping[str, str] | None = None,
    override: str | None = None,
    fallback: str | None = None,
) -> DatasetLanguageResolution:
    """Resolve one dataset's language; the only place that decides it (Rule 15).

    ``choices`` maps a dataset's name on the Voice Lab page to the language chosen for it alone;
    ``name`` is that name when ``source`` is an extracted folder.
    ``override`` is for every dataset, ``fallback`` only for those whose own language is not known.
    Without any of them an unclear dataset stays a question.
    """
    choices = validate_dataset_language_choices(choices)
    override = validate_training_language_override(override)
    fallback = validate_training_language_override(fallback)
    if not isinstance(source, (str, os.PathLike)):
        return _resolve_rows([row for row in source if isinstance(row, Mapping)], None, override, fallback)
    rows, merge_manifest = _read_dataset(source)
    is_merged = bool(_get_merged_sources(merge_manifest))
    choice = _get_choice(name or os.path.basename(source), choices, is_merged=is_merged)
    if choice is None and is_merged and rows:
        return _resolve_merged(rows, merge_manifest, choices, override, fallback)
    return _resolve_rows(rows, choice, override, fallback)


def resolve_adapter_language(
    adapter_dir: str | os.PathLike[str],
    manifest_entry: Mapping[str, object] | None = None,
) -> DatasetLanguageResolution:
    """Return the language a finished voice was trained in; this is never a question.

    ``training_meta.json`` names it since April 2026. Before that the trainer always used the
    English token, so a voice without a record was trained as English.
    """
    meta: dict[str, object] = {}
    adapter_path = Path(adapter_dir)
    try:
        if not is_link_or_junction(adapter_path):
            raw = _read_bounded_file(adapter_path / "training_meta.json", MAX_TRAINING_META_BYTES)
            loaded = _loads_json_bounded(raw.decode("utf-8-sig"))
            if isinstance(loaded, dict):
                meta = loaded
    except (OSError, ValueError, RecursionError):
        pass
    entry = manifest_entry if isinstance(manifest_entry, Mapping) else {}
    dataset_language, trained_as = (
        normalize_language_code(meta_val if isinstance(meta_val := meta.get(key), str) else None)
        or normalize_language_code(entry_val if isinstance(entry_val := entry.get(key), str) else None)
        for key in ("dataset_language", "language")
    )
    training_language = get_training_language(trained_as or dataset_language or "english")
    if dataset_language in (None, "auto"):
        dataset_language = None if training_language == "auto" else training_language
    return DatasetLanguageResolution(dataset_language, training_language, "trained")


def get_voice_speech_plan(config: Mapping[str, object] | None, voice: DatasetLanguageResolution) -> dict:
    """Return how a finished voice is tested and previewed: its sentences and the engine's settings.

    ``probes`` is None for a language without test sentences. The engine speaks in the language the
    voice was trained in. An English voice keeps TTS Language "Auto": the engine then reads the
    English sentences as before, so earlier evaluations stay comparable.
    """
    from lora_evidence import get_tts_model_settings

    settings = get_tts_model_settings(config or {})
    configured = normalize_language_code(settings.get("language"))
    if configured != voice.training_language and (configured, voice.training_language) != ("auto", "english"):
        settings["language"] = str(voice.training_language).capitalize()
    return {"probes": PROBES_BY_LANGUAGE.get(voice.dataset_language or ""), "synthesis_settings": settings}


def get_changed_language_reason(evaluation: Mapping[str, object], settings: Mapping[str, object]) -> str | None:
    """Say in plain words why an evaluation in another TTS language no longer counts, or return None."""
    earlier = evaluation.get("synthesis_settings")
    earlier = earlier.get("language") if isinstance(earlier, Mapping) else None
    if not isinstance(earlier, str) or earlier == settings.get("language"):
        return None
    language = settings.get("language")
    now = "with TTS Language Auto" if language == "Auto" else f"in {language}, the language it was trained in"
    return (f"This voice was evaluated with TTS Language {earlier}. It is now tested {now}. "
            "Run Evaluate again to get a current result.")


def get_score_comparability(dataset_language: str | None, *, tested: bool) -> dict[str, object]:
    """Explain whether an evaluation's scores compare with prior English runs."""
    language = dataset_language or "unknown"
    if not tested:
        note = (f"Not tested: no evaluation sentences exist for language '{language}'. "
                "This voice was not scored on English.")
    elif language == "english":
        note = "Same English probes, seed, thresholds, and TTS language as prior evaluations."
    else:
        note = (f"Evaluated with {language} probes; "
                "scores are not directly comparable to prior English-probe evaluations.")
    return {"comparable_with_prior_english_evaluations": tested and language == "english", "note": note}
