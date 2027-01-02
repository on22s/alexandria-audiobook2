"""Opt-in per-language dialogue-convention prompt packs (#3406 Item #2).

Hybrid architecture: AA2 keeps one shared English structural contract and
appends compact target-language dialogue-convention rules plus 1-2 synthetic
few-shot micro-examples obeying AA2's verbatim word-preservation gates and the
standing rule that quoted thought and mimicked speech are ``SPOKEN``.

Step 3 (``default_prompts_instruct*.txt``) stays strictly English-only.

The per-language dialogue-convention pack structure, the ``is_default()``
unedited-default helper, and the always-English persona ``description``
guidance are adapted from Ris8TR/Scriptorium (MIT License,
Copyright (c) 2026 Finrandojin; see ``THIRD_PARTY_NOTICES.md``). All rules
and few-shot examples below are original synthetic text written for AA2's
verbatim and quoted-thought/mimicry contracts.
"""

from __future__ import annotations

from sieg_chunk_analysis import as_chunk_analysis
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any

from lazy_regex import lazy_compile

PROMPT_LANGUAGE_KEY = "prompt_language"
PROMPT_LANGUAGE_PACK_KEY = "prompt_language_pack"
PACK_VERSION = "1"
SUPPORTED_PACK_CODES = ("en", "it", "fr", "es", "de", "ru", "zh", "ja", "ko", "pt", "pl")
PROMPT_LANGUAGE_MODES = ("off", "auto", *SUPPORTED_PACK_CODES)

# Bounded sample size for zero-dependency language detection (O(1) on large books).
DETECT_SAMPLE_CHARS = 12000
DETECT_SLICE_CHARS = DETECT_SAMPLE_CHARS // 3
MIN_SCRIPT_LETTERS = 20
MIN_KANA_CHARS = 6
MIN_LATIN_WORDS = 12
LONG_LATIN_SAMPLE_WORDS = 500
LONG_LATIN_MIN_STOP_RATIO = 0.05
LONG_LATIN_MIN_DISTINCT_STOPS = 12
LONG_LATIN_MIN_SCORE_RATIO = 2.0

_WORD_RE = lazy_compile(r"[^\W\d_]+")
_URL_RE = lazy_compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HTML_TAG_RE = lazy_compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]{0,200})?/?>")
_HTML_ENTITY_RE = lazy_compile(r"&(?:[A-Za-z]{2,10}|#\d{1,7}|#x[0-9A-Fa-f]{1,6});")
_SNAKE_IDENT_RE = lazy_compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b")
_CODE_OP_RE = lazy_compile(r"==|!=|<=|>=|=>|->|::|\+=|-=|\|\||&&")
_WIKI_HEADING_RE = lazy_compile(r"^\s*={2,}[^=\n]*={2,}\s*$", re.MULTILINE)
_CODE_LINE_RE = lazy_compile(
    r"^\s*(?:def|class|import|from\s+\w+\s+import|return|elif|function|const|let|var)\b",
    re.MULTILINE,
)
# Any Cyrillic letter outside the 33-letter Russian alphabet belongs to another language
# (Ukrainian, Belarusian, Serbian, Macedonian, Mongolian, Kazakh, Kyrgyz, etc.).
_RUSSIAN_LETTERS = frozenset("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
# Count different words, not occurrences. A few common pronouns and adverbs
# need another clue because they can form a whole clause in a related language.
_RU_STOPWORDS = frozenset(
    "что это его было был была были уже если сказал сказала подумал подумала ответил ответила "
    "только чтобы потом здесь очень пока сейчас себя меня тебя нее неё них этого этом тоже надо "
    "нет даже когда через можно нужно сказать я мы вы ты оно ее всё все мне ему ей этот эта эти "
    "тот ну вот тогда ведь где кто никто сам еще ещё вместе дома домой сюда тихо сегодня вчера "
    "утром теперь совсем опять тут будет есть ни же бы уж давай раз вдруг всегда потому который "
    "которой кого нам вас вокруг мой три два шёл шла шло шли прошла говорит пишет сидит живёт "
    "письмо сразу думает говорить может всем своим песни голоса дети держат кричат лежат "
    "стоят спустя сильно время впереди недалеко звёзды далеко отвечал дождь вечер лес светлый "
    "вышла посмотрела посмотрел вышел снова также родной дочь стоял хорошо рядом около долго весь самого "
    "пришла ушла стал стала стали ждал ждала спросил спросила читала говорили проговорил работает "
    "ночь день слово речь голос свет будут должны должен многих всех людей "
    "говорил говорила передал работал работала остались ждали увидела увидел "
    "сын думал думала давно часто стояла поёт поют лежит стоит висит читает читают "
    "написал шепнула спросили прошептала ест готовит начал играет летит звонит "
    "видит бежит идёт гремит стучит чинит заказал купил ушёл пришёл роятся воробей "
    "видел эту написано написала зачем крикнула ребята пишут хочет хочешь каждый почти какой какие".split()
)
# Mongolian uses он (year) and их (much). Leave их out of the Russian evidence.
_RU_SHARED = frozenset("как там она они он после перед между".split())
_RU_PARTICLES = frozenset(
    "не а и с из к у на в за по во о от до под над об со но без для при или него да так того".split()
)
# Russian я with a verb that agrees within a few words. A noun after a
# preposition can end like a verb, as in Bulgarian с приятел.
_RU_FIRST_PERSON_RE = lazy_compile(
    r"\bя\s+(?:[а-я]+\s+){0,4}?(?<!\b[скву]\s)(?<!\b(?:до|за|от|на|по)\s)(?<!\b(?:при|без|под)\s)"
    r"[а-я]{2,}(?:[аеиоуя]ла?|ла?с[ья]|[ую])\b"
)
_RU_VERB_END_RE = lazy_compile(r"(?:[аеёиоуыя]л[аои]?|[зрсш]л[аои]|[еёиуюя]т|[аи]ть|с[яь])$")
# Mongolian has ы only in the endings -ын, -ыг and -ны. Apart from loans it lacks
# щ, ё after a consonant, э in a word with а, о, у or я, and these verb and case endings.
_RU_SPELLING_RE = lazy_compile(
    r"ы[^\Wнг]|[^\Wн]ы$|щ|[бвгджзклмнпрстфхцчш]ё|[аоуиеюя]э|^э.*[аоуя]|ть(?:ся)?$|..(?:с[ья]|[ая]ми|[ое](?:го|му))$"
)
# Russian has these only in a few loans and surnames such as Голицын.
_MN_SPELLING_RE = lazy_compile(r"[бвгджзйклмнпрстфхцчшщ]э|аа|ээ|оо|уу|..(?:ын|ыг)$")
_BG_SHARED = frozenset("само много дали след".split())
_RU_BG_SHARED_STOPS = frozenset("вчера вечер около дома тихо почти".split())
# Whole words only. Russian genitives and locatives can look like Bulgarian
# articles, and Су and Рада can both be names in Russian.
_OTHER_CYRILLIC_WORDS = frozenset(
    # Bulgarian
    "съм работеше дойде беше трябва това като през към преди каза отговори попита тя със ако още "
    "тук всички няма може ще докато защото когато нейната неговата който която което които днес "
    "сутрин пише руски вечерта какво както защо този тези тази вече работят знам казаха всеки "
    "че е се си ние никой нямало било бяха думата думите песента адвокатите хората децата "
    "живеят казват четат пишат знаят наричат произнасят са "
    # Serbian and Macedonian
    "није који која које зашто већ још смо сте данас нешто писмо уопште апарат одлази отишли "
    "сви брзо полако врло седи спава деца дуго седели свирала веома соби поново након таа тоа "
    "таму читаа пишува што дека радили ходали гледали позориште продавницу цркву "
    # Ukrainian and Belarusian
    "вона вони було була але працювала прийде каже щоб гэта яны ужо каля котка сасна чалавек "
    "кожны таксама пасля вельмі сястра працуе працавала сядзела стаяла "
    # Kyrgyz
    "жана менен "
    # Mongolian also uses ы and э.
    "тэр энэ дээр байна гэж байлаа байсан болон нэг түүний юм биш тэгээд хэмээн "
    "маань минь намайг бид байв манай танай миний бидний тэдний".split()
)
_SHORT_QUOTE_RE = lazy_compile(r'«[^«»]{1,160}»|„[^„“]{1,160}“|“[^“”]{1,160}”|"[^"]{1,160}"')
# Project Gutenberg wraps every book, whatever its language, in English notices.
_BOILERPLATE_START_RE = lazy_compile(r"\*\*\* ?START OF[^\n]*\n")
_BOILERPLATE_END_RE = lazy_compile(r"\*\*\* ?END OF")
_BOILERPLATE_WINDOW_CHARS = 40000
_DASH_REPORTING_RE = {
    "es": lazy_compile(r"—\s*(?:dijo|pregunt[oó]|respondi[oó]|susurr[oó]|exclam[oó]|añadi[oó]|pens[oó]|murmur[oó])\b"),
    "pt": lazy_compile(r"[—–]\s*(?:disse|perguntou|respondeu|sussurrou|exclamou|pensou|murmurou|falou)\b"),
    "pl": lazy_compile(r"[—–]\s*(?:powiedzia[łl]a?|zapyta[łl]a?|odpowiedzia[łl]a?|szepn[eę][łl]a?|pomy[sś]la[łl]a?)\b"),
    "fr": lazy_compile(r"[—–]\s*(?:dit|r[eé]pondit|demanda|murmura|cria|pensa|ajouta)\b"),
    "it": lazy_compile(r"[—–]\s*(?:disse|chiese|rispose|sussurr[oò]|pens[oò]|mormor[oò]|aggiunse)\b"),
    "de": lazy_compile(r"[„“”]\s*,\s*(?:sagte|fragte|antwortete|fl[uü]sterte|dachte|murmelte|rief)\b"),
}


@dataclass(frozen=True)
class Step1Example:
    """One synthetic Step 1 micro-example with immutable entry rows."""

    source: str
    entries: tuple[tuple[str, str], ...]

    def as_rows(self) -> list[dict[str, str]]:
        return [{"type": entry_type, "text": text} for entry_type, text in self.entries]


@dataclass(frozen=True)
class LanguagePromptPack:
    """Compact per-language dialogue-convention pack layered on AA2 defaults."""

    code: str
    version: str
    display_name: str
    native_marks: str
    step1_rules_en: tuple[str, ...]
    step1_rules_american_copy_en: tuple[str, ...]
    step1_examples_native: tuple[Step1Example, ...]
    step1_examples_american_copy: tuple[Step1Example, ...]
    step2_notes_en: tuple[str, ...]
    review_notes_en: tuple[str, ...]
    persona_notes_en: tuple[str, ...]


def _ex(source: str, *entries: tuple[str, str]) -> Step1Example:
    return Step1Example(source=source, entries=entries)


_PACKS: dict[str, LanguagePromptPack] = {
    "en": LanguagePromptPack(
        code="en",
        version=PACK_VERSION,
        display_name="English",
        native_marks="“…” / ‘…’ / \"…\"",
        step1_rules_en=(
            "English dialogue uses double curly quotes (“…”), straight quotes (\"…\"), or British single quotes (‘…’).",
            "Multi-paragraph speech may omit the closing quote at the end of a paragraph and reopen at the next paragraph.",
            "Quoted thought and mimicked speech inside quote marks are SPOKEN, while unquoted narration and reporting tags stay NARRATOR.",
        ),
        step1_rules_american_copy_en=(
            "This passage uses normalized American quotes: outer dialogue is marked with “…” and nested quotes inside speech with ‘…’.",
            "Split only at outer “…” boundaries; keep nested ‘…’ quotes inside the enclosing SPOKEN entry.",
            "Quoted thought and mimicked speech inside “…” are SPOKEN, while unquoted narration and reporting tags stay NARRATOR.",
        ),
        step1_examples_native=(
            _ex(
                "She paused. “I should go,” Mara thought. “Wait here,” Tomas mimicked.",
                ("NARRATOR", "She paused."),
                ("SPOKEN", "I should go,"),
                ("NARRATOR", "Mara thought."),
                ("SPOKEN", "Wait here,"),
                ("NARRATOR", "Tomas mimicked."),
            ),
            _ex(
                "“He shouted ‘Run’ at the door,” Nora said.",
                ("SPOKEN", "He shouted ‘Run’ at the door,"),
                ("NARRATOR", "Nora said."),
            ),
        ),
        step1_examples_american_copy=(
            _ex(
                "She paused. “I should go,” Mara thought. “Wait here,” Tomas mimicked.",
                ("NARRATOR", "She paused."),
                ("SPOKEN", "I should go,"),
                ("NARRATOR", "Mara thought."),
                ("SPOKEN", "Wait here,"),
                ("NARRATOR", "Tomas mimicked."),
            ),
            _ex(
                "“He shouted ‘Run’ at the door,” Nora said.",
                ("SPOKEN", "He shouted ‘Run’ at the door,"),
                ("NARRATOR", "Nora said."),
            ),
        ),
        step2_notes_en=(
            "Attribute quoted thought and mimicked speech to the character doing the thinking or imitating, not to the speaker being quoted.",
            "Keep reporting clauses and unquoted narration as NARRATOR.",
        ),
        review_notes_en=(
            "Keep quoted thought and mimicked speech as SPOKEN under the thinking or imitating character's name.",
            "Do not expand abbreviations or rewrite punctuation.",
        ),
        persona_notes_en=(
            "Write 'description' in English (for example, describe accent and timbre in English).",
            "Keep 'ref_text' verbatim in English.",
        ),
    ),
    "it": LanguagePromptPack(
        code="it",
        version=PACK_VERSION,
        display_name="Italian",
        native_marks="«…» / “…” / —",
        step1_rules_en=(
            "Italian dialogue commonly uses caporali («…»), curly quotes (“…”), or dialogue dashes (— … —).",
            "Keep inline attribution tags (such as disse Marco or pensò Elena) as separate NARRATOR entries without rewriting verb tense.",
            "Quoted thought and mimicked speech inside «…» or “…” are SPOKEN, not NARRATOR.",
        ),
        step1_rules_american_copy_en=(
            "This passage uses normalized American quotes: outer dialogue is marked with “…” and nested quotes inside speech with ‘…’.",
            "Keep inline attribution tags (such as disse Marco or pensò Elena) as separate NARRATOR entries without rewriting verb tense.",
            "Quoted thought and mimicked speech inside “…” are SPOKEN, not NARRATOR.",
        ),
        step1_examples_native=(
            _ex(
                "«Partiamo subito» disse Marco, prendendo la borsa. «Prima di sera.»",
                ("SPOKEN", "Partiamo subito"),
                ("NARRATOR", "disse Marco, prendendo la borsa."),
                ("SPOKEN", "Prima di sera."),
            ),
            _ex(
                "Elena si fermò. «Devo dirlo» pensò.",
                ("NARRATOR", "Elena si fermò."),
                ("SPOKEN", "Devo dirlo"),
                ("NARRATOR", "pensò."),
            ),
        ),
        step1_examples_american_copy=(
            _ex(
                "“Partiamo subito” disse Marco, prendendo la borsa. “Prima di sera.”",
                ("SPOKEN", "Partiamo subito"),
                ("NARRATOR", "disse Marco, prendendo la borsa."),
                ("SPOKEN", "Prima di sera."),
            ),
            _ex(
                "Elena si fermò. “Devo dirlo” pensò.",
                ("NARRATOR", "Elena si fermò."),
                ("SPOKEN", "Devo dirlo"),
                ("NARRATOR", "pensò."),
            ),
        ),
        step2_notes_en=(
            "Italian often drops subject pronouns; use verb endings and past-participle gender agreement (-o/-a) plus roster context to identify speakers.",
            "Attribute quoted thought (pensò, si chiese) and mimicry to the character thinking or imitating.",
        ),
        review_notes_en=(
            "Preserve Italian wording, passato remoto verbs, and punctuation verbatim; do not drop attribution tags.",
            "Keep quoted thought and mimicked speech as SPOKEN under the thinking or imitating character.",
        ),
        persona_notes_en=(
            "Write 'description' in English (for example, \"native Italian speaker\").",
            "Keep 'ref_text' verbatim in Italian.",
        ),
    ),
    "fr": LanguagePromptPack(
        code="fr",
        version=PACK_VERSION,
        display_name="French",
        native_marks="« … » / —",
        step1_rules_en=(
            "French dialogue uses guillemets (« … »), often with non-breaking spaces inside the marks and before : ; ! ?, or leading dashes (—).",
            "In a hybrid guillemet exchange, a dash (—) may open a new speaker turn inside outer « … »; keep inline incises (dit-il, répondit-elle) as NARRATOR.",
            "Quoted thought and mimicked speech inside « … » are SPOKEN; preserve French spacing and apostrophes verbatim.",
        ),
        step1_rules_american_copy_en=(
            "This passage uses normalized American quotes: outer dialogue is marked with “…” and nested quotes inside speech with ‘…’.",
            "Keep inline incises (dit-il, répondit-elle) as NARRATOR and preserve French spacing and apostrophes verbatim.",
            "Quoted thought and mimicked speech inside “…” are SPOKEN, not NARRATOR.",
        ),
        step1_examples_native=(
            _ex(
                "«\u00a0Partons vite\u00a0!\u00a0» dit Claire. «\u00a0Nous sommes en retard.\u00a0»",
                ("SPOKEN", "Partons vite\u00a0!"),
                ("NARRATOR", "dit Claire."),
                ("SPOKEN", "Nous sommes en retard."),
            ),
            _ex(
                "Luc hésita. «\u00a0Je dois partir,\u00a0» pensa-t-il.",
                ("NARRATOR", "Luc hésita."),
                ("SPOKEN", "Je dois partir,"),
                ("NARRATOR", "pensa-t-il."),
            ),
        ),
        step1_examples_american_copy=(
            _ex(
                "“Partons vite\u00a0!” dit Claire. “Nous sommes en retard.”",
                ("SPOKEN", "Partons vite\u00a0!"),
                ("NARRATOR", "dit Claire."),
                ("SPOKEN", "Nous sommes en retard."),
            ),
            _ex(
                "Luc hésita. “Je dois partir,” pensa-t-il.",
                ("NARRATOR", "Luc hésita."),
                ("SPOKEN", "Je dois partir,"),
                ("NARRATOR", "pensa-t-il."),
            ),
        ),
        step2_notes_en=(
            "Use French subject/adjective/participle gender agreement (il/elle, -é/-ée) and inversion tags (dit-il, répondit-elle) as speaker evidence.",
            "Attribute quoted thought (pensa-t-il, se dit-elle) and mimicry to the character thinking or imitating.",
        ),
        review_notes_en=(
            "Preserve French spacing, elisions (d', l', qu'), and passé simple narration verbatim.",
            "Keep quoted thought and mimicked speech as SPOKEN under the thinking or imitating character.",
        ),
        persona_notes_en=(
            "Write 'description' in English (for example, \"native French speaker\").",
            "Keep 'ref_text' verbatim in French.",
        ),
    ),
    "es": LanguagePromptPack(
        code="es",
        version=PACK_VERSION,
        display_name="Spanish",
        native_marks="— / «…»",
        step1_rules_en=(
            "Spanish dialogue normally uses the raya (—) attached directly to the speech with no space, or guillemets («…»).",
            "In RAE incise punctuation (—dijo Ana—.), punctuation sits outside the closing raya; keep the incise as NARRATOR and preserve words verbatim.",
            "Quoted thought and mimicked speech inside dialogue marks are SPOKEN, not NARRATOR; keep ¿ and ¡ intact.",
        ),
        step1_rules_american_copy_en=(
            "This passage uses normalized American quotes: outer dialogue is marked with “…” and nested quotes inside speech with ‘…’.",
            "Keep Spanish raya incises (—dijo Ana—.) and reporting tags as NARRATOR without removing ¿, ¡, or sentence punctuation.",
            "Quoted thought and mimicked speech inside “…” are SPOKEN, not NARRATOR.",
        ),
        step1_examples_native=(
            _ex(
                "—Tenemos que salir —dijo Ana—. Ahora mismo.",
                ("SPOKEN", "Tenemos que salir"),
                ("NARRATOR", "dijo Ana."),
                ("SPOKEN", "Ahora mismo."),
            ),
            _ex(
                "Ana se detuvo. «Debo irme», pensó.",
                ("NARRATOR", "Ana se detuvo."),
                ("SPOKEN", "Debo irme"),
                ("NARRATOR", ", pensó."),
            ),
        ),
        step1_examples_american_copy=(
            _ex(
                "—Tenemos que salir —dijo Ana—. Ahora mismo.",
                ("SPOKEN", "Tenemos que salir"),
                ("NARRATOR", "dijo Ana."),
                ("SPOKEN", "Ahora mismo."),
            ),
            _ex(
                "Ana se detuvo. “Debo irme”, pensó.",
                ("NARRATOR", "Ana se detuvo."),
                ("SPOKEN", "Debo irme"),
                ("NARRATOR", ", pensó."),
            ),
        ),
        step2_notes_en=(
            "Spanish often omits subject pronouns; use verb conjugations, lowercase reporting verbs (dijo, respondió, preguntó), and gendered adjectives (-o/-a) for speaker attribution.",
            "Attribute quoted thought (pensó, se dijo) and mimicry to the character thinking or imitating.",
        ),
        review_notes_en=(
            "Preserve Spanish accents, ¿/¡ marks, and raya incise punctuation verbatim.",
            "Keep quoted thought and mimicked speech as SPOKEN under the thinking or imitating character.",
        ),
        persona_notes_en=(
            "Write 'description' in English (for example, \"native Spanish speaker\").",
            "Keep 'ref_text' verbatim in Spanish.",
        ),
    ),
    "de": LanguagePromptPack(
        code="de",
        version=PACK_VERSION,
        display_name="German",
        native_marks="„…“ / ‚…‘ / »…«",
        step1_rules_en=(
            "German dialogue uses low-high quotes („…“) or inward guillemets (»…«), with nested quotes in ‚…‘ or ›…‹.",
            "Reporting clauses (Begleitsätze) sit outside the quotes after a comma (\", sagte er.\") and stay NARRATOR.",
            "Quoted thoughts (Gedanken) and mimicked speech inside quote marks are SPOKEN, not NARRATOR; preserve German capitalization and ß verbatim.",
        ),
        step1_rules_american_copy_en=(
            "This passage uses normalized American quotes: outer dialogue is marked with “…” and nested quotes inside speech with ‘…’.",
            "Split only at outer “…” boundaries; keep nested ‘…’ quotes inside the enclosing SPOKEN entry and keep Begleitsätze as NARRATOR.",
            "Quoted thoughts (Gedanken) and mimicked speech inside “…” are SPOKEN, not NARRATOR; preserve German capitalization and ß verbatim.",
        ),
        step1_examples_native=(
            _ex(
                "„Wir müssen gehen“, sagte Erik. „Ich bleibe hier“, dachte Hanna.",
                ("SPOKEN", "Wir müssen gehen"),
                ("NARRATOR", ", sagte Erik."),
                ("SPOKEN", "Ich bleibe hier"),
                ("NARRATOR", ", dachte Hanna."),
            ),
            _ex(
                "„Er rief ‚Lauf‘ an der Tür“, sagte Hanna.",
                ("SPOKEN", "Er rief ‚Lauf‘ an der Tür"),
                ("NARRATOR", ", sagte Hanna."),
            ),
        ),
        step1_examples_american_copy=(
            _ex(
                "“Wir müssen gehen”, sagte Erik. “Ich bleibe hier”, dachte Hanna.",
                ("SPOKEN", "Wir müssen gehen"),
                ("NARRATOR", ", sagte Erik."),
                ("SPOKEN", "Ich bleibe hier"),
                ("NARRATOR", ", dachte Hanna."),
            ),
            _ex(
                "“Er rief ‘Lauf’ an der Tür”, sagte Hanna.",
                ("SPOKEN", "Er rief ‘Lauf’ an der Tür"),
                ("NARRATOR", ", sagte Hanna."),
            ),
        ),
        step2_notes_en=(
            "Keep German pronouns (er/sie) and inflected character names/titles matched to the canonical roster name.",
            "Attribute quoted thoughts (dachte, fragte sich) and mimicry to the character thinking or imitating.",
        ),
        review_notes_en=(
            "Preserve German noun capitalization, umlauts, and ß verbatim; do not drop Begleitsätze.",
            "Keep quoted thought and mimicked speech as SPOKEN under the thinking or imitating character.",
        ),
        persona_notes_en=(
            "Write 'description' in English (for example, \"native German speaker\").",
            "Keep 'ref_text' verbatim in German.",
        ),
    ),
    "ru": LanguagePromptPack(
        code="ru",
        version=PACK_VERSION,
        display_name="Russian",
        native_marks="— / «…» / „…“",
        step1_rules_en=(
            "Russian dialogue uses paragraph-leading em dashes (— … —) or guillemets («…»), with nested quotes in „…“.",
            "In Rosenthal-style incises (— Реплика, — сказал он. — Продолжение.), keep each speech half SPOKEN and the reporting clause NARRATOR.",
            "Quoted thought and mimicked speech inside dialogue marks are SPOKEN; preserve Cyrillic wording, punctuation, and case endings verbatim.",
        ),
        step1_rules_american_copy_en=(
            "This passage uses normalized American quotes: outer dialogue is marked with “…” and nested quotes inside speech with ‘…’.",
            "Split only at outer “…” boundaries; keep nested ‘…’ quotes inside the enclosing SPOKEN entry and keep reporting clauses as NARRATOR.",
            "Quoted thought and mimicked speech inside “…” are SPOKEN; preserve Cyrillic wording and case endings verbatim.",
        ),
        step1_examples_native=(
            _ex(
                "— Надо уходить, — сказал Иван. — Уже поздно.",
                ("SPOKEN", "Надо уходить,"),
                ("NARRATOR", "сказал Иван."),
                ("SPOKEN", "Уже поздно."),
            ),
            _ex(
                "«Пойдём скорее», — подумал Иван.",
                ("SPOKEN", "Пойдём скорее"),
                ("NARRATOR", ", — подумал Иван."),
            ),
        ),
        step1_examples_american_copy=(
            _ex(
                "— Надо уходить, — подумал Иван. — Уже поздно.",
                ("SPOKEN", "Надо уходить,"),
                ("NARRATOR", "подумал Иван."),
                ("SPOKEN", "Уже поздно."),
            ),
            _ex(
                "“Он крикнул ‘Беги’ у двери”, — сказала Анна.",
                ("SPOKEN", "Он крикнул ‘Беги’ у двери"),
                ("NARRATOR", ", — сказала Анна."),
            ),
        ),
        step2_notes_en=(
            "Russian past-tense verbs mark gender (сказал vs сказала, подумал vs подумала); use them with case-inflected names to map back to the canonical roster spelling.",
            "Attribute quoted thought (подумал, решила) and mimicry to the character thinking or imitating.",
        ),
        review_notes_en=(
            "Preserve Russian Cyrillic text, ё/е usage, dashes, and inflected forms verbatim.",
            "Keep quoted thought and mimicked speech as SPOKEN under the thinking or imitating character.",
        ),
        persona_notes_en=(
            "Write 'description' in English (for example, \"native Russian speaker\").",
            "Keep 'ref_text' verbatim in Russian.",
        ),
    ),
    "zh": LanguagePromptPack(
        code="zh",
        version=PACK_VERSION,
        display_name="Chinese",
        native_marks="“…” / ‘…’ / 「…」 / 『…』",
        step1_rules_en=(
            "Chinese dialogue uses full-width quotes (“…” with nested ‘…’) or corner brackets (「…」 with nested 『…』).",
            "Do not insert ASCII spaces between characters or around full-width punctuation (，。！？：；).",
            "Quoted thought and mimicked speech inside dialogue quotes are SPOKEN, while attribution tags (他说、她心想) stay NARRATOR.",
        ),
        step1_rules_american_copy_en=(
            "This passage uses normalized American quotes: outer dialogue is marked with “…” and nested quotes inside speech with ‘…’.",
            "Do not insert ASCII spaces between Chinese characters or around full-width punctuation (，。！？：；).",
            "Split only at outer “…” boundaries; quoted thought and mimicked speech inside “…” are SPOKEN, and attribution tags stay NARRATOR.",
        ),
        step1_examples_native=(
            _ex(
                "林明停下脚步。“我们走吧，”他说。“天快黑了。”",
                ("NARRATOR", "林明停下脚步。"),
                ("SPOKEN", "我们走吧，"),
                ("NARRATOR", "他说。"),
                ("SPOKEN", "天快黑了。"),
            ),
            _ex(
                "“他喊道：‘快跑！’”林明心想。",
                ("SPOKEN", "他喊道：‘快跑！’"),
                ("NARRATOR", "林明心想。"),
            ),
        ),
        step1_examples_american_copy=(
            _ex(
                "林明停下脚步。“我们走吧，”他说。“天快黑了。”",
                ("NARRATOR", "林明停下脚步。"),
                ("SPOKEN", "我们走吧，"),
                ("NARRATOR", "他说。"),
                ("SPOKEN", "天快黑了。"),
            ),
            _ex(
                "“他喊道：‘快跑！’”林明心想。",
                ("SPOKEN", "他喊道：‘快跑！’"),
                ("NARRATOR", "林明心想。"),
            ),
        ),
        step2_notes_en=(
            "Chinese uses 他/她 and short reporting clauses (他说、她想、问道); pay close attention to unspaced context before and after each quote.",
            "Attribute quoted thought (心想、暗想) and mimicry to the character thinking or imitating.",
        ),
        review_notes_en=(
            "Preserve Chinese characters (Simplified or Traditional as printed) and full-width punctuation verbatim without adding spaces.",
            "Keep quoted thought and mimicked speech as SPOKEN under the thinking or imitating character.",
        ),
        persona_notes_en=(
            "Write 'description' in English (for example, \"native Mandarin Chinese speaker\").",
            "Keep 'ref_text' verbatim in Chinese.",
        ),
    ),
    "ja": LanguagePromptPack(
        code="ja",
        version=PACK_VERSION,
        display_name="Japanese",
        native_marks="「…」 / 『…』",
        step1_rules_en=(
            "Japanese dialogue uses corner brackets (「…」), with nested quotes in double corner brackets (『…』).",
            "Do not insert ASCII spaces between characters; keep Japanese particles and punctuation (と、。！？) verbatim.",
            "Quoted thought and mimicked speech inside 「…」 are SPOKEN, while attribution clauses (と言った、と思った) stay NARRATOR.",
        ),
        step1_rules_american_copy_en=(
            "This passage uses normalized American quotes: outer dialogue is marked with “…” and nested quotes inside speech with ‘…’.",
            "Do not insert ASCII spaces between Japanese characters; keep particles and punctuation (と、。！？) verbatim.",
            "Split only at outer “…” boundaries; quoted thought and mimicked speech inside “…” are SPOKEN, and attribution clauses stay NARRATOR.",
        ),
        step1_examples_native=(
            _ex(
                "「早く行こう」と健は言った。「もう暗い。」",
                ("SPOKEN", "早く行こう"),
                ("NARRATOR", "と健は言った。"),
                ("SPOKEN", "もう暗い。"),
            ),
            _ex(
                "「戻るべきだ」と美咲は思った。「急ごう。」",
                ("SPOKEN", "戻るべきだ"),
                ("NARRATOR", "と美咲は思った。"),
                ("SPOKEN", "急ごう。"),
            ),
        ),
        step1_examples_american_copy=(
            _ex(
                "“早く行こう”と健は言った。“もう暗い。”",
                ("SPOKEN", "早く行こう"),
                ("NARRATOR", "と健は言った。"),
                ("SPOKEN", "もう暗い。"),
            ),
            _ex(
                "“戻るべきだ”と美咲は思った。“‘北の駅’で会おう。”",
                ("SPOKEN", "戻るべきだ"),
                ("NARRATOR", "と美咲は思った。"),
                ("SPOKEN", "‘北の駅’で会おう。"),
            ),
        ),
        step2_notes_en=(
            "Japanese often omits pronouns; use sentence-ending particles, first-person forms (私/俺/僕/あたし), honorifics, and attribution tags (と言った、と思った) for speaker identification.",
            "Attribute quoted thought (と思った、考えた) and mimicry to the character thinking or imitating.",
        ),
        review_notes_en=(
            "Preserve kanji, kana, honorifics, and punctuation verbatim without inserting spaces.",
            "Keep quoted thought and mimicked speech as SPOKEN under the thinking or imitating character.",
        ),
        persona_notes_en=(
            "Write 'description' in English (for example, \"native Japanese speaker\").",
            "Keep 'ref_text' verbatim in Japanese.",
        ),
    ),
    "ko": LanguagePromptPack(
        code="ko",
        version=PACK_VERSION,
        display_name="Korean",
        native_marks="“…” / ‘…’",
        step1_rules_en=(
            "Korean dialogue uses double curly quotes (“…”), while single quotes (‘…’) commonly mark internal thought or nested quotes.",
            "Quoted thought in ‘…’ and mimicked speech inside dialogue marks are SPOKEN, not NARRATOR; keep attribution clauses (말했다, 생각했다) as NARRATOR.",
            "Preserve Korean spacing (띄어쓰기), particles, and punctuation verbatim.",
        ),
        step1_rules_american_copy_en=(
            "This passage uses normalized American quotes: outer dialogue is marked with “…” and nested quotes inside speech with ‘…’.",
            "Split only at outer “…” boundaries; keep nested ‘…’ quotes inside the enclosing SPOKEN entry.",
            "Quoted thought and mimicked speech inside “…” are SPOKEN, while attribution clauses (말했다, 생각했다) stay NARRATOR.",
        ),
        step1_examples_native=(
            _ex(
                "“지금 가야 해.” 민수가 말했다. “늦었어.”",
                ("SPOKEN", "지금 가야 해."),
                ("NARRATOR", "민수가 말했다."),
                ("SPOKEN", "늦었어."),
            ),
            _ex(
                "‘돌아가야 해.’ 지수가 생각했다.",
                ("SPOKEN", "돌아가야 해."),
                ("NARRATOR", "지수가 생각했다."),
            ),
        ),
        step1_examples_american_copy=(
            _ex(
                "“지금 가야 해.” 민수가 말했다. “늦었어.”",
                ("SPOKEN", "지금 가야 해."),
                ("NARRATOR", "민수가 말했다."),
                ("SPOKEN", "늦었어."),
            ),
            _ex(
                "“돌아가야 해.” 지수가 생각했다.",
                ("SPOKEN", "돌아가야 해."),
                ("NARRATOR", "지수가 생각했다."),
            ),
        ),
        step2_notes_en=(
            "Use Korean speech-level endings (반말 vs 존댓말), particles, and reporting verbs (말했다, 물었다, 생각했다) to track speakers.",
            "Attribute quoted thought (‘…’ or 생각했다) and mimicry to the character thinking or imitating.",
        ),
        review_notes_en=(
            "Preserve Hangul spacing, speech levels, and punctuation verbatim.",
            "Keep quoted thought and mimicked speech as SPOKEN under the thinking or imitating character.",
        ),
        persona_notes_en=(
            "Write 'description' in English (for example, \"native Korean speaker\").",
            "Keep 'ref_text' verbatim in Korean.",
        ),
    ),
    "pt": LanguagePromptPack(
        code="pt",
        version=PACK_VERSION,
        display_name="Portuguese",
        native_marks="— / «…» / “…”",
        step1_rules_en=(
            "Portuguese dialogue commonly uses the travessão (—) with spaces around incises, or guillemets («…») and curly quotes (“…”).",
            "Keep inline reporting verbs (disse Pedro, pensou Ana) as separate NARRATOR entries between SPOKEN halves.",
            "Quoted thought and mimicked speech inside dialogue marks are SPOKEN, not NARRATOR; preserve diacritics verbatim.",
        ),
        step1_rules_american_copy_en=(
            "This passage uses normalized American quotes: outer dialogue is marked with “…” and nested quotes inside speech with ‘…’.",
            "Keep inline reporting verbs (disse Pedro, pensou Ana) as separate NARRATOR entries between SPOKEN halves.",
            "Quoted thought and mimicked speech inside “…” are SPOKEN, not NARRATOR; preserve diacritics verbatim.",
        ),
        step1_examples_native=(
            _ex(
                "— Vamos embora — disse Pedro — antes que escureça.",
                ("SPOKEN", "Vamos embora"),
                ("NARRATOR", "disse Pedro"),
                ("SPOKEN", "antes que escureça."),
            ),
            _ex(
                "«Vamos embora», pensou Pedro. «Antes que escureça.»",
                ("SPOKEN", "Vamos embora"),
                ("NARRATOR", ", pensou Pedro."),
                ("SPOKEN", "Antes que escureça."),
            ),
        ),
        step1_examples_american_copy=(
            _ex(
                "— Vamos embora — disse Pedro — antes que escureça.",
                ("SPOKEN", "Vamos embora"),
                ("NARRATOR", "disse Pedro"),
                ("SPOKEN", "antes que escureça."),
            ),
            _ex(
                "“Vamos embora”, pensou Pedro. “Antes que escureça.”",
                ("SPOKEN", "Vamos embora"),
                ("NARRATOR", ", pensou Pedro."),
                ("SPOKEN", "Antes que escureça."),
            ),
        ),
        step2_notes_en=(
            "Portuguese often drops subject pronouns; use verb endings, gendered agreement (-o/-a), and reporting verbs (disse, perguntou, pensou) as speaker clues.",
            "Attribute quoted thought (pensou, disse para si) and mimicry to the character thinking or imitating.",
        ),
        review_notes_en=(
            "Preserve Portuguese accents, cedillas, and travessão spacing verbatim.",
            "Keep quoted thought and mimicked speech as SPOKEN under the thinking or imitating character.",
        ),
        persona_notes_en=(
            "Write 'description' in English (for example, \"native Portuguese speaker\").",
            "Keep 'ref_text' verbatim in Portuguese.",
        ),
    ),
    "pl": LanguagePromptPack(
        code="pl",
        version=PACK_VERSION,
        display_name="Polish",
        native_marks="– / — / „…”",
        step1_rules_en=(
            "Polish dialogue typically opens turns with a myślnik (– or —) and separates inline incises (powiedziała Anna, pomyślał Jan) as NARRATOR.",
            "Quoted phrases, titles, and thoughts may also appear in low-high quotes („…”).",
            "Quoted thought and mimicked speech inside dialogue marks are SPOKEN; preserve Polish diacritics and inflected names verbatim.",
        ),
        step1_rules_american_copy_en=(
            "This passage uses normalized American quotes: outer dialogue is marked with “…” and nested quotes inside speech with ‘…’.",
            "Keep inline incises (powiedziała Anna, pomyślał Jan) as NARRATOR.",
            "Quoted thought and mimicked speech inside “…” are SPOKEN; preserve Polish diacritics and inflected names verbatim.",
        ),
        step1_examples_native=(
            _ex(
                "– Wyjdźmy – powiedziała Anna – zanim nas zauważą.",
                ("SPOKEN", "Wyjdźmy"),
                ("NARRATOR", "powiedziała Anna"),
                ("SPOKEN", "zanim nas zauważą."),
            ),
            _ex(
                "„Musimy wyjść”, pomyślała Anna. „Zaraz.”",
                ("SPOKEN", "Musimy wyjść"),
                ("NARRATOR", ", pomyślała Anna."),
                ("SPOKEN", "Zaraz."),
            ),
        ),
        step1_examples_american_copy=(
            _ex(
                "– Wyjdźmy – powiedziała Anna – zanim nas zauważą.",
                ("SPOKEN", "Wyjdźmy"),
                ("NARRATOR", "powiedziała Anna"),
                ("SPOKEN", "zanim nas zauważą."),
            ),
            _ex(
                "“Musimy wyjść”, pomyślała Anna. “Zaraz.”",
                ("SPOKEN", "Musimy wyjść"),
                ("NARRATOR", ", pomyślała Anna."),
                ("SPOKEN", "Zaraz."),
            ),
        ),
        step2_notes_en=(
            "Polish past-tense verbs mark speaker gender (powiedział vs powiedziała, pomyślał vs pomyślała); map inflected names back to the canonical roster spelling.",
            "Attribute quoted thought (pomyślał, pomyślała) and mimicry to the character thinking or imitating.",
        ),
        review_notes_en=(
            "Preserve Polish diacritics (ą, ć, ę, ł, ń, ó, ś, ź, ż) and inflected forms verbatim.",
            "Keep quoted thought and mimicked speech as SPOKEN under the thinking or imitating character.",
        ),
        persona_notes_en=(
            "Write 'description' in English (for example, \"native Polish speaker\").",
            "Keep 'ref_text' verbatim in Polish.",
        ),
    ),
}

# Distinctive, high-precision stopwords for Latin-script languages.
_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({
        "the", "and", "that", "with", "from", "this", "have", "were", "said",
        "would", "could", "their", "there", "which", "about", "thought", "asked",
        "his", "her", "she", "they", "was", "not", "you", "for", "but",
    }),
    "it": frozenset({
        "il", "lo", "gli", "della", "dello", "degli", "delle", "che", "non",
        "sono", "era", "disse", "chiese", "rispose", "pensò", "una", "per",
        "con", "questo", "questa", "suo", "sua", "loro", "come", "anche",
    }),
    "fr": frozenset({
        "le", "les", "des", "une", "est", "sont", "était", "dans", "pour",
        "avec", "plus", "vous", "nous", "elles", "ils", "mais", "pas", "que",
        "qui", "sur", "tout", "dit", "répondit", "demanda", "elle", "lui",
    }),
    "es": frozenset({
        "el", "los", "las", "un", "una", "unos", "unas", "del", "al", "en",
        "es", "son", "pero", "muy", "está", "estaba", "dijo", "preguntó",
        "respondió", "pensó", "había", "sus", "ese", "esa", "más", "todo",
        "sin", "sobre", "ella", "ellos", "ellas",
    }),
    "de": frozenset({
        "der", "die", "das", "den", "dem", "und", "ist", "war", "nicht",
        "ein", "eine", "einer", "einem", "mit", "für", "auf", "auch", "sich",
        "sagte", "fragte", "dachte", "ihr", "sein", "seine", "aber", "nach",
    }),
    "pt": frozenset({
        "os", "as", "um", "uma", "do", "da", "dos", "das", "no", "na", "em",
        "ao", "pelo", "pela", "não", "são", "foi", "está", "estava", "mas",
        "disse", "perguntou", "respondeu", "pensou", "muito", "isso", "isto",
        "esse", "essa", "ele", "ela", "eles", "elas", "seu", "sua", "também",
        "ainda", "quando",
    }),
    "pl": frozenset({
        "nie", "się", "jest", "był", "była", "było", "oraz", "jestem", "tego",
        "jak", "ale", "czy", "już", "tylko", "przez", "powiedział", "powiedziała",
        "zapytał", "zapytała", "pomyślał", "pomyślała", "jego", "jej", "kiedy",
    }),
}

_LATIN_CHAR_CUES: dict[str, tuple[str, float]] = {
    "de": ("ßäöü", 0.5),
    "pl": ("ąęćłńśźż", 0.8),
    "pt": ("ãõ", 0.8),
    "es": ("¿¡ñ", 0.8),
    "fr": ("œçê", 0.35),
    "it": ("ìòè", 0.35),
}

# Compare the winner only with languages that share its frequent words.
# Shared articles (les, una, os, da...) cannot settle that comparison.
_CATALAN = frozenset(
    "amb els dels és però això aquest aquesta aquests aquestes perquè més hem abans encara només també "
    "gat gos llop pastís comunitat qualitat molt seva seves sense pel pels vora eren havia "
    "forn nen nens nena nenes jardí plaça carrer "
    "així quan digué vaig són hi avui jo als què tot tota tots totes aquell aquella seus "
    "pertanyi estatut deixar avis avi àvia vespre menja arribi demà prop viu pati poble llibertat "
    "drets humans persones ningú éssers tothom dret qualsevol sigui podrà altra cap mena altre "
    "mateix cadascú article homes tenen mateixos tenir fer nacions món fonament llei "
    "lliure lliurement durant dins segons nivell tant serà estat seu mai pare mare van i".split()
)
_CATALAN_SHARED = {
    "es": frozenset("el un una del al en es son sobre ella van les pare aquella".split()),
    "fr": frozenset("les des que qui elles pas dit demanda est cap mare mai article avis durant tant".split()),
    "it": frozenset("una per era lo i però mare pare ben del mai altra".split()),
}
# Close Iberian, Occitan, and Judaeo-Spanish relatives that share Spanish articles/prepositions (#4290, #4320).
_IBERIAN_OCCITAN_SHARED_ES = frozenset(
    "el los las un una del al en es son sobre pero ella".split()
)
_ES_RELATIVE_EXTRA_SUPPORT = frozenset(
    "están hacia ciudad dónde aquí allí nadie después ahora siempre nunca "
    "hacer hizo hecho dicho día días dios hermano hermana mañana pequeño pequeña "
    "llave llaves año años".split()
)
_ASTURIAN_ES_RIVALS = frozenset(
    "colos nun dende entá mientres tamién esti estes otru otres elles elli tán yá "
    "equí ónde nós vós drechos drechu llibertá xusticia xuníes nel nes tol tolos toles "
    "pol poles fai quiciabes magar sicasí "
    "dexar dexé dexó faló falar falaron".split()
)
# Ambiguous in Spanish (indirect pronoun les, archaic prep so, Rioplatense sos);
# count only when corroborated by an independent Asturian cue.
_ASTURIAN_AMBIGUOUS = frozenset("les so sos".split())
_ARAGONESE_ES_RIVALS = frozenset(
    "dengún denguna mientres enta allora alavez iste ista istos istas ixe ixa ixos ixas "
    "dica dimpués ye yera yeran heba heban trobó trobau deixar deixó deixau deixada deixé "
    "chirmán chirmana chirmans ón finestra atros atro atra "
    "viello viella viellos viellas fillo filla fillos fillas muller taula puyar baixar".split()
)
_ARAGONESE_AMBIGUOUS = frozenset("os as an".split())
_OCCITAN_ES_RIVALS = frozenset(
    "dins amb ambe lou lous nou deu aicí defòra aquò aqueste aquesta perqué tanben totjorn "
    "jamai èra èran èron nuèch vilatge ostal fraire crompar vau matin taula rets pescadors".split()
)
_LADINO_ES_RIVALS = frozenset(
    "ke kon komo kada kuando kual kuales porke sovre dinguno dinguna "
    "djustisia djente djuntos famiya paiz palavra disheron artikolo "
    "edukasion proteksion dinyidad rekonosimiento kreensias kavzado "
    "konsensia yegada mizeria esensial kaza kaye peshkado manyana "
    "sivdad leshos ermano luvia kerer".split()
)
_ES_NON_SPANISH_ELISION_RE = lazy_compile(
    r"(?:^|[\s—–«“\"(¿¡])[ldns]['\u2019][a-záéíóúüñàèò]|[a-záéíóúüñ]+['\u2019]l\b"
)
_ES_GRAVE_WORD_RE = lazy_compile(r"\b[^\W\d_]*[àèò][^\W\d_]*\b")
_OCCITAN_VERB_END_RE = lazy_compile(r"(?:èron|èt)$")
_OCCITAN_IMPERFECT_IA_RE = lazy_compile(r"iá$")
_ARAGONESE_PARTICIPLE_RE = lazy_compile(r"^[a-záéíóúüñ]{3,}[^aeioúáéíóu]au$")
_ASTURIAN_U_NOUN_RE = lazy_compile(r"^[a-záéíóúüñ]{4,}u$")
_ES_U_ALLOWED = frozenset(
    "espíritu espiritu tribu ímpetu impetu peru zulu machu picchu "
    "haiku sudoku tiramisu honolulu malibu bureau bayou bijou caribou wagyu shoyu bantu".split()
)
_GALICIAN = frozenset(
    "dun dunha duns dunhas nunha nunhas cun cunha cuns cunhas coa coas máis xa tamén aínda quen "
    "nun moi moito tiña súa súas dixo preguntou sen peirao peiraos ningunha moitas moitos "
    "teñen teño dende nin mentres despois xunto xente mulleres nenos nenas tódolos tódalas "
    "persoa persoas pobo xeral xerais "
    "praza prazas homes nais saen volven cando ninguén estaba aldea xardín tiñan xusto "
    "había dereito dereitos deberá traballo calquera ningún veciños atopou mañá rúa "
    "nacemento crecemento mercou tellado vello libre progreso palabra ventá saíu crenzas".split()
)
# These can also be Portuguese nouns or names. Count them only alongside
# an independent indication of Galician, never as a veto on their own.
_GL_AMBIGUOUS = frozenset("unha unhas non muller".split())
_HAUSA = frozenset(
    "ya ta ba ko kuma yana shi cikin wanda wannan kasuwa gida gidan kayan zuwa dawo abinci littafi yamma "
    "su ne za ke ga yi yin duk duka suna kowa kowane mutum yake daga sai sayi shiga tafi suka wasa yara".split()
)
_TOBA = frozenset("huo qataq otaq mayi nache ñi qom".split())
_PORTUGUESE_CONTEXT = (_LATIN_STOPWORDS["pt"] - {"da", "na", "do", "no"}) | {
    "naquele", "minha", "meu", "você", "vocês", "de", "que", "com", "para", "se", "por", "o", "e",
    "casa", "janela", "rua", "noite", "luz", "escola", "sala", "pessoa", "trabalho",
}
_WINNER_CUES = {
    "es": frozenset("con mientras desde antes hasta hijo hija padre abuelo tío vive barrio "
                    "pueblo tenía jardín cuando niño también".split()),
    "fr": frozenset("au aux du et ont très où là être avait fait encore pense croit sait clefs "
                    "restent viennent vont ce cet étaient".split()),
    "it": frozenset("nella nelle dalla dall perché dietro alla aveva sotto nonno padre gatto".split()),
    "pt": frozenset("com depois ninguém guia estavam sai saem saiu muito uma não são quando então também".split()),
}
# Ignore balanced names after a linking preposition, including initials
# or a line wrap. Do not discard quoted dialogue across the book.
_WRAPPED_NAME_RE = lazy_compile(
    r"""\b(?:de|di|du|da)\s*(?:\[[^\[\]]{1,80}\]|\([^()]{1,80}\)|«[^«»]{1,80}»|“[^“”]{1,80}”|"[^"]{1,80}")"""
)
_NL_STOPWORDS = frozenset(
    "het van een dat niet met voor hij maar aan uit door over naar bij zijn werd nog haar zei".split()
)


def get_language_pack(code: str | None) -> LanguagePromptPack | None:
    """Return the shipped pack for ``code``, or None when absent/off."""
    if not isinstance(code, str):
        return None
    normalized = code.strip().lower()
    if normalized in ("", "off", "auto"):
        return None
    return _PACKS.get(normalized)


def list_language_packs() -> tuple[LanguagePromptPack, ...]:
    """Return all shipped language packs in canonical order."""
    return tuple(_PACKS[code] for code in SUPPORTED_PACK_CODES)


def validate_prompt_language_mode(value: str | None) -> str:
    """Validate and normalize a ``prompt_language`` setting value."""
    if value is None or value == "":
        return "off"
    if not isinstance(value, str):
        raise ValueError(f"prompt_language must be one of {PROMPT_LANGUAGE_MODES} (got {value!r})")
    normalized = value.strip().lower()
    if normalized == "":
        return "off"
    if normalized not in PROMPT_LANGUAGE_MODES:
        raise ValueError(f"prompt_language must be one of {PROMPT_LANGUAGE_MODES} (got {value!r})")
    return normalized


def _pack_to_canonical_payload(pack: LanguagePromptPack) -> dict[str, Any]:
    return {
        "code": pack.code,
        "version": pack.version,
        "display_name": pack.display_name,
        "native_marks": pack.native_marks,
        "step1_rules_en": list(pack.step1_rules_en),
        "step1_rules_american_copy_en": list(pack.step1_rules_american_copy_en),
        "step1_examples_native": [
            {"source": ex.source, "output": ex.as_rows()} for ex in pack.step1_examples_native
        ],
        "step1_examples_american_copy": [
            {"source": ex.source, "output": ex.as_rows()} for ex in pack.step1_examples_american_copy
        ],
        "step2_notes_en": list(pack.step2_notes_en),
        "review_notes_en": list(pack.review_notes_en),
        "persona_notes_en": list(pack.persona_notes_en),
    }


def get_language_pack_sha256(pack: LanguagePromptPack) -> str:
    """Return the canonical SHA-256 hex digest of a shipped pack."""
    encoded = json.dumps(
        _pack_to_canonical_payload(pack),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def get_language_pack_identity(pack: LanguagePromptPack | None) -> tuple[str, str, str] | None:
    """Return ``(code, version, sha256)`` for ``pack``, or None."""
    if pack is None:
        return None
    return (pack.code, pack.version, get_language_pack_sha256(pack))


def get_language_pack_fingerprint(pack: LanguagePromptPack | None) -> dict[str, str] | None:
    """Return checkpoint-friendly ``{"code", "version", "sha256"}``, or None."""
    identity = get_language_pack_identity(pack)
    if identity is None:
        return None
    code, version, sha256 = identity
    return {"code": code, "version": version, "sha256": sha256}


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def is_default(text: str | None, shipped_defaults: Iterable[str] = ()) -> bool:
    """Return True if ``text`` is blank or matches any shipped default after whitespace normalization.

    Adapted from Ris8TR/Scriptorium's ``prompt_library.is_default()`` so callers can
    store ``""`` for unedited prompts and preserve real user edits when switching packs.
    """
    if text is None or not isinstance(text, str):
        return True
    normalized = _normalize_ws(text)
    if not normalized:
        return True
    return any(normalized == _normalize_ws(candidate) for candidate in shipped_defaults if isinstance(candidate, str))


def _splits_detection_word(text: str, offset: int) -> bool:
    """Only the Latin and Cyrillic detectors use individual words."""
    left_idx = offset - 1
    while left_idx > 0 and text[left_idx] == "\u0301":
        left_idx -= 1
    right_idx = offset
    while right_idx < len(text) and text[right_idx] == "\u0301":
        right_idx += 1
    if right_idx >= len(text):
        return False
    left, right = text[left_idx], text[right_idx]
    if not left.isalpha() or not right.isalpha():
        return False
    script = _classify_letter(left)
    return script in {"latin", "cyrillic"} and script == _classify_letter(right)


def _get_detection_sample(text: str) -> str:
    """Sample inside the book: its first and last pages are often notices, titles, or an index."""
    head = _BOILERPLATE_START_RE.search(text, 0, _BOILERPLATE_WINDOW_CHARS)
    start = head.end() if head else 0
    tail = _BOILERPLATE_END_RE.search(text, max(start, len(text) - _BOILERPLATE_WINDOW_CHARS))
    end = tail.start() if tail else len(text)
    if end - start <= DETECT_SAMPLE_CHARS:
        return text[start:end]
    step = (end - start) // 4
    slices = []
    for middle in (start + step, start + 2 * step, start + 3 * step):
        # Trim inward so a cut through "sushi" cannot create the Hausa word "shi".
        left, right = middle - DETECT_SLICE_CHARS // 2, middle + DETECT_SLICE_CHARS // 2
        while left < right and _splits_detection_word(text, left):
            left += 1
        while left < right and _splits_detection_word(text, right):
            right -= 1
        slices.append(text[left:right])
    return "\n".join(slices)


def _classify_letter(ch: str) -> str:
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
        return "hangul"
    if 0x3040 <= code <= 0x309F or 0x30A0 <= code <= 0x30FF or 0xFF66 <= code <= 0xFF9F:
        return "kana"
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0xF900 <= code <= 0xFAFF:
        return "han"
    if 0x0400 <= code <= 0x052F:
        return "cyrillic"
    if code < 0x0250 or 0x1E00 <= code <= 0x1EFF:
        return "latin"
    return "other"


def _sanitize_detection_sample(sample: str) -> str:
    """Strip URLs and HTML markup, returning '' for code-heavy samples."""
    cleaned = _URL_RE.sub(" ", sample)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _HTML_ENTITY_RE.sub(" ", cleaned)
    code_check = _WIKI_HEADING_RE.sub(" ", cleaned)
    code_signals = (
        len(_CODE_OP_RE.findall(code_check))
        + len(_CODE_LINE_RE.findall(code_check))
        + len(_SNAKE_IDENT_RE.findall(code_check))
    )
    if code_signals >= 3:
        return ""
    code_chars = sum(1 for ch in code_check if ch in "{}[]=<>;_\\")
    if code_chars >= 8 and code_chars / max(1, len(code_check)) >= 0.04:
        return ""
    return cleaned


def _has_russian_evidence(sample: str, *, including_quotes: str = "") -> bool:
    tokens = _WORD_RE.findall(sample)
    words = set(tokens)
    if including_quotes:
        # A slice can clip a quotation. When judging the narration, ignore
        # words that occur mostly inside complete quotations.
        total = Counter(_WORD_RE.findall(including_quotes))
        words = {w for w, n in Counter(tokens).items() if 2 * n >= total[w]}
        # Both languages use написано to introduce quoted text.
        words.discard("написано")
    stops = words & _RU_STOPWORDS
    shared = words & _RU_SHARED
    third_person = shared & {"он", "она", "они"}
    particles = words & _RU_PARTICLES
    russian_prepositions = particles & {"в", "из", "от"}
    marked = {w for w in words if re.search("[ыэё]", w) and re.search("[бвгджзклмнпрстфхцчшщ]", w)}
    verbs = {w for w in words if len(w) >= 3 and _RU_VERB_END_RE.search(w)}
    subjects = third_person | (words & {"я", "мы", "ты", "вы"})
    # Bulgarian я follows a host, often той. Russian я can begin a clause or
    # agree with a first-person or singular past verb.
    initial_ya = "я" in words and re.search(r'(?:^|[.!?…,:;«„“"—–])\s*я\b', sample)
    if "я" in words and not (initial_ya or marked or _RU_FIRST_PERSON_RE.search(sample)) and re.search(
        r"\bтой\s+я\b|\bя\s+[а-я]{3,}(?:[ие]|(?<!л)а|(?<!с)я)\b", sample
    ):
        subjects.discard("я")
        stops.discard("я")
    rivals = words & _OTHER_CYRILLIC_WORDS
    # Bulgarian first-person plural past forms help distinguish shared
    # adverbs and pronouns from their Russian uses.
    rivals.update(w for w in words if w.endswith("хме"))
    bulgarian_forms = set(re.findall(r"\bе\s+(написано|казано)\b", sample)) if "е" in words else set()
    # Discount these shared words when Russian spelling or clause evidence
    # supports their Russian uses.
    if not (subjects or marked or (shared and russian_prepositions and stops & verbs)):
        rivals.update(words & _BG_SHARED)
    if not subjects:
        # Bulgarian той is a subject pronoun. In Russian it can modify
        # a noun, as in у той двери стояла сестра.
        if "той" in words and not (marked or verbs):
            bulgarian_forms.add("той")
    # In modern Russian ъ separates a consonant from е, ё, ю or я.
    # Bulgarian also uses it as a vowel before е and ю in these families.
    bulgarian_forms.update(w for w in words if "ъ" in w and re.search(r"ъ(?![еёюя])|^съ(?:юз|един)", w))
    if bulgarian_forms:
        stops -= _RU_BG_SHARED_STOPS
        if not rivals and not _SHORT_QUOTE_RE.search(sample):
            # A known Russian verb can introduce a location with a local qualifier.
            if len(bulgarian_forms) == 2 and third_person and russian_prepositions and verbs & marked & stops:
                return True
            if len(bulgarian_forms) == 1:
                if len(marked & stops) >= 2 or (verbs and stops and marked):
                    return True
                if marked and subjects and particles and verbs - stops:
                    return True
                if "в" in particles and (
                    (third_person and verbs) or (initial_ya and (verbs or re.search(r"\bя\s+[а-я]+[ую]\b", sample)))
                ):
                    return True
                # Other prepositions need an agreeing third-person past verb.
                if particles and any(
                    pronoun in third_person and any(v.endswith(ending) for v in verbs - stops)
                    for pronoun, ending in (("он", "л"), ("она", "ла"), ("они", "ли"))
                ):
                    return True
    elif len(rivals) == 1:
        # Russian also has the note си, the verb било, initials and names.
        # Count these ambiguous words only alongside another Bulgarian cue.
        rivals -= {"е", "се", "си", "че", "било"} | _BG_SHARED
    # Bulgarian spellings carry more weight than shared vocabulary. Require
    # extra Russian vocabulary as well, so a short mixed clause stays off.
    # A lone stopword can be shared too. Require more lexical evidence
    # unless the rival is a shared form used in Russian dialogue.
    if (
        len(rivals) == 1 and stops and "и" in sample
        and (len(stops) >= 2 or stops & marked or rivals <= {"што", "нешто"})
        and not _SHORT_QUOTE_RE.search(sample)
        and any(_RU_SPELLING_RE.search(w) for w in marked)
    ):
        rivals.clear()
    rival_hits = len(rivals) + 2 * len(bulgarian_forms)
    min_stops = 5 if bulgarian_forms else 3
    if rival_hits and (
        len(stops) < min_stops
        or len(stops | shared) <= 2 * rival_hits
        or not (marked or stops - _RU_BG_SHARED_STOPS)
    ):
        return False
    if stops and len(stops | shared | particles) >= 2:
        return True
    if len(shared) >= 2:
        return True
    # Bulgarian also uses the two prepositions между and от together.
    if shared and russian_prepositions and (shared - {"между"} or russian_prepositions - {"от"}):
        return True
    if third_person and (len(particles) >= 2 or particles & {"при", "для", "него"}):
        return True
    if including_quotes and subjects and len(verbs) >= 2:
        return True
    # Bulgarian, Serbian and Macedonian have no ы, э or ё.
    if not marked:
        return False
    # Ask for two Russian signs, at least one of which Mongolian lacks, and
    # let words with Mongolian spelling outvote them.
    mongolian = {w for w in words if _MN_SPELLING_RE.search(w)}
    russian = (stops | shared) - {"он"} | {w for w in words - mongolian if _RU_SPELLING_RE.search(w)}
    signs = (russian | verbs | marked) - mongolian
    # Belarusian shares these short words but writes і instead of и.
    if "и" in sample:
        signs |= particles - {"за"}
    return bool(russian) and len(signs) >= max(2, len(mongolian))


def _has_latin_competitor(sample: str, words: list[str], winner: str, score: float) -> bool:
    if winner in {"en", "de"}:
        hits = sum(word in _NL_STOPWORDS for word in words)
        return hits >= 3 and hits / len(words) >= 0.08 and score < 2.2 * hits
    if winner not in _WINNER_CUES:
        return False

    prose = _WRAPPED_NAME_RE.sub(" ", sample)
    tokens = words if prose == sample else _WORD_RE.findall(prose)
    vocab = set(tokens)
    support = vocab & _WINNER_CUES[winner]
    if winner == "pt":
        # Hausa and Toba can reach the Portuguese score with da and na
        # alone. Look for Portuguese function words beyond those overlaps.
        context_hits = sum(w in _PORTUGUESE_CONTEXT for w in tokens)
        if context_hits < 0.02 * len(words) and not re.search("[ãõç]", prose):
            return True
        foreign = vocab & (_HAUSA | _TOBA)
        foreign.update(w for w in vocab if re.search(r"[ɓɗƙƴỹ]|[a-z]q(?!u)", w))
        if len(foreign) >= 2 and len(foreign) > len(support):
            return True
        inflected = {w for w in vocab if re.search(r"(?:ións?|aban|ían|cementos?|[áéí]ronse)$", w)}
        palatals = {w for w in vocab if "ñ" in w or "ll" in w}
        rivals = (vocab & _GALICIAN) | inflected | {w for w in vocab if w.endswith("án")}
        # A surname ending in -án cannot corroborate another foreign name.
        # The Galician article in é un can corroborate a palatal spelling.
        article_with_copula = bool(palatals and re.search(r"\bé\s+un\b", prose))
        if inflected or article_with_copula:
            rivals.update(palatals)
        if article_with_copula:
            rivals.add("un")
        if rivals:
            rivals.update(vocab & _GL_AMBIGUOUS)
        support.update(w for w in vocab - palatals if re.search(r"[ãõç]|lh|(?:[aei]ram|[ai]am)$", w))
    else:
        shared = _CATALAN_SHARED[winner]
        rivals = vocab & (_CATALAN - shared)
        if winner != "es":
            rivals.update(w for w in vocab if re.search(r"(?:ció|cions|eixen|íssim)$", w))
        elif rivals:
            # Corroborate Catalan vocabulary with spellings outside
            # standard Spanish. A foreign name alone is insufficient.
            rivals.update(w for w in vocab if re.search(r"[àèòç]|(?:ació|cions)$", w))
        support.update(vocab & (_LATIN_STOPWORDS[winner] - shared - rivals))
        if winner == "es":
            # Pare can be a Spanish verb. The noun with an article is
            # useful in combination with another Catalan word.
            rivals.update(re.findall(r"\b(?:el|la)\s+(pare|mare)\b", prose))
    if winner == "es":
        # Close Iberian, Occitan, and Ladino relatives share articles/prepositions with Spanish (#4290, #4320).
        es_only_support = (
            (_LATIN_STOPWORDS["es"] | _WINNER_CUES["es"] | _ES_RELATIVE_EXTRA_SUPPORT)
            - _IBERIAN_OCCITAN_SHARED_ES
        )
        es_support_hits = sum(w in es_only_support for w in tokens)
        elisions = _ES_NON_SPANISH_ELISION_RE.findall(prose)
        grave_words = set(_ES_GRAVE_WORD_RE.findall(prose))

        # Require at least one unambiguous lexical or grave-verb anchor per relative so
        # Spanish homographs, Rioplatense -iá imperatives, and foreign names never veto Spanish.
        ast_rivals = vocab & _ASTURIAN_ES_RIVALS
        an_rivals = vocab & _ARAGONESE_ES_RIVALS
        oc_rivals = vocab & _OCCITAN_ES_RIVALS
        oc_rivals.update(w for w in vocab if _OCCITAN_VERB_END_RE.search(w))
        lad_rivals = vocab & _LADINO_ES_RIVALS

        ast_has_anchor = bool(ast_rivals)
        an_has_anchor = bool(an_rivals)
        oc_has_anchor = bool(oc_rivals)
        if ast_has_anchor:
            ast_rivals.update(vocab & _ASTURIAN_AMBIGUOUS)
            ast_rivals.update(w for w in vocab - _ES_U_ALLOWED if _ASTURIAN_U_NOUN_RE.match(w))
        if an_has_anchor:
            an_rivals.update(vocab & _ARAGONESE_AMBIGUOUS)
            an_rivals.update(w for w in vocab if _ARAGONESE_PARTICIPLE_RE.match(w))
        if oc_has_anchor:
            oc_rivals.update(grave_words)
            oc_rivals.update(w for w in vocab if _OCCITAN_IMPERFECT_IA_RE.search(w))

        for rel_rivals, has_elision in (
            (ast_rivals, bool(elisions) and ast_has_anchor),
            (an_rivals, bool(elisions) and an_has_anchor),
            (oc_rivals, bool(elisions) and oc_has_anchor),
            (lad_rivals, False),
        ):
            rel_hits = sum(w in rel_rivals for w in tokens) + (len(elisions) if has_elision else 0)
            distinct_cues = len(rel_rivals) + (1 if has_elision else 0)
            if distinct_cues >= 2 and rel_hits >= 0.01 * len(words) and rel_hits > es_support_hits:
                return True
    # A Galician article can be a Portuguese noun, and many of the common
    # words overlap. Give distinctive Portuguese words extra weight.
    support_weight = 2 if winner == "pt" else 1
    if len(rivals) < 2 or len(rivals) <= support_weight * len(support):
        return False
    # Clipped names at the edges of a slice can leave a few foreign words.
    hits = sum(w in rivals for w in tokens)
    return hits >= 0.01 * len(words) and hits > sum(w in support for w in tokens)


def detect_book_language(text: str | None) -> str:
    """Detect a supported pack code from a bounded sample of ``text``.

    Returns ``""`` for empty, short, mixed, unsupported-script, or ambiguous inputs
    so callers never silently attach the wrong language pack.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    sample = _sanitize_detection_sample(_get_detection_sample(text))
    if not sample.strip():
        return ""
    counts = {"hangul": 0, "kana": 0, "han": 0, "cyrillic": 0, "latin": 0, "other": 0}
    non_russian_cyrillic = 0
    for ch in sample:
        if not ch.isalpha():
            continue
        bucket = _classify_letter(ch)
        counts[bucket] += 1
        if bucket == "cyrillic":
            letter = ch.lower()
            if letter not in _RUSSIAN_LETTERS:
                non_russian_cyrillic += 1

    total = sum(counts.values())
    if total < MIN_SCRIPT_LETTERS:
        return ""

    # Japanese mixes Hiragana/Katakana with Han (Kanji); guard against mixed ZH+JA
    # by verifying CJK clauses consistently contain kana.
    cjk_total = counts["kana"] + counts["han"]
    if cjk_total:
        kana_ratio = counts["kana"] / cjk_total
        if counts["kana"] >= MIN_KANA_CHARS and kana_ratio >= 0.25 and cjk_total / total >= 0.60:
            cjk_segments = []
            for segment in re.split(r"[。！？，、；：“”「」『』\r\n]+", sample):
                seg_kana = 0
                seg_han = 0
                for ch in segment:
                    if not ch.isalpha():
                        continue
                    bucket = _classify_letter(ch)
                    if bucket == "kana":
                        seg_kana += 1
                    elif bucket == "han":
                        seg_han += 1
                if seg_kana + seg_han >= 12:
                    cjk_segments.append(seg_kana > 0)
            if len(cjk_segments) >= 2 and sum(1 for has_kana in cjk_segments if not has_kana) / len(cjk_segments) >= 0.25:
                return ""
            return "ja"
        if counts["han"] >= MIN_SCRIPT_LETTERS and counts["han"] / total >= 0.60 and kana_ratio < 0.02:
            return "zh"
        if cjk_total / total >= 0.45 and counts["hangul"] == 0:
            return ""

    # Korean Hangul (allow occasional Hanja or minor kana loanwords when Hangul strongly dominates).
    ko_total = counts["hangul"] + counts["han"]
    if (
        counts["hangul"] >= MIN_SCRIPT_LETTERS
        and ko_total / total >= 0.55
        and counts["hangul"] / max(1, ko_total) >= 0.70
        and counts["kana"] / total < 0.02
    ):
        return "ko"

    # Russian Cyrillic: reject mixed scripts and every other Cyrillic language.
    # Bulgarian shares Russia's alphabet, but uses ъ as a vowel and lacks ы/э/ё.
    if counts["cyrillic"] >= MIN_SCRIPT_LETTERS and counts["cyrillic"] / total >= 0.60:
        if non_russian_cyrillic / counts["cyrillic"] > 0.005:
            return ""
        # Strip combining acute stress marks (U+0301) so stressed Russian words stay intact (#4330).
        # Leave other combining marks (such as grave U+0300) intact.
        lowered = re.sub(r"\bт\.\s*[едп]\.", " ", sample.lower().replace("\u0301", ""))
        if _has_russian_evidence(lowered):
            return "ru"
        # A short foreign quotation may outweigh its Russian introduction.
        # The surrounding prose must qualify independently.
        narration = _SHORT_QUOTE_RE.sub(" ", lowered)
        # An inscription after a colon need not have quotation marks.
        if narration == lowered:
            after_colon = r":[^:!?.]{1,160}(?=[!?.]|$)"
            outside_colon = re.sub(after_colon, " ", lowered)
            outside_words = set(_WORD_RE.findall(outside_colon))
            # A colon can also introduce the narrator's explanation.
            if len(outside_words & (_RU_STOPWORDS - _RU_BG_SHARED_STOPS)) >= 3:
                narration = outside_colon
            else:
                narration = re.sub(
                    r"(\bнаписано\b[^:!?.]{0,160})" + after_colon,
                    r"\1 ",
                    lowered,
                )
        return "ru" if narration != lowered and _has_russian_evidence(narration, including_quotes=lowered) else ""

    if counts["latin"] / total < 0.75:
        return ""

    lowered = sample.lower()
    words = _WORD_RE.findall(lowered)
    if len(words) < MIN_LATIN_WORDS:
        return ""

    stop_hits: dict[str, int] = {}
    distinct_stops: dict[str, int] = {}
    scores: dict[str, float] = {}
    for code, stopwords in _LATIN_STOPWORDS.items():
        matched = [word for word in words if word in stopwords]
        hits = len(matched)
        stop_hits[code] = hits
        distinct_stops[code] = len(set(matched))
        score = float(hits)
        if hits >= 2:
            chars, weight = _LATIN_CHAR_CUES.get(code, ("", 0.0))
            if chars:
                char_hits = sum(1 for ch in lowered if ch in chars)
                score += min(3.0, char_hits * weight)
            pattern = _DASH_REPORTING_RE.get(code)
            if pattern and pattern.search(lowered):
                score += 1.0
        scores[code] = score

    # Dialogue-mark tie-breakers kept bounded and gated on stopword evidence.
    if stop_hits["fr"] >= 2 and ("«\u00a0" in sample or "«\u202f" in sample or "\u00a0»" in sample or "\u202f»" in sample):
        scores["fr"] += 1.5
    if stop_hits["de"] >= 2 and "„" in sample and "“" in sample:
        scores["de"] += 1.0
    if stop_hits["pl"] >= 2 and "„" in sample and "”" in sample:
        scores["pl"] += 1.0

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_code, best_score = ranked[0]
    second_code, second_score = ranked[1]
    word_count = len(words)

    passes_standard_threshold = (
        stop_hits[best_code] >= 3
        and distinct_stops[best_code] >= 2
        and stop_hits[best_code] / word_count >= 0.08
        and best_score >= 3.0
        and best_score / word_count >= 0.12
    )
    # Whole books in literary prose, verse, or older spelling can sit below the
    # short-sample density floor while still leading decisively across many
    # distinct stopwords (#4320). Reject parallel bilingual editions where the
    # runner-up also accumulates >= 12 distinct stopwords.
    passes_long_sample_threshold = (
        word_count >= LONG_LATIN_SAMPLE_WORDS
        and distinct_stops[best_code] >= LONG_LATIN_MIN_DISTINCT_STOPS
        and distinct_stops[second_code] < LONG_LATIN_MIN_DISTINCT_STOPS
        and stop_hits[best_code] / word_count >= LONG_LATIN_MIN_STOP_RATIO
        and best_score >= LONG_LATIN_MIN_SCORE_RATIO * second_score
    )
    if not (passes_standard_threshold or passes_long_sample_threshold):
        return ""
    if second_score / word_count >= 0.08 and best_score < 2.2 * second_score:
        return ""
    if _has_latin_competitor(lowered, words, best_code, best_score):
        return ""
    return best_code


def resolve_book_prompt_language(mode: str | None, source_text: str | None = None) -> str:
    """Resolve ``mode`` once at book level to a concrete pack code or ``'off'``."""
    normalized = validate_prompt_language_mode(mode)
    if normalized == "auto":
        return detect_book_language(source_text) or "off"
    return normalized


def resolve_active_language_pack(
    mode: str | None,
    *,
    source_text: str | None = None,
) -> LanguagePromptPack | None:
    """Resolve ``mode`` (``off``, ``auto``, or pack code) to a pack or None."""
    return get_language_pack(resolve_book_prompt_language(mode, source_text))


def uses_american_copy_payload(
    params: Any,
    *,
    quote_analysis: dict[str, Any] | None = None,
    payload_text: str | None = None,
) -> bool:
    """Return True only when ``quotation_style`` rewrote the actual LLM payload text.

    In live Step 1 (``three_pass_generate.py``), ``@_reads_copy`` validates against
    ``marks.copy`` while the user prompt formats ``marks.text`` (original marks).
    Checking ``payload_text == marks.copy and marks.copy != marks.text`` ensures
    Step 1 never describes American marks that are absent from the payload.
    """
    if not getattr(params, "quotation_style", None):
        return False
    marks = as_chunk_analysis(quote_analysis).marks if quote_analysis else None
    if marks is None or marks.copy == marks.text:
        return False
    if payload_text is None:
        return False
    return payload_text == marks.copy


def get_step1_pack_block(pack: LanguagePromptPack, *, american_copy: bool = False) -> str:
    """Render the Step 1 language-convention block without calling ``str.format``."""
    rules = pack.step1_rules_american_copy_en if american_copy else pack.step1_rules_en
    examples = pack.step1_examples_american_copy if american_copy else pack.step1_examples_native
    lines = [
        f"LANGUAGE DIALOGUE CONVENTIONS ({pack.display_name}):",
        *(f"- {rule}" for rule in rules),
        "EXAMPLES (verbatim output; quoted thought and mimicry are SPOKEN):",
    ]
    for index, example in enumerate(examples, 1):
        output_json = json.dumps(example.as_rows(), ensure_ascii=False)
        lines.append(f"Example {index} source: {example.source}")
        lines.append(f"Example {index} output: {output_json}")
    return "\n".join(lines)


def _append_section(system_prompt: str, block: str) -> str:
    return system_prompt.rstrip() + "\n\n" + block


def append_step1_pack(
    system_prompt: str,
    pack: LanguagePromptPack | None,
    *,
    american_copy: bool = False,
) -> str:
    """Append Step 1 rules and verbatim JSON examples after template loading."""
    if pack is None:
        return system_prompt
    return _append_section(system_prompt, get_step1_pack_block(pack, american_copy=american_copy))


def append_step2_pack(system_prompt: str, pack: LanguagePromptPack | None) -> str:
    """Append concise Step 2 attribution notes for ``pack``."""
    if pack is None or not pack.step2_notes_en:
        return system_prompt
    block = "\n".join([
        f"LANGUAGE ATTRIBUTION NOTES ({pack.display_name}):",
        *(f"- {note}" for note in pack.step2_notes_en),
    ])
    return _append_section(system_prompt, block)


def append_review_pack(system_prompt: str, pack: LanguagePromptPack | None) -> str:
    """Append concise review-pass notes for ``pack``."""
    if pack is None or not pack.review_notes_en:
        return system_prompt
    block = "\n".join([
        f"LANGUAGE REVIEW NOTES ({pack.display_name}):",
        *(f"- {note}" for note in pack.review_notes_en),
    ])
    return _append_section(system_prompt, block)


def append_persona_pack(system_prompt: str, pack: LanguagePromptPack | None) -> str:
    """Append concise persona-pass notes for ``pack``."""
    if pack is None or not pack.persona_notes_en:
        return system_prompt
    block = "\n".join([
        f"LANGUAGE PERSONA NOTES ({pack.display_name}):",
        *(f"- {note}" for note in pack.persona_notes_en),
    ])
    return _append_section(system_prompt, block)
