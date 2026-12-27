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

from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
from itertools import pairwise
import json
import re
from typing import Any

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

_WORD_RE = re.compile(r"[^\W\d_]+")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]{0,200})?/?>")
_HTML_ENTITY_RE = re.compile(r"&(?:[A-Za-z]{2,10}|#\d{1,7}|#x[0-9A-Fa-f]{1,6});")
_SNAKE_IDENT_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b")
_CODE_OP_RE = re.compile(r"==|!=|<=|>=|=>|->|::|\+=|-=|\|\||&&")
_WIKI_HEADING_RE = re.compile(r"^\s*={2,}[^=\n]*={2,}\s*$", re.MULTILINE)
_CODE_LINE_RE = re.compile(
    r"^\s*(?:def|class|import|from\s+\w+\s+import|return|elif|function|const|let|var)\b",
    re.MULTILINE,
)
# Any Cyrillic letter outside the 33-letter Russian alphabet belongs to another language
# (Ukrainian, Belarusian, Serbian, Macedonian, Mongolian, Kazakh, Kyrgyz, etc.).
_RUSSIAN_LETTERS = frozenset("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
_RU_EXCLUSIVE_LETTERS = frozenset("ыэёЫЭЁ")
_RU_STOPWORDS = frozenset({
    "что", "это", "как", "его", "она", "они", "было", "был", "была", "были",
    "для", "или", "при", "уже", "если", "сказал", "сказала", "подумал",
    "подумала", "ответил", "ответила", "только", "чтобы", "потом", "здесь",
    "там", "очень", "пока", "сейчас", "себя", "меня", "тебя", "него", "нее",
    "неё", "ее", "её", "них", "этого", "этом", "тоже", "надо", "нет", "даже", "когда",
    "через", "после", "перед", "между", "можно", "нужно", "сказать",
    "мы", "вы", "ты", "он", "оно", "ей", "ему", "кто", "этот", "эта", "эти", "этой", "бы",
    "ещё", "еще", "всё", "все", "вот", "тогда", "теперь", "опять", "совсем", "не",
    "вышел", "вышла", "вышли", "словно", "будто", "хотя", "есть", "может",
})
# Short passages can use only Russian letters and still share every stopword with a neighbour.
_SHARED_CYRILLIC_STOPS = {
    "uk": frozenset({"для", "там", "перед", "при", "через", "все", "не", "уже"}),
    "be": frozenset({"мы", "вы", "ты", "была", "было", "там", "для", "не"}),
    "sr": frozenset({"он", "она", "оно", "они", "или", "при", "него", "после", "не"}),
    "bg": frozenset({"как", "или", "при", "там", "него", "после", "между", "не", "все"}),
}
_RU_PREPOSITIONS = frozenset("в во на с у к за по под из от о об до при после".split())
_RU_CONTEXT = _RU_PREPOSITIONS | {"и", "а", "но"}
# Count different words, never repeated letters or runs of vowels.
_RU_MARKED_WORD_RE = re.compile(r"^(?=.*[бвгджзклмнпрстфхцчшщ]).*(?:[ыэё]|ъ[еюя])")
# Keep -ел with the weak past forms. It also ends nouns such as учител.
_RU_INFLECTION_RE = re.compile(
    r"[а-яё]{2,}(?:ый|ые|ыми|ых|ую|[гкхжчшщ]ий|ая|яя|ое|шл[аи]|ть|[еи]шь|[ая]сь|лся|лась|лись|тся)"
)
_SHARED_CYRILLIC_ENDINGS = {"bg": ("ая",), "uk": ("ий", "ть")}
_RU_PAST_RE = re.compile(r"(?:[а-яё]+[аеёияук]л[аои]?|[а-яё]*ш(?:[её]л|л[аои])|ел[аои]?)")
# These stems distinguish ordinary Russian narration from Serbian.
_RU_DISTINCT_PAST_RE = re.compile(
    r"(?:(?:жда|мы|молча|звуча|прибежа|прилете|позвони|танцева|отдыха|сиде|(?:по|при|у|от|пере)?еха|"
    r"(?:про|за)?шеп(?:ну|та)|(?:про|вы)молви)л[аои]?"
    r"|(?:при|во|у|ото|подо|пере)ш(?:[её]л|л[аои])|[а-яё]+л(?:ся|[аои]сь))"
)
_RU_CLAUSE_RE = re.compile(r"[.!?…;:\n—]|,(?! (?:а|но) )")
_RU_PAST_ENDINGS = {"он": "л", "она": "ла", "оно": "ло", "они": "ли"}
_RU_CLAUSE_WORDS = frozenset("в во вместе возле вчера долго подолгу утром вечером".split())
_RU_PAST_CONTEXT = frozenset("домой одна газету письмо фильм ужин посуду уроки песню крепко роман обед".split())
_RU_INDECLINABLE_U_NOUNS = frozenset("гуру какаду кенгуру рагу рандеву табу фрау чжу шоу".split())
_RU_INDECLINABLE_NOUNS = _RU_INDECLINABLE_U_NOUNS | frozenset(
    "кофе кафе шоссе ателье карате дефиле метро такси депо кино радио какао табло меню интервью".split()
)
_RU_PRESENT_SINGULAR_RE = re.compile(r"(?:[а-яё]{2,}[еёи]т|ест)")
# Russian writes third-person plural -ат only after a sibilant.
_RU_PRESENT_PLURAL_RE = re.compile(r"[а-яё]+(?:[а-яё][уюя]|[жчшщ]а)т")
_RU_SHORT_ADJECTIVE_RE = re.compile(r"(?:[а-яё]{2,}(?:(?:ен|ив|ов)[ао]?|ан[ао])|(?:слаб|худ|бледн|бодр)[ао])")
_RU_PRESENT_STEM_RE = re.compile(r"(?:колет|мелет|полет|стелет|говорит|шепчет|[а-яё]{2}[жчшщ]ит)$")
# Serbian shares adverbs in -ого and nouns in -ал with Russian.
_NON_SERBIAN_RE = re.compile(
    r"^(?=.*[бвгджзклмнпрстфхцчшщ]).*(?:[йщъыьэяё]|ю(?!т$)|[аеиоу]ют$|ает$|стн[ао]$|[ср]очл[аои]?$)"
)
_RU_PREPOSITIONAL_RE = re.compile(r"[а-яё]{2,}(?:ке|ге|ах|ях|ии)")
# Belarusian normally writes unstressed о as а. The instrumental ending -ом is shared.
_NON_BELARUSIAN_RE = re.compile(r"[ищъ]|ть$|ый$|ёшь$|о[бвгджзклмнпрстфхцчшщ]+о")
_RU_WITH_INSTRUMENTAL_RE = re.compile(r"\bс\s+[а-яё]+(?:ом|ем|ой|ей)\b")
# Serbian clitics can follow the whole first phrase, including a coordinated subject.
_RU_NAME_PREPOSITIONS = _RU_PREPOSITIONS | {"около", "возле", "вместо", "кроме", "для", "без", "перед", "над", "между"}
_SERBIAN_CLITIC_RE = re.compile(
    r"(?:^|[.!?…,;:\n—])\s*после (?:су|се|си)\b"
    r"|\b(?:он[аои]?|да|ли|што|овде|сада|тада|онда|увек|(?:после|на|у|и) \w+) (?:су|се|си)\b"
    r"|\bсу (?:он[аои]?|се)\b"
    rf"|\b(?!(?:{'|'.join(sorted(_RU_NAME_PREPOSITIONS))}) )\w+ (?:су|се) (?:\w+ )*\w+л[аиео]\b"
)
# Serbian у takes a destination in the accusative. Russian у takes the genitive.
_SERBIAN_DESTINATION_RE = re.compile(r"\bу\s+(?:школу|ресторан|цркву|реку|собу|пошту|воду|двориште|град)\b")
_SERBIAN_CASE_RE = re.compile(
    r"\b(?:после (?:болести|подне|ручка|рада|паузе|наставе|вечере)|до ручка|тешке болести|"
    r"у (?:банци|школи|торби|башти|руци|граду|дому|хору|селу|стану|дворишту|парку|хотелу|[а-яё]+[ое]м [а-яё]+[уи]))\b"
)
_SERBIAN_AFTER_E_RE = re.compile(r"\bпосле [а-яё]{3,}е\b")
_SERBIAN_VERB_RE = re.compile(r"\b(?:(?:раз|по|пре|о)?гледа(?:л[аио]?)?|отиш(?:ао|л[аеио]))\b")
_SERBIAN_WORDS = frozenset(
    "је смо сте нисам ниси није нисмо нисте нису бих би бисмо бисте ћу ћеш ће ћемо ћете "
    "данас поред испред наглас времену путу користи троши чува врати има песме нешто "
    "сваки свако сваког сваку сваке свака сваким поново вечерас".split()
)
_OTHER_CYRILLIC_RE = re.compile(r"дзе|цё|^пры[йш]|^праца|[ую]ва(?:в|л[аи]?)$|[ае]цца$|ць$")
_OTHER_CYRILLIC_WORDS = frozenset("вона вони було була вже але гэта яна пад каже седи шта таа тоа дека сястра каля".split())
_BG_STOPWORDS = frozenset({
    "че", "съм", "бе", "беше", "бях", "бяхме", "бяхте", "бяха", "кой", "някой", "този",
    "трябва", "това", "като", "през", "дали", "към",
    "след", "преди", "каза", "отговори", "попита", "замисли", "той", "тя",
    "със", "ако", "още", "само", "тук", "всички", "няма", "може",
    "са", "ще", "докато", "защото", "когато", "нейната", "неговата", "какво", "както", "тези", "вече",
})
# Bulgarian marks the second person with -ш, Russian with -шь. Short nouns and pronouns also end in ш.
_BG_SECOND_PERSON_RE = re.compile(r"[а-я]{2,}[аеия]ш")
# Bulgarian attaches the article to the noun or adjective. Some Russian
# noun stems, participles and plural imperatives have the same endings.
_BG_ARTICLE_RE = re.compile(
    r"\b(?!(?:ребята|комната|плата|палата|лопата|болото|золото|лето|занято|принято|"
    r"скажите|говорите|любите|идите|смотрите|слушайте|пишите|хотите|видите)\b)"
    r"(?:[а-яё]{2,}(?:ът|овете|ите|[ая]та|[ое]то|остта|щта)|песента|в\s+края\s+на)\b"
)
_RU_SOUND_RE = re.compile(r"\bзвуч(?:ат|ал[аои]?)\b")
_RU_VERB_HOMOGRAPHS = frozenset(
    "билет кредит омлет пастет кабинет портрет кларинет интернет университет пакет бюджет "
    "депозит апетит журнал канал сигнал квартал вокзал зал финал материал капитал "
    "предмет букет макет сюжет пистолет туалет визит лимит секрет совет привет балет браслет скелет "
    "аппетит алфавит бандит гранит магнит транзит дефицит институт маршрут минут приют салют уют тут атрибут "
    "ответ отчет отчёт буфет жилет корсет метеорит факультет авторитет полет полёт".split()
)
_RU_INSTRUMENTAL = (
    r"(?:за|над|под|перед)\s+(?:[а-яё]+(?:ым|им|ой|ей)\s+)?"
    r"(?!(?:наем|твой|свой|някой|музей|лицей|трофей|юбилей|ручей|"
    r"хоккей|лакей|злодей|дисплей|тролей|герой|жокей|плейбой)\b)[а-яё]{2,}(?:ом|ем|ой|ей)"
)
_RU_CASE_PHRASE_RE = re.compile(rf"\b(?:{_RU_INSTRUMENTAL}|по\s+[а-яё]+[ую]|на\s+[а-яё]+(?:ле|ке))\b")
# Project Gutenberg wraps every book, whatever its language, in English notices.
_BOILERPLATE_START_RE = re.compile(r"\*\*\* ?START OF[^\n]*\n")
_BOILERPLATE_END_RE = re.compile(r"\*\*\* ?END OF")
_BOILERPLATE_WINDOW_CHARS = 40000
_DASH_REPORTING_RE = {
    "es": re.compile(r"—\s*(?:dijo|pregunt[oó]|respondi[oó]|susurr[oó]|exclam[oó]|añadi[oó]|pens[oó]|murmur[oó])\b"),
    "pt": re.compile(r"[—–]\s*(?:disse|perguntou|respondeu|sussurrou|exclamou|pensou|murmurou|falou)\b"),
    "pl": re.compile(r"[—–]\s*(?:powiedzia[łl]a?|zapyta[łl]a?|odpowiedzia[łl]a?|szepn[eę][łl]a?|pomy[sś]la[łl]a?)\b"),
    "fr": re.compile(r"[—–]\s*(?:dit|r[eé]pondit|demanda|murmura|cria|pensa|ajouta)\b"),
    "it": re.compile(r"[—–]\s*(?:disse|chiese|rispose|sussurr[oò]|pens[oò]|mormor[oò]|aggiunse)\b"),
    "de": re.compile(r"[„“”]\s*,\s*(?:sagte|fragte|antwortete|fl[uü]sterte|dachte|murmelte|rief)\b"),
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

# These languages can rule out a pack but never select one.
_UNSUPPORTED_LATIN_STOPWORDS = {
    "ca": frozenset({
        "amb", "els", "dels", "és", "però", "això", "aquest", "aquesta",
        "perquè", "més", "hem", "abans", "encara", "només", "també",
        "molt", "seva", "sense", "pel", "vora", "i", "eren", "havia", "pa", "forn", "nen", "jardí",
        "així", "quan", "digué", "vaig", "són", "hi", "fins", "pels",
        "pare", "mare", "deixar", "arribar", "ben", "cop", "jo", "com", "cap", "mos",
        "del", "als", "seu", "té", "per", "què", "les", "van", "va", "tot", "tota", "mai",
    }),
    "gl": frozenset(
        "un unhas dun dunha nunha cun cunha coa coas cos con en máis xa tamén aínda quen nun moi moito tiña súa súas "
        "co había dixo preguntou fixo pero sen iso peirao peiraos ningunha moitas moitos teñen teño dende nin mentres "
        "despois polo pola polos polas xunto xente muller mulleres nenos nenas rapaces señor señora ten á ás ó ós "
        "tódolos tódalas persoa persoas pobo ata xeral xerais praza prazas homes nais saen volven".split()
    ),
    # Da and na alone can account for nearly every Portuguese hit.
    "ha": frozenset(
        "ya ta ba ko kuma yana shi cikin wanda wannan kasuwa gida gidan kayan zuwa dawo abinci littafi yamma su ne "
        "za ke ga yi yin duk duka suna kowa kowane mutum yake daga sai sayi shiga tafi suka wasa yara".split()
    ),
    "tob": frozenset("ca huo qataq otaq mayi nache so ñi".split()),
    "nl": frozenset({
        "het", "van", "een", "dat", "niet", "met", "voor", "hij", "maar",
        "aan", "uit", "door", "over", "naar", "bij", "zijn", "werd", "nog",
        "haar", "zei",
    }),
}

# Only compare these pairs. Shared words such as Catalan and French "les" cannot break ties.
_SHARED_LATIN_STOPS = {
    ("ca", "es"): frozenset("el un una del al en es sobre ella va van les té pare".split()),
    ("ca", "fr"): frozenset("les des que qui elles pas dit demanda est fins cap mare va mai".split()),
    ("ca", "it"): frozenset("una per era lo i però mare pare ben del va mai".split()),
    ("gl", "pt"): frozenset(
        "os as do da dos das no na ao foi está ela eles elas seu pensou respondeu isto fixo "
        "moitas polo polos pola polas á ás".split()
    ),
    ("ha", "pt"): frozenset({"da", "na", "sai"}),
    ("tob", "pt"): frozenset({"da", "na", "no", "do"}),
    ("nl", "de"): frozenset(),
    ("nl", "en"): frozenset(),
}
_UNSUPPORTED_WORD_PATTERNS = {
    "ca": re.compile(r"(?:ny(?:a|es|s|i[ns]?)?|ció|cions|(?:[ie]|er)tats?|aven|eixen|íssim)$"),
    "gl": re.compile(r"^(?:estaba|cando|non|ninguén|unha|súas?)$|ñec|[br]x[aeiou]|"
                     r"(?:ións?|aban|ían|[aei]ron|i?ñ[aoá]s?|án|cementos?)$"),
    "ha": re.compile(r"[ɓɗƙƴ]|ts[aeiou]|[kg][wy]|kk|yy|(?:nci|kin|nin|rsu)$"),
    "tob": re.compile(r"q(?!u)|ỹ"),
}
# These cues only resolve close comparisons after the initial score checks.
_FR_SPELLING_RE = re.compile(r"[œêù]|(?:ait|aient|oit|eux|eaux|ent)$")
# The first-person future ending -é is shared with Catalan.
_ES_SPELLING_RE = re.compile(r"ñ|(?:ción|ciones|ieron|aba|aban|ía)$")
_PT_SPELLING_RE = re.compile(r"[ãõç]|^(?!alh).*lh|nh|(?:[aei]ram|[ai]am)$")
_HAUSA_SH_RE = re.compile(r"sh[aeiu]")
_NAME_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "«": "»", "‹": "›"}
# A source line may wrap once. A blank line can be a join between sample slices.
_INLINE_GAP = r"[^\S\n]*(?:\n[^\S\n]*)?"
_NAME_OPEN_RE = re.compile(r"""\s*(?:([(\[])\s*(?:([«‹“‘"'])\s*)?|([«‹“‘"'])\s*)""")
_NAME_END_RE = re.compile(
    rf"""((?:(?:-|(?=\s){_INLINE_GAP})\w+){{0,5}}){_INLINE_GAP}(?:([»›”’"']){_INLINE_GAP})?([)\]])?"""
)
_COMPLETE_CYRILLIC_QUOTE_RE = re.compile(
    r"""«[^«»]*»|‹[^‹›]*›|„[^„“”]*[“”]|“[^“”]*”|‘[^‘’]*’|"[^"]*"|'[^']*'"""
)
_CYRILLIC_QUOTE_EDGE_RE = re.compile(r"""^[^«»‹›„“”‘’"']*[»›“”’"']|[«‹„“‘"'][^«»‹›„“”‘’"']*$""")
_RU_SPEECH_VERB = (
    r"(?:(?:про|за)?шепну|(?:про|по|за)?шепта|крикну|спроси|ответи|(?:про|вы)?молви|"
    r"воскликну|(?:про|за)?бормота|проговори|произн[её]с|закрича|замети|добави|написа|сказа|"
    r"буркну|процеди|вскрикну|хихикну|проворча)л[аои]?|произн[её]с"
)
_RU_PASSIVE_REPORT = r"(?:написано|сказано|записано|указано|отмечено)"
_RU_REPORT_WORD = r"(?!(?:на|в|во|под|за|по)\b)[а-яё]+"
_RU_REPORT_RE = re.compile(
    rf"\b(?:{_RU_PASSIVE_REPORT}(?:\s+слово)?"
    rf"|(?:{_RU_SPEECH_VERB})(?:\s+(?:и\s+)?{_RU_REPORT_WORD}){{0,3}})(?:\s*[:,—–])?\s*$"
)
_RU_REPORT_AFTER_RE = re.compile(
    rf"\s*,?\s*[—–]\s*(?:{_RU_REPORT_WORD}\s+){{0,3}}(?:{_RU_SPEECH_VERB}|{_RU_PASSIVE_REPORT})\b"
)
# A dictionary form can follow говорят directly or inside a quotation.
_RU_MENTION_RE = re.compile(r"[а-яё]{3,}[бвгджзклмнпрстфхцчшщь]")
# A colon may introduce a new paragraph. Join it before inserting artificial slice boundaries.
_REPORT_BREAK_RE = re.compile(r"""(?<=:)[^\S\n]*\n\s*(?=[«‹„“‘"'])""")
_RU_SHORT_SOUND_QUESTION_RE = re.compile(
    r"\bкак\s+там\s+(?:слово\s+звуч(?:ало|ат)|звуч(?:ало|ат)\s+слово)\s*\?"
)
_RU_SOFT_SIGN_WORDS = frozenset("горько больно жаль даль дверь дочь ель ночь печь пыль речь тень".split())
_PT_ADJECTIVE = rf"\b(?:(?:muito|pouco|bem|bastante|tão|mais|menos){_INLINE_GAP}\b)?\w+[ae]"
_PT_ADJECTIVE_LIST = rf"{_PT_ADJECTIVE}(?:,{_INLINE_GAP}{_PT_ADJECTIVE})*"
_PT_MODIFIER = rf"{_PT_ADJECTIVE_LIST}(?:{_INLINE_GAP}\be{_INLINE_GAP}{_PT_ADJECTIVE})?"
_PT_NAIL_RE = re.compile(
    rf"\b(?:(?:uma|minha|sua|tua|essa)(?:{_INLINE_GAP}{_PT_MODIFIER})?"
    rf"|(?P<modified_demo>(?:esta|aquela){_INLINE_GAP}{_PT_MODIFIER})"
    rf"|(?:(?P<motion>foi|vai|ir|chegou|volveu){_INLINE_GAP}\b)?(?P<article>a)|da|na|esta|aquela|com|sem|pela|"
    rf"desta|dessa|daquela|nesta|nessa|naquela|nenhuma|outra|cada){_INLINE_GAP}\bunha\b"
)
_PT_NAIL_END = r"(?:[^\w\s]|\n\n|$|\b(?:na|no|da|do|de|ao|com|e)\b)"
_PT_NAIL_END_RE = re.compile(rf"{_INLINE_GAP}{_PT_NAIL_END}")
_PT_NAIL_ANATOMY_RE = re.compile(
    rf"{_INLINE_GAP}(?:{_PT_MODIFIER}{_INLINE_GAP})?"
    rf"(?:do{_INLINE_GAP}(?:dedo|dedão|dedinho|polegar|indicador|mindinho|pé)|da{_INLINE_GAP}mão)\b"
)
# A noun between unha and que can be the destination in Galician.
_PT_NAIL_CONTINUATION_RE = re.compile(
    rf"{_INLINE_GAP}(?:\b(?:que|em)\b|{_PT_NAIL_END}|"
    rf"{_PT_MODIFIER}{_INLINE_GAP}(?:[^\w\s]|\b(?:com|e)\b|\n\n|$))"
)
_PT_NAME_RE = re.compile(
    r"\b(?i:a|o|de|com|sem|para|por|doutora?|dra?\.?)\s+(?:Non|NON|Muller|MULLER)\b"
    r"|\b(?i:que)\s+(?:Non|NON|Muller|MULLER)(?=\s+(?i:\w+(?:ou|eu|iu|ava|aram|eram|iram))\b)"
)
_PT_NAIL_AT_SLICE_EDGE_RE = re.compile(
    rf"(?:\A|\n\n){_INLINE_GAP}(?:,{_INLINE_GAP})?(?:(?:e{_INLINE_GAP}\b)?{_PT_MODIFIER}{_INLINE_GAP})?"
    rf"\bunha(?=(?:{_INLINE_GAP}{_PT_MODIFIER})?{_INLINE_GAP}\b(?:na|no|da|do|ao|e)\b)"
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
    left, right = text[offset - 1], text[offset]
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
        return _REPORT_BREAK_RE.sub("\n", text[start:end])
    step = (end - start) // 4
    slices = []
    for middle in (start + step, start + 2 * step, start + 3 * step):
        # Trim inward so a cut through "sushi" cannot create the Hausa word "shi".
        left, right = middle - DETECT_SLICE_CHARS // 2, middle + DETECT_SLICE_CHARS // 2
        while left < right and _splits_detection_word(text, left):
            left += 1
        while left < right and _splits_detection_word(text, right):
            right -= 1
        slices.append(_REPORT_BREAK_RE.sub("\n", text[left:right]))
    return "\n\n".join(slices)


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


def _get_wrapped_name_end(sample: str, opening: re.Match[str], start: int, end: int) -> re.Match[str] | None:
    closing = _NAME_END_RE.match(sample, end)
    if not closing or _NAME_QUOTES.get(opening[2] or opening[3] or "") != closing[2]:
        return None
    if {"(": ")", "[": "]"}.get(opening[1]) != closing[3] or "\n\n" in sample[start:closing.end()]:
        return None
    return closing


def _get_adjacent_word_pairs(sample: str, *, name_prefix: str = "") -> Iterable[tuple[str, str]]:
    """A phrase cannot straddle punctuation or two separate sample slices."""
    sample = sample.lower().replace("\r\n", "\n").replace("\r", "\n")
    for first, second in pairwise(_WORD_RE.finditer(sample)):
        gap = sample[first.end():second.start()]
        prefix = first.group() == name_prefix
        if gap.count("\n") > (1 if prefix else 0):
            continue
        if gap.isspace():
            yield first.group(), second.group()
        elif prefix and (opening := _NAME_OPEN_RE.fullmatch(gap)):
            closing = _get_wrapped_name_end(sample, opening, first.end(), second.end())
            if closing is None:
                continue
            yield name_prefix, second.group()
            for name in _WORD_RE.findall(closing[1]):
                yield name_prefix, name


def _get_prose_outside_wrapped_names(sample: str, prefix: str) -> str:
    """Keep rival evidence that appears outside a balanced surname."""
    parts = []
    names = set()
    end = 0
    for first, second in pairwise(_WORD_RE.finditer(sample)):
        if first.start() < end or first.group() != prefix:
            continue
        gap = sample[first.end():second.start()]
        if gap.count("\n") > 1 or not (opening := _NAME_OPEN_RE.fullmatch(gap)):
            continue
        closing = _get_wrapped_name_end(sample, opening, first.end(), second.end())
        if closing is None:
            continue
        parts.append(sample[end:first.end()])
        end = closing.end()
        names.add(sample[first.end():end].strip())
    parts.append(sample[end:])
    # A delimiter prevents the words on opposite sides from forming a phrase.
    prose = " | ".join(parts)
    if not names or "\n\n" not in prose:
        return prose

    # A sample boundary can clip a name also found intact in another slice.
    limit = max(map(len, names))
    prefix_re = re.compile(rf"\b{prefix}\b")
    slices = prose.split("\n\n")
    for index, part in enumerate(slices):
        part = part.strip()
        first = _WORD_RE.search(part, 0, limit)
        if first and (close := _NAME_END_RE.match(part, first.end())) and (close[2] or close[3]):
            if any(name.endswith(part[:close.end()].rstrip()) for name in names):
                part = part[close.end():]
        end_start = max(0, len(part) - limit - len(prefix) - 1)
        for before in prefix_re.finditer(part, end_start):
            fragment = part[before.end():].strip()
            if fragment and any(name.startswith(fragment) for name in names):
                part = part[:before.end()]
                break
        slices[index] = part
    return "\n\n".join(slices)


def _get_unquoted_cyrillic(sample: str) -> str:
    """Remove paired quotes and clipped quote edges within each sample slice."""
    return "\n\n".join(
        _CYRILLIC_QUOTE_EDGE_RE.sub(" ", _COMPLETE_CYRILLIC_QUOTE_RE.sub(" ", part))
        for part in sample.split("\n\n")
    )


def _is_serbian_noun_after_u(noun: str) -> bool:
    return len(noun) > 3 and noun.endswith("у") and noun not in _RU_INDECLINABLE_U_NOUNS


def _has_serbian_destination(sample: str) -> bool:
    # Пришла and ушла occur in both languages. Check the complete phrase
    # before a clipped copy of the verb can count as independent evidence.
    return bool(_SERBIAN_DESTINATION_RE.search(sample)) or any(
        _is_serbian_noun_after_u(noun)
        or (len(noun) > 3 and noun.endswith(("о", "е")) and noun not in _RU_INDECLINABLE_NOUNS)
        for noun in re.findall(r"\b(?:при|у)шл[аои](?: [а-яё]+){0,3} у ([а-яё]+)\b", sample)
    )


def _has_distinct_russian_past(sample: str) -> bool:
    """Require an agreeing subject in the same clause before overriding an apparent Serbian name."""
    for clause in _RU_CLAUSE_RE.split(sample):
        words = _WORD_RE.findall(clause)
        # A name after после can look like the Serbian genitive of рад (work).
        name_context = any(p == "после" and w.endswith(("а", "я")) for p, w in pairwise(words)) and (
            any(w.startswith("книг") or w in _RU_PAST_CONTEXT for w in words)
            or any(p in {"в", "на"} and w.endswith(("е", "у")) for p, w in pairwise(words))
            or re.search(r"\b(?:просто (?:спа|плака)л[аои]?|(?:дома|тихо) после)\b", clause)
        )
        ending = None
        for i, word in enumerate(words):
            if word in _RU_PAST_ENDINGS:
                ending = _RU_PAST_ENDINGS[word]
                continue
            # An inverted subject immediately follows its verb. A new subject replaces the earlier one.
            agreement = ending or (_RU_PAST_ENDINGS.get(words[i + 1]) if i + 1 < len(words) else None)
            if not agreement or not word.removesuffix("сь").removesuffix("ся").endswith(agreement):
                continue
            if _RU_DISTINCT_PAST_RE.fullmatch(word) or (name_context and _RU_PAST_RE.fullmatch(word)):
                return True
    return False


def _has_russian_predicate(sample: str) -> bool:
    """Check agreement where Serbian and Russian share the subject."""
    predicates = set()
    for clause in _RU_CLAUSE_RE.split(sample):
        words = _WORD_RE.findall(clause)
        # Shared negation and на + -у (Serbian locative) cannot turn an object into a verb.
        context = any(w in _RU_CLAUSE_WORDS or w.startswith("книг") for w in words) or any(
            (p in {"у", "до", "после", "около"} and len(w) >= 4 and w.endswith(("а", "я", "ри", "чи", "его")))
            or (p == "после" and w.endswith(("ки", "ги", "ии")))
            or (p == "с" and w.endswith(("ом", "ем", "им")))
            or (p in {"о", "об", "при", "на"} and w.endswith("е"))
            or (p == "при" and (w == "том" or w.endswith(("ех", "их", "ых")) or _RU_PREPOSITIONAL_RE.fullmatch(w)))
            or (p.endswith("ого") and not p.endswith(("много", "строго")) and w.endswith(("а", "я")))
            for p, w in pairwise(words)
        )
        # Serbian location uses у plus a locative. An apparent borrowed name
        # cannot make shared past forms Russian without independent case evidence.
        if not context and any(
            (p == "у" and _is_serbian_noun_after_u(w))
            or (p == "после" and w.endswith("е") and w not in _RU_INDECLINABLE_NOUNS)
            for p, w in pairwise(words)
        ):
            continue
        # После + -е can be a Serbian genitive. A shared neuter past needs another cue.
        unchanged = {w for p, w in pairwise(words) if p == "после" and w in _RU_INDECLINABLE_NOUNS}
        if unchanged and not _RU_PAST_CONTEXT.isdisjoint(words):
            context = True
        # With a verb of motion, на can introduce alternative destinations.
        alternatives = "или" in words and re.search(r"\b\w*ехал[аои]?\b", clause)
        past_context = any(
            (p in {"у", "о"} and (w.endswith("у") or (len(w) <= 3 and w[-1] in "бвгджзклмнпрстфхцчшщ")))
            or (p == "о" and w in _RU_INDECLINABLE_NOUNS)
            or (p == "на" and w.endswith("у") and alternatives)
            for p, w in pairwise(words)
        )
        ending = None
        past = predicate_open = False
        for i, word in enumerate(words):
            if word in _RU_PAST_ENDINGS:
                joint = i >= 2 and words[i - 1] == "и" and words[i - 2] in _RU_PAST_ENDINGS
                ending = "ли" if joint else _RU_PAST_ENDINGS[word]
                past, predicate_open = False, True
            elif ending and _RU_PAST_RE.fullmatch(word):
                if word.endswith(ending) and words[i + 1:i + 2] != ["не"]:
                    if (context or past_context or any(ending != "ло" or not w.endswith("е") for w in unchanged)
                            or past or word.startswith(("говорил", "ходил", "знал"))):
                        return True
                    past = True
                else:
                    ending = None
            elif ending and predicate_open:
                if word in _RU_PREPOSITIONS or word in {"не", "и", "дома", "сам"}:
                    continue
                present = (_RU_PRESENT_PLURAL_RE if ending == "ли" else _RU_PRESENT_SINGULAR_RE).fullmatch(word)
                if words[i - 1] in _RU_PREPOSITIONS and not (words[i - 1] == "после" and present):
                    continue
                # A fronted object can precede a negated predicate in either language.
                if present and "не" in words[i + 1:i + 3]:
                    continue
                if present and (context or unchanged or _RU_PRESENT_STEM_RE.search(word)):
                    return True
                if ending == "ла" and word == "полна" and words[i + 1:i + 2] == ["сил"]:
                    return True
                coordinated = words[i + 1:i + 2] == ["и"]
                adjective_ending = ("н", "в") if ending == "л" else ending[-1]
                if present and words[i - 1] == "и" and (i + 1 == len(words) or words[i + 1] not in _RU_PREPOSITIONS):
                    continue
                if present or (word.endswith(adjective_ending) and _RU_SHORT_ADJECTIVE_RE.fullmatch(word)):
                    predicates.add(word)
                    predicate_open = coordinated
                else:
                    predicate_open = word.endswith("о") or (word.endswith("на") and coordinated)
    return len(predicates) >= 2


def _has_russian_plural_question(frame: str, words: set[str]) -> bool:
    """Check the unquoted question for a Russian plural verb or its complement."""
    shared_plural = False
    for word in words - _RU_VERB_HOMOGRAPHS:
        if not _RU_PRESENT_PLURAL_RE.fullmatch(word):
            continue
        if word.endswith(("ут", "ют")) or word == "произносят":
            return True
        if word in {"держат", "слышат"} and words & {"слово", "громко"}:
            return True
        shared_plural = True
    # Bulgarian also has -ят, including говорят. Neither дома nor книги
    # alone disambiguates the verb.
    return shared_plural and bool(
        words & {"ребята", "дети", "люди", "рабочие", "повара"}
        or re.search(r"\b(?:в\s+(?:зале|городе|цеху)|на\s+(?:почте|столе|полке)|строят\s+дома|"
                     r"говорят\s+по\s+интернету|[а-яё]+ят\s+(?:суп|правду|письма))\b", frame)
    )


def _has_russian_quote_context(source: str, prose: str) -> bool:
    """Use dialogue only with a reporting clause or a question about the quoted words."""
    for part, frame in zip(source.split("\n\n"), prose.split("\n\n"), strict=True):
        words = set(_WORD_RE.findall(frame))
        if words & {"е", "се", "је"}:
            continue
        question = "как" in words and not _BG_ARTICLE_RE.search(frame)
        plural = question and _has_russian_plural_question(frame, words)
        speech = question and "там" in words and "говорят" in words
        # Do not treat the quoted word as evidence for the language of a longer frame.
        sound = _RU_SHORT_SOUND_QUESTION_RE.search(frame)
        end = 0
        for match in _COMPLETE_CYRILLIC_QUOTE_RE.finditer(part):
            report = _RU_REPORT_RE.search(part, end, match.start()) or _RU_REPORT_AFTER_RE.match(part, match.end())
            end = match.end()
            if not (report or plural or sound or speech):
                continue
            quoted = set(_WORD_RE.findall(match.group()))
            if report and (
                quoted & (_RU_STOPWORDS - _SHARED_CYRILLIC_STOPS["bg"])
                or "слово" in words or quoted & {"сюда", "зачем"}
                or any(_RU_MARKED_WORD_RE.search(w) or w.endswith(("ой", "сь")) for w in quoted)
                or any(re.fullmatch(r"[а-яё]{2,}(?:[ую]т|[ая]ет|тся)", w) for w in quoted)
                or re.match(r"\W+я(?:[ \t]+\w+){0,4}[ \t]+не [а-яё]{2,}[ую]\b", match.group())
            ):
                return True
            if quoted and (plural or (sound and any("ь" in w for w in quoted))):
                return True
            if speech and (
                (len(quoted) > 1 and "?" in match.group()) or _RU_MENTION_RE.fullmatch(match.group()[1:-1].strip())
            ):
                return True
    return False


def _has_russian_case_predicate(sample: str, vocabulary: set[str]) -> bool:
    """A case phrase needs a verb, not a noun with the same ending."""
    case = _RU_CASE_PHRASE_RE.search(sample)
    if not case:
        return False
    # Bulgarian also uses по with indeclinable loan words. A bare masculine past is shared.
    noun = case.group().split()[1]
    shared = noun in {"интернету", "нету", "меню", "интервю"}
    # An object of a Bulgarian verb is not a Russian third-person predicate.
    if shared and re.search(r"\b(?:купи|купя|намери|избери|плати) (?:\w+ ){1,3}по\b", sample):
        return False
    for word in vocabulary - _RU_VERB_HOMOGRAPHS:
        if _RU_PRESENT_SINGULAR_RE.fullmatch(word) or (
            word.endswith("ят") and _RU_PRESENT_PLURAL_RE.fullmatch(word)
            and (not shared or word == "судят") and not _BG_ARTICLE_RE.search(sample)
        ):
            return True
        if _RU_PAST_RE.fullmatch(word) and (
            not shared or word in {"заказал", "купил"} or not (word.endswith("л") or word.startswith("избра"))
        ):
            return True
    return False


def _has_bulgarian_second_person(sample: str, vocabulary: set[str]) -> bool:
    """A noun in -ш can be the subject on either side of a Russian predicate."""
    possible = {w for w in vocabulary if _BG_SECOND_PERSON_RE.fullmatch(w)}
    if not possible:
        return False
    # A slice can also contain a clipped copy of the same noun without its verb.
    for clause in _RU_CLAUSE_RE.split(sample):
        words = _WORD_RE.findall(clause)
        if possible.isdisjoint(words) or not _has_russian_case_predicate(clause, set(words)):
            continue
        for i, word in enumerate(words):
            if word in _RU_VERB_HOMOGRAPHS:
                continue
            if _RU_PRESENT_SINGULAR_RE.fullmatch(word) or (word.endswith("л") and _RU_PAST_RE.fullmatch(word)):
                possible.difference_update(words[max(0, i - 3):i + 4])
                if not possible:
                    return False
    return bool(possible)


def _has_russian_word_evidence(source: str) -> bool:
    """Look for independent evidence outside the shared vocabulary."""
    # Give the surrounding prose priority. Keep direct speech if there is no framing clause.
    sample = _get_unquoted_cyrillic(source)
    if not _WORD_RE.search(sample):
        sample = source
    words = _WORD_RE.findall(sample)
    vocabulary = set(words)
    stops = vocabulary & _RU_STOPWORDS
    bg_hits = sum(word in _BG_STOPWORDS for word in words)
    if bg_hits > sum(word in stops for word in words):
        return False
    if re.search(r"\b(?:как се|как е|(?:за|под) наем|казаха|на руски)\b", sample):
        return bool(stops - _SHARED_CYRILLIC_STOPS["bg"])
    rivals = {code for code, shared in _SHARED_CYRILLIC_STOPS.items() if stops <= shared}
    # A single line break can wrap a phrase. Keep the sample slices separate.
    clauses = re.sub(r"(?<!\n)\n(?!\n)", " ", sample)
    russian_past = rivals == {"sr"} and _has_distinct_russian_past(clauses)
    if stops - {"потом"} <= _SHARED_CYRILLIC_STOPS["sr"]:
        if _SERBIAN_CLITIC_RE.search(clauses) or _has_serbian_destination(clauses):
            return False
        if not russian_past and _SERBIAN_CASE_RE.search(clauses) and not any(w.endswith("ть") for w in vocabulary):
            return False
    if len(stops) >= 2 and not rivals:
        return True
    if bg_hits or vocabulary & _OTHER_CYRILLIC_WORDS or any(_OTHER_CYRILLIC_RE.search(w) for w in vocabulary):
        return False
    if "sr" in rivals:
        if vocabulary & _SERBIAN_WORDS:
            return False
        if russian_past:
            return True
        if _SERBIAN_VERB_RE.search(sample):
            return False
        for clause in re.split(r"[.!?…,;:\n—]", sample):
            if re.search(r"\b(?:прича|седе|пева)л[аои]?\b", clause) and any(
                w not in _RU_INDECLINABLE_U_NOUNS for w in re.findall(r"\b[уо] (\w+у)\b", clause)
            ):
                return False
            if subject := re.search(r"\bон[аои]?\b", clause):
                pairs = pairwise(_WORD_RE.findall(clause[subject.start():]))
                if any(w == "носи" or (w == "носе" and p not in _RU_PREPOSITIONS) for p, w in pairs):
                    return False
    # A Russian quote can supply ы or ё while the prose uses Bulgarian ъ as a vowel.
    if "bg" in rivals and (
        "е" in vocabulary or re.search(r"ъ[бвгджзклмнпрстфхцчшщ]", sample)
        or _has_bulgarian_second_person(clauses, vocabulary)
    ):
        return False
    if sample != source and _has_russian_quote_context(source, sample):
        return True
    if _RU_SOUND_RE.search(sample) and not _BG_ARTICLE_RE.search(sample):
        if vocabulary & {"громко", "голос", "голоса", "стихи", "песня", "песни", "моей"} or re.search(
            r"\bв\s+[а-яё]{3,}(?:е|ах|ях)\b", sample
        ):
            return True
    if (rivals == {"bg"} or "там" in vocabulary) and _has_russian_case_predicate(clauses, vocabulary):
        return True
    if rivals == {"bg"}:
        context = re.search(r"\b(?:по-русски|сегодня|звучит|[а-яё]+ью|в (?:песне|[а-яё]+[ая]х))\b", sample)
        if vocabulary & _RU_SOFT_SIGN_WORDS or context:
            return True
        if {"как", "там"} <= vocabulary and not _BG_ARTICLE_RE.search(sample) and (
            _has_russian_plural_question(sample, vocabulary)
            or re.search(r"\b(?:болото|золото) [а-яё]+ло\b", clauses)
            or any(verb == "говорят" and _RU_MENTION_RE.fullmatch(noun) for verb, noun in pairwise(words))
        ):
            return True
    if not stops and "я" in vocabulary:
        first_person = set(re.findall(r"\bя\s+(?:сам\s+)?([а-яё]{3,})\b", sample))
        if sum((w.endswith("л") and bool(_RU_PAST_RE.fullmatch(w))) or
               ("от" in vocabulary and w.endswith(("у", "ю"))) for w in first_person) >= 2:
            return True
    # When neither Serbian nor Bulgarian can explain the prose, keep spelling cues in dialogue.
    if sample != source and not rivals.intersection({"sr", "bg"}):
        vocabulary.update(_WORD_RE.findall(source))
    # Mongolian also has these letters, so check for Russian context.
    marked = {word for word in vocabulary if _RU_MARKED_WORD_RE.search(word)}
    inflected = {word for word in vocabulary if _RU_INFLECTION_RE.fullmatch(word)}
    if not (stops or inflected) and vocabulary.isdisjoint(_RU_CONTEXT):
        return False
    # Belarusian shares ы, э and ё as well as several pronouns.
    if "be" in rivals and not (
        any(_NON_BELARUSIAN_RE.search(w) for w in vocabulary) or _RU_WITH_INSTRUMENTAL_RE.search(sample)
    ):
        return False
    if marked - stops or (marked and len(stops) >= 2):
        return len(marked | stops | inflected) >= 2
    past = any(_RU_PAST_RE.fullmatch(w) for w in vocabulary - stops)
    # A past active participle can accompany a finite verb without a pronoun.
    if past and any(w.endswith(("вший", "вшая", "вшее", "вшие")) for w in vocabulary):
        return True
    # Different words can rule out different rivals, as in тихий and светлая.
    for code, endings in _SHARED_CYRILLIC_ENDINGS.items():
        if code in rivals and inflected and all(w.endswith(endings) for w in inflected):
            return False
    if not stops:
        return len(inflected) >= 2 and not vocabulary.isdisjoint(_RU_CONTEXT)
    # После кофе has the same ending as a Serbian genitive. Check agreement before trusting a shared form.
    if inflected - stops and not ("sr" in rivals and _SERBIAN_AFTER_E_RE.search(sample)):
        return True
    if rivals == {"sr"}:
        return any(_NON_SERBIAN_RE.search(w) for w in vocabulary) or _has_russian_predicate(sample)
    # A past participle needs support, such as a preposition with a Russian case ending.
    if not past:
        return False
    return not rivals or bool(marked) or any(
        prep in {"в", "на", "при", "о", "об"} and _RU_PREPOSITIONAL_RE.fullmatch(noun)
        for prep, noun in pairwise(words)
    )


def _has_latin_competitor(sample: str, words: list[str], best_code: str, best_score: float) -> bool:
    """Compare independent words for each pair after the usual score checks."""
    vocabulary = set(words)
    # Keep sentence starts, but omit capitalized names inside mixed-case sentences.
    uppercase = sample.isupper()
    initials = set()
    interior = set()
    end = 0
    for match in _WORD_RE.finditer(sample):
        word = match.group()
        if not end or re.search(r"[.!?…]", sample[end:match.start()]):
            initials.add(word.lower())
        elif uppercase or word.islower():
            interior.add(word.lower())
        end = match.end()
    eligible = interior | initials
    for (competitor, target), shared in _SHARED_LATIN_STOPS.items():
        if best_code != target:
            continue
        rivals = _UNSUPPORTED_LATIN_STOPWORDS[competitor]
        if not shared:
            # Preserve the frequency check for Dutch against English and German.
            hits = sum(word in rivals for word in words)
            if hits >= 3 and hits / len(words) >= 0.08 and best_score < 2.2 * hits:
                return True
            continue
        pattern = _UNSUPPORTED_WORD_PATTERNS[competitor]
        spellings = {w for w in eligible - shared if pattern.search(w)}
        evidence = ((eligible & rivals) - shared) | spellings
        specific = vocabulary & (_LATIN_STOPWORDS[best_code] - shared)
        if competitor == "gl" and "unha" in evidence:
            prose = sample.lower().replace("\r\n", "\n").replace("\r", "\n")
            # Galician also uses a before the article in phrases like a unha feira.
            portuguese = specific or vocabulary & {"com", "depois", "pátio", "doeu"} or any(
                _PT_SPELLING_RE.search(w) for w in eligible - evidence
            ) or (
                vocabulary & {"cortou", "examinou"} and re.search(r"\b(?:do (?:dedo|pé)|da perna)\b", prose)
            )
            # Foi can also mean "was". Other motion verbs introduce a Galician destination.
            galician = vocabulary & {
                "aldea", "súa", "quixo", "mazás", "tiña", "gardaba", "mulleres", "estaba", "había", "mercou", "moi",
            }
            # A name can coexist with a separate negation or common noun.
            unnamed = _PT_NAME_RE.sub(" ", sample)
            if unnamed != sample:
                # A slice may start part-way through a title before a repeated name.
                unnamed = re.sub(r"(?:\A|\n\n)[ \t.]*\b(?:Muller|MULLER|Non|NON)\b", " ", unnamed)
            for word in vocabulary & {"non", "muller"}:
                if re.search(rf"\b{word}\b", unnamed, re.I):
                    galician.add(word)
            nails = list(re.finditer(r"\bunha\b", prose))
            anatomy = {n.end(): match.group() for n in nails if (match := _PT_NAIL_ANATOMY_RE.match(prose, n.end()))}
            noun_ends = set(anatomy)
            foi = False
            for m in _PT_NAIL_RE.finditer(prose):
                if m["motion"]:
                    foi |= m["motion"] == "foi"
                    if m["motion"] != "foi" or galician:
                        continue
                    # A body part or a relative clause can wrap onto the next line.
                    if m.end() not in anatomy and not (portuguese and _PT_NAIL_CONTINUATION_RE.match(prose, m.end())):
                        continue
                elif (m["article"] or m["modified_demo"]) and not (
                    portuguese or _PT_NAIL_END_RE.match(prose, m.end())
                ):
                    continue
                noun_ends.add(m.end())
            if noun_ends:
                # A slice can drop the article but retain the phrase that follows the noun.
                noun_ends.update(match.end() for match in _PT_NAIL_AT_SLICE_EDGE_RE.finditer(prose))
            if anatomy:
                # A slice can end inside a phrase that appears in full elsewhere in the sample.
                for nail in nails:
                    if nail.end() in noun_ends:
                        continue
                    tail = prose[nail.end():].split("\n\n", 1)[0].rstrip()
                    if any(phrase.startswith(tail) for phrase in anatomy.values()):
                        noun_ends.add(nail.end())
            if all(match.end() in noun_ends for match in nails):
                evidence.discard("unha")
                spellings.discard("unha")
                evidence -= {"non", "muller"} - galician
            else:
                # In uppercase the article and its following noun still form a phrase, not two names.
                followers = set(re.findall(r"\bunha\s+(feira|árbore|casa|tenda)\b", prose))
                followers.update(re.findall(r"\b(?:a|unha|da|na)\s+(muller|mulleres)\b", prose))
                if foi:
                    # In an unresolved phrase, unha and unhas are not a pair of names.
                    followers.update(galician | (vocabulary & {"unhas"}))
                    followers.update(re.findall(r"\bunha\s+(\w+)\s+que\b", prose))
                spellings |= followers
                evidence |= followers | (vocabulary & {"á", "ás"})
        if best_code == "pt":
            # Galician "unha" already counts for the rival despite the Portuguese "nh".
            specific |= {w for w in eligible - evidence if _PT_SPELLING_RE.search(w)}
        if competitor == "ha":
            specific |= vocabulary & {"o"}
            # With Portuguese context, require another Hausa cue before counting sh in names or loans.
            if evidence or not specific:
                spellings |= {w for w in eligible if _HAUSA_SH_RE.search(w)}
                evidence |= spellings
        catalan_preposition = False
        if competitor == "ca" and best_code in {"es", "it"}:
            # Both allow va a for motion. Catalan can use va with a bare infinitive for the past.
            names = set()
            name_prefix = "de" if best_code == "es" else "di"
            rival_prose = sample
            if best_code == "it":
                normalized = sample.lower().replace("\r\n", "\n").replace("\r", "\n")
                rival_prose = _get_prose_outside_wrapped_names(normalized, name_prefix)
                evidence.intersection_update(_WORD_RE.findall(rival_prose))
            for a, b in _get_adjacent_word_pairs(rival_prose, name_prefix=name_prefix):
                if uppercase and a == name_prefix and b in {"amb", "els", "pel"}:
                    names.add(b)
                if a == "amb" and b in {"el", "els", "la", "les", "un", "una"}:
                    catalan_preposition = True
                if best_code == "es" and a == "va" and b.endswith(("ar", "er", "ir", "re")):
                    evidence.add("va")
            if catalan_preposition:
                names.discard("amb")
            evidence -= names
        if competitor == "ca" and best_code == "es":
            # Spanish pare can be a verb. After the article, check for
            # Catalan kinship nouns and a predicate outside the surname.
            if vocabulary & {"pare", "mare", "avi", "àvia"}:
                prose = _get_prose_outside_wrapped_names(sample.lower(), "de")
                relatives = set(re.findall(r"\b(?:el|la)\s+(pare|mare|avi|àvia)\s+de\b", prose))
                if relatives and re.search(r"\b(?:viu|torna|arriba)\b", prose):
                    evidence.update(relatives)
                    spellings.update(relatives)
            specific |= vocabulary & {
                "y", "antes", "desde", "hasta", "para", "con", "mientras", "pronto", "salón", "jardín",
                "están", "esté", "estén", "hijo", "hija", "hijos", "hijas", "tío", "tía", "tíos", "tías",
            }
            specific |= {w for w in eligible - evidence - shared if _ES_SPELLING_RE.search(w)}
        if competitor == "ca" and best_code == "fr":
            # Exclude habitat and its compounds. Count the singular and plural of a noun in -tat once.
            evidence = {w for w in evidence if not w.endswith(("habitat", "habitats"))
                        and not (w.endswith("tats") and w[:-1] in evidence)}
            specific |= vocabulary & {"au", "aux", "du", "et", "ont", "très", "où", "là"}
            specific |= {w for w in eligible - evidence if _FR_SPELLING_RE.search(w)}
        if len(evidence) < 2:
            continue
        if competitor == "ca" and best_code in {"es", "fr"} and len(specific) >= len(evidence):
            continue
        # Check apparent names in capitals against sentence starts and distinctive spellings.
        if uppercase and best_code in {"es", "fr", "pt"} and len(evidence) <= 3:
            needed = 1 if competitor == "ha" else 2
            if not catalan_preposition and len(evidence & (initials | spellings)) < needed and (
                specific or competitor in {"gl", "tob"}
            ):
                continue
        if competitor == "tob" and len(evidence) == 2:
            if all(w.startswith("q") for w in evidence) or (uppercase and specific):
                continue
        if len(evidence) >= len(specific):
            return True
    return False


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
    ru_exclusive_cyrillic = 0
    hard_sign_cyrillic = 0
    for ch in sample:
        if not ch.isalpha():
            continue
        bucket = _classify_letter(ch)
        counts[bucket] += 1
        if bucket == "cyrillic":
            letter = ch.lower()
            if letter not in _RUSSIAN_LETTERS:
                non_russian_cyrillic += 1
            elif ch in _RU_EXCLUSIVE_LETTERS:
                ru_exclusive_cyrillic += 1
            elif letter == "ъ":
                hard_sign_cyrillic += 1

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
        if hard_sign_cyrillic and not ru_exclusive_cyrillic:
            return ""
        return "ru" if _has_russian_word_evidence(sample.lower()) else ""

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
    second_score = ranked[1][1]
    word_count = len(words)

    if (
        stop_hits[best_code] < 3
        or distinct_stops[best_code] < 2
        or stop_hits[best_code] / word_count < 0.08
        or best_score < 3.0
        or best_score / word_count < 0.12
    ):
        return ""
    if second_score / word_count >= 0.08 and best_score < 2.2 * second_score:
        return ""
    if _has_latin_competitor(sample, words, best_code, best_score):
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
    marks = (quote_analysis or {}).get("marks")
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
