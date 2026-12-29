"""Tell a dash that opens a speech from one that credits an author or a source.

Part of the roxy_single_quote_spans split (#4403).
"""

import bisect
import re
from lazy_regex import lazy_compile
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    HORIZONTAL_SPACE as _HORIZONTAL_SPACE,
    _DASH_ATTRIBUTION_PARTICLES,
    get_dash_line_reading as _get_dash_line_reading,
    get_dash_mark as _get_dash_mark,
    get_inner_stop as _get_inner_stop,
    get_masked_inner_quotes as _get_masked_inner_quotes,
    get_nested_quote_matcher as _get_nested_quote_matcher,
    is_dash_attribution as _is_dash_attribution,
    is_quote_reporting_tag as _is_quote_reporting_tag,
    is_stopped_reporting_quote as _is_stopped_reporting_quote,
)

from roxy_quote_vocabulary import QUOTE_MARKS, _PAIRED_QUOTE_CHARS, _SENTENCE_END, _SINGLE_QUOTE_OPEN_CLOSE
from roxy_auto_quote_roles import _AUTO_REPORTING_CLAUSES, _is_auto_reporting_subject
from lara_paired_quotes import _get_wrapped_line_start

# The words before a title that name it as a source (`— Excerpt from “War and Peace.”`), and before its author.
_CREDIT_LEAD = lazy_compile(
    r"(?:(?:excerpt |extract |passage |taken |adapted |quoted |abridged )?from|quoted in|"
    r"(?:introduction|preface|foreword|epigraph) to|"
    r"(?:отрывок |фрагмент |цитата |выдержка )?из|(?:указатель|предисловие|примечания) к|(?:auszug |zitat )?aus|"
    r"(?:extrait |fragmento |extracto |trecho )?(?:de|du|des|del|do|da)|(?:brano |tratto )?dal(?:la)?|(?:brano |tratto )da|"
    r"(?:fragment |cytat |wyjątek )?z|fragment|uit)"
    r"(?P<work>(?: [^\W\d_]+){0,2})",  # `from the poem`, `из романа`
    re.I)
_CREDIT_AUTHOR_LEAD = lazy_compile(
    r"^(?:(?:(?:translated |edited )?(?:from the [^\W\d_]+ )?by|(?:trans|tr|ed|trad|übers)\.|von|van|par|por|di|de) |d’)",
    re.I)
_CREDIT_LOCATOR = lazy_compile(
    r"(?:[#§] ?|\d{1,2}\.? )?(?:[^\W\d_]+\.? )?(?:[\d:.–-]+|[IVXLCDM]+(?:\. ?[ivxlcdm\d]+)?\.?)")  # `1869`, `Scene 1`, `III. i`
# A part of a work by its name, in either case (`act III`, `scene i`, `chapter four`, `erster Teil`, `том первый`).
_CREDIT_PLACE = lazy_compile(
    r"\b(?:acts?|scenes?|cantos?|books?|chapters?|parts?|vols?|volumes?|sections?|stanzas?|verses?|lines?|pages?|pp?|"
    r"letters?|epilogue|prologue|preface|edition|acte|scène|livre|chapitre|tome|partie|strophe|chant|"
    r"acto|escena|libro|capítulo|parte|tomo|estrofa|atto|scena|capitolo|ato|cena|livro|"
    r"akt|szene|aufzug|auftritt|teil|buch|kapitel|band|gesang|tom|rozdział|część|księga|pieśń|"
    r"глава|часть|том|книга|акт|действие|сцена|явление|песнь|песня|строфа|эпилог|hoofdstuk|deel|boek|bedrijf)\b", re.I)
_CREDIT_WORK = r"(?:novel|poem|play|story|tale|essay|song|letter|book|speech|sonnet|ballad|hymn)"
_CREDIT_COLLECTION = lazy_compile(r"(?:in|from) (?=[A-Z])")  # `“The Awful German Language” in A Tramp Abroad`
_CREDIT_TITLE_JOIN = lazy_compile(
    rf"[{_HORIZONTAL_SPACE},;]*(?:(?:and|&|und|et|y|e|i|и|in|from)[{_HORIZONTAL_SPACE},;]*)?", re.I)
_CREDIT_PUBLISHER_JOIN = lazy_compile(rf",[{_HORIZONTAL_SPACE}]+(?:издательство|издательский дом)[{_HORIZONTAL_SPACE}]+", re.I)
_CREDIT_ALIAS_JOIN = lazy_compile(rf",[{_HORIZONTAL_SPACE}]+он[аои]? же[{_HORIZONTAL_SPACE}]+", re.I)
_CREDIT_PSEUDONYM_LEAD = lazy_compile(
    rf"(?:(?:его|е[её]|их|перв\w+|втор\w+|последн\w+|все|всё|ранн\w+|поздн\w+"
    rf"|[^\W\d_]+(?:ые|ие|ый|ий|ой|ая|яя|ое|ее))[{_HORIZONTAL_SPACE}]+){{0,3}}"
    rf"(?:стихи|стихотворени[ея]|рассказы|романы|очерки|переводы|пьес[аы]|роман|повест[ьи]|поэм[аы]"
    rf"|сказк[аи]|дневник[и]?|мемуары|эссе"
    rf"|сборник(?:[{_HORIZONTAL_SPACE}]+(?:рассказов|стихов|стихотворений|повестей|очерков|пьес|переводов|сказок|произведений))?"
    rf"|рассказ|книга|книги|произведени[ея])"
    rf"(?:[{_HORIZONTAL_SPACE}]+(?:вышел|вышла|вышло|вышли(?:[{_HORIZONTAL_SPACE}]+из[{_HORIZONTAL_SPACE}]+печати)?"
    rf"|печатались|печатался|печаталась|публиковались|публиковался|публиковалась"
    rf"|издавались|издавался|издавалась"
    rf"|(?:(?:был[аои]?|будет|будут)[{_HORIZONTAL_SPACE}]+)?(?:написан|опубликован|напечатан|издан)[аоы]?)"
    rf"|,[{_HORIZONTAL_SPACE}]+(?:опубликованн|напечатанн|изданн|написанн)[^\W\d_]+)?"
    rf"[{_HORIZONTAL_SPACE}]+под[{_HORIZONTAL_SPACE}]+(?:этим[{_HORIZONTAL_SPACE}]+)?псевдонимом", re.I)
# The speaker's or the listener's own work is speech. Books print `моё` as `мое`,
# and `твой`, `свой`, and `мной` end like `большой`.
_SPOKEN_RU_LEAD = lazy_compile(
    r"(?<![^\W_])(?:(?:мо|тво|сво)[йяиеё]|твоих|[нв]аш[аеи]?|я|ты|[мв]ы"
    r"|мне|меня|мной|мною|тебе|тебя|тобой|тобою|собой|собою"
    r"|[нв]ас|[нв]ам|[нв]ами|как(?:ой|ая|ое|ие))(?![^\W_])", re.I)
_RUSSIAN_DIALOGUE_VERB = lazy_compile(
    r"(?<![^\W_])(?:"
    r"пиш(?:у|ешь|ет|ем|ете|ут|и|ите)|писал[аи]?|написал[аи]?|"
    r"чита(?:ю|ешь|ет|ем|ете|ют|л[аи]?|й|йте)|прочитал[аи]?|"
    r"работа(?:ю|ешь|ет|ем|ете|ют|л[аи]?)|печата(?:юсь|ется|ются|л[аи]?)|"
    r"выступа(?:ю|ешь|ет|ем|ете|ют|л[аи]?)|"
    r"бер(?:у|ёшь|ёт|ём|ёте|ут|и|ите)|взял[аи]?|"
    r"игра(?:ю|ешь|ет|ем|ете|ют|л[аи]?)|"
    r"(?:о)?публику(?:ю|ешь|ет|ем|ете|ют|й|йте)|"
    r"куп(?:ил[аи]?|лю|ит|ят)|"
    r"говор(?:ю|ишь|ит|им|ите|ят|ил[аи]?)|сказал[аи]?|скаж(?:у|и|ите)|"
    r"подписыва(?:юсь|ется|лся|лась)|называ(?:юсь|ется|ют)|зна(?:ю|ешь|ет|ем|ете|ют)"
    r")(?![^\W_])", re.I)
_CREDIT_TITLE_LEAD = lazy_compile(r"(?<=\w), (?:in|from|dans|en|em|aus|из|в|w|da)$", re.I)
# `the opening of`, `The first line of`, `Opening line of`, `From a letter in`
_CREDIT_PHRASE_LEAD = lazy_compile(
    rf"(?:(?:from )?(?:the|a|an) (?:[^\W\d_]+ ){{1,3}}|[^\W\d_]+ (?:{_CREDIT_PLACE.pattern} )?)(?:of|from|in)$", re.I)
_CREDIT_ANON_WORDS = frozenset((
    "anonymous", "anon", "anon.", "unknown",
    "anonym", "anonyme", "anónimo", "anónima", "anônimo", "anônima",
    "anonimo", "anonima", "аноним", "анонимный", "anonim",
))
_CREDIT_ELIDED_PARTICLE = lazy_compile(r"^(?:d|l)[’'](?=\w)")
_CREDIT_MAX_NAME_WORDS = 8
# A pronoun or a helper verb outside the title shows a clause (`— Paul, “The Gate,” is it yours?`). No list of the parts
# of a credit is complete, so a line shaped like a credit without one of these words is left to the reply. A word that is
# a preposition or a name elsewhere shows nothing (`do` and `am` in `Motto do „Lalki”`, `am Ende`, `come` in Italian, `Don`).
_CREDIT_CLAUSE_WORDS = (
    r"you|he|she|it|we|they|is|are|was|were|has|have|had|does|did|let|please|go|don(?=[’']t)|isn|didn|j(?=[’'])|"
    r"come(?= (?:and|here|back|with|to|see)(?![^\W_]))|"
    r"je|tu|il(?= (?:a|avait|est|était|ne|n[’']|m[’']|l[’']|lit|dit|va|peut|veut|doit|faut|fait|fut)(?![^\W_]))|"
    r"elle|nous|vous|ils|elles|est|sont|était|ich|wir|ist|sind|yo|tú|él|ella|está|"
    r"io|lui|lei|noi|è|sono|ho|eu|você|ele|ela|é|ja|jest|są|я|ты|(?:он[аи]?)(?! же(?![^\W_]))|мы|вы|это|был|была|было")
_CREDIT_CLAUSE_WORD = lazy_compile(
    rf"^\W*(?i:(?:{_CREDIT_CLAUSE_WORDS}|come)(?![^\W_])|"
    rf"(?:read|say|leí|lee|li|lis|lisez|lies|leggo|czytam|czytałem|czytałam|"
    rf"przeczytałem|przeczytałam|читал|читала|прочти)(?![^\W_]|,))"  # but `Lee, “The Recess,”` is an author
    rf"|(?<![^\W_])(?:I(?=[’'] ?\w| (?!(?:of|in|from|to|at|on|by|for|with|as)(?![^\W_]))[^\W\d_]*[a-zà-ÿ]{{2}})|"
    rf"{_CREDIT_CLAUSE_WORDS}|me|him|us|them|will|would|can|could|should|must|мне|тебе)(?![^\W_])")
_CREDIT_ABBREVIATION = lazy_compile(r"[^\W\d_]{1,4}\.")
_CREDIT_CONJUNCTION = lazy_compile(
    r"\W*(?:and|but|or|so|then|mais|aber|pero|ma|mas|ale|maar|а|но"
    r"|en(?![^\W_]* (?:\d|(?:la|el|los|las|une?|una|cette)(?![^\W_])|l[’']|[a-zà-ÿ]+\.?$))"  # `en 1885`, `en la edición`
    r"|(?:et|und|y|e|i|и)(?! (?:notes?|notas|anmerkungen|przypisy|примечания|an[oóô]nim\w*|anonym\w*)(?![^\W_]))"
    r")(?![^\W_]|\.)", re.I)  # not `А. П. Чехов`
# `“The Raven,” as it was first printed`, `„Die Lorelei“, was jeder kennt`: the verb belongs to the words about the title.
_CREDIT_RELATIVE = lazy_compile(r"\W*(?:as|where|which|who|when|was|wie|où|que|donde|dove|onde|gdzie|где|как) ")
_CREDIT_MAX_LEAD_WORDS = 9
# An opening word of 4-5 letters with a stop followed by more words can be a short title (`Prof. Smith,`, `Chap. III,`).
_CREDIT_SHORT_OPENING = lazy_compile(r"\W*[^\W\d_]{4,5}\. ")
# The words that join a source to the title after it. Such a lead needs no comma after the title (`Opening of “Emma” in 1815.`).
_CREDIT_LINK = r"(?:of|from|in|to|von|aus|zu|de|du|di|da|do|van|uit|из|к|z)"
_CREDIT_LINKED_LEAD = lazy_compile(rf"(?:.* )?{_CREDIT_LINK}", re.I)
_CREDIT_LINKED_TAIL = lazy_compile(r"(?:in|from|as|im|aus|nach|dans|en|em|nel|da|w|z|в|из|по|к|ко|uit) ")
# A year or an edition behind such a word shows the credit without a joining word in the lead (`Начало «Обломова» по изданию 1862 года.`).
_CREDIT_EDITION = lazy_compile(
    r"(?<![^\W_])(?:1[4-9]\d\d|editions?|printing|ausgabe|fassung|édition|edición|edizione|edição|wydaniu|uitgave|издани\w+)(?![^\W_])", re.I)
# At the start of the turn, "No." can be a complete reply. Inside a longer lead it can stand for "number".
_STANDALONE_NO = lazy_compile(rf"[{_HORIZONTAL_SPACE}—–]*No\.[{_HORIZONTAL_SPACE}]*", re.I)
_STOPPED_DASH_LEAD = lazy_compile(
    r"(?<![^\W_])(?:(?!(?:mr|mrs|ms|dr|st|jr|sr|vs|cf|ed|tr|no|ch|chap|fr|prof|capt|gen|col|rev|sgt|vol|pp|introd|pref|гл|ср|см)\.)[^\W\d_]{2,}"
    r"|\d+(?:-[^\W\d_]+|st|nd|rd|th|er|re|e|[ºª])?)\.$", re.I)
# The words behind a quotation, up to the end of the line, without a mark inside them.
_QUOTE_FIRST_TAG = lazy_compile(
    rf"[{_HORIZONTAL_SPACE},;:.!?…]*([^\s,;:.!?…—–\"“”„«»][^\r\n,;:.!?…—–\"“”„«»]*[.!?…]*)[{_HORIZONTAL_SPACE}\r]*")
_POSSESSIVE_CONTRACTION_STEMS = frozenset((
    "he", "she", "it", "that", "what", "who", "there", "here", "let",
    "where", "when", "how", "why", "everyone", "someone", "nobody",
    "everything", "something", "nothing",
))


def _is_credit_name(text):
    """Is `text` shaped like an author name in a credit (allowing `d’Annunzio` and long Spanish names)?"""
    if _is_dash_attribution(text):
        return True
    if not text or text[-1] in ".!?…。！？":
        return False
    words = text.split()
    if not 1 <= len(words) <= _CREDIT_MAX_NAME_WORDS:
        return False
    named = False
    for word in words:
        stripped = _CREDIT_ELIDED_PARTICLE.sub("", word)
        if stripped in _DASH_ATTRIBUTION_PARTICLES:
            continue
        if not stripped[0].isupper():
            return False
        named = True
    return named


def _is_credit_part(part):
    """Is this part of a credit an author (`Leo Tolstoy`), a year or a place in the work (`Act III`, `scene i`)?"""
    return (part.lower() in _CREDIT_ANON_WORDS or _CREDIT_LOCATOR.fullmatch(part) is not None
            or _is_credit_name(part)
            or len(part.split()) <= 4 and _CREDIT_PLACE.search(part) is not None)


def _has_clause_word(text):
    """Does a pronoun or a helper verb in `text` show a sentence? The `I` of `book I` and `act I scene i` is a number."""
    for match in _CREDIT_CLAUSE_WORD.finditer(text):
        if match.group() != "I":
            return True
        gap = match.start() - 1  # Read the one word before it, not the whole line again for each number.
        before = text[text.rfind(" ", 0, max(gap, 0)) + 1:max(gap, 0)]
        if not (_CREDIT_ABBREVIATION.fullmatch(before) or _CREDIT_PLACE.fullmatch(before.lstrip("(,;"))):
            return True
    return False


def _is_credit_lead(name, lead, has_tail, sentence_goes_on):
    """Do the words before a title name its author (`Old song, `), its source (`From`) or a part of it (`Chapter 3 of`)?

    Each language names the part in its own words (`Vorwort zu`, `Wstęp do`, `Начало повести`). So with a tail, any words
    can, unless a conjunction carries the sentence on (`— Crié « Au feu », et parti.`).
    """
    if _CREDIT_TITLE_LEAD.search(name):
        return False  # `Mary Jane, in “The Gate,” found a key.`
    source = _CREDIT_LEAD.match(name)  # `From`, `Из поэмы А. С. Пушкина`, but not `de Gaulle` or `Dear Paul`
    work = name[source.start("work"):] if source else "-"
    return (bool(name) and has_tail and lead.rstrip(_HORIZONTAL_SPACE).endswith((",", ":"))
            or not work or work[0] == " " and work[1:2].islower()
            or name.endswith((" of", " from", " in", " to"))
            or bool(name) and has_tail and not sentence_goes_on)


def _is_credit_line(text, start, end, nested, *, allow_open_end=False):
    """Can this dash line be a credit (`— Leo Tolstoy, “Anna Karenina”`) or a list item (`— a copy of “The Times”`)?

    Speech ends with a stop. A credit has none, or it ends with a title after a comma.
    """
    (first, _), (last, close) = nested[0], nested[-1]
    if re.search(r"[!?…]", text[start:first]):
        return False  # More than one sentence.
    # So can a stop show, but it can also end a short form (`Prof. Smith,`, `See Chap. II of`, `Sir Thos. Browne`).
    short_opening = _CREDIT_SHORT_OPENING.match(text, start, first)
    lead_from = (short_opening.end()
                 if short_opening and re.search(r"\w", text[short_opening.end():first]) else start)
    stopped = re.search(r"[^\W\d_]{4}\.", text[lead_from:first]) is not None
    tail = text[close:end].lstrip(_HORIZONTAL_SPACE + "\r—–.")
    if tail.rstrip(_HORIZONTAL_SPACE + "\r—–").endswith(("?", "!")):
        return False
    if (not stopped and not re.search(r"\w", text[close:end])
            and text[start:last].rstrip(_HORIZONTAL_SPACE).endswith(",")):
        return True
    name = text[start:first].strip(_HORIZONTAL_SPACE + ",:(")
    # What follows the title must be shaped like a credit: an author, a year or a place in the work. A sentence
    # is not (`— I bought “The Gate” in New York.`, `— Leo Tolstoy, in “War and Peace,” wrote about Russia.`),
    # and neither is a question (`— Extrait de « Germinal » d’Émile Zola ?`).
    after, author_lead = _CREDIT_AUTHOR_LEAD.subn("", tail.strip(_HORIZONTAL_SPACE + "\r—–.,()"))
    parts = [part for part in map(str.strip, re.split("[,;()]+", after)) if part]
    # Without a comma, a bracket, a dash or `by`, the name after the title can be the person spoken to.
    delimited = (not parts or author_lead or tail.startswith((",", ";", "("))
                 or text[close:end].lstrip(_HORIZONTAL_SPACE)[:1] in ("—", "–")
                 or _get_inner_stop(text, last, close) in (",", ";"))
    title = text[first + 1:close].lstrip(_HORIZONTAL_SPACE + "’'‘¡¿(")
    named_title = title[:1].isalnum() and not title[0].islower()
    joined = all(_CREDIT_TITLE_JOIN.fullmatch(text[end_at:start_at])
                 for (_, end_at), (start_at, _) in zip(nested, nested[1:], strict=False))
    # A full name, a comma and then the title is a credit whatever place in the work follows. No word list has them all.
    if (not stopped and joined and (delimited or _CREDIT_COLLECTION.match(tail)) and " " in name and _is_credit_name(name)
            and text[start:first].rstrip(_HORIZONTAL_SPACE).endswith((",", ":"))):
        return True  # `— William Shakespeare, “Hamlet,” act III, scene i.`
    if not stopped and all(_is_credit_part(_CREDIT_AUTHOR_LEAD.sub("", part)) for part in parts):
        author_name = _CREDIT_TITLE_LEAD.sub("", name)
        author_delimited = delimited or text[start:first].rstrip(_HORIZONTAL_SPACE).endswith((",", ":"))
        if (joined and author_delimited and (" " in author_name or author_name != name)
                and _is_credit_name(author_name)):
            return True  # `— Leo Tolstoy, “Anna Karenina,” Part One.`, `— William Shakespeare, “Henry V.” Act IV.`
        # `— Excerpt from “War and Peace,” Leo Tolstoy.`, `— Из романа «Война и мир» Л. Н. Толстого.`
        lead = _CREDIT_LEAD.fullmatch(name)
        if joined and lead and (not lead["work"] or named_title and lead["work"].split()[0].islower()):
            return True
        # `— Shakespeare, “Hamlet,” Act III.`: the author and a comma, then the title and a place in the work.
        if (joined and delimited and _is_credit_name(name)
                and text[start:first].rstrip(_HORIZONTAL_SPACE).endswith((",", ":"))):
            return True
        if first == last and (
            delimited
            or _CREDIT_PHRASE_LEAD.fullmatch(name) and all(
                part.lower() in _CREDIT_ANON_WORDS or _CREDIT_LOCATOR.fullmatch(part) is not None
                for part in parts)
        ):
            # `— “War and Peace,” Leo Tolstoy.`, `— The opening of “Emma” 1815.`, `— From a letter in “Beowulf” (anonymous).`
            if (parts and (not name or _CREDIT_PHRASE_LEAD.fullmatch(name))
                    and (" " in parts[0] and _is_credit_name(parts[0])
                         or parts[0].lower() in _CREDIT_ANON_WORDS
                         or _CREDIT_LOCATOR.fullmatch(parts[0]) is not None)):
                return True
            # `— Tolstoy’s “War and Peace.”`, `— From Jane Austen’s novel “Emma.”`
            possessive = re.fullmatch(rf"(?:[Ff]rom )?(.+?)(?:[’']s|[’'])(?: {_CREDIT_WORK})?", name)
            if (possessive and named_title
                    and possessive.group(1).lower() not in _POSSESSIVE_CONTRACTION_STEMS
                    and _is_credit_name(possessive.group(1))):
                return True
    stop = text.find("\n", end + 1)
    below = text[end + 1:stop if stop >= 0 else len(text)].strip(_HORIZONTAL_SPACE + "\r")
    if below and below[0].islower() and text[start:end].rstrip(_HORIZONTAL_SPACE + "\r")[-1:] != ".":
        return False  # The sentence goes on below.
    # A name right after the title can be the person spoken to (`— The opening of “The Gate” Aunt May.`),
    # and a verb after it is a spoken sentence (`— Aus „Berlin“ kam niemand.`, `— Из «Москвы» приехал брат.`).
    linked = _CREDIT_LINKED_TAIL.match(tail) is not None and (
        _CREDIT_LINKED_LEAD.fullmatch(name) is not None or _CREDIT_EDITION.search(tail) is not None
        or text[start:first].rstrip(_HORIZONTAL_SPACE).endswith(","))
    # Preserve a trailing comma after a one-word surname (`Lee,`, `Li,`, `Read,`, `Lis,`, `Say,`).
    clause_lead = f"{name}," if text[start:first].rstrip(_HORIZONTAL_SPACE).endswith(",") else name
    if (joined and (delimited or linked) and named_title and len(name.split()) <= _CREDIT_MAX_LEAD_WORDS
            and _is_credit_lead(name, text[start:first], bool(parts), _CREDIT_CONJUNCTION.match(tail) is not None)
            and not _has_clause_word(clause_lead if _CREDIT_RELATIVE.match(tail) else f"{clause_lead} {tail}")):
        return True  # `— Shakespeare, “Hamlet,” III. i.`, `— From “The Raven,” a poem by Edgar Allan Poe.`
    if stopped:
        return False
    if end == len(text) and (allow_open_end or start <= 1):
        # A standalone one-line turn or an open chunk end may continue unless
        # preceding lines already establish a list (`He carried:\n— a\n— b`).
        above_end = text.rfind("\n", 0, start)
        if above_end < 0:
            return False
        prev_start = text.rfind("\n", 0, above_end) + 1
        prev = text[prev_start:above_end].strip(_HORIZONTAL_SPACE + "\r")
        if not prev or not _get_dash_mark(prev, 0)[0] or prev[-1] in ".!?…:":
            return False
    trimmed_end = start + len(text[start:end].rstrip(_HORIZONTAL_SPACE + "\r—–"))
    return _get_inner_stop(text, start, trimmed_end) not in tuple(".!?…:")


def _is_wrapped_narration_dash(text, at, end, *, any_case=False):
    """Can this dash line continue a wrapped narration sentence (`She took her hat\\n—her mother’s hat—...`)?

    With `any_case`, it can begin with a capital letter too (`Then came the Count\\n—Fosco himself.`).
    """
    line_start = text.rfind("\n", 0, at)
    if line_start < 0:
        return False
    prev_start = text.rfind("\n", 0, line_start) + 1
    above = text[prev_start:line_start].strip(_HORIZONTAL_SPACE + "\r")
    if not above or _get_dash_mark(above, 0)[0] or above[-1] in ".!?…:":
        return False
    dash_len, _ = _get_dash_mark(text, at)
    after = text[at + dash_len:end].lstrip(_HORIZONTAL_SPACE)
    return bool(after and (any_case or after[0].islower()))


def _is_quote_first_speech(text, start, end):
    """Does this dash turn begin with a quotation that holds a stop (`— “Go,” he said, “now.”`)?"""
    dash_len, _ = _get_dash_mark(text, start)
    at = start + dash_len
    while at < end and text[at] in _HORIZONTAL_SPACE + "—–":  # `——“Go!” Tom said.`
        at += 1
    if (not dash_len or at >= end
            or (text[at] not in _PAIRED_QUOTE_CHARS and text[at] not in _SINGLE_QUOTE_OPEN_CLOSE)):
        return False
    closer = _get_nested_quote_matcher(text[at:end], secondary=True)(0)
    return (bool(closer and closer > 0)
            and _get_inner_stop(text, at, at + closer + 1) in tuple(".,!?…")
            and _is_stopped_reporting_quote(text, at, at + closer + 1))


def _get_older_quote_first_dash_parts(text, start, end, parts, nested):
    """The older quote reader kept the opening and reporting separators with the narrator."""
    if not nested or len(nested) != 1 or len(parts) != 2:
        return None
    (speech, speech_start, speech_end), (tag, tag_start, tag_end) = parts
    opener, closer = nested[0]
    dash = text[start:opener].rstrip(_HORIZONTAL_SPACE)
    closing = text[closer:end].strip()
    body = text[opener + 1:closer - 1].strip()
    if (speech != "SPOKEN" or tag != "NARRATOR" or not body
            or not speech_start <= opener + 1 or opener >= closer or closer > speech_end + 1
            or not dash or dash.strip(_HORIZONTAL_SPACE + "—–")
            or closing.lstrip(_HORIZONTAL_SPACE + "—–") != text[tag_start:tag_end].strip()):
        return None
    return ([{"type": "NARRATOR", "text": dash}, {"type": "SPOKEN", "text": body},
             {"type": "NARRATOR", "text": closing}], (opener, closer - 1, "SPOKEN"))


def _is_explicit_russian_credit(text, start, end, nested):
    """Check the publisher or alias qualifier that joins two quoted names."""
    if not nested or len(nested) != 2:
        return False
    (first, first_close), (last, close) = nested
    lead = text[start:first].strip(_HORIZONTAL_SPACE + "—–")
    if not lead or re.search(r"[!?…]|[^\W\d_]{2,}\.[ \t]+", lead):
        return False
    tail = text[close:end].strip(_HORIZONTAL_SPACE + ".,;")
    if tail and not _is_credit_part(tail):
        return False
    gap = text[first_close:last]
    # Nominal alias credits allow passive `был`/`были` (`Роман был опубликован под псевдонимом`).
    if (_CREDIT_ALIAS_JOIN.fullmatch(gap) and _CREDIT_PSEUDONYM_LEAD.fullmatch(lead)
            and not _SPOKEN_RU_LEAD.search(lead)):
        return True
    if _has_clause_word(lead):
        return False
    return bool(
        _CREDIT_PUBLISHER_JOIN.fullmatch(gap) and lead.endswith(",")
        and not _RUSSIAN_DIALOGUE_VERB.match(lead)
        and _is_credit_name(lead[:-1].rstrip(_HORIZONTAL_SPACE)))


def _has_stopped_dash_lead(text, start, end):
    """Check the suffix before the quote without retrying each dot in the lead."""
    while end > start and text[end - 1] in _HORIZONTAL_SPACE:
        end -= 1
    if end == start:
        return False
    last = text[end - 1]
    if last != ".":
        return last in "!?…"
    previous = end - 1
    while previous > start and text[previous - 1] in _HORIZONTAL_SPACE:
        previous -= 1
    if previous > start:
        mark = text[previous - 1]
        if mark == "." or (previous == end - 1 and mark in "!?…"):
            return True
    return _STOPPED_DASH_LEAD.search(text, start, end) is not None


def _is_independent_quote(text, at, end, opener, parts):
    """A complete sentence precedes the quote, with no earlier reporting clause."""
    return ((_has_stopped_dash_lead(text, at + 1, opener)
             or _STANDALONE_NO.fullmatch(text, at + 1, opener))
            and not any(role == "NARRATOR" and stop <= opener for role, _, stop in parts)
            and not _is_wrapped_narration_dash(text, at, end))


def _get_tagged_dash_single(text, at, end, speeches):
    """Find a whole single-quoted turn with its own English dash tag (#4466)."""
    index = bisect.bisect_left(speeches, (at,))
    if index == len(speeches) or speeches[index][3] >= end:
        return None
    opener, _, _, close = speech = speeches[index]
    # Skip extra opening dashes (`——He left.`), then reject an earlier
    # interior dialogue break that can give the lead its own speaker and tag.
    if re.search("[—–]", text[at + 1:opener].lstrip("—–")):
        return None
    tail = text[close + 1:end].strip().rstrip(".!?…")
    if not tail.startswith(("—", "–")):
        return None
    tag = _AUTO_REPORTING_CLAUSES[True][1].fullmatch(tail[1:])
    return speech if tag and _is_auto_reporting_subject(tag, attached=True) else None


def _get_dash_turns(text, dash_lines, wrapped, *, allow_open_end=False, single_spans=(),
                    single_speeches=(), lexical_singles=(), defer_unsettled_singles=False):
    """Return each dash reading, undecided range, resumed clause and independently tagged single quotation.

    A chunk that also has quotation marks outside its dash lines can be a book
    in quotation marks. There, a line dash also begins a credit (`— Leo
    Tolstoy, “Anna Karenina”`), a list item or a wrapped line of narration. Then
    only a reporting clause outside the nested quotes proves dash dialogue.
    A chunk with a credit needs the same proof, and each line must prove itself.
    A line that continues the narration above it is left to the reply and proves nothing.
    Where the ordinary quote reader owns the dash lines that hold the marks, a plain line beside them is judged alone.
    """
    readings = {}
    undecided = []
    stopped = set(lexical_singles)
    tagged = {}
    all_dash_lines = dash_lines
    reporting_starts = {}
    clauses = {}
    explicit_credits = set()
    for at, end in dash_lines.items():
        reading = _get_dash_line_reading(text, at + 1, end)
        nested = reading[4]
        if nested is None and reading[2] is None:
            # Remask from the same opening as the dash reader, past any extra opening dashes.
            body_start = reading[0][0][1]
            _, spans = _get_masked_inner_quotes(text[body_start:end])
            nested = [(body_start + start, body_start + stop) for start, stop in spans or ()]
        if _is_explicit_russian_credit(text, at, end, nested):
            reading = ([("NARRATOR", at, end)], False, None, [], nested)
            explicit_credits.add(at)
        # The dash mask recognizes curly marks but not straight apostrophes.
        # Keep the single-quote scanner's offsets for the Lexical reading.
        if single_speeches and (speech := _get_tagged_dash_single(text, at, end, single_speeches)):
            if (nested is not None and all(speech[0] <= a and b <= speech[3] + 1 for a, b in nested)
                    and _is_independent_quote(text, at, end, speech[0], reading[0])):
                tagged[at] = speech
        if nested and _is_independent_quote(text, at, end, nested[0][0], reading[0]):
            opener, closer = nested[0]
            tail = text[closer:end]
            quote_tag = _is_quote_reporting_tag(
                tail, quote_stopped=_is_stopped_reporting_quote(text, opener, closer))
            if quote_tag or _get_inner_stop(text, opener, closer) == "," and _is_dash_attribution(tail.strip(" .")):
                stopped.add(at)
                # Only Lexical replays these lines. None leaves an extended tag or
                # comma attribution to the reply instead of certifying narration.
                if (defer_unsettled_singles and text[opener] in _SINGLE_QUOTE_OPEN_CLOSE
                        and (tail.lstrip(_HORIZONTAL_SPACE).startswith(("—", "–")) or not quote_tag)):
                    tagged.setdefault(at, None)
        readings[at] = reading
        if reading[4] is None and reading[2] is None and nested:
            undecided.append(at)
            parts = reading[0]
            if (len(parts) == 2 and parts[1][0] == "NARRATOR"
                    and parts[1][1] >= nested[-1][1]
                    and _is_quote_reporting_tag(
                        text[parts[1][1]:end],
                        quote_stopped=_is_stopped_reporting_quote(text, *nested[-1]))):
                # The lead can belong to quoted dialogue or the surrounding
                # narration. A separate reporting tag belongs to neither reading's speech.
                reporting_starts[at] = parts[1][1]
            elif len(parts) > 2 and parts[1][0] == "NARRATOR" and parts[1][2] <= nested[0][0]:
                # `—Eso es raro —dijo Ana—, y leí...`: no reply can speak the clause before the quotation.
                clauses[at] = parts[1][1:]
            elif len(parts) == 1 and len(nested) == 1 and not text[at:nested[0][0]].strip(_HORIZONTAL_SPACE + "—–"):
                # `—“Go!” Tom said.`: the clause must reach the end of the line. Behind a comma, speech can go on.
                tag = _QUOTE_FIRST_TAG.fullmatch(text, nested[0][1], end)
                if tag and _is_quote_reporting_tag(
                        tag[1], quote_stopped=_is_stopped_reporting_quote(text, *nested[0])):
                    reporting_starts[at] = tag.start(1)

    def is_quote_alone(at):
        parts, _, _, _, nested = readings[at]
        return bool(nested) and text[parts[0][1]:parts[0][2]].rstrip(",;:.!?…") == text[slice(*nested[0])]

    def is_tagged(at):
        # `—and “never,” she said`: the clause can report the quotation alone.
        parts, _, _, _, nested = readings[at]
        own = {end for start, end in nested or () if _get_inner_stop(text, start, end) in tuple(".,!?…")}
        return nested is not None and not is_quote_alone(at) and any(
            role == "SPOKEN" and following == "NARRATOR"
            and (end not in own or re.search("[—–]", text[end:start]))
            for (role, _, end), (following, start, _) in zip(parts, parts[1:], strict=False))

    has_blank_line = _BLANK_LINE.search(text) is not None

    def get_turn_end(at):
        """-> the end of this plain turn, with the lines that wrap below it."""
        end = dash_lines[at]
        if not has_blank_line and text[at:end].rstrip()[-1] in _SENTENCE_END:
            return end  # Here each line can be a paragraph.
        while end < len(text):
            stop = text.find("\n", end + 1)
            stop = len(text) if stop < 0 else stop
            below = text[end + 1:stop].strip(_HORIZONTAL_SPACE + "\r")
            if not below or _get_dash_mark(below, 0)[0]:
                break
            end = stop
        return end

    def is_finished_speech(at):
        """Is this line a sentence of its own without quotations, and not a credit, a heading or a wrapped line?"""
        end = dash_lines[at]
        body = text[at:end].strip(_HORIZONTAL_SPACE + "\r—–")
        name = body.rstrip(".")
        parts = [part for part in map(str.strip, re.split("[,;()]+", name)) if part]  # `—Alexander Pope, 1815.`
        is_credit = _is_credit_part(name) or parts and all(
            _is_credit_part(_CREDIT_AUTHOR_LEAD.sub("", part)) for part in parts)
        return (readings[at][4] == [] and body[-1:] in _SENTENCE_END and not body[0].islower()
                and not is_credit and get_turn_end(at) == end
                and not _is_wrapped_narration_dash(text, at, end, any_case=True))

    wrapped_narr = {at for at, end in dash_lines.items()
                    if readings[at][4] and not is_quote_alone(at)
                    and _is_wrapped_narration_dash(text, at, end)}

    def has_other_tag(turns):
        return any(is_tagged(at) for at in dash_lines.keys() - turns - wrapped_narr)

    if tagged and has_other_tag(stopped | tagged.keys()):
        tagged.clear()
    owned = []
    if stopped and not has_other_tag(stopped):
        # The ordinary quote reader owns a new sentence with its own marked speech (`— Wait here. “Go,” Paul.`).
        # Beside a turn with a tag, the dash speaks its first sentence too, so the reply decides.
        owned = [(at, dash_lines[at]) for at in stopped]
        dash_lines = {at: end for at, end in dash_lines.items() if at not in stopped}
        undecided = [at for at in undecided if at not in stopped]
    credits = [at for at, end in dash_lines.items()
               if (readings[at][4] and len(readings[at][0]) == 1
                   and readings[at][0][0][0] == "SPOKEN" and not is_quote_alone(at))
               and at not in wrapped_narr
               and _is_credit_line(text, at + 1, end, readings[at][4], allow_open_end=allow_open_end)]

    def has_marks_outside(ranges):
        cursor = single_idx = 0
        for start, end in [*sorted(ranges), (len(text), len(text))]:
            if any(mark in text[cursor:start] for mark in QUOTE_MARKS):
                return True
            while single_idx < len(single_spans) and single_spans[single_idx][3] <= cursor:
                single_idx += 1
            if single_idx < len(single_spans) and cursor <= single_spans[single_idx][0] < start:
                return True
            cursor = max(cursor, end)
        return False

    outside = has_marks_outside([*dash_lines.items(), *wrapped])
    quoted = [at for at, end in dash_lines.items()
              if readings[at][4] or (readings[at][4] is None and readings[at][2] is not None)
              or any(mark in _PAIRED_QUOTE_CHARS for mark in text[at:end])]
    proven = {at for at in dash_lines if at not in wrapped_narr and is_tagged(at)}
    if (outside or credits or wrapped_narr) and not (quoted and proven):
        # The quotation marks decide (#3130). Where a nested quote
        # contradicts them, the reply does.
        undecided = ([] if all(is_quote_alone(at) for at in quoted)
                     else [at for at in dash_lines if not is_quote_alone(at)])
        settled = explicit_credits
        if (owned and not undecided
                and not has_marks_outside([*dash_lines.items(), *wrapped, *owned])):
            # Only the owned lines hold marks, and they are dash lines too. So nothing shows a book in quotation marks,
            # and a finished sentence beside them is speech (`—I stay.\n—He left. “Go!”—said Paul.`, #4311).
            # Single marks alone leave the plain lines to the reply (#4311).
            settled = ({at for at in dash_lines if is_finished_speech(at)}
                       if any(mark in text for mark in QUOTE_MARKS) else set())
            undecided = [at for at, end in dash_lines.items() if at not in settled and not is_quote_alone(at)
                         and not _is_wrapped_narration_dash(text, at, end)]
            dash_lines = {at: get_turn_end(at) for at in dash_lines}
        readings = {at: readings[at] for at in settled}
        undecided = [at for at in undecided if at not in explicit_credits]
    elif outside:
        # Only a line with its own reporting clause outside nested quotes
        # is proven dialogue. Credits or untagged lines beside it defer.
        undecided = sorted({*undecided, *wrapped_narr,
                            *(at for at in dash_lines if at not in proven and at not in explicit_credits
                              and not is_quote_alone(at))})
        readings = {at: reading for at, reading in readings.items() if at in proven or at in explicit_credits}
    else:
        undecided = sorted({*undecided, *credits, *wrapped_narr})
    if lexical_singles:
        undecided = sorted({*undecided, *(at for at, span in lexical_singles.items() if span is None)})
    ranges = {}
    resumed = {}
    previous = (0, -2)
    for at in undecided:
        readings.pop(at, None)
        # A narrated row can cover adjacent lines.
        start = previous[0] if previous[1] + 1 == at else _get_wrapped_line_start(text, at)
        line_end = dash_lines.get(at, all_dash_lines[at])
        ranges[at] = previous = (start, reporting_starts.get(at, line_end))
        if at in clauses:
            ranges[at] = start, clauses[at][0]
            resumed[at] = [(clauses[at][1], line_end, False)]
    return readings, ranges, resumed, tagged
