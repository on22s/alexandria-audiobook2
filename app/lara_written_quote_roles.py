"""Tell a quoted title, label or written text from speech by the words around it.

Part of the roxy_auto_quote_roles split (#4403).
"""

import re
from english_noun_heads import HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS
from lazy_regex import lazy_compile
from review_script import normalize_text
from dialogue_spans import BLANK_LINE as _BLANK_LINE

from roxy_quote_vocabulary import (
    GROUNDED_AUTO_QUOTE_ROLES,
    _AUTO_BOUND_POLICIES,
    _AUTO_CLAUSE_SHAPED_BODY,
    _AUTO_LOCATION_PREP,
    _AUTO_MODIFIER,
    _AUTO_NP_WORD,
    _AUTO_PLACEMENT_PREP,
    _DISPLAYED_DETERMINERS,
    _INANIMATE_WRITTEN_SOURCE_NOUNS,
    _IRREGULAR_HUMAN_PLURALS,
    _LEXICAL_LABEL,
    _LEXICAL_LABEL_CONTEXT,
    _LOCAL_OBJECT_ANCHOR_NOUNS,
    _NON_LIVE_MODIFIERS,
    _PERSONAL_PRONOUN_SUBJECT,
    _PROPER_NAME_SUBJECT,
    _QUOTED_CLAUSE_END,
    _REPORTING_SUBJECT,
    _REPORTING_VERBS,
    _TAG_DOTTED_TITLE,
    _TAG_OTHER_TITLE,
)
from roxy_speaker_phrases import _is_valid_proper_name_words, _matches_noun_set
from roxy_quote_source_evidence import _is_positive_mixed_sibling_speaker

_DIALOGUE_QUOTE_PREFIX = lazy_compile(
    rf"\b{_REPORTING_VERBS}\b(?:\s+[\w’'-]+ly)?"
    rf"(?:\s+(?:the\s+)?{_LEXICAL_LABEL})?\s*(?:[,;:]\s*)?$", re.IGNORECASE)
_WRITTEN_MIMIC_PLURAL_NOUN = (
    r"(?:posters|signs|banners|headlines|placards|notices|"
    r"billboards|signboards|noticeboards|chalkboards|blackboards|whiteboards|"
    r"bulletin\s+boards|marquees|"
    r"leaflets|flyers|fliers|pamphlets|handbills|captions|labels|tags|plaques|"
    r"memos|bulletins|circulars|announcements|proclamations|edicts|decrees|"
    r"letters|notes|postcards|telegrams|scrolls|menus|brochures|catalogs|catalogues|"
    r"manuals|books|newspapers|magazines|journals|diaries|entries|"
    r"records|files|documents|reports|charts|maps|diagrams|"
    r"screens|displays|walls|cards|tickets|badges|stickers|articles|"
    r"inscriptions|engravings|murals|tombstones|gravestones|headstones|monuments|tablets|"
    r"(?:front|title|cover|book|printed|torn|yellowed)\s+pages)"
)
_WRITTEN_MIMIC_SINGULAR_NOUN = (
    r"(?:poster|sign|banner|headline|placard|notice|"
    r"billboard|signboard|noticeboard|chalkboard|blackboard|whiteboard|"
    r"bulletin\s+board|marquee|"
    r"leaflet|flyer|flier|pamphlet|handbill|caption|label|tag|plaque|"
    r"memo|bulletin|circular|announcement|proclamation|edict|decree|"
    r"letter|note|postcard|telegram|scroll|menu|brochure|catalog|catalogue|"
    r"manual|book|newspaper|magazine|journal|diary|entry|"
    r"record|file|document|report|chart|map|diagram|"
    r"(?:front|title|cover)\s+page|screen|display|"
    r"wall|card|ticket|badge|sticker|article|"
    r"inscription|engraving|mural|tombstone|gravestone|headstone|monument|tablet)"
)
_WRITTEN_MIMIC_DET = (
    r"(?i:the|a|an|this|that|these|those|each|every|its|their|our|one|another|"
    r"several|many|some|all|both|few|numerous|countless|various|other)"
)
_WRITTEN_MIMIC_ADJ = (
    r"(?:old|new|fresh|faded|fading|torn|weathered|peeling|yellowed|"
    r"crinkled|crumpled|folded|sealed|unopened|framed|laminated|glossy|"
    r"crisp|neat|bold|bright|dark|dim|dusty|dirty|clean|wet|damp|dry|"
    r"worn|ragged|tattered|stained|scratched|cracked|broken|"
    r"neon|glowing|flashing|blinking|lit|illuminated|hanging|"
    r"painted|printed|handwritten|typed|engraved|carved|etched|stenciled|"
    r"stamped|embossed|chalked|scrawled|"
    r"wooden|wood|brass|metal|iron|steel|tin|copper|gold|golden|silver|"
    r"stone|marble|granite|glass|paper|parchment|cardboard|plastic|"
    r"cloth|canvas|fabric|silk|linen|leather|brick|concrete|"
    r"large|small|big|little|tiny|huge|giant|enormous|massive|"
    r"tall|short|wide|narrow|long|broad|thin|thick|heavy|flat|square|round|"
    r"red|blue|green|yellow|white|black|gray|grey|brown|orange|purple|pink|"
    r"crimson|scarlet|pale|"
    r"front|back|title|cover|street|road|highway|wall|door|gate|window|"
    r"shop|store|storefront|hall|hallway|lobby|station|subway|platform|"
    r"alley|corner|fence|yard|warning|caution|danger|wanted|missing|"
    r"campaign|election|concert|theater|theatre|circus|advertising|promotional|"
    r"official|public|local|city|town|village|market|railway|airport|"
    r"hospital|museum|library|office|hotel|inn|tavern|pub|bar|cafe|restaurant)"
    r"\s+"
)
_WRITTEN_MIMIC_ABBREV_GUARD = (
    r"(?<!\b[A-Z])(?<!\b[A-Z][a-z])(?<!\b[A-Z][a-z]{2})"
    r"(?<!\b[A-Z][a-z]{3})(?<!\b[A-Z][a-z]{4})(?<!\b[A-Z][a-z]{5})"
)
# A line break, read from the first space of its run: each break of a long run would
# read the rest of the run again (#3926). The callers ask only if there is a match.
_SPACES_WITH_BREAK = r"(?<!\s)[^\S\n]*\n"
_WRITTEN_MIMIC_SENT_BOUNDARY = (
    rf"(?:^|(?:[!?]|{_SPACES_WITH_BREAK})\s*|{_WRITTEN_MIMIC_ABBREV_GUARD}\.\s+)"
)
_WRITTEN_MIMIC_CLAUSE_BOUNDARY = rf"(?:^|[.!?;,:]|{_SPACES_WITH_BREAK})\s*"
_WRITTEN_PREP_PHRASE = (
    r"(?:\s+(?:along|on|by|in|at|over|near|above|across|around|outside|inside|beside|behind|beneath|under|from|of|for)"
    r"(?:\s+[a-z’'-]+){1,4})?"
)
_MIMICRY_VERB_PHRASE = (
    r"(?:\s+[\w’'-]+ly)?"
    r"\s+(?i:repeated|echoed|mimicked)(?:\s+[\w’'-]+ly)?"
    r"(?:\s+(?i:(?:the\s+)?(?:words?|term|phrase)))?\s*(?:[,;:]\s*)?$"
)
_MIMICRY_PRONOUN_PREFIX = lazy_compile(rf"\b{_PERSONAL_PRONOUN_SUBJECT}{_MIMICRY_VERB_PHRASE}")
_MIMICRY_NAMED_PREFIX = lazy_compile(
    rf"{_WRITTEN_MIMIC_CLAUSE_BOUNDARY}(?!The\b|Each\b|Every\b|This\b|That\b|These\b|Those\b|His\b|Her\b|Their\b|Its\b|My\b|Our\b|Your\b|A\b|An\b)"
    rf"{_PROPER_NAME_SUBJECT}{_MIMICRY_VERB_PHRASE}")
_WRITTEN_MIMIC_PREFIX = lazy_compile(
    rf"(?:"
    rf"{_WRITTEN_MIMIC_SENT_BOUNDARY}"
    rf"(?:(?i:{_WRITTEN_MIMIC_PLURAL_NOUN})|"
    rf"(?i:{_WRITTEN_MIMIC_ADJ})(?:{_WRITTEN_MIMIC_ADJ})?{_WRITTEN_MIMIC_PLURAL_NOUN})|"
    rf"[;,:]\s+(?:{_WRITTEN_MIMIC_ADJ}){{0,2}}{_WRITTEN_MIMIC_PLURAL_NOUN}|"
    rf"{_WRITTEN_MIMIC_CLAUSE_BOUNDARY}"
    rf"(?:(?i:each|every)\s+page|"
    rf"{_WRITTEN_MIMIC_DET}\s+(?:{_WRITTEN_MIMIC_ADJ}){{0,2}}"
    rf"(?:{_WRITTEN_MIMIC_PLURAL_NOUN}|{_WRITTEN_MIMIC_SINGULAR_NOUN}))"
    rf")\b{_WRITTEN_PREP_PHRASE}{_MIMICRY_VERB_PHRASE}",
)
_ACTIVE_CALLED_QUOTE_PREFIX = lazy_compile(
    rf"\b(?:{_PERSONAL_PRONOUN_SUBJECT}|{_PROPER_NAME_SUBJECT})"
    r"(?:\s+[\w’'-]+ly)?\s+called\s*(?:[,;:]\s*)?$")
_CALLED_QUOTE_PREFIX = lazy_compile(r"\bcalled\s*(?:[,;:]\s*)?$", re.IGNORECASE)
_DIALOGUE_QUOTE_SUFFIX = lazy_compile(
    rf"^\s*(?:[,;:]\s*)?(?:{_REPORTING_SUBJECT}\s+"
    rf"(?:[\w’'-]+ly\s+)?(?i:{_REPORTING_VERBS})\b|"
    rf"(?i:{_REPORTING_VERBS})\s+{_REPORTING_SUBJECT}\b)")
_LEXICAL_RELATION_CONTEXT = lazy_compile(
    r"(?:\b(?:known|classified)\s+as|\breferred\s+to\s+as|"
    r"\b(?:rated|ranked)(?:\s+as)?|"
    r"\b(?:called|named)|\bmeans)"
    r"(?:\s+(?:a|an|the))?\s*$", re.IGNORECASE)
_LEXICAL_TITLE_CONTEXT = lazy_compile(
    r"\b(?:renamed|(?:is|was)\s+titled)(?:\s+(?:a|an|the))?\s*$", re.IGNORECASE)
_LEXICAL_USAGE_CONTEXT = lazy_compile(
    r"(?:\b(?:his|her|their)|\b(?:use|uses|using))"
    r"\s*$", re.IGNORECASE)
_LEXICAL_QUOTE_SUFFIX = lazy_compile(
    r"^[ \t]+(?:magic|skill|spell|ability|technique|concept)\b")
_TRAILING_QUOTE_PUNCT = lazy_compile(r"(?<![.!?…。！？,;:，、\s])[.!?…。！？,;:，、\s]+$")
_INTERNAL_SPEECH_BREAK = lazy_compile(r"[;!?！？…]\s+\S|\b[a-z]{2,}\.\s+\S+\s+\S")
_AUTO_CLAUSE_INTRODUCER = frozenset({
    "after", "against", "along", "although", "among", "and", "around", "as", "at", "because", "before", "behind",
    "below", "beneath", "beside", "between", "beyond", "but", "by", "despite", "during", "except", "for", "from",
    "if", "in", "inside", "into", "near", "nor", "of", "off", "on", "onto", "or", "outside", "over", "past",
    "since", "so", "than", "that", "then", "though", "through", "throughout", "till", "to", "toward", "towards",
    "under", "unless", "until", "upon", "via", "when", "where", "whereas", "which", "while", "who", "whom",
    "whose", "with", "within", "without", "yet",
})
_QUOTE_AFTER_HER = lazy_compile(r"(?<=[^\W\d_])\s+(?:her|HER)\s*$")
_NAMED_HER_LEAD = lazy_compile(r"\b(?:call|christen|dubb?|nam|nicknam|term)(?:e|es|s|ed|ing)?\s+her\s*$", re.I)
_HEARER_HER_LEAD = lazy_compile(
    r"\b(?:(?:(?:address|advis|answer|ask|assur|beg|begg|bid|bidd|caution|command|entreat|implor|inform|instruct|"
    r"order|promis|question|reassur|remind|tell|urg|warn)"
    r"(?:e|es|s|ed|ing)?|bade|told)|"
    r"(?:(?:answer|bark|bellow|call|confid|cr[iy]|exclaim|explain|growl|hiss|mumbl|murmur|mutter|plead|remark|"
    r"repl[iy]|respond|roar|say|scream|shout|shriek|snap|speak|stammer|talk|whisper|yell)(?:e|es|s|ed|ped|ing|ping)?|said|spoke)"
    rf"(?:\s+(?:{_AUTO_MODIFIER}|across|back|down|out|over|up)){{0,2}}\s+(?:at|to|towards?|unto)|"
    # `She answered with her “Never!”` names her own words.
    rf"(?:(?:plead|speak|talk)(?:s|ed|ing)?|spoke)(?:\s+{_AUTO_MODIFIER}){{0,2}}\s+with)\s+her\s*$", re.I)
_WORD_AFTER_HER_QUOTE = lazy_compile(
    rf"[^\S\n]*\n?[^\S\n]*-?(?:(?:{_AUTO_MODIFIER}|more|most|quite|rather|twice|very)\s+){{0,3}}"
    r"(?P<word>[^\W\d_]+(?:[’'-][^\W\d_]+)*)")
_NO_NOUN_AFTER_HER = _AUTO_CLAUSE_INTRODUCER | _DISPLAYED_DETERMINERS | frozenset({
    "all", "aloud", "each", "he", "here", "i", "instead", "it", "its", "just", "later", "more", "no", "not", "one",
    "she", "there", "they", "too", "twice", "we", "you",
})


def _has_internal_clause_break(quoted_text):
    stripped = _TRAILING_QUOTE_PUNCT.sub("", quoted_text)
    return bool(_INTERNAL_SPEECH_BREAK.search(stripped))


def _is_quote_addressed_to_her(prefix, body, suffix, *, needs_speech_verb=False):
    """True when `her` can hear the quote, and does not own its words or the noun after it (#4305).

    `He asked her “Where are you going?”` is speech. `Her “back-hair”`, `called her “Mouse!”`, and
    `gave him her “Are you sure?” look` are not. Without a speech verb, `turned to her “You should go.”` counts too,
    unless `needs_speech_verb`, for a caller that cannot leave a doubt to the model.
    """
    if not _QUOTE_AFTER_HER.search(prefix) or _NAMED_HER_LEAD.search(prefix):
        return False
    is_hearer = bool(_HEARER_HER_LEAD.search(prefix))
    if needs_speech_verb and not is_hearer:
        return False
    after = _WORD_AFTER_HER_QUOTE.match(suffix)
    word = after["word"] if after else ""
    if ((word[:1].islower() or word.isupper())
            and word.casefold() not in _NO_NOUN_AFTER_HER and not re.fullmatch(_AUTO_MODIFIER, word)
            and not (is_hearer and word.endswith("ing"))):
        return False
    words = re.findall(r"[^\W\d_]+", body)
    if not words:
        return False
    end = body.rstrip()[-1:]
    is_sentence = len(words) > 1 and _has_lowercase_content_word(body)
    if end in "!?！？":
        return is_hearer or is_sentence or len(words) == 1 and words[0][0].isupper()
    if words[0][0].islower():
        # `told her “no, only the old one,”` is a clause. `told her “secret”` can be a term.
        return is_hearer and bool(_AUTO_CLAUSE_SHAPED_BODY.search(_TRAILING_QUOTE_PUNCT.sub("", body)))
    if is_hearer:
        # A title has capitals throughout: `told her “The Tale of Peter Rabbit”`.
        return is_sentence or len(words) == 1 or len(words) == 2 and bool(_QUOTED_CLAUSE_END.search(body))
    return is_sentence and end in ".…—"


def _get_quote_role(prefix, quoted_text, suffix, *, title_context=True, allow_ambiguous=False):
    """Return a role only when grammar strongly identifies a lexical quote."""
    if allow_ambiguous and _has_internal_clause_break(quoted_text):
        prefix = _BLANK_LINE.split(prefix)[-1]
    if (_DIALOGUE_QUOTE_PREFIX.search(prefix) or
            (allow_ambiguous and _MIMICRY_PRONOUN_PREFIX.search(prefix)) or
            _ACTIVE_CALLED_QUOTE_PREFIX.search(prefix) or
            (_CALLED_QUOTE_PREFIX.search(prefix) and
             _QUOTED_CLAUSE_END.search(quoted_text)) or
            _DIALOGUE_QUOTE_SUFFIX.search(suffix)):
        return None
    if allow_ambiguous and _WRITTEN_MIMIC_PREFIX.search(prefix):
        return "LEXICAL_QUOTE"
    if allow_ambiguous and _MIMICRY_NAMED_PREFIX.search(prefix) and re.search(r"[!?！？]", quoted_text):
        return "AMBIGUOUS"
    if (_LEXICAL_RELATION_CONTEXT.search(prefix) or (title_context and _LEXICAL_TITLE_CONTEXT.search(prefix)) or
            _LEXICAL_LABEL_CONTEXT.search(prefix)):
        return "LEXICAL_QUOTE"
    if _LEXICAL_USAGE_CONTEXT.search(prefix):
        if not allow_ambiguous or not _has_internal_clause_break(quoted_text):
            return "LEXICAL_QUOTE"
        return "AMBIGUOUS"
    if (not _QUOTED_CLAUSE_END.search(quoted_text) and
            _LEXICAL_QUOTE_SUFFIX.search(suffix)):
        return "LEXICAL_QUOTE"
    return None


def classify_lexical_quote_regions(source_text, quote_analysis, *, title_context=True, earlier_reading=False):
    """Classify only strongly signalled quoted reference terms as narration.

    `earlier_reading` gives the reading from before #4305, which saved rows can have.
    """
    from roxy_quote_vocabulary import _SINGLE_QUOTE_OPEN_CLOSE

    from dataclasses import replace
    from sieg_chunk_analysis import as_chunk_analysis
    quote_analysis = as_chunk_analysis(quote_analysis)
    singles = quote_analysis.lexical_dash_singles
    if singles:
        if (quote_analysis.lexical_title_context is title_context
                and bool(quote_analysis.lexical_earlier_reading) is bool(earlier_reading)):
            return quote_analysis
        from roxy_system_quotes import _analyze_chunk_quotes
        quote_analysis = _analyze_chunk_quotes(
            source_text, dict(quote_analysis.chunk_quote_context, lexical_dash_singles=singles), False,
            quote_analysis.html_lines, quote_analysis.html_roles)
    regions = []
    # An opener without a closer is read once, to the end of its line. Each opener after it on that line has none either (#3926).
    quoted = [match for match in re.finditer(r'["“「『]([^"”」』\n]+)(["”」』])?', source_text) if match[2]]
    waiting = {}  # the words of a quote -> its places not yet passed, the first one last
    for match in reversed(quoted):
        waiting.setdefault(normalize_text(match.group(1)), []).append(match)
    # A tagged single and a later title can have identical words (#4525).
    # Only disambiguate words shared by the two families. In particular,
    # keep the saved order of quotes embedded in dash turns (#4466) and
    # every role of a reading that checks a saved cut or a saved row.
    source_regions = quote_analysis.region_rows()
    is_saved = "before_paragraph_join" in quote_analysis.chunk_quote_context
    shared = waiting.keys() & {
        normalize_text(source_text[start + 1:end])
        for start, end, _ in (() if is_saved else quote_analysis.outer_quote_pairs)
        if source_text[start] in _SINGLE_QUOTE_OPEN_CLOSE}
    positions = {}
    if shared:
        from roxy_quote_region_match import _iter_entry_places
        # Place narration too, so a mention cannot take the title's place.
        positions = {number: place for number, _, place in _iter_entry_places(source_text, source_regions) if place}
    if "" in shared:
        # The word placer has no place for a quoted ellipsis. Match literal
        # rows in order, including narration and its punctuation.
        cursor = 0
        for number, region in enumerate(source_regions, 1):
            body = region.get("text") or ""
            start = source_text.find(body, cursor) if body else -1
            if start >= 0:
                cursor = start + len(body)
                positions.setdefault(number, (start, cursor))
            elif number in positions:
                # The row of a speech leaves out the marks inside it, so go on behind the speech.
                first, last = positions[number]
                cursor = next((end for start, end, _ in quote_analysis.outer_quote_pairs if start < first < end), last)
    quote_cursor = 0
    for number, region in enumerate(source_regions, 1):
        updated = dict(region)
        # Its dash tag already fixes this occurrence. A later title can have the same words.
        if region.get("type") == "SPOKEN" and not updated.pop("dash_single", False):
            target = normalize_text(region.get("text") or "")
            places = waiting.get(target, [])
            position = positions.get(number) if target in shared else None
            while places and (places[-1].start() < quote_cursor or position and places[-1].end() <= position[0]):
                places.pop()
            if places and (not position or places[-1].start() < position[0] and position[1] < places[-1].end()):
                match = places.pop()
                prefix = source_text[max(0, match.start() - 100):match.start()]
                suffix = source_text[match.end():match.end() + 100]
                quote_role = _get_quote_role(prefix, match.group(1), suffix, title_context=title_context)
                if quote_role and (earlier_reading or not _is_quote_addressed_to_her(
                        prefix, match.group(1), suffix, needs_speech_verb=True)):
                    updated["type"] = "NARRATOR"
                    updated["quote_role"] = quote_role
                quote_cursor = match.end()
        regions.append(updated)
    result = replace(quote_analysis, regions=regions, lexical_title_context=title_context)
    if singles:
        result = replace(result, lexical_dash_singles=singles)
        if earlier_reading:
            result = replace(result, lexical_earlier_reading=True)
    if older := quote_analysis.older_tagged_single_regions:
        # Only Lexical treats a title as narration in the saved split.
        older_reading = classify_lexical_quote_regions(
            source_text, {"regions": older}, title_context=title_context, earlier_reading=earlier_reading)
        result = replace(result, older_quote_first_dash_regions=older_reading.regions)
    return result
_AUTO_LABEL_RELATION = lazy_compile(r"\b(?:marked|labelled|labeled|(?:the|a|an) (?:label|inscription|motto))\s+$", re.I)
_AUTO_WRITTEN_SUFFIX = lazy_compile(
    r"^\s+(?:was|is|had been)\s+(?:printed|painted|engraved|inscribed|written)\b", re.I)
_AUTO_REFERENCE_LEAD = lazy_compile(r"\b(?:about|under|beside|beneath|on)\s+$", re.I)
ATTACHED_AUTO_QUOTE_ROLES = "attached_v1"
GOVERNING_AUTO_QUOTE_ROLES = "governing_v1"
CLAUSE_AUTO_QUOTE_ROLES = "clause_v1"
READING_AUTO_QUOTE_ROLES = "reading_v1"
_AUTO_READING_POLICIES = (*_AUTO_BOUND_POLICIES, READING_AUTO_QUOTE_ROLES)
_AUTO_CLAUSE_POLICIES = (*_AUTO_READING_POLICIES, CLAUSE_AUTO_QUOTE_ROLES)


def is_attached_auto_quote_policy(policy):
    return policy in (*_AUTO_CLAUSE_POLICIES, GOVERNING_AUTO_QUOTE_ROLES, ATTACHED_AUTO_QUOTE_ROLES)
_AUTO_DISPLAY_DETERMINER = r"(?:the|an?|this|that|my|your|his|her|our|their|[\w’'-]+[’']s)"
_AUTO_DISPLAY_SUBJECT = (
    rf"{_AUTO_DISPLAY_DETERMINER}\s+"
    r"(?:(?!(?:beside|on|in|at|near|under|behind|by|of|with|the|an?)\b)[\w’'-]+\s+){0,4}"
    r"(?P<head>[^\W\d_]+)"
    r"(?:\s+(?:on|at|in|by|near|beside|above|under)\s+(?:the|an?)\s+"
    r"(?:[\w’'-]+\s+){0,2}[\w’'-]+)?")
_AUTO_DISPLAY_VERB = r"(?:reads?|bore|display(?:ed|s)|show(?:ed|s)|listed)"
_AUTO_DISPLAY_LEAD = lazy_compile(
    rf"(?:^|[.!?;,:])\s*{_AUTO_DISPLAY_SUBJECT}\s+{_AUTO_DISPLAY_VERB}\s*(?:[:,=]\s*)?$", re.I)
_AUTO_DISPLAY_TAIL = lazy_compile(
    rf"^\s*(?:,\s*)?{_AUTO_DISPLAY_SUBJECT}\s+{_AUTO_DISPLAY_VERB}(?=\s*[.!?;]|\s*$)", re.I)
_AUTO_NOUN_HEAD = lazy_compile(r"^[ \t]+(?:[a-z]|[A-Z]{2,}\b)")
_AUTO_TERM_PREDICATE = lazy_compile(r"^\s+(?:was|is|means|meant|needed|needs)\b", re.I)
_AUTO_ADVERBS = rf"(?:\s+{_AUTO_MODIFIER}){{0,2}}"
_AUTO_NOMINAL = rf"(?:{_AUTO_NP_WORD}\s+){{0,3}}?{_AUTO_NP_WORD}"
# A following personal subject can start its own clause ("of polished brass
# she read"). Consume the head and lower-case common words in its attachment.
_AUTO_COMMON_WORD = rf"(?!(?i:he|she|they|we|you|i|it|who|which|that)\b){_AUTO_NP_WORD}"
_AUTO_WRITTEN_DOCUMENT = (
    r"(?:letter|missive|epistle|dispatch|document|memo|diary|journal|manuscript|inventory)"
)
_AUTO_RECIPIENT_PRONOUN = r"(?:me|him|her|us|them|you)"
_AUTO_PROPER_NAME_WORD = r"(?-i:[A-Z][a-zà-öø-ÿ]*(?:[’'-][A-Z])?[a-zà-öø-ÿ]+)"
_AUTO_PROPER_HONORIFIC = rf"(?:{_TAG_DOTTED_TITLE}|{_TAG_OTHER_TITLE})"
_AUTO_HONORIFIC_NAME = rf"{_AUTO_PROPER_HONORIFIC}\s+{_AUTO_PROPER_NAME_WORD}(?:\s+{_AUTO_PROPER_NAME_WORD})?"
_AUTO_PROPER_RECIPIENT = (
    rf"(?:{_AUTO_PROPER_HONORIFIC}\s+)?{_AUTO_PROPER_NAME_WORD}(?:\s+{_AUTO_PROPER_NAME_WORD}){{0,2}}"
)
_AUTO_GROUNDED_SUBJECT = (
    rf"(?:(?:and|then|so)\s+)?(?:{_PERSONAL_PRONOUN_SUBJECT}|{_AUTO_HONORIFIC_NAME})"
)
_AUTO_DETERMINED_NP = rf"{_AUTO_DISPLAY_DETERMINER}\s+(?:{_AUTO_COMMON_WORD}\s+){{0,1}}{_AUTO_COMMON_WORD}"
_AUTO_DOC_SUBJECT_PREFIX = (
    rf"(?:{_AUTO_DISPLAY_DETERMINER}|{_AUTO_PROPER_RECIPIENT}[’']s)"
)
_AUTO_DOC_PREP_PHRASE = (
    rf"(?:(?:from|to)\s+(?:{_AUTO_RECIPIENT_PRONOUN}|{_AUTO_DETERMINED_NP}|{_AUTO_PROPER_RECIPIENT})|"
    rf"of\s+(?:{_AUTO_DETERMINED_NP}|{_AUTO_PROPER_RECIPIENT}))"
)
_AUTO_DOC_MODIFIER = rf"(?![\w’'-]+(?:ing|ed)\b){_AUTO_COMMON_WORD}"
_AUTO_READ_DOC_NOUN = rf"(?:{_AUTO_WRITTEN_DOCUMENT}|decree|note|scroll|paper|message)"
_AUTO_READ_LEAD = lazy_compile(
    rf"(?:{_AUTO_GROUNDED_SUBJECT}|"
    rf"{_AUTO_DOC_SUBJECT_PREFIX}\s+(?:{_AUTO_DOC_MODIFIER}\s+)?{_AUTO_READ_DOC_NOUN})\s+"
    rf"reads?(?:,?\s+(?:as\s+follows|thus))?",
    re.I,
)
_AUTO_READ_IN_DOC_LEAD = lazy_compile(
    rf"(?:(?:(?:and|then|so)\s+)?(?:this|that)\s+(?:is|was)\s+what\s+"
    rf"(?:{_PERSONAL_PRONOUN_SUBJECT}|{_AUTO_PROPER_RECIPIENT})|{_AUTO_GROUNDED_SUBJECT})\s+"
    rf"read\s+in\s+{_AUTO_DOC_SUBJECT_PREFIX}\s+{_AUTO_WRITTEN_DOCUMENT}",
    re.I,
)
_AUTO_WROTE_LEAD = lazy_compile(
    rf"(?:{_AUTO_GROUNDED_SUBJECT}|"
    rf"{_AUTO_DOC_SUBJECT_PREFIX}\s+[\w’'-]+,\s*[^.!?;:\n]{{1,40}},)\s+"
    rf"wrote\s+(?:to\s+)?(?:{_AUTO_RECIPIENT_PRONOUN}|{_AUTO_PROPER_RECIPIENT})",
    re.I,
)
_AUTO_LETTER_DOC_LEAD = lazy_compile(
    rf"{_AUTO_DOC_SUBJECT_PREFIX}\s+"
    rf"(?:{_AUTO_DOC_MODIFIER}\s+){{0,1}}{_AUTO_WRITTEN_DOCUMENT}"
    rf"(?:\s+{_AUTO_DOC_PREP_PHRASE})?"
    rf"(?:\s+(?:ran\s+thus|stated|began|(?:is|was)\s+(?:this|as\s+follows))|"
    rf"\s+[^.!?;:,\n]{{1,40}},\s*and\s+(?:is|was)(?:,\s*word\s+for\s+word,)?\s+as\s+follows)",
    re.I,
)


def _get_last_auto_sentence(prefix):
    stripped = prefix.rstrip()
    if not stripped.endswith(":"):
        return ""
    return " ".join(_BLANK_LINE.split(stripped)[-1][:-1].split())


def _is_auto_letter_lead(prefix):
    sentence = _get_last_auto_sentence(prefix)
    if not sentence:
        return False
    return bool(
        _AUTO_READ_LEAD.fullmatch(sentence)
        or _AUTO_READ_IN_DOC_LEAD.fullmatch(sentence)
        or _AUTO_WROTE_LEAD.fullmatch(sentence)
        or _AUTO_LETTER_DOC_LEAD.fullmatch(sentence)
    )


def _get_auto_location_pattern(nominal, prepositions):
    return (rf"(?i:{prepositions})\s+(?:(?i:the|an?|his|her|their|our)\s+{nominal}|"
            r"(?i:above|below|outside|inside|upstairs|downstairs|behind|within))")


_AUTO_LOCATION = _get_auto_location_pattern(_AUTO_NOMINAL, _AUTO_LOCATION_PREP)
_AUTO_COMMON_NOMINAL = rf"{_AUTO_COMMON_WORD}(?:\s+(?=(?-i:[a-z])){_AUTO_COMMON_WORD}){{0,3}}?"
_AUTO_QUALIFIED_LOCATION = (rf"(?:(?i:right|just|directly|immediately)\s+)?"
                            rf"{_get_auto_location_pattern(_AUTO_COMMON_NOMINAL, _AUTO_PLACEMENT_PREP)}")
_AUTO_OF_PHRASE = rf"(?i:of)\s+(?:(?i:the|an?)\s+)?{_AUTO_COMMON_NOMINAL}"
_AUTO_SUBJECT_ATTACHMENT = rf"(?:\s+{_AUTO_OF_PHRASE})?(?:\s+{_AUTO_QUALIFIED_LOCATION})?"


def _compile_auto_display_clauses(attachment):
    clause = (
        rf"{_AUTO_DISPLAY_DETERMINER}\s+(?P<noun>{_AUTO_NOMINAL})"
        rf"{attachment}{_AUTO_ADVERBS}"
        rf"(?:\s+(?:flashed|blinked|lit\s+up)\s+and{_AUTO_ADVERBS})?\s+(?P<verb>{_AUTO_DISPLAY_VERB})")
    return (lazy_compile(rf"(?:^|[.!?;,:])\s*{clause}\s*(?:[:,=]\s*)?$", re.I),
            lazy_compile(rf"^\s*(?:,\s*)?{clause}(?=\s*[.!?;]|\s*$)", re.I))


_AUTO_DISPLAY_CLAUSES = {
    GROUNDED_AUTO_QUOTE_ROLES: (_AUTO_DISPLAY_LEAD, _AUTO_DISPLAY_TAIL),
    ATTACHED_AUTO_QUOTE_ROLES: _compile_auto_display_clauses(rf"(?:\s+{_AUTO_LOCATION})?"),
    GOVERNING_AUTO_QUOTE_ROLES: _compile_auto_display_clauses(_AUTO_SUBJECT_ATTACHMENT),
}
_AUTO_TERM_SUBJECT = lazy_compile(rf"\b(?:{_LEXICAL_LABEL}|phrase|expression|name|slogan|sentence)\s+$", re.I)
_AUTO_AUDIBLE_PREDICATE = lazy_compile(
    rf"^\s*(?:{_AUTO_MODIFIER}\s+){{0,2}}(?:(?:rang|rings?)\s+(?:out|through|across|in)|"
    r"echo(?:ed|es)?|resound(?:ed|s)?|reverberat(?:ed|es?)|"
    r"(?:was|could be)\s+(?:heard|overheard|shouted|whispered|uttered))\b", re.I)
_AUTO_BOUND_AUDIBLE_PREDICATE = lazy_compile(
    rf"^\s*(?:{_AUTO_MODIFIER}\s+){{0,2}}(?:(?:rang|rings?)\s+(?:out|through|across|in|around|round|along|"
    r"down|up|from|beyond|outside|inside|over|under|by|near|beside|past|off|into|to|against|between)|"
    r"echo(?:ed|es)?|resound(?:ed|s)?|reverberat(?:ed|es?)|"
    r"(?:was|could be)\s+(?:heard|overheard|shouted|whispered|uttered))\b", re.I)

_AUTO_VOCAL_SOURCES = frozenset({
    "mouth", "lips", "throat", "voice", "voices", "loudspeaker", "intercom", "radio", "recording",
})


def _get_auto_origin_role(match, policy):
    # Resolve the source NP itself. Words beyond its first preposition may
    # describe a different referent ("the notice beside her mouth").
    words = match["source"].split()
    head = words[-1].casefold()
    if (head in _AUTO_VOCAL_SOURCES
            or (policy in (*_AUTO_CLAUSE_POLICIES, GOVERNING_AUTO_QUOTE_ROLES)
                and _matches_noun_set(head, _AUTO_VOCAL_SOURCES))
            or head in _IRREGULAR_HUMAN_PLURALS or _matches_noun_set(head, _HUMAN_ROLE_NOUNS)
            or _is_positive_mixed_sibling_speaker(words, "", is_physical_vocal_verb=True,
                                                  has_human_voice_manner=False)):
        return "SPOKEN"
    if head in _INANIMATE_WRITTEN_SOURCE_NOUNS:
        return "NARRATOR"
    return None


def _is_auto_written_quote(prefix, suffix, has_next, policy):
    lead, tail = _AUTO_DISPLAY_CLAUSES[policy]
    display = lead.search(prefix)
    if not display and not (has_next and lead.fullmatch(suffix.strip())):
        display = tail.match(suffix)
    if display:
        head = display["head"] if policy == GROUNDED_AUTO_QUOTE_ROLES else display["noun"].split()[-1]
        head = head.casefold()
        return (head in _INANIMATE_WRITTEN_SOURCE_NOUNS
                or (policy == GOVERNING_AUTO_QUOTE_ROLES and display["verb"].casefold().startswith("display")
                    and _matches_noun_set(head, _LOCAL_OBJECT_ANCHOR_NOUNS)))
    return False


def _is_auto_reporting_subject(match, *, attached):
    if name := match.groupdict().get("proper_name"):
        return _is_valid_proper_name_words(name.split())
    subject = match["subject"] or match["inverted"]
    words = subject.split()
    return ((attached and words[-1].casefold() in {"voice", "voices"}
             and not _NON_LIVE_MODIFIERS.intersection(w.casefold() for w in words[:-1]))
            or words[0].casefold() in {"who", "you", "we"}
            or _is_positive_mixed_sibling_speaker(words, "", is_physical_vocal_verb=True,
                                                  has_human_voice_manner=False))


_AUTO_ARTICLE_CLAUSE_SUFFIX = lazy_compile(r"^[ \t]+(?:which|that|being)\b", re.I)
_AUTO_SPEECH_STRUCTURE_BODY = lazy_compile(
    r"[!?！？]\s+\S"
    r"|,\s*(?:my\s+(?:love|dear|friend|darling)|sir|madam|ma[’']am|miss)\b",
    re.I,
)
_AUTO_TITLE_MINOR_WORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "by", "for", "and", "or", "but", "nor", "with", "from",
})


def _has_auto_speech_structure(body):
    # Title-case song/show titles ("Oh! Calcutta!", "Yes, Sir",
    # "Yes! We Have No Bananas") have no lowercase content words.
    return bool(_AUTO_SPEECH_STRUCTURE_BODY.search(body)) and _has_lowercase_content_word(body)


def _has_lowercase_content_word(body):
    return any(
        word[0].islower() and word not in _AUTO_TITLE_MINOR_WORDS
        for word in re.findall(r"(?<!\w)['’]n['’](?!\w)|[^\W\d_]+(?:['’][^\W\d_]+)*", body)
    )
