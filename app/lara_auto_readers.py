"""Find who reads a quotation, and what else in the text confirms or rules out a voice.

Part of the roxy_auto_quote_roles split (#4403).
"""

import re
from typing import NamedTuple
from english_noun_heads import (
    HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS,
    get_canonical_noun_head as _canonical_role_stem,
)
from lazy_regex import lazy_compile

from roxy_quote_vocabulary import (
    ASIDE_SPAN_AUTO_QUOTE_ROLES,
    ASSERTION_AUTO_QUOTE_ROLES,
    CONTEXT_AUTO_QUOTE_ROLES,
    DEVICE_AUTO_QUOTE_ROLES,
    EVENT_AUTO_QUOTE_ROLES,
    MAIN_CLAUSE_AUTO_QUOTE_ROLES,
    SCOPED_AUTO_QUOTE_ROLES,
    TIME_AUTO_QUOTE_ROLES,
    UTTERANCE_AUTO_QUOTE_ROLES,
    _AUTO_BOUND_POLICIES,
    _AUTO_CLAUSE_PREPS,
    _AUTO_DETERMINER,
    _AUTO_MODIFIER,
    _AUTO_ORDERED_POLICIES,
    _AUTO_READER_EVENT_POLICIES,
    _INANIMATE_WRITTEN_SOURCE_NOUNS,
    _LOCAL_OBJECT_ANCHOR_NOUNS,
    _NUMBER_WORDS,
)
from roxy_speaker_phrases import (
    _is_plural_human_form,
    _is_valid_proper_name_words,
    _matches_noun_set,
)
from lara_written_quote_roles import READING_AUTO_QUOTE_ROLES, _AUTO_READING_POLICIES
from lara_auto_reading_grammar import (
    _AUTO_BOUND_FINITE,
    _AUTO_BOUND_PREPS,
    _AUTO_BOUND_SILENT_MANNER,
    _AUTO_CLAUSE_WORD,
    _AUTO_COMPOUND_SPATIAL_PREPS,
    _AUTO_DISTINCT_READER,
    _AUTO_READING_CONTENT,
    _AUTO_READING_COUNT,
    _AUTO_READING_HEAD,
    _AUTO_READING_PREPS,
    _AUTO_REPORTING_CLAUSES,
    _AUTO_SILENT_MANNER,
    _AUTO_SPATIAL_MODIFIER,
)

_AUTO_COLLECTIVE_HEADS = frozenset({"board", "court", "panel", "press"})
_AUTO_MATERIALS = frozenset({"brass", "bronze", "copper", "iron", "metal", "steel", "stone", "wood", "wooden"})
_AUTO_VOICE_SUBJECT = lazy_compile(
    rf"^\s*(?P<owner>their|{'|'.join(sorted(_NUMBER_WORDS))})\s+voices\s+"
    rf"(?:{_AUTO_MODIFIER}\s+){{0,2}}(?:crackl(?:e|ed)|echo(?:ed)?|rang|resound(?:ed)?|reverberat(?:e|ed))\b", re.I)


_AUTO_DISPLAY_MATERIALS = _AUTO_MATERIALS | frozenset({
    "aluminum", "aluminium", "birch", "cardboard", "cedar", "chalk", "cherry", "cork", "glass",
    "mahogany", "maple", "marble", "oak", "pine", "plastic", "plywood", "slate", "teak", "walnut",
})
_AUTO_DISPLAY_MODIFIERS = {"notice", "bulletin", "message", "display", "information", "sign", "score"}
_AUTO_BOUND_DISPLAY_MODIFIERS = _AUTO_DISPLAY_MODIFIERS | frozenset({
    "warning", "announcement", "directory", "schedule", "timetable", "menu", "posting",
})
_AUTO_READER_NOUNS = _HUMAN_ROLE_NOUNS | {"reader", "member", "examiner", "governor", "director", "trustee", "delegate"}
_AUTO_GROUP_READERS = _AUTO_COLLECTIVE_HEADS | {"assembly", "committee", "council", "jury", "team", "choir", "they", "we"}
_AUTO_BOUND_READER_NOUNS = _AUTO_READER_NOUNS | frozenset({
    "actor", "actress", "alderman", "auditor", "author", "candidate", "captain", "chair",
    "chairman", "chairwoman", "councillor", "councilor", "dancer", "dean", "elder", "envoy",
    "fellow", "guide", "herald", "host", "jurist", "leader", "listener", "marshal", "master",
    "messenger", "minister", "moderator", "monitor", "narrator", "observer", "official",
    "onlooker", "panelist", "participant", "performer", "player", "poet", "preacher",
    "president", "proctor", "rector", "referee", "representative", "reviewer", "secretary",
    "senator", "sentinel", "speaker", "supervisor", "traveler", "traveller", "umpire",
    "viewer", "volunteer", "voter", "writer", "youth",
})
_AUTO_BOUND_GROUP_READERS = _AUTO_GROUP_READERS | frozenset({
    "audience", "band", "cast", "chorus", "class", "clergy", "club", "company", "congregation",
    "couple", "crew", "crowd", "ensemble", "everybody", "everyone", "faculty", "family",
    "fellowship", "group", "guild", "orchestra", "others", "pair", "party", "quartet", "quorum",
    "senate", "squad", "staff", "synod", "trio", "troupe", "troop", "union", "vestry", "voices",
    "them", "their", "us", "our",
})
_AUTO_BOUND_ALL_READER_WORDS = _AUTO_BOUND_READER_NOUNS | _AUTO_BOUND_GROUP_READERS
_AUTO_VOICE_CONFIRMATION = lazy_compile(
    rf"^\s*(?P<owner>their|{'|'.join(sorted(_NUMBER_WORDS))})\s+voices\s+"
    rf"(?:{_AUTO_MODIFIER}\s+){{0,2}}"
    rf"(?:(?:were|are)\s+(?:{_AUTO_MODIFIER}\s+)?audible|(?:could|can)\s+(?:{_AUTO_MODIFIER}\s+)?be\s+heard|"
    r"carr(?:y|ied)|travel(?:led|ed)?|crackl(?:e|ed)|echo(?:ed)?|rang(?:\s+out)?|resound(?:ed)?|reverberat(?:e|ed))"
    rf"(?:\s+{_AUTO_MODIFIER}){{0,2}}(?=\s*(?:[.!?;]|$)|\s+(?:{_AUTO_CLAUSE_PREPS}|beyond)\b)", re.I)
_AUTO_SEPARATE_TIME = lazy_compile(r"\b(?:later|afterwards?|subsequently|eventually|previously|earlier|then|the next (?:day|morning|evening))\b", re.I)
_AUTO_BOUND_SEPARATE_TIME = lazy_compile(
    r"\b(?:later|afterwards?|subsequently|eventually|previously|earlier|then|"
    r"(?:the\s+(?:next|following)|that|all)\s+(?:day|morning|afternoon|evening|night|week)|"
    r"(?:in\s+the\s+(?:morning|afternoon|evening)|at\s+(?:dawn|dusk|noon|midnight|night|vespers|matins)))\b", re.I)
_AUTO_SILENCE_CONFIRMATION = lazy_compile(
    r"^\s*(?:they|(?:each|every)\s+(?:member|reader)|(?:all|the)\s+members)\s+"
    r"(?:(?:kept|remained|stayed|were|was)\s+(?:entirely\s+)?silent|"
    rf"read\s+(?:{_AUTO_SILENT_MANNER})|(?:did\s+not|didn['’]t)\s+(?:speak|utter\s+a\s+word))"
    r"(?=\s*(?:$|,)|\s+(?:during|throughout|while|as)\b)", re.I)

_AUTO_POS_VOICE_ADV = r"(?!(?:not|never|only|later|earlier|previously|eventually|subsequently|afterwards?|then)\b)[\w’'-]+ly"
_AUTO_VOICE_ACTION = (
    rf"(?:{_AUTO_POS_VOICE_ADV}\s+){{0,2}}"
    rf"(?:(?:were|are)\s+(?:{_AUTO_POS_VOICE_ADV}\s+)?audible|"
    rf"(?:could|can)\s+(?:{_AUTO_POS_VOICE_ADV}\s+)?be\s+heard|"
    rf"carr(?:y|ied)(?:\s+{_AUTO_READING_CONTENT})?|"
    r"travel(?:led|ed)?|crackl(?:e|ed)|echo(?:ed)?|rang(?:\s+out)?|resound(?:ed)?|reverberat(?:e|ed))\b"
)
_AUTO_SILENCE_ACTION = (
    r"(?:(?:kept|remained|stayed|were|was)\s+(?:(?:entirely|completely|totally|strictly|utterly|wholly|perfectly|absolutely)\s+)?silent|"
    rf"read(?:\s+{_AUTO_READING_CONTENT})?\s+(?:{_AUTO_BOUND_SILENT_MANNER})|"
    r"(?:did\s+not|didn['’]t)\s+(?:speak|say\s+a\s+word|utter\s+a\s+word|make\s+a\s+sound)|"
    r"made\s+no\s+sound|said\s+nothing|uttered\s+(?:nothing|no\s+word|not\s+a\s+word))\b"
)
_AUTO_NEG_SILENCE_ACTION = (
    r"(?:spoke|uttered\s+a\s+word|said\s+a\s+word|made\s+a\s+sound)\b"
)
_AUTO_BOUND_VOICE_CONFIRM = lazy_compile(
    rf"^\s*(?:(?P<pron>their)\s+(?:own\s+)?voices|"
    rf"(?:(?:all|the)\s+)?(?P<num>{'|'.join(sorted(_NUMBER_WORDS))})\s+voices|"
    rf"(?:(?:all\s+)?the\s+)?(?:(?P<owner_head>[\w’'-]+)\s+of\s+(?:the\s+)?)?"
    rf"(?P<owner_noun>[\w’'-]+?)(?:[’']s|[’'])\s+(?:own\s+)?voices|"
    rf"(?:the\s+)?voices\s+of\s+(?:(?:all\s+)?the\s+)?(?P<owner_of>[\w’'-]+))\s+"
    + _AUTO_VOICE_ACTION, re.I)
_AUTO_BOUND_SILENCE_CONFIRM = lazy_compile(
    r"^\s*(?:(?P<pron>they)|"
    r"(?:each|every|all)\s+of\s+(?:the\s+)?(?P<owner_part>[\w’'-]+)|"
    r"(?:each|every)\s+(?:single\s+)?(?P<owner_each>[\w’'-]+)(?:\s+(?:member|reader))?|"
    r"(?:all\s+(?:the\s+)?|the\s+)(?P<owner_group>[\w’'-]+)(?:\s+themselves)?)\s+"
    + _AUTO_SILENCE_ACTION, re.I)
_AUTO_BOUND_NEG_SILENCE_CONFIRM = lazy_compile(
    r"^\s*(?:(?:none|neither)\s+of\s+(?:(?P<pron>them)|(?:the\s+)?(?P<owner_of>[\w’'-]+))|"
    r"(?:no|neither|not\s+(?:a(?:\s+single)?|one))\s+(?P<owner_no>[\w’'-]+))\s+"
    + _AUTO_NEG_SILENCE_ACTION, re.I)
_AUTO_EVENT_OR_TIME_NOUNS = frozenset({
    "hymn", "song", "anthem", "psalm", "carol", "ballad", "aria", "melody", "tune", "verse",
    "chant", "liturgy", "prayer", "sermon", "homily", "service", "mass", "vespers", "matins",
    "rehearsal", "practice", "performance", "concert", "recital", "ceremony", "funeral",
    "wedding", "meeting", "session", "hearing", "trial", "debate", "argument", "discussion",
    "conversation", "talk", "speech", "address", "lecture", "toast", "dinner", "supper",
    "breakfast", "lunch", "banquet", "feast", "meal", "party", "reception", "gathering",
    "walk", "ride", "journey", "trip", "march", "procession", "morning", "afternoon",
    "evening", "night", "dawn", "dusk", "noon", "midnight", "day", "week", "hour", "minute",
    "moment", "laughter", "applause", "singing", "chanting", "cheering", "shouting", "music",
    "play", "act", "scene", "show", "game", "match", "race", "break", "intermission", "pause",
    "recess", "chorus", "closing",
})
_AUTO_CONFIRM_ADV = lazy_compile(
    rf"^(?:{_AUTO_POS_VOICE_ADV}|together|in\s+(?:unison|chorus|silence)|without\s+a\s+sound)\b", re.I)
_AUTO_CONFIRM_LOC_PREPS = (
    rf"(?:{_AUTO_COMPOUND_SPATIAL_PREPS}|{_AUTO_READING_PREPS}|"
    r"around|round|along|among|amongst|amid|amidst|off|onto|upon|toward|towards|up|down)"
)
_AUTO_CONFIRM_LOC_WORD = rf"(?!(?i:{_AUTO_CONFIRM_LOC_PREPS}|between|while|when|as|during|throughout|and|but|or|for|before|after|until|about)\b){_AUTO_CLAUSE_WORD}"
_AUTO_CONFIRM_LOC_NP = rf"(?:the|an?|this|that|these|those|my|your|his|her|our|their|[\w’'-]+[’']s)\s+{_AUTO_CONFIRM_LOC_WORD}(?:\s+{_AUTO_CONFIRM_LOC_WORD}){{0,3}}"


def _compile_auto_confirmation_location(nominal):
    return lazy_compile(
        rf"^(?:{_AUTO_SPATIAL_MODIFIER}\s+){{0,2}}"
        rf"(?:between\s+{nominal}\s+and\s+{nominal}|"
        rf"{_AUTO_CONFIRM_LOC_PREPS}\s+(?:{nominal}(?:\s+of\s+{nominal})?|"
        r"him|her|them|it|us|me|above|below|outside|inside|upstairs|downstairs|behind|within)|"
        r"above|below|outside|inside|overhead|nearby)\b", re.I)


_AUTO_CONFIRM_LOCATION = _compile_auto_confirmation_location(_AUTO_CONFIRM_LOC_NP)
# "the winding corridor" has a nominal head; "the foyer counting coins"
# can introduce a different act after that head.
_AUTO_READING_LOC_WORD = rf"(?!(?:[a-z]{{3,}}ing|later|earlier|then|afterwards?)\b){_AUTO_CONFIRM_LOC_WORD}"
_AUTO_READING_LOCATION = _compile_auto_confirmation_location(
    rf"{_AUTO_DETERMINER}\s+{_AUTO_CONFIRM_LOC_WORD}(?:\s+{_AUTO_READING_LOC_WORD}){{0,3}}")
# An -ing compound can follow prenominal adjectives. Once a noun head
# intervenes, leave a trailing participial event for the remainder check.
_AUTO_LOCATION_ADJECTIVE = (
    r"(?:big|small|large|little|long|short|tall|low|high|wide|narrow|deep|shallow|"
    r"new|old|ancient|empty|open|closed|wooden|metal|stone|main|upper|lower|"
    r"north(?:ern)?|south(?:ern)?|east(?:ern)?|west(?:ern)?|first|last|red|green|blue|black|white|gray|grey|painted|polished|[a-z]+ly)"
)
_AUTO_ADJACENT_LOCATION = _compile_auto_confirmation_location(
    rf"{_AUTO_DETERMINER}\s+(?:(?:{_AUTO_LOCATION_ADJECTIVE}\s+){{1,3}}[a-z]+ing\s+{_AUTO_READING_LOC_WORD}|"
    rf"{_AUTO_CONFIRM_LOC_WORD}(?:\s+{_AUTO_READING_LOC_WORD}){{0,3}})")
_AUTO_CONFIRM_READING_PP = lazy_compile(
    r"^(?:during|throughout)\s+(?:the|this|that)\s+(?:reading|announcement|warning|notice|passage)\b", re.I)

def _compile_auto_reading_subordinate(subject):
    return lazy_compile(
        r"^(?:,\s*)?(?:while|as|when)\s+"
        rf"(?:(?P<sub_subj>{subject})\s+reads?|reading)"
        rf"(?:\s+(?:through|over|out))?(?:\s+{_AUTO_READING_CONTENT})?"
        r"(?:\s+(?:together|aloud|silently|in\s+unison|in\s+silence|slowly|carefully|quietly|softly|clearly))?\b", re.I)


_AUTO_CONFIRM_READING_SUB = _compile_auto_reading_subordinate(r"they|(?:the\s+)?[\w’'-]+")
_AUTO_CONFIRM_FOLLOWUP = lazy_compile(
    r"(?:^|\s+)and\s+(?:then\s+)?(?:fell\s+silent|stopped|faded(?:\s+away)?|died\s+away|"
    r"(?:marked|signed|noted|initialed|initialled|folded|lowered|closed|filed|passed|returned|checked)\b[^;!?]*)$", re.I)
_AUTO_COORDINATED_PAIR = lazy_compile(
    r"\b(?:(?:the|an?|this|that|my|your|his|her|our|their)\s+)?(?P<a>[\w’'-]+)\s+and\s+"
    r"(?:(?:the|an?|this|that|my|your|his|her|our|their)\s+)?(?P<b>[\w’'-]+)\b", re.I)
_AUTO_OTHER_RIVAL = lazy_compile(r"\bother\s+(?P<word>[\w’'-]+)\b", re.I)


# Keep the complete owner apart from the predicate. Both possessive orders and
# silence clauses bind against the same qualified reader descriptions.
_AUTO_READER_WORD = r"[\w’-]+"
_AUTO_OWNER_NP = rf"{_AUTO_READER_WORD}(?:\s+{_AUTO_READER_WORD}){{0,3}}?"
_AUTO_READER_PLACE = rf"{_AUTO_CONFIRM_LOC_PREPS}\s+(?:the\s+|an?\s+)?{_AUTO_OWNER_NP}"
_AUTO_OWNER = rf"{_AUTO_OWNER_NP}(?:\s+of\s+(?:the\s+)?{_AUTO_OWNER_NP})?(?:\s+{_AUTO_READER_PLACE})?"
_AUTO_OWNER_READING_SUB = _compile_auto_reading_subordinate(rf"(?:the\s+)?{_AUTO_OWNER}")
_AUTO_OWNER_VOICE = lazy_compile(
    rf"^(?:(?P<pron>his|her|their|our|my|your)\s+(?:own\s+)?voices?|"
    rf"(?:(?:all|the)\s+)?(?P<number>{'|'.join(sorted(_NUMBER_WORDS))})\s+voices|"
    rf"(?:the\s+)?(?P<possessor>{_AUTO_OWNER})(?:['’]s|['’])\s+(?:own\s+)?voices?|"
    rf"(?:the\s+)?voices?\s+of\s+(?:the\s+)?(?P<owner>{_AUTO_OWNER}))\s+"
    rf"(?P<action>{_AUTO_VOICE_ACTION})", re.I)
_AUTO_OWNER_SILENCE = lazy_compile(
    rf"^(?:(?P<pron>he|she|they|we|you|I)|(?:(?:each|all|every)\s+of\s+(?:the\s+)?|"
    rf"(?:each|every)\s+(?:single\s+)?|all\s+(?:the\s+)?|the\s+)?"
    rf"(?P<owner>{_AUTO_OWNER})(?:\s+(?:member|reader|themselves))?)\s+"
    rf"(?P<action>{_AUTO_SILENCE_ACTION})", re.I)
_AUTO_OWNER_NEG_SILENCE = lazy_compile(
    rf"^(?:(?:none|neither)\s+of\s+(?:(?P<pron>them)|(?:the\s+)?(?P<owner>{_AUTO_OWNER}))|"
    rf"(?:no|neither|not\s+(?:a(?:\s+single)?|one))\s+(?P<member>{_AUTO_OWNER}))\s+"
    rf"(?P<action>{_AUTO_NEG_SILENCE_ACTION})", re.I)
_AUTO_AUDIBLE_CONTENT = lazy_compile(
    rf"^{_AUTO_READING_CONTENT}\s+(?:were|was|are|is)\s+(?:{_AUTO_POS_VOICE_ADV}\s+)?audible\b", re.I)
_AUTO_SAME_READING_PP = lazy_compile(
    rf"{_AUTO_CONFIRM_READING_PP.pattern}(?:\s+of\s+{_AUTO_READING_CONTENT})?", re.I)
_AUTO_READING_TIME = lazy_compile(
    r"^(?:that\s+(?:day|morning|afternoon|evening|night)|in\s+the\s+(?:morning|afternoon|evening)|"
    r"at\s+(?:dawn|dusk|noon|midnight|night))\b", re.I)
_AUTO_READING_REFERENCE = lazy_compile(rf"\b{_AUTO_READING_CONTENT}\b", re.I)


def _is_auto_reading_reference(phrase, grounded):
    for match in _AUTO_READING_REFERENCE.finditer(phrase):
        words = match[0].casefold().split()
        if grounded and words[0] in {"this", "these", "that", "those"}:
            if grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES) and any(word in {"separate", "distinct", "alternative", "alternate", "unrelated", "subsequent"}
                                        for word in words[1:-1]):
                return False
            continue
        if len(words) == 3 and words[1] not in {
                "printed", "written", "quoted", "displayed", "spoken", "same", "very", "exact"}:
            return False
    return True


_AUTO_REFERENCE_OBJECT = lazy_compile(rf"\b{_AUTO_READING_CONTENT}$", re.I)
_AUTO_AMBIENT_CLAUSE = lazy_compile(
    r"^(?:as|while)\s+(?:the\s+)?(?:music|bells?|thunder)\s+(?:played|rang|sounded|continued|echoed)$", re.I)
_AUTO_READER_MODIFIERS = lazy_compile(
    rf"\b(?:the|an?|these|those|other)\s+((?:(?!{_AUTO_BOUND_PREPS}\b|the\b|and\b)"
    rf"{_AUTO_READER_WORD}\s+){{0,3}})$", re.I)
_AUTO_READER_QUALIFIER = lazy_compile(rf"^\s*({_AUTO_READER_PLACE})(?=\s*$|\s*[,;.!?]|\s+(?:"
                                     rf"{_AUTO_BOUND_FINITE}|sat|sang|{_AUTO_BOUND_PREPS})\b)", re.I)
_AUTO_OWNER_PARTS = lazy_compile(rf"(?P<noun>{_AUTO_OWNER_NP})(?:\s+(?P<place>{_AUTO_READER_PLACE}))?", re.I)


_AUTO_READER_PRONOUNS = {
    "she": "she", "her": "she", "he": "he", "his": "he", "they": "they", "them": "they", "their": "they",
    "we": "we", "our": "we", "i": "i", "my": "i", "you": "you", "your": "you",
}


class _AutoReader(NamedTuple):
    head: str
    modifiers: tuple[str, ...]
    place: str


def _get_auto_reader(noun, qualifier=""):
    description = _AUTO_OWNER_PARTS.fullmatch(noun)
    if description and description["place"]:
        noun, qualifier = description["noun"], description["place"]
    words = noun.casefold().replace(" of the ", " of ").split()
    placement = _AUTO_READER_QUALIFIER.match(qualifier)
    return _AutoReader(_auto_bound_stem(words[-1]), tuple(words[:-1]),
                       " ".join(placement[1].casefold().split()) if placement else "")


def _matches_auto_reader(reference, actor):
    return (reference.head == actor.head
            and (not reference.modifiers or reference.modifiers == actor.modifiers)
            and (not reference.place or reference.place == actor.place))


_AUTO_DISTINCT_READER_PREFIX = lazy_compile(
    rf"\b{_AUTO_DISTINCT_READER}\s+(?P<modifiers>(?:(?!(?:the|an?|and|of|{_AUTO_BOUND_PREPS})\b)"
    rf"{_AUTO_READER_WORD}\s+){{0,3}})(?P<group>of\s+(?:the\s+)?)?$", re.I)


def _get_auto_reader_rivals(text, readers, plural, *, voices_carry_reading, distinct_readers=None):
    rivals = set()
    for clause in re.split(r"[.!?;]", text):
        # A preceding quote's reporting tag identifies that utterance's speaker.
        if _AUTO_REPORTING_CLAUSES[True][0].fullmatch(clause.strip()):
            continue
        pair = _AUTO_COORDINATED_PAIR.search(clause)
        coordinated = pair and all(_is_auto_human_or_name_token(pair[k]) for k in ("a", "b"))
        for token in re.finditer(r"[\w’'-]+", clause):
            word = token[0]
            if not (_is_auto_bound_reader_group(word.casefold())
                    or ((not plural or coordinated) and _is_auto_human_or_name_token(word))):
                continue
            if distinct_readers is not None and word.casefold() in {"another", "one", "other"}:
                continue
            if word.casefold() in {"the", "a", "an"}:
                continue
            left, right = clause[:token.start()], clause[token.end():]
            desc = _AUTO_READER_MODIFIERS.search(left)
            introduced = distinct_readers is not None and _AUTO_DISTINCT_READER_PREFIX.search(left)
            modifiers = desc[1] if desc else ""
            if introduced:
                modifiers = introduced["modifiers"] if not introduced["group"] else ""
            elif desc and desc[0].casefold().startswith("other "):
                modifiers = "other " + modifiers
            actor = _get_auto_reader(modifiers + word, right)
            if actor in readers and not (introduced or (distinct_readers and actor in distinct_readers)):
                continue
            if voices_carry_reading and not introduced:
                posture = re.match(r"\s+(?:sat|stood|waited)\s+silently\s+", right, re.I)
                if posture and _AUTO_READING_LOCATION.fullmatch(right[posture.end():].strip()):
                    continue
            rivals.add(actor)
    return rivals


_AUTO_PHYSICAL_ATTACHMENT = lazy_compile(
    rf"^(?:{_AUTO_MODIFIER}\s+)?(?:mounted|bolted|nailed|riveted|screwed|glued|welded|affixed|fastened|propped)\b", re.I)


def _is_auto_display_subject(subject, verb, policy):
    if subject.groupdict().get("reader"):
        return False  # A fronted object like "the notice she read" belongs to this reader.
    noun = subject["noun"].casefold().split()
    head = noun[-1]
    displayed = verb.startswith("display")
    collective = (_canonical_role_stem(head, _AUTO_COLLECTIVE_HEADS)
                  if policy in _AUTO_READING_POLICIES else head)
    if collective in _AUTO_COLLECTIVE_HEADS:
        if (policy in _AUTO_READER_EVENT_POLICIES and collective in {"panel", "board"}
                and _AUTO_PHYSICAL_ATTACHMENT.match((subject["qualifier"] or "").strip(" ,"))):
            return True
        complement = (subject["complement"] or "").casefold().split()
        if policy in _AUTO_BOUND_POLICIES:
            physical = (_AUTO_DISPLAY_MATERIALS.intersection(complement[-1:])
                        or _AUTO_DISPLAY_MATERIALS.intersection(noun[:-1])
                        or _AUTO_BOUND_DISPLAY_MODIFIERS.intersection(noun[:-1]))
        elif policy == READING_AUTO_QUOTE_ROLES:
            physical = (_AUTO_DISPLAY_MATERIALS.intersection(complement[-1:])
                        or (not complement and (_AUTO_DISPLAY_MATERIALS.intersection(noun[:-1])
                                                or _AUTO_DISPLAY_MODIFIERS.intersection(noun[:-1]))))
        else:
            physical = _AUTO_MATERIALS.intersection(noun[:-1]) or _AUTO_MATERIALS.intersection(complement[-1:])
        return bool(physical or (collective == "panel" and not complement and displayed))
    if policy in _AUTO_BOUND_POLICIES and head.endswith(("board", "boards")):
        prefix = head.removesuffix("s").removesuffix("board").rstrip("-")
        if prefix in (_AUTO_DISPLAY_MATERIALS | _AUTO_BOUND_DISPLAY_MODIFIERS | {"black", "white"}):
            return True
    return (_matches_noun_set(head, _INANIMATE_WRITTEN_SOURCE_NOUNS)
            or (displayed and _matches_noun_set(head, _LOCAL_OBJECT_ANCHOR_NOUNS)))


def _is_auto_reader_group(head):
    return (_matches_noun_set(head, _AUTO_GROUP_READERS)
            or (_is_plural_human_form(head) and _matches_noun_set(head, _AUTO_READER_NOUNS)))


def _is_auto_bound_reader_group(head):
    return (_matches_noun_set(head, _AUTO_BOUND_GROUP_READERS)
            or (_is_plural_human_form(head) and _matches_noun_set(head, _AUTO_BOUND_READER_NOUNS)))


def _auto_bound_stem(word):
    cleaned = word.strip(".,;:!?\"'’()").casefold()
    if not cleaned:
        return ""
    stem = _canonical_role_stem(cleaned, _AUTO_BOUND_ALL_READER_WORDS)
    if stem:
        return stem
    if cleaned.endswith("ies") and len(cleaned) > 3:
        return cleaned[:-3] + "y"
    if cleaned.endswith("s") and len(cleaned) > 3:
        return cleaned[:-1]
    return cleaned


def _is_auto_human_or_name_token(word):
    cleaned = word.strip(".,;:!?\"'’()")
    if not cleaned:
        return False
    if _matches_noun_set(cleaned.casefold(), _AUTO_BOUND_READER_NOUNS):
        return True
    return (_is_valid_proper_name_words([cleaned])
            and cleaned.casefold() not in _INANIMATE_WRITTEN_SOURCE_NOUNS
            and cleaned.casefold() not in _LOCAL_OBJECT_ANCHOR_NOUNS)


def _find_competing_groups(text, subject_stems):
    """Return (has_competing_group, same_stem_rivals) from qualifier or prior text."""
    has_rival = False
    same_stem_rivals = set()
    if not text:
        return has_rival, same_stem_rivals
    for match in _AUTO_OTHER_RIVAL.finditer(text):
        stem = _auto_bound_stem(match["word"])
        if stem in subject_stems:
            has_rival = True
            same_stem_rivals.add(stem)
    for raw in re.findall(r"[\w’'-]+", text):
        token = raw.casefold()
        if not _is_auto_bound_reader_group(token):
            continue
        stem = _auto_bound_stem(token)
        if stem not in subject_stems:
            has_rival = True
    for pair in _AUTO_COORDINATED_PAIR.finditer(text):
        if _is_auto_human_or_name_token(pair["a"]) and _is_auto_human_or_name_token(pair["b"]):
            stems = {_auto_bound_stem(pair["a"]), _auto_bound_stem(pair["b"])}
            if not stems.issubset(subject_stems):
                has_rival = True
    return has_rival, same_stem_rivals


def _is_bound_confirmation_remainder(remainder, subject_stems, *, binds_owner=None, same_reading=False, adjacent=False, grounded=False):
    """Verify the entire rest of the confirmation sentence binds to this reading."""
    if not remainder:
        return True
    followup = _AUTO_CONFIRM_FOLLOWUP.search(remainder)
    if followup:
        tail_words = {w.casefold() for w in re.findall(r"[a-z]+", followup[0], re.I)}
        if tail_words & (_AUTO_EVENT_OR_TIME_NOUNS | {"when", "while", "during", "throughout", "later", "earlier"}):
            return False
        remainder = remainder[:followup.start()].strip()
    if not remainder:
        return True
    if binds_owner is None and _AUTO_BOUND_SEPARATE_TIME.search(remainder):
        return False
    pos = 0
    length = len(remainder)
    for _ in range(5):
        while pos < length and remainder[pos].isspace():
            pos += 1
        if pos >= length:
            return True
        chunk = remainder[pos:]
        matched = _AUTO_CONFIRM_ADV.match(chunk)
        if matched:
            pos += matched.end()
            continue
        if binds_owner and same_reading and _AUTO_READING_TIME.fullmatch(chunk):
            return True
        if binds_owner and _AUTO_AMBIENT_CLAUSE.fullmatch(chunk):
            return True
        matched = (_AUTO_SAME_READING_PP if binds_owner else _AUTO_CONFIRM_READING_PP).match(chunk)
        if matched:
            if adjacent and not _is_auto_reading_reference(matched[0], grounded):
                return False
            same_reading = True
            pos += matched.end()
            continue
        matched = (_AUTO_OWNER_READING_SUB if binds_owner else _AUTO_CONFIRM_READING_SUB).match(chunk)
        if matched:
            sub_subj = matched["sub_subj"]
            predicate = matched[0][matched.end("sub_subj"):] if sub_subj else matched[0]
            if adjacent and not _is_auto_reading_reference(predicate, grounded):
                return False
            same_reading = True
            if sub_subj and binds_owner:
                if not binds_owner(sub_subj):
                    return False
            elif sub_subj and sub_subj.casefold() != "they":
                subj_word = sub_subj.split()[-1]
                if _auto_bound_stem(subj_word) not in subject_stems:
                    return False
            pos += matched.end()
            continue
        location = _AUTO_READING_LOCATION if binds_owner else _AUTO_CONFIRM_LOCATION
        matched = (_AUTO_ADJACENT_LOCATION if adjacent else location).match(chunk)
        if matched:
            words = {w.casefold() for w in re.findall(r"[a-z]+", matched[0], re.I)}
            if words & _AUTO_EVENT_OR_TIME_NOUNS:
                return False
            pos += matched.end()
            continue
        return False
    return pos >= length


_AUTO_SMALL_COUNTS = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()
_AUTO_ONLY_WORDS = lazy_compile(
    rf"(?:^|[.!?])\s*only\s+(?P<count>{_AUTO_READING_COUNT})\s+words\s+"
    r"(?:(?:were|are)\s+(?:printed|written|displayed)|appeared)\s+on\s+"
    r"the\s+(?:only|sole)\s+[\w-]+\s*$", re.I)
_AUTO_ONLY_CONTENT = lazy_compile(
    rf"(?:^|[.!?])\s*there\s+(?:was|is)\s+(?:just|only)\s+one\s+"
    rf"(?P<head>{_AUTO_READING_HEAD})\s+to\s+read\s*$", re.I)


def _get_unique_reading_head(prior, body):
    content = _AUTO_ONLY_CONTENT.search(prior)
    if content:
        return content["head"].casefold()
    words = _AUTO_ONLY_WORDS.search(prior)
    if words:
        count = words["count"].casefold()
        size = len(body.split())
        if count == str(size) or (size < len(_AUTO_SMALL_COUNTS) and count == _AUTO_SMALL_COUNTS[size]):
            return "words"
    return None
