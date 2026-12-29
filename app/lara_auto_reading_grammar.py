"""Build the patterns for a quotation that somebody reads, hears or reports.

Part of the roxy_auto_quote_roles split (#4403).
"""

import re
from typing import NamedTuple
from lazy_regex import lazy_compile

from roxy_quote_vocabulary import (
    ADJACENT_AUTO_QUOTE_ROLES,
    ASIDE_SPAN_AUTO_QUOTE_ROLES,
    ASSERTION_AUTO_QUOTE_ROLES,
    ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES,
    BOUND_AUTO_QUOTE_ROLES,
    CONTEXT_AUTO_QUOTE_ROLES,
    DEVICE_AUTO_QUOTE_ROLES,
    EVENT_AUTO_QUOTE_ROLES,
    GROUNDED_AUTO_QUOTE_ROLES,
    HOST_PREDICATE_AUTO_QUOTE_ROLES,
    MAIN_CLAUSE_AUTO_QUOTE_ROLES,
    MATRIX_REPORT_AUTO_QUOTE_ROLES,
    NAME_TITLE_PREFIXES,
    ORDERED_ASIDE_AUTO_QUOTE_ROLES,
    QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES,
    READER_EVENT_AUTO_QUOTE_ROLES,
    REFERENCE_AUTO_QUOTE_ROLES,
    REPORT_SUBJECT_AUTO_QUOTE_ROLES,
    SCOPED_AUTO_QUOTE_ROLES,
    TIMED_QUALIFIER_AUTO_QUOTE_ROLES,
    TIME_AUTO_QUOTE_ROLES,
    UTTERANCE_AUTO_QUOTE_ROLES,
    _AUTO_AUXILIARY,
    _AUTO_CLAUSE_PREPS,
    _AUTO_DETERMINER,
    _AUTO_FINITE_VERB,
    _AUTO_GROUNDED_LEAD,
    _AUTO_GROUNDED_TAIL,
    _AUTO_LOCATION_PREP,
    _AUTO_MODIFIER,
    _AUTO_TAG_VERB,
    _NUMBER_WORDS,
    _TAG_DOTTED_TITLE,
)
from roxy_alias_identity import _TAG_INITIALS, _TAG_WORD
from lara_written_quote_roles import (
    ATTACHED_AUTO_QUOTE_ROLES,
    CLAUSE_AUTO_QUOTE_ROLES,
    GOVERNING_AUTO_QUOTE_ROLES,
    READING_AUTO_QUOTE_ROLES,
    _AUTO_ADVERBS,
    _AUTO_COMMON_NOMINAL,
    _AUTO_COMMON_WORD,
    _AUTO_DISPLAY_VERB,
    _AUTO_LOCATION,
    _AUTO_NOMINAL,
    _AUTO_OF_PHRASE,
    _AUTO_QUALIFIED_LOCATION,
    _AUTO_SUBJECT_ATTACHMENT,
    _get_auto_location_pattern,
)

_AUTO_OBJECT_PHRASE = rf"^\s+{_AUTO_NOMINAL}(?:\s+{_AUTO_LOCATION})?"
_AUTO_OBJECT_END = lazy_compile(rf"{_AUTO_OBJECT_PHRASE}(?=\s*[,.;!?]|\s*$)", re.I)
_AUTO_POSSESSIVE_OBJECT = lazy_compile(
    rf"{_AUTO_OBJECT_PHRASE}(?=\s*(?:[,.;!?]|\b(?:and|or)\b)|\s*$)",
    re.I,
)
_AUTO_ATTACHED_SUBJECT = rf"(?:(?i:the|an?)\s+{_AUTO_NOMINAL}|[^\W\d_][\w’'-]*)"
# A second predicate needs a clause boundary or a complement. Otherwise a
# participle inside the location ("in the newly painted hall") looks finite.
_AUTO_NOUN_PREDICATE = lazy_compile(
    rf"(?:\s+{_AUTO_QUALIFIED_LOCATION})?\s+(?:(?:{_AUTO_MODIFIER}|never)\s+){{0,2}}"
    rf"(?:{_AUTO_AUXILIARY}\b|(?:{_AUTO_FINITE_VERB}|fades?|die[sd]?|stops?)\b"
    rf"(?=\s*(?:[.!?,;:]|$)|\s+(?:{_AUTO_LOCATION_PREP}|away|out|off|down|up|into|through|across|to|"
    r"the|an?|his|her|their|our)\b))", re.I)


# Match the subject's own qualifiers before asking which predicate follows.
# A relative or reduced relative can locate both a sign and a sound noun.
_AUTO_CLAUSE_WORD = rf"(?!(?i:where|when)\b){_AUTO_COMMON_WORD}"
_AUTO_CLAUSE_NOMINAL = rf"{_AUTO_CLAUSE_WORD}(?:\s+(?=(?-i:[a-z])){_AUTO_CLAUSE_WORD}){{0,3}}?"


class _AutoReadingGrammar(NamedTuple):
    lead: re.Pattern
    tail: re.Pattern
    subject: re.Pattern
    sound: re.Pattern
    inverted: re.Pattern | None
    audible_location: re.Pattern | None


_AUTO_DISTINCT_READER = r"(?:another|(?:an?|the)\s+(?:second|different|other)|other)"
_AUTO_PERSONAL_READER = r"(?:he|she|they|we|you|I)"
_AUTO_CONJUNCTION = lazy_compile(r"\s+and\s+", re.I)


_AUTO_COMPOUND_SPATIAL_PREPS = (
    r"in\s+front\s+of|on\s+top\s+of|next\s+to|close\s+to|near\s+to|out\s+of|off\s+of|"
    r"across\s+from|away\s+from|far\s+from|outside\s+of|inside\s+of|ahead\s+of|back\s+of"
)
_AUTO_READING_PREPS = rf"(?:{_AUTO_CLAUSE_PREPS}|beyond|opposite|alongside|underneath|within|past|against)"
_AUTO_BOUND_SINGLE_PREPS = (
    rf"{_AUTO_READING_PREPS}|around|round|along|among|amongst|amid|amidst|off|onto|upon|toward|towards|up|down|with|without"
)
_AUTO_BOUND_PREPS = rf"(?:{_AUTO_COMPOUND_SPATIAL_PREPS}|{_AUTO_BOUND_SINGLE_PREPS})"
_AUTO_SPATIAL_MODIFIER = (
    r"(?:right|just|directly|immediately|midway|halfway|partway|high|low|deep|far|"
    r"close|near|straight|squarely|flat|flush|back|out|over|down|up|away|well|clear)"
)
_AUTO_IRREGULAR_PARTICIPLE = (
    r"begun|bent|blown|borne|bound|broken|brought|built|burnt|cast|caught|chosen|clad|"
    r"clung|cut|dealt|done|drawn|driven|fallen|felt|flung|found|frozen|given|gone|grown|"
    r"held|hewn|hidden|hit|hung|kept|knelt|known|laid|lain|led|left|lent|let|lit|lost|"
    r"made|meant|met|paid|put|ridden|risen|rung|run|said|seen|sent|set|sewn|shaken|"
    r"shown|shrunk|shut|slept|slung|sown|spoken|spent|split|spread|stood|stricken|strung|"
    r"stuck|sung|sunk|swept|swung|taken|taught|thrown|thrust|told|torn|wept|worn|woven|"
    r"wound|written|wrung"
)
_AUTO_HISTORY_PAST_IRREGULAR = (
    r"began|built|came|chose|fell|found|gave|got|grew|kept|led|left|lost|made|met|put|"
    r"ran|rose|said|saw|sent|set|sold|spent|stood|took|told|went|won|wrote"
)
_AUTO_BOUND_PAST_IRREGULAR = (
    rf"{_AUTO_HISTORY_PAST_IRREGULAR}|woke|shook|struck|held|drew|blew|flew|knew|threw|"
    r"heard|felt|meant|brought|caught|taught|thought|fought|sought|spread|split|swept|"
    r"crept|leapt|sank|shrank|stung|swung|clung|flung|wore|tore|bore|rode|stole|froze|"
    r"spoke|drove|slew|rang|broke|shut|hung|lay|stuck|"
    r"seemed|appeared|remained|sounded|proved|became|persisted|lasted|lingered|continued|"
    r"failed|ceased|stopped|faded|died|subsided|diminished|reverberated|resounded"
)
_AUTO_BOUND_SOUND_PRESENT = (
    r"fade|die|stop|reverberate|resound|reach|wake|carry|keep|trouble|bother|disturb|"
    r"startle|frighten|unsettle|shake|linger|grow|seem|remain|continue|fail|drift|bounce|travel"
)
_AUTO_BOUND_PREDICATE_LOOKAHEAD = (
    rf"(?=\s*(?:$|[.!?,;:]|(?:{_AUTO_MODIFIER}|{_AUTO_BOUND_SINGLE_PREPS}|"
    r"away|out|off|down|up|back|far|long|and|but|or|until|before|after|while|as|when|where|"
    r"that|this|these|those|the|an?|my|your|his|her|its|their|our|us|them|me|him|it|"
    r"each|every|everyone|everybody|someone|somebody|anyone|anybody|no\s+one|nobody|nothing|"
    r"all|both|many|few|some|most|none|himself|herself|themselves|itself|ourselves)\b))"
)
_AUTO_READING_HEAD = (
    r"(?:words?|warning|notice|message|line|lines|order|rule|phrase|text|slogan|motto|"
    r"inscription|decree|command|instructions?|announcement|posting|sign|placard|plaque|"
    r"board|card|page|passage)"
)
_AUTO_READING_CONTENT = (
    r"(?:(?:the|this|that|those|these|each|every)\s+"
    r"(?:(?!(?:other|another|next|earlier|previous|later|different|second|closing)\b)[a-z]+\s+)?"
    rf"{_AUTO_READING_HEAD}|it|them)"
)
_AUTO_READING_COUNT = rf"(?:[1-9]\d*|{'|'.join(sorted(_NUMBER_WORDS - {'zero'}))})"
_AUTO_COUNTED_REFERENCE = lazy_compile(
    rf"\b(?P<lead>(?:these|those|that|this)\s+(?:[a-z]+\s+)?){_AUTO_READING_COUNT}\s+"
    rf"(?=(?:[a-z]+\s+)?{_AUTO_READING_HEAD}\b)", re.I)


def _compile_auto_reading_grammar(prepositions, manner, finite_predicate, *, current=False, bound=False,
                                  reader_event=False, adjacent=False):
    nominal = _AUTO_CLAUSE_NOMINAL
    determiner = rf"(?:{_AUTO_DISTINCT_READER}|one|{_AUTO_DETERMINER})" if adjacent else _AUTO_DETERMINER
    subject_start = rf"{determiner}\s+(?:(?!\s)[\w’'\s-]+?|\s)"
    participle = rf"(?:{_AUTO_FINITE_VERB}|[\w'-]+ing)"
    if bound:
        excluded = (
            rf"{_AUTO_BOUND_SINGLE_PREPS}|between|but|as|while|though|because|for|or|"
            r"until|before|after|since|when|where|that|which|who"
        )
        word = rf"(?!(?i:{excluded})\b){_AUTO_CLAUSE_WORD}"
        nominal = rf"{word}(?:\s+(?=(?-i:[a-z])){word}){{0,3}}?"
        if reader_event:
            nominal = rf"{word}(?:\s+(?:(?:and|or)\s+)?(?=(?-i:[a-z])){word}){{0,4}}?"
        subject_start = rf"(?:{subject_start}|{_AUTO_PERSONAL_READER}|(?-i:[A-Z])[\w’'\s-]*?)"
        participle_verb = rf"(?:[a-z]+ed|{_AUTO_IRREGULAR_PARTICIPLE}|[\w'-]+ing)"
        participle = rf"(?:{_AUTO_MODIFIER}\s+)?{participle_verb}(?:\s+{_AUTO_MODIFIER})?"
        loc_det = r"(?:the|an?|this|that|these|those|my|your|his|her|our|their|[\w’'-]+[’']s)"
        loc_name = r"(?-i:[A-Z])[\w’'-]*(?:\s+(?-i:[A-Z])[\w’'-]*)?"
        loc_of = rf"(?:\s+of\s+(?:{loc_det}\s+)?{nominal})?"
        endpoint = rf"(?:{loc_det}\s+{nominal}{loc_of}|{loc_name}|him|her|them|it|us|me)"
        place = (
            rf"(?:between\s+{endpoint}\s+and\s+{endpoint}|"
            rf"(?i:{prepositions})\s+(?:{endpoint}|above|below|outside|inside|upstairs|downstairs|behind|within)|"
            r"above|below|outside|inside|overhead|nearby)"
        )
        location = rf"(?:{_AUTO_SPATIAL_MODIFIER}\s+){{0,2}}{place}"
        rel_verb = rf"(?:{_AUTO_AUXILIARY}|did|does|do)\s+(?:not\s+)?[a-z]+|{_AUTO_BOUND_PAST_IRREGULAR}|[a-z]+ed"
        relative = (
            rf"(?:which|that|where|when)\s+(?:(?:he|she|we|they|I|you)\s+)?"
            rf"(?:{rel_verb})"
            rf"(?:\s+(?:{location}|{endpoint}))?"
        )
        loc_step = rf"(?:{participle}\s+)?{location}"
        placement = rf"(?:{loc_step}(?:\s+{loc_step}){{0,2}}(?:\s+{relative})?|{relative})"
    else:
        if current:
            word = rf"(?!(?:but|as|while|though|because|for|or)\b){_AUTO_CLAUSE_WORD}"
            nominal = rf"{word}(?:\s+(?=(?-i:[a-z])){word}){{0,3}}?"
            subject_start = rf"(?:{subject_start}|{_AUTO_PERSONAL_READER}|(?-i:[A-Z])[\w’'\s-]*?)"
            participle = rf"(?:{_AUTO_MODIFIER}\s+)?{participle}"
        place = _get_auto_location_pattern(nominal, prepositions)
        if current:
            # "between the sign and the gate" is one location. Only an "and"
            # outside that location can introduce a second reading subject.
            endpoint = rf"(?:(?:the|an?|his|her|their|our)\s+{nominal}|him|her|them|it|us|me)"
            place = (rf"(?:between\s+{endpoint}\s+and\s+{endpoint}|{place}|"
                     rf"{prepositions}\s+(?:him|her|them|it|us|me)|above|below|outside|inside|overhead|nearby)")
        location = rf"(?:(?:right|just|directly|immediately)\s+)?{place}"
        relative = (
            rf"(?:which|that|where|when)\s+(?:(?:he|she|we|they|I|you)\s+)?"
            rf"(?:{_AUTO_AUXILIARY}\s+)?{_AUTO_FINITE_VERB}"
            rf"(?:\s+(?:{location}|(?:the|an?)\s+{_AUTO_CLAUSE_NOMINAL}))?")
        placement = (
            rf"(?:(?:{participle}\s+)?{location}"
            rf"(?:\s+{location})?(?:\s+{relative})?|{relative})")
    qualifier = rf"(?:\s+{placement}|\s*,\s*{placement}\s*,)"
    head = rf"(?:{_AUTO_COMMON_NOMINAL}|{_AUTO_PERSONAL_READER})" if current else _AUTO_COMMON_NOMINAL
    reader = rf"(?:\s+(?P<reader>{_AUTO_PERSONAL_READER}))?" if current else ""
    subject = lazy_compile(
        rf"(?:{determiner}\s+)?(?P<noun>{head})"
        rf"(?:\s+(?P<complement>{_AUTO_OF_PHRASE}))?(?P<qualifier>{qualifier})?{reader}"
        rf"(?={_AUTO_CONJUNCTION.pattern}|$)", re.I)
    manner_part = (
        rf"(?:\s+(?:{_AUTO_READING_CONTENT}\s+)?(?P<manner>{manner}))?"
        if bound else rf"(?:\s+(?P<manner>{manner}))?"
    )
    statement = (
        # The subject can hold spaces, but inside a run of them the verb was already tried (#3926).
        rf"(?P<subjects>{subject_start}(?:,\s*{placement}\s*,[\w’'\s-]*?)?)(?:(?<!\s)|(?=\s\S))"
        rf"(?:\s+both)?(?P<adverbs>{_AUTO_ADVERBS})(?:\s+(?:flashed|blinked|lit\s+up)\s+and{_AUTO_ADVERBS})?"
        rf"\s+(?P<verb>{_AUTO_DISPLAY_VERB}){manner_part}")
    lead = lazy_compile(rf"(?:^|[.!?;,:])\s*{statement}\s*(?:[:,=]\s*)?$", re.I)
    tail = lazy_compile(rf"^\s*(?:,\s*)?{statement}(?=\s*[.!?;]|\s*$)", re.I)
    sound_adv = (
        rf"(?:{_AUTO_MODIFIER}|never|soon|seldom|already|no\s+longer|just|only|even)"
        if bound else rf"(?:{_AUTO_MODIFIER}|never|soon)"
    )
    sound = lazy_compile(
        rf"^(?P<placement>{qualifier})?\s+(?:{sound_adv}\s+){{0,2}}"
        rf"(?P<verb>{finite_predicate})\b", re.I)
    inverted = audible_location = None
    if reader_event:
        audible_location = lazy_compile(
            rf"^\s+{location}(?:\s+{location}){{0,2}}(?=\s*(?:[.!?;,]|$)|"
            r"\s+(?:but|and|until|as|while|when|before|after|where|though|because)\b)", re.I)
        inverted = lazy_compile(
            rf"^\s*(?:,\s*)?(?P<verb>reads?){manner_part}\s+"
            rf"(?P<subjects>{subject_start}(?:,\s*{placement}\s*,[\w’'\s-]*?)?)(?:(?<!\s)|(?!\s))(?=\s*[.!?;]|\s*$)", re.I)
    return _AutoReadingGrammar(lead, tail, subject, sound, inverted, audible_location)


_AUTO_VOICED_MANNER = r"aloud|out\s+loud|(?:into|over|through)\s+(?:the|a)\s+microphone"
_AUTO_SOUND_FINITE = rf"{_AUTO_FINITE_VERB}|fade|die|stop|reverberate|resound"
_AUTO_SILENT_MANNER = r"silently|in\s+silence|to\s+(?:themselves|himself|herself)"
_AUTO_BOUND_SILENT_MANNER = rf"{_AUTO_SILENT_MANNER}|to\s+(?:myself|yourself|ourselves|itself)"
_AUTO_SOUND_AUXILIARY = (
    rf"{_AUTO_AUXILIARY}|cannot|did|does|do|have|should|need|"
    r"(?:did|does|do|had|has|have|is|are|was|were|would|could|should|must|ca|wo)n['’]t"
)
_AUTO_NEGATED_PREDICATE = r"(?:never|no\s+longer)\s+[a-z]+(?=\s+(?:her|him|us|them|me|the|an?)\b)"
_AUTO_BOUND_FINITE = (
    rf"{_AUTO_SOUND_AUXILIARY}|{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT}|"
    rf"{_AUTO_NEGATED_PREDICATE}|[a-z]+ed{_AUTO_BOUND_PREDICATE_LOOKAHEAD}"
)
_AUTO_SOUND_LEXICAL_VERB = rf"(?:{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT}|make|[a-z]+ed)"
_AUTO_LEXICAL_SOUND_COMPLEMENT = (
    rf"(?:(?!\s+(?:and|or)\b){_AUTO_BOUND_PREDICATE_LOOKAHEAD}|"
    rf"(?=\s+{_AUTO_SPATIAL_MODIFIER}\s+(?:before|after|as)\b))"
)
# In "faded and died away" both verbs govern a clause. In "lost and
# found counter" the second word still needs its noun head.
_AUTO_COORDINATED_SOUND_PREDICATE = (
    rf"(?=\s+(?:and|or)\s+(?:{_AUTO_MODIFIER}\s+){{0,2}}"
    rf"(?:{_AUTO_SOUND_AUXILIARY}\b|{_AUTO_SOUND_LEXICAL_VERB}\b{_AUTO_LEXICAL_SOUND_COMPLEMENT}))"
)
_AUTO_READER_EVENT_FINITE = (
    rf"{_AUTO_SOUND_AUXILIARY}|{_AUTO_NEGATED_PREDICATE}|"
    rf"{_AUTO_SOUND_LEXICAL_VERB}(?:{_AUTO_LEXICAL_SOUND_COMPLEMENT}|{_AUTO_COORDINATED_SOUND_PREDICATE})"
)
# Require a predicate and its complement at the end of the sound clause.
# A bare verb-shaped modifier still needs a noun ("the old rose garden").
_AUTO_SOUND_CLAUSE_END = (
    rf"(?=\s*(?:[.!?,;:]|$)|\s+(?:{_AUTO_BOUND_SINGLE_PREPS}|for|as|until|while|when|before|after|and|but|"
    r"that\s+(?:day|night|morning|afternoon|evening))\b)"
)
_AUTO_SOUND_DEGREE = r"(?:(?:very|too|so|much|more|less|rather|quite|almost|[a-z]+ly)\s+){0,2}"
_AUTO_SOUND_STATE = (
    r"(?:silent|quiet|still|faint|dim|weak|strong|loud|soft|clear|distant|flat|hollow|"
    r"dead|cold|harsh|low|high|[a-z]+(?:er|est|ible|able|less|ful|ous|ish))"
)
_AUTO_SOUND_FREQUENCY = rf"(?:once|twice|thrice|(?:\d+|{'|'.join(sorted(_NUMBER_WORDS))}|several|many)\s+times)"


def _get_auto_frequency_predicate(frequency_verb):
    return (
        rf"{_AUTO_READER_EVENT_FINITE}|"
        # These finite forms cannot be attributive participles before a place head.
        r"went|became|grew|seemed|"
        rf"(?:fell|fall|go|grow|become|seem|appear(?:ed)?|remain(?:ed)?|"
        rf"sound(?:ed)?|turn(?:ed)?|stay(?:ed)?)\s+{_AUTO_SOUND_DEGREE}{_AUTO_SOUND_STATE}{_AUTO_SOUND_CLAUSE_END}|"
        rf"{frequency_verb}\s+{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}"
    )


_AUTO_ADJACENT_FINITE = _get_auto_frequency_predicate(_AUTO_SOUND_LEXICAL_VERB)
_AUTO_GROUNDED_FREQUENCY_FINITE = _get_auto_frequency_predicate(
    rf"(?(placement)(?:{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT})|{_AUTO_SOUND_LEXICAL_VERB})")
# A matrix sound verb can govern a frequency even after a landmark.
# Instrument and agent phrases can instead attach to a participle on that landmark.
_AUTO_SOUND_PAST = r"(?:bounced|drifted|travelled|traveled|carried|echoed|ricocheted|ricochetted|floated|rolled)"
_AUTO_SCOPED_FREQUENCY_FINITE = _get_auto_frequency_predicate(
    rf"(?(placement)(?:{_AUTO_BOUND_PAST_IRREGULAR}|{_AUTO_BOUND_SOUND_PRESENT}|{_AUTO_SOUND_PAST})|{_AUTO_SOUND_LEXICAL_VERB})")
_AUTO_LANDMARK_PARTICIPLE = lazy_compile(
    rf"^(?!(?:{_AUTO_SOUND_PAST}|{_AUTO_BOUND_PAST_IRREGULAR})\b)[a-z]+ed\s+(?:by|with)\s+(?:[\w'-]+\s+){{1,5}}{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}", re.I)
# Sound and manner complements support a matrix predicate. A passive
# landmark such as "the screen carried by a porter" licenses a local agent.
_AUTO_SOUND_ADJUNCT = lazy_compile(
    rf"^(?:swelled|pulsed|throbbed|vibrated|reverberated|resounded|faded|rumbled)\s+"
    rf"(?:by\s+(?:degrees|stages)|with\s+(?:[\w'-]+\s+){{0,4}}"
    rf"(?:rumble|throb|beat|roar|hum|rhythm|pulse|force|intensity|volume|strength|speed))"
    rf"\s+{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}", re.I)
_AUTO_CARRIED_LANDMARK = lazy_compile(
    rf"^carried\s+by\s+(?:an?|the)\s+(?:[\w'-]+\s+){{0,2}}"
    rf"(?:caretaker|porter|guard|worker|bearer|watchman)\s+{_AUTO_SOUND_FREQUENCY}{_AUTO_SOUND_CLAUSE_END}", re.I)
_AUTO_READING_GRAMMARS = {
    CLAUSE_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_CLAUSE_PREPS, _AUTO_VOICED_MANNER, _AUTO_SOUND_FINITE),
    READING_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_READING_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_SILENT_MANNER}",
        rf"{_AUTO_SOUND_FINITE}|(?:never|no\s+longer)\s+[a-z]+(?=\s+(?:her|him|us|them|me|the|an?)\b)|"
        r"cannot|did|does|do|have|should|need|"
        r"(?:did|does|do|had|has|have|is|are|was|were|would|could|should|must|ca|wo)n['’]t", current=True),
    # A word in a location can look exactly like a past or present verb.
    # Require a right complement for lexical predicates, including irregulars.
    READER_EVENT_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_READER_EVENT_FINITE, current=True, bound=True, reader_event=True),
    ADJACENT_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_ADJACENT_FINITE, current=True, bound=True, reader_event=True, adjacent=True),
    REFERENCE_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_GROUNDED_FREQUENCY_FINITE, current=True, bound=True, reader_event=True, adjacent=True),
    True: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_SCOPED_FREQUENCY_FINITE, current=True, bound=True, reader_event=True, adjacent=True),
    BOUND_AUTO_QUOTE_ROLES: _compile_auto_reading_grammar(
        _AUTO_BOUND_PREPS,
        rf"{_AUTO_VOICED_MANNER}|in\s+(?:unison|chorus)|{_AUTO_BOUND_SILENT_MANNER}",
        _AUTO_BOUND_FINITE, current=True, bound=True),
}
_AUTO_READING_GRAMMARS[REPORT_SUBJECT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[MATRIX_REPORT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[TIMED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[HOST_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ORDERED_ASIDE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ASIDE_SPAN_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[MAIN_CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[ASSERTION_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[TIME_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[EVENT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[DEVICE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[UTTERANCE_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[CONTEXT_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[SCOPED_AUTO_QUOTE_ROLES] = _AUTO_READING_GRAMMARS[True]


def _compile_auto_reporting_clauses(subject, attachment, location, *, inverted=None):
    subject_verb = rf"(?P<subject>{subject}){attachment}{_AUTO_ADVERBS}\s+{_AUTO_TAG_VERB}"
    lead = rf"\b{subject_verb}{_AUTO_ADVERBS}(?:\s+{location})?\s*(?:[:,]\s*)?$"
    tail = (rf"^\s*(?:[,;:]\s*)?(?:{subject_verb}{_AUTO_ADVERBS}|"
            rf"(?:{_AUTO_MODIFIER}\s+){{0,2}}{_AUTO_TAG_VERB}\s+(?P<inverted>{inverted or subject})"
            rf"(?P<adverbs>{_AUTO_ADVERBS}))(?:\s+{location})?(?=\s*[,.;:!?]|\s*$)")
    return lazy_compile(lead), lazy_compile(tail)


_AUTO_TITLE = rf"(?i:{_TAG_DOTTED_TITLE}|{'|'.join(sorted(NAME_TITLE_PREFIXES - {'the', 'his', 'her'}))})"
_AUTO_NAMED_SUBJECT = rf"(?:{_AUTO_TITLE}\s+{_TAG_WORD}(?:\s+{_TAG_WORD}){{0,2}}?|{_AUTO_ATTACHED_SUBJECT})"
_AUTO_REPORTING_ADJUNCT = rf"(?:{_AUTO_QUALIFIED_LOCATION}|(?i:in (?:unison|chorus)))"
_AUTO_REPORTING_CLAUSES = {
    GROUNDED_AUTO_QUOTE_ROLES: (_AUTO_GROUNDED_LEAD, _AUTO_GROUNDED_TAIL),
    ATTACHED_AUTO_QUOTE_ROLES: _compile_auto_reporting_clauses(
        _AUTO_ATTACHED_SUBJECT, rf"(?:\s+{_AUTO_LOCATION})?", _AUTO_LOCATION),
    GOVERNING_AUTO_QUOTE_ROLES: _compile_auto_reporting_clauses(
        _AUTO_NAMED_SUBJECT, _AUTO_SUBJECT_ATTACHMENT, _AUTO_QUALIFIED_LOCATION),
    True: _compile_auto_reporting_clauses(
        _AUTO_NAMED_SUBJECT, _AUTO_SUBJECT_ATTACHMENT, _AUTO_REPORTING_ADJUNCT,
        # Read through a dotted title and initials. Leave a trailing adverb to the tag.
        # "King" is a title before a capital. In "Tom King quietly" it is the surname.
        inverted=rf"(?:{_AUTO_NAMED_SUBJECT}|(?P<proper_name>{_TAG_WORD}\s+"
                 rf"(?:(?i:{_TAG_INITIALS})|(?:{_AUTO_TITLE}\s+(?=[^\Wa-z\d_]))?{_TAG_WORD}(?:\s+{_TAG_WORD})??)))"),
}
_AUTO_REPORTING_CLAUSES[CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
_AUTO_REPORTING_CLAUSES[BOUND_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
_AUTO_REPORTING_CLAUSES[REPORT_SUBJECT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[MATRIX_REPORT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[TIMED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[HOST_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ORDERED_ASIDE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ASIDE_SPAN_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[MAIN_CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ASSERTION_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[TIME_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[EVENT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[DEVICE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[UTTERANCE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[CONTEXT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[SCOPED_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[REFERENCE_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[ADJACENT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[READER_EVENT_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
_AUTO_REPORTING_CLAUSES[READING_AUTO_QUOTE_ROLES] = _AUTO_REPORTING_CLAUSES[True]
