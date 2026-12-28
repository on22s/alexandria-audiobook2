"""Decide whether the noun beside a quotation is something that a person says or hears.

Part of the roxy_auto_quote_roles split (#4403).
"""

import re
from english_noun_heads import HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS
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
    HOST_PREDICATE_AUTO_QUOTE_ROLES,
    MAIN_CLAUSE_AUTO_QUOTE_ROLES,
    MATRIX_REPORT_AUTO_QUOTE_ROLES,
    ORDERED_ASIDE_AUTO_QUOTE_ROLES,
    QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES,
    READER_EVENT_AUTO_QUOTE_ROLES,
    REFERENCE_AUTO_QUOTE_ROLES,
    REPORT_SUBJECT_AUTO_QUOTE_ROLES,
    SCOPED_AUTO_QUOTE_ROLES,
    TIMED_QUALIFIER_AUTO_QUOTE_ROLES,
    TIME_AUTO_QUOTE_ROLES,
    UTTERANCE_AUTO_QUOTE_ROLES,
    _AUTO_CLAUSE_SHAPED_BODY,
    _AUTO_FINITE_VERB,
    _AUTO_LEAD_WINDOW,
    _AUTO_MODIFIER,
    _AUTO_SENTENCE_BREAK,
    _AUTO_SENTENCE_REACH,
    _AUTO_SPEECH_VERB,
    _AUTO_TEXT_PART_WORDS,
    _AUTO_WRITTEN_MEDIA_WORDS,
    _AUTO_WRITTEN_VERB_WORDS,
    _AUTO_WRITTEN_VETO,
    _HISTORY_PAST_VERB,
    _IRREGULAR_HUMAN_PLURALS,
    _POSSESSIVE,
    _REPORTING_SUBJECT,
    _SENTENCE_OPENING_WORDS,
    _TAG_ABBREVIATIONS,
)
from roxy_speaker_phrases import _matches_noun_set
from lara_written_quote_roles import (
    ATTACHED_AUTO_QUOTE_ROLES,
    CLAUSE_AUTO_QUOTE_ROLES,
    GOVERNING_AUTO_QUOTE_ROLES,
    READING_AUTO_QUOTE_ROLES,
    _AUTO_LOCATION,
    _AUTO_NOMINAL,
    _AUTO_QUALIFIED_LOCATION,
    _AUTO_TITLE_MINOR_WORDS,
    _AUTO_VOCAL_SOURCES,
)


def _is_auto_quoted_noun_modifier(text, start, end):
    """Whether the parse of its sentence reads the quote at text[start:end + 1]
    as a modifier of the noun after it (#2759). No parser means False."""
    first = max(0, start - _AUTO_SENTENCE_REACH)
    for brk in _AUTO_SENTENCE_BREAK.finditer(text, first, start):
        first = brk.end()
    first += len(text[first:start]) - len(text[first:start].lstrip())
    stop = min(len(text), end + 1 + _AUTO_SENTENCE_REACH)
    brk = _AUTO_SENTENCE_BREAK.search(text, end + 1, stop)
    if brk:
        stop = brk.end()
    import quote_role_parser
    return quote_role_parser.is_quoted_noun_modifier(text[first:stop], start - first, end - first)
# The subject and reporting verb must belong to this quotation; a tag in a
# preceding sentence or beside a neighbouring quote cannot lend its role.
_AUTO_SPEECH_LEAD = lazy_compile(
    rf"\b{_REPORTING_SUBJECT}\s+(?i:{_AUTO_SPEECH_VERB})\b\s*(?:[,:]\s*)?$")
_AUTO_VOCAL_NOUNS = frozenset({
    "bark", "bawl", "bellow", "chant", "cheer", "croak", "cry", "curse", "exclamation", "gasp", "groan",
    "growl", "grumble", "grunt", "hiss", "holler", "howl", "jeer", "laugh", "moan", "murmur", "mutter", "oath",
    "outburst", "roar", "scream", "screech", "shout", "shriek", "sigh", "snarl", "sob", "squeak", "squeal",
    "utterance", "wail", "whimper", "whisper", "whoop", "yell", "yelp",
})
_AUTO_DUAL_USE_NOUNS = frozenset({
    "accusation", "announcement", "answer", "apology", "appeal", "boast", "call", "challenge", "command", "comment",
    "complaint", "confession", "demand", "denial", "farewell", "greeting", "insult", "interjection", "objection",
    "order", "plea", "prayer", "promise", "protest", "query", "question", "remark", "reply", "request", "response",
    "retort", "suggestion", "taunt", "threat", "warning",
})
_AUTO_MENTAL_NOUNS = frozenset({"fear", "feeling", "idea", "thought", "worry"})
# No "sound" here: `a "Bang!" sound` is a noise, and nobody says it.
_AUTO_MEDIA_NOUNS = frozenset({"voice"})
_AUTO_UTTERANCE_HEAD = lazy_compile(
    r"^[ \t]+(?:(?:battle|war|rallying|desperate|distress)[ \t]+)?(?P<head>[a-z]+)(?![\w’'-])", re.I)
# Retain the relative-clause label rule for native Auto while older policies
# keep their saved reading via earlier_reading=True.
_AUTO_LABEL_RELATIVE = lazy_compile(
    r"\s+(?:[a-z]+\s+)?(?:(?:button|lever|mode|sign|label|icon|field|experiment)s?|box(?:es)?)"
    r"\s+(?:that|which)\b", re.I)

_AUTO_CLAUSE_INTRODUCER = frozenset({
    "after", "against", "along", "although", "among", "and", "around", "as", "at", "because", "before", "behind",
    "below", "beneath", "beside", "between", "beyond", "but", "by", "despite", "during", "except", "for", "from",
    "if", "in", "inside", "into", "near", "nor", "of", "off", "on", "onto", "or", "outside", "over", "past",
    "since", "so", "than", "that", "then", "though", "through", "throughout", "till", "to", "toward", "towards",
    "under", "unless", "until", "upon", "via", "when", "where", "whereas", "which", "while", "who", "whom",
    "whose", "with", "within", "without", "yet",
})
_AUTO_PERSONAL_PRONOUNS = frozenset({"i", "you", "he", "she", "we", "they"})
_AUTO_PLAIN_DETERMINERS = frozenset({"the", "a", "an", "his", "her", "my", "our", "their", "your"})
_AUTO_HONORIFICS = frozenset({
    "mr", "mrs", "ms", "miss", "dr", "prof", "capt", "captain", "col", "colonel", "gen", "general", "lt",
    "lieutenant", "sgt", "sergeant", "maj", "major", "rev", "sir", "lady", "lord", "king", "queen", "prince",
    "princess", "judge", "insp", "inspector", "admiral", "commander", "chief", "boss", "coach", "father", "mother",
    "brother", "sister", "aunt", "uncle", "corporal", "officer", "warden", "sheriff", "constable",
})
_AUTO_PLAIN_NAME_ADJS = frozenset({
    "old", "young", "little", "big", "poor", "good", "tall", "small", "quiet", "pale", "blind", "elderly",
    "tired", "stern", "calm", "angry", "brave",
})
_AUTO_EXTRA_SPEAKER_NOUNS = frozenset(
    "actor admiral announcer assistant auctioneer audience bandit bosun boss cadet captain chief choir chorus "
    "coach colonel commander conductor constable corporal crier crowd demon doctor dragon driver dwarf elf enemy "
    "emperor empress ensemble ghost giant goalie goblin guide gunner headmaster headmistress helmsman herald "
    "hunter king knight lady leader lieutenant lifeguard lookout lord major marshal messenger mob officer orc "
    "parrot pilot player postman prince princess queen ranger recruit referee rider scout sentinel sentry sheriff "
    "signalman singer skipper spirit stationmaster stranger thief troll twin umpire veteran volunteer warden "
    "wizard witch".split())
_AUTO_SPEAKER_NOUNS = _HUMAN_ROLE_NOUNS | _AUTO_VOCAL_SOURCES | _AUTO_EXTRA_SPEAKER_NOUNS
_AUTO_FIGURATIVE_VETO = lazy_compile(
    r"\b(?:ages|centuries|dreams?|ears?|fictional|generations?|heads?|hearts?|imaginary|imaginations?|memor(?:y|ies)|minds?|"
    r"nightmares?|skulls?|souls?|thoughts?|years|childhood|the\s+past)\b",
    re.I,
)
_AUTO_UNCERTAIN_ADVERBS = (
    "allegedly apparently arguably evidently hypothetically maybe perhaps possibly probably presumably purportedly "
    "reportedly seemingly supposedly")
_AUTO_NON_NAME_WORDS = _SENTENCE_OPENING_WORDS | _AUTO_CLAUSE_INTRODUCER | frozenset(_AUTO_UNCERTAIN_ADVERBS.split()) | frozenset(
    "all another any anything both each either every everything few first second third fourth fifth sixth seventh "
    "eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth "
    "twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth hundredth one two three four five "
    "six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
    "thirty forty fifty sixty seventy eighty ninety hundred thousand zero half here inside many more most much "
    "neither nobody none nothing now other others out outside overhead several some something such there today "
    "tomorrow tonight upstairs downstairs yesterday it this that these those what which whose words "
    "red blue green yellow black white grey gray brown orange pink purple main front back top bottom upper lower "
    "east west north south central grand last next final closing opening previous earlier "
    "warning order command call cry alarm bell beacon siren plinth street road lane avenue square hall house park "
    "bridge gate tower room school church station tribune times standard gazette chronicle courier post star sun "
    "mirror observer guardian bulletin press news daily weekly monthly evening morning night day noon dawn dusk "
    "afternoon winter spring summer autumn monday tuesday wednesday thursday friday saturday sunday "
    "christmas easter genesis exodus hamlet macbeth othello iliad odyssey bible "
    "windows facebook twitter google instagram reddit wikipedia youtube "
    "leviticus deuteronomy numbers chronicles ecclesiastes corinthians galatians ephesians philippians "
    "colossians thessalonians hebrews revelation proverbs romans lamentations "
    "amendment badges lights option panel plan standing "
    "did do does had has have is are was were could should would might must shall "
    "guess pity surely suppose supposing "
    "imagine assuming provided providing pretend wish lest whether nearly almost hardly scarcely barely rarely "
    "seldom never can cannot assume conceivably purportedly theoretically ideally let likely say seemingly "
    "arguably doubtful doubtless evidently granted hopefully potentially reputedly "
    "once whenever wherever "
    "android chrome excel firefox linux outlook safari slack reuters variety vogue punch".split())
_AUTO_WRITTEN_WORD_RE = lazy_compile(
    rf"(?:{_AUTO_WRITTEN_MEDIA_WORDS}|{_AUTO_TEXT_PART_WORDS}|{_AUTO_WRITTEN_VERB_WORDS}|"
    r"wood|wooden|stone|paper|metal|brass|plastic|glass|will)",
    re.I,
)
_AUTO_ROMAN_NUMERAL_RE = lazy_compile(r"(?:II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV|[IVXLC]{2,})")

_AUTO_THREE_DOTS = lazy_compile(r"(?:\.[^\S\n]*){2,}\.")
_AUTO_DOT_FOOTNOTE = lazy_compile(
    r"(?P<stop>[.!?…])(?P<closers>[\"”’')]*)"
    r"(?:[^\S\n]*(?:[*§¶†‡‖ªº¹²³⁰ⁱ⁴-⁹ᵃ-ᶻ]|\[(?:\d+|[*§¶†‡]|[a-z])\]))+(?=\s|[^\Wa-z\d_])")
_AUTO_EXTRA_ABBREVS = _TAG_ABBREVIATIONS | frozenset({
    "mr", "mrs", "ms", "dr", "rev", "messrs", "insp", "sra", "srta", "mme", "ltd",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})
_AUTO_TITLE_DOT = lazy_compile(r"(?<![\w’'-])(?P<word>[^\W\d_]{1,6})\.(?=\s+(?P<next>[^\W\d_]+))")
_AUTO_SENTENCE_SPLIT = lazy_compile(r"[.!?…][\"”’')\]]*\s+(?=\W*[^\Wa-z\d_]|$)|\n[^\S\n]*\n")

_AUTO_HEARD_LEAD = lazy_compile(
    r"^(?P<subject>.+?)\s+(?:(?:barely|faintly|suddenly|clearly|just|only)\s+)?"
    r"(?:hears?|heard|overhears?|overheard)(?:\s+(?:barely|faintly|suddenly|clearly|just|only))?\s+$",
    re.I,
)
# "Nearly", "rarely", and "silently" also end in -ly, but nobody hears that order.
_AUTO_DELIVERY_ADVERB = (
    r"again|also|angrily|anxiously|bitterly|boldly|breathlessly|briskly|brusquely|calmly|cheerfully|clearly|coldly|"
    r"coolly|crossly|curtly|desperately|eagerly|excitedly|faintly|fiercely|finally|firmly|frantically|furiously|gently|"
    r"gravely|grimly|gruffly|harshly|hastily|hoarsely|hurriedly|immediately|impatiently|instantly|just|loudly|"
    r"nervously|only|politely|promptly|proudly|quickly|quietly|roughly|sadly|sharply|shrilly|slowly|softly|solemnly|"
    r"sternly|stiffly|suddenly|then|urgently|warmly|weakly|wearily|wildly")
_AUTO_ISSUING_VERB = lazy_compile(
    rf"^(?P<subject>.+?)\s+(?:(?:{_AUTO_DELIVERY_ADVERB})\s+)?"
    r"(?:(?P<unspecified>gave|gives|issued|issues)|"
    r"barked|barks|bawled|bellowed|bellows|called(?:\s+out)?|calls(?:\s+out)?|cried|cries|"
    r"growled|grumbled|grunted|hissed|hollered|howled|let\s+out|lets\s+out|murmured|muttered|"
    r"roared|screamed|screeched|shouted|shouts|shrieked|snapped|snarled|sobbed|squeaked|squealed|uttered|utters|"
    r"wailed|whispered|whispers|whooped|yelled|yells|yelped)\s+$",
    re.I,
)
_AUTO_OPEN_PLACE_WORD = frozenset(
    "air alley alleyway attic balcony camp canyon cave cellar corridor courtyard darkness deck distance doorway "
    "entrance entry field fog forest garden gate hall hallway hill hills indoors kitchen mist outside porch "
    "road roof room shadows ship square stair stairs stairway street tent tower tunnel upstairs downstairs "
    "valley well woods yard".split())
_AUTO_NOISE_WORD = frozenset("din noise rain silence stillness storm surf wind".split())
# "Heard ... from the window" is a voice. "The 'Sold out!' order came from the window" can be a card in it.
_AUTO_HEARD_PLACE_WORD = frozenset(
    "barn beach bridge cabin castle cliff crossroads dark dock door farm fort harbor harbour house island jungle "
    "lake lane market night pew pier platform quay river rocks shed shore sky station trees trench village wharf "
    "window".split())
_AUTO_SPOKEN_CHANNEL = frozenset({"intercom", "loudspeaker", "megaphone", "mic", "microphone", "pa", "phone", "radio", "speaker", "telephone"})
_AUTO_HEARD_RELATIVE = lazy_compile(
    r"\s+(?:that|which)\s+(?:burst|came|drifted|echoed|rang|rose|sounded|floated|carried|boomed|pierced|cut|"
    r"shattered|followed|woke|startled|made|stopped|reached|hit|struck)\b",
    re.I,
)
# What may follow the noun is closed: the clause ends, or each phrase up to its
# end names an open place, a channel, a speaker, or a listener. "At the gate"
# is open; "in the third panel" and "at the foot of the decree" are not.
_AUTO_PLACE_PREP = (
    r"(?:above|across|around|at|behind|below|down|from|in|inside|into|near|off|out\s+of|outside|over|through|to|towards?|up)")
# "As he ran" and "as the roof fell" are clauses. "As three flashes of light" says how the order looked.
_AUTO_PHRASE_STOP = (
    r"\s*(?:[,.;:!?…]|--|[—–]|$)|\s+(?:and|before|but|until|when|while)\b|"
    r"\s+(?:just\s+)?as\s+(?:(?:he|i|she|they|we|you)|"
    rf"(?:(?:the|his|her|my|our|their|your)\s+[\w’'-]+|(?-i:[A-Z])[\w’'-]*)\s+{_HISTORY_PAST_VERB})\b")
_AUTO_NOD_DELIVERY = lazy_compile(r"(?:\s*,\s*|\s+)with\s+a\s+nod\b", re.I)
_AUTO_PLACE_STEP = lazy_compile(
    rf"\s+(?P<prep>{_AUTO_PLACE_PREP})\s+(?:(?:behind|beyond|inside|near|outside)\s+)?"
    rf"(?:(?:the|an?|his|her|my|our|their|your)\s+)?(?:(?!no\b)[a-z][\w’'-]*\s+){{0,2}}?(?P<head>[^\W\d_][\w’'-]*)"
    rf"(?=\s+{_AUTO_PLACE_PREP}\s|{_AUTO_NOD_DELIVERY.pattern}|{_AUTO_PHRASE_STOP})",
    re.I,
)
_AUTO_PHRASE_END = lazy_compile(_AUTO_PHRASE_STOP, re.I)
_AUTO_SILENT_DELIVERY = lazy_compile(
    r"\b(?:hand\s+signals?|sign\s+language|silent\s+gestures?|raised\s+hand|"
    r"without\s+(?:speaking|saying\s+(?:a|one)\s+word)|before\s+(?:anyone|anybody)\s+spoke)\b",
    re.I,
)
_AUTO_SILENT_DELIVERY_START = lazy_compile(
    r"\s*(?:[,;:—–]\s*)?(?:in\s+(?:(?:complete|total)\s+)?silence|silently|wordlessly|saying\s+nothing(?!\s+(?:else|more)\b)|"
    r"without\s+(?:a\s+(?:murmur|sound|whisper|word)(?!\s+(?:from|of)\b)|"
    r"(?:making|saying|uttering)\s+(?:anything|a\s+(?:single\s+)?(?:noise|sound|thing|word)))|"
    rf"(?:without|never)\s+(?:(?:even|ever)\s+)?(?:opening|moving)\s+{_POSSESSIVE}\s+(?:lips|mouth)|"
    rf"(?:and\s+)?{_POSSESSIVE}\s+(?:lips|mouth)\s+never\s+(?:moved|moving|opened|opening)|"
    rf"(?:but\s+)?not\s+(?:in|with)\s+{_POSSESSIVE}\s+voice(?=\s*[.!?…]?\s*$)|"
    r"mouthing\s+(?:it|the\s+words)|using\s+gestures?|"
    r"by\s+(?:blinking|flashing\s+a\s+light|(?:raising|holding\s+up)\s+(?:a|one|two|three|four|five)\s+fingers?|"
    rf"shaking\s+{_POSSESSIVE}\s+head))\b",
    re.I,
)
_AUTO_TAIL_ADVERB = (
    r"(?:\s+(?:again|once\s+more|twice|loud\s+and\s+clear|clearly|faintly|loudly|sharply|softly|suddenly|for\s+miles)(?![\w’'-]))?")
_AUTO_BARE_VOCAL_PREDICATE = lazy_compile(r"\s+(?:rang|echoed|sounded)\s*(?:[.!?…]|$)", re.I)
# The rest of the clause is closed as well. "Rose from the crowd" is a voice,
# "rose from forty percent" is a poll, and "was shouted down" is no quotation.
_AUTO_SUBJECT_AUDIBLE_TAIL = lazy_compile(
    r"^\s+(?:"
    r"(?:burst(?:s|ed|ing)?|rang|ring(?:s|ing)?|rose|boomed|drifted|floated|wafted|sounded)"
    rf"(?=\s+{_AUTO_PLACE_PREP}\s)|"
    r"burst(?:s|ed|ing)?\s+(?:forth|out)|(?:rang|ring(?:s|ing)?|boomed|drifted|floated)\s+out(?:\s+in\s+(?:complete|total)\s+silence)?|"
    r"sounded\s+(?:close|faint|loud|near|sharp)|"
    r"(?:pierced|cut\s+through)\s+the\s+(?:air|dark|darkness|fog|mist|night|noise|quiet|silence|stillness)|"
    r"(?:broke|shattered)\s+the\s+(?:quiet|silence|stillness)|"
    r"filled\s+the\s+(?:air|alley|courtyard|hall|hallway|room|street|yard)|"
    r"(?:was|were)\s+(?:barked|bellowed|cried|heard|hollered|howled|murmured|muttered|roared|screamed|shouted|shrieked|whispered|yelled)"
    rf"){_AUTO_TAIL_ADVERB}(?![\w’'-])",
    re.I,
)
_AUTO_MOVED_VERB = lazy_compile(
    rf"\s+(?:came|echo(?:es|ed|ing)?)(?:\s+(?:back|down|out|up)(?=\s+from\b))?"
    rf"(?P<out>\s+out(?={_AUTO_PHRASE_STOP}))?(?!\s+(?:at|to|towards?|into)\b)",
    re.I,
)
_AUTO_THOUGHT_TAIL = lazy_compile(
    r"^\s+(?:suddenly\s+)?(?:"
    r"(?:buzzed|burned|came|crept|crossed|darted|echoed|entered|flashed|gnawed|hit|leapt|lingered|passed|popped|"
    r"raced|ran|rang|settled|shot|spun|stayed|stole|struck|stuck|tugged|weighed)\s+"
    r"(?:across|in|inside|into|through|to)\s+(?:his|her|my|our|their|your|(?-i:[A-Z])[\w’'-]*[’']s)\s+"
    r"(?:brains?|chests?|heads?|hearts?|minds?|thoughts?)\b|"
    r"(?:crossed|crosses|entered|enters)\s+(?:his|her|my|our|their|your|(?-i:[A-Z])[\w’'-]*[’']s)\s+minds?\b|"
    r"(?:kept|would\s+not\s+stop|couldn[’']t\s+stop)\s+(?:echoing|playing|repeating|ringing|running)\s+"
    r"(?:in|through)\s+(?:his|her|my|our|their|your)\s+(?:heads?|minds?|thoughts?)\b|"
    r"(?:struck|hit|(?:came|occurred)\s+to)\s+(?:her|him|me|them|us)\b|"
    r"(?:never\s+left|would\s+not\s+leave)\s+(?:his|her|my|our|their|your)\s+(?:heads?|minds?)\b|"
    r"was\s+(?:all\s+(?:he|she|they|i|we)\s+could\s+think|unspoken|silent)\b"
    r")",
    re.I,
)
# "Too faint to read aloud" and "impossible to read aloud" say that nobody read it.
_AUTO_ALOUD_TAIL = lazy_compile(
    r"^\s+(?:"
    rf"(?P<done>(?:is|was|were|are)\s+(?:(?:{_AUTO_DELIVERY_ADVERB})\s+)?read"
    rf"(?:\s+(?:{_AUTO_DELIVERY_ADVERB}))?|"
    r"(?:he|she|they|we|i|you|(?-i:[A-Z])[\w’'-]*)\s+managed\s+to\s+read(?:\s+(?:it|them))?)|"
    r"(?:(?:is|was|were|are|proved|remained|seemed|looked)\s+)?(?:(?:so|very|quite|fairly|rather)\s+){0,2}"
    r"(?:hard|harder|easy|easier|difficult|tough|tougher)\s+"
    r"(?:for\s+[\w’'-]+(?:\s+[\w’'-]+){0,3}\s+)?to\s+read"
    r")\s+"
    r"(?:out\s+loud|aloud|"
    r"out\s+(?:tonight|today|tomorrow|yesterday|again|later|now|quietly|softly|slowly|clearly|twice|once|"
    r"in\s+public|to\s+(?:me|him|her|us|them|the\s+(?:boys|children|class|council|court|crew|crowd|girls|group|"
    r"guards?|hall|jury|men|others|room|troops)|(?-i:[A-Z])[\w’'-]*)))\b",
    re.I,
)
# "Read aloud by nobody" and "hard to read aloud, so she skipped it" take the reading back.
_AUTO_ALOUD_PHRASE = lazy_compile(
    r"(?:\s+(?:(?:just|only)(?:\s+(?:once|twice)\b|(?=\s+(?:at|by|in|to)\b))|"
    r"(?!(?:0|and|as|because|but|few|if|neither|never|no|nobody|none|nor|not|nowhere|only|or|so|than|that|though|unless|until|"
    r"when|which|while|without|yet|zero)\b)[\w’'-]+)){0,8}(?:\s*(?P<stop>[.!?…]|$))?", re.I)
_AUTO_HEDGE_ADVERB = "|".join(_AUTO_UNCERTAIN_ADVERBS.split())
_AUTO_HEDGE_ASIDE_VERB = (
    r"(?:appears?|appeared|believes?|believed|claims?|claimed|guess(?:ed|es)?|hope[ds]?|"
    r"imagine[ds]?|seems?|seemed|suppose[ds]?|thinks?|thought)"
)
_AUTO_UNCONFIRMED_READ = lazy_compile(
    rf"\b(?:{_AUTO_HEDGE_ADVERB}|but\b(?!\s+only\s+(?:once|twice)\b)|"
    r"if|in\s+(?:principle|theory)|or\s+(?:so|(?:was|were|is|are)\s+(?:it|they))|"
    rf"only\s+in\b(?!\s+(?:(?:the|an?|his|her|our|their)\s+(?:[\w’'-]+\s+)?)?"
    rf"(?:public|private|{'|'.join(sorted(_AUTO_OPEN_PLACE_WORD | _AUTO_HEARD_PLACE_WORD))})\b)|"
    r"so\s+(?:nobody|no\s+one)|unless|(?:was|were|is|are)n[’']t\s+(?:it|they)|"
    r"(?:i|we)\s+(?:guess|suppose|think)(?=\s*[.!?…]?\s*$))\b|"
    # "Read aloud, I believe" and "read aloud, he claimed" take it back.
    r",\s*(?:he|i|it|she|they|we)\s+[\w’'-]+\s*[.!?…]?\s*$", re.I)
# A comment right after the clause can take it back: "or did it?", "it seemed", "unless it was the wind".
# "Or rather" and "if only faintly" keep it.
_AUTO_UNCERTAIN_ASIDE = lazy_compile(
    rf"\s*(?:or\b(?!\s+(?:even|rather)\b)|if\b(?!\s+(?:only|you)\b)|unless\b|not\s+that\b|"
    r"though\s+(?:no\s+(?:sound|voice|word)|(?:nobody|no\s+one)\s+(?:had\s+)?(?:called|cried|made|said|spoke|spoken))\b|"
    r"(?:is|are|was|were|do|does|did|has|had|would|could)(?:n[’']t)?\s+(?:he|i|it|she|that|there|they|we|you)\b|"
    rf"(?:(?:then\s+again\s*,\s*)?(?:{_AUTO_HEDGE_ADVERB})|"
    rf"(?:he|i|it|she|they|we|you)\s+{_AUTO_HEDGE_ASIDE_VERB})(?=\s*[,!.?…]|\s*$))", re.I)
# "As if she meant it", "even if nobody heard", and "once or twice" doubt nothing.
_AUTO_QUALIFIER_BOUNDARY = lazy_compile(
    r"[,;:—–…]|--|\b(?=(?:and|but|only|then)\b)|(?<!\bas\s)(?<!\beven\s)\b(?=if\b)|"
    r"\b(?=or\s+(?:not|so|thought|imagined|is|are|was|were|do|does|did|has|had|would|could)\b)", re.I)
_AUTO_NEXT_CLAUSE = lazy_compile(r"\s(?:and|as|before|but|until|when|while)\b", re.I)
_AUTO_FURTHER_CLAUSE = lazy_compile(r"\s*(?:and|but|then)\b", re.I)
_AUTO_JOINED_MANNER = lazy_compile(r"\s*(?:and|but)\s+", re.I)
_AUTO_CLAUSE_STOP = lazy_compile(r"\s*(?:[,.;:!?…—–]|$)")
_AUTO_SAME_DELIVERY = lazy_compile(
    r"\s*(?:(?:and|but)\s+)?(?:(?:he|i|she|they|we|you)\s+)?(?:do|does|did)\s+(?:it|so)\s+",
    re.I,
)
_AUTO_IMAGINED_PLACE = rf"(?:an?|the|{_POSSESSIVE})\s+(?:dreams?|head|imagination|mind)"
_AUTO_IMAGINED_DELIVERY = lazy_compile(
    r"\s*(?:(?:and|but)\s+)?(?:(?:it|that)\s+(?:is|was)\s+)?"
    rf"(?:only\s+(?:to\s+(?:herself|himself|myself|ourselves|themselves|yourself|yourselves)\s*,\s*)?"
    rf"(?:in|inside)\s+{_AUTO_IMAGINED_PLACE}\b"
    rf"(?!\s+that\b)|(?:which|that)\s+never\s+(?:left|leaves)\s+{_AUTO_IMAGINED_PLACE}\b|"
    rf"(?:it|the\s+words)\s+(?:never\s+left|did\s+not\s+leave)\s+{_POSSESSIVE}\s+(?:lips|mouth)\b)",
    re.I)
_AUTO_SPOKEN_PARTICIPLE = (
    r"adding|barking|calling|crying|declaring|hissing|murmuring|saying(?!\s+(?:not|nothing)\b)|shouting|speaking|warning|whispering|yelling"
)
_AUTO_EXCLUSIVE_METHOD = lazy_compile(r"\s*(?:(?:,|--|[—–…])\s*)?(?:(?:and|but)\s+)?only\s+by\s+", re.I)
_AUTO_SPOKEN_CHANNEL_PATTERN = "|".join(sorted(_AUTO_SPOKEN_CHANNEL))
_AUTO_SPOKEN_METHOD = lazy_compile(
    rf"(?:{_AUTO_SPOKEN_PARTICIPLE}|(?:the\s+)?(?:{_AUTO_SPOKEN_CHANNEL_PATTERN}))\b", re.I)
_AUTO_ASIDE_START = r"\s*(?:,|--|[—–…])\s*"
_AUTO_ASIDE_ADVERBS = lazy_compile(
    rf"{_AUTO_ASIDE_START}(?!only\b)(?:{_AUTO_DELIVERY_ADVERB})\b"
    rf"(?:\s+(?:(?:and|but)\s+)?(?:{_AUTO_DELIVERY_ADVERB}|[a-z]+ly)\b)*", re.I)
_AUTO_ASIDE_METHOD = lazy_compile(
    rf"\s+(?:(?P<spoken>{_AUTO_SPOKEN_PARTICIPLE})\b|(?P<by>by)\s+|(?:an?|with|[\w’'-]+ing)\b)", re.I)
# "Gave the order" does not say that anybody spoke. After a comma or dash, a new clause or a voice keeps it spoken.
# "With a curt nod", "by lamp", and "signed and sealed" do not.
_AUTO_SPOKEN_ASIDE = lazy_compile(
    rf"{_AUTO_ASIDE_START}(?:(?![\w\s])|(?!only\b)"
    r"(?:and|as|because|but|for|however|loud|so|then|until|when|which|while|who|"
    rf"(?:{_AUTO_SPOKEN_PARTICIPLE})|"
    r"not\s+(?:he|her|him|i|me|she|them|they|us|we|you)|saying\s+nothing\s+(?:else|more)|without\s+a\s+(?:sound|word)\s+(?:from|of)|"
    rf"(?:by|over|through)\s+(?:the\s+)?(?:{_AUTO_SPOKEN_CHANNEL_PATTERN})|"
    r"(?:[\w’'-]+\s+){0,2}(?:his|her|my|our|their|your)\s+voices?|(?:in|with)\s+(?:an?|his|her)\s+(?:[\w’'-]+\s+){0,2}(?:roar|shout|tone|voice|whisper))\b|"
    rf"(?:he|i|she|they|we|you|the\s+[\w’'-]+|(?-i:[A-Z])[\w’'-]*)\s+{_HISTORY_PAST_VERB}\b)", re.I)
_AUTO_VOCATIVE_CLAUSE = lazy_compile(
    r"ah|attention|aye|easy|fire|good(?:bye|\s+(?:day|evening|god|heavens|lord|morning|night))|"
    r"hello|help|hey|hi|hold\s+your\s+fire|hurry|no|now|oh|please|quick|quiet|sorry|take\s+cover|"
    r"thanks|thank\s+you|well|yes|are\s+you\s+there|(?:what|why)\s+now|(?:is|was)\s+(?:it|that|this)\s+you|"
    r"(?:come|get|go|halt|listen|look|move|run|sit|stand|step|stop|wait|wake)"
    r"(?:\s+(?:away|back|down|here|now|out|over|there|up|for\s+me))?",
    re.I,
)
# "It's Captain Vane!" needs the title. "It's Always Sunny!" has none.
_AUTO_TITLE_ADDRESS = lazy_compile(
    rf"(?:here|it|that|there|what|where|who)[’']s\s+(?P<name>(?:{'|'.join(sorted(_AUTO_HONORIFICS))})\b[^!?]*)[!?]",
    re.I,
)
_AUTO_TITLE_CASE_MINOR_WORDS = _AUTO_TITLE_MINOR_WORDS | frozenset({
    "as", "into", "over", "per", "so", "up", "upon", "via", "yet",
})


def _is_title_case_phrase(body):
    """Recognize phrases such as 'I, Robot' and 'A Walk in Winter!'."""
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", body)
    min_words = 2 if "," in body and body.rstrip()[-1:].isalnum() else 3
    if len(words) < min_words or body.isupper():
        return False
    return (words[0][0].isupper() and words[-1][0].isupper()
            and all(word[0].isupper() or word in _AUTO_TITLE_CASE_MINOR_WORDS for word in words[1:-1]))


def _singular_auto_noun(word):
    low = word.casefold()
    if low in _AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS | _AUTO_MENTAL_NOUNS | _AUTO_MEDIA_NOUNS:
        return low
    if low.endswith("ies") and (low[:-3] + "y") in (_AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS | _AUTO_MENTAL_NOUNS):
        return low[:-3] + "y"
    if low.endswith("s") and low[:-1] in (_AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS | _AUTO_MENTAL_NOUNS | _AUTO_MEDIA_NOUNS):
        return low[:-1]
    return ""


def _is_auto_speaker_word(word):
    return word in _AUTO_SPEAKER_NOUNS or _matches_noun_set(word, _AUTO_SPEAKER_NOUNS) or word in _IRREGULAR_HUMAN_PLURALS


def _split_auto_sentences(text):
    """-> the sentences of `text`, keeping abbreviations and single line wraps intact."""
    text = _AUTO_THREE_DOTS.sub("…", text.replace("_", ""))
    text = _AUTO_DOT_FOOTNOTE.sub(lambda m: (m["stop"] if m["stop"] in ".!?" else ".") + m["closers"] + " ", text)
    text = _AUTO_TITLE_DOT.sub(
        lambda m: m["word"] if m["word"].casefold() in _AUTO_EXTRA_ABBREVS and m["next"][0].isupper() else m[0],
        text,
    )
    return _AUTO_SENTENCE_SPLIT.split(text)


def _is_auto_plain_speaker_subject(raw_subject):
    """True only for a short, unpunctuated pronoun, plain name, or animate noun phrase."""
    subject = raw_subject.strip()
    if not subject or re.search(r"[,;:()\[\]—–―\"“”\d\n]|--|[’']s\b|s[’']\b", subject):
        return False
    words = subject.split()
    if not 1 <= len(words) <= 4:
        return False
    if any(w.casefold() in _AUTO_CLAUSE_INTRODUCER for w in words):
        return False
    if len(words) == 1 and words[0].casefold() in _AUTO_PERSONAL_PRONOUNS:
        return True
    first_cf = words[0].casefold()
    if first_cf in _AUTO_PLAIN_DETERMINERS and len(words) >= 2:
        head = words[-1]
        return (
            all(re.fullmatch(r"[a-z][a-z’'-]*", w) and not _AUTO_WRITTEN_WORD_RE.fullmatch(w) for w in words[1:-1])
            and bool(re.fullmatch(r"[a-z][a-z'-]*", head))
            and not _AUTO_WRITTEN_WORD_RE.fullmatch(head)
            and _is_auto_speaker_word(head)
        )
    rest = words[1:] if len(words) >= 2 and (first_cf.rstrip(".") in _AUTO_HONORIFICS or first_cf in _AUTO_PLAIN_NAME_ADJS) else words
    if not 1 <= len(rest) <= 2:
        return False
    # "Plan B" and "General Orders" are not people. An initial needs a title: "Mr. K".
    return all(
        w[0].isupper()
        and (len(w) > 1 or len(rest) < len(words))
        and not _singular_auto_noun(w)
        and bool(re.fullmatch(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*", w))
        and not _AUTO_ROMAN_NUMERAL_RE.fullmatch(w)
        and w.casefold() not in _AUTO_NON_NAME_WORDS
        and not re.search(r"n[’']t$", w)
        and not _AUTO_WRITTEN_WORD_RE.fullmatch(w)
        for w in rest
    )


def _is_auto_open_delivery(tail, *, named=True, audible=False):
    """True when the clause ends after the noun, or names only open places, channels, speakers, and listeners."""
    pos = re.match(_AUTO_TAIL_ADVERB, tail, re.I).end()
    while True:
        if _AUTO_SILENT_DELIVERY_START.match(tail, pos):
            return False
        if not audible and (method := _AUTO_EXCLUSIVE_METHOD.match(tail, pos)):
            return bool(_AUTO_SPOKEN_METHOD.match(tail, method.end()))
        if nod := _AUTO_NOD_DELIVERY.match(tail, pos):
            if not audible:
                return False
            pos = nod.end()
            continue
        if _AUTO_PHRASE_END.match(tail, pos):
            if (comma_place := re.match(r"\s*,", tail[pos:])) and (
                    step := _AUTO_PLACE_STEP.match(tail, pos + comma_place.end())):
                if step["head"].casefold() in _AUTO_OPEN_PLACE_WORD:
                    pos = step.end()
                    continue
            if audible or not re.match(_AUTO_ASIDE_START, tail[pos:]) or _AUTO_SPOKEN_ASIDE.match(tail, pos):
                return True
            if adverbs := _AUTO_ASIDE_ADVERBS.match(tail, pos):
                # The adverbs can describe the gesture rather than the voice.
                method = _AUTO_ASIDE_METHOD.match(tail, adverbs.end())
                if method and method["by"]:
                    return bool(_AUTO_SPOKEN_METHOD.match(tail, method.end()))
                return method is None or bool(method["spoken"])
            return False
        step = _AUTO_PLACE_STEP.match(tail, pos)
        if not step:
            return False
        head = step["head"].casefold()
        if not (head in _AUTO_OPEN_PLACE_WORD or head in _AUTO_SPOKEN_CHANNEL or _is_auto_speaker_word(head)
                or named and (head in _AUTO_HEARD_PLACE_WORD or head in _AUTO_NOISE_WORD)
                or named and head in {"everybody", "everyone", "her", "him", "me", "them", "us", "you"}
                and step["prep"].casefold() not in {"in", "inside", "into"}
                or named and step["prep"].casefold() in {"at", "from", "to", "toward", "towards"}
                and _is_auto_plain_speaker_subject(step["head"])):
            return False
        pos = step.end()


def _is_auto_utterance_noun(prefix, body, suffix, *, article_start=0, quoted_lead=None, suffix_truncated=False):
    """True only when a quote before an utterance or thought noun matches a high-precision allowlist."""
    noun_match = _AUTO_UTTERANCE_HEAD.match(suffix)
    if not noun_match:
        return False
    noun = _singular_auto_noun(noun_match["head"])
    if not noun:
        return False
    # The next sentence says nothing about this quote: "The 'Halt!' cry rang out. He dropped his book."
    tail, *following = _split_auto_sentences(suffix[noun_match.end():])
    # A clipped buffer cannot establish that the sentence has ended.
    if suffix_truncated and not following:
        return False
    # `Help! Help! Help!` is several short sentences and no title.
    if _is_title_case_phrase(body) and not re.search(r"[!?…]\s+\w", body):
        vocative = body.strip()
        title_address = _AUTO_TITLE_ADDRESS.fullmatch(vocative)
        left, comma, right = vocative[:-1].partition(",")
        if not (title_address and _is_auto_plain_speaker_subject(title_address["name"])
                or vocative[-1:] in {"!", "?"} and comma and (
                    _AUTO_VOCATIVE_CLAUSE.fullmatch(left.strip()) and _is_auto_plain_speaker_subject(right)
                    or _AUTO_VOCATIVE_CLAUSE.fullmatch(right.strip()) and _is_auto_plain_speaker_subject(left))):
            return False
    # 'The "right" answer' quotes a word. Speech has a capital or clause punctuation.
    first = re.search(r"\w", body)
    if not (first and first[0].isupper() or _AUTO_CLAUSE_SHAPED_BODY.search(body)):
        return False
    article_width = len(prefix) - article_start
    named_lead = quoted_lead[:-article_width] if quoted_lead is not None else prefix[:article_start]
    sentence = _split_auto_sentences(named_lead[-_AUTO_LEAD_WINDOW:])[-1]
    if _AUTO_WRITTEN_VETO.search(sentence) or _AUTO_SILENT_DELIVERY.search(tail):
        return False
    # A location or nod may come before a qualification. Stop at a later
    # action before its silence or uncertainty can change this event.
    # "Nora gave the order as she always did, without a word": Nora is silent.
    # "Nora heard the cry as he ran, without a sound": the cry is not.
    heard = _AUTO_HEARD_LEAD.match(sentence)
    issued = _AUTO_ISSUING_VERB.match(sentence)
    for boundary in _AUTO_QUALIFIER_BOUNDARY.finditer(tail):
        pos = boundary.end()
        in_next_clause = _AUTO_NEXT_CLAUSE.search(tail[:boundary.start()])
        # "As she wondered if she should go" doubts the going.
        if (boundary[0] or not in_next_clause) and _AUTO_UNCERTAIN_ASIDE.match(tail, pos):
            return False
        if noun not in _AUTO_MENTAL_NOUNS:
            same_delivery = _AUTO_SAME_DELIVERY.match(tail, pos)
            manner = same_delivery.end() if same_delivery else pos
            silent = (same_delivery or not (heard and in_next_clause)) and (
                _AUTO_SILENT_DELIVERY_START.match(tail, manner)
                # "But silently" ends the giving. "And silently they stopped" is about the others.
                or issued and (joined := _AUTO_JOINED_MANNER.match(tail, pos))
                and (manner2 := _AUTO_SILENT_DELIVERY_START.match(tail, joined.end()))
                and _AUTO_CLAUSE_STOP.match(tail, manner2.end()))
            if silent or _AUTO_IMAGINED_DELIVERY.match(tail, manner):
                return False
        if _AUTO_FURTHER_CLAUSE.match(tail, pos):
            break
    if noun in _AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS:
        aloud = _AUTO_ALOUD_TAIL.match(tail)
        if aloud and not sentence.strip():
            remainder = tail[aloud.end():]
            phrase = _AUTO_ALOUD_PHRASE.match(remainder)
            if ((phrase["stop"] is not None
                 or aloud["done"] and re.match(r"\s*[,;:—–]|\s+(?:and|as|but|so|when|while)\b", remainder[phrase.end():]))
                    and not _AUTO_WRITTEN_VETO.search(remainder)
                    and not _AUTO_FIGURATIVE_VETO.search(phrase[0])
                    and not _AUTO_SILENT_DELIVERY_START.match(remainder, phrase.end())
                    and not _AUTO_UNCONFIRMED_READ.search(remainder)):
                return True
    if _AUTO_WRITTEN_VETO.search(tail) or _AUTO_FIGURATIVE_VETO.search(sentence):
        return False
    if noun in _AUTO_MENTAL_NOUNS:
        # `The "New Deal" idea` names a plan. `The "I'm doomed" thought` is a thought.
        is_label = (noun == "idea" and not _AUTO_CLAUSE_SHAPED_BODY.search(body)
                    or re.fullmatch(r"\s*(?:[^\Wa-z_]\w*(?:\s+|$))+", body))
        return not is_label and not sentence.strip() and bool(_AUTO_THOUGHT_TAIL.match(tail))
    if noun == "voice" and not _AUTO_CLAUSE_SHAPED_BODY.search(body):
        return False
    # Rule 1a: heard lead with a clean audible tail.
    if (heard and _is_auto_plain_speaker_subject(heard["subject"])
            and not _AUTO_FIGURATIVE_VETO.search(tail)
            and (_AUTO_HEARD_RELATIVE.match(tail) or _is_auto_open_delivery(tail, audible=True))):
        return True
    # Rule 1b: subject-position utterance noun with an unmistakable audible predicate.
    if not sentence.strip() and not _AUTO_FIGURATIVE_VETO.search(tail):
        audible = _AUTO_SUBJECT_AUDIBLE_TAIL.match(tail)
        # "Shouted by the captain" names the source, as "from the captain" does.
        if (audible and _is_auto_open_delivery(
                    re.sub(r"^\s+by\b", " from", tail[audible.end():], flags=re.I), audible=True)
                or noun in _AUTO_VOCAL_NOUNS and _AUTO_BARE_VOCAL_PREDICATE.match(tail)):
            return True
        moved = _AUTO_MOVED_VERB.match(tail)
        if moved:
            # A cry comes out of a mouth. An order also comes out in print.
            return (noun in _AUTO_VOCAL_NOUNS if moved["out"]
                    else bool(_AUTO_PLACE_STEP.match(tail, moved.end())) and _is_auto_open_delivery(
                        tail[moved.end():], named=False, audible=noun not in _AUTO_DUAL_USE_NOUNS))
    # Rule 2: plain immediate animate/human subject + vocal/issuing verb.
    if noun in _AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS:
        if (issued and _is_auto_plain_speaker_subject(issued["subject"])
                and _is_auto_open_delivery(tail, audible=noun not in _AUTO_DUAL_USE_NOUNS or issued["unspecified"] is None)):
            return True
    return False


def _compile_auto_modified_noun(location):
    return lazy_compile(
        rf"^\s+{_AUTO_NOMINAL}(?:\s+{location})?\s+(?:{_AUTO_MODIFIER}\s+){{0,2}}"
        rf"(?:{_AUTO_FINITE_VERB}|(?!as\b|across\b)[\w'-]+s)\b", re.I)


_AUTO_MODIFIED_NOUN = {
    ATTACHED_AUTO_QUOTE_ROLES: _compile_auto_modified_noun(_AUTO_LOCATION),
    GOVERNING_AUTO_QUOTE_ROLES: _compile_auto_modified_noun(_AUTO_QUALIFIED_LOCATION),
}
_AUTO_MODIFIED_NOUN[True] = _AUTO_MODIFIED_NOUN[GOVERNING_AUTO_QUOTE_ROLES]
_AUTO_MODIFIED_NOUN[CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
_AUTO_MODIFIED_NOUN[BOUND_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
_AUTO_MODIFIED_NOUN[REPORT_SUBJECT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[MATRIX_REPORT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[TIMED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[HOST_PREDICATE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ORDERED_ASIDE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ASIDE_SPAN_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[MAIN_CLAUSE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ASSERTION_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[TIME_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[EVENT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[DEVICE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[UTTERANCE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[CONTEXT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[SCOPED_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[REFERENCE_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[ADJACENT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[READER_EVENT_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
_AUTO_MODIFIED_NOUN[READING_AUTO_QUOTE_ROLES] = _AUTO_MODIFIED_NOUN[True]
