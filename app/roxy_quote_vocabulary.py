"""Shared quote marks, word lists, constants, and lazy patterns for pass_quality."""

import re
from types import MappingProxyType
from collections.abc import Mapping
from typing import NamedTuple
from sieg_chunk_analysis import ChunkAnalysis
from lazy_regex import lazy_compile
from linia_sentence_boundaries import _SENTENCE_STARTERS
from qwen_align import DOTTED_TITLE_PREFIXES
from silent_word_characters import SILENT_WORD_CHARACTERS
from zenith_text_normalization import _APOSTROPHE_VARIANTS
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    LINE_BREAK as _LINE_BREAK,
    PAIRED as _PAIRED,
    QUOTE_MARKS as _DS_QUOTE_MARKS,
    _DASH_ENGLISH_FORMS,
)


_QUOTE_CHARS = set(_DS_QUOTE_MARKS) | {'”'}
# The marks analyze_outer_quote_regions opens a spoken region on; "does this
# chunk contain any" is the question the quotes-only refusal asks.
QUOTE_MARKS = tuple(dict.fromkeys(opener for opener, _closer in _PAIRED))
# A finished sentence before a second opening quote marks a run-on quote (#624).
_SENTENCE_END = set('.!?…。！？')
_CURLY_AND_JAPANESE_CLOSE = ({closer for _opener, closer in _PAIRED
                              if closer not in ('"', '＂', '«', '»')} | {'”'})
_SELF_PAIRED = {'"', '＂'}
# Single-quoted speech normally closes in one paragraph and always within
# this many characters; an opener with no closer nearby is an apostrophe or a stray
# mark, not dialogue. The crystal-coding-time fork found an unbounded `‘` ran to
# the next stray apostrophe in a later paragraph.
_SINGLE_QUOTE_MAX_SPAN = 500
_SINGLE_QUOTE_OPEN_CLOSE = {"\u2018": "\u2019", "'": "'"}
_SINGLE_QUOTE_MARKS = frozenset("\u2018\u2019'")
# A straight single quote also elides: 'tis, 'em, '90s open a word, not speech.
_STRAIGHT_SINGLE_ELISION = lazy_compile(
    r"(?:\d|tis|twas|twere|twill|em|cause|cos|round|bout|til|till|n)(?![A-Za-z])",
    re.IGNORECASE)
# The listed function words: `and`, `of`, `old`, `with`, `the`. Each needs a
# word after it, so a speech cannot end on one, and the elision search never
# takes one as the closer a speech left behind (`said “thanks” to the ol’ man`).
_MID_PHRASE_ELISIONS = frozenset(("an", "o", "ol", "wi", "th"))
# The other-convention pairs a single-quoted speech can quote someone with.
# Derived from dialogue_spans' single PAIRED table (Rule 15) so guillemets and
# corner brackets cannot drift out of this set.
_DOUBLE_QUOTE_PAIRS = tuple(_PAIRED)
_PAIR_OPENERS = frozenset(opener for opener, _closer in _DOUBLE_QUOTE_PAIRS)


_REPORTING_VERBS = (
    r"(?:murmured|whispered|said|replied|answered|asked|cried|shouted|exclaimed)"
)


_PAIRED_CLOSERS = frozenset(closer for _opener, closer in _PAIRED)
_PAIRED_QUOTE_CHARS = frozenset(mark for pair in _PAIRED for mark in pair)


_SINGLE_LINE_BREAK = lazy_compile(r"(?:\r\n|[\r\n\u2028\u2029])[ \t]*")


# Until a closer settles the reading, plain paragraphs can be narration,
# even when the open quotation looks like a letter, verse or a footnote.
_DEFER_UNMARKED_QUOTE_PARAGRAPHS = True


_LEXICAL_LABEL = r"(?:word|term|title|grade|rank|concept|skill|spell)"
_REPORTING_SUBJECT = (
    r"(?:(?i:he|she|they|i|we|you)|"
    r"(?i:the)\s+(?:[\w’'-]+\s+){0,3}[\w’'-]+|"
    r"[A-Z][\w’'-]*(?:\s+[A-Z][\w’'-]*){0,3})"
)
_PERSONAL_PRONOUN_SUBJECT = r"(?i:i|you|he|she|we|they)"
_PROPER_NAME_SUBJECT = r"[A-Z][\w’'-]*(?:\s+[A-Z][\w’'-]*){0,3}"
_LEXICAL_LABEL_CONTEXT = lazy_compile(
    rf"\b(?:the\s+)?{_LEXICAL_LABEL}(?:\s+(?:is|was|of))?\s*$",
    re.IGNORECASE)
_QUOTED_CLAUSE_END = lazy_compile(r"[.!?…。！？,;:，、]\s*$")


# Auto only needs an alternative to its punctuation split when an outer mark
# can belong to narration, or another convention occurs in the narration.
# Keep the original offsets: two occurrences of a word can have different roles.
_AUTO_ARTICLE = lazy_compile(r"\b(?:the|an?|this|that|these|those)\s+$", re.I)
_AUTO_WORDS = lazy_compile(r"\w+(?:['’-]\w+)*|[^\w\s]")
_SYSTEM_WORDS = lazy_compile(r"\.{3}|" + _AUTO_WORDS.pattern)
GROUNDED_AUTO_QUOTE_ROLES = "grounded_v1"
BOUND_AUTO_QUOTE_ROLES = "bound_v1"
READER_EVENT_AUTO_QUOTE_ROLES = "reader_event_v1"
ADJACENT_AUTO_QUOTE_ROLES = "adjacent_v1"
REFERENCE_AUTO_QUOTE_ROLES = "grounded_reference_v1"
DEVICE_AUTO_QUOTE_ROLES = "grounded_device_v1"
ASSERTION_AUTO_QUOTE_ROLES = "assertion_time_v1"
MATRIX_REPORT_AUTO_QUOTE_ROLES = "matrix_report_v1"
REPORT_SUBJECT_AUTO_QUOTE_ROLES = "report_subject_v1"
TIMED_QUALIFIER_AUTO_QUOTE_ROLES = "timed_qualifier_v1"
ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES = "attached_qualifier_v1"
QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES = "qualified_predicate_v1"
HOST_PREDICATE_AUTO_QUOTE_ROLES = "host_predicate_v1"
ORDERED_ASIDE_AUTO_QUOTE_ROLES = "ordered_aside_v1"
ASIDE_SPAN_AUTO_QUOTE_ROLES = "aside_span_v1"
MAIN_CLAUSE_AUTO_QUOTE_ROLES = "main_clause_v1"
TIME_AUTO_QUOTE_ROLES = "event_time_v1"
EVENT_AUTO_QUOTE_ROLES = "device_event_v1"
UTTERANCE_AUTO_QUOTE_ROLES = "utterance_source_v1"
CONTEXT_AUTO_QUOTE_ROLES = "context_reference_v1"
SCOPED_AUTO_QUOTE_ROLES = "scoped_reference_v1"
_AUTO_REPORT_SUBJECT_POLICIES = (True, REPORT_SUBJECT_AUTO_QUOTE_ROLES)
_AUTO_MATRIX_REPORT_POLICIES = (*_AUTO_REPORT_SUBJECT_POLICIES, MATRIX_REPORT_AUTO_QUOTE_ROLES)
_AUTO_TIMED_QUALIFIER_POLICIES = (*_AUTO_MATRIX_REPORT_POLICIES, TIMED_QUALIFIER_AUTO_QUOTE_ROLES)
_AUTO_QUALIFIER_POLICIES = (*_AUTO_TIMED_QUALIFIER_POLICIES, ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES)
_AUTO_SCOPED_POLICIES = (*_AUTO_QUALIFIER_POLICIES, QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES)
_AUTO_HOST_POLICIES = (*_AUTO_SCOPED_POLICIES, HOST_PREDICATE_AUTO_QUOTE_ROLES)
_AUTO_ORDERED_POLICIES = (*_AUTO_HOST_POLICIES, ORDERED_ASIDE_AUTO_QUOTE_ROLES)
_AUTO_ADJACENT_POLICIES = (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES, REFERENCE_AUTO_QUOTE_ROLES, ADJACENT_AUTO_QUOTE_ROLES)
_AUTO_READER_EVENT_POLICIES = (*_AUTO_ADJACENT_POLICIES, READER_EVENT_AUTO_QUOTE_ROLES)
_AUTO_BOUND_POLICIES = (*_AUTO_READER_EVENT_POLICIES, BOUND_AUTO_QUOTE_ROLES)


_AUTO_CONTEXT = 120
_AUTO_BOUND_CONTEXT = 240
_AUTO_NEIGHBOUR = lazy_compile(r"""["“「『«‘]|(?<!\w)'(?=\S)""")


# Keep the issuing grammar above for saved grounded_v1 jobs. In the fresh
# grammar the noun phrase ends before a manner adverb or location adjunct.
_AUTO_MODIFIER = r"(?i:[\w’'-]+ly|still|once|again|now|then|often|always|almost|also)"
_AUTO_LOCATION_PREP = r"(?:on|at|in|by|near|beside|above|over|under|behind|inside|outside|from)"
_AUTO_NP_WORD = rf"(?!(?i:{_AUTO_LOCATION_PREP}|of|with|through|across|towards?|and|the|an?)\b)[\w’'-]+"
# Period-terminated titles shared across tag attribution and auto letter leads (Rule 15).
_TAG_DOTTED_TITLE = (r"(?:" + "|".join(sorted(DOTTED_TITLE_PREFIXES)) + r")\.")
_TAG_ABBREVIATIONS = frozenset({
    "capt", "cmdr", "col", "gen", "lt", "maj", "sgt", "cpl", "pvt", "rev", "prof",
    "st", "fr", "sr", "m", "mme", "mlle", "messrs", "hon", "adm", "brig", "supt",
})
_TAG_OTHER_TITLE = rf"(?:{'|'.join(sorted(_TAG_ABBREVIATIONS))})\."
# One set of clause marks for the #2759 term check and the #2791 hint shapes (Rule 15).
_AUTO_CLAUSE_MARKS = ",;:!?…。！？，、—–"
_AUTO_CLAUSE_SHAPED_BODY = lazy_compile(rf"[{_AUTO_CLAUSE_MARKS}]|--|\.[\"'’”»」』)\]_*]*\s*$")
_AUTO_PLACEMENT_PREP = rf"(?:{_AUTO_LOCATION_PREP}|beneath|below)"
_AUTO_ORIGIN_PREDICATE = lazy_compile(
    rf"^\s*(?:{_AUTO_MODIFIER}\s+){{0,2}}(?:came|comes?|emanat(?:ed|es?)|burst|bursts)\s+from\s+"
    rf"(?P<source>(?:(?:the|an?)\s+)?(?:{_AUTO_NP_WORD}\s+){{0,4}}{_AUTO_NP_WORD})", re.I)


# Cheap candidates only. Pairing and the whole body decide whether the
# marks belong to a pause. A cut can leave just one dot on either side.
_PAUSE_OPENER = "[‘'" + re.escape("".join(QUOTE_MARKS)) + "]"
_PAUSE_HALF = r"[\s.．…⋯‥・。—–―?!？！-]+"
_LEADING_PAUSE_HALF = lazy_compile(_PAUSE_HALF + "[’" + re.escape("".join(sorted(_PAIRED_CLOSERS))) + "]")
_TRAILING_PAUSE_HALF = lazy_compile(_PAUSE_OPENER + _PAUSE_HALF + r"\Z")


# Joins chunks in the text that `_get_single_turns` reads. Every pattern reads it as whitespace.
_CHUNK_EDGE = "\x1f"
# A straight mark opens a pause only where a quotation can open.
_BEFORE_OPENER = r"""(?<![^\s(\[{«»“”„"'‘’])"""
# A thin space can keep an opener apart from a mark or a dash (`‘ “Go,” he said …’`, `‘ ’Tis late.’`, `‘ —Very young?’`).
_PADDED_SINGLE_OPENER = lazy_compile(r"(?<!\S)[‘']\s[“\"‘’'—](?=\w)")
# The first dot of `...` or `. . .` is no full stop, nor is the point of `.5`.
_FULL_STOP = r"\.(?!\s?[.…]|\d)"
_CJK_LETTER = lazy_compile(r"[\u3005\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]")


# A line of words without any Chinese, Japanese or Korean letter (`Ann sat down.`).
_LETTER_PAIR = r"[^\W\d_] [^\W\d_]"


# #2759: the sentence the parse reads around a quote ends at a sentence mark
# or a paragraph break, and reaches at most this far on each side.
_AUTO_SENTENCE_REACH = 300
_AUTO_SENTENCE_BREAK = lazy_compile(rf"[.!?…;:]+[\"'’”»)\]_*]*(?=\s)|{_BLANK_LINE.pattern}")


# What a reply can leave out inside a `ReplyRange`.
_SILENT_RANGE_SIGNS = _PAIRED_QUOTE_CHARS.union(_APOSTROPHE_VARIANTS, "—–―")
# The speech verbs of a reporting lead (`_AUTO_SPEECH_LEAD`). The hint
# shapes below build on the same list (Rule 15, #2893).
_AUTO_SPEECH_VERB = rf"(?:{_REPORTING_VERBS}|yelled|yells|muttered|stammered|retorted|rejoined)"
# More English tags. Only #2928 asks for these, so the older hints stay as they were.
_AUTO_HINT_LATER_SPEECH_VERB = lazy_compile(
    rf"\b(?:{'|'.join(sorted(_DASH_ENGLISH_FORMS))}|observed|remarked|returned|resumed|thought|told|went\s+on)\b", re.IGNORECASE)
# A comma or a full stop right behind the mark that closes a quotation. `.5` and `…` are no such sign.
_SIGN_BEHIND_CLOSER = lazy_compile(rf"\s*([,;:，。；：、?!](?![.…\d])|{_FULL_STOP})")


# A word, joined across a hyphen or any apostrophe form `script_preflight`
# lists (Rule 15). `_get_unverified_entry_numbers` keys it by `normalize_text`.
_ROW_PLACEMENT_WORDS = lazy_compile(rf"\w+(?:[{re.escape(_APOSTROPHE_VARIANTS)}-]\w+)*")


# Physical conditions and path nouns with strong evidence of a single phrase.
# Inflection alone cannot distinguish a modifier from a noun like “landing”.
_PATH_CONDITIONS = frozenset({"blocked", "collapsed", "cracked", "damaged", "flooded"})
_STATEMENT_START = r"""(?:^|[.!?]["”’'»]?)\s*"""
_POSSESSIVE = r"(?:my|your|his|her|their|our)"
_MARKING = r"(?:badge|label|card|plaque|plate|sign|nameplate|tablet|roster|inscription|placard|stone)"
_MARKED_SUBJECT = rf"(?:the|an?|{_POSSESSIVE})\s+(?:[\w'-]+\s+)?{_MARKING}"
_PRINTED_LABEL = lazy_compile(
    rf"{_STATEMENT_START}(?P<surface>{_MARKED_SUBJECT})\s+"
    r"(?:read|bore|displayed|proclaimed|listed|showed|said)\s*(?:[:=]\s*)?$", re.I)

_MODAL = r"(?:may|might|would|could)"
# A finite action can take an object with a restrictive clause (including
# a zero relative), or a speaker can report a finite complement. Locate the
# subordinate subject and modal together. Leave outer qualifications intact.
_CLAUSE_SUBJECT = rf"(?:it|{_REPORTING_SUBJECT})"

_UNASSERTED = lazy_compile(
    r"\b(?:if|unless|whether|perhaps|supposedly|reportedly|allegedly|apparently|"
    r"supposed|rumou?red|mistakenly|incorrectly|according to|or so|as though|"
    rf"was said to|{_MODAL})\b", re.I)
_HISTORY_PAST_VERB = (
    r"(?:[a-z]+ed|began|built|came|chose|fell|found|gave|got|grew|kept|"
    r"led|left|lost|made|met|put|ran|rose|said|saw|sent|set|sold|spent|stood|took|told|went|won|wrote)")
_HISTORY_SUBJECT = lazy_compile(
    rf"\s+{_REPORTING_SUBJECT}\s+(?:{_MODAL}|did|was|were|had|{_HISTORY_PAST_VERB})\b")


# Spoken rows drop every mark a PAIRED convention opens or closes with, so the
# saved-prefix comparison strips exactly those (#2730).
_CHECKPOINT_QUOTE_MARK = lazy_compile("[" + re.escape("".join(sorted(_PAIRED_QUOTE_CHARS))) + "]")


# What the worker records for a chunk its quote marks settled. Every other
# completed chunk went to the model, or to a hand recovery, and records
# something else. The worker returns these same labels
# (`three_pass_generate._decide_quote_regions`), so one definition names the set.
QUOTE_PRESEGMENTED = "quote_presegmented"
QUOTE_PRESEGMENTED_REPAIRED = "quote_presegmented_repaired"
QUOTE_PRESEGMENTED_CONTINUATION = "quote_presegmented_continuation"
QUOTE_FORCED = "quote_forced"
STEP1_QUOTE_MARK_RESOLUTIONS = frozenset({
    QUOTE_PRESEGMENTED, QUOTE_PRESEGMENTED_REPAIRED,
    QUOTE_PRESEGMENTED_CONTINUATION, QUOTE_FORCED,
})
NAME_ATTESTATION_UNATTESTED = "unattested"
# The source-tag regex shares the dotted title vocabulary with sentence
# splitting. Other identity titles do not permit a period in a source tag.
_OTHER_TITLE_PREFIXES = frozenset({
    "miss", "doctor", "professor", "captain",
    "king", "queen", "prince", "princess", "lord", "lady", "sir", "dame",
    "duke", "duchess", "count", "countess", "baron", "baroness", "father",
    "mother", "brother", "sister", "officer", "sergeant", "general", "colonel",
    "major", "lieutenant", "reverend", "pastor", "bishop", "saint", "the", "his", "her",
})
NAME_TITLE_PREFIXES = DOTTED_TITLE_PREFIXES | _OTHER_TITLE_PREFIXES
# Compare titles only during attribution. These are not speaker aliases or
# additional sentence-splitting abbreviations.
_ALIAS_TITLES = {"doctor": "dr", "mister": "mr", "missus": "mrs", "saint": "st"}
# A married-woman title names the wife, not the man whose name follows it:
# "Mrs. John Vale" is Fanny, so the title-stripped "John Vale" must not become
# an identity key for John. These are the married-woman entries of the title
# data above; add a title here when it joins the same convention.
_MARRIED_WOMAN_TITLES = frozenset({"mrs"})


# These words are routinely capitalised by sentence position alone. They may
# still be character names, but need an occurrence outside that position or an
# explicit reporting clause. A supplied cast continues to bypass this gate.
_NON_PERSON_NAME_WORDS = frozenset({
    "a", "an", "the", "he", "she", "it", "they", "we", "you", "i",
    "this", "that", "these", "those",
})
_SENTENCE_OPENING_WORDS = frozenset({
    "and", "but", "or", "however", "still", "yet", "then",
    "therefore", "thus", "meanwhile", "nevertheless", "nonetheless", "otherwise",
})
# A colon permits pronoun speakers. Only the narrower set excludes a cue.
_CUE_OPENING_WORDS = _SENTENCE_OPENING_WORDS | frozenset(("translation", "again", "privately", "seriously"))
# Common English lead-ins outside the shared sentence opener lists.
_LINKING_ADVERBS = frozenset({
    "accordingly", "additionally", "admittedly", "basically", "besides", "consequently", "conversely", "eventually",
    "finally", "furthermore", "hence", "incidentally", "indeed", "instead", "likewise", "moreover", "namely",
    "similarly", "specifically", "subsequently", "ultimately",
})


def _is_sentence_opener(word):
    """Check the case-folded cue against both the sentence splitter and the quote vocabulary."""
    return word.capitalize() in _SENTENCE_STARTERS or word in _SENTENCE_OPENING_WORDS


_NUMBER_WORDS = frozenset({
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "hundred", "thousand",
})


_SILENT_IN_WORD = "".join(SILENT_WORD_CHARACTERS)
# _TAG_DOTTED_TITLE is defined above from DOTTED_TITLE_PREFIXES (#2386, Rule 15).
# St. may also introduce a direct tag, but only with a titled match.
_TAG_ALIAS_TITLE = r"st\."
_TAG_ADVERB = r"(?-i:[a-z][\w’'" + _SILENT_IN_WORD + r"-]*ly)"
_TAG_OBJECT_PRONOUNS = frozenset({
    "him", "her", "them", "me", "us", "you", "himself", "herself",
})
# Dedicated verb list for the speech-tag check (#2332): do not widen
# _REPORTING_VERBS, which drives quote recovery, lexical quotes and weak-name
# attestation context.
_SOURCE_TAG_VERBS = (
    r"(?:murmured|murmurs|whispered|whispers|said|says|replied|replies|"
    r"answered|answers|asked|asks|cried|cries|shouted|shouts|exclaimed|exclaims|"
    r"called|calls|muttered|mutters|added|adds|continued|continues|"
    r"observed|observes|remarked|remarks|rejoined|rejoins|"
    r"returned|returns|retorted|retorts|repeated|repeats|resumed|resumes|"
    r"interrupted|interrupts|inquired|inquires|enquired|enquires|"
    r"protested|protests|declared|declares|insisted|insists|"
    r"demanded|demands|explained|explains|faltered|falters|"
    r"stammered|stammers|responded|responds|urged|urges|pleaded|pleads|begged|begs)"
)
_AUTO_REPORTING_VERB = rf"(?:{_SOURCE_TAG_VERBS}|yelled|yells)"
_AUTO_REPORTED_LEAD = lazy_compile(
    rf"\b{_REPORTING_SUBJECT}\s+(?i:{_AUTO_REPORTING_VERB})\s*[,:]\s*$")
_AUTO_SPEECH_TAIL = lazy_compile(
    rf"^\s*(?:[,;:]\s*)?(?:{_REPORTING_SUBJECT}\s+(?i:{_AUTO_REPORTING_VERB})"
    rf"|(?i:{_AUTO_REPORTING_VERB})\s+{_REPORTING_SUBJECT})(?=\s*[,.;:!?]|\s*$)")
# Unicode words and explicit nominal subjects share the same bounded tag
# grammar on both sides of the quote. Require the verb at the clause edge.
_AUTO_TAG_SUBJECT = r"(?:(?i:the|an?)\s+(?:[\w’'-]+\s+){0,3}[\w’'-]+|[^\W\d_][\w’'-]*)"
_AUTO_TAG_ADVERB = r"(?:\s+[\w’'-]+ly)?"
_AUTO_READING = (r"reads?\s+(?:(?:the|an?|his|her|their)\s+(?:[\w’'-]+\s+){1,3})?"
                 r"(?:aloud|out\s+loud)(?:\s+from\s+(?:the|an?)\s+[\w’'-]+)?")
_AUTO_TAG_VERB = rf"(?i:{_AUTO_REPORTING_VERB}|{_AUTO_READING})"
_AUTO_SUBJECT_VERB = rf"(?P<subject>{_AUTO_TAG_SUBJECT}){_AUTO_TAG_ADVERB}\s+{_AUTO_TAG_VERB}{_AUTO_TAG_ADVERB}"
_AUTO_GROUNDED_LEAD = lazy_compile(rf"\b{_AUTO_SUBJECT_VERB}\s*(?:[:,]\s*)?$")
_AUTO_GROUNDED_TAIL = lazy_compile(
    rf"^\s*(?:[,;:]\s*)?(?:{_AUTO_SUBJECT_VERB}|{_AUTO_TAG_VERB}\s+(?P<inverted>{_AUTO_TAG_SUBJECT}){_AUTO_TAG_ADVERB})"
    rf"(?=\s*[,.;:!?]|\s*$)")
# A modifier has a following noun, which can itself govern a finite verb.
# A finite predicate directly after the closing mark instead has a quoted subject.
_AUTO_AUXILIARY = rf"(?:{_MODAL}|will|shall|can|must|is|are|was|were|had|has)"
_AUTO_FINITE_VERB = rf"(?:{_HISTORY_PAST_VERB}|{_AUTO_AUXILIARY}|stuck|rang|broke|shut|hung|lay)"
_AUTO_FINITE_PREDICATE = lazy_compile(rf"^\s+(?:{_AUTO_MODIFIER}\s+){{0,2}}{_AUTO_FINITE_VERB}\b", re.I)


# High-precision allowlist for native Auto noun-modifier quotes (#3261).
# A quote before an utterance or thought noun is freed for Step 1 speech only
# when it matches one of four unambiguous local shapes and carries no written,
# printed, depicted, textual, citation, or multi-clause cue. Ambiguous prose
# abstains to narration, matching base behavior.
_AUTO_LEAD_WINDOW = 400

# Words that mark a written medium, surface, depiction, rule, or citation.
_AUTO_WRITTEN_MEDIA_WORDS = (
    r"annex(?:es)?|appendi(?:x|ces)|articles?|banners?|billboards?|blackboards?|boards?|booklets?|books?|"
    r"brochures?|bulletins?|cables?|cantos?|captions?|cards?|cartoons?|carvings?|catalog(?:ue)?s?|chalkboards?|"
    r"chapters?|charts?|circulars?|clauses?|columns?|comics?|commandments?|cop(?:y|ies)|diar(?:y|ies)|diagrams?|"
    r"directions?|directives?|documents?|drawings?|editions?|e-?mails?|engravings?|entr(?:y|ies)|envelopes?|"
    r"exhibits?|faxes?|figures?|files?|fliers?|flyers?|footnotes?|forms?|frescoe?s?|graffiti|guidebooks?|"
    r"guidelines?|handbills?|handbooks?|headings?|headlines?|hoardings?|illustrations?|inscriptions?|instructions?|"
    r"items?|journals?|labels?|leaflets?|ledgers?|lettering|letters?|lists?|logs?|magazines?|manuals?|manuscripts?|"
    r"maps?|marquees?|memos?|menus?|mirrors?|mosaics?|murals?|newspapers?|notebooks?|notices?|noticeboards?|notes?|"
    r"novels?|pages?|paintings?|pamphlets?|papers?|parchments?|paragraphs?|passages?|placards?|plaques?|plates?|"
    r"poems?|postcards?|posters?|print(?:outs?|s)?|proclamations?|protocols?|psalms?|records?|regulations?|reports?|"
    r"requirements?|rulebooks?|rules?|schedules?|scoreboards?|screens?|scripts?|scrolls?|sections?|sheets?|signs?|"
    r"signboards?|sketches?|slates?|slides?|slogans?|stamps?|stanzas?|stickers?|stones?|stor(?:y|ies)|tables?|"
    r"tablets?|tags?|tapestr(?:y|ies)|telegrams?|texts?|tickets?|titles?|tombstones?|gravestones?|headstones?|"
    r"verses?|volumes?|walls?|webpages?|websites?|whiteboards?|"
    r"ballads?|blogs?|braille|broadsheets?|bylaws?|charters?|constitutions?|contracts?|cursive|decrees?|edicts?|"
    r"epilogues?|exams?|fax|films?|gazettes?|hymns?|librettos?|longhand|margins?|memorand(?:um|a)|morse|movies?|"
    r"photo(?:graph)?s?|pictures?|portraits?|postscripts?|prefaces?|printers?|prologues?|questionnaires?|quiz(?:zes)?|"
    r"screenplays?|sculptures?|semaphore|shorthand|sonnets?|statues?|statutes?|subtitles?|surveys?|teleprinters?|"
    r"teletypes?|telex|transcripts?|treat(?:y|ies)|tweets?|typewriters?|typescripts?|videos?"
)
_AUTO_TEXT_PART_WORDS = (
    r"acts?|lessons?|lines?|parts?|phases?|scenes?|stages?|steps?"
)
_AUTO_WRITTEN_VERB_WORDS = (
    r"bolded|carved|chalked|chisell?ed|copied|daubed|depicted|displayed|drawn|edited|e-?mailed|embossed|embroidered|"
    r"engraved|erased|etched|faded|faxed|framed|glued|highlighted|illustrated|inked|inscribed|italici[sz]ed|jotted|"
    r"lettered|listed|misread|mounted|nailed|noted|painted|pasted|peeled|pencill?ed|photocopied|photographed|"
    r"pictured|pinned|plastered|portrayed|posted|printed|projected|proofread|published|redacted|reread|rewrote|"
    r"rewritten|scanned|scrawled|scribbled|sewed|sewn|sketched|smudged|stencill?ed|stuck|taped|texted|torn|"
    r"transcribed|typed|typeset|uploaded|watermarked|writing|written|wrote|"
    r"re-?read(?:s|ing)?|read(?:s|ing)?|"
    r"illegible|legible|unreadable|readable|visible|invisible|"
    r"ink|chalk|crayon|pencil|paint|watercolou?r|charcoal|neon|bronze|marble|granite|cardboard|brass|parchment|"
    r"handwriting|handwritten|spray-?painted|typewritten|bold|italic(?:s)?|capitals?"
)
_AUTO_WRITTEN_VETO = lazy_compile(
    rf"(?<![\w’'-])(?:{_AUTO_WRITTEN_MEDIA_WORDS}|{_AUTO_TEXT_PART_WORDS}|{_AUTO_WRITTEN_VERB_WORDS})(?![\w’'-])|"
    r"(?:['’]s|\b(?:the|his|her|their|its|my|our|your|old|last))\s+will(?![\w’'-])|"
    r"\b(?:on|onto|across|against|along|above|upon|stuck\s+to|pinned\s+to|nailed\s+to|taped\s+to|"
    r"painted\s+on|written\s+on|carved\s+(?:on|into)|etched\s+(?:on|into))\s+(?:the\s+|an?\s+)?"
    r"(?:door|window|glass|wood|metal)(?![\w’'-])|"
    r"\b(?:user|field|study|travel|pocket|style|quick|reference|repair|safety|trail)\s+guide(?![\w’'-])|"
    r"(?<![\w’'-])statements?(?![\w’'-])",
    re.I,
)
_AUTO_DETERMINER = r"(?:the|an?|this|that|my|your|his|her|our|their|[\w’'-]+[’']s)"
_AUTO_CLAUSE_PREPS = rf"(?:{_AUTO_PLACEMENT_PREP}|through|across|into|to)"
_POSTDET_QUANTIFIERS = frozenset({"each", "every", "few", "many", "several", "some"})
_TIME_QUANTITY = "|".join(sorted(_NUMBER_WORDS | _POSTDET_QUANTIFIERS))
_TIME_UNIT = r"(?:moment|second|minute|hour|day|week|month|year)s?"
_DURATION = (
    rf"(?:(?:an?\s+)?(?:{_TIME_QUANTITY}|\d+)\s+"
    r"|(?:(?:half|a\s+quarter\s+of)\s+)?an?\s+)?"
    rf"{_TIME_UNIT}"
)

# Protect a prenominal participle only with a nominal head still to come.
# A complete subject followed by a manner adverb can already take a verb.
_AUTO_REPORT_DET = rf"(?:{_AUTO_DETERMINER}|these|those|each|every|some|any|both|several|many|no)"
# _TAG_ABBREVIATIONS and _TAG_OTHER_TITLE are defined above (Rule 15).
_TAG_OTHER_TITLE_START = lazy_compile(_TAG_OTHER_TITLE, re.I)
_TAG_PERIOD = lazy_compile(r"[ \t]*\.")
# Continuation guards use the same paragraph boundary as quote pairing.
_PARAGRAPH_BREAK = _BLANK_LINE
_CONTINUATION_TAG_PRONOUNS = frozenset({
    "he", "she", "they", "it", "we", "you", "i",
})
# A clause subject is a named/articled subject: a capitalised name ("Kit") or
# a determiner/possessive plus up to three words ("the man", "his mother",
# "the old man"). _TAG_NAME already caps the subject at four words. A bare
# lowercase non-determiner ("somebody") does not count, so the guard is not
# simply "any subject".
_CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS = frozenset({
    "the", "a", "an", "his", "her", "their", "my", "your", "our", "its",
})
# A tag attached by a dash directly after the closing mark is the quotation's
# own tag for the continuation guard. It must NOT become direct-tag evidence:
# #2388 disclosed the em-dash gap and this PR leaves it in place.
_DASH_TAG_INTRODUCER = lazy_compile(r"^[ \t]*[\u2014\u2013-][ \t]*")

# Referent-bound attribution evidence for mixed single-quoted siblings and
# displayed-object clauses (#2446 / #2534): link the exact quote interval to
# its governing attribution mention, then resolve explicit print, depiction,
# label, live-person, and addressee evidence on that actual referent.
_INANIMATE_WRITTEN_SOURCE_NOUNS = frozenset({
    "article", "banner", "bill", "billboard", "board", "book", "booklet",
    "brochure", "bulletin", "caption", "card", "chapter", "chronicle",
    "clause", "code", "column", "comic", "court", "decision", "decree",
    "dispatch", "display", "document", "edition", "editorial", "essay",
    "exhibit", "file", "film", "gazette", "handbook", "headline",
    "inscription", "issue", "journal", "judgment", "label", "law", "letter",
    "log", "magazine", "manual", "marquee", "memo", "menu", "message",
    "monitor", "movie", "news", "newspaper", "note", "notice", "novel",
    "opinion", "order", "page", "pamphlet", "paper", "pass", "placard",
    "plaque", "play", "poem", "post", "poster", "press", "radio", "record",
    "recording", "report", "review", "rule", "ruling", "screen", "section",
    "series", "show", "sign", "song", "source", "stamp", "statute", "story",
    "tag", "tape", "text", "times", "title", "transcript", "tribune",
    "verdict", "volume", "warning",
})
_POLYSEMOUS_SOURCE_NOUNS = frozenset({
    "guide", "herald", "messenger", "observer", "sentinel", "speaker",
})
_WRITTEN_SOURCE_NOUNS = _INANIMATE_WRITTEN_SOURCE_NOUNS | _POLYSEMOUS_SOURCE_NOUNS
_INANIMATE_RECIPIENT_NOUNS = frozenset({
    "audience", "court", "media", "press", "public", "record",
})
_PERSONAL_PRONOUNS = frozenset({"he", "she", "i", "we", "you"})
_DISPLAYED_DETERMINERS = frozenset({
    "a", "an", "her", "his", "my", "our", "that", "the", "their",
    "these", "this", "those", "your",
})
_NON_LIVE_MODIFIERS = frozenset({
    "animated", "audio", "bronze", "cardboard", "cartoon", "carved", "ceramic",
    "clay", "comic", "depicted", "digital", "drawn", "electronic", "engraved",
    "etched", "fictional", "folded", "holographic", "illustrated", "inscribed",
    "iron", "marble", "mechanical", "muted", "online", "painted", "pictured",
    "plaster", "plastic", "porcelain", "printed", "projected", "recorded",
    "rendered", "sculpted", "silent", "sketched", "stone", "tin", "toy",
    "virtual", "wax", "wood", "wooden", "written",
})
# Spatial/posture co-presence modifiers (excludes age/trait words like young or
# elderly and polysemous domain words like museum or local).
_CO_PRESENCE_MODIFIERS = frozenset({
    "attending", "closest", "in-person", "kneeling", "leaning", "live",
    "living", "nearby", "nearest", "present", "real", "seated", "sitting",
    "standing", "visiting", "waiting",
})
_LIVE_HUMAN_MODIFIERS = _CO_PRESENCE_MODIFIERS | frozenset({"human", "tour"})
_PREDET_QUANTIFIERS = frozenset({"all", "both"})
_IRREGULAR_HUMAN_PLURALS = frozenset({"children", "men", "people", "women"})
_LOCAL_OBJECT_ANCHOR_NOUNS = (
    _INANIMATE_WRITTEN_SOURCE_NOUNS | _INANIMATE_RECIPIENT_NOUNS | frozenset({
        "clue", "device", "diagram", "emblem", "figure", "glyph", "icon",
        "image", "legend", "machine", "mark", "marker", "mural", "object",
        "panel", "pattern", "plate", "puzzle", "rune", "statue", "strip",
        "symbol", "tablet", "token", "word",
    })
)
_POLYSEMOUS_NON_LIVE_PREFIXES = (
    _NON_LIVE_MODIFIERS | _INANIMATE_WRITTEN_SOURCE_NOUNS
    | _INANIMATE_RECIPIENT_NOUNS
    | frozenset({"field", "pocket", "reference", "study", "travel", "user"})
)
_NON_SUBJECT_TAG_WORDS = (
    _NON_PERSON_NAME_WORDS | _DISPLAYED_DETERMINERS | _SENTENCE_OPENING_WORDS
    | _NUMBER_WORDS | frozenset({
        "about", "after", "again", "all", "almost", "already", "also",
        "always", "am", "anything", "are", "as", "at", "be", "because",
        "been", "before", "being", "by", "can", "could", "did", "do", "does",
        "even", "ever", "everything", "for", "from", "had", "has", "have",
        "here", "how", "if", "in", "into", "is", "just", "may", "might",
        "must", "nearly", "never", "no", "nor", "not", "nothing", "now",
        "of", "often", "on", "once", "only", "onto", "over", "really",
        "seldom", "shall", "should", "so", "something", "than", "there",
        "through", "to", "too", "under", "very", "was", "were", "what",
        "when", "where", "which", "while", "who", "whom", "whose", "why",
        "will", "with", "without", "would",
    })
)
_EVIDENCE_WORD_PAT = r"[^\W\d_](?:[\w'-]*\w)?"
_SENTENCE_SPLIT_RE = lazy_compile(r"[.!?…。！？\r\n\u2028\u2029]+")
_CLAUSE_TOKEN_RE = lazy_compile(r"(?:\d+|[^\W\d_](?:[\w’'-]*\w)?(?:['’]s|['’])?)")
_NP_BOUNDARY_WORDS = _NON_SUBJECT_TAG_WORDS | frozenset({
    "and", "beside", "between", "he", "her", "him", "it", "its", "me", "near",
    "or", "she", "them", "they", "us", "we", "you",
})
_DEVICE_LABEL_NOUN_PAT = r"(?:nickname|(?:(?:official|registered|formal)\s+)?name|label|call\s*sign|title|tag|code|mark|inscription|stamp)"
_EPONYM_CLAUSE_STRIP_RE = lazy_compile(
    r"\b(?:called|labelled|labeled|named|termed|titled|marked|inscribed)\s+"
    rf"(?:(?:a|an|the)\s+)?[“\"«「『'‘]?{_EVIDENCE_WORD_PAT}[”\"»」』'’]?"
    r"[ \t]*(?:,[ \t]*)?(?:after|in[ \t]+honou?r[ \t]+of|for)\b.*",
    re.IGNORECASE,
)
_DISTANT_PERSON_RE = lazy_compile(
    r"\b(?:miles\s+away|far\s+away|lives?\s+abroad|abroad|absent|at\s+home|"
    r"from\s+home|in\s+another\s+(?:room|city|town|building)|across\s+town|"
    r"remotely|online|dead|deceased|long\s+gone)\b",
    re.IGNORECASE,
)
_DEPICTION_LANDMARK_WORD = (
    rf"(?!(?:to|for|of|about|with|from|toward|towards|into|onto|against|"
    rf"and|or|but|while|whereas|not|never)\b){_EVIDENCE_WORD_PAT}"
)
_LANDMARK_NOMINAL = rf"(?:{_DEPICTION_LANDMARK_WORD}\s+){{0,2}}{_DEPICTION_LANDMARK_WORD}"
_DEPICTION_LANDMARK_NP = rf"(?:a|an|the|this|that|his|her|their|its)\s+{_LANDMARK_NOMINAL}"
_EMBODIED_LIVE_VERBS_PAT = (
    r"(?:asks?|asked|blinked|breathed|brought|came|caught|checked|checks|"
    r"comes?|coughed|frowned|glanced|grinned|held|holds?|interrupts?|interrupted|"
    r"knelt|laughed|leans?|leaned|looks?|looked|nods?|nodded|points?|pointed|"
    r"sat|shook|shrugged|sighed|sits?|smiles?|smiled|speaks?|spoke|stands?|"
    r"steps?|stepped|stood|turns?|turned|waits?|waited|walks?|walked|wants\s+to\s+ask)"
)
_POSTURE_VERBS_PAT = (
    r"(?:knelt|leaned|looked|nodded|pointed|sat|stepped|stood|turned|waited)"
)
_SIBLING_TAG_LEADING_PUNCT = lazy_compile(r"^[ \t]*[,;:][ \t]*")
_SIBLING_TAG_VERB_RE = lazy_compile(rf"\b(?P<verb>{_SOURCE_TAG_VERBS})\b", re.IGNORECASE)
_SIBLING_TAG_VERB_FIRST_RE = lazy_compile(
    rf"^(?P<verb>{_SOURCE_TAG_VERBS})[ \t]+(?P<after>.+)", re.IGNORECASE)
_TAG_ADVERBIAL_PHRASE = (
    r"(?:at[ \t]+(?:last|once|length)|in[ \t]+turn|"
    r"once[ \t]+(?:more|again)|then|again|now|still|just|almost|also|never|always)"
)
_SIBLING_TAG_ADVERBIAL_TAIL = lazy_compile(rf"(?:[ \t]+{_TAG_ADVERBIAL_PHRASE})+$", re.I)
_SIBLING_TAG_INV_SUBJECT_SPLIT = lazy_compile(
    r"[,;:(.!?…。！？]|[ \t]+(?:in|with|from|at|on|under|as|while|aloud|out[ \t]+loud)\b",
    re.IGNORECASE,
)
_PRINTED_MEDIUM_PHRASE_RE = lazy_compile(
    r"(?:\bin[ \t]+(?:[^\W\d_][\w’'-]*[ \t]+){0,2}"
    r"(?:ink|paint|chalk|print|type|typeface|font|letters?|capitals?|bold|italics?|neon|pencil|crayon|marker|charcoal)\b|"
    r"\bon[ \t]+(?:page[ \t]+\w+|the[ \t]+(?:front|back|next|title|cover|first|second|third|last)[ \t]+page)\b|"
    r"^[ \t]*(?:,[ \t]*)?in[ \t]+the[ \t]+(?:margin|footnote|caption|header|footer|headline|heading|column|program|manual|handbook|notice|sign|paper|edition)\b)",
    re.IGNORECASE,
)


# Referent-scoped source and playback productions for the immediately preceding
# quotation span. Avoid paragraph-wide matching: only inspect the final clause
# (or the immediately preceding sentence when the final sentence is a pure
# listener action with no speech or override predicate).
_MEDIA_DEVICE_ANCHORS = (
    _LOCAL_OBJECT_ANCHOR_NOUNS | frozenset({
        "booth", "box", "broadcast", "cassette", "catalog", "catalogue",
        "channel", "clip", "console", "dictaphone", "disc", "disk",
        "earpiece", "feed", "flyer", "gramophone", "handout", "headset",
        "intercom", "jukebox", "kiosk", "leaflet", "loudspeaker", "megaphone",
        "microphone", "pa", "phone", "phonograph", "playback", "player",
        "projector", "receiver", "recorder", "reel", "sheet", "stream",
        "system", "telephone", "television", "terminal", "track",
        "transceiver", "transmitter", "tv", "unit",
    })
)
_UPCOMING_QUOTE_HEAD = (
    r"(?:words?|lines?|questions?|prompts?|remarks?|utterances?|"
    r"sentences?|messages?|statements?)"
)
_UPCOMING_QUOTE_MOD = (
    r"(?:(?:recorded|taped|pre-?recorded|stored|broadcast|automated|"
    r"printed|written|displayed|projected|spoken)\s+)"
)
_UPCOMING_ORDINAL_PAT = (
    r"(?:next|following|upcoming|forthcoming|subsequent|"
    r"second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|final)"
)
_QUOTE_CONTENT_NP = (
    rf"(?:(?:the|this)\s+{_UPCOMING_ORDINAL_PAT}\s+"
    rf"{_UPCOMING_QUOTE_MOD}?{_UPCOMING_QUOTE_HEAD}"
    rf"|(?:a|the|this)\s+(?:recorded|taped|pre-?recorded|stored|"
    rf"broadcast|automated|playback)\s+{_UPCOMING_QUOTE_HEAD}"
    rf"|what\s+follows)"
)
_ELLIPTIC_ORDINAL_NP = rf"(?:(?:the|this)\s+{_UPCOMING_ORDINAL_PAT}(?:\s+one)?)"
_ELLIPTIC_ORDINAL_NP_RE = lazy_compile(rf"\b{_ELLIPTIC_ORDINAL_NP}\b", re.IGNORECASE)
_PLAYBACK_QUOTE_NP = (
    rf"(?:{_QUOTE_CONTENT_NP}"
    rf"|(?:the|this|that)\s+(?:(?:very|same)\s+)?{_UPCOMING_QUOTE_HEAD}"
    rf"|its\s+{_UPCOMING_QUOTE_HEAD})"
)
_SOURCE_NP_WORD = rf"(?!(?:and|or|but|who|that|to|will|not|never)\b){_EVIDENCE_WORD_PAT}"
_SOURCE_ARGUMENT = rf"(?:(?:the|a|an|this|that)\s+)?{_SOURCE_NP_WORD}(?:\s+{_SOURCE_NP_WORD}){{0,4}}"
# Manner and degree modifiers stay inside the phrase they qualify.
_LY_MODIFIER = r"[^\W\d_]+ly"
_PRED_ADVERB_PAT = (
    rf"(?:(?!(?:not|never|hardly|barely|scarcely|rarely|seldom)\b)"
    rf"(?:now|then|still|also|again|instead|finally|actually|really|"
    rf"just|only|even|already|soon|later|immediately|directly|currently|"
    rf"{_LY_MODIFIER})\s+){{0,2}}"
)
_PLAYBACK_MODAL_PAT = (
    rf"(?:\b(?:will|shall|would|can|could|may|might|must|"
    rf"(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}(?:(?:about|going|set|ready)\s+)?to|"
    r"begins?\s+to|began\s+to|starts?\s+to|started\s+to|is|was|to)"
    rf"\s+{_PRED_ADVERB_PAT})?"
)
_PLAY_VERB_PAT = r"(?:plays?|played|playing)"
_OTHER_PLAYBACK_VERB_PAT = (
    r"(?:replays?|replayed|replaying|"
    r"broadcasts?|broadcast|broadcasting|"
    r"transmits?|transmitted|transmitting|"
    r"relays?|relayed|relaying|"
    r"emits?|emitted|emitting|"
    r"outputs?|output|outputting|"
    r"projects?|projected|projecting|"
    r"displays?|displayed|displaying|"
    r"flashes?|flashed|flashing|"
    r"scrolls?|scrolled|scrolling|"
    r"prints?|printed|printing|"
    r"loops?|looped|looping)"
)
_STRICT_PLAYBACK_VERB_PAT = rf"(?:{_PLAY_VERB_PAT}(?:\s+back)?|{_OTHER_PLAYBACK_VERB_PAT})"
_EPISTEMIC_UNCERTAINTY_ADVERB_RE = lazy_compile(
    r"\b(?:perhaps|maybe|possibly|probably|apparently|supposedly|presumably)\b",
    re.IGNORECASE,
)
_PLAYBACK_NEGATION_RE = lazy_compile(
    r"\b(?:not|never|no\s+longer|neither|nor|without|instead\s+of|"
    r"won't|won’t|wouldn't|wouldn’t|can't|can’t|cannot|couldn't|couldn’t|"
    r"doesn't|doesn’t|don't|don’t|didn't|didn’t|isn't|isn’t|wasn't|wasn’t|"
    r"stops?|stopped|stopping|prevents?|prevented|preventing|"
    r"fails?|failed|failing|refuses?|refused|refusing|"
    r"ceases?|ceased|ceasing|mutes?|muted|muting|"
    r"shuts?\s+off|shutting\s+off|turns?\s+off|turned\s+off|turning\s+off|"
    r"switches?\s+off|switched\s+off|switching\s+off)\b",
    re.IGNORECASE,
)
_PLAYBACK_ACTIVE_RE = lazy_compile(
    rf"(?P<verb_phrase>{_PLAYBACK_MODAL_PAT}\b"
    rf"(?:{_PLAY_VERB_PAT}\s+back|(?P<play>{_PLAY_VERB_PAT})|{_OTHER_PLAYBACK_VERB_PAT}))\s+"
    rf"(?:{_PLAYBACK_QUOTE_NP}|(?P<recipient>{_SOURCE_ARGUMENT})\s+{_PLAYBACK_QUOTE_NP})"
    rf"(?(play)(?:(?:\s+{_LY_MODIFIER})*\s+back(?:\s+{_LY_MODIFIER})*)?)"
    r"(?=$|[,;]|\s+(?:for|to|into|over|on|from|at|in|by|while|as|so|before|beside|near|until|with|out|through|live|and\s+also)\b)",
    re.IGNORECASE,
)
_FINITE_CUT_IN_PAT = (
    r"(?:(?:cuts?|breaks?|broke|chimes?|chimed|jumps?|jumped|steps?|stepped)\s+in|"
    r"(?:pipes?|piped)\s+up|interrupt(?:s|ed)?|interject(?:s|ed)?)"
)
_CUT_IN_DELIVERY_VERB_PAT = (
    rf"(?:{_FINITE_CUT_IN_PAT}|(?:cutting|breaking|chiming|jumping|stepping)\s+in|"
    r"piping\s+up|interrupting|interjecting)\s+with"
)
_INANIMATE_DELIVERY_VERB_PAT = (
    r"(?:shows?|showed|showing|presents?|presented|presenting|"
    r"delivers?|delivered|delivering|announces?|announced|announcing|"
    r"reads?(?:\s+(?:out|aloud))?|reading(?:\s+(?:out|aloud))?|"
    r"speaks?|spoke|speaking|asks?|asked|asking|"
    r"poses?|posed|posing|issues?|issued|issuing|"
    r"voices?|voiced|voicing|utters?|uttered|uttering|"
    r"starts?|started|starting|begins?|began|beginning|"
    rf"{_CUT_IN_DELIVERY_VERB_PAT})"
)
_ACTIVE_DELIVERY_PREDICATE = (
    rf"(?:\b(?:did|does|do|had|has)\s+|{_PLAYBACK_MODAL_PAT}(?:\bhave\s+)?)\b{_INANIMATE_DELIVERY_VERB_PAT}"
)
_INANIMATE_DELIVERY_ACTIVE_RE = lazy_compile(
    rf"(?P<verb_phrase>{_ACTIVE_DELIVERY_PREDICATE})\s+"
    rf"(?:{_PLAYBACK_QUOTE_NP}|(?P<recipient>{_SOURCE_ARGUMENT})\s+{_PLAYBACK_QUOTE_NP})"
    r"(?=$|[,;]|\s+(?:for|to|into|over|on|from|at|in|by|while|as|so|before|beside|near|until|with|out|through|live|herself|himself|themselves|personally|aloud|directly|instead|again|now|then|first|and\s+also)\b)",
    re.IGNORECASE,
)
_ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE = lazy_compile(
    rf"(?P<verb_phrase>{_ACTIVE_DELIVERY_PREDICATE})\s+"
    rf"(?:{_ELLIPTIC_ORDINAL_NP}|(?P<recipient>{_SOURCE_ARGUMENT})\s+{_ELLIPTIC_ORDINAL_NP})"
    r"(?=$|[,;]|\s+(?:for|to|into|over|on|from|at|in|by|while|as|so|before|beside|near|until|with|out|through|live|herself|himself|themselves|personally|aloud|directly|instead|again|now|then|first|and\s+also)\b)",
    re.IGNORECASE,
)
_LIVE_SPEECH_OR_OVERRIDE_RE = lazy_compile(
    rf"\b(?:{_SOURCE_TAG_VERBS}|ask|asks|asked|asking|say|says|said|saying|"
    r"speak|speaks|spoke|speaking|tell|tells|told|telling|"
    r"pose|poses|posed|utter|utters|uttered|voice|voices|voiced|"
    r"interject|interjects|interjected|chime\s+in|cut\s+in|break\s+in|pipe\s+up|"
    r"offer|offers|offered|read\s+aloud|reads\s+aloud|read\s+out|reads\s+out|"
    r"instead|first|own\s+question|switches?\s+off|turns?\s+off|shuts?\s+off|"
    r"mutes?|(?:stops?|stopped)(?!\s+to\s+(?:listen|hear|watch|read)\b)|cancels?|overrides?|replaces?|ignores?)\b",
    re.IGNORECASE,
)
_LISTENER_NEGATION_RE = lazy_compile(
    r"\b(?:not|never|no\s+longer|neither|nor|"
    r"won't|won’t|wouldn't|wouldn’t|can't|can’t|cannot|couldn't|couldn’t|"
    r"doesn't|doesn’t|don't|don’t|didn't|didn’t|isn't|isn’t|wasn't|wasn’t|"
    r"aren't|aren’t|weren't|weren’t|refuses?|refused|refusing|"
    r"fails?|failed|failing|ceases?|ceased|ceasing)\b",
    re.IGNORECASE,
)
_LISTENER_DIRECT_VP_PAT = (
    r"(?:(?:is|was|are|were|will|would|can|could|may|might|must|"
    r"continues?\s+to|continued\s+to|keeps?\s+on|kept\s+on)\s+)?"
    r"(?:listens?|listened|listening|hears?|heard|hearing|"
    r"waits?|waited|waiting|watches?|watched|watching|attends?|attended|attending|"
    r"reads?|reading|keeps?\s+(?:quiet|still|silent)|stays?\s+(?:quiet|still|silent)|"
    r"remains?\s+(?:quiet|still|silent)|holds?\s+(?:still|silent|quiet))\b"
)
_LISTENER_POSTURE_VP_PAT = (
    r"(?:leans?|leaned|leaning|steps?|stepped|stepping|moves?|moved|moving|"
    r"turns?|turned|turning|bends?|bent|bending|tilts?|tilted|tilting|"
    r"sits?|sat|sitting|stands?|stood|standing|kneels?|knelt|kneeling|"
    r"comes?|came|coming|pauses?|paused|pausing|stops?|stopped|stopping|"
    r"stays?|stayed|staying|remains?|remained|remaining|draws?|drew|drawing|"
    r"edges?|edged|edging|settles?|settled|settling)\b"
    r"[^,.;:!?]{0,60}"
    r"\b(?:to\s+(?:listen|hear|watch|read|wait|catch|follow|pay\s+attention)|"
    r"and\s+(?:listens?|listened|waits?|waited|watches?|watched|hears?|heard|"
    r"keeps?\s+(?:quiet|still|silent)|stays?\s+(?:quiet|still|silent)|"
    r"remains?\s+(?:quiet|still|silent))|"
    r"listening|waiting|watching)\b"
)
_LISTENER_TAIL_FORBIDDEN_RE = lazy_compile(
    rf"[,;]|\bto\s+(?:{_STRICT_PLAYBACK_VERB_PAT}|{_INANIMATE_DELIVERY_VERB_PAT})\b|"
    r"\b(?:but|however|whereas|yet|so|while|although|though|because|since|"
    r"when|whenever|if|unless|until|before|after|that|which|who|whom|whose|then|"
    r"and|or|as(?!\s+well\b)|"
    r"is|was|are|were|will|shall|would|can|could|may|might|must|"
    r"has|have|had|does|do|did|comes?|came|goes?|went|leaves?|left|"
    r"steps?|stepped|turns?|turned|opens?|opened|takes?|took|"
    r"becomes?|became|gets?|got|interrupts?|interrupted)\b",
    re.IGNORECASE,
)
_OBSERVER_NEG_AUX_PAT = (
    r"(?:(?:does|did|do|will|would|can|could)\s+not|"
    r"doesn['’]t|didn['’]t|don['’]t|won['’]t|wouldn['’]t|"
    r"can['’]t|cannot|couldn['’]t|never)"
)
_OBSERVER_INACTION_VERB_PAT = (
    r"(?:looks?(?:\s+(?:up|down|away|over|back|around))?|"
    r"glances?(?:\s+(?:up|down|away|over|back|around))?|"
    r"turns?(?:\s+(?:away|around|back|over))?|"
    r"moves?|stirs?|budges?|blinks?|flinch(?:es)?|nods?|shifts?|rises?|stands?\s+up|"
    r"reaches?|reacts?|speaks?|talks?|"
    r"says?\s+(?:anything|a\s+word)|utters?\s+(?:anything|a\s+word)|"
    r"makes?\s+a\s+sound|repl(?:y|ies)|answers?|responds?|interrupts?|interjects?)"
)


_QUOTED_NAME_OPERAND = lazy_compile(r"“([^“”]+)”")
_QUOTED_NAME_REFERENCE = lazy_compile(r"“#([0-9]{1,18})”")


# Temporal heads take either adverbial degree or a measure of time.
_DEGREE_MODIFIER = rf"(?:{_LY_MODIFIER}|very|quite|rather|almost|just|right)"
_FRONTED_SUBORDINATE_RE = lazy_compile(
    rf"^(?:(?:{_DEGREE_MODIFIER}\s+)*(?:{_DURATION}\s+)?(?=before\b|after\b))?"
    r"(?P<conj>although|though|even\s+though|even\s+if|while|whereas|"
    r"because|since|if|unless|when|whenever|after|before|as|despite|in\s+spite\s+of)\s+"
    r"(?P<sub_body>[^,;]+),\s+(?P<main>.+)$",
    re.IGNORECASE,
)
_PLAYBACK_CANCEL_RE = lazy_compile(
    r"\b(?:instead|own\s+question|switches?\s+off|turns?\s+off|shuts?\s+off|"
    r"mutes?|(?:stops?|stopped)(?!\s+to\s+(?:listen|hear|watch|read)\b)|"
    r"cancels?|overrides?|replaces?|ignores?|fails?\s+to|refuses?\s+to|ceases?\s+to)\b",
    re.IGNORECASE,
)
# Asserting adverbs only: a hedge ("apparently") or an approximation
# ("nearly", "hardly") does not complete the shutdown.
_SHUTDOWN_MANNER = (
    r"(?:(?:actually|already|also|again|accidentally|abruptly|certainly|clearly|completely|conclusively|"
    r"definitely|definitively|deliberately|eventually|finally|firmly|fully|immediately|intentionally|just|manually|now|"
    r"permanently|positively|promptly|quickly|quietly|since|slowly|successfully|suddenly|temporarily|then|"
    r"unambiguously|undoubtedly|unequivocally)\s+)*"
)
# A finite speech predicate must govern the replacement, including in an
# elliptical conjunct. Merely planning or mentioning one's own question
# does not interrupt the current source.
_OWN_UTTERANCE_PAT = (
    r"(?:(?:his|her|their|my|our)\s+own\s+(?:question|words?|line|remark|prompt)|"
    r"(?:a\s+)?(?:question|words?|line|remark|prompt)\s+of\s+(?:his|her|their|my|our)\s+own|"
    r"(?:a\s+different|another)\s+(?:question|prompt|line|remark))"
)
_LIVE_TAKEOVER_RE = lazy_compile(
    rf"\b(?:(?:has|have|had|did|does|do)\s+)?{_SHUTDOWN_MANNER}(?:"
    r"(?:interrupt(?:s|ed)?|(?:takes?|took)\s+over)(?:\s+(?:it|the (?:playback|broadcast|recording)))?"
    r"(?=$|,?\s+(?:and|but)\b|\s+to\s+(?:ask|speak|pose|say)\b)|"
    rf"{_FINITE_CUT_IN_PAT}\s+with\s+{_OWN_UTTERANCE_PAT}\b|"
    r"(?:(?:steps?|stepped|cuts?|breaks?|broke|chimes?|chimed)\s+in\s+to\s+)?"
    r"(?:asks?|asked|poses?|posed|voices?|voiced|delivers?|delivered|reads?)\s+"
    rf"(?:(?:me|him|her|them|us)\s+)?(?:{_OWN_UTTERANCE_PAT}|"
    r"(?:it|this)\s+(?:live|herself|himself|themselves|personally|in\s+person|aloud|instead|first))\b|"
    r"(?:speaks?|spoke|asks?|asked|talks?|talked|(?:steps?|stepped|cuts?|breaks?|broke|chimes?|chimed)\s+in|"
    r"voices?|voiced|reads?|delivers?|delivered)(?:\s+up)?\s+(?:instead|first)\b)", re.I,
)
_SCENE_LINE_BREAK = rf"(?:{_LINE_BREAK}|[\u2028\u2029])"
_SCENE_BREAK_RE = lazy_compile(
    rf"(?:{_SCENE_LINE_BREAK}[ \t]*)+(?:\*[ \t]*\*[ \t]*\*|-{{3,}}|={{3,}}|#{{3,}}|~[ \t]*~[ \t]*~)"
    rf"[ \t]*(?:{_SCENE_LINE_BREAK}[ \t]*)+"
)
_SUBJECT_PRONOUNS = frozenset({
    "i", "you", "he", "she", "it", "we", "they",
    "someone", "somebody", "everyone", "everybody",
})


_CONJUNCT_ADVERB = (
    r"(?:also|then|still|even|soon|later|now|again|just|only|"
    r"immediately|quickly|quietly|softly|loudly|repeatedly)"
)
_SUBJECT_MODAL_RE = lazy_compile(
    r"^(?P<modal>will|shall|would|can|could|may|might|must|"
    r"is\s+(?:about|going|set|ready)\s+to|was\s+(?:about|going|set|ready)\s+to|"
    r"begins?\s+to|began\s+to|starts?\s+to|started\s+to|is|was)\b",
    re.IGNORECASE,
)


_CLAUSE_VERB_STOP_RE = lazy_compile(
    rf"^(?:{_STRICT_PLAYBACK_VERB_PAT}|{_INANIMATE_DELIVERY_VERB_PAT}|"
    rf"{_SOURCE_TAG_VERBS}|{_EMBODIED_LIVE_VERBS_PAT})$",
    re.IGNORECASE,
)


_UNRESOLVED_SOURCE_HEADS = frozenset({
    "above", "anybody", "anyone", "anywhere", "audio", "away", "back",
    "behind", "below", "corner", "direction", "elsewhere", "front",
    "gallery", "hall", "inside", "nearby", "nobody", "nowhere",
    "offstage", "origin", "outside", "place", "room", "side",
    "somebody", "someone", "somewhere", "sound", "source", "voice",
    "whichever", "whoever",
})
_UNRESOLVED_SOURCE_MODS = frozenset({
    "another", "any", "distant", "either", "far", "hidden", "offstage",
    "other", "some", "uncertain", "unidentified", "unknown", "unnamed",
    "unseen", "unspecified",
})
_SOURCE_PREP_STOPS = frozenset({
    "about", "above", "across", "after", "against", "along", "around",
    "at", "before", "behind", "below", "beneath", "beside", "between",
    "beyond", "by", "for", "from", "in", "inside", "into", "near",
    "next", "of", "off", "on", "onto", "opposite", "outside", "over",
    "past", "through", "to", "toward", "towards", "under", "with",
    "without",
})
_INTENTION_VERB_PAT = (
    r"(?:plan(?:ned|s|ning)?|intend(?:ed|s|ing)?|hop(?:e|es|ed|ing)|"
    r"want(?:ed|s|ing)?|expect(?:ed|s|ing)?|aim(?:ed|s|ing)?|"
    r"propos(?:e|es|ed|ing)|promis(?:e|es|ed|ing)|decid(?:e|es|ed)|wish(?:ed|es|ing)?)"
)
_MODAL_FUTURE_PAT = (
    r"(?:will|shall|would|may|might|can|could|must|should|(?:'ll|’ll)|"
    r"(?:am|is|are|was|were)\s+(?:going|about|set|meant|supposed|scheduled|expected|due)\s+to)"
)
_DEVICE_IDENTITY_INTENSIFIERS = frozenset({"very", "same", "exact"})
_HUMAN_AGENT_SUBJECT_WORDS = frozenset({
    "i", "you", "he", "she", "we", "they", "crew", "team", "staff", "group",
    "board", "committee", "family", "people", "everyone", "everybody",
    "someone", "somebody", "anyone", "anybody",
})


_COMMA_ADJUNCT_RE = lazy_compile(r"(?:,[^,]+)+,")


# An adjacent subject pronoun can continue a named person's intransitive
# action. An object or coordinated subject would introduce another candidate.
_PRONOUN_ANTECEDENT_RE = lazy_compile(
    rf"^(?P<subject>(?:{_EVIDENCE_WORD_PAT}\s+){{0,5}}{_EVIDENCE_WORD_PAT})\s+"
    rf"(?:{_POSTURE_VERBS_PAT}|[a-z]+ed|spoke|(?:is|was) (?:here|there))"
    r"(?: (?:away|back|forward|aside|up|down))?"
    rf"(?: (?:at|in|on|by) the (?P<place>{_EVIDENCE_WORD_PAT}))?(?: to (?:speak|listen))?$",
    re.I,
)
_GENDER_NOUN_PRONOUNS = {"woman": "she", "girl": "she", "lady": "she", "man": "he", "boy": "he", "gentleman": "he"}
_DREAM_SETTING_RE = lazy_compile(r"\bin\s+(?:a|the|my|your|his|her|our|their)\s+(?:dreams?|nightmares?)\b", re.I)
_ROLE_EVENT_NP = rf"(?:the|this|that)\s+{_EVIDENCE_WORD_PAT}"
# Calendar names form a closed class. Keep the entire qualifier attached
# unless it supplies a time for the matrix assertion.
_WEEKDAY = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_CALENDAR_TIME = rf"{_WEEKDAY}(?: (?:morning|afternoon|evening|night))?"
_ROLE_ASSERTION_TIME_RE = lazy_compile(
    rf"^(?:(?:{_DURATION}\s+)?(?:before|after)\s+{_ROLE_EVENT_NP},"
    rf"|(?:during|as of)\s+{_ROLE_EVENT_NP},"
    rf"|following\s+(?:the|this|that)\s+{_EVIDENCE_WORD_PAT}ing,"
    rf"|in the presence of both\s+{_EVIDENCE_WORD_PAT},"
    rf"|(?:on|by|before|after|as of)\s+{_CALENDAR_TIME},?"
    r"|(?:at|by|before|after|as of)\s+"
    r"(?:dawn|daybreak|sunrise|noon|midday|sunset|dusk|nightfall|midnight),?)\s+", re.I,
)
# Gutenberg prose is hard-wrapped: one line break inside a paragraph is only a
# space, and a paragraph break ends the paragraph. The continuation guards read
# a whole paragraph with its single line breaks folded, so a wrapped paragraph
# behaves exactly like the same text on one line (#2391 r5), however the source
# spells the break: CRLF, a lone CR or LF (#2391 r7 BLOCKER 1). When the next
# quotation starts its own line the line break is a new turn, not a
# continuation of the tag before it (#2391 r6 BLOCKER 1).
_CONTINUATION_LINE_WRAP = lazy_compile(rf"[ \t]*{_LINE_BREAK}[ \t]*")

# Historical reading-policy names shared across Step 1 readers and checkpoints (#4781, #4785).
BEFORE_LATER_MARKS = "before_later_marks"
BEFORE_DAMAGED_MARKS = "before_damaged_marks"
BEFORE_LABEL_DOUBTS = "before_label_doubts"
BEFORE_SETTLED_MARKS = "before_settled_marks"
_OLDER_READING_CONTEXT_KEYS = (
    "earlier_reading",
    "before_post_carry",
    "before_asked_her",
    "before_paragraph_join",
)


class QuoteReadingPolicy(NamedTuple):
    """Immutable Step 1 quote-reading policy threaded explicitly across readers and caches (#4785)."""

    earlier_reading: bool | str = False
    before_post_carry: bool = False
    before_asked_her: bool = False
    before_paragraph_join: bool = False
    before_settled_marks: bool = False
    before_label_doubts: bool = False
    joins_paragraphs: bool = False

    def is_before_settled_marks(self) -> bool:
        return bool(
            self.before_settled_marks
            or self.before_paragraph_join
            or self.earlier_reading
            or self.before_post_carry
            or self.before_asked_her
        )

    def is_before_paragraph_join(self) -> bool:
        return not self.joins_paragraphs and bool(
            self.before_paragraph_join
            or self.earlier_reading
            or self.before_post_carry
            or self.before_asked_her
        )

    def as_standalone_kwargs(self, *, default_earlier: bool = True) -> dict:
        """Keyword arguments for standalone `analyze_outer_quote_regions` calls."""
        kwargs: dict = {
            "before_post_carry": self.before_post_carry,
            "before_asked_her": self.before_asked_her,
            "before_paragraph_join": self.before_paragraph_join,
            "before_label_doubts": self.before_label_doubts,
            "joins_paragraphs": self.joins_paragraphs,
        }
        if isinstance(self.earlier_reading, str):
            kwargs["earlier_reading"] = self.earlier_reading
        elif not default_earlier:
            kwargs["earlier_reading"] = bool(self.earlier_reading)
        return kwargs


DEFAULT_QUOTE_READING_POLICY = QuoteReadingPolicy()
STEP1_READING_CURRENT = "v1"
STEP1_READING_POLICIES = MappingProxyType({
    STEP1_READING_CURRENT: DEFAULT_QUOTE_READING_POLICY,
})


def coerce_quote_reading_policy(policy=None) -> QuoteReadingPolicy:
    """Normalize an explicit reading policy to an immutable `QuoteReadingPolicy`."""
    if policy is None:
        return DEFAULT_QUOTE_READING_POLICY
    if isinstance(policy, QuoteReadingPolicy):
        return policy
    raise TypeError(f"Expected QuoteReadingPolicy or None, got {type(policy).__name__}")


def normalize_iter_reading_policy(
    *,
    reading_policy=None,
    earlier_reading=False,
    before_paragraph_join: bool = False,
    before_label_doubts: bool = False,
    before_post_carry: bool = False,
    before_asked_her: bool = False,
) -> QuoteReadingPolicy:
    """Combine `iter_chunk_quote_analyses` kwargs and an explicit `QuoteReadingPolicy` into one canonical key."""
    base = coerce_quote_reading_policy(reading_policy)
    eff_earlier = earlier_reading if earlier_reading is not False else base.earlier_reading
    eff_bpj = bool(before_paragraph_join or base.before_paragraph_join)
    eff_bld = bool(before_label_doubts or base.before_label_doubts)
    eff_bpc = bool(before_post_carry or base.before_post_carry)
    eff_bah = bool(before_asked_her or base.before_asked_her)
    eff_settled = bool(base.before_settled_marks)
    if isinstance(eff_earlier, str) and eff_earlier.endswith(BEFORE_LABEL_DOUBTS):
        eff_earlier = eff_earlier.removesuffix(BEFORE_LABEL_DOUBTS) or False
        eff_bld = True
    if eff_earlier == BEFORE_SETTLED_MARKS:
        eff_earlier = False
        eff_settled = True
    if eff_bpj or eff_earlier or eff_bpc or eff_bah:
        eff_settled = True
    return QuoteReadingPolicy(
        earlier_reading=eff_earlier,
        before_post_carry=eff_bpc,
        before_asked_her=eff_bah,
        before_paragraph_join=eff_bpj,
        before_settled_marks=eff_settled,
        before_label_doubts=eff_bld,
        joins_paragraphs=base.joins_paragraphs,
    )


def get_quote_reading_policy(analysis_or_context=None, *, before_paragraph_join: bool = False) -> QuoteReadingPolicy:
    """Extract the reading policy from a chunk analysis or its context."""
    if isinstance(analysis_or_context, QuoteReadingPolicy):
        if before_paragraph_join and not analysis_or_context.before_paragraph_join:
            return analysis_or_context._replace(before_paragraph_join=True, before_settled_marks=True)
        return analysis_or_context
    analysis = analysis_or_context if isinstance(analysis_or_context, Mapping) else None
    if isinstance(analysis, ChunkAnalysis):
        context = analysis.chunk_quote_context
    else:
        context = analysis.get("chunk_quote_context", analysis) if analysis else analysis
    older_auto = bool(
        analysis is not None
        and ("auto_quote_spans" in analysis or "auto_quote_unverified" in analysis)
        and "later_quote_reading" not in analysis
    )
    if not isinstance(context, Mapping):
        if before_paragraph_join:
            return QuoteReadingPolicy(before_paragraph_join=True, before_settled_marks=True)
        if older_auto:
            return QuoteReadingPolicy(before_settled_marks=True)
        return DEFAULT_QUOTE_READING_POLICY
    earlier = context.get("earlier_reading", False)
    before_settled = bool(context.get(BEFORE_SETTLED_MARKS, False) or older_auto)
    if isinstance(earlier, str) and earlier.endswith(BEFORE_LABEL_DOUBTS):
        earlier = earlier.removesuffix(BEFORE_LABEL_DOUBTS) or False
        before_label = True
    else:
        before_label = False
    if earlier == BEFORE_SETTLED_MARKS:
        earlier = False
        before_settled = True
    bpj = bool(before_paragraph_join or context.get("before_paragraph_join", False))
    bpc = bool(context.get("before_post_carry", False))
    bah = bool(context.get("before_asked_her", False))
    bld = bool(before_label or context.get("before_label_doubts", False))
    if bpj or earlier or bpc or bah:
        before_settled = True
    return QuoteReadingPolicy(
        earlier_reading=earlier,
        before_post_carry=bpc,
        before_asked_her=bah,
        before_paragraph_join=bpj,
        before_settled_marks=before_settled,
        before_label_doubts=bld,
    )


def resolve_quote_reading_policy(
    reading_policy=None,
    analysis=None,
    *,
    before_paragraph_join: bool = False,
) -> QuoteReadingPolicy:
    """Resolve explicit `reading_policy`, falling back to `analysis["chunk_quote_context"]` when omitted."""
    if reading_policy is not None:
        return get_quote_reading_policy(reading_policy, before_paragraph_join=before_paragraph_join)
    return get_quote_reading_policy(analysis, before_paragraph_join=before_paragraph_join)


def get_step1_reading_version(analysis) -> str | None:
    """Return the persisted `step1_reading` version tag for `analysis`, or None if non-current."""
    if not isinstance(analysis, Mapping):
        return None
    policy = get_quote_reading_policy(analysis)
    for version, registered in STEP1_READING_POLICIES.items():
        if policy == registered:
            return version
    return None


def update_step1_reading(existing, chunks_before: int, chunk_version: str | None):
    """Advance a checkpoint's `step1_reading` marker for the next chunk (#4781).

    Homogeneous runs keep a compact scalar version string (`"v1"`); mixed
    legacy or diagnostic-failure runs expand to a per-chunk list.
    """
    if existing is None:
        if chunk_version is None:
            return None
        return chunk_version if chunks_before == 0 else [None] * chunks_before + [chunk_version]
    if isinstance(existing, str):
        if chunk_version == existing:
            return existing
        return [existing] * chunks_before + [chunk_version]
    readings = list(existing[:chunks_before])
    while len(readings) < chunks_before:
        readings.append(None)
    readings.append(chunk_version)
    if chunk_version is not None and all(value == chunk_version for value in readings):
        return chunk_version
    return readings


def normalize_step1_reading(step1_reading, chunks_done: int) -> tuple[bool, tuple[str | None, ...] | None]:
    """Validate and normalize a checkpoint's `step1_reading` marker into per-chunk version tags."""
    if step1_reading is None:
        return True, None
    if isinstance(step1_reading, str):
        if step1_reading in STEP1_READING_POLICIES:
            return True, (step1_reading,) * chunks_done
        return False, None
    if isinstance(step1_reading, (list, tuple)):
        if len(step1_reading) != chunks_done:
            return False, None
        if all(value is None or (isinstance(value, str) and value in STEP1_READING_POLICIES)
               for value in step1_reading):
            return True, tuple(step1_reading)
        return False, None
    return False, None
