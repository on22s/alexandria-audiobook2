"""Where is the spoken text, according to the book itself?

WHY THIS EXISTS. Generation is told to drop the outermost dialogue quotes -
`text` is what the TTS voice says, and a voice should not say punctuation. The
instruction is followed unevenly (22%, 16% and 1% retention across three
books), and either way the FACT that a line was speech is destroyed rather than
recorded. Everything downstream then has to re-infer it from prose the model
already rewrote: today's attribution scorer guesses from quote coverage, and it
guessed wrong three times before it was trusted.

So the map is built from the SOURCE, before any model touches it, and travels
with the entries as data. Two consequences worth having:

  - it does not depend on the model complying with anything;
  - the attribution question becomes "who said this known line", which is the
    formulation that reaches 90.6% on PDNC with an 8B model, rather than
    "segment this prose and also tell me who spoke".

QUOTE MARKS ARE ONE CONVENTION, NOT THE CONVENTION. Authors also mark speech
with an em dash at the start of a line, or with a script-style `NAME:` prefix.
The convention is detected per book rather than assumed, because assuming one
is how a book with 6,925 quote marks in its source was recorded here as "a book
that does not mark dialogue".
"""

from bisect import bisect_left, bisect_right
from collections import Counter, deque
from itertools import pairwise
import logging
import math
import re
from typing import NamedTuple
import unicodedata

from lazy_regex import lazy_compile
from speaker_identity import get_speaker_identity_key, is_speaker_merge_allowed
from source_normalization import PARAGRAPH_BREAK as BLANK_LINE, iter_source_paragraph_ranges
from silent_word_characters import (
    SILENT_WORD_CHARACTERS, map_word_boundaries_to_spaces, remove_silent_word_characters,
)
from aisha_quote_conventions import (
    HORIZONTAL_SPACE, LINE_BREAK, MIN_CONVENTION_PAIRS, PAIRED, QUOTE_MARKS, QUOTE_OPENERS,
    _BOOK_DASH_SPACE, _CJK_OR_HANGUL_FOLLOW, _LABEL_COMBINING_MARKS, _MEASURE_UNITS,
    _NON_WHITESPACE, _PAIRED_MARK_RE, _QUOTE_MARKS_RE, _REPLY_ATTRIBUTIONS, _REPLY_HONORIFICS,
    _REPLY_START, _ambiguous_mark_roles, _chevron_direction, _closer_marks, _content_span,
    _count_guillemet_shapes, _fold_speaker_label_key, _get_corroborated_names,
    _get_unclosed_openers, _has_non_inch_high_mark, _has_word_character, _is_capitalized_name,
    _is_closer_shaped, _is_independent_quote_turn, _is_mixed_reprise_close, _next_blank_line,
    _paired_spans, _paragraph_breaks, _paragraph_end, _paragraph_start, _read_reply_attribution,
    classify_german_high_marks, digit_ended_german_speech_closes, get_guillemet_direction,
    is_glued_cjk_closer, is_inch_mark, is_measurement_continuation, is_number_char,
    is_speech_opener_shaped, low_high_closes_with_polish_quote,
)
from aisha_dash_dialogue import (
    DASH_LINE, DASH_MARKS, INTERIOR_DASH_TURN, LABEL_LINE, LOCAL_ELISION_RE, OTHER_PAIRED,
    UNCLOSED_OPENERS, _DASH_ATTRIBUTION_PARTICLES, _DASH_ENGLISH_FORMS, _DASH_FRENCH_ONLY_VERBS,
    _DASH_HEADING_SHAPE, _DASH_IMPERATIVE_OBJECT_PREPOSITIONS, _DASH_MARK_PATTERN, _DASH_NOT_TAG,
    _DASH_OTHER_PERSON, _DASH_PRESENT_IMPERATIVE, _DASH_REPORTING_VERBS, _DASH_SEPS,
    _DASH_TAG_FORMS, _DASH_WORK_TITLE_LEAD, _GERMAN_REPORTING_VERBS, _NESTED_MARK_RE,
    _OTHER_PAIRED_SPECS, _count_convention_pairs, _dash_preverb_is_subject, _dash_tabled_tag_word,
    _dash_tag_clause_end, _dash_tag_tokens, _dash_tag_verb, _get_dash_tag_verdict,
    _has_weak_dash_speech_opener, _label_line_ranges, _weak_dash_continuation_ranges,
    _weak_dash_dialogue_established, _weak_dash_evidence, _weak_dash_is_anchored,
    _weak_dash_is_attribution, _weak_dash_is_structural, _weak_dash_refused_ranges,
    _weak_dash_run_joins_words, count_dash_lines, dash_line_opening_prefixes,
    dash_line_unverified_prefixes, dash_line_unverified_ranges, dash_line_unverified_tails,
    get_dash_line_reading, get_dash_mark, get_dash_mark_length, get_inner_stop,
    get_masked_inner_quotes, get_nested_quote_matcher, has_strong_dash_line, is_dash_attribution,
    is_quote_reporting_tag, is_stopped_reporting_quote, iter_dash_lines, split_dash_line,
    validate_spoken_spans,
)

__all__ = (
    "DASH_MARKS",
    "LINE_BREAK",
    "LOCAL_ELISION_RE",
    "NON_BREAKING_CHANNELS",
    "NonBreakingSpan",
    "OTHER_PAIRED",
    "PAIRED",
    "SourceSpanError",
    "_BOOK_DASH_SPACE",
    "_CJK_OR_HANGUL_FOLLOW",
    "_DASH_ENGLISH_FORMS",
    "_DASH_FRENCH_ONLY_VERBS",
    "_DASH_HEADING_SHAPE",
    "_DASH_MARK_PATTERN",
    "_DASH_NOT_TAG",
    "_DASH_PRESENT_IMPERATIVE",
    "_DASH_REPORTING_VERBS",
    "_DASH_SEPS",
    "_DASH_TAG_FORMS",
    "_DASH_WORK_TITLE_LEAD",
    "_MEASURE_UNITS",
    "_NESTED_MARK_RE",
    "_REPLY_ATTRIBUTIONS",
    "_REPLY_START",
    "_count_guillemet_shapes",
    "_get_corroborated_names",
    "_get_dash_tag_verdict",
    "_get_unclosed_openers",
    "_has_non_inch_high_mark",
    "_has_weak_dash_speech_opener",
    "_is_capitalized_name",
    "_is_closer_shaped",
    "_is_independent_quote_turn",
    "_is_mixed_reprise_close",
    "_paragraph_breaks",
    "_read_reply_attribution",
    "_weak_dash_evidence",
    "_weak_dash_is_anchored",
    "_weak_dash_is_attribution",
    "_weak_dash_is_structural",
    "_weak_dash_run_joins_words",
    "apply_dialogue_map",
    "apply_source_narration",
    "apply_source_speakers",
    "classify_german_high_marks",
    "dash_line_opening_prefixes",
    "dash_line_unverified_prefixes",
    "dash_line_unverified_ranges",
    "detect_convention",
    "digit_ended_german_speech_closes",
    "get_dash_line_reading",
    "get_dash_mark",
    "get_dash_mark_length",
    "get_inner_stop",
    "get_interior_dash_ambiguities",
    "get_masked_inner_quotes",
    "get_nested_quote_matcher",
    "get_non_breaking_spans",
    "get_other_speech_spans",
    "get_source_match_positions",
    "get_source_narration",
    "get_source_span_fragments",
    "has_strong_dash_line",
    "is_dash_attribution",
    "is_glued_cjk_closer",
    "is_measurement_continuation",
    "is_stopped_reporting_quote",
    "low_high_closes_with_polish_quote",
    "mark_entries",
    "speaker_labels",
    "spoken_spans",
    "uses_speaker_labels",
)


def detect_convention(text):
    """-> the name of the dialogue convention this text uses, or None.

    Counted rather than guessed: whichever marker actually carries the
    dialogue wins, and a book that uses none returns None so the caller can
    say "cannot tell" instead of returning an empty map that reads as "no
    dialogue".
    """
    counts = {
        "paired_quotes": _count_convention_pairs(text),
        "dash_lines": count_dash_lines(text),
        "label_lines": len(LABEL_LINE.findall(text)),
    }
    best = max(counts, key=counts.__getitem__)
    if counts[best] < MIN_CONVENTION_PAIRS:
        return None
    return best


def _dash_line_spans(text, convention=None, weak_dash=None):
    return [
        (start, end)
        for match in iter_dash_lines(text, convention, weak_dash)
        for kind, start, end in split_dash_line(text, match.start(1), match.end(1))[0]
        if kind == "SPOKEN"
    ]


def spoken_spans(text, convention=None, weak_dash=None, *, strip_edges=True, speaker_names=None):
    """-> sorted, non-overlapping (start, end) offsets of spoken text.

    `weak_dash` is the whole-book `--` decision for a chunk that cannot see
    its book (`mark_entries`, `split_into_chunk_records` pass it); when unset,
    `iter_dash_lines` asks `text` itself.

    `strip_edges=False` keeps the raw pair bounds, including the whitespace
    just inside a delimiter. Callers that protect a quotation from a cut or
    prove a source pair need those bounds; the default is the speakable text
    `analyze_outer_quote_regions` emits (#2470).
    """
    if convention is None:
        convention = detect_convention(text)
    if convention is None:
        return []
    if convention == "paired_quotes":
        if not strip_edges:
            # Chunk cuts, saved checkpoints and preflight read the raw bounds.
            spans = _paired_spans(text, speaker_names=speaker_names, by_shape=False)
        else:
            spans = (_paired_spans(text, speaker_names=speaker_names)
                     if speaker_names else _paired_spans(text))
    elif convention == "dash_lines":
        spans = _dash_line_spans(text, convention, weak_dash)
    elif convention == "label_lines":
        spans = [(m.start(2), m.end(2)) for m in LABEL_LINE.finditer(text)]
    else:
        raise ValueError(f"Unknown dialogue convention: {convention!r}")
    validate_spoken_spans(spans, text)
    spans.sort()
    merged = _merge_sorted_ranges(spans)
    if convention == "paired_quotes" and strip_edges:
        # Speakable spans omit the whitespace just inside a delimiter, the
        # same characters `analyze_outer_quote_regions` leaves out of its
        # region text (#2470). Trim AFTER the merge so an overlap the raw
        # pair bounds already joined is not split into two spans; callers
        # that need the raw bounds pass `strip_edges=False`.
        trimmed = []
        for start, end in merged:
            start, end = _content_span(text, start, end)
            if start < end:  # a whitespace-only body has no words to speak
                trimmed.append((start, end))
        merged = trimmed
    return merged


def _merge_sorted_ranges(ranges):
    """-> sorted `(start, end)` ranges with every touching or overlapping run joined."""
    merged = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _unclosed_opener_spans(text, pairs, inside_primary):
    """-> [(start, end)] for every unclosed opener, empty bodies included.

    The range runs from just after the mark to the end of its paragraph. A body
    of nothing but whitespace is still returned here, so that the one place
    that knows which openers are unclosed is also the place mark_entries asks
    about a line straddling such a mark. get_other_speech_spans drops those
    ranges because they are not speech.

    `inside_primary(start, end)` is the caller's membership test against the
    merged primary pairs, so the pairs are merged once per call (#2420).
    """
    # An opening mark with no partner: speech to the end of its paragraph.
    # Membership is one bisect into the merged pairs, not a scan of all of
    # them per opener, which made well-formed books quadratic. The mark that
    # CLOSES a real pair is skipped: `“` closes `„…“`, so without this every
    # German speech ended in a phantom "unclosed opener".
    # A “ that closes a „ is no opener either, even when that pair was refused
    # (#3692). One that begins a paragraph still opens a speech.
    closed = {stop for _begin, stop in pairs} | {
        at for at in _ambiguous_mark_roles(text)[0] if text[_paragraph_start(text, at):at].strip()}
    spans = []
    # Openers are ordered: reuse this paragraph's end, including the absence
    # of another break, as _paired_spans does.
    for opener, closer in UNCLOSED_OPENERS.items():
        paragraph_break = None
        for match in re.finditer(re.escape(opener), text):
            start = match.start() + 1
            if text.startswith(closer, start):  # “” is closed, just empty
                continue
            if match.start() in closed:
                continue
            if inside_primary(start, start):
                continue
            if paragraph_break is None or 0 <= paragraph_break < start:
                paragraph_break = _next_blank_line(text, start)
            spans.append((start, len(text) if paragraph_break == -1 else paragraph_break))
    return spans


# The #2399 note shape has its OWN constants (#2447 gate 1 nit 2), not the
# dash-attribution ones: the two questions ("is this a signature line?" and
# "is this an inner note?") happen to share a shape today, but a dash tweak
# must not silently change which chevron bodies surface as notes.
_NOTE_SENTENCE_END = ".!?…。！？"
_NOTE_PARTICLES = frozenset(
    ("de", "van", "von", "der", "den", "da", "di", "du", "la", "le", "del",
     "della", "dos", "das", "of", "bin", "ibn", "al", "el", "y", "e"))
_NOTE_MAX_WORDS = 5


def _is_note_fragment(content):
    """-> True when a chevron pair's body reads as an inner note, not a sentence.

    A note consumed by the primary-delimiter guard (`«odd»`, `«Hallo»`,
    `«The Times»`) is a single word or a short title-shaped phrase, with no
    sentence-final punctuation. Narration that merely lies between two
    reversed speeches (`He walked over.`, `Two words`) has a sentence shape
    or a lowercase non-title word and stays unflagged (#2399). A one-word
    body must contain a letter: `«42»` is not a note (#2447 gate 1 nit 1).
    """
    body = content.strip()
    if not body or body[-1] in _NOTE_SENTENCE_END:
        return False
    words = body.split()
    if not 1 <= len(words) <= _NOTE_MAX_WORDS:
        return False
    if len(words) == 1:
        return any(char.isalpha() for char in body)
    return all(word in _NOTE_PARTICLES or word[0].isupper()
               for word in words)


# Adjacent primary marks rule out inner primary quotes. Secondary marks,
# vertical brackets, ornamental quotes, measurements and markup also veto.
_SECONDARY_MARKS = "".join(op + cl for _, op, cl, _ in _OTHER_PAIRED_SPECS)
_CONTINUATION_BREAK = lazy_compile(
    rf"['{re.escape(_SECONDARY_MARKS)}＇`′″‵‶<>:：]|&(?:lt|gt|quot);")


def _has_quote_punctuation(text):
    return any(unicodedata.category(char) in {"Pi", "Pf", "Ps", "Pe"}
               or "QUOTATION MARK" in unicodedata.name(char, "") for char in text)


_DROPPED_G_PARTICIPLES = frozenset((
    "achin agreein aimin answerin appearin arguin armin askin assistin attackin "
    "attendin avoidin awakenin backin bailin bakin bannin bargainin barkin bashin "
    "bathin battlin beamin bearin beatin becomin beggin beginnin bein believin "
    "belongin bendin bettin bindin bitin blamin blastin bleedin blessin blinkin "
    "blockin bloomin blowin bluffin blushin boardin boastin boilin borin borrowin "
    "bossin botherin bouncin bowin bowlin braggin breakin breathin breedin brewin "
    "bringin brushin bubblin bucklin budgin buildin bumpin burnin burstin buryin "
    "bustin buyin callin campin cannin capturin carin carryin carvin cashin "
    "castin catchin changin chantin chargin charmin chasin chatterin cheatin "
    "checkin cheerin chewin chillin chokin choosin choppin chucklin churnin "
    "claimin clampin clappin clashin cleanin clearin clickin climbin clingin "
    "clippin cloggin closin clownin clutchin coastin coilin coinin combin comin "
    "commandin complainin confessin confidin considerin containin continuin "
    "cookin coolin copin copyin costin coughin countin courtin coverin cowerin "
    "crackin crammin crashin crawlin creakin creamin creepin crossin crouchin "
    "crowin crownin crumblin crunchin crushin cryin cuddlin curin cussin cuttin "
    "dancin darin darkenin dartin dashin datin dealin deceivin decidin deepenin "
    "defendin deliverin demandin dependin deservin detainin differin diggin "
    "dinin disappearin discoverin discussin ditchin dividin divin dodgin doin "
    "doublin doubtin draggin drainin drawin dreadin dreamin dressin driftin "
    "drillin drinkin drippin drivin droolin droppin drownin drummin dryin duckin "
    "dumpin dwellin dyin earnin eatin endin endurin enterin entertainin escapin "
    "excitin existin expectin explainin explorin extendin facin fadin failin "
    "faintin fallin farmin fastenin favorin fearin feedin feelin fetchin fiddlin "
    "fightin figurin filin fillin findin finishin firin fishin fittin fixin "
    "flailin flamin flappin flashin flatterin fleein flinchin flingin flippin "
    "flirtin floatin floggin floppin flowin flushin flutterin flyin foamin "
    "foldin followin foolin forgettin forgivin framin freein freezin frettin "
    "frightenin frownin fryin fussin gainin gamblin gaspin gatherin gazin gearin "
    "gettin givin glancin glarin gleamin gleanin glidin glimmerin glistenin "
    "glowin gnawin goin grabbin grantin greetin grievin grillin grindin grinnin "
    "grippin groanin groomin groundin growin growlin grumblin gruntin guardin "
    "guessin guidin gulpin gunnin gushin hailin hammerin handin handlin hangin "
    "hankerin happenin harmin hastenin hatchin hatin haulin havin headin healin "
    "hearin heatin helpin hidin hintin hirin hissin hitchin hittin hoardin "
    "holdin honorin hopin hoppin hostin hoverin howlin huddlin huffin huggin "
    "hummin huntin hurryin hurtin hushin hustlin ignorin imaginin informin "
    "insistin intendin invadin invitin itchin jabbin jailin jammin jeerin joggin "
    "joinin jokin judgin jugglin jumpin keepin kickin kiddin killin kissin "
    "kneelin knittin knockin knowin laborin laggin landin lastin latchin laughin "
    "layin leadin leakin leanin leapin learnin leavin lendin lettin lickin "
    "liftin lightenin lightin likin limpin lingerin listenin listin livin loadin "
    "loanin lockin loggin longin lookin loomin loosenin losin lovin lowerin "
    "luggin lurkin lyin mailin maintainin makin managin marchin markin marryin "
    "mashin matchin matterin meanin measurin meddlin meetin meltin mendin messin "
    "mindin missin mixin moanin mockin moppin mountin movin muggin mullin "
    "mumblin munchin murderin mutterin naggin nailin namin nappin nearin needin "
    "noddin noticin observin obtainin offerin openin orderin owin ownin pacin "
    "packin paddlin paintin pantin parkin partin passin patchin pawin payin "
    "peekin peelin peepin peerin performin persistin pettin pickin pilin pinchin "
    "pinnin pitchin placin plannin plantin playin pleadin ploddin plottin plowin "
    "pluckin pluggin plungin pointin pokin ponderin poppin postin poundin pourin "
    "poutin praisin prayin preachin pressin pretendin printin promisin protectin "
    "protestin provin providin prowlin pryin pullin pumpin punchin punishin "
    "pushin puttin quibblin quittin quiverin racin rainin ramblin rammin rangin "
    "rantin rappin rattlin reachin reactin readin reapin receivin recoverin "
    "regrettin relyin remainin rememberin rentin repeatin replyin reportin "
    "requestin resistin restin restorin retainin returnin reviewin rhymin ridin "
    "riggin ringin rippin risin riskin roamin roarin roastin robbin rockin "
    "rollin rootin rottin rowin rubbin ruinin runnin rushin rustin rustlin "
    "saddlin sailin savin sawin sayin scannin scarin scatterin schoolin scoldin "
    "scorin scornin scoutin scowlin scramblin scrapin scratchin screamin screwin "
    "scribblin scrollin scrubbin sealin searchin seatin securin seein seekin "
    "seemin seepin sellin sendin servin settin settlin sewin shakin shamin "
    "shapin sharin shatterin shavin sheddin shieldin shiftin shinin shippin "
    "shiverin shockin shootin shoppin shoutin shovin showin shreddin shrinkin "
    "shruggin shunnin shuttin sighin singin sinkin sinnin sippin sittin skatin "
    "sketchin skimmin skinnin skippin slammin slappin slashin slayin sleepin "
    "slidin slippin slitherin sloppin slouchin slowin sluggin slumpin smashin "
    "smearin smellin smilin smirkin smokin smotherin smugglin snaggin snappin "
    "snatchin sneakin sneerin sniffin snorin snortin snowin snubbin soarin "
    "sobbin softenin soilin sortin soundin sowin sparklin speakin speedin "
    "spellin spendin spillin spinnin spittin splashin splittin spoilin spookin "
    "spottin sprawlin sprayin spreadin springin sprinklin sprintin spyin "
    "squintin stabbin stackin staggerin stainin stalkin stallin stammerin "
    "stampin standin starin startin starvin stayin stealin steamin steerin "
    "stemmin steppin stewin stickin stingin stinkin stirrin stitchin stompin "
    "stoppin storin stormin stowin strainin stranglin strappin strayin streamin "
    "stretchin strikin stringin strippin strollin strugglin strummin struttin "
    "studyin stuffin stumblin stumpin stunnin suckin sufferin suggestin sunnin "
    "supportin supposin sustainin swallowin swarmin swayin swearin sweatin "
    "sweepin swellin swimmin swingin switchin takin talkin tamin tamperin tappin "
    "tastin teachin tearin teasin tellin tendin testin thankin thawin thinkin "
    "thinnin threatenin thrillin throbbin throwin thrustin thumpin thunderin "
    "tickin ticklin tightenin tillin timin tinkerin tippin tirin toastin toilin "
    "tossin touchin towerin towin tracin trackin tradin trailin trainin trampin "
    "trappin trashin travelin treadin treatin tremblin trickin trimmin trippin "
    "trottin troublin trustin tryin tuckin tuggin tumblin turnin twistin "
    "twitchin tyin unpackin untyin usin vanishin venturin viewin visitin votin "
    "vowin wadin waggin wailin waitin wakin walkin wanderin wantin warmin warnin "
    "washin wastin watchin waterin wavin weakenin wearin weatherin weavin weepin "
    "weighin welcomin wettin wheelin whimperin whinin whippin whiskin whisperin "
    "whistlin widenin wieldin willin windin winkin winnin wipin wirin wishin "
    "witherin wobblin wonderin workin worryin woundin wrappin wrestlin wringin "
    "writin yawnin yellin yelpin yieldin zippin zoomin"
).split())
_DROPPED_G_PROGRESSIVE = lazy_compile(
    r"\b(?:(?:[Ii]['’]m|(?:[Ww]e|[Yy]ou)['’]re)[ \t]+[a-z]+in|"
    r"(?:I['’]M|(?:WE|YOU)['’]RE)[ \t]+[A-Z]+IN)['’](?!\w)")


def _is_dropped_g_progressive(match):
    return match.group().split()[1][:-1].lower() in _DROPPED_G_PARTICIPLES
_FRENCH_MODAL = lazy_compile(
    r"(?:je (?:peux|dois|vais)|tu (?:peux|dois|vas)|nous (?:pouvons|devons|allons)|"
    r"vous (?:pouvez|devez|allez))\b", re.IGNORECASE)


def _is_spaced_guillemet_opener(text, pos):
    """A repeated opener after indentation or a reporting lead signals damage."""
    if text[pos + 1] not in HORIZONTAL_SPACE:
        return False
    start = _paragraph_start(text, pos)
    left = pos
    while left > start and text[left - 1].isspace():
        left -= 1
    if left == start:
        return True
    # Bound the reporting lead, even on a long line of stray guillemets.
    lead = text[max(start, pos - 512):pos].rstrip()
    return lead.endswith(":") or _has_reporting_clause(lead)


def _has_foreign_mark(body):
    """Does the body hold a mark that plain speech would not?"""
    # Ignore only the apostrophes accounted for by a contracted progressive.
    punctuation = _DROPPED_G_PROGRESSIVE.sub(
        lambda match: " " if _is_dropped_g_progressive(match) else match.group(),
        body,
    )
    return bool(_CONTINUATION_BREAK.search(punctuation) or DASH_LINE.search(body)
                or _has_quote_punctuation(punctuation))


def _has_only_word_marks(body, paragraphs):
    """Do its apostrophes and colons belong to the words (#3710)?"""
    # pass_quality imports this module for the shared quote and tag rules.
    from pass_quality import get_single_quoted_speech_spans

    words = body
    for opener, _start, _end, closer in get_single_quoted_speech_spans(body):
        # A quotation in the middle of a clause belongs to the words (#4625).
        # Any other one may be a second speech.
        if (not body[_paragraph_start(body, opener):opener].rstrip()[-1:].isalnum()
                or not _has_word_character(body, closer + 1, _paragraph_end(body, closer))):
            return False
        words = f"{words[:opener]} {words[opener + 1:closer]} {words[closer + 1:]}"
    # A colon at the end of a paragraph, or after a printed name, introduces
    # what comes next.
    return not (LABEL_LINE.search(body)
                or any(_normalize(paragraph).endswith((":", "：")) for paragraph in paragraphs)
                or _has_foreign_mark(re.sub("['’:：]", " ", words)))


def _get_spoken_paragraphs(body):
    return [body[a:b] for a, b in iter_source_paragraph_ranges(body) if _normalize(body[a:b])]


# A note such as (?) or [3] right after the closing mark is not the next words.
_TAIL_NOTES = lazy_compile(r"(?:\s*(?:\([^()\r\n]*\)|（[^（）\r\n]*）|\[[^\[\]\r\n]*\]))+")


def _is_blank_or_tag(tail):
    notes = _TAIL_NOTES.match(tail)
    tail = tail[notes.end():] if notes else tail
    return not tail.strip() or is_quote_reporting_tag(tail)


def _get_unreopened_spans(text, primary_delimiters, inside_primary):
    """Find paragraph-bound pairs for the row check in mark_entries (#3048).

    A pair may hold whole primary pairs. The row check decides whether they
    are quotations inside the speech (#3692).
    """
    guillemet_opener = get_guillemet_direction(text)[0]
    marks = [match.start() for match in _PAIRED_MARK_RE.finditer(text)]
    loose = [index for index, at in enumerate(marks) if at not in primary_delimiters]
    for first, last in pairwise(loose):
        start, end = marks[first], marks[last]
        prior = marks[first - 1] if first else None
        if text[start] in ("«", "»") and text[start] != guillemet_opener:
            continue
        if text[end] not in _closer_marks(text[start]) or inside_primary(start, start):
            continue
        # A repeat opener belongs to the preceding damaged speech. Do not
        # take its last two paragraphs as a new, clean pair.
        if (prior is not None and prior not in primary_delimiters and text[prior] == text[start]
                and (is_speech_opener_shaped(text, prior)
                     or (text[prior] == guillemet_opener and _is_spaced_guillemet_opener(text, prior)))
                and not is_inch_mark(text, prior, text[prior])):
            continue
        gap = BLANK_LINE.search(text, start + 1, end)
        if not gap or not _has_word_character(text, start + 1, gap.start()):
            continue
        if not _has_word_character(text, _paragraph_start(text, end), end):
            continue
        # A reporting tag (#3667) or another whole speech (#3692) may follow
        # the closing mark. Any other text there still refuses the pair.
        stop = _paragraph_end(text, end)
        if last + 1 < len(marks) and marks[last + 1] in primary_delimiters:
            stop = min(stop, marks[last + 1])
        if text[_paragraph_start(text, start):start].strip() or not _is_blank_or_tag(text[end + 1:stop]):
            continue
        body = text[start + 1:end]
        if text[end] in '"＂“”' and is_number_char(body.rstrip()[-1]):
            continue
        body = _PAIRED_MARK_RE.sub(" ", body)
        if last > first + 1 or _has_foreign_mark(body):
            paragraphs = _get_spoken_paragraphs(body)
            if _has_one_short_middle(paragraphs) or not _has_only_word_marks(body, paragraphs):
                continue
        yield start + 1, end


_GERMAN_INDEFINITE = r"(?:niemand|(?:irgend)?jemand|irgendwer|(?:kein|jed)(?:er|es|e)|alle)"
_GERMAN_INDEFINITE_SUBJECT_TAG = lazy_compile(
    rf"({_GERMAN_INDEFINITE})((?:\s+\S+)*?)\s+((?:{_GERMAN_REPORTING_VERBS})\b.*)",
    re.IGNORECASE,
)
_GERMAN_INDEFINITE_VERB_TAG = lazy_compile(
    rf"(?:{_GERMAN_REPORTING_VERBS})\s+{_GERMAN_INDEFINITE}",
    re.IGNORECASE,
)
_GERMAN_SURNAME_ATTACHED = lazy_compile(
    rf"[\w\-‐‑‒–—−'’{_LABEL_COMBINING_MARKS}]"
)
# Structured noble and compound surname prefixes after a German indefinite.
# Bare German articles (der/die/das/den/dem) and German prepositional phrases
# (von der/von dem/von den/vom, zu der/zu dem/zu den) stay excluded so
# "Jemand von der Polizei rief." and "rief Jemand den Namen." stay unresolved.
_GERMAN_SURNAME_PREFIXES = frozenset((
    ("von", "und", "zu"),
    ("van", "der"), ("van", "den"), ("van", "de"), ("van", "'t"), ("van", "’t"),
    ("de", "la"), ("de", "le"), ("de", "las"), ("de", "los"),
)) | frozenset(
    (particle,) for particle in (
        (_DASH_ATTRIBUTION_PARTICLES - {"der", "den", "das"})
        | frozenset("zu zum zur des ter ten af".split())
    )
)
_GERMAN_SURNAME_HEAD = lazy_compile(r"(?:[a-z]+['’])?([^\W\d_])")
_REPORTING_TITLE_ABBREVS = frozenset(
    title.removesuffix(".").lower() for title in _REPLY_HONORIFICS if title.endswith(".")
) | frozenset("frl st gen sgt mag ing dipl mlle srta dokt".split())
_REPORTING_TITLE_QUALIFIER_WORDS = (
    "med|phil|jur|iur|rer|nat|pol|oec|theol|sc|sci|dent|techn|vet|hum|pharm|"
    "medic|agr|soc|univ|habil|mult|ing|dipl|mag|dr|prof|math|phys|chem|biol|"
    "hist|lit|litt|art|mus|psych|paed|päd|soz|econ|arch|hon|em|cand|lic|jr|sr|"
    "ret|publ|utr|lett"
)
_TITLE_HORIZONTAL_SPACE = r"[^\S\r\n\v\f\x1c-\x1f\x85\u2028\u2029]"
# Consume dotted academic qualifiers and initials together, only after a title.
# Unicode horizontal spaces (including thin spaces) and hyphens inside degrees
# or initials (Dr.-Ing., M.-L.) are allowed; a line break ends the title span.
_REPORTING_TITLE_QUALIFIERS = lazy_compile(
    rf"(?:(?:{_TITLE_HORIZONTAL_SPACE}*|[-‐‑])"
    rf"(?:ès{_TITLE_HORIZONTAL_SPACE}+)?"
    rf"(?:(?:{_REPORTING_TITLE_QUALIFIER_WORDS})\."
    rf"|[^\W\d_][{_LABEL_COMBINING_MARKS}]*\.))+",
    re.IGNORECASE,
)


def _is_reporting_title_clause(clause, delimiter):
    """Did this clause end at a title abbreviation that belongs to the next clause?"""
    if delimiter != ".":
        return False
    tokens = _dash_tag_tokens(clause, 0, len(clause))
    if not tokens or tokens[-1].end() != len(clause) - 1:
        return False
    last = tokens[-1].group()
    return last[0].isupper() and last.lower() in _REPORTING_TITLE_ABBREVS


def _has_german_surname_continuation(rest, *, complete=False):
    """Look for a capitalized head, possibly after a structured surname prefix."""
    if _GERMAN_SURNAME_ATTACHED.match(rest):
        return True
    words = rest.split()
    prefix_len = 0
    for length in (3, 2, 1):
        if tuple(words[:length]) in _GERMAN_SURNAME_PREFIXES:
            prefix_len = length
            break
    tail = words[prefix_len:]
    if not tail:
        return False
    for word in (tail if complete else tail[:1]):
        head = _GERMAN_SURNAME_HEAD.match(word)
        if not head or not head[1].isupper():
            return False
    return True


def _resolve_german_indefinite_clause(clause, *, titled):
    """Validate German indefinite subjects and return the clause for shared tag checks."""
    # A particle chain can put the verb beyond the shared four-word search, so
    # collapse a validated compound subject onto its leading token while keeping
    # the entire predicate for the shared reporting-tag checks.
    subject = _GERMAN_INDEFINITE_SUBJECT_TAG.match(clause)
    if subject:
        if subject[2]:
            if not _has_german_surname_continuation(subject[2], complete=True):
                return None
            return f"{subject[1]} {subject[3]}"
        return clause if titled else None
    inverted = _GERMAN_INDEFINITE_VERB_TAG.match(clause)
    if inverted and not _has_german_surname_continuation(clause[inverted.end():]):
        return None
    return clause


def _has_reporting_clause(text):
    """A row can contain action and a separate tag in either order."""
    text = unicodedata.normalize(
        "NFC", map_word_boundaries_to_spaces(remove_silent_word_characters(text))
    )
    start = 0
    titled = False
    while start < len(text):
        end, delimiter = _dash_tag_clause_end(text, start, len(text), quote=True)
        clause = _resolve_german_indefinite_clause(text[start:end].strip(), titled=titled)
        if clause is None:
            titled = False
            start = end
            continue
        if is_quote_reporting_tag(clause, inside_speech=True):
            return True
        # For a prepositional complement, check the predicate on its own
        # too. The shared reader distinguishes "ha dicho con firmeza"
        # from "ha dicho la verdad" when the verb leads the clause.
        words = _dash_tag_tokens(clause, 0, len(clause))
        verb = _dash_tag_verb(words)
        if (verb and verb[0] and verb[1] < len(words)
                and words[verb[1]].group().lower() in _DASH_IMPERATIVE_OBJECT_PREPOSITIONS
                and _dash_preverb_is_subject([word.group() for word in words[:verb[0]]])
                and not is_quote_reporting_tag(clause[:words[verb[1]].start()])
                and is_quote_reporting_tag(clause[words[verb[0]].start():])):
            return True
        titled = _is_reporting_title_clause(clause, delimiter)
        qualifiers = _REPORTING_TITLE_QUALIFIERS.match(text, end) if titled else None
        start = qualifiers.end() if qualifiers else end
    return False


def _is_plain_speech_row(text):
    """Require a single clause with evidence beyond a missing reporting tag."""
    from pass_quality import _SUBJECT_MODAL_RE

    end, _ = _dash_tag_clause_end(text, 0, len(text), quote=True)
    tokens = _dash_tag_tokens(text, 0, end)
    if end != len(text) or len(tokens) < 3 or _dash_tag_verb(tokens):
        return False
    dropped_g = _DROPPED_G_PROGRESSIVE.match(text)
    if (dropped_g and _is_dropped_g_progressive(dropped_g)) or _FRENCH_MODAL.match(text):
        # The tag reader only searches the first four words for a verb.
        return not any(_dash_tabled_tag_word(tokens, i) for i in range(4, len(tokens)))
    # A pronoun alone can also be an article in another language.
    return (tokens[0].group().lower() in _DASH_OTHER_PERSON
            and bool(_SUBJECT_MODAL_RE.match(text[tokens[1].start():])))


# A reporting line is short. Of the 391 collected in the reviews of #3532, the
# longest clause has 38 columns and the longest line 51. A wide character is two.
_REPORTING_CLAUSE_COLUMNS = 40
_REPORTING_LINE_COLUMNS = 60


_KANA_OR_HANGUL = lazy_compile(r"[\u3040-\u30ff\uac00-\ud7af]")


def _is_short_line(paragraph, wide):
    """Is this paragraph short enough to be nothing but a reporting line?"""
    def get_columns(text):
        return sum(wide if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)

    line = unicodedata.normalize("NFC", _normalize(paragraph))
    if get_columns(line) >= _REPORTING_LINE_COLUMNS:
        return False
    start = 0
    while start < len(line):
        end, _ = _dash_tag_clause_end(line, start, len(line), quote=True)
        if get_columns(line[start:end]) >= _REPORTING_CLAUSE_COLUMNS:
            return False
        start = end
    return True


def _get_wide_columns(text):
    """-> the columns of one wide character: a Chinese sentence needs fewer of them."""
    return 2 if _KANA_OR_HANGUL.search(text) else 3


def _has_one_short_middle(paragraphs, wide=None):
    """Is this one short line between two paragraphs?

    Two quotes that lost the marks around a short report look the same as one
    speech of three paragraphs. The marks and the voice cannot settle that shape.
    """
    if len(paragraphs) != 3:
        return False
    return _is_short_line(paragraphs[1], wide or _get_wide_columns("".join(paragraphs)))


# Below this many words on either side, a book cannot say how its speech or its
# narration reads. Measured on 1,572 cases from public-domain books.
_MIN_VOICE_WORDS = 1000
# The words of one paragraph are clear evidence from 20 to 1 (#4625).
_CLEAR_ODDS = math.log(20)
_VOICE_WORD = lazy_compile(r"[^\W\d_]+")


def _get_voice_words(text):
    """-> the words of the text, in pairs of characters where a script has no word spaces."""
    for word in _VOICE_WORD.findall(unicodedata.normalize("NFC", _normalize(text)).casefold()):
        if unicodedata.east_asian_width(word[0]) in "WF":
            yield from (word[at:at + 2] for at in range(max(1, len(word) - 1)))
        else:
            yield word


def _count_voice_words(text, spoken, unknown):
    """-> (words the book quotes, words it tells), leaving out the ranges in `unknown`."""
    said, told = Counter(), Counter()
    for start, end in spoken:
        said.update(_get_voice_words(text[start:end]))
    at = 0
    for start, end in [*_merge_sorted_ranges(sorted([*spoken, *unknown])), (len(text), len(text))]:
        told.update(_get_voice_words(text[at:start]))
        at = end
    return said, told


def _get_speech_odds(paragraphs, said, told):
    """-> above 0 when these paragraphs are more like the book's speech than its narration.

    0 when the book is too short to say.
    """
    totals = said.total(), told.total()
    if min(totals) < _MIN_VOICE_WORDS:
        return 0
    size = len(said.keys() | told.keys())
    return sum(math.log((said[word] + 1) / (totals[0] + size)) - math.log((told[word] + 1) / (totals[1] + size))
               for paragraph in paragraphs for word in _get_voice_words(paragraph)
               if word in said or word in told)


def _reads_as_narration(paragraphs, said, told):
    """Are these paragraphs more like the book's narration than its speech?"""
    return _get_speech_odds(paragraphs, said, told) < 0


def _names_speaker(text, speaker):
    """Does the text name the character who would say it?"""
    # pass_quality imports this module for the shared quote and tag rules.
    from pass_quality import NAME_ATTESTATION_UNATTESTED, get_name_attestation_verdict

    text, speaker = (unicodedata.normalize("NFC", value) for value in (text, speaker))
    # One mention in a script without capitals is "unverifiable", not absent.
    return get_name_attestation_verdict(speaker, text, 1) != NAME_ATTESTATION_UNATTESTED


def _is_character(speaker):
    """Can this label name a character? A reserved label cannot, even when every row has it."""
    return (isinstance(speaker, str) and bool(get_speaker_identity_key(speaker))
            and is_speaker_merge_allowed(speaker, speaker))


def _is_row_against_voice(text, speaker, doubtful=False):
    """Does this row report speech, or name the character who would say it?

    A row of plain speech may name anyone. In doubt, only plain speech will do.
    """
    return (_has_reporting_clause(text)
            or (not _is_plain_speech_row(text) and (doubtful or _names_speaker(text, speaker))))


def _get_lexical_speech_ranges(text, normalized_source, raw_offsets, quoted):
    """Locate consecutive spoken regions without guessing across missing text."""
    # pass_quality imports this module for the shared quote and tag rules.
    from pass_quality import analyze_outer_quote_regions
    from sieg_chunk_analysis import as_chunk_analysis

    cursor = 0
    start = None
    for region in as_chunk_analysis(analyze_outer_quote_regions(text)).region_rows():
        needle = _normalize(region["text"])
        if not needle:
            continue
        # Normalization retains guillemets. The lexical reader leaves
        # delimiters out of region text, including reversed guillemets.
        while cursor < len(normalized_source) and normalized_source[cursor] in " «»":
            if normalized_source[cursor] == needle[0]:
                break
            cursor += 1
        if not normalized_source.startswith(needle, cursor):
            # A printed speaker label (`IVO: "A pebble."`) is stripped from
            # the lexical region text; advance past that label prefix only (#3384).
            if cursor < len(raw_offsets):
                raw_pos = raw_offsets[cursor]
                line_start = text.rfind("\n", 0, raw_pos) + 1
                label_match = LABEL_LINE.match(text, line_start)
                if label_match and label_match.start() <= raw_pos < label_match.start(2):
                    label_norm = _normalize(label_match.group(1) + ":")
                    if normalized_source.startswith(label_norm, cursor):
                        after_label = cursor + len(label_norm)
                        while after_label < len(normalized_source) and normalized_source[after_label] in " «»":
                            if normalized_source[after_label] == needle[0]:
                                break
                            after_label += 1
                        if normalized_source.startswith(needle, after_label):
                            cursor = after_label
        if not normalized_source.startswith(needle, cursor):
            # The reader can leave a word out of a region. A range must not
            # join across it, but the rest of the book still counts (#4625).
            if start is not None:
                yield start, raw_offsets[cursor - 1] + 1
                start = None
            if cursor == len(raw_offsets):
                break
            stop = bisect_left(raw_offsets, _paragraph_end(text, raw_offsets[cursor]))
            cursor = normalized_source.find(needle, cursor, stop + len(needle) - 1)
            if cursor == -1:
                return
        if region["type"] == "SPOKEN" or raw_offsets[cursor] in quoted:
            if start is None:
                start = raw_offsets[cursor]
        elif start is not None:
            yield start, raw_offsets[cursor - 1] + 1
            start = None
        cursor += len(needle)
    if start is not None:
        yield start, raw_offsets[cursor - 1] + 1


def _get_continuation_rows(text, marked, candidates, normalized_source, raw_offsets, spans, other_speech):
    """Require one assigned voice and complete row evidence across the pair.

    The marks balance and the model gave every row to one character, so the
    rows keep that voice (#3532). A row that reports speech or names its own
    speaker is evidence of narration, and the whole pair is then refused.
    """
    candidates = list(candidates)
    if not candidates:
        return
    located = sorted((*row["source_span"], i) for i, row in enumerate(marked)
                     if "source_span" in row)
    starts = [start for start, _end in spans]
    speech = _get_lexical_speech_ranges(text, normalized_source, raw_offsets, frozenset(starts))
    words = None
    spoken_start, spoken_end = 0, 0
    for start, end in candidates:
        first = bisect_left(located, (start,))
        stop = bisect_left(located, (end,))
        if stop - first < 2 or (first and located[first - 1][1] > start):
            continue
        # A sentence split can add a row without adding a paragraph.
        body = text[start:end]
        paragraphs = _get_spoken_paragraphs(body)
        # The last of two paragraphs may be a report that lost its marks,
        # unless it is too long to be one (#4625).
        if len(paragraphs) == 2 and _is_short_line(paragraphs[1], _get_wide_columns(body)):
            continue
        # Every row must then read as plain speech.
        doubtful = _has_one_short_middle(paragraphs)
        cursor = start
        # All rows must match this exact label.
        speaker = marked[located[first][2]].get("speaker")
        if not _is_character(speaker):
            continue
        for expected, (left, right, index) in enumerate(located[first:stop], located[first][2]):
            row = marked[index]
            if (index != expected or left < cursor or right > end or _normalize(text[cursor:left])
                    or row.get("speaker") != speaker or row.get("type") == "NARRATOR"
                    or any(a <= left or b >= right for a, b in spans[bisect_left(starts, left):bisect_left(starts, right)])
                    or BLANK_LINE.search(text, left, right)
                    or _is_row_against_voice(text[left:right], speaker, doubtful)):
                break
            cursor = right
        else:
            if _normalize(text[cursor:end]):
                continue
            # A mark, a length or a speech right after it adds doubt that only
            # the book's own words can settle. So does a pair of two paragraphs,
            # but the words of its last one must be clear.
            if (len(paragraphs) == 2 or _has_foreign_mark(body)
                    or (not doubtful and _has_one_short_middle(paragraphs, 2))
                    or not _is_blank_or_tag(text[end + 1:_paragraph_end(text, end)])):
                if words is None:
                    words = _count_voice_words(text, spans, [*other_speech, *candidates])
                if (_reads_as_narration(paragraphs[1:-1], *words) or (
                        len(paragraphs) == 2 and _get_speech_odds(paragraphs[1:], *words) < -_CLEAR_ODDS)):
                    continue
            while spoken_end <= start:
                span = next(speech, None)
                if span is None:
                    return
                spoken_start, spoken_end = span
            if spoken_start > located[first][0] or spoken_end < located[stop - 1][1]:
                continue
            yield from range(located[first][2], located[stop - 1][2] + 1)


def _get_edge_paragraph(text, position, guillemet_opener):
    """-> (start, end, whether the mark opens them) of the words beside a mark with no partner, or None.

    The paragraph holding `position` must hold one such mark: an opener before
    all of its words, or a closer after them.
    """
    start, stop = _paragraph_start(text, position), _paragraph_end(text, position)
    mark = _PAIRED_MARK_RE.search(text, start, stop)
    if not mark or is_inch_mark(text, mark.start(), mark.group()):
        return None
    at, char = mark.start(), mark.group()
    following = _PAIRED_MARK_RE.search(text, at + 1, stop)
    if not text[start:at].strip():
        opens = char == guillemet_opener if char in "«»" else char in QUOTE_OPENERS
        return (at + 1, stop, True) if opens and not following and is_speech_opener_shaped(text, at) else None
    closes = char != guillemet_opener and any(char == closer for _opener, closer in PAIRED)
    tail = text[at + 1:following.start() if following else stop]
    if not closes or not _is_closer_shaped(text, at) or not _is_blank_or_tag(tail):
        return None
    return start, at, False


def _get_edge_rows(text, marked, spans, candidates, other_speech):
    """Find the rows beside a quote mark that lost its partner (#4625).

    One mark is half the evidence of a pair, so the book's own words must agree.
    Where they cannot say, an opener before a line too long to be a report is
    enough: in 60 public-domain books, all 110 of the paragraphs read after one
    were speech. Before a closer, 8 in 54 of the long ones were narration.
    """
    judged = {end for _start, end in candidates}
    guillemet_opener = get_guillemet_direction(text)[0]
    edges, found = {}, {}
    for index, row in enumerate(marked):
        if (row.get("spoken") is not False or row.get("type") == "NARRATOR"
                or not _is_character(row.get("speaker"))):
            continue
        left, right = row["source_span"]
        start = _paragraph_start(text, left)
        if start not in edges:
            edges[start] = _get_edge_paragraph(text, left, guillemet_opener)
        edge = edges[start]
        if (edge and right <= edge[1] and edge[1] not in judged
                and not _is_row_against_voice(text[left:right], row["speaker"])):
            found.setdefault(edge, []).append(index)
    words = None
    for (start, end, opens), indexes in found.items():
        paragraph = text[start:end]
        if words is None:
            words = _count_voice_words(text, spans, [*other_speech, *candidates, *(edge[:2] for edge in found)])
        odds = _get_speech_odds([paragraph], *words)
        if odds > 0 or (odds == 0 and opens and not _is_short_line(paragraph, _get_wide_columns(paragraph))):
            yield from indexes


def _other_speech_spans(text, convention, weak_dash=None, *, by_shape=True):
    """Return other speech, empty openers and optional row-dependent candidates.

    `spans` is what get_other_speech_spans returns. `no_body_opener_spans` are
    the unclosed opener ranges with no paragraph body: not speech, so not
    returned, but mark_entries still tests a line against them so a line that
    straddles such a mark is still "other convention", not narration.
    `weak_dash` is the whole-book `--` decision, as in `spoken_spans`.
    """
    if convention is None:
        return [], [], []
    raw = {} if by_shape else {"by_shape": False}
    pairs = sorted(_paired_spans(text, **raw) if convention == "paired_quotes"
                   else _paired_spans(text, release_mixed=False, **raw))
    merged = _merge_sorted_ranges(pairs)
    starts = [begin for begin, _stop in merged]

    def inside_primary(start, end):
        index = bisect_right(starts, start) - 1
        return index >= 0 and merged[index][1] >= end

    # A delimiter that already opens or closes a primary pair cannot also
    # delimit opposite-direction secondary speech across intervening narration
    # (e.g. `»First.« narration »Second.«`, #2399). A SHORT note consumed by
    # the same ambiguity still surfaces as on main (`»... «odd» ... »`, and
    # German `»Er sagte: «Hallo» und ging.«`), because its body is a note
    # fragment rather than a sentence (#2395 review 1 low 1).
    primary_delimiters = {offset for begin, stop in pairs
                          for offset in (begin - 1, stop)}
    single_guillemet_opener = _chevron_direction(text, "‹", "›")[0]
    spans = []
    for pattern, opener, closer, kind in _OTHER_PAIRED_SPECS:
        if kind == "single_guillemet" and opener != single_guillemet_opener:
            continue
        for match in pattern.finditer(text):
            start, end = match.start(1), match.end(1)
            if kind == "double_guillemet" and (
                    match.start() in primary_delimiters
                    or match.end() - 1 in primary_delimiters
            ) and not _is_note_fragment(text[start:end]):
                continue
            if (BLANK_LINE.search(text, start, end) is None
                    and not inside_primary(start, end)):
                spans.append((start, end))
    if convention != "dash_lines":
        spans += _dash_line_spans(text, convention, weak_dash)
    if convention != "paired_quotes":
        spans += pairs
        return spans, [], []
    candidates = _get_unreopened_spans(text, primary_delimiters, inside_primary)
    no_body = []
    for start, end in _unclosed_opener_spans(text, pairs, inside_primary):
        # An opener with no paragraph body is not speech. Without this an
        # opener at the end of the text, or immediately before a blank line,
        # comes back as the zero-length (start, start) range that
        # validate_spoken_spans refuses. Whitespace-only counts as empty.
        # Characters mark_entries' normalization removes that are not
        # whitespace (U+2060 WORD JOINER, U+00AD SOFT HYPHEN, the QUOTE_MARKS
        # such as ＂) are not covered here, so a body made only of them still
        # yields a span; other zero-width characters (U+200B, U+200D, U+FEFF)
        # are not removed by normalization at all. The scan stops at the
        # first non-whitespace character, so it costs nothing for ordinary
        # speech.
        (spans if _NON_WHITESPACE.search(text, start, end) else no_body).append(
            (start, end))
    return spans, no_body, candidates


def get_other_speech_spans(text, convention, *, by_shape=True):
    """-> (start, end) offsets of speech marked other than by `convention`.

    Only used to stop calling such a line narration; it is never marked spoken
    from this, because which convention carries a book's dialogue is counted
    by detect_convention, not guessed here. Spans do not cross a blank line,
    and an unclosed opener with no paragraph body yields no span.
    ``by_shape=False`` gives the raw bounds, as ``strip_edges=False`` does in
    spoken_spans: the cuts of a saved book must stay reproducible.
    """
    return _other_speech_spans(text, convention, by_shape=by_shape)[0]


def get_interior_dash_ambiguities(text, convention):
    """Return candidate utterance offsets without classifying them as speech."""
    if convention != "dash_lines":
        return []
    return [(match.start(1), match.end(1)) for match in INTERIOR_DASH_TURN.finditer(text)
            if any(character.isalpha() for character in match.group(1))]


def _normalize(value):
    return re.sub(r"\s+", " ", _QUOTE_MARKS_RE.sub(
        "", remove_silent_word_characters(value or ""))).strip()


def _normalize_with_offsets(value):
    """Return normalized text plus each character's offset in the raw text."""
    characters, offsets = [], []
    pending_space = None
    for index, character in enumerate(value or ""):
        if character in QUOTE_MARKS or character in SILENT_WORD_CHARACTERS:
            continue
        if character.isspace():
            if characters and pending_space is None:
                pending_space = index
            continue
        if pending_space is not None and characters:
            characters.append(" ")
            offsets.append(pending_space)
        pending_space = None
        characters.append(character)
        offsets.append(index)
    return "".join(characters), offsets


class SourceSpanError(ValueError):
    def __init__(self, reason_code, *, fragment_number=None, entry_number=None):
        self.reason_code = reason_code
        self.fragment_number = fragment_number
        self.entry_number = entry_number
        super().__init__(f'Source span verification failed: reason={reason_code}; '
                         f'entry={entry_number}; fragment={fragment_number}')


NON_BREAKING_CHANNELS = ("foreign_phrase", "spell_chant", "dream_void", "diary")
_NON_BREAKING_CHANNEL_PRIORITY = {
    "diary": 0,
    "dream_void": 1,
    "spell_chant": 2,
    "foreign_phrase": 3,
}


class NonBreakingSpan(NamedTuple):
    """Raw-source span that entry mapping and Review must keep intact (#4260)."""

    start: int
    end: int
    channel: str


_DIARY_LEAD_RE = lazy_compile(
    r"(?:"
    r"\b(?:the|his|her|their|my|a|an)\s+(?:diary|journal|logbook|daybook|chronicle)\s+"
    r"(?:read|reads|noted|notes|recorded|records|began|begins|continued|continues|said|says|entries?)"
    r"|\b(?:the|his|her|their|my|a|an)\s+(?:diary|journal|logbook|daybook|chronicle)\s+and\s+"
    r"(?:read|reads|reading|began\s+reading)(?:\s+aloud)?"
    r"|\b(?:read|reads|reading|wrote|writes|written|copied|quoted)\s+(?:aloud\s+)?(?:from|in)\s+"
    r"(?:the|his|her|their|my|a|an)\s+(?:diary|journal|logbook|daybook|chronicle)"
    r"|(?:^|\n)[ \t]*(?:diary|journal|logbook|daybook)\s+entry(?:\s+[^\s:]{1,20}){0,4}"
    r")\s*[:,]?\s*$",
    re.I,
)
_DIARY_TAIL_RE = lazy_compile(
    r"^\s*[,—–-]?\s*(?:the|his|her|their|my|a|an)\s+(?:diary|journal|logbook|daybook|chronicle)\s+"
    r"(?:read|reads|noted|notes|recorded|records|said|says)\b",
    re.I,
)
_DIARY_BODY_HEADER_RE = lazy_compile(r"^(?:diary|journal|logbook|daybook)\s+entry\b", re.I)

_SPELL_CHANT_LEAD_RE = lazy_compile(
    r"(?:"
    r"\b(?:chant|chants|chanted|chanting|incant|incants|incanted|incanting|intone|intones|intoned|intoning)\b"
    r"(?:\s+(?:softly|quietly|loudly|aloud|slowly|firmly|urgently|again|once\s+more|"
    r"(?:the|a|an|his|her|their|my)\s+(?:spell|chant|incantation|invocation|curse|ward|ritual|hex|charm)))?"
    r"|\b(?:whispered|murmured|spoke|recited|uttered|breathed|sang|called\s+out|began|cast)\s+"
    r"(?:the|a|an|his|her|their|my)\s+(?:spell|chant|incantation|invocation|curse|ward|ritual|hex|charm)"
    r"|\b(?:spell|chant|incantation|invocation)\s*:"
    r")\s*[:,]?\s*$",
    re.I,
)
_SPELL_CHANT_TAIL_RE = lazy_compile(
    r"^\s*[,—–-]?\s*(?:"
    r"(?:(?:she|he|they|i|we)|(?:the\s+)?[^\W\d_][\w'’-]{1,24})\s+(?:chanted|incanted|intoned)\b"
    r"|(?:chanted|incanted|intoned)\s+(?:(?:she|he|they|i|we)|(?:the\s+)?[^\W\d_][\w'’-]{1,24})\b"
    r")",
    re.I,
)

_DREAM_VOID_LEAD_RE = lazy_compile(
    r"(?:"
    r"\b(?:in|inside|within|across|from|through)\s+(?:the|his|her|their|my|a|an)\s+"
    r"(?:dream[\s-]?space|dreamscape|dream[\s-]?realm|dream[\s-]?void|mindscape)\b[^.!?\n]{0,60}"
    r"|\b(?:in|inside|within|across|from|through)\s+(?:the|his|her|their|my|a|an)\s+"
    r"(?:(?:white|black|dark|empty|silent|endless)\s+)?void\b"
    r"(?:\s*,?\s*(?:a|the|an)\s+(?:voice|whisper|echo|presence|figure)\b[^.!?\n]{0,40}|\s*:)"
    r"|\b(?:the|a|an)\s+(?:dream[\s-]?voice|voice\s+(?:in|from)\s+(?:the\s+)?(?:dream|void))\s+"
    r"(?:said|spoke|whispered|answered|echoed|murmured|asked|called|replied)\b[^.!?\n]{0,30}"
    r"|\b(?:in|within)\s+(?:the|his|her|their|my)\s+dreams?\s*,\s*(?:a|the)\s+voice\s+"
    r"(?:said|spoke|whispered|answered|echoed|murmured|asked|called|replied)\b[^.!?\n]{0,30}"
    r")\s*[:,]?\s*$",
    re.I,
)
_DREAM_VOID_BLOCK_HEADER_RE = lazy_compile(
    r"(?:^|\n)[ \t]*(?:in|inside|within|across|from|through)\s+(?:the|his|her|their|my|a|an)\s+"
    r"(?:dream[\s-]?space|dreamscape|dream[\s-]?realm|dream[\s-]?void|mindscape|"
    r"(?:white|black|dark|empty|silent|endless)\s+void|void)\s*:\s*$",
    re.I,
)

_FOREIGN_LANG_BOUNDARY = (
    r"(?:(?=$|\s*[.,;:!?—–\-)\]" + r'\"”’\'«»「」『』*])'
    r"|\s+(?:and|or|but|then|before|after|while|as|when|until|since|because|though|although|"
    r"without|with|to|from|for|at|by|softly|quietly|loudly|aloud|slowly|firmly|urgently|"
    r"gently|lightly|faintly|hoarsely|dryly|flatly|warmly|coldly|sadly|angrily|again|once|too|instead)\b)"
)
_FOREIGN_IN_LANG_PHRASE = (
    r"\bin\s+(?:Latin|Greek|French|German|Spanish|Italian|Portuguese|Russian|Japanese|Chinese|"
    r"Korean|Arabic|Hebrew|Sanskrit|Elvish|Dwarvish|Draconic|Arcane|"
    r"the\s+(?:old|ancient|foreign|native|elder)\s+(?:tongue|language|script))"
    + _FOREIGN_LANG_BOUNDARY
)
_FOREIGN_PHRASE_NOUN = (
    r"\b(?:foreign|untranslated|ancient|old[\s-]tongue)\s+(?:phrase|words|proverb|motto|saying)\b"
)
_FOREIGN_CUE_PHRASE = rf"(?:{_FOREIGN_IN_LANG_PHRASE}|{_FOREIGN_PHRASE_NOUN})"
_FOREIGN_UTTERANCE_VERB = (
    r"(?:said|spoke|whispered|murmured|muttered|breathed|replied|answered|asked|added|called|"
    r"cried|chanted|read|wrote|sighed|repeated|translated|quoted|noted|inscribed|carved|"
    r"recited|uttered|sang|prayed|cursed|swore|exclaimed|greeted|thanked|recalled|thought)"
)
_FOREIGN_LEAD_RE = lazy_compile(
    rf"(?:\b{_FOREIGN_UTTERANCE_VERB}\b[^.!?\n]{{0,24}}{_FOREIGN_IN_LANG_PHRASE}(?:\s*(?:[:,]|—|–|-+))?"
    rf"|{_FOREIGN_IN_LANG_PHRASE}\s*:"
    rf"|{_FOREIGN_PHRASE_NOUN}(?:\s*[:,])?)\s*$",
    re.I,
)
_FOREIGN_TAIL_RE = lazy_compile(
    r"^\s*(?:[,—–-]\s*)?(?:(?:she|he|they|i|we|"
    r"(?!(?:and|or|but|then|while|as|when|if|for|nor|so|yet)\b)(?:the\s+)?[^\W\d_][\w'’-]{1,24})\s+)?"
    rf"{_FOREIGN_UTTERANCE_VERB}\b"
    r"(?:\s+(?:to\s+(?:him|her|them|me|us)"
    r"|(?:softly|quietly|loudly|aloud|slowly|firmly|urgently|gently|lightly|faintly|hoarsely|dryly|flatly|again|back)"
    r"|(?:the\s+)?(?!(?:about|over|from|into|onto|upon|for|with|at|on|under|through|to|of|in|by)\b)[^\W\d_][\w'’-]{1,20})){0,2}"
    rf"\s+{_FOREIGN_CUE_PHRASE}(?!\s*(?:[,:;]|—|–|-+)\s*[“\"«„「『‘'\*])",
    re.I,
)
_ITALIC_FOREIGN_RE = lazy_compile(r"\*([^*\n]{2,80})\*")
_NON_LATIN_SCRIPT_RE = lazy_compile(
    r"[\u0370-\u03FF\u0400-\u052F\u0590-\u05FF\u0600-\u06FF\u0750-\u077F"
    r"\u0900-\u097F\u0E00-\u0E7F\u1100-\u11FF\u1F00-\u1FFF"
    r"\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]"
)
_PAIRED_CLOSER_MAP = {opener: closer for opener, closer in PAIRED}
_PAIRED_CLOSER_MAP.update({"‘": "’", "'": "'"})
_NON_BREAKING_BLOCK_LIMIT = 8000


def _letter_script(ch):
    code = ord(ch)
    if 0x0041 <= code <= 0x024F or 0x1E00 <= code <= 0x1EFF:
        return "LATIN" if ch.isalpha() else None
    if 0x0370 <= code <= 0x03FF or 0x1F00 <= code <= 0x1FFF:
        return "GREEK" if ch.isalpha() else None
    if 0x0400 <= code <= 0x052F:
        return "CYRILLIC" if ch.isalpha() else None
    if 0x0590 <= code <= 0x05FF:
        return "HEBREW" if ch.isalpha() else None
    if 0x0600 <= code <= 0x06FF or 0x0750 <= code <= 0x077F:
        return "ARABIC" if ch.isalpha() else None
    if 0x0900 <= code <= 0x097F:
        return "DEVANAGARI" if ch.isalpha() else None
    if 0x0E00 <= code <= 0x0E7F:
        return "THAI" if ch.isalpha() else None
    if 0x3040 <= code <= 0x30FF or 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
        return "CJK" if ch.isalpha() else None
    if 0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF:
        return "HANGUL" if ch.isalpha() else None
    return None


def _trim_span_edges(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _get_preceding_cue_window(text, opener_pos):
    para_start = _paragraph_start(text, opener_pos)
    prefix = text[para_start:opener_pos]
    if prefix.strip():
        return prefix[-160:], para_start
    prev_end = para_start
    while prev_end > 0 and text[prev_end - 1] in " \t":
        prev_end -= 1
    if prev_end > 0 and text[prev_end - 1] in "\n\r":
        prev_line_end = prev_end - 1
        if prev_line_end > 0 and text[prev_line_end - 1] == "\r":
            prev_line_end -= 1
        prev_line_start = text.rfind("\n", 0, prev_line_end) + 1
        return text[prev_line_start:prev_line_end][-160:], prev_line_start
    return "", opener_pos


def _find_multiparagraph_quoted_block(text, opener_pos, channel=None):
    opener = text[opener_pos]
    closer = _PAIRED_CLOSER_MAP.get(opener)
    if closer is None:
        return None
    limit = min(len(text), opener_pos + _NON_BREAKING_BLOCK_LIMIT)
    pos = opener_pos + 1
    next_close = text.find(closer, pos, limit)
    if next_close == -1:
        return None
    blank = BLANK_LINE.search(text, pos, next_close)
    if blank is None:
        return None
    if opener != closer:
        saw_reopen = False
        scan = pos
        while True:
            next_open = text.find(opener, scan, next_close)
            if next_open == -1:
                break
            saw_reopen = True
            # Every reopened paragraph mark must begin a paragraph immediately after a blank line.
            para_start = _paragraph_start(text, next_open)
            if text[para_start:next_open].strip():
                return None
            prior_gap = text[max(pos, para_start - 4):para_start]
            if "\n\n" not in prior_gap and "\r\n\r\n" not in prior_gap:
                return None
            scan = next_open + 1
        if saw_reopen:
            # Do not let an unclosed quote swallow a separate closed speech ("Hello," Tom said.).
            after_close = text[next_close + 1:_paragraph_end(text, next_close)].strip()
            if after_close:
                tail_ok = (
                    (channel == "diary" and _DIARY_TAIL_RE.search(after_close))
                    or (channel == "spell_chant" and _SPELL_CHANT_TAIL_RE.search(after_close))
                )
                if not tail_ok:
                    return None
    body_start, body_end = _trim_span_edges(text, opener_pos + 1, next_close)
    if body_start < body_end:
        return body_start, body_end
    return None


def _get_non_breaking_span_records(text, convention=None):
    """Return ordered ``(NonBreakingSpan, quoted_block)`` records for ``text`` (#4260)."""
    if not text:
        return []
    records = []
    seen = set()

    def add(start, end, channel, quoted_block=False):
        start, end = _trim_span_edges(text, start, end)
        if start >= end:
            return
        key = (start, end, channel)
        if key not in seen:
            seen.add(key)
            records.append((NonBreakingSpan(start, end, channel), quoted_block))

    # 1. Inspect single-paragraph paired quote spans for diary, spell_chant, dream_void, and cued foreign_phrase.
    single_pairs = sorted(_paired_spans(text))
    dream_block_tail = None
    for body_start, body_end in single_pairs:
        opener_pos = body_start - 1
        while opener_pos > 0 and text[opener_pos].isspace():
            opener_pos -= 1
        closer_pos = body_end
        while closer_pos < len(text) and text[closer_pos].isspace():
            closer_pos += 1
        lead, _ = _get_preceding_cue_window(text, opener_pos)
        tail = text[closer_pos + 1:min(len(text), closer_pos + 81)]
        tail = tail.split("\n", 1)[0]
        body = text[body_start:body_end]
        reopened_tail_conflict = (
            "\n" in body
            and text[opener_pos] in body
            and bool(tail.strip())
        )

        in_dream_block = False
        if dream_block_tail is not None:
            gap = text[dream_block_tail:opener_pos]
            if "\n" in gap and BLANK_LINE.search(gap) is None and not gap.strip():
                in_dream_block = True
            else:
                dream_block_tail = None

        if _DIARY_LEAD_RE.search(lead) or _DIARY_TAIL_RE.search(tail) or _DIARY_BODY_HEADER_RE.match(body):
            if not (reopened_tail_conflict and not _DIARY_TAIL_RE.search(tail)):
                add(body_start, body_end, "diary", False)
            continue
        if _SPELL_CHANT_LEAD_RE.search(lead) or _SPELL_CHANT_TAIL_RE.search(tail):
            if not (reopened_tail_conflict and not _SPELL_CHANT_TAIL_RE.search(tail)):
                add(body_start, body_end, "spell_chant", False)
            continue
        if in_dream_block or _DREAM_VOID_LEAD_RE.search(lead) or _DREAM_VOID_BLOCK_HEADER_RE.search(lead):
            if not reopened_tail_conflict:
                add(body_start, body_end, "dream_void", False)
                if _DREAM_VOID_BLOCK_HEADER_RE.search(lead) or in_dream_block:
                    dream_block_tail = closer_pos + 1
            continue
        if (len(body) <= 80 and len(body.split()) <= 10 and BLANK_LINE.search(body) is None
                and (_FOREIGN_LEAD_RE.search(lead) or _FOREIGN_TAIL_RE.search(tail))):
            add(body_start, body_end, "foreign_phrase", False)

    # 2. Multi-paragraph quoted diary, spell_chant, or dream_void blocks crossing blank lines.
    single_openers = set()
    for body_start, _ in single_pairs:
        pos = body_start - 1
        while pos > 0 and text[pos].isspace():
            pos -= 1
        single_openers.add(pos)
    for mark in _PAIRED_MARK_RE.finditer(text):
        pos = mark.start()
        if pos in single_openers or text[pos] not in _PAIRED_CLOSER_MAP:
            continue
        lead, _ = _get_preceding_cue_window(text, pos)
        channel = None
        if _DIARY_LEAD_RE.search(lead):
            channel = "diary"
        elif _SPELL_CHANT_LEAD_RE.search(lead):
            channel = "spell_chant"
        elif _DREAM_VOID_LEAD_RE.search(lead) or _DREAM_VOID_BLOCK_HEADER_RE.search(lead):
            channel = "dream_void"
        if channel is None:
            continue
        block = _find_multiparagraph_quoted_block(text, pos, channel=channel)
        if block is not None:
            add(block[0], block[1], channel, True)

    # 3. Explicitly cued italic foreign phrases outside quotes.
    existing_spans = [(item[0].start, item[0].end) for item in records]
    for match in _ITALIC_FOREIGN_RE.finditer(text):
        body = match.group(1).strip()
        if not body or len(body.split()) > 10:
            continue
        if any(es < match.end(1) and match.start(1) < ee for es, ee in existing_spans):
            continue
        lead, _ = _get_preceding_cue_window(text, match.start())
        tail = text[match.end():min(len(text), match.end() + 80)].split("\n", 1)[0]
        if _FOREIGN_LEAD_RE.search(lead) or _FOREIGN_TAIL_RE.search(tail):
            add(match.start(1), match.end(1), "foreign_phrase", False)

    # 4. Inline short secondary-script phrases embedded inside a dominant-script book.
    if _NON_LATIN_SCRIPT_RE.search(text) is not None:
        script_counts = Counter()
        for ch in text:
            script = _letter_script(ch)
            if script is not None:
                script_counts[script] += 1
        total_letters = sum(script_counts.values())
        if total_letters >= 40 and len(script_counts) >= 2:
            dominant_script, dominant_count = script_counts.most_common(1)[0]
            if dominant_count / total_letters >= 0.75:
                existing_spans = [(item[0].start, item[0].end) for item in records]
                line_start = 0
                for raw_line in text.splitlines(keepends=True):
                    line = raw_line.rstrip("\r\n")
                    dom_in_line = sum(1 for ch in line if _letter_script(ch) == dominant_script)
                    if dom_in_line >= 2:
                        idx = 0
                        line_len = len(line)
                        while idx < line_len:
                            sc = _letter_script(line[idx])
                            if sc is None or sc == dominant_script:
                                idx += 1
                                continue
                            run_start = idx
                            run_end = idx
                            letters = 0
                            tokens = 1
                            while idx < line_len:
                                cur = line[idx]
                                cur_sc = _letter_script(cur)
                                if cur_sc == sc:
                                    letters += 1
                                    run_end = idx + 1
                                    idx += 1
                                elif unicodedata.category(cur) in ("Mn", "Mc"):
                                    run_end = idx + 1
                                    idx += 1
                                elif cur in " -'’" and idx + 1 < line_len and _letter_script(line[idx + 1]) == sc:
                                    if cur == " ":
                                        tokens += 1
                                    idx += 1
                                else:
                                    break
                            fragment = line[run_start:run_end]
                            if letters >= 2 and tokens <= 6 and len(fragment) <= 48:
                                with_stop = line[run_start:run_end + 1] if (
                                    run_end < line_len and line[run_end] in ".。!！?？"
                                ) else fragment
                                if is_quote_reporting_tag(fragment) or is_quote_reporting_tag(with_stop):
                                    continue
                                before_text = line[:run_start].rstrip()
                                after_text = line[run_end:].lstrip()
                                starts_sentence = not before_text or before_text[-1] in ".!?。！？"
                                ends_sentence = not after_text or after_text[0] in ".!?。！？"
                                if starts_sentence and ends_sentence:
                                    continue
                                if sc == "LATIN":
                                    before_ch = line[run_start - 1] if run_start > 0 else ""
                                    after_ch = line[run_end] if run_end < line_len else ""
                                    framed = (before_ch in QUOTE_MARKS or before_ch == "*") and (
                                        after_ch in QUOTE_MARKS or after_ch == "*"
                                    )
                                    if tokens < 2 and not framed:
                                        continue
                                abs_start = line_start + run_start
                                abs_end = line_start + run_end
                                if any(es < abs_end and abs_start < ee for es, ee in existing_spans):
                                    continue
                                add(abs_start, abs_end, "foreign_phrase", False)
                    line_start += len(raw_line)

    records.sort(key=lambda item: (item[0].start, -item[0].end, _NON_BREAKING_CHANNEL_PRIORITY[item[0].channel]))
    return records


def get_non_breaking_spans(text, convention=None):
    """Return ordered ``NonBreakingSpan(start, end, channel)`` hints for ``text`` (#4260)."""
    return [record[0] for record in _get_non_breaking_span_records(text, convention)]


def get_source_span_fragments(source_text, original_text, source_span, fragments, *, non_breaking_spans=None):
    """Map an ordered partition within one established raw-source interval."""
    if not isinstance(source_text, str):
        raise SourceSpanError('source_unavailable', fragment_number=1)
    if (not isinstance(source_span, (list, tuple))
            or len(source_span) != 2 or any(type(offset) is not int for offset in source_span)):
        raise SourceSpanError('invalid_span', fragment_number=1)
    start, end = source_span
    if not 0 <= start < end <= len(source_text):
        raise SourceSpanError('span_out_of_bounds', fragment_number=1)
    normalized, offsets = _normalize_with_offsets(source_text[start:end])
    needles = [_normalize(fragment) for fragment in fragments]
    if not normalized or normalized != _normalize(original_text):
        raise SourceSpanError('source_text_mismatch', fragment_number=1)
    cursor = 0
    for number, needle in enumerate(needles, 1):
        if not needle or not normalized.startswith(needle, cursor):
            raise SourceSpanError('fragment_partition_mismatch', fragment_number=number)
        cursor += len(needle)
        if number < len(needles):
            if normalized[cursor:cursor + 1] != ' ':
                raise SourceSpanError('fragment_partition_mismatch', fragment_number=number)
            cursor += 1
    if not needles or cursor != len(normalized):
        raise SourceSpanError('fragment_partition_mismatch', fragment_number=len(needles) or 1)
    spans, cursor, previous_end = [], 0, start
    for number, needle in enumerate(needles, 1):
        left = start + offsets[cursor]
        right = start + offsets[cursor + len(needle) - 1] + 1
        if (not start <= left < right <= end or left < previous_end
                or _normalize(source_text[left:right]) != needle):
            raise SourceSpanError('fragment_offsets_unverified', fragment_number=number)
        spans.append([left, right])
        previous_end = right
        cursor += len(needle) + 1
    if len(spans) > 1:
        protected = (
            [(item[0], item[1]) for item in non_breaking_spans]
            if non_breaking_spans is not None
            else [(item.start, item.end) for item in get_non_breaking_spans(source_text)]
        )
        for nb_start, nb_end in protected:
            if nb_end <= start or nb_start >= end:
                continue
            for number, (left, right) in enumerate(spans, 1):
                if (nb_start < right < nb_end) or (nb_start < left < nb_end):
                    raise SourceSpanError('non_breaking_span_split', fragment_number=number)
    return spans


def get_source_match_positions(source, needles):
    """Index all exact pattern occurrences in one shared source traversal."""
    edges, failures, outputs, terminal = [{}], [0], [0], [None]
    positions = {needle: [] for needle in needles if needle}
    for needle in positions:
        node = 0
        for character in needle:
            child = edges[node].get(character)
            if child is None:
                child = len(edges)
                edges[node][character] = child
                edges.append({})
                failures.append(0)
                outputs.append(0)
                terminal.append(None)
            node = child
        terminal[node] = needle
    queue = deque(edges[0].values())
    while queue:
        node = queue.popleft()
        for character, child in edges[node].items():
            fallback = failures[node]
            while fallback and character not in edges[fallback]:
                fallback = failures[fallback]
            failures[child] = edges[fallback].get(character, 0)
            failed = failures[child]
            outputs[child] = failed if terminal[failed] is not None else outputs[failed]
            queue.append(child)
    node = 0
    for index, character in enumerate(source):
        while node and character not in edges[node]:
            node = failures[node]
        node = edges[node].get(character, 0)
        matched = node if terminal[node] is not None else outputs[node]
        while matched:
            needle = terminal[matched]
            positions[needle].append(index - len(needle) + 1)
            matched = outputs[matched]
    return positions


def _entry_needle(entry):
    return _normalize(str(entry.get("text") or ""))


def mark_entries(entries, source_text, convention=None, speaker_names=None):
    """-> a NEW list of entries carrying `spoken` and `source_span`.

    Entries are matched forward through the source, in order, because the same
    short line ("Oh.") occurs many times and the first match is rarely the
    right one. A line that cannot be located is left unmarked rather than
    guessed: `spoken` absent means "not established", which is a different
    claim from `spoken: false`.
    """
    convention = detect_convention(source_text) if convention is None else convention
    # The weak `--` question is asked once on the whole book and carried down:
    # a chunk cannot see the book, and an em-dash book's convention name is
    # `dash_lines` too (#2447 gate 3 blocker 1).
    weak_dash = (convention == "dash_lines"
                 and _weak_dash_dialogue_established(source_text))
    entries = list(entries)
    if speaker_names is None:
        speaker_names = {str(entry.get('speaker') or '') for entry in entries}
    speaker_names = tuple(speaker_names)
    spans = spoken_spans(source_text, convention, weak_dash, speaker_names=speaker_names)
    ambiguities = get_interior_dash_ambiguities(source_text, convention)
    unverified_tails = (dash_line_unverified_tails(
                            source_text, convention, weak_dash)
                        if convention == "dash_lines" else [])
    other_speech, no_body_openers, candidates = _other_speech_spans(
        source_text, convention, weak_dash)
    # In a book that runs `--` dialogue, a `--` line the shared predicate
    # refuses is dialogue-ambiguous, not narration (#2447 r8 BLOCKER 1), a
    # printed `NAME: …` label line is main's `label_lines` speech
    # (#2447 r8 BLOCKER 2), and the wrapped continuation lines of a `--`
    # speech are part of that speech (#2447 r9 BLOCKER 1). All are routed, so
    # the model's speaker is kept and none becomes a confident NARRATOR.
    refused_weak = (_weak_dash_refused_ranges(source_text)
                    if weak_dash else [])
    label_lines = _label_line_ranges(source_text) if weak_dash else []
    continued_weak = (_weak_dash_continuation_ranges(source_text)
                      if weak_dash else [])
    # A line that straddles an unclosed opener with no paragraph body is still
    # "other convention", not narration: #2380 changed what
    # get_other_speech_spans returns, not what reaches the audio. Those ranges
    # are not returned by get_other_speech_spans, so they are tested here.
    other_speech = other_speech + no_body_openers
    # Printed speaker labels, keyed by where their quote begins. Only for books
    # that use the convention as a rule: three stray matches in a book that
    # does not would attribute three lines from noise.
    labels = (dict(speaker_labels(source_text, speaker_names=speaker_names))
              if uses_speaker_labels(source_text, speaker_names=speaker_names) else {})
    non_breaking = _get_non_breaking_span_records(source_text, convention)
    normalized_source, raw_offsets = _normalize_with_offsets(source_text)
    marked, cursor = [], 0
    used_positions = {}
    match_positions = None
    for entry_index, entry in enumerate(entries):
        row = dict(entry)
        row.pop('source_speaker', None)
        row.pop('source_span', None)
        row.pop('spoken', None)
        row.pop('dialogue_ambiguity', None)
        row.pop('dialogue_channel', None)
        row.pop('non_breaking_span', None)
        needle = _entry_needle(entry)
        if needle:
            if match_positions is None:
                normalized_where = normalized_source.find(needle, cursor)
                if normalized_where == -1:
                    match_positions = get_source_match_positions(
                        normalized_source,
                        (_entry_needle(item) for item in entries[entry_index:]))
            if match_positions is not None:
                occurrences = match_positions.get(needle, [])
                position = bisect_left(occurrences, cursor)
                used = used_positions.get(needle, set())
                normalized_where = next((where for where in occurrences[position:]
                                         if where not in used), -1)
                if normalized_where == -1:
                    normalized_where = next((where for where in occurrences
                                             if where not in used), -1)
            if normalized_where != -1:
                used_positions.setdefault(needle, set()).add(normalized_where)
                cursor = normalized_where + len(needle)
                entry_start = raw_offsets[normalized_where]
                entry_end = raw_offsets[normalized_where + len(needle) - 1] + 1
                overlap = any(span_start < entry_end and entry_start < span_stop
                              for span_start, span_stop in spans)
                nb_match = next(
                    ((nb, quoted_block) for nb, quoted_block in non_breaking
                     if nb.start < entry_end and entry_start < nb.end),
                    None,
                )
                if not overlap and any(span_start < entry_end and entry_start < span_stop
                                       for span_start, span_stop in unverified_tails):
                    # After a period-like tag the speaker is not established:
                    # the source map must not overrule the model that was
                    # asked because of that uncertainty (#2390 review 1).
                    row["dialogue_ambiguity"] = "unverified_dash_tail"
                elif not overlap and any(span_start < entry_end and entry_start < span_stop
                                         for span_start, span_stop in ambiguities):
                    row["dialogue_ambiguity"] = "interior_dash_turn"
                elif not overlap and any(span_start < entry_end and entry_start < span_stop
                                         for span_start, span_stop in other_speech):
                    # Outside the main quotes, inside speech marked another
                    # way: not established narration, so never voiced as it.
                    row["dialogue_ambiguity"] = "other_convention"
                elif not overlap and any(span_start < entry_end and entry_start < span_stop
                                         for span_start, span_stop in refused_weak):
                    # A `--` line this book's own per-line predicate refused:
                    # dialogue-ambiguous, so keep the model's speaker rather
                    # than claiming narration (#2447 r8 BLOCKER 1).
                    row["dialogue_ambiguity"] = "weak_dash_ambiguity"
                elif not overlap and any(span_start < entry_end and entry_start < span_stop
                                         for span_start, span_stop in continued_weak):
                    # A wrapped continuation line of a `--` speech, which is
                    # not itself a dash line: keep the model's speaker rather
                    # than claiming narration (#2447 r9 BLOCKER 1).
                    row["dialogue_ambiguity"] = "weak_dash_ambiguity"
                elif not overlap and any(span_start < entry_end and entry_start < span_stop
                                         for span_start, span_stop in label_lines):
                    # main's `label_lines` speech in the same book: route it
                    # instead of overwriting the model with NARRATOR
                    # (#2447 r8 BLOCKER 2).
                    row["dialogue_ambiguity"] = "other_convention"
                elif not overlap and nb_match is not None and nb_match[1]:
                    # Multi-paragraph quoted non-breaking block (diary, chant,
                    # or dream exchange) crossing a blank line: keep the model's
                    # voice rather than overwriting it as narration (#4260).
                    row["dialogue_ambiguity"] = "other_convention"
                else:
                    row["spoken"] = bool(overlap)
                row["source_span"] = [entry_start, entry_end]
                if nb_match is not None:
                    row["dialogue_channel"] = nb_match[0].channel
                    row["non_breaking_span"] = [nb_match[0].start, nb_match[0].end]
                # THE AUTHOR'S OWN ANSWER, where the book prints one. Checked
                # against the model on set7_part01: they agree on 2,909 of
                # 2,967 lines, and every disagreement is the model misspelling
                # the printed name - "LONG HAILED GIRL" for "Long Haired
                # Girl". So this is not a second opinion, it is the source.
                printed = next((labels[p] for p in (entry_start - 1, entry_start - 2,
                                                    entry_start)
                                if p in labels), None)
                if printed:
                    row["source_speaker"] = printed
        marked.append(row)

    def keep_model_voice(indexes):
        for index in indexes:
            if marked[index].get("spoken") is False:
                del marked[index]["spoken"]
                marked[index]["dialogue_ambiguity"] = "other_convention"

    # Only now do we know which input voices cover an unreopened pair.
    candidates = list(candidates)
    keep_model_voice(_get_continuation_rows(
        source_text, marked, candidates, normalized_source, raw_offsets, spans, other_speech))
    if convention == "paired_quotes":
        keep_model_voice(_get_edge_rows(source_text, marked, spans, candidates, other_speech))
    return marked


def apply_dialogue_map(entries, source_text, speaker_names=None):
    """Return source-mapped entries and reproducible mapping measurements."""
    convention = detect_convention(source_text)
    if not convention:
        return {"entries": list(entries), "convention": None,
                "located": 0, "spoken": 0, "ambiguous": 0, "speaker_changes": [],
                "narration_changes": []}
    mapped = mark_entries(entries, source_text, convention, speaker_names=speaker_names)
    mapped, speaker_changes = apply_source_speakers(mapped)
    # One Step 1 speech can have a row per paragraph. Pass 2 keeps the voice but drops the type.
    # Check the same joined spans as Step 1 before treating the second paragraph as narration.
    if any(row.get("spoken") is False and row.get("speaker") != "NARRATOR" for row in mapped):
        from roxy_quote_regions import get_joined_single_quote_paragraphs

        joined = get_joined_single_quote_paragraphs(source_text)
        if joined:
            located = sorted((*row["source_span"], i) for i, row in enumerate(mapped) if "source_span" in row)
            for opener, parts in joined.items():
                end = parts[-1][1]
                rows = located[bisect_left(located, (opener,)):bisect_left(located, (end,))]
                if len(rows) < 2:
                    continue
                speaker = mapped[rows[0][2]].get("speaker")
                if (not isinstance(speaker, str) or not get_speaker_identity_key(speaker)
                        or not is_speaker_merge_allowed(speaker, speaker)):
                    continue
                cursor = opener + 1
                for expected, (left, right, index) in enumerate(rows, rows[0][2]):
                    row = mapped[index]
                    if (index != expected or row.get("speaker") != speaker or row.get("type", "SPOKEN") != "SPOKEN"
                            or right > end + 1 or _normalize(source_text[cursor:left])):
                        break
                    cursor = right
                else:
                    if not _normalize(source_text[cursor:end]):
                        for _, _, index in rows:
                            mapped[index]["spoken"] = True
                            mapped[index].pop("dialogue_ambiguity", None)
    mapped, narration_changes = apply_source_narration(mapped)
    ambiguous = sum(1 for entry in mapped if entry.get("dialogue_ambiguity"))
    if ambiguous:
        kinds = Counter(entry["dialogue_ambiguity"] for entry in mapped if entry.get("dialogue_ambiguity"))
        logging.getLogger(__name__).warning(
            "Dialogue map: %s entries need review (%s); spoken status is unestablished.",
            ambiguous, ", ".join(f"{count} {kind}" for kind, count in sorted(kinds.items())))
    return {
        "entries": mapped,
        "convention": convention,
        "located": sum(1 for entry in mapped if "source_span" in entry),
        "spoken": sum(1 for entry in mapped if entry.get("spoken")),
        "ambiguous": ambiguous,
        "speaker_changes": speaker_changes,
        "narration_changes": narration_changes,
    }


def get_source_narration(entry):
    """True/False when the source says narration/speech, None when unestablished."""
    spoken = entry.get("spoken")
    return not spoken if type(spoken) is bool else None


def apply_source_narration(entries):
    """-> (entries, changes) with source-confirmed narration voiced by NARRATOR.

    #1534: a model-split chunk can type narration as speech and the naming pass
    then gives it a character. Where the source's quote marks place the line
    outside every quotation, that is the fact and the character is the guess,
    so the speaker becomes NARRATOR and the change is recorded. A printed
    speaker label is the source too, so a line carrying one is left alone, and
    so is a bracketed paragraph the book's owner chose to voice (#2808).
    """
    from bracket_roles import BRACKET_ROLE_FIELD
    updated, changes = [], []
    for entry in entries:
        row = dict(entry)
        current = str(row.get("speaker") or "")
        if (get_source_narration(row) is True and current != "NARRATOR"
                and not row.get("source_speaker") and not row.get(BRACKET_ROLE_FIELD)):
            row["speaker"] = "NARRATOR"
            changes.append({"type": "source_narration", "before": current,
                            "after": "NARRATOR"})
        updated.append(row)
    return updated, changes

# A NAME IMMEDIATELY BEFORE THE QUOTE. Web-novel transcripts often print the
# speaker and then the line:
#
#     Maren “Wait… Tovin, was this gate always open?”
#     Tovin “No? Did you lose the key, Maren?”
#
# set7_part01 is written this way throughout, which is why its dialogue is
# attributed almost perfectly (2 errors in 3,044 lines) while seriesa18 - blank
# lines and no tag at all, five speech verbs in the whole book - sits near 50%.
# The model is not doing worse on one book; the book is handing it the answer.
#
# Where that answer is printed, copying it is free and deterministic, and it
# needs no model call at all.
_SILENT_IN_WORD = "".join(SILENT_WORD_CHARACTERS)
_LABEL_BASE_CHARS = r"\w.\'’" + _SILENT_IN_WORD + "\u200c\u200d" + r"-"
_LABEL_COMB_RE = r"[" + _LABEL_COMBINING_MARKS + r"]*"
_LABEL_TOKEN_RE = (
    r"(?:['’][^\W\d_]" + _LABEL_COMB_RE
    + r"(?:[" + _LABEL_BASE_CHARS + r"]" + _LABEL_COMB_RE + r"){1,20}"
    + r"|[^\W\d_]" + _LABEL_COMB_RE
    + r"(?:[" + _LABEL_BASE_CHARS + r"]" + _LABEL_COMB_RE + r"){0,20})"
)
_LABEL_TAIL_TOKEN_RE = (
    r"['’]?[^\W_]" + _LABEL_COMB_RE
    + r"(?:[" + _LABEL_BASE_CHARS + r"]" + _LABEL_COMB_RE + r"){0,20}"
)
LABEL_BEFORE_QUOTE = lazy_compile(
    # A label may begin with an invisible character (#2316) and include Unicode
    # combining marks (NFD Latin, Indic/Malayalam ZWJ chillu, Persian ZWNJ); fold below.
    r'(?:^|\n)[ \t' + _SILENT_IN_WORD + r']*(' + _LABEL_TOKEN_RE
    + r'(?:[ \t]+' + _LABEL_TAIL_TOKEN_RE + r'){0,5})'
    r'[ \t]+(?=[' + QUOTE_OPENERS + '])')


def speaker_labels(text, minimum_repeats=3, speaker_names=()):
    """-> [(quote_start, name)] for quotes introduced by a printed speaker name.

    A name must recur before it is believed. One capitalised word before a
    quote is a coincidence - "Suddenly “Get down!"" would qualify - but a token
    that introduces three or more quotes across a book is how that book prints
    its speakers. This is the cheapest possible attribution signal and it is
    exact where it applies, so it must not be extended by guessing: a book
    without the convention gets an empty list, not a weak one. A corroborated
    speaker inventory is required; repetition alone cannot establish a name.
    """
    # Repetition establishes formatting, not identity: sentence adverbs can
    # recur before quotes too. Require a corroborated cast name rather than
    # trying to enumerate every word that could be narration.
    from speaker_identity import get_normalized_speaker_label
    known = {
        _fold_speaker_label_key(name)
        for name in speaker_names
        if isinstance(name, str) and get_normalized_speaker_label(name)
    }
    matched = []
    for m in LABEL_BEFORE_QUOTE.finditer(text):
        name = remove_silent_word_characters(" ".join(m.group(1).split()))
        visible = sum(
            1 for ch in unicodedata.normalize("NFC", name)
            if unicodedata.category(ch) not in ("Cf", "Mn", "Mc")
        )
        if visible < 2:
            continue
        folded = _fold_speaker_label_key(name)
        if folded in known:
            matched.append((m.end(), name, folded))
    counts = {}
    for _, _, folded in matched:
        counts[folded] = counts.get(folded, 0) + 1
    return [(pos, name) for pos, name, folded in matched
            if counts[folded] >= minimum_repeats]


def uses_speaker_labels(text, threshold=0.3, speaker_names=()):
    """Does this book print the speaker before the line, as a rule?"""
    # Keep the label threshold based on the same set of detected pairs,
    # including pairs whose bodies contain only whitespace.
    spans = spoken_spans(text, strip_edges=False)
    if not spans:
        return False
    labelled = speaker_labels(text, speaker_names=speaker_names)
    return len(labelled) >= threshold * len(spans)


def apply_source_speakers(entries):
    """-> (entries, changes) with printed speaker labels made authoritative.

    Only where the book printed a name next to the line. Everywhere else the
    entry is untouched: this signal is exact where it exists and silent where
    it does not, and stretching it further would trade its one virtue for
    coverage.
    """
    updated, changes = [], []
    for entry in entries:
        row = dict(entry)
        printed = row.get("source_speaker")
        if printed:
            current = str(row.get("speaker") or "")
            canonical = printed.upper()
            if canonical != current.upper():
                row["speaker"] = canonical
                changes.append({"type": "printed_speaker_label",
                                "before": current, "after": canonical})
        updated.append(row)
    return updated, changes
