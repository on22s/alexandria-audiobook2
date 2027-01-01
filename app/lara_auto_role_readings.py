"""Give a quotation its automatic role from the evidence around it.

Part of the roxy_auto_quote_roles split (#4403).
"""

import re
from lazy_regex import lazy_compile
from linia_align_core import _ABBREVIATIONS
from qwen_align import DOTTED_TITLE_PREFIXES
from dialogue_spans import BLANK_LINE as _BLANK_LINE

from roxy_quote_vocabulary import (
    ASIDE_SPAN_AUTO_QUOTE_ROLES,
    ASSERTION_AUTO_QUOTE_ROLES,
    BOUND_AUTO_QUOTE_ROLES,
    CONTEXT_AUTO_QUOTE_ROLES,
    DEVICE_AUTO_QUOTE_ROLES,
    EVENT_AUTO_QUOTE_ROLES,
    GROUNDED_AUTO_QUOTE_ROLES,
    MAIN_CLAUSE_AUTO_QUOTE_ROLES,
    REFERENCE_AUTO_QUOTE_ROLES,
    SCOPED_AUTO_QUOTE_ROLES,
    TIME_AUTO_QUOTE_ROLES,
    UTTERANCE_AUTO_QUOTE_ROLES,
    _AUTO_ADJACENT_POLICIES,
    _AUTO_ARTICLE,
    _AUTO_BOUND_POLICIES,
    _AUTO_CLAUSE_SHAPED_BODY,
    _AUTO_FINITE_PREDICATE,
    _AUTO_HOST_POLICIES,
    _AUTO_MODIFIER,
    _AUTO_NP_WORD,
    _AUTO_ORDERED_POLICIES,
    _AUTO_ORIGIN_PREDICATE,
    _AUTO_PLACEMENT_PREP,
    _AUTO_QUALIFIER_POLICIES,
    _AUTO_READER_EVENT_POLICIES,
    _AUTO_REPORTED_LEAD,
    _AUTO_REPORT_DET,
    _AUTO_SCOPED_POLICIES,
    _AUTO_SPEECH_TAIL,
    _AUTO_WRITTEN_MEDIA_WORDS,
    _AUTO_WRITTEN_VETO,
    _HISTORY_PAST_VERB,
    _LEXICAL_LABEL_CONTEXT,
    _NUMBER_WORDS,
    _PRINTED_LABEL,
    _QUOTED_CLAUSE_END,
    _SENTENCE_END,
    _SINGLE_LINE_BREAK,
)
from roxy_quote_marks import _contains_paired_quote
from roxy_speaker_phrases import _is_valid_proper_name_words, _matches_noun_set
from lara_written_quote_roles import (
    CLAUSE_AUTO_QUOTE_ROLES,
    GOVERNING_AUTO_QUOTE_ROLES,
    READING_AUTO_QUOTE_ROLES,
    _AUTO_ARTICLE_CLAUSE_SUFFIX,
    _AUTO_AUDIBLE_PREDICATE,
    _AUTO_BOUND_AUDIBLE_PREDICATE,
    _AUTO_CLAUSE_POLICIES,
    _AUTO_LABEL_RELATION,
    _AUTO_NOUN_HEAD,
    _AUTO_READING_POLICIES,
    _AUTO_REFERENCE_LEAD,
    _AUTO_TERM_PREDICATE,
    _AUTO_TERM_SUBJECT,
    _AUTO_WRITTEN_SUFFIX,
    _DIALOGUE_QUOTE_PREFIX,
    _LEXICAL_RELATION_CONTEXT,
    _LEXICAL_USAGE_CONTEXT,
    _get_auto_origin_role,
    _get_quote_role,
    _has_auto_speech_structure,
    _is_auto_reporting_subject,
    _is_auto_written_quote,
    _is_quote_addressed_to_her,
)
from lara_auto_utterances import (
    _AUTO_DUAL_USE_NOUNS,
    _AUTO_EXTRA_ABBREVS,
    _AUTO_HONORIFICS,
    _AUTO_LABEL_RELATIVE,
    _AUTO_MODIFIED_NOUN,
    _AUTO_PLAIN_NAME_ADJS,
    _AUTO_SPEECH_LEAD,
    _AUTO_UTTERANCE_HEAD,
    _AUTO_VOCAL_NOUNS,
    _is_auto_plain_speaker_subject,
    _is_auto_utterance_noun,
    _singular_auto_noun,
    _split_auto_sentences,
)
from lara_auto_reading_grammar import (
    _AUTO_BOUND_SILENT_MANNER,
    _AUTO_CARRIED_LANDMARK,
    _AUTO_CONJUNCTION,
    _AUTO_COUNTED_REFERENCE,
    _AUTO_DISTINCT_READER,
    _AUTO_LANDMARK_PARTICIPLE,
    _AUTO_NOUN_PREDICATE,
    _AUTO_OBJECT_END,
    _AUTO_POSSESSIVE_OBJECT,
    _AUTO_READING_GRAMMARS,
    _AUTO_REPORTING_CLAUSES,
    _AUTO_SOUND_ADJUNCT,
)
from lara_auto_readers import (
    _AUTO_AUDIBLE_CONTENT,
    _AUTO_BOUND_ALL_READER_WORDS,
    _AUTO_BOUND_NEG_SILENCE_CONFIRM,
    _AUTO_BOUND_SILENCE_CONFIRM,
    _AUTO_BOUND_VOICE_CONFIRM,
    _AUTO_OWNER_NEG_SILENCE,
    _AUTO_OWNER_SILENCE,
    _AUTO_OWNER_VOICE,
    _AUTO_READER_PRONOUNS,
    _AUTO_REFERENCE_OBJECT,
    _AUTO_SEPARATE_TIME,
    _AUTO_SILENCE_CONFIRMATION,
    _AUTO_VOICE_CONFIRMATION,
    _AUTO_VOICE_SUBJECT,
    _auto_bound_stem,
    _find_competing_groups,
    _get_auto_reader,
    _get_auto_reader_rivals,
    _get_unique_reading_head,
    _is_auto_bound_reader_group,
    _is_auto_display_subject,
    _is_auto_human_or_name_token,
    _is_auto_reader_group,
    _is_auto_reading_reference,
    _is_bound_confirmation_remainder,
    _matches_auto_reader,
)
from lara_auto_asides import _has_competing_auto_utterance_v1, _is_auto_sentence_dot
from lara_auto_emissions import _has_competing_auto_utterance

# "The last", "another", or "a big red" before a quote. A quote after an article alone has its own rules.
_AUTO_DESCRIBED_QUOTE = lazy_compile(
    rf"(?<![\w’'-])(?i:{_AUTO_REPORT_DET}|its|one|another)"
    rf"(?P<words>(?:\s+{_AUTO_NP_WORD}){{0,3}})\s+$")
_AUTO_WRITTEN_MEDIUM = lazy_compile(_AUTO_WRITTEN_MEDIA_WORDS, re.I)
# A period after "old Mt" or "old Co" ends no tag. "Al", "Ed", "Max" and "Min" are names there.
_AUTO_MODIFIED_NAME_ABBREVS = _AUTO_EXTRA_ABBREVS | (_ABBREVIATIONS - {"al", "ed", "max", "min"})


def _is_auto_described_writing(prefix, body, suffix):
    """True for an exclamation or an order that can be written words, as in "a rusty 'Keep out!' sign" (#4289).

    A cry, a warning, or an order needs a written word in its sentence as well: "he read the poster but ignored the
    last 'To arms!' cry". "Then came the usual 'Not again!' chant" has none.
    """
    described = _AUTO_DESCRIBED_QUOTE.search(prefix)
    noun = _AUTO_UTTERANCE_HEAD.match(_SINGLE_LINE_BREAK.sub(" ", suffix, count=1))
    if not (described and noun and _AUTO_CLAUSE_SHAPED_BODY.search(body)):
        return False
    words = described["words"].split()
    if (len(words) > 1 and len(words[-1]) > 3 and re.fullmatch(_HISTORY_PAST_VERB, words[-1])
            and not _AUTO_WRITTEN_VETO.search(words[-1])):
        return False  # "The crowd chanted 'Out!' slogans" has a verb before the quote. "A big red 'Stop!' sign" has none.
    if _AUTO_WRITTEN_MEDIUM.fullmatch(noun["head"]):
        return True
    # "Hand-lettered" and "spray-painted" hold a written word too.
    sentence = f"{_split_auto_sentences(prefix)[-1]} {_split_auto_sentences(suffix)[0]}".replace("-", " ")
    return (_singular_auto_noun(noun["head"]) in _AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS
            and bool(_AUTO_WRITTEN_VETO.search(sentence))
            and not _is_auto_utterance_noun(prefix, body, suffix, article_start=described.start()))


def _is_modified_plain_speaker_tail(match, suffix):
    """True for an inverted reporting tag with a plain modifier before a named speaker (#4469)."""
    if not match["inverted"]:
        return False
    words = match["inverted"].split()
    # The grammar takes "Em’ly" or "Polly" for an adverb. A capital makes it part of the name.
    for word in match["adverbs"].split():
        if not word[0].isupper():
            break
        words.append(word)
    if len(words) < 2 or words[0] not in _AUTO_PLAIN_NAME_ADJS:
        return False
    # A period in "poor Dr. J. Smith was late" cannot end a reporting tag.
    end = match.end()
    if suffix.startswith(".", end) and (
            not _is_auto_sentence_dot(suffix, end) or words[-1].casefold() in _AUTO_MODIFIED_NAME_ABBREVS
            or len(words[-1]) == 1 and suffix[end + 1:].strip()):
        return False
    # The grammar has already checked the dotted initials before the surname.
    rest = [word for word in words[1:] if not (len(word) == 2 and word.endswith("."))]
    title = rest[0].casefold().rstrip(".")
    # "Poor Mother" names somebody. A bare "poor Mr" does not.
    if title in _AUTO_HONORIFICS and (len(rest) >= 2 or title in _AUTO_EXTRA_ABBREVS):
        # "Mr. Brown" is a name even though "Brown" alone could be a color.
        return len(rest) >= 2 and (_is_auto_plain_speaker_subject(" ".join(rest))
                                   or rest[0].endswith(".") and _is_valid_proper_name_words(rest))
    return all(len(word) > 1 for word in rest) and _is_auto_plain_speaker_subject(" ".join(words))


def _get_grounded_auto_quote_role(prefix, body, suffix, has_next, policy, *, suffix_truncated=False,
                                  earlier_reading=False, before_asked_her=False, quoted_lead=None):
    """Return a role only for a governing tag, a display, or a lexical use.

    `before_asked_her` gives the role from before #4305 and #4289, for saved rows. So does `earlier_reading`.
    """
    opens_terms = policy is True and not (earlier_reading or before_asked_her)
    # A quotative particle supplies the speech tag even without punctuation.
    if policy is True:
        tail = suffix.lstrip()
        # Keep example leads within the same sentence as the time or condition.
        if tail.startswith(("と言う時", "と言うとき", "と言う場合", "と言ったら")):
            if re.search(r"(?:たとえば|例えば|仮に)[^。！？.!?\r\n]*$", prefix):
                return "AMBIGUOUS"
        # Preserve sentence punctuation and explicit voice reports even
        # where the particle could introduce a name or comparison.
        # In the older spellings, と云うと and と言うのです report
        # what someone said rather than introducing a name.
        elif (tail.startswith(("という", "といった", "として", "とする", "とせ", "とでも",
                               "と呼ばれ", "とよばれ", "と名付け", "と名づけ", "となづけ",
                               "と称し", "と称す", "と称さ", "と名乗", "と言った名前"))
              or re.match(r"と(?:言う|云う|いふ|云ふ)(?!と|の(?:だ|です))[\w、]", tail)
              # っていう names like という; っていうんだ and っていうのです report speech.
              or re.match(r"っていう(?!ん|と|の(?:だ|です))[\w、]", tail)
              # After って, look for a noun followed by a particle or
              # copula. A verb such as 言った or 叫んだ still reports speech.
              or re.match(r"って(?:いう)?(?:[おご]?[一-鿿々ァ-ヶー]+(?=[をはがにへでのもとだ。、]|$)|"
                          r"[ぁ-ん]+(?<![ただ])[をはが])", tail)
              or re.match(r"라고\s*(?:불(?:리|렸)|하는\s+[가-힣])", tail)):
            if (body.rstrip()[-1:] not in _SENTENCE_END
                    and not re.match(r"(?:と(?:いう|言う|云う|いふ|云ふ)|って(?:いう)?)声(?:です|だ|が|を|は|に|で|[。、]|$)", tail)):
                return "AMBIGUOUS"
        if tail.startswith(("と", "って", "라고")) or re.match(r"[^\S\r\n\u2028\u2029]*고(?=\s|$)", suffix):
            return "SPOKEN"
    attached = policy != GROUNDED_AUTO_QUOTE_ROLES
    clause_policy = policy in _AUTO_CLAUSE_POLICIES
    starts_sentence = policy in _AUTO_ADJACENT_POLICIES and body.rstrip()[-1:] in _SENTENCE_END and suffix.lstrip()[:1].isupper()
    if starts_sentence:
        lead = _AUTO_REPORTING_CLAUSES[policy][0].search(prefix)
        if lead and _is_auto_reporting_subject(lead, attached=True):
            return "SPOKEN"
    if (_PRINTED_LABEL.search(prefix.rstrip().removesuffix(",")) or _AUTO_WRITTEN_SUFFIX.match(suffix)
            or (not clause_policy and _is_auto_written_quote(prefix, suffix, has_next, policy))
            or _AUTO_LABEL_RELATION.search(prefix)
            or (_LEXICAL_LABEL_CONTEXT.search(prefix) and _AUTO_TERM_PREDICATE.match(suffix))):
        return "NARRATOR"
    reading = (_get_auto_reading_role(prefix, suffix, has_next, policy, body=body, starts_sentence=starts_sentence,
                                      suffix_truncated=suffix_truncated)
               if clause_policy else None)
    if (policy in _AUTO_READING_POLICIES and reading == "AMBIGUOUS" and _contains_paired_quote(body)
            and _get_auto_reading_role(prefix, suffix, has_next, CLAUSE_AUTO_QUOTE_ROLES) is None):
        # A newly recognized reader alone cannot collapse a nested quotation
        # that previously used the book's convention.
        reading = None
    if reading in {"SPOKEN", "NARRATOR"}:
        return reading
    # The tail of this clause may introduce the following quote instead. A
    # sentence-ending tag belongs to the preceding quote, a comma lead to the next.
    lead_re, tail_re = _AUTO_REPORTING_CLAUSES[policy]
    following_lead = has_next and lead_re.fullmatch(suffix.strip())
    lead = lead_re.search(prefix)
    tail = None if following_lead else tail_re.match(suffix)
    if attached:
        # A finite predicate immediately after the closing mark can belong
        # to the quoted subject of an indirect statement, e.g. said "X" would fit.
        if ((_AUTO_TERM_SUBJECT.search(prefix) or (lead and not prefix.rstrip().endswith((",", ":"))))
                and suffix.lstrip()[:1].islower()
                and (_AUTO_FINITE_PREDICATE.match(suffix) or _AUTO_TERM_PREDICATE.match(suffix))):
            return "NARRATOR"
        if clause_policy and _AUTO_ARTICLE.search(prefix):
            sound = _AUTO_SOUND_HEAD.match(suffix)
            if sound:
                role = _get_auto_sound_role(suffix[sound.end():], policy)
                if role:
                    return role
        audible_re = _AUTO_BOUND_AUDIBLE_PREDICATE if policy in _AUTO_BOUND_POLICIES else _AUTO_AUDIBLE_PREDICATE
        audible = audible_re.match(suffix)
        if audible:
            # In "the ‘Retreat!’ echoes faded", the next finite predicate
            # belongs to the sound noun. In "echoes in the hall" it does not.
            if (policy == GOVERNING_AUTO_QUOTE_ROLES and _AUTO_ARTICLE.search(prefix) and audible[0].strip().isalpha()
                    and not audible[0].casefold().endswith("ed")):
                rest = suffix[audible.end():]
                if _AUTO_NOUN_PREDICATE.match(rest):
                    return "NARRATOR"
                # An -ed word before a possible object ("echoes recorded
                # music") can also modify it. Neither attachment is certain.
                if _AUTO_FINITE_PREDICATE.match(rest):
                    return None
            return "SPOKEN"
        origin = _AUTO_ORIGIN_PREDICATE.match(suffix)
        if origin:
            return _get_auto_origin_role(origin, policy)
    if (lead and _is_auto_reporting_subject(lead, attached=attached)
            or tail and _is_auto_reporting_subject(tail, attached=attached)):
        return "SPOKEN"
    # In "said poor Mina" or "said poor Mr. Tupman" the inverted subject includes a description (#4469).
    if opens_terms and tail and _is_modified_plain_speaker_tail(tail, suffix):
        return "SPOKEN"
    if reading == "AMBIGUOUS":
        return reading
    quote_role = _get_quote_role(prefix, body, suffix, allow_ambiguous=True)
    if quote_role and opens_terms and _is_quote_addressed_to_her(prefix, body, suffix):
        return "AMBIGUOUS"
    if quote_role == "AMBIGUOUS":
        if (attached and _LEXICAL_USAGE_CONTEXT.search(prefix) and _AUTO_NOUN_HEAD.match(suffix)
                and not _AUTO_FINITE_PREDICATE.match(suffix)
                and (_AUTO_MODIFIED_NOUN[policy].match(suffix) or _AUTO_POSSESSIVE_OBJECT.match(suffix))):
            return "NARRATOR"
        return "AMBIGUOUS"
    if quote_role:
        return "NARRATOR"
    following_speech_lead = bool(following_lead) and not _LEXICAL_RELATION_CONTEXT.search(suffix)
    article = _AUTO_ARTICLE.search(prefix)
    if (article and _AUTO_NOUN_HEAD.match(suffix)
            and not following_speech_lead
            and not (_AUTO_ARTICLE_CLAUSE_SUFFIX.match(suffix) and _has_auto_speech_structure(body))):
        if policy is True and not earlier_reading:
            if _is_auto_utterance_noun(
                    prefix, body, suffix, article_start=article.start(), quoted_lead=quoted_lead,
                    suffix_truncated=suffix_truncated,
            ):
                return None
            # The relative describes the object even when its verb falls outside
            # the nominal grammar. Retain the old reading for saved rows.
            if _AUTO_LABEL_RELATIVE.match(suffix):
                return "NARRATOR"
        if not attached or _AUTO_MODIFIED_NOUN[policy].match(suffix):
            return "NARRATOR"
        # In "she pressed the 'Urgent!' lever", the article already belongs
        # to an object and the noun after the quoted modifier ends its phrase.
        if (prefix[:article.start()].rstrip()[-1:].isalpha()
                and _AUTO_OBJECT_END.match(suffix) and not _AUTO_FINITE_PREDICATE.match(suffix)):
            return "NARRATOR"
    if opens_terms and _is_auto_described_writing(prefix, body, suffix):
        return "AMBIGUOUS"
    return None


def _get_legacy_auto_quote_role(prefix, body, suffix, single, has_next):
    return _get_legacy_auto_quote_choice(prefix, body, suffix, single, has_next)[0]


def _get_legacy_auto_quote_choice(prefix, body, suffix, single, has_next):
    """-> (role, is_default) from the rules every build before #2690 used.

    `is_default` is True when no rule fired, so `role` is only the quote mark's
    convention: SPOKEN for a double quote, NARRATOR for a single one (#2759).
    """
    role = "NARRATOR" if single else "SPOKEN"
    is_default = False
    marked = _PRINTED_LABEL.search(prefix.rstrip().removesuffix(","))
    # A tag introducing the next quotation does not also settle this one.
    following_tag = _AUTO_SPEECH_TAIL.match(suffix)
    introduces_next = has_next and _AUTO_REPORTED_LEAD.fullmatch(suffix.strip())
    tagged = _AUTO_SPEECH_LEAD.search(prefix) or (following_tag and not introduces_next)
    if marked:
        role = "NARRATOR"
    elif tagged or _AUTO_REPORTED_LEAD.search(prefix) or _DIALOGUE_QUOTE_PREFIX.search(prefix):
        role = "SPOKEN"
    elif (_AUTO_LABEL_RELATION.search(prefix) or _AUTO_WRITTEN_SUFFIX.match(suffix)
          or _get_quote_role(prefix, body, suffix, allow_ambiguous=True) == "LEXICAL_QUOTE"
          or (_AUTO_ARTICLE.search(prefix) and re.match(r"[ \t]+[a-z]", suffix)
              and not _QUOTED_CLAUSE_END.search(body))):
        role = "NARRATOR"
    elif ((_AUTO_ARTICLE.search(prefix) or _AUTO_REFERENCE_LEAD.search(prefix))
          and not _QUOTED_CLAUSE_END.search(body)):
        role = None
    elif single and (_QUOTED_CLAUSE_END.search(body)
                     or (not prefix.strip() or prefix.rstrip()[-1] in _SENTENCE_END)
                     and (not suffix.strip() or suffix.lstrip()[0].isupper())):
        role = None  # model chooses for this complete quotation only
    else:
        is_default = True
    return role, is_default


_AUTO_SENTENCE_START = lazy_compile(r"(?<=[.!?…])[\"”’»)\]]*\s+(?=\S)|\n\s*(?=\S)")


def _get_auto_event_prefix(context, limit, reach, *, whole_sentences=True, adjacent_clause=True):
    """Clip the context to whole sentences near its last ``limit`` characters.

    A clipped sentence loses its subject or a fronted time ("Yesterday the
    radio spoke"), which would make a past event look current. Keep that
    sentence whole when it starts within ``reach`` more characters; otherwise
    start at the next sentence so a partial event is never evidence.
    """
    cut = len(context) - limit
    if cut <= 0:
        return context
    floor = max(0, cut - reach)
    starts = [0] if floor == 0 else []
    seek = floor
    if whole_sentences:
        while seek and context[seek - 1].isspace():
            seek -= 1
        while seek and context[seek - 1] in '"”’»)]':
            seek -= 1
    # Stop at the last word: no sentence starts in the spaces after it (#3926).
    for match in _AUTO_SENTENCE_START.finditer(context, seek, len(context.rstrip())):
        if match.end() < floor:
            continue
        word = re.search(r"([^\W\d_]+)\W*$", context[max(0, match.start() - 32):match.start()])
        if word and (word[1].casefold() in DOTTED_TITLE_PREFIXES or len(word[1]) == 1):
            continue  # "Mr. Vale", "J. Vale": not a sentence boundary
        if match.end() > cut:
            if not starts:
                return context[match.end():]
            break
        starts.append(match.end())
    if starts:
        return context[starts[-1]:]
    if whole_sentences and adjacent_clause:
        tail = context[cut:]
        if ";" not in tail:
            reading = _AUTO_READING_GRAMMARS[True].lead.search(tail)
            if reading and tail[reading.start()] in ",:":
                return tail[reading.start("subjects"):]
    if whole_sentences:
        # A semicolon can still introduce a complete reading clause.
        return context[cut:].partition(";")[2].lstrip()
    return context[cut:]


def _get_auto_reader_confirmation(subjects, prior, confirmation, *, adjacent, grounded, body):
    sentence = re.split(r"[.!?;]", confirmation, maxsplit=1)[0].strip()
    if not sentence:
        return None
    if grounded:
        # Quantity can flank a modifier without changing the referenced words.
        sentence = _AUTO_COUNTED_REFERENCE.sub(r"\g<lead>", sentence)
    if grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES) and re.search(r"\bdistinct\b", sentence, re.I):
        head = _get_unique_reading_head(prior, body)
        if head:
            sentence = re.sub(rf"\b(this|that|these|those)\s+distinct\s+(?={head}\b)",
                              r"\1 ", sentence, flags=re.I)
    content = _AUTO_AUDIBLE_CONTENT.match(sentence)
    if (content and (not adjacent or _is_auto_reading_reference(content[0], grounded))
            and _is_bound_confirmation_remainder(sentence[content.end():].strip(), (),
                                                 binds_owner=lambda _: False, same_reading=True, adjacent=adjacent, grounded=grounded)):
        if grounded == UTTERANCE_AUTO_QUOTE_ROLES and _has_competing_auto_utterance_v1(prior, sentence):
            return None
        if grounded == DEVICE_AUTO_QUOTE_ROLES and _has_competing_auto_utterance(prior, sentence, bind_events=False):
            return None
        if grounded == EVENT_AUTO_QUOTE_ROLES and _has_competing_auto_utterance(prior, sentence):
            return None
        if grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES) and _has_competing_auto_utterance(
                prior, sentence, bind_states=True, local_dates=grounded != TIME_AUTO_QUOTE_ROLES,
                main_clause=grounded == MAIN_CLAUSE_AUTO_QUOTE_ROLES, aside_spans=grounded in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES),
                ordered=grounded in _AUTO_ORDERED_POLICIES, joined=grounded in _AUTO_HOST_POLICIES,
                scoped=grounded in _AUTO_SCOPED_POLICIES,
                qualifier_policy=grounded if grounded in _AUTO_QUALIFIER_POLICIES else False):
            return None
        return "SPOKEN"
    for pattern, role in ((_AUTO_OWNER_VOICE, "SPOKEN"), (_AUTO_OWNER_SILENCE, "NARRATOR"),
                          (_AUTO_OWNER_NEG_SILENCE, "NARRATOR")):
        match = pattern.match(sentence)
        if match:
            break
    else:
        return None

    readers = set()
    distinct_readers = set()
    numbers = set()
    reader_pronouns = set()
    # The prior paragraph only. A blank line is dialogue_spans.BLANK_LINE, so
    # one holding spaces or tabs ends a paragraph here too (#2773).
    context = [_BLANK_LINE.split(prior)[-1]]
    plural = len(subjects) > 1
    for subject in subjects:
        noun = subject["reader"] or subject["noun"]
        qualifier = subject["qualifier"] or ""
        head = noun.split()[-1]
        group = _is_auto_bound_reader_group(head.casefold())
        if not (group or head.casefold() in _AUTO_READER_PRONOUNS
                or _is_auto_human_or_name_token(head)):
            return None
        if head.casefold() in _AUTO_READER_PRONOUNS:
            reader_pronouns.add(_AUTO_READER_PRONOUNS[head.casefold()])
        plural |= group
        if grounded and not subject["reader"]:
            descriptor = subject[0][:subject.start("noun") - subject.start()].lower().split()
            if descriptor and descriptor[-1] in {"second", "other", "different"}:
                noun = descriptor[-1] + " " + noun
        actor = _get_auto_reader(noun, qualifier)
        readers.add(actor)
        distinct = adjacent and re.match(rf"{_AUTO_DISTINCT_READER}\b", subject[0], re.I)
        if distinct:
            distinct_readers.add(actor)
        context.append(qualifier)
        numbers.update(noun.casefold().split())
        comp = (subject["complement"] or "").casefold().removeprefix("of ").removeprefix("the ")
        if comp:
            if group and _matches_noun_set(comp.split()[-1], _AUTO_BOUND_ALL_READER_WORDS):
                readers.add(_get_auto_reader(comp, qualifier))
                readers.add(_get_auto_reader(noun + " of " + comp, qualifier))
                if distinct:
                    distinct_readers.add(_get_auto_reader(comp, qualifier))
                numbers.update(comp.split())
            else:
                context.append(comp)

    if adjacent and not _is_auto_reading_reference(match["action"], grounded):
        return None
    same_reading = bool(_AUTO_REFERENCE_OBJECT.search(match["action"]))
    rivals = _get_auto_reader_rivals(". ".join(context), readers, plural,
                                     voices_carry_reading=role == "SPOKEN" and same_reading,
                                     distinct_readers=distinct_readers if adjacent else None)

    def binds_owner(owner):
        owner = owner.casefold().removeprefix("the ")
        if owner in _AUTO_READER_PRONOUNS and reader_pronouns and len(subjects) == 1:
            return not rivals and _AUTO_READER_PRONOUNS[owner] in reader_pronouns
        if owner in {"i", "my", "we", "our", "you", "your"}:
            return False
        if owner in {"they", "them", "their", "reader", "readers", "member", "members"}:
            return plural and not rivals
        if owner in {"he", "she", "his", "her"}:
            return not plural and not rivals
        if owner in _NUMBER_WORDS:
            return plural and owner in numbers and not rivals
        ref = _get_auto_reader(owner)
        return (any(_matches_auto_reader(ref, actor) for actor in readers)
                and not any(_matches_auto_reader(ref, actor) for actor in rivals))

    owner = next(value for key, value in match.groupdict().items() if key != "action" and value)
    if (len(subjects) > 1 and role == "NARRATOR" and owner.casefold() not in
            {"they", "them", "we", "member", "members", "reader", "readers"}):
        return None
    if not binds_owner(owner):
        return None
    if _is_bound_confirmation_remainder(sentence[match.end():].strip(), (), binds_owner=binds_owner,
                                        same_reading=same_reading, adjacent=adjacent, grounded=grounded):
        return role
    return None


def _get_auto_bound_confirmation(subjects, prior, confirmation, *, suffix_truncated=False):
    heads = [(subject.groupdict().get("reader") or subject["noun"]).casefold().split()[-1] for subject in subjects]
    if len(heads) == 1 and not _is_auto_bound_reader_group(heads[0]):
        return None
    if not confirmation or not confirmation.strip():
        return None
    if suffix_truncated and not re.search(r"[.!?;]", confirmation):
        return None
    subject_stems = set()
    subject_numbers = set()
    for subject in subjects:
        noun_words = subject["noun"].casefold().split()
        subject_stems.add(_auto_bound_stem(noun_words[-1]))
        subject_numbers.update(w for w in noun_words if w in _NUMBER_WORDS)
        comp = (subject["complement"] or "").casefold().split()
        if comp:
            subject_numbers.update(w for w in comp if w in _NUMBER_WORDS)
            if _matches_noun_set(comp[-1], _AUTO_BOUND_ALL_READER_WORDS):
                subject_stems.add(_auto_bound_stem(comp[-1]))
    prior_paragraph = _BLANK_LINE.split(prior or "")[-1]
    has_rival, same_stem_rivals = _find_competing_groups(prior_paragraph, subject_stems)
    for subject in subjects:
        q_rival, q_same = _find_competing_groups(subject["qualifier"] or "", subject_stems)
        has_rival |= q_rival
        same_stem_rivals |= q_same

    sentence = re.split(r"[.!?;]", confirmation, maxsplit=1)[0].strip()
    if not sentence:
        return None

    def owner_binds(*, pron=None, number=None, noun=None):
        if pron:
            return not has_rival
        if number:
            return (number.casefold() in subject_numbers) and not has_rival
        if noun:
            stem = _auto_bound_stem(noun)
            if stem in subject_stems and stem not in same_stem_rivals:
                return True
            if noun.casefold() in {"member", "members", "reader", "readers"}:
                return not has_rival
        return False

    for pattern, role in ((_AUTO_BOUND_SILENCE_CONFIRM, "NARRATOR"),
                          (_AUTO_BOUND_NEG_SILENCE_CONFIRM, "NARRATOR"),
                          (_AUTO_BOUND_VOICE_CONFIRM, "SPOKEN")):
        matched = pattern.match(sentence)
        if not matched:
            continue
        groups = matched.groupdict()
        noun = (groups.get("owner_noun") or groups.get("owner_of") or groups.get("owner_part")
                or groups.get("owner_each") or groups.get("owner_group") or groups.get("owner_no"))
        if not owner_binds(pron=groups.get("pron"), number=groups.get("num"), noun=noun):
            return None
        remainder = sentence[matched.end():].strip()
        if _is_bound_confirmation_remainder(remainder, subject_stems):
            return role
        return None
    return None


def _get_auto_collective_confirmation(subjects, confirmation):
    heads = [(subject.groupdict().get("reader") or subject["noun"]).casefold().split()[-1] for subject in subjects]
    if len(heads) == 1 and not _is_auto_reader_group(heads[0]):
        return None
    # An intervening group in a location can also own "their voices".
    for subject in subjects:
        location = (subject["qualifier"] or "").strip(" ,").casefold().split()
        if any(_is_auto_reader_group(word) for word in location):
            return None
    # A later action can resolve neither the reading nor its contemporaneous
    # confirmation ("kept silent and then marked the page").
    sentence = re.split(r"[.!?;,]|\s+and\s+", confirmation, maxsplit=1, flags=re.I)[0]
    if _AUTO_SEPARATE_TIME.search(sentence):
        return None
    if _AUTO_SILENCE_CONFIRMATION.match(sentence):
        return "NARRATOR"
    voice = _AUTO_VOICE_CONFIRMATION.match(sentence)
    if voice:
        owner = voice["owner"].casefold()
        if owner == "their" or any(owner in (s["complement"] or s["noun"]).casefold().split() for s in subjects):
            return "SPOKEN"
    return None


def _get_auto_reading_manner(manner):
    return "NARRATOR" if re.fullmatch(_AUTO_BOUND_SILENT_MANNER, manner, re.I) else "SPOKEN"


def _get_auto_reading_role(prefix, suffix, has_next, policy, *, body="", starts_sentence=False, suffix_truncated=False):
    grammar = _AUTO_READING_GRAMMARS[policy]
    clause = grammar.lead.search(prefix)
    confirmation = suffix if clause else ""
    prior = prefix[:clause.start()] if clause else prefix
    if not clause:
        if has_next and grammar.lead.fullmatch(suffix.strip()):
            return None
        clause = grammar.tail.match(suffix)
        if not clause and grammar.inverted and not starts_sentence:
            clause = grammar.inverted.match(suffix)
        if clause and policy in _AUTO_READING_POLICIES:
            confirmation = suffix[clause.end():].lstrip().removeprefix(".")
    if not clause:
        return None
    subjects = []
    verb = clause["verb"].casefold()
    position = 0
    phrase = clause["subjects"]
    while position < len(phrase):
        subject = grammar.subject.match(phrase, position)
        if not subject:
            return None
        subjects.append(subject)
        conjunction = _AUTO_CONJUNCTION.match(phrase, subject.end())
        position = conjunction.end() if conjunction else subject.end()
    displays = [_is_auto_display_subject(subject, verb, policy) for subject in subjects]
    if all(displays):
        return "NARRATOR"
    if verb in {"read", "reads"}:
        if any(displays):
            return "AMBIGUOUS"
        if clause["manner"]:
            return _get_auto_reading_manner(clause["manner"])
        adverbs = (clause.groupdict().get("adverbs") or "").casefold().split()
        if policy in _AUTO_READING_POLICIES and "silently" in adverbs:
            return "NARRATOR"
        if policy in _AUTO_READER_EVENT_POLICIES:
            if suffix_truncated and not re.search(r"[.!?;]", confirmation):
                return "AMBIGUOUS"
            return _get_auto_reader_confirmation(subjects, prior, confirmation, body=body, adjacent=policy in _AUTO_ADJACENT_POLICIES, grounded=policy if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES, REFERENCE_AUTO_QUOTE_ROLES) else False) or "AMBIGUOUS"
        if policy == BOUND_AUTO_QUOTE_ROLES:
            return _get_auto_bound_confirmation(
                subjects, prior, confirmation, suffix_truncated=suffix_truncated) or "AMBIGUOUS"
        if policy == READING_AUTO_QUOTE_ROLES:
            return _get_auto_collective_confirmation(subjects, confirmation) or "AMBIGUOUS"
        voice = _AUTO_VOICE_SUBJECT.match(confirmation)
        if voice and (voice["owner"].casefold() == "their"
                      or voice["owner"].casefold() in clause["subjects"].casefold().split()):
            return "SPOKEN"
        return "AMBIGUOUS"
    return None


_AUTO_SOUND_HEAD = lazy_compile(r"^\s+(?:echoes|rings)\b", re.I)
_AUTO_PREDICATE_COMPLEMENT = lazy_compile(
    rf"^\s*(?:$|[.!?,;:]|(?:{_AUTO_MODIFIER}|{_AUTO_PLACEMENT_PREP}|away|out|off|down|up|into|through|across|to|"
    r"the|an?|his|her|their|our|us|them|me|him|each|every)\b)", re.I)


# Terrain names supply scale evidence against human carriage. A portable
# landmark leaves the ordinary passive attachment available.
_AUTO_TERRAIN_HEAD = lazy_compile(
    r"\b(?:mountain|cliff|ridge|valley|canyon|ravine|plateau|glacier|volcano|summit)\s*$", re.I)
_AUTO_DRIVEN_PULSE = lazy_compile(r"^pulsed\s+with\s+(?:an?\s+)?(?:calibration|test|drive|electrical)\s+pulse\b", re.I)


def _get_auto_sound_role(tail, policy):
    # The sound noun may be followed by a location or relative and then
    # a matrix predicate. A transitive echo verb may instead take a noun
    # modified by a participle ("echoes recorded music").
    predicate = _AUTO_READING_GRAMMARS[policy].sound.match(tail)
    if predicate:
        if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES) and predicate["placement"]:
            phrase = tail[predicate.start("verb"):]
            local = _AUTO_LANDMARK_PARTICIPLE.match(phrase)
            if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES):
                local = _AUTO_CARRIED_LANDMARK.match(phrase) or (local and not _AUTO_SOUND_ADJUNCT.match(phrase))
            if policy in (*_AUTO_ORDERED_POLICIES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES):
                placement = predicate["placement"]
                if (local and phrase.lower().startswith("carried ")
                        and _AUTO_TERRAIN_HEAD.search(placement)
                        and (policy == UTTERANCE_AUTO_QUOTE_ROLES or not re.search(r"\b(?:miniature|model|toy|cardboard|prop|replica|papier-mâché)\b",
                                          placement, re.I))):
                    return "NARRATOR"
                if _AUTO_DRIVEN_PULSE.match(phrase):
                    return "AMBIGUOUS"
            if local:
                return "SPOKEN"
        if policy in _AUTO_BOUND_POLICIES:
            return "NARRATOR"
        if (not predicate["verb"].lower().endswith("ed")
                or _AUTO_PREDICATE_COMPLEMENT.match(tail[predicate.end():])):
            return "NARRATOR"
        if _AUTO_FINITE_PREDICATE.match(tail):
            return "AMBIGUOUS"
    elif policy in _AUTO_BOUND_POLICIES and _AUTO_FINITE_PREDICATE.match(tail):
        return "AMBIGUOUS"
    if policy in _AUTO_READER_EVENT_POLICIES and _AUTO_READING_GRAMMARS[policy].audible_location.match(tail):
        return "SPOKEN"
    return None
