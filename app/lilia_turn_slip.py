"""Find places where the Step 2 speakers contradict the page layout (#4627, #4633).

Pure and deterministic: no model call and no file access. three_pass_generate runs it between Step 2
and Step 3; its `turn_slip_recheck` decides whether the model is asked. English only: the tag and pronoun
rules read English.

Words used here:
  row     one located SPOKEN entry
  unit    the rows of one paragraph; a paragraph normally has one speaker
  chain   units in adjacent paragraphs; a paragraph without speech ends the exchange
  anchor  a unit whose own speech tag proves its speaker

Three contradictions are looked for. Each compares the page with the speakers; none guesses a speaker:
  para_split  two quotations in one paragraph have different speakers
  bounce      two quotations in adjacent paragraphs have the same speaker, the first is closed, and
              at most a plain tag stands between them
  tag         the paragraph's own speech tag names, or by he/she/I implies, somebody else

A split paragraph that its own tag settles is repaired without a model (get_split_repairs). Every other
contradiction becomes a short slice between two anchors (build_slices) for one focused question. An
answer counts only if it leaves fewer contradictions than before (get_checked_speakers).
"""
import hashlib
import json
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import pairwise

from lazy_regex import lazy_compile
from roxy_quote_vocabulary import _FINITE_CUT_IN_PAT, _SOURCE_TAG_VERBS
from silent_word_characters import SILENT_WORD_CHARACTERS, WORD_BOUNDARIES

# Fields of a Step 2 row that describe its speaker, so they are wrong once the speaker changes.
_SPEAKER_FIELDS = frozenset(("speaker_gender", "speaker_age_group", "speaker_ageless", "attribution_confidence"))

# Calibrated on seven public-domain novels; a change here needs the same measurement again.
BEAT_WORDS = 8          # more narration than this can hand the turn to somebody else
TAG_BEAT_WORDS = 24     # one trailing-tag sentence with no second sentence or other speaker
REACH = 2               # paragraphs either side of a contradiction that are asked again
MAX_UNITS = 24
BEFORE_CHARS, AFTER_CHARS, ANCHOR_CHARS = 1500, 800, 4000
TAG_CHARS = 400         # a tag stands at the edge of its quotation
SEARCH_CHARS = 4000     # further ahead, the same words are a repeat and not this entry

QUOTE_MARKS = frozenset("\"“”„‟«»‹›「」『』‘’'")
NOT_PEOPLE = frozenset(("", "NARRATOR", "UNKNOWN", "SYSTEM"))
MALE = frozenset(("MR", "SIR", "LORD", "MASTER", "MONSIEUR", "FATHER", "KING", "PRINCE", "UNCLE", "BROTHER"))
FEMALE = frozenset(("MRS", "MISS", "MS", "LADY", "MADAME", "MADEMOISELLE", "MOTHER", "QUEEN", "PRINCESS",
                    "AUNT", "SISTER"))
TITLES = MALE | FEMALE | {"DR", "CAPTAIN", "COLONEL", "MAJOR", "ADMIRAL", "THE", "OLD", "YOUNG", "INSPECTOR",
                          "GENERAL", "PROFESSOR", "REV", "REVEREND", "A", "AN"}
MALE_NOUNS = frozenset(("father", "brother", "husband", "son", "uncle", "man", "boy", "gentleman", "lordship",
                        "nephew"))
FEMALE_NOUNS = frozenset(("mother", "sister", "wife", "daughter", "aunt", "lady", "woman", "girl", "ladyship",
                          "niece"))

_VERB = (rf"(?:{_SOURCE_TAG_VERBS}|laughed|smiled|sighed|growled|snapped|yelled|screamed|began|went on|put in"
         r"|pursued)")
_WORD = r"(?:(?:[Mm]rs?|[Mm]s|[Dd]r|[Ss]t)\.|[^\W\d_](?:[\w’'-]*\w)?)"
_SUBJECT = (rf"(?:(?:his|her|the|my|their|our)\s+(?:{_WORD}\s+){{0,2}}{_WORD}"
            rf"|{_WORD}(?:\s+[A-Z](?:[\w’'-]*\w)?){{0,3}})")
_TAG_AFTER = lazy_compile(
    rf"^(?P<punctuation>\W*)(?:(?i:{_VERB})\s+(?P<s1>{_SUBJECT})|"
    rf"(?P<s2>{_SUBJECT})\s+(?:[a-z]+ly\s+)?(?P<verb>(?i:{_VERB}))\b)")
# The quotation is the object of the verb in its tag. A verb with an object of its own tells of something else:
# "Go--" Nita began to pack. "Go!" Nita went on with her work. "Go?" Nita said nothing.
_OWN_OBJECT = lazy_compile(
    r"(?:(?i:began|continue[sd]|went on|resume[sd]|return(?:ed|s)|pursued|put in|call(?:ed|s)|snapped)"
    r"(?:\s+(?:[a-z]+ly|again))*\s+(?:to\s+(?!say\b)[a-z]|(?:(?:with|on)\s+)?(?:the|his|her|its|their|my|our|your)\b"
    r"|(?:an?|another|this|that|it|him|them|me|us|you|into|up|down|along|across|through|towards?|past|home|[a-z]+ing)\b"
    r"|[A-Z])|\w+(?:\s+[a-z]+ly)?\s+(?:nothing|no\s+more|that)\b)")
# "A--" Nita began, but Olaf cut in, "B."
_OTHER_SPEAKS = lazy_compile(rf"\b[A-Z][\w’'-]*(?:,[^,]*,)?\s+(?:[a-z]+ly\s+)?(?:{_VERB}|{_FINITE_CUT_IN_PAT}|interposed)\b")
# A compound clause after a trailing tag ("said he, and a voice answered." / "said he; she turned.").
_COMPOUND_REST = lazy_compile(r",\s*(?i:and|but)\b|;\s*\w")
_TAG_BEFORE = lazy_compile(rf"(?P<s>{_SUBJECT})\s+(?:[a-z]+ly\s+)?(?i:{_VERB})\b[^.!?]*[:,]\W*$")
# A stop that ends a sentence of narration, not a title.
_SENTENCE_END = lazy_compile(r"(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bMrs)[.!?…]")
# Something after a tag that belongs to a new clause, so that it can hand over: "said Olaf, while she answered".
_NEW_CLAUSE = lazy_compile(rf"[:;—–]|\b(?i:and|but|he|she|I|they|we|{_VERB})\b")
# A joining word in front of a name, so that the tag opens the next quotation: "A," and Nita said, "B."
_JOINED_NAME = lazy_compile(r"(?!(?:his|her|the|my|their|our)\s)[a-z]+\s+[A-Z]")
_MARKS = "".join(sorted(QUOTE_MARKS))
_OPENS = rf"\s*[{_MARKS}][^\w{_MARKS}]*$"
# Narration that runs on into the quotation (said Olaf, "b.") and narration that ends before it (He turned. "A.").
_COMMA_OPENS, _STOP_OPENS = lazy_compile(f",{_OPENS}"), lazy_compile(f"[.!?…]{_OPENS}")
# A dash at either edge of a quotation can mark an interruption or a handover: "A!" -- Olaf said, "B."
# Some e-books write an invisible word joiner beside every dash.
_DASH, _GAP = "[-‒–—―]", rf"[\s{''.join(SILENT_WORD_CHARACTERS + WORD_BOUNDARIES)}]*"
_QUOTE_EDGE_DASH = lazy_compile(rf"[{_MARKS}]{_GAP}{_DASH}|{_DASH}{_GAP}[{_MARKS}]")
# The mark that opens the paragraph's next quotation, and what can stand between the narration and that quotation.
_NEXT_OPENS, _OPENING = lazy_compile(rf"[{_MARKS}][^\w{_MARKS}]*$"), f"{_MARKS}-‒–—―,:… \t\r\n"
# What can name the person that a stretch of narration speaks of first.
_PERSON = lazy_compile(r"\b(?:(?i:the|his|her|my)\s+[^\W\d_]+|(?:(?:[Mm]rs?|[Mm]s|[Dd]r|[Ss]t)\.\s+|Miss\s+)?"
                       r"[A-Z][\w’'-]*|he|she)(?!\w)")
# The closing mark of a quotation, past a comma, a stop or a dash that belongs to it.
_CLOSING = lazy_compile(r"[.,!?;:…\-—_\s]{0,4}[\"”](?!\w)")
_SUPPORT = {"against": 0, None: 1, "fits": 2, "own": 2}
# |n| and {NAME} are the request's own marks, so the book's text must not be able to write one.
_BOOK_MARKS = str.maketrans("{|}", "(/)")


def count_words(text):
    return len(re.findall(r"\w+(?:['’]\w+)*", text))


def get_name_words(name):
    """The words of a name in capitals, without accents and without single letters."""
    folded = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c))
    return [word for word in re.findall(r"[^\W_]+", folded.upper()) if len(word) > 1]


def get_entry_spans(entries, source):
    """[start, end) of each entry in the source, matched in order on letters and digits; None if not found."""
    letters, offsets = [], []
    for offset, char in enumerate(source):
        for piece in char.lower():
            if piece.isalnum():
                letters.append(piece)
                offsets.append(offset)
    stream, cursor, spans = "".join(letters), 0, []
    for entry in entries:
        needle = "".join(c for char in entry.get("text") or "" for c in char.lower() if c.isalnum())
        at = stream.find(needle, cursor, cursor + SEARCH_CHARS + 2 * len(needle)) if needle else -1
        if at < 0:
            spans.append(None)
            continue
        cursor = at + len(needle)
        spans.append((offsets[at], offsets[cursor - 1] + 1))
    return spans


def get_paragraph_breaks(source):
    """Where each paragraph after the first starts: at blank lines, or at every line in a book without them."""
    blank = [match.end() for match in re.finditer(r"\n[ \t\r]*\n\s*", source)]
    if len(blank) * 3000 >= len(source):
        return blank
    return [match.end() for match in re.finditer(r"\n\s*", source)]


def get_trailing_tag(text):
    """The tag after a quotation, or None if its words can mean something else than who spoke the quotation."""
    match = _TAG_AFTER.match(text[:TAG_CHARS])
    if match is None or match.group("s1"):
        return match                # "said Olaf" always belongs to the quotation before it
    if _OWN_OBJECT.match(text, match.start("verb")) or is_interruption(match):
        return None
    # "A!" -- Olaf said, "B." can be Olaf's B. But "Olaf said." has ended.
    can_open_next = _QUOTE_EDGE_DASH.search(match.group("punctuation")) and _NEXT_OPENS.search(text)
    return None if can_open_next and not _SENTENCE_END.match(text, match.end()) else match


def is_interruption(tag):
    """Does the tag tell why the quotation breaks off: "A--" Nita interrupted? Then somebody else spoke it."""
    return tag.group("verb").startswith("interrupt") and _QUOTE_EDGE_DASH.search(tag.group("punctuation"))


def get_likely_speaker(text):
    """Whom a name-first tag after a quotation names, even if it can mean something else than who spoke it, or None.

    This is enough to leave a speaker alone who agrees with it. It is not enough to doubt one who does not.
    """
    match = _TAG_AFTER.match(text[:TAG_CHARS])
    if match is None or match.group("s1") or is_interruption(match) or _OTHER_SPEAKS.search(text, match.end()):
        return None
    return match.group("s2").strip()


def get_lead_parts(lead):
    """The narration before a later quotation of a paragraph.

    -> (what follows the tag of the quotation before it in the same sentence, or None without such a tag,
    the new sentences after that).
    """
    tag = _TAG_AFTER.match(lead[:TAG_CHARS])
    if tag is None:
        return None, lead
    if get_trailing_tag(lead) is None:
        # "A!" -- Olaf said, "B." can be Olaf's B. "A--" Olaf began, but Nita cut in, "B." cannot.
        words = lead[tag.end():].rstrip(_OPENING)
        return None, lead[tag.end():] if (_OWN_OBJECT.match(lead, tag.start("verb")) or _NEW_CLAUSE.search(words)
                                          or _PERSON.search(words)) else lead
    end = _SENTENCE_END.search(lead, tag.end())
    cut = end.end() if end else len(lead)
    rest = lead[tag.end():cut]
    # "A." Olaf said, "B." After a full stop the tag opens the next sentence, and so the next quotation.
    if tag.group("s2") and "," in rest and (
            "." in lead[:tag.start("s2")] or _JOINED_NAME.match(tag.group("s2"))):
        return None, lead
    return rest, lead[cut:]


def get_lead_tag(row):
    """Who a tag that leads to the row names, as in: Nita said, "A." None without one."""
    match = _TAG_BEFORE.search(row["beat"][-160:])
    return match.group("s").strip() if match else None


def get_tag_subject(row):
    """Who the row's own speech tag says is speaking, as written, or None."""
    match = get_trailing_tag(row["tail"])
    return (match.group("s1") or match.group("s2")).strip() if match else get_lead_tag(row)


def build_page(entries, source, settled=()):
    """Everything about the page that does not depend on who speaks, so it is read only once.

    `settled` holds the entries whose speaker the source itself states or the user gave; they never change.
    """
    breaks, rows = get_paragraph_breaks(source), []
    for index, (entry, span) in enumerate(zip(entries, get_entry_spans(entries, source), strict=True)):
        if entry.get("type") == "SPOKEN" and span is not None:
            rows.append({"index": index, "start": span[0], "end": span[1], "para": bisect_right(breaks, span[0]),
                         "end_para": bisect_right(breaks, span[1] - 1)})
    units = []
    for k, row in enumerate(rows):
        before, after = rows[k - 1] if k else None, rows[k + 1] if k + 1 < len(rows) else None
        first = before is None or before["end_para"] != row["para"]
        row["first"] = first
        start = (breaks[row["para"] - 1] if row["para"] else 0) if first else before["end"]
        end = breaks[row["end_para"]] if row["end_para"] < len(breaks) else len(source)
        if after is not None and after["para"] == row["end_para"]:
            end = after["start"]
        row["lead"], row["tail"] = source[start:row["start"]], source[row["end"]:end]
        row["lead_words"], row["tail_words"] = count_words(row["lead"]), count_words(row["tail"])
        row["rest"], row["beat"] = (None, row["lead"]) if row["first"] else get_lead_parts(row["lead"])
        # A quotation left open at the end of a paragraph is one speech that goes on in the next.
        marks = re.match(r"\W*", row["tail"])
        closing = marks[0] if marks else ""
        row["closed"] = not QUOTE_MARKS.isdisjoint(closing) or QUOTE_MARKS.isdisjoint(row["lead"][-4:])
        row["tag"], row["likely"] = get_tag_subject(row), get_likely_speaker(row["tail"])
        if row["first"]:
            units.append([])
        units[-1].append(k)
    chains = []
    for unit in units:
        if chains and rows[unit[0]]["para"] - rows[chains[-1][-1][-1]]["end_para"] == 1:
            chains[-1].append(unit)
        else:
            chains.append([unit])
    return {"source": source, "breaks": breaks, "rows": rows, "chains": chains, "settled": frozenset(settled)}


class CastNames:
    """Which people on the cast a written name can mean. A word that two people share names neither."""

    def __init__(self, speakers, alias_groups):
        self.forms = {speaker: {speaker} for speaker in sorted(speakers - NOT_PEOPLE)}
        for group in alias_groups:
            if group and group[0] not in NOT_PEOPLE:
                self.forms.setdefault(group[0], {group[0]}).update(group)
        words = {person: {word for form in forms for word in get_name_words(form)}
                 for person, forms in self.forms.items()}
        self.words = {person: own - TITLES for person, own in words.items()}
        self.titles = {person: own & TITLES for person, own in words.items()}
        self._people = {}

    def get_people(self, text):
        """The cast people `text` can mean; an empty set when it names nobody on the list."""
        if text not in self._people:
            words = set(get_name_words(text))
            titles, plain = words & TITLES, words - TITLES
            hits = {person for person, own in self.words.items() if plain and plain <= own}
            self._people[text] = frozenset(
                {person for person in hits if titles & self.titles[person]}
                or {person for person in hits if not self.is_other_gender(titles, person)})
        return self._people[text]

    def is_other_gender(self, titles, person):
        """A Miss cannot be a Mr."""
        own = self.titles[person]
        return bool((titles & MALE and own & FEMALE and not own & MALE)
                    or (titles & FEMALE and own & MALE and not own & FEMALE))


@lru_cache(maxsize=8)
def get_cast_names(speakers, alias_groups):
    return CastNames(speakers, alias_groups)


def get_genders(rows, speakers, names, *, teller_excluded=()):
    """-> ({person: "he"/"she"}, the first-person teller or None), from titles and the book's own tags."""
    votes = defaultdict(Counter)
    for row in rows:
        tag = (row["tag"] or "").lower()
        if tag in ("he", "she") or (tag == "i" and row["index"] not in teller_excluded):
            votes[speakers[row["index"]]][tag] += 1
    genders = {}
    for person, titles in names.titles.items():
        he, she = votes[person]["he"], votes[person]["she"]
        if titles & MALE and not titles & FEMALE:
            genders[person] = "he"
        elif titles & FEMALE and not titles & MALE:
            genders[person] = "she"
        elif he >= 2 and he > 2 * she:
            genders[person] = "he"
        elif she >= 2 and she > 2 * he:
            genders[person] = "she"
    said_i = Counter({person: count["i"] for person, count in votes.items() if count["i"]})
    teller, count = said_i.most_common(1)[0] if said_i else ("", 0)
    is_teller = count >= 3 and count * 2 > sum(said_i.values()) and teller not in NOT_PEOPLE
    return genders, teller if is_teller else None


def read_tag(tag, speaker, names, genders, teller):
    """What a tag says about `speaker`: "own" (names nobody else), "fits", "against", or None (says nothing).

    -> (verdict, person): `person` is the one person the tag proves, or None.
    """
    if not tag:
        return None, None
    lowered = tag.lower()
    if lowered == "i":
        return (None, None) if teller is None else ("own" if speaker == teller else "against", teller)
    if teller and speaker == teller:
        return "against", None          # a first-person teller is never "he said" or "Holmes said"
    last = lowered.split()[-1]
    gender = ("he" if lowered == "he" or last in MALE_NOUNS
              else "she" if lowered == "she" or last in FEMALE_NOUNS else None)
    if gender:
        known = genders.get(speaker)
        return (None if known is None else "fits" if known == gender else "against"), None
    if not tag[0].isupper():
        return None, None
    people = names.get_people(tag)
    if speaker in people:
        return ("own", speaker) if len(people) == 1 else ("fits", None)
    if (set(get_name_words(tag)) - TITLES) & names.words.get(speaker, set()):
        # A shared surname agrees but proves nothing: "Mr. Berg" can stand beside MRS. BERG.
        return "fits", None
    if not people:
        return None, None
    return "against", next(iter(people)) if len(people) == 1 else None


def find_turn_slips(page, speakers, alias_groups=(), narrator=None, *, teller_excluded=()):
    """Compare one speaker per entry with the page.

    -> {"speakers", "cues": {entry index: set of cue names}, "anchors": entry indexes, "names", and
    the rules "read" and "is_brought_in"}.
    `narrator` is the first-person teller the user named; without one the book's own "I said" tags decide.
    `teller_excluded` are the entries that somebody else tells (#4258): "I" is not the teller there.
    """
    rows, cues, anchors = page["rows"], defaultdict(set), set()
    excluded = frozenset(teller_excluded)
    groups = tuple(tuple(group) for group in alias_groups or ())
    names = get_cast_names(frozenset(speakers[row["index"]] for row in rows), groups)
    genders, teller = get_genders(rows, speakers, names, teller_excluded=excluded)
    teller = next((person for person, forms in names.forms.items() if narrator in forms), teller)

    def get_teller(k):
        return None if rows[k]["index"] in excluded else teller

    def read(k, speaker):
        return read_tag(rows[k]["tag"], speaker, names, genders, get_teller(k))

    def is_brought_in(k, speaker, other):
        """Does the narration next to the row speak first of `speaker` and not of `other`? "Nita turned." does."""
        row = rows[k]
        for text in ([row["beat"]] if row["lead_words"] <= BEAT_WORDS else []) + [row["tail"]] * (row["tag"] is None):
            for word in (match.group(0) for match in _PERSON.finditer(text)):
                if word.lower() in ("he", "she", "i"):
                    known = [read_tag(word, who, names, genders, get_teller(k))[0] in ("own", "fits") for who in (speaker, other)]
                else:
                    people = names.get_people(word)
                    known = [who in people for who in (speaker, other)] if people else None
                if known == [True, False]:
                    return True
                if known:
                    break
        return False

    def get_speaker(k):
        return speakers[rows[k]["index"]]

    def is_same_speaker_gap(row):
        if row["lead_words"] <= BEAT_WORDS:
            return True
        rest = row["rest"]
        return (row["lead_words"] <= TAG_BEAT_WORDS and rest is not None
                and not count_words(row["beat"])
                and not _OTHER_SPEAKS.search(rest)
                and not _COMPOUND_REST.search(rest)
                and not _TAG_BEFORE.search(rest))

    for chain in page["chains"]:
        for unit in chain:
            indexes = [rows[k]["index"] for k in unit]
            verdicts = [read(k, get_speaker(k))[0] for k in unit]
            # Two people can share a paragraph if the page speaks for both: "A," said Olaf. Nita turned. "B."
            # or if a dash can hand over: "A," said Olaf, "--B."
            if any(get_speaker(a) != get_speaker(b) and is_same_speaker_gap(rows[b])
                   and not _QUOTE_EDGE_DASH.search(rows[b]["lead"]) and not (
                    (verdicts[n] == "own" or is_brought_in(a, get_speaker(a), get_speaker(b)))
                    and (verdicts[n + 1] == "own" or is_brought_in(b, get_speaker(b), get_speaker(a))))
                   for n, (a, b) in enumerate(pairwise(unit))):
                for index in indexes:
                    cues[index].add("para_split")
            for index, verdict in zip(indexes, verdicts, strict=True):
                if verdict == "against":
                    cues[index].add("tag")
            likely = [read_tag(rows[k]["likely"], get_speaker(k), names, genders, get_teller(k))[0] for k in unit]
            if "own" in verdicts + likely and len({get_speaker(k) for k in unit}) == 1:
                anchors.update(indexes)
        for unit, following in pairwise(chain):
            a, b = rows[unit[-1]], rows[following[0]]
            who = speakers[a["index"]]
            if (who == speakers[b["index"]] and who not in NOT_PEOPLE and a["closed"]
                    and a["tail_words"] <= BEAT_WORDS and not b["lead_words"]):
                for k in unit + following:
                    cues[rows[k]["index"]].add("bounce")
    return {"speakers": speakers, "cues": dict(cues), "anchors": anchors, "read": read,
            "is_brought_in": is_brought_in, "names": names, "genders": genders, "teller": teller,
            "alias_groups": groups, "narrator": narrator, "teller_excluded": excluded}


def is_joined(before, row):
    """Do two quotations of one paragraph have one speaker by layout alone: "A," said Olaf, "b."?

    Only one plain tag may stand between them. It must belong to the first quotation, and its sentence must run
    on after a comma into the second. Anything else can hand over to a second speaker: a longer stretch, a new
    clause or sentence ("A?" asked Olaf. "B."), a dash beside a quotation mark ("A," said Olaf, "--B."), or no
    words at all after a closed quotation.
    """
    if not row["lead_words"]:
        return QUOTE_MARKS.isdisjoint(row["lead"])      # one quotation that Step 1 cut in two
    if (row["lead_words"] > BEAT_WORDS or row["rest"] is None or not _COMMA_OPENS.search(row["rest"])
            or _NEW_CLAUSE.search(row["rest"]) or _QUOTE_EDGE_DASH.search(row["lead"])):
        return False
    # A quotation inside a clause can be somebody else's than the tag after it: Upon her saying "A," he added, "B."
    if count_words(before["beat"]):
        return _STOP_OPENS.search(before["beat"]) is not None and get_lead_tag(before) is None
    return not count_words(before["rest"] or "") or _COMMA_OPENS.search(before["rest"]) is not None


def iter_joined_rows(rows, unit):
    """The parts of a paragraph that one tag covers."""
    part = unit[:1]
    for k in unit[1:]:
        if not is_joined(rows[part[-1]], rows[k]):
            yield part
            part = []
        part.append(k)
    yield part


def get_split_speaker(part, found, get_speaker):
    """The only one of the part's speakers whom its short tags allow, or None if they leave a choice."""
    present = {get_speaker(k) for k in part}
    reads = [(k, get_speaker(k), *found["read"](k, get_speaker(k))) for k in part]
    reads = [read for read in reads if read[2]]
    proven = {person for *_, person in reads if person}
    if proven:
        return next(iter(proven)) if len(proven) == 1 and proven <= present else None
    if len(present) != 2 or not reads:
        return None
    tagged, speaker, verdict, _ = reads[0]
    other = next(iter(present - {speaker}))
    if verdict == "against":
        # That "she" is not Olaf proves nothing about a second person whom the book has not shown to be a woman.
        return other if found["read"](tagged, other)[0] in ("own", "fits") else None
    # "She said" can rule out the other speaker. A surname they share cannot, even with different titles.
    if found["read"](tagged, other)[0] == "against":
        return speaker
    return None


def _get_split_repairs_once(page, found):
    """One pass of split-paragraph repairs against `found`."""
    rows, repairs = page["rows"], {}

    def get_speaker(k):
        return found["speakers"][rows[k]["index"]]

    def is_allowed(k, who):
        """Does nothing next to the row speak for its present speaker instead of `who`?"""
        row, present = rows[k], get_speaker(k)
        if present == who:
            return True
        if row["index"] in page["settled"]:
            return False
        if row["tag"]:
            return _SUPPORT[found["read"](k, who)[0]] > _SUPPORT[found["read"](k, present)[0]]
        return (not found["is_brought_in"](k, present, who)
                and found["names"].words.get(present, set()).isdisjoint(get_name_words(row["rest"] or "")))

    for unit in (unit for chain in page["chains"] for unit in chain):
        for part in iter_joined_rows(rows, unit):
            if len({get_speaker(k) for k in part}) < 2:
                continue
            who = get_split_speaker(part, found, get_speaker)
            if who and who not in NOT_PEOPLE and all(is_allowed(k, who) for k in part):
                repairs.update({rows[k]["index"]: who for k in part if get_speaker(k) != who})
    return repairs


def _resolve_split_repairs(page, found, alias_groups=(), narrator=None):
    """Converge split-paragraph repairs to a fixpoint (#4633, #4766).

    Each repaired joined part becomes single-speaker and is never split again, so every iteration
    strictly shrinks the remaining split parts and never revisits a repaired entry.
    """
    repairs, current = {}, found
    for _ in range(len(page["rows"])):
        step = {index: who for index, who in _get_split_repairs_once(page, current).items()
                if index not in repairs}
        if not step:
            break
        repairs.update(step)
        repaired = [step.get(index, speaker) for index, speaker in enumerate(current["speakers"])]
        current = find_turn_slips(page, repaired, alias_groups, narrator,
                                  teller_excluded=found.get("teller_excluded", ()))
    return repairs, current


def get_split_repairs(page, found):
    """{entry index: speaker} for split paragraphs that their own short tag settles (#4633, #4766). No model."""
    return _resolve_split_repairs(page, found, found.get("alias_groups", ()), found.get("narrator"))[0]


def _extend_alternating_run(rows, chain, units, stop, page, found, base_left, base_right, min_left=0):
    """Extend a run across contiguous unanchored untagged alternating two-speaker paragraphs (#4867)."""
    def unit_speaker(pos):
        present = {found["speakers"][index] for index in units[pos]}
        if len(present) != 1:
            return None
        who = next(iter(present))
        return None if who in NOT_PEOPLE else who

    def is_untagged_open(pos):
        return (not stop[pos]
                and units[pos][0] not in found["anchors"]
                and all(index not in page["settled"] for index in units[pos])
                and all(rows[k]["tag"] is None and rows[k]["likely"] is None for k in chain[pos]))

    def can_bounce_adjacent(first, second):
        a, b = rows[chain[first][-1]], rows[chain[second][0]]
        return bool(a["closed"] and a["tail_words"] <= BEAT_WORDS and not b["lead_words"])

    left, right = base_left, base_right
    sp_r_prev = unit_speaker(right - 1) if right > left else None
    sp_r_cur = unit_speaker(right) if right > left else None
    can_right = (right < len(chain) - 1 and is_untagged_open(right)
                 and sp_r_prev is not None and sp_r_cur is not None and sp_r_prev != sp_r_cur)
    pair_r = (sp_r_prev, sp_r_cur)
    sp_l_cur = unit_speaker(left) if right > left else None
    sp_l_next = unit_speaker(left + 1) if right > left else None
    can_left = (left > min_left and is_untagged_open(left)
                and sp_l_cur is not None and sp_l_next is not None and sp_l_cur != sp_l_next)
    pair_l = (sp_l_cur, sp_l_next)

    while (can_left or can_right) and right - left + 1 < MAX_UNITS:
        if can_right:
            nxt = right + 1
            if nxt < len(chain) and can_bounce_adjacent(right, nxt):
                if stop[nxt]:
                    right = nxt
                    can_right = False
                else:
                    sp_nxt = unit_speaker(nxt)
                    if is_untagged_open(nxt) and sp_nxt in pair_r and sp_nxt != sp_r_cur:
                        right = nxt
                        sp_r_cur = sp_nxt
                    else:
                        can_right = False
            else:
                can_right = False
        if can_left and right - left + 1 < MAX_UNITS:
            prv = left - 1
            if prv >= min_left and can_bounce_adjacent(prv, left):
                if stop[prv]:
                    left = prv
                    can_left = False
                else:
                    sp_prv = unit_speaker(prv)
                    if is_untagged_open(prv) and sp_prv in pair_l and sp_prv != sp_l_cur:
                        left = prv
                        sp_l_cur = sp_prv
                    else:
                        can_left = False
            else:
                can_left = False
    return left, right


def build_slices(page, found):
    """The shortest stretches worth asking about again, each inside one exchange.

    -> [{"targets": entry indexes to ask, "chain": number, "left", "right": first and last unit}].
    A slice runs from a contradiction to the nearest anchor on each side, at most REACH paragraphs,
    and extends across contiguous unanchored untagged alternating two-speaker paragraphs up to the
    next anchor, the end of the chain, or MAX_UNITS (#4867). An anchor that is itself part of a
    contradiction does not stop it and is asked again too.
    """
    rows, slices = page["rows"], []
    for number, chain in enumerate(page["chains"]):
        units = [[rows[k]["index"] for k in unit] for unit in chain]
        seeded = [any(found["cues"].get(index) for index in unit) for unit in units]
        stop = [unit[0] in found["anchors"] and not seed for unit, seed in zip(units, seeded, strict=True)]
        base_runs = []
        for n in (n for n, seed in enumerate(seeded) if seed):
            left = right = n
            while left > 0 and not stop[left] and n - left < REACH:
                left -= 1
            while right < len(chain) - 1 and not stop[right] and right - n < REACH:
                right += 1
            if base_runs and left <= base_runs[-1][1] and right - base_runs[-1][0] < MAX_UNITS:
                base_runs[-1][1] = max(right, base_runs[-1][1])
            else:
                base_runs.append([left, right])
        runs = []
        for base_left, base_right in base_runs:
            left, right = _extend_alternating_run(rows, chain, units, stop, page, found, base_left, base_right)
            if runs and left <= runs[-1][1]:
                merged_left, merged_right = min(left, runs[-1][0]), max(right, runs[-1][1])
                if merged_right - merged_left < MAX_UNITS:
                    runs[-1] = [merged_left, merged_right]
                    continue
                min_left = max(left, min(base_left, runs[-1][1] + 1))
                if min_left > left:
                    left, right = _extend_alternating_run(
                        rows, chain, units, stop, page, found, base_left, base_right, min_left=min_left)
            runs.append([left, right])
        for left, right in runs:
            targets = [index for n in range(left, right + 1) if not stop[n]
                       for index in units[n] if index not in page["settled"]]
            if targets:
                slices.append({"targets": targets, "chain": number, "left": left, "right": right})
    return slices


def build_slice_passage(page, found, piece):
    """-> (the source text around one slice, its turn map) for attribution_prompt_variants.

    Lines to decide are marked |n|"..."|n|. A line that its own tag settles starts with {NAME}. The turn map
    has one step per paragraph with speech, so turns can be counted from one settled line to the next.
    """
    source, rows, breaks = page["source"], page["rows"], page["breaks"]
    chain, anchors = page["chains"][piece["chain"]], found["anchors"]
    first, last = rows[chain[piece["left"]][0]]["start"], rows[chain[piece["right"]][-1]]["end"]
    low, high = max(0, first - BEFORE_CHARS), min(len(source), last + AFTER_CHARS)
    settled = [n for n, unit in enumerate(chain) if rows[unit[0]]["index"] in anchors]
    # The nearest settled line on each side belongs in view, even past the usual limit.
    before = [rows[chain[n][0]]["start"] for n in settled if rows[chain[n][-1]]["end"] < first][-1:]
    after = [rows[chain[n][-1]]["end"] for n in settled if rows[chain[n][0]]["start"] > last][:1]
    if before and first - before[0] <= ANCHOR_CHARS:
        low = min(low, before[0])
    if after and after[0] - last <= ANCHOR_CHARS:
        high = max(high, after[0])
    k = bisect_right(breaks, low)
    low = breaks[k - 1] if k else 0
    k = bisect_right(breaks, high)
    high = breaks[k] if k < len(breaks) else len(source)

    number = {index: n for n, index in enumerate(piece["targets"])}
    shown = rows[bisect_left(rows, low, key=lambda row: row["start"]):
                 bisect_right(rows, high, key=lambda row: row["end"])]
    parts, at = [], low
    for row in shown:
        index = row["index"]
        if index not in number and index not in anchors:
            continue
        start = row["start"] - (row["start"] > 0 and source[row["start"] - 1] in QUOTE_MARKS)
        start = max(start, at)
        closing = _CLOSING.match(source, row["end"])
        end = closing.end() if closing else row["end"]
        text = source[start:end].translate(_BOOK_MARKS)
        parts += [source[at:start].translate(_BOOK_MARKS),
                  f"|{number[index]}|{text}|{number[index]}|" if index in number
                  else f"{{{found['speakers'][index]}}} {text}"]
        at = end
    parts.append(source[at:high].translate(_BOOK_MARKS))

    in_view = [n for n in settled if rows[chain[n][0]]["start"] >= low and rows[chain[n][-1]]["end"] <= high]
    left = max((n for n in in_view if n <= piece["left"]), default=piece["left"])
    right = min((n for n in in_view if n >= piece["right"]), default=piece["right"])
    turns = []
    for unit in chain[left:right + 1]:
        indexes = [rows[k]["index"] for k in unit]
        asked = " + ".join(f"[{number[index]}]" for index in indexes if index in number)
        turns.append(asked or (f"{found['speakers'][indexes[0]]} (settled)" if indexes[0] in anchors else "(open)"))
    return "".join(parts).strip(), " > ".join(turns)


def _checked_window_indexes(page, piece):
    chain = page["chains"][piece["chain"]]
    return [page["rows"][k]["index"]
            for unit in chain[max(0, piece["left"] - 1):piece["right"] + 2] for k in unit]


def count_contradictions(page, found, piece):
    """Entries that carry a cue in the slice or in the paragraph on either side of it."""
    return sum(bool(found["cues"].get(index)) for index in _checked_window_indexes(page, piece))


def _introduces_forbidden_contradiction(page, before, after, piece):
    """True if `after` adds a `tag` cue in the checked window or a `bounce` on a clean anchor (#4868)."""
    for index in _checked_window_indexes(page, piece):
        old_cues = before["cues"].get(index, ())
        new_cues = after["cues"].get(index, ())
        if "tag" in new_cues and "tag" not in old_cues:
            return True
        if index in before["anchors"] and "bounce" in new_cues and "bounce" not in old_cues:
            return True
    return False


def get_checked_speakers(page, found, piece, answer, roster, alias_groups=(), narrator=None):
    """`found` with the answer applied if that leaves fewer contradictions without breaking tags or clean anchors.

    An answer that is not a person on the roster leaves the Step 2 speaker alone.
    """
    trial = list(found["speakers"])
    for index, who in zip(piece["targets"], answer, strict=True):
        if who in roster and who not in NOT_PEOPLE:
            trial[index] = who
    if trial == found["speakers"]:
        return found
    after = find_turn_slips(page, trial, alias_groups, narrator,
                            teller_excluded=found.get("teller_excluded", ()))
    if _introduces_forbidden_contradiction(page, found, after, piece):
        return found
    return after if count_contradictions(page, after, piece) < count_contradictions(page, found, piece) else found


def build_recheck_plan(entries, speakers, source, settled=(), alias_groups=(), narrator=None, *,
                       asks=True, teller_excluded=()):
    """Read the page, repair what its tags settle, and cut the rest into slices (none if nothing may be asked).

    -> {"page", "found" (after the repairs), "repairs": {entry index: speaker}, "slices"}.
    """
    page = build_page(entries, source, settled)
    found = find_turn_slips(page, list(speakers), alias_groups, narrator, teller_excluded=teller_excluded)
    repairs, found = _resolve_split_repairs(page, found, found["alias_groups"], found["narrator"])
    return {"page": page, "found": found, "repairs": repairs,
            "slices": build_slices(page, found) if asks else []}


def get_rechecked_speakers(plan, answers, roster, alias_groups=(), narrator=None):
    """Judge the answers in page order, one per slice, None where there is none. -> (speakers, slices taken)."""
    found, taken = plan["found"], 0
    for piece, answer in zip(plan["slices"], answers, strict=True):
        if answer is not None:
            after = get_checked_speakers(plan["page"], found, piece, answer, roster, alias_groups, narrator)
            taken += after is not found
            found = after
    return found["speakers"], taken


def get_answer_key(targets, request):
    """The checkpoint key of one answer: the exact question and the entries that it is about."""
    return hashlib.sha256(json.dumps([targets, *request], ensure_ascii=True).encode("ascii")).hexdigest()


def get_saved_record(saved):
    """-> {"answers", "changed", "by_hand"} from a checkpoint, without anything damaged.

    `answers` maps get_answer_key to the speakers, or to None for a question without a usable answer.
    `changed` holds, for every entry whose speaker changed, the untouched row that the look started from.
    `by_hand` holds the entries whose speaker or delivery note the user gave in the recovery panel; the second
    look leaves their speakers alone.
    """
    saved = saved if isinstance(saved, dict) else {}
    by_hand = saved["by_hand"] if isinstance(saved.get("by_hand"), list) else ()
    answers, changed = (saved[key] if isinstance(saved.get(key), dict) else {} for key in ("answers", "changed"))
    return {"answers": {key: value for key, value in answers.items() if value is None or (
                isinstance(value, list) and all(isinstance(who, str) for who in value))},
            "changed": {int(key): row for key, row in changed.items() if key.isdecimal() and isinstance(row, dict)
                        and isinstance(row.get("speaker"), str)},
            "by_hand": {index for index in by_hand if type(index) is int}}


def build_saved_record(answers, changed, by_hand=()):
    return {"answers": dict(answers), "changed": {str(index): row for index, row in sorted(changed.items())},
            "by_hand": sorted(by_hand)}


def get_record_with_hand_rows(saved, indices):
    """The checkpoint record with these entries added to the ones that the user answered by hand.

    The user answered them beside the speakers that the script has now. So those speakers, and not the ones from
    Step 2, are what the second look starts from afterwards.
    """
    record = get_saved_record(saved)
    by_hand = record["by_hand"].union(indices)
    changed = record["changed"] if by_hand == record["by_hand"] else {}
    return build_saved_record(record["answers"], changed, by_hand)


def get_rows_with_speakers(named, speakers):
    """-> (rows with these speakers, {entry index: the row before} for each row that changed)."""
    rows, changed = list(named), {}
    for index, (row, who) in enumerate(zip(named, speakers, strict=True)):
        if row["speaker"] != who:
            changed[index] = row
            rows[index] = {**{key: value for key, value in row.items() if key not in _SPEAKER_FIELDS},
                           "speaker": who}
    return rows, changed


def get_restored_rows(named, changed):
    """`named` with the Step 2 rows that an earlier second look replaced, so the same questions come up again."""
    return [changed[index] if index in changed and isinstance(row, dict) and row.get("text") == changed[index].get("text")
            else row for index, row in enumerate(named)]


def get_matching_annotations(annotated, before, after):
    """`annotated` without the delivery notes of the rows whose speaker differs between `before` and `after`."""
    return [row if before[index]["speaker"] == after[index]["speaker"] else None for index, row in enumerate(annotated)]
