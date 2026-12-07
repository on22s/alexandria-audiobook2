"""Dependency-parse check on Auto's matrix reporting verb (#2625).

Auto accepts a quote-role decision made before Pass 2 only when its
hand-written rules and this parse choose the same matrix reporting verb.
Anything else leaves the line to Pass 2, as main does. The parser is
en_core_web_sm, loaded once per process on the CPU and only when a candidate
reporting clause needs it.
"""
from functools import lru_cache
import importlib.metadata
import re
import threading

SPACY_PACKAGE = "spacy"
MODEL_PACKAGE = "en_core_web_sm"
# Abstention reasons recorded in a chunk's auto_quote_abstentions.
DISAGREE = "disagree"
NO_PARSE_VERB = "no_parse_verb"
PARSER_UNAVAILABLE = "parser_unavailable"
# The rules named no listed matrix verb, so there is nothing for a parse to agree with.
NO_RULES_VERB = "no_rules_verb"

_VERBAL = ("VERB", "AUX")
_load_lock = threading.Lock()
# One pipeline serves every thread; a parse takes about a millisecond.
_parse_lock = threading.Lock()
_loaded = {}


def get_parser_identity():
    """Return the installed parser versions that the gate's decisions depend on."""
    try:
        return (f"{SPACY_PACKAGE}=={importlib.metadata.version(SPACY_PACKAGE)};"
                f"{MODEL_PACKAGE}=={importlib.metadata.version(MODEL_PACKAGE)}")
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def _ensure_parser():
    """Load the model on first use. A failure is reported once and remembered."""
    with _load_lock:
        if not _loaded:
            try:
                import spacy
                # NER and the lemmatizer do not feed the tagger or the parser.
                _loaded["nlp"] = spacy.load(MODEL_PACKAGE, exclude=["ner", "lemmatizer"])
            except Exception as exc:  # noqa: BLE001 - every load failure means the same: no parse
                _loaded["nlp"] = None
                print(f"Auto quote roles: the {MODEL_PACKAGE} parser is unavailable "
                      f"({type(exc).__name__}: {exc}). Every line whose quote role depends on the "
                      "verb of a reporting clause is left to Pass 2; only asides settled by their "
                      "opening words (\"according to\", \"while\", \"as soon as\") are still decided.", flush=True)
            # Whether the parse gate can run decides which lines Auto leaves
            # to Pass 2, so the diagnostics log records it on first use (#2729).
            from review_startup import record_run_event
            record_run_event("quote_parser_load", {"quote_parser": get_parser_identity(),
                                                   "quote_parser_loaded": _loaded["nlp"] is not None},
                             report=None)
        return _loaded["nlp"]


def _collapse_space(clause):
    """Collapse the runs of spaces that blanked asides leave, with a map back to clause offsets."""
    chars, offsets = [], []
    for index, char in enumerate(clause):
        if char.isspace():
            if not chars or chars[-1] == " ":
                continue
            char = " "
        chars.append(char)
        offsets.append(index)
    while chars and chars[-1] == " ":
        chars.pop()
        offsets.pop()
    return "".join(chars), offsets


def _get_report_predicate(token):
    """Follow a catenative or copula to the predicate that takes the report's object.

    "failed to confirm" and "seemed to suspect" report with their xcomp;
    "was able to verify" with the xcomp of its predicate adjective, and
    "is unclear" with that adjective.
    """
    for child in token.children:
        if child.dep_ == "xcomp" and child.pos_ in _VERBAL:
            return _get_report_predicate(child)
    if token.pos_ == "AUX":
        for child in token.children:
            if child.dep_ == "acomp":
                return _get_report_predicate(child)
    return token


@lru_cache(maxsize=4096)
def _get_matrix_verb_spans(text):
    """Return (start, end) offsets in text of the parse's matrix report predicates.

    The matrix verbs are the first ROOT and its conjoined verbs, each followed
    through a catenative or copula. Verbs inside the subject (amod, acl,
    relcl) are never reached. None means the parse has no verbal ROOT.
    """
    nlp = _ensure_parser()
    with _parse_lock:
        doc = nlp(text)
    root = next((token for token in doc if token.dep_ == "ROOT"), None)
    if root is None or root.pos_ not in _VERBAL:
        return None
    verbs, stack = [], [root]
    while stack:
        verb = stack.pop()
        verbs.append(verb)
        stack.extend(child for child in verb.children if child.dep_ == "conj" and child.pos_ in _VERBAL)
    heads = {_get_report_predicate(verb) for verb in verbs}
    return tuple(sorted((head.idx, head.idx + len(head.text)) for head in heads))


def get_report_verb_disagreement(clause, start, end, *, report_verb_pattern=None):
    """Return why the parse does not confirm clause[start:end] as the matrix report verb.

    None means the parse agrees with the rules. start is None when the rules
    chose no matrix verb. No token can then be compared, so that is never an
    agreement: it is NO_RULES_VERB. Asking the parse whether such a clause is
    verbless would let its part-of-speech decide, and en_core_web_sm tags
    report verbs such as "figures", "bets" and "posits" as nouns. The rules
    read clause as a comment clause ("as the clerk claimed") with
    its lead removed. Without "as", "the people called the Hands believed"
    reads as subject, verb and object, so a token outside report_verb_pattern
    must also be the matrix verb of the "as " reading.
    Otherwise the reason is DISAGREE, NO_PARSE_VERB, NO_RULES_VERB or
    PARSER_UNAVAILABLE.
    """
    if _ensure_parser() is None:
        return PARSER_UNAVAILABLE
    if start is None:
        return NO_RULES_VERB
    reason = _get_token_disagreement(clause, start, end)
    if reason or (report_verb_pattern is not None and report_verb_pattern.fullmatch(clause[start:end].strip())):
        return reason
    return _get_token_disagreement("as " + clause, start + 3, end + 3)


def _get_token_disagreement(clause, start, end):
    """Compare the rules' verb at clause[start:end] with one parse of clause."""
    text, offsets = _collapse_space(clause)
    spans = _get_matrix_verb_spans(text)
    if not spans:
        return NO_PARSE_VERB
    # The rules' verb is one word; compare the parse token that covers it.
    word = re.search(r"\S+", clause[start:end])
    if word is None:
        return DISAGREE
    first = start + word.start()
    try:
        position = offsets.index(first)
    except ValueError:
        return DISAGREE
    return None if any(head_start <= position < head_end for head_start, head_end in spans) else DISAGREE
