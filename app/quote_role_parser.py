"""Dependency-parse check on Auto's matrix reporting verb (#2625).

Auto settles a quote's role in Step 1 without the model only when its
hand-written rules and this parse choose the same matrix reporting verb.
Anything else leaves the quote role to the Step 1 model, as main does. The parser is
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
                      "verb of a reporting clause is left to the Step 1 model; only asides settled by their "
                      "opening words (\"according to\", \"while\", \"as soon as\") are still decided.", flush=True)
            # Whether the parse gate can run decides which lines Auto leaves
            # to the Step 1 model, so the diagnostics log records it on first use (#2729).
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


# #2759: how en_core_web_sm attaches a quoted term to the noun it modifies.
# "the infamous 'Hell' mode" gives Hell nmod, "an angry 'No' verdict" gives nmod,
# and "the usual 'Not again' chant" gives again advmod.
_NOUN_MODIFIER_DEPS = frozenset({"amod", "compound", "nmod", "advmod", "nummod"})
# This set defines the articles. The cheap _AUTO_TERM_MODIFIER_LEAD filter
# in pass_quality must admit every member before we check the parse.
_ARTICLES = frozenset({"the", "a", "an"})


@lru_cache(maxsize=2)
def _get_lexicon(pos):
    """-> (base forms, irregular forms, suffix rules) for pos ("noun" or
    "verb") from the parser model's own lemmatizer tables, or None when they
    cannot be read."""
    try:
        from pathlib import Path
        from spacy.lookups import Lookups
        lookups = Lookups().from_disk(Path(_ensure_parser().path) / "lemmatizer" / "lookups")
        return (frozenset(lookups.get_table("lemma_index")[pos]),
                frozenset(lookups.get_table("lemma_exc")[pos]),
                tuple(tuple(rule) for rule in lookups.get_table("lemma_rules")[pos]))
    except Exception:  # noqa: BLE001 - no lexicon means no evidence about the word
        return None


def _is_listed(word, lexicon):
    """Whether word is a form listed in lexicon: a base, an irregular form, or a base plus a suffix rule."""
    bases, irregular, rules = lexicon
    word = word.lower()
    return (word in bases or word in irregular
            or any(word.endswith(old) and word[:len(word) - len(old)] + new in bases for old, new in rules))


def _can_be_verb(word):
    """Whether word is a form of a verb in the model's lexicon. True without a lexicon."""
    lexicon = _get_lexicon("verb")
    return lexicon is None or _is_listed(word, lexicon)


def _is_english_noun(word):
    """Whether word is a form of a noun in the model's lexicon. False without a lexicon."""
    lexicon = _get_lexicon("noun")
    return lexicon is not None and _is_listed(word, lexicon)


def is_quoted_noun_modifier(sentence, open_at, close_at):
    """Whether the parse reads the quote in sentence[open_at:close_at + 1] as a
    modifier of the noun after it, in "article, word, quote, noun" (#2759).

    Every condition is positive evidence from one parse of sentence or from
    the parser model's own tables:
    - the token after the closing mark is a common noun (NN or NNS) and a
      noun form in the model's lemmatizer tables, so it is an English noun
      and not an unknown word the tagger defaulted to a noun ("doucement");
    - the ROOT that noun hangs from is a verb or auxiliary;
    - the noun is not the subject of a later verb. The first token after
      the noun that is neither an adverb nor a particle, if any, is not a
      verb or auxiliary;
    - unless the noun is a singular subject of an earlier verb, the model's
      lemmatizer tables do not list it as a verb form, so it is not a verb
      read as a noun;
    - the article before the quote hangs from the noun, and the word between
      them is an adjective that also hangs from the noun ("the infamous",
      not "told the child");
    - every token in the quote hangs from the quote or from the noun, at
      least one modifies the noun, and none is a verb or auxiliary.
    False when there is no parser, the parse fails, the lemmatizer tables
    cannot be read, or the marks are not separate tokens.
    """
    nlp = _ensure_parser()
    if nlp is None:
        return False
    try:
        with _parse_lock:
            doc = nlp(sentence)
    except Exception:  # noqa: BLE001 - a failed parse is no evidence
        return False
    tokens = [token for token in doc if not token.is_space]
    marks = [i for i, token in enumerate(tokens) if token.idx in (open_at, close_at) and len(token) == 1]
    if len(marks) != 2 or marks[0] < 2 or marks[1] + 1 >= len(tokens):
        return False
    article, word = tokens[marks[0] - 2:marks[0]]
    body = tokens[marks[0] + 1:marks[1]]
    noun = tokens[marks[1] + 1]
    if noun.pos_ != "NOUN" or noun.tag_ not in ("NN", "NNS") or not _is_english_noun(noun.text):
        return False
    root = noun
    while root.head.i != root.i:
        root = root.head
    if root.pos_ not in _VERBAL:
        return False
    if noun.dep_ in ("nsubj", "nsubjpass") and noun.head.i > noun.i:
        return False
    if _can_be_verb(noun.text) and not (noun.dep_ in ("nsubj", "nsubjpass") and noun.tag_ == "NN"):
        # "We heard a faint 'Help' fade away": the parse reads the bare verb
        # after a perception verb's object as a noun. A singular subject
        # after its verb ("then came the usual 'Not again' chant") cannot be
        # a verb. A plural one can be the verb's -s form ("then came a
        # shrill 'Help' pierces").
        return False
    after = next((token for token in tokens[marks[1] + 2:] if token.pos_ not in ("ADV", "PART")), None)
    if after is not None and after.pos_ in _VERBAL:
        return False
    if (article.lower_ not in _ARTICLES or article.head.i != noun.i
            or word.head.i != noun.i or word.pos_ != "ADJ"):
        return False
    inside = {token.i for token in body}
    return (not any(token.pos_ in _VERBAL or token.head.i not in (*inside, noun.i) for token in body)
            and any(token.head.i == noun.i and token.dep_ in _NOUN_MODIFIER_DEPS for token in body))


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
