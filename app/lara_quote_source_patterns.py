"""Patterns for recordings, devices, handoffs and reports that lead into a quotation.

Part of the roxy_quote_source_evidence split (#4403).
"""

import re
from lazy_regex import lazy_compile

from roxy_quote_vocabulary import (
    _COMMA_ADJUNCT_RE,
    _CONJUNCT_ADVERB,
    _DEGREE_MODIFIER,
    _DEPICTION_LANDMARK_NP,
    _DEVICE_LABEL_NOUN_PAT,
    _DURATION,
    _ELLIPTIC_ORDINAL_NP,
    _EVIDENCE_WORD_PAT,
    _LISTENER_DIRECT_VP_PAT,
    _LISTENER_POSTURE_VP_PAT,
    _LY_MODIFIER,
    _MODAL_FUTURE_PAT,
    _OBSERVER_INACTION_VERB_PAT,
    _OBSERVER_NEG_AUX_PAT,
    _OTHER_PLAYBACK_VERB_PAT,
    _PLAYBACK_MODAL_PAT,
    _PLAYBACK_QUOTE_NP,
    _PLAY_VERB_PAT,
    _PRED_ADVERB_PAT,
    _QUOTED_NAME_REFERENCE,
    _QUOTE_CONTENT_NP,
    _ROLE_EVENT_NP,
    _SHUTDOWN_MANNER,
    _SOURCE_ARGUMENT,
    _SOURCE_TAG_VERBS,
    _STRICT_PLAYBACK_VERB_PAT,
    _TAG_ADVERBIAL_PHRASE,
    _UPCOMING_QUOTE_HEAD,
)

_MEDIATED_HUMAN_RECIPIENTS = frozenset({
    "listener", "reader", "viewer",
})
_POSSESSIVE_PRONOUNS = frozenset({"my", "our", "your", "his", "her", "their"})
_PHYSICAL_BODY_TARGETS = frozenset({
    "chest", "ear", "ears", "eye", "eyes", "face", "faces", "hand", "hands",
})
_PHYSICAL_FIXTURE_TARGETS = frozenset({
    "camera", "lamp", "lens", "light", "sun", "window",
})
_LOCAL_HUMAN_REFLEXIVE_RE = lazy_compile(
    rf"\b(?P<term>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}})\s+(?:himself|herself)\b",
    re.IGNORECASE,
)
_PHYSICAL_VOCAL_VERBS = frozenset({
    "answered", "answers", "begged", "begs", "cried", "cries",
    "exclaimed", "exclaims", "faltered", "falters", "interrupted",
    "interrupts", "murmured", "murmurs", "muttered", "mutters",
    "pleaded", "pleads", "protested", "protests", "rejoined", "rejoins",
    "replied", "replies", "responded", "responds", "retorted", "retorts",
    "shouted", "shouts", "stammered", "stammers", "whispered", "whispers",
})
_HUMAN_VOICE_MANNER_RE = lazy_compile(
    r"(?:\b(?:aloud|out[ \t]+loud)\b|"
    r"\bin[ \t]+(?:(?:a|an|the|his|her|their|my|our|your)[ \t]+)?"
    r"(?:[^\W\d_][\w’'-]*[ \t]+){0,2}(?:voice|whisper|tone|murmur)\b|"
    r"\bunder[ \t]+(?:his|her|their|my|our|your)[ \t]+breath\b)",
    re.IGNORECASE,
)
_PRINTED_REPORTING_VERBS = (
    rf"(?:{_SOURCE_TAG_VERBS}|"
    r"read|reads|stated|states|warned|warns|announced|announces|"
    r"noted|notes|proclaimed|proclaims)"
)
_PRINTED_CLAUSE_VERB_RE = lazy_compile(
    rf"\b(?P<verb>{_PRINTED_REPORTING_VERBS}|held|holds|showed|shows|bore|bears)\b",
    re.IGNORECASE,
)
_PRINTED_NON_ACTION_VERB_RE = lazy_compile(rf"^{_PRINTED_REPORTING_VERBS}$", re.IGNORECASE)
_DEVICE_LOCATION_MODIFIERS = frozenset({
    "booth", "ceiling", "corner", "corridor", "desk", "door", "hallway",
    "mounted", "overhead", "portable", "wall",
})
_UPCOMING_QUOTE_HEAD_RE = lazy_compile(rf"\b{_UPCOMING_QUOTE_HEAD}\b", re.IGNORECASE)
_ORIGIN_VERB_CLAUSE_PAT = (
    rf"{_PRED_ADVERB_PAT}"
    r"(?:(?:will|shall|would|can|could|may|might|"
    rf"(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}(?:(?:about|going|set|ready)\s+)?to)\s+{_PRED_ADVERB_PAT})?"
    rf"(?:comes?|came|come|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}coming|"
    r"issues?|issued|originates?|originated|"
    rf"plays?|played|play|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}playing|"
    rf"replays?|replayed|replay|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}replaying|"
    rf"streams?|streamed|stream|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}streaming|"
    rf"broadcasts?|broadcast|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}broadcasting|"
    rf"sounds?|sounded|sound|(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}sounding|"
    r"emerges?|emerged|emerge|arrives?|arrived|arrive)"
    r"\s+(?:from|over|through)\s+(?P<source>.+)$"
)
_MEDIA_ORIGIN_RE = lazy_compile(
    rf"(?:\b{_QUOTE_CONTENT_NP}|^(?:the|this)\s+{_UPCOMING_QUOTE_HEAD}(?=\s+comes?\s+from\b))"
    rf"\s+{_ORIGIN_VERB_CLAUSE_PAT}",
    re.IGNORECASE,
)
_ELLIPTIC_MEDIA_ORIGIN_RE = lazy_compile(
    rf"\b{_ELLIPTIC_ORDINAL_NP}\s+{_ORIGIN_VERB_CLAUSE_PAT}",
    re.IGNORECASE,
)
_MEDIA_SURFACE_RE = lazy_compile(
    rf"\b{_QUOTE_CONTENT_NP}\s+{_PRED_ADVERB_PAT}"
    r"(?:(?:will|shall|would|can|could|may|might|"
    rf"(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}(?:(?:about|going|set|ready)\s+)?to)\s+{_PRED_ADVERB_PAT})?"
    r"(?:appears?|appeared|appear|flashes?|flashed|flash|scrolls?|scrolled|scroll|"
    rf"(?:is|was|will\s+{_PRED_ADVERB_PAT}be)\s+{_PRED_ADVERB_PAT}(?:shown|displayed|projected|printed|written))"
    r"\s+(?:on|from|by|over|through|across|in)\s+(?P<source>.+)$",
    re.IGNORECASE,
)
_STRICT_PLAYBACK_PARTICIPLE_PAT = (
    r"(?:played(?:\s+back)?|replayed|broadcast|transmitted|relayed|"
    r"emitted|output|projected|displayed|flashed|scrolled|printed|looped)"
)
_PASSIVE_AUX_PAT = (
    rf"(?:(?:will|shall|would|can|could|may|might|must)\s+{_PRED_ADVERB_PAT}be|"
    rf"(?:is|was|are|were)(?:\s+{_PRED_ADVERB_PAT}being)?|"
    rf"(?:is|was|are|were)\s+{_PRED_ADVERB_PAT}(?:(?:about|going|set|ready)\s+)?to\s+{_PRED_ADVERB_PAT}be|"
    r"gets?|got)"
)
_DELIVERY_PASSIVE_PARTICIPLE_PAT = (
    r"(?:delivered|announced|presented|shown|read(?:\s+(?:out|aloud))?|"
    r"spoken|asked|posed|issued|heard|voiced|uttered|"
    rf"{_STRICT_PLAYBACK_PARTICIPLE_PAT})"
)
_DELIVERY_PASSIVE_SOURCE_RE = lazy_compile(
    rf"\b{_PLAYBACK_QUOTE_NP}\s+{_PRED_ADVERB_PAT}{_PASSIVE_AUX_PAT}\s+{_PRED_ADVERB_PAT}"
    rf"{_DELIVERY_PASSIVE_PARTICIPLE_PAT}(?:\s+{_LY_MODIFIER})?\s+"
    r"(?:by|from|over|through|on)\s+(?P<source>.+)$",
    re.IGNORECASE,
)
_ELLIPTIC_DELIVERY_PASSIVE_SOURCE_RE = lazy_compile(
    rf"\b{_ELLIPTIC_ORDINAL_NP}\s+{_PRED_ADVERB_PAT}{_PASSIVE_AUX_PAT}\s+{_PRED_ADVERB_PAT}"
    rf"{_DELIVERY_PASSIVE_PARTICIPLE_PAT}(?:\s+{_LY_MODIFIER})?\s+"
    r"(?:by|from|over|through|on)\s+(?P<source>.+)$",
    re.IGNORECASE,
)
# `.+` after `\s+`: it starts at the first word of the line, not at each space of a
# long run. A run at the end of the text leaves its last space (#3807).
_REST_OF_LINE = r"(?:\S.*|.)"
# A line has one place where `before` can start, and a run of spaces has one place where
# `before` can end. The text never starts with a space: the caller strips it (#3807).
_RELATIVE_SOURCE_CLAUSE_RE = lazy_compile(
    r"(?m:^)(?P<before>.+?)(?:,\s*|(?<!\s)\s+)"
    r"(?P<prep>from|by|over|through|on|in)\s+(?P<rel>which|whom)\s+"
    rf"(?P<body>{_REST_OF_LINE})$",
    re.IGNORECASE,
)
_RELATIVE_SOURCE_BODY_RE = lazy_compile(
    rf"^(?:{_PLAYBACK_QUOTE_NP}\s+{_PRED_ADVERB_PAT}"
    rf"(?:{_PASSIVE_AUX_PAT}\s+{_PRED_ADVERB_PAT}{_DELIVERY_PASSIVE_PARTICIPLE_PAT}|"
    r"(?:(?:will|shall|would|can|could|may|might|is\s+about\s+to|is\s+going\s+to)\s+)?"
    r"(?:comes?|came|come|(?:is|was|are|were)\s+coming|"
    r"plays?|played|play|(?:is|was|are|were)\s+playing|"
    r"replays?|replayed|replay|streams?|streamed|stream|"
    r"broadcasts?|broadcast|sounds?|sounded|sound|"
    r"issues?|issued|originates?|originated|appears?|appeared|appear|"
    r"flashes?|flashed|scrolls?|scrolled))"
    rf"|(?:we|you|they|he|she|i|everyone|everybody|the\s+{_EVIDENCE_WORD_PAT})\s+"
    r"(?:(?:will|shall|can|could|may|might)\s+)?(?:hear|hears|heard|listen\s+to|read|reads|see|sees)\s+"
    rf"{_PLAYBACK_QUOTE_NP})\b",
    re.IGNORECASE,
)
_RELATIVE_SUBJECT_PREFIX_RE = lazy_compile(
    r"^(?P<before>.+?)(?:,\s*|\s+)(?P<rel>which|who|that)(?P<after_rel>.*)$",
    re.IGNORECASE,
)
_PLAYBACK_PASSIVE_RE = lazy_compile(
    rf"\b{_PLAYBACK_QUOTE_NP}\s+{_PRED_ADVERB_PAT}"
    rf"(?:is|was|will\s+{_PRED_ADVERB_PAT}be|is\s+{_PRED_ADVERB_PAT}being|was\s+{_PRED_ADVERB_PAT}being|gets|got)\s+"
    rf"{_PRED_ADVERB_PAT}{_STRICT_PLAYBACK_PARTICIPLE_PAT}\b",
    re.IGNORECASE,
)
_PLAYBACK_RELATIVE_RE = lazy_compile(
    r"\b(?:wait(?:s|ed|ing)?\s+for|listen(?:s|ed|ing)?\s+to|hears?|heard|hearing|"
    r"expect(?:s|ed|ing)?|await(?:s|ed|ing)?|watch(?:es|ed|ing)?|read(?:s|ing)?)\s+"
    rf"{_PLAYBACK_QUOTE_NP}\s+(?:(?:that|which)\s+)?"
    rf"(?:(?P<actor>{_SOURCE_ARGUMENT})\s+{_PLAYBACK_MODAL_PAT}\b{_STRICT_PLAYBACK_VERB_PAT}\b"
    rf"|{_STRICT_PLAYBACK_PARTICIPLE_PAT}\s+(?:by|from|on|over|through)\b)",
    re.IGNORECASE,
)
_ELLIPTIC_PLAYBACK_ACTIVE_RE = lazy_compile(
    rf"(?P<verb_phrase>{_PLAYBACK_MODAL_PAT}\b"
    rf"(?:{_PLAY_VERB_PAT}\s+back|(?P<play>{_PLAY_VERB_PAT})|{_OTHER_PLAYBACK_VERB_PAT}))\s+"
    rf"(?:{_ELLIPTIC_ORDINAL_NP}|(?P<recipient>{_SOURCE_ARGUMENT})\s+{_ELLIPTIC_ORDINAL_NP})"
    rf"(?(play)(?:(?:\s+{_LY_MODIFIER})*\s+back(?:\s+{_LY_MODIFIER})*)?)"
    r"(?=$|[,;]|\s+(?:for|to|into|over|on|from|at|in|by|while|as|so|before|beside|near|until|with|out|through|live|and\s+also)\b)",
    re.IGNORECASE,
)
_PICTURED_QUOTE = lazy_compile(
    r"(?:\bit|\b(?:the|this|that|a|an)\s+(?:comic|cartoon|panel|poster|picture|"
    r"portrait|drawing|painting|illustration|mural|strip|page|board|sign|screen|"
    r"display|card))\s+"
    rf"(?:depicts?|portrays?|illustrates?|shows?)\s+{_SOURCE_ARGUMENT}\s+with\s+"
    rf"{_PLAYBACK_QUOTE_NP}\s+in\s+(?:a|the)\s+"
    r"(?:(?:speech|word|dialogue)\s+)?(?:bubble|balloon|caption)\b",
    re.IGNORECASE,
)
_HEARER_FOR_ADJUNCT_RE = lazy_compile(
    rf"(?:,|(?<!\s))\s+for\s+{_SOURCE_ARGUMENT}\s+to\s+(?:hear|listen(?:\s+to)?|read|see|watch)$",
    re.IGNORECASE,
)
_LISTENER_CLAUSE_SPLIT_RE = lazy_compile(
    r",?\s*\b(?:while|whereas|although|though|even\s+though|but|yet|however)\b\s*"
    r"|,\s*\b(?:and|as|so)\b\s*",
    re.IGNORECASE,
)
_PURE_LISTENER_ACTION_RE = lazy_compile(
    r"^(?:(?:then|now|meanwhile|still|also)\s*,?\s*)?"
    r"(?:(?:the|a|an|this|that|these|those|our|my|his|her|their|both|all|each|every)\s+)?"
    rf"(?:{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,4}}"
    rf"(?:\s+and\s+(?:(?:the|a|an|this|that|our|my|his|her|their)\s+)?{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,3}})?)\s+"
    rf"(?:(?:{_LY_MODIFIER}|also|still|just|only|merely|nearby|there|here|both|all)\s+)*"
    rf"(?:{_LISTENER_DIRECT_VP_PAT}|{_LISTENER_POSTURE_VP_PAT})",
    re.IGNORECASE,
)
_OBSERVER_NEGATED_INACTION_RE = lazy_compile(
    r"^(?:(?:then|now|meanwhile|still|also)\s*,?\s*)?"
    r"(?:(?:the|a|an|this|that|these|those|our|my|his|her|their|both|all|each|every)\s+)?"
    rf"(?:{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,4}}"
    rf"(?:\s+and\s+(?:(?:the|a|an|this|that|our|my|his|her|their)\s+)?{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,3}})?)\s+"
    rf"(?:(?:{_LY_MODIFIER}|also|still|just|only|merely|nearby|there|here|both|all)\s+)*"
    rf"{_OBSERVER_NEG_AUX_PAT}\s+"
    rf"(?:(?:{_LY_MODIFIER}|even|so\s+much\s+as)\s+)?"
    rf"{_OBSERVER_INACTION_VERB_PAT}\b",
    re.IGNORECASE,
)

_FACTUAL_SUBORDINATE_CONJS = frozenset({
    "although", "though", "even though", "while", "whereas",
    "because", "since", "when", "as",
})
_SUBJECT_NEGATION_RE = lazy_compile(
    r"\b(?:not|never|no\s+longer|neither|nor|"
    r"won['’]t|wouldn['’]t|can['’]t|cannot|couldn['’]t|"
    r"doesn['’]t|don['’]t|didn['’]t|isn['’]t|wasn['’]t|aren['’]t|weren['’]t|"
    r"fails?\s+to|failed\s+to|refuses?\s+to|refused\s+to)\b",
    re.IGNORECASE,
)
_SHUTDOWN_VERB = r"(?:silence[sd]?|mute[sd]?|unplug(?:s|ged)?|disconnect(?:s|ed)?|stop(?:s|ped)?)"
_POWER_VERB = r"(?:switch(?:es|ed)?|turn(?:s|ed)?|shut[s]?|power(?:s|ed)?)"
# Long runs of spaces in the patterns below (#3926). `.+?` before a gap can stop at each
# space of a run, but the first one settles what follows the run. After `\s+`, an operand
# starts at the first word: only a run with no word after it leaves a space for the operand.
# Use these patterns with `fullmatch` only: a search can start inside a run and then finds less.
_TO_GAP = r"(?:(?<!\s)|(?<=\A.))"
_WORDS_TO_GAP = r"(?:\S.*?(?<!\s)|[^\S\n](?=\n*\s\S))"
_SHUTDOWN_PASSIVE = lazy_compile(
    rf"(?P<target>.+?)(?:{_TO_GAP}\s+(?:is|was|got|(?:has|had)\s+{_SHUTDOWN_MANNER}been)\s*|['’]s\s+(?:{_SHUTDOWN_MANNER}been\s*)?)"
    rf"{_SHUTDOWN_MANNER}(?:silenced|muted|unplugged|disconnected|stopped|(?:switched|turned|shut|powered)\s+off)", re.I,
)
_SHUTDOWN_ACTIVE = lazy_compile(
    rf"(?P<actor>.+?){_TO_GAP}\s+(?:(?:has|had)\s+)?{_SHUTDOWN_MANNER}(?:{_SHUTDOWN_VERB}\s+(?P<object>{_REST_OF_LINE})"
    rf"|{_POWER_VERB}\s+(?:off\s+(?P<after>{_REST_OF_LINE})|(?P<before>\S.*|[^\S\n](?=\n*\s\S))(?:\n\s*|\s)off))", re.I,
)
_DEVICE_STOPPED = lazy_compile(
    rf"(?P<target>.+?){_TO_GAP}\s+(?:(?:has|had)\s+)?{_SHUTDOWN_MANNER}(?:stopped|stops)(?:\s+playing)?", re.I,
)
_SPEAKING_STEP = lazy_compile(rf"(?P<actor>.+?){_TO_GAP}\s+(?:stepped|steps?)\s+forward\s+to\s+speak", re.I)
# A room modifier can distinguish devices with the same head noun.
_DEVICE_ROOMS = frozenset({"attic", "cellar", "corridor", "foyer", "gallery", "kitchen", "library", "lobby"})
_DEVICE_PLACE = rf"{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,2}}"
_DEVICE_IN_PLACE = lazy_compile(rf"(?P<device>.+?){_TO_GAP}\s+in\s+the\s+(?P<place>{_DEVICE_PLACE})", re.I)
# Prefer the shortest complete origin before the directional phrase.
# "back into" starts the direction, whereas "back room into" finishes the room.
_DEVICE_ORIGIN = _DEVICE_PLACE + "?"
_DEVICE_TRANSPORT = r"(?:moved|carried|wheeled|rolled|transported|transferred|relocated|brought)"
_DEVICE_MOVE = lazy_compile(
    rf"(?:(?P<subject>.+?){_TO_GAP}\s+(?:is|was|has\s+been|had\s+been)\s+(?:{_DEVICE_TRANSPORT}|taken)|"
    rf"(?P<agent>.+?){_TO_GAP}\s+(?:{_DEVICE_TRANSPORT}|moves?|carr(?:y|ies)|wheels?|rolls?|transports?|"
    rf"transfers?|relocates?|brings?|takes?|took)\s+(?P<object>{_WORDS_TO_GAP}))"
    rf"\s+(?:from\s+the\s+(?P<origin>{_DEVICE_ORIGIN})\s+)?(?:back\s+)?(?:into|to)\s+the\s+(?P<place>{_DEVICE_PLACE})",
    re.I,
)
# The same device starting again restores its binding after a shutdown.
_RESTART_AUXILIARY = (
    r"(?:(?P<modal>may|might|could|would|will|can|should)\s+"
    r"(?:(?P<modal_negative>not|never)\s+)?(?:(?P<perfect>have)\s+)?|"
    r"(?P<negative>never|(?:did|does|has|had)\s+not|(?:did|does|has|had|could|would|should)n['’]t|"
    r"cannot|can['’]t|won['’]t)\s+(?:have\s+)?|(?P<asserted_aux>does|did|has|had)\s+)?"
)
_DEVICE_RESUMED = lazy_compile(
    rf"(?P<target>.+?){_TO_GAP}\s+{_RESTART_AUXILIARY}{_SHUTDOWN_MANNER}"
    r"(?:(?:resume[sd]?|start(?:s|ed)?|began|begins?|begun)\s+"
    r"(?:(?:playing|to\s+play)(?:\s+again)?|again)|(?:came|comes?)\s+back\s+on|"
    r"(?:was|is|(?P<nonfinite>be|been))\s+(?:(?P<passive_negative>not|never)\s+)?"
    r"(?:unmuted|restarted|brought\s+back\s+online(?:\s+when\s+it\s+was\s+(?:switched|turned)\s+back\s+on)?|"
    r"(?:switched|turned)\s+on\s+again|switched\s+back\s+on|turned\s+back\s+on))", re.I,
)
_DEVICE_RESTART_ACTIVE = lazy_compile(
    rf"(?P<actor>.+?){_TO_GAP}\s+{_RESTART_AUXILIARY}{_SHUTDOWN_MANNER}(?:(?:unmute[sd]?|restart(?:ed|s)?)\s+(?P<object>{_REST_OF_LINE})"
    rf"|(?:switch(?:ed|es)?|turn(?:ed|s)?)\s+(?:(?P<before>{_WORDS_TO_GAP})\s+back\s+on|back\s+on\s+(?P<after>{_REST_OF_LINE})))", re.I,
)
# A stated intention to speak is only prospective. Its actor can still
# withdraw it: silence, a negated speech act or a change of mind.
_SPEECH_WITHDRAWAL_RE = lazy_compile(
    r"\b(?:(?:decided|decides|chose|chooses|resolved|preferred|opted|elected)\s+(?:to\s+)?)?(?:"
    r"(?:stay(?:ed|s)?|remain(?:ed|s)?|kept|keeps?|fell|falls?|went|goes|sat|sits?|stood|stands?|was|is)\s+"
    r"(?:silent|quiet|mute|wordless|speechless)|"
    r"(?:chose|chooses|preferred|prefers)\s+silence|(?:said|says|asked|asks)\s+nothing|"
    r"(?:held|holds?)\s+(?:her|his|their)\s+tongue|"
    r"(?:changed|changes)\s+(?:her|his|their)\s+mind|(?:thought|thinks)\s+better\s+of\s+it|"
    r"withdrew|withdraws|stepped\s+back|steps\s+back|sat\s+(?:back\s+)?down|"
    r"(?:did\s+not|didn['’]t|does\s+not|doesn['’]t|never|would\s+not|wouldn['’]t)\s+(?:speak|ask|say|talk|pose)|"
    r"not\s+to\s+(?:speak|ask)|against\s+(?:speaking|asking|it)"
    r")\b", re.I,
)
# Restart wording the transition parser could not attach to a device.
_RESTART_WORDING_RE = lazy_compile(
    r"\b(?:resum(?:ed|es)|restart(?:ed|s)|unmut(?:ed|es)|(?:came|comes)\s+back\s+on|"
    r"(?:switched|switches|turned|turns|put|puts)\s+(?:[\w'’-]+\s+){0,3}back\s+on\b|"
    r"(?:started|starts|began|begins)\s+(?:playing|again|to\s+play))", re.I,
)
_RESUMED_PERSONAL_ACTIVITY_RE = lazy_compile(
    r"(?P<actor>.+?) (?:resumed|resumes) (?:his|her|their) (?:shift|work|duties|rounds|break|meal|knitting|sewing)", re.I,
)
# A fronted time adverbial does not change the clause's subject.
_FRONTED_TIME_RE = lazy_compile(
    r"^(?:(?:a|one)\s+(?:moment|second|minute|while)\s+later|moments?\s+later|seconds?\s+later|"
    r"later|then|soon|afterwards?|suddenly|finally|again|at\s+once|immediately|eventually)\s*,?\s+", re.I,
)
_WITHDRAWAL_SUBJECT_SPLIT_RE = lazy_compile(r"[,;]|\b(?:and|but|then|yet|so|however)\b", re.I)
_HANDOFF_VERB_RE = lazy_compile(r"\b(?:(?:takes?|took|taking|taken)\s+over|interrupt(?:s|ed|ing)?)\b", re.I)
# A named object or predecessor belongs to the handoff only when the following
# delivery identifies the utterance, e.g. "interrupted the host to ask the next question".
_HANDOFF_BEFORE_DELIVERY_RE = lazy_compile(
    rf"(?:(?:(?:did|does|do)\s+)?{_SHUTDOWN_MANNER}(?:(?:takes?|took)\s+over|interrupt(?:s|ed)?)|"
    rf"(?:has|have|had)\s+{_SHUTDOWN_MANNER}(?:taken\s+over|interrupted))"
    rf"(?:\s+(?:from\s+)?{_SOURCE_ARGUMENT})?", re.I,
)
_COMPLETED_DELIVERY_LEAD_RE = lazy_compile(
    rf"(?:(?:has|have|had)\s+)?{_SHUTDOWN_MANNER}(?:managed|manages?|proceeded|proceeds?|went on|goes on)", re.I,
)


_LOCAL_NEG_IN_CLAUSE_RE = lazy_compile(
    r"\b(?:not|never|without|no\s+longer|neither|nor|"
    r"won['’]t|wouldn['’]t|can['’]t|cannot|couldn['’]t|"
    r"doesn['’]t|don['’]t|didn['’]t|isn['’]t|wasn['’]t|aren['’]t|weren['’]t|"
    r"avoids?|avoided|avoiding|refrains?\s+from|refrained\s+from|"
    r"fails?\s+to|failed\s+to|refuses?\s+to|refused\s+to)\b",
    re.IGNORECASE,
)


# A lone intransitive activity gives the following pronoun a single subject.
# Restrict the predicate so an object, relative clause or location suffix
# cannot silently become part of that subject.
_DEVICE_ACTIVITY = lazy_compile(
    rf"(?P<target>.+?)\s+{_SHUTDOWN_MANNER}(?:[a-z]+ed|hums?|crackles?|"
    r"flickers?|buzz(?:es)?|rattles?|hiss(?:es)?|blinks?|"
    r"beeps?|clicks?|rang|fell silent|went quiet)(?:\s+again)?", re.I)
_DISTINCT_DEVICE_WORDS = frozenset({"another", "different", "second", "new", "separate"})
_OTHER_DEVICE_MENTION = lazy_compile(r"(?:another|a (?:second|different|separate|new))\s+", re.I)
_DEVICE_STATIONARY_PLACE = lazy_compile(
    rf"(?:(?:stood|stayed|remained|was|sat)\s+)?in the (?P<place>{_DEVICE_PLACE})", re.I)

_LEADING_CONJUNCT_ADVERB_RE = lazy_compile(rf"^(?:{_CONJUNCT_ADVERB}\s+)+", re.I)
_QUOTE_CONTENT_NP_START_RE = lazy_compile(rf"^{_QUOTE_CONTENT_NP}\b", re.IGNORECASE)
_TRAILING_CONCESSION_RE = lazy_compile(
    rf"(?:,|(?<!\s))\s+\b(?P<conj>although|though|even\s+though)\b\s+(?P<tail>{_REST_OF_LINE})$",
    re.IGNORECASE,
)
_TRAILING_COORD_RE = lazy_compile(
    rf"(?:(?:,|(?<!\s))\s+\b(?P<conj>while|as|and)\b|,\s*then)\s+(?P<tail>{_REST_OF_LINE})$",
    re.IGNORECASE,
)

_SCHEDULED_DELIVERY_RE = lazy_compile(rf"(?:{_MODAL_FUTURE_PAT}|to)\b", re.I)

_LEADING_COMMA_ADJUNCT_RE = lazy_compile(rf"^{_COMMA_ADJUNCT_RE.pattern}\s*")


_PERSONAL_GESTURE_RE = lazy_compile(
    rf"^(?P<subject>(?:{_EVIDENCE_WORD_PAT}\s+){{0,5}}{_EVIDENCE_WORD_PAT})\s+"
    r"(?:raised|lifted|lowered|nodded|shook|bowed|tipped)\s+"
    r"(?P<possessive>her|his|their)\s+(?:hands?|arms?|head|cap|hat)$", re.I,
)


# A gendered predicate noun says which third-person pronoun fits its subject.
_GENDER_PREDICATE_RE = lazy_compile(
    rf"^(?P<subject>(?:{_EVIDENCE_WORD_PAT}\s+){{0,5}}{_EVIDENCE_WORD_PAT})\s+(?:is|was)\s+"
    r"(?:the\s+only|the|an?|one)\s+(?:[a-z]+\s+)?(?P<noun>woman|girl|lady|man|boy|gentleman)\b(?![\'’-]).*$", re.I,
)


_PERSONAL_ACTION_OBJECT_RE = lazy_compile(
    rf"(?:he|she|they) (?:greeted|thanked|addressed|met|called|"
    rf"(?:nodded|waved|gestured|pointed|smiled|spoke|bowed) (?:to|at)) "
    rf"(?P<object>{_EVIDENCE_WORD_PAT}(?: {_EVIDENCE_WORD_PAT}){{0,4}}?)"
    rf"(?: (?:at|by|near|in) the {_EVIDENCE_WORD_PAT})?", re.I,
)


_SOURCE_CONTRAST_RE = lazy_compile(r"(?:,\s*|(?<!\s)\s+|)\b(?:but|however|whereas|yet)\b\s*|,\s+\bso\b\s+", re.I)


_EVENT_RETRACTION_RE = lazy_compile(
    r"(?:none of (?:it|that|this) (?:really |actually )?happened|"
    r"(?:it|that|this) (?:never (?:really |actually )?happened|did(?: not|n['’]t) (?:really |actually )?happen)|"
    r"(?:it|that|this) was (?:all |only |just )*(?:a dream|imagined))", re.I,
)
_DEVICE_LABEL_DESCRIPTION = lazy_compile(
    rf"its {_DEVICE_LABEL_NOUN_PAT} (?:reads|is|was) {_QUOTED_NAME_REFERENCE.pattern}", re.I,
)


_ROLE_REPORT_LEAD_ADV_RE = lazy_compile(
    r"^(?:(?:then|now|instead|next|finally|meanwhile)\s*,?\s*)+",
    re.IGNORECASE,
)
_ROLE_REPORT_COMPETING_SPEECH_RE = lazy_compile(
    rf"\b(?:{_SOURCE_TAG_VERBS}|ask|asks|asked|asking|say|says|said|saying|"
    r"speak|speaks|spoke|speaking|tell|tells|told|telling|"
    r"pose|poses|posed|utter|utters|uttered|voice|voices|voiced|"
    r"interject|interjects|interjected|chime\s+in|cut\s+in|break\s+in|pipe\s+up|"
    r"read\s+aloud|reads\s+aloud|read\s+out|reads\s+out)\b",
    re.IGNORECASE,
)
_ROLE_REPORT_QUOTE_NP = (
    rf"(?:(?:the|this)\s+(?:(?:next|following|upcoming)\s+)?(?:spoken\s+)?{_UPCOMING_QUOTE_HEAD}"
    rf"|(?:his|her|their)\s+own\s+{_UPCOMING_QUOTE_HEAD}"
    rf"|what\s+follows|it)"
)
_ROLE_REPORT_PERSONAL_PAT = (
    r"(?:(?:live\s+)?(?:in\s+person|face[- ]to[- ]face)|herself|himself|themselves|personally)"
)
_ROLE_REPORT_SUBJECT = (
    rf"(?P<subject>{_EVIDENCE_WORD_PAT}(?:\s+{_EVIDENCE_WORD_PAT}){{0,7}}?)"
    rf"(?:\s+(?:in|inside|within)\s+(?P<location>{_DEPICTION_LANDMARK_NP}))?"
)
_ROLE_REPORT_SPEAKER_RE = lazy_compile(
    rf"{_ROLE_REPORT_SUBJECT}"
    rf"(?:\s+(?P<outside>(?:outside|beside|near|in\s+front\s+of|across\s+from)\s+{_DEPICTION_LANDMARK_NP}))?",
    re.I,
)
_ROLE_PREDICATE_MODIFIER_RE = lazy_compile(
    rf"(?<!\S)(?:for\s+{_DURATION}|{_TAG_ADVERBIAL_PHRASE}|{_CONJUNCT_ADVERB}|{_DEGREE_MODIFIER})\Z", re.I,
)
_ROLE_REPORT_ADJUNCT = (
    rf"(?:during\s+{_ROLE_EVENT_NP}|without\s+(?:pausing|hesitation)"
    r"|with\s+(?:(?:great|obvious)\s+)?(?:care|delight))"
)
_ROLE_REPORT_ADJUNCT_RE = lazy_compile(rf"(?<!\S){_ROLE_REPORT_ADJUNCT}\Z", re.I)
_ROLE_REPORT_PREDICATE_RE = lazy_compile(
    r"(?<!\S)"
    r"(?:(?P<pre_personal>herself|himself|themselves)\s+)?"
    r"(?:(?P<modal>will|shall)\s+)?"
    r"(?:(?P<mid_personal>personally)\s+)?"
    r"(?:asks?|asked|poses?|posed|says?|said|speaks?|spoke|voices?|voiced)\s+"
    rf"(?:(?P<addressee>me|us|him|her|them)\s+)?{_ROLE_REPORT_QUOTE_NP}"
    r"(?:\s+to\s+(?:me|us|him|her|them))?"
    rf"(?:(?:,?\s+)(?P<personal>{_ROLE_REPORT_PERSONAL_PAT})"
    rf"(?:\s+{_ROLE_REPORT_PERSONAL_PAT})?)?"
    rf"(?:\s+(?P<adjunct>{_ROLE_REPORT_ADJUNCT}))?\Z",
    re.IGNORECASE,
)


_ROLE_REPORT_ACTIVITY_RE = lazy_compile(
    rf"(?:{_DEGREE_MODIFIER}\s+)*"
    rf"(?:(?:pointing|looking|gesturing|nodding|waving)\s+(?:at|to|towards?)|[^\W\d_]+ing)\s+"
    rf"{_DEPICTION_LANDMARK_NP}"
    rf"(?:\s+(?:at|beside|behind|in|inside|within|under|on|near)\s+{_DEPICTION_LANDMARK_NP}){{0,3}}"
    rf"(?:\s+{_LY_MODIFIER})*",
    re.I,
)


# A directed gesture takes a landmark as its object. Location modifiers
# inside that object do not locate the subject of a coordinated report.
_ROLE_DIRECTED_GESTURE_RE = lazy_compile(
    rf"{_ROLE_REPORT_SUBJECT}\s+(?:point(?:s|ed)?|gestur(?:e|es|ed)|"
    rf"look(?:s|ed)?|nod(?:s|ded)?|wav(?:e|es|ed))\s+(?:at|to|towards?)\s+"
    rf"{_DEPICTION_LANDMARK_NP}(?:\s+(?:in|inside|within|on)\s+{_DEPICTION_LANDMARK_NP})*",
    re.I,
)


_ROLE_OBJECT_LOCATION_RE = lazy_compile(rf"\b(?:in|inside|within)\s+(?P<landmark>{_DEPICTION_LANDMARK_NP})$", re.I)
