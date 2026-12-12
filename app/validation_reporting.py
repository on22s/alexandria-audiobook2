"""Shared rendering for actionable validation failures in generation logs."""

import hashlib
import json
import re


def get_text_fingerprint(text):
    """A short id for book text in a task log, which users post (#2744).

    `sha256:` and the first 12 hex digits of the SHA-256 of `str(text)` as
    UTF-8, with nothing stripped or normalised: `get_text_fingerprint("abc")`
    is `sha256:ba7816bf8f01`. To find a logged line in a local copy, hash each
    candidate the same way and compare. What each logged hash covers:

    - Training and Dataset Builder: the selected reference or sample text.
    - `source line`: the finding's `source_line`, the `text` of the frozen
      entry Step 2 or Step 3 checked. A quoted line may be stored with or
      without its outer quote marks, so try both.
    - quoted text in a finding message: everything between the message's
      first and last double quote, which for a duplicate phrase is the
      finding's `display_phrase` (see `get_log_safe_message`).
    - `rejected=`, `returned` and a speaker inside a message: the model's
      value as given, when it is not a short name (see `get_log_safe_value`).
    - Step 1 `span=`: up to 80 characters of evidence, in this order of
      preference: the unsupported characters or the expected literal word;
      the prepared source chunk from `offset`; or the start of the model's
      rejected row, which only the local response log holds. `span_chars`
      is the length of what was hashed, not of the whole missing run.
    - Step 1 `phrase=`: the duplicate phrase as the message spells it.
    - `Response:` and `JSON:`: the model's whole reply, or the payload
      extracted from it, as in the local response log.
    - an adjacent-array overlap: the repeated words, casefolded and joined
      by single spaces.

    One way to check a candidate from a shell: `python3 -c "import
    hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:12])"
    'candidate text'`.
    """
    # JSON can carry an unpaired surrogate in an invalid model field.
    raw = str(text).encode("utf-8", errors="surrogatepass")
    return "sha256:" + hashlib.sha256(raw).hexdigest()[:12]


# From the first double quote to the last, so a phrase that holds its own
# quotes is one fingerprint. An unpaired quote hides the rest of the message.
_QUOTED_TEXT = re.compile(r'"([\s\S]*)"|"([\s\S]*)$')
# A speaker label: a short name with no sentence punctuation. Task logs
# already print names (the expected speaker, the cast), so a label stays
# readable. Anything longer may be a line the model copied.
_LABEL = re.compile(r"[^\W_](?:[\w'’.\u00b7\u30fb -]{0,30}[^\W_])?")
_LABEL_MAX_WORDS = 3


def get_log_safe_message(message):
    """A finding message with its quoted text replaced by one fingerprint.

    Validators quote the source phrase they counted in double quotes, and
    that phrase can itself hold quote marks (#2568), so the whole span from
    the first quote to the last is hashed rather than each pair.
    """
    return _QUOTED_TEXT.sub(
        lambda match: get_text_fingerprint(match.group(1) if match.group(1) is not None
                                           else match.group(2)), message)


def is_log_safe_label(value):
    """Whether a model value is a short name the task log may print."""
    return (isinstance(value, str) and _LABEL.fullmatch(value) is not None
            and len(value.split()) <= _LABEL_MAX_WORDS)


def get_log_safe_value(value, *, allow_label=True):
    """A model value for the task log: a number or short name as JSON,
    anything else as its fingerprint and length (#2744)."""
    if value in (None, "") or type(value) in (bool, int, float) or (allow_label and is_log_safe_label(value)):
        return json.dumps(value, ensure_ascii=False)
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return f"{get_text_fingerprint(text)} chars={len(text)}"


def format_validation_findings(findings, *, quote_source=True):
    """Render findings with source, rejected-value, and expected-value context.

    Findings without entry context retain their existing message verbatim. This
    keeps batch-level failures useful while making entry-level failures identify
    the exact frozen line that was rejected. The retry prompt quotes the source
    line; the task log (`quote_source=False`) names it by entry and fingerprint.
    """
    rendered = []
    for finding in findings or []:
        message = finding.get("message")
        if not message:
            continue
        value = finding.get("value")
        if not quote_source:
            # Replace the complete value before hashing any quotes inside it.
            # Punctuation alone can also be part of the surrounding prose.
            if (isinstance(value, str) and not is_log_safe_label(value)
                    and any(char.isalnum() for char in value)):
                message = message.replace(value, get_text_fingerprint(value))
            message = get_log_safe_message(message)
        details = []
        if finding.get("entry_number") is not None:
            details.append(f"entry {finding['entry_number']}")
        if "source_line" in finding:
            details.append(f"source line={json.dumps(finding['source_line'], ensure_ascii=False)}"
                           if quote_source else
                           f"source line {get_text_fingerprint(finding['source_line'])}")
        if value not in (None, ""):
            details.append(f"rejected={json.dumps(value, ensure_ascii=False)}" if quote_source
                           else f"rejected={get_log_safe_value(value)}")
        expected = finding.get("expected")
        if expected is not None:
            details.append(f"expected={expected}")
        rendered.append(f"{message} ({'; '.join(details)})" if details
                        else message)
    return " ".join(rendered)
