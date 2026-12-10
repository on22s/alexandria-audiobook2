"""Shared rendering for actionable validation failures in generation logs."""

import hashlib
import json
import re


def get_text_fingerprint(text):
    """A short id for book text in a task log, which users post (#2744).

    The first 12 hex digits of the SHA-256 of the UTF-8 text. To find the
    line in a local copy, hash each candidate line the same way.
    """
    return "sha256:" + hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:12]


def get_log_safe_message(message):
    """A finding message with each "quoted" phrase replaced by its fingerprint.

    Validators quote the source phrase they counted in double quotes.
    """
    return re.sub(r'"([^"]*)"', lambda match: get_text_fingerprint(match.group(1)), message)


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
        if not quote_source:
            message = get_log_safe_message(message)
        details = []
        if finding.get("entry_number") is not None:
            details.append(f"entry {finding['entry_number']}")
        if "source_line" in finding:
            details.append(f"source line={json.dumps(finding['source_line'], ensure_ascii=False)}"
                           if quote_source else
                           f"source line {get_text_fingerprint(finding['source_line'])}")
        if finding.get("value") not in (None, ""):
            details.append(f"rejected={json.dumps(finding['value'], ensure_ascii=False)}")
        expected = finding.get("expected")
        if expected is not None:
            details.append(f"expected={expected}")
        rendered.append(f"{message} ({'; '.join(details)})" if details
                        else message)
    return " ".join(rendered)
