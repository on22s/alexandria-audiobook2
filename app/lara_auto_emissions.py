"""Decide whether another sound or voice competes with a quotation.

Part of the roxy_auto_quote_roles split (#4403).
"""

import re

from roxy_quote_vocabulary import _AUTO_TIMED_QUALIFIER_POLICIES
from lara_auto_asides import (
    _AUTO_ADJUNCT_RELATIVE,
    _AUTO_COMMA_INTERRUPTED_EMISSION,
    _AUTO_COMPLEMENT_THAT,
    _AUTO_DATE_COMPLEMENT,
    _AUTO_DEVICE_ABSENCE_TAIL,
    _AUTO_DEVICE_CONDITION,
    _AUTO_DEVICE_MODIFIERS,
    _AUTO_EVENT_ASIDE,
    _AUTO_FACTIVE_THAT,
    _AUTO_FRESH_PAST_DAY,
    _AUTO_NEGATION,
    _AUTO_NEGATIVE_DEVICE,
    _AUTO_PAST_DAY,
    _AUTO_RELATIVE_ASIDE,
    _AUTO_REPORT_CONTENT,
    _AUTO_SOURCE_PLACE,
    _AUTO_TIME_TRANSITION,
    _AUTO_UNASSERTED,
    _AUTO_UNCERTAIN_EMISSION,
    _blank_auto_spans,
    _get_auto_aside_inner,
    _get_auto_closed_asides,
    _get_auto_device_identity,
    _get_auto_device_mentions,
    _get_auto_device_patterns,
    _has_past_auto_event_date,
    _mask_auto_abbreviation_dots,
)
from lara_auto_qualifiers import (
    AutoQuoteRoleAbstention,
    EMISSION_FRAME_QUALIFIER,
    _AUTO_QUALIFIER_FRONTED_ADJUNCT,
    _AUTO_QUALIFIER_SEGMENT_LEAD,
    _AUTO_QUALIFIER_VERB,
    _AUTO_REPORT_OBJECT_RELATIVE,
    _is_auto_predicate_qualifier,
)


def _is_auto_asserted_state(clause, start, end, terminator, *, qualifier_policy=False, source=None):
    """Return whether the narration itself asserts the silence at clause[start:end]."""
    if terminator == "?":
        return False
    before, after = clause[:start], clause[end:]
    if qualifier_policy:
        # Locate comma boundaries on the masked clause, but classify a report
        # with its original nested complement. Both strings use source offsets.
        source = source if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES and source is not None else clause
        fronted, _, local_before = before.rpartition(",")
        if _AUTO_UNASSERTED.search(local_before):
            return False
        matrix_parts = []
        for match in re.finditer(r"[^,]+", fronted):
            seg = match[0]
            stripped = seg.strip(" \t\r\n,.;:!?")
            if not stripped:
                continue
            if _AUTO_QUALIFIER_FRONTED_ADJUNCT.match(stripped):
                report = source[match.start():match.end()].strip(" \t\r\n,.;:!?")
                if _is_auto_predicate_qualifier(report, qualifier_policy=qualifier_policy):
                    return False
                continue
            # "Mara figures just then, the radio was turned off": a fronted
            # comment clause needs no lead, and the word list below misses
            # unlisted verbs. The fresh policy asks the gate too (#2625).
            if qualifier_policy is True and _is_auto_predicate_qualifier(
                    source[match.start():match.end()].strip(" \t\r\n,.;:!?"), qualifier_policy=True):
                return False
            if _AUTO_UNASSERTED.search(seg):
                return False
            matrix_parts.append(seg)
        matrix_parts.append(local_before)
        for match in re.finditer(r",([^,]+)", after):
            report = source[end + match.start(1):end + match.end(1)].strip(" \t\r\n,.;:!?")
            if report and _is_auto_predicate_qualifier(report, qualifier_policy=qualifier_policy):
                return False
        that_scope = ",".join(matrix_parts)
    else:
        if _AUTO_UNASSERTED.search(before) or re.search(r",[^,]*" + _AUTO_UNASSERTED.pattern, after, re.I):
            return False
        that_scope = before
    for that in _AUTO_COMPLEMENT_THAT.finditer(that_scope):
        matrix = that_scope[:that.start()]
        if not _AUTO_FACTIVE_THAT.search(matrix) or _AUTO_NEGATION.search(matrix):
            return False
    return True


def _reject_auto_qualified_event_date(clause, mention, source):
    """Abstain when a date that makes an emission past belongs to a qualifier.

    "The radio played a warning, as the clerk said yesterday" dates the
    report, not the emission, and dropping the emission as past would force
    speech. A bare date ("Yesterday, the radio played") or one inside the
    emission's own words dates the emission. The fresh policy reads every
    other segment that carries the date with the gate (#2625 round 33).
    """
    subject = _AUTO_DEVICE_MODIFIERS.search(clause[:mention.start()])
    head = subject.start() if subject else mention.start()
    # The same dates _has_past_auto_event_date reads, at their clause offsets.
    before = re.sub(r"\bwhich\b[^,]*,", lambda relative: " " * len(relative[0]), clause[:head], flags=re.I)
    after = " " * mention.end() + _AUTO_DATE_COMPLEMENT.split(clause[mention.end():], maxsplit=1)[0]
    for following, text in ((False, before), (True, after)):
        for day in _AUTO_FRESH_PAST_DAY.finditer(text):
            start = text.rfind(",", 0, day.start()) + 1
            end = text.find(",", day.end())
            end = len(text) if end < 0 else end
            # Possessives date a noun. Comparisons and object relatives
            # can date another event, even without a relative pronoun.
            prefix = text[start:day.start()].strip()
            if (re.match(r"['’]s\b", text[day.end():], re.I)
                    or re.search(r"\b(?:than|as\s+[\w-]+\s+as)$", prefix, re.I)):
                raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
            if following and start <= mention.end():
                # In the emission's own segment, only a clause opened by a
                # qualifier or adjunct lead can carry another predicate's date.
                lead = _AUTO_QUALIFIER_SEGMENT_LEAD.search(text, mention.end(), day.start())
                if lead is None:
                    if _AUTO_REPORT_OBJECT_RELATIVE.match(prefix):
                        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
                    continue
                start = lead.start()
            segment = source[start:end].strip(" \t\r\n,.;:!?")
            # A factive clause dates its own report too ("as the clerk had
            # noted the day before"), so it is a frame here (#2692, option B).
            if not _AUTO_FRESH_PAST_DAY.fullmatch(segment) and _is_auto_predicate_qualifier(
                    segment, qualifier_policy=True, factive_qualifies=True):
                raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)


def _get_auto_fronted_report_span(clause, predicate_start):
    """Locate a comma-delimited report directly before the device subject."""
    comma = clause.rfind(",", 0, predicate_start)
    if comma < 0:
        return None
    subject = clause[comma + 1:predicate_start].lstrip()
    if subject and not _AUTO_DEVICE_MODIFIERS.fullmatch(subject):
        return None
    start = clause.rfind(",", 0, comma) + 1
    opener = clause[start:comma].strip()
    # The shorter list in every policy, so saved grammars replay unchanged.
    # The fresh policy never lets this span force speech (#2625 round 32).
    if re.match(r"as\s+", opener, re.I) and _AUTO_QUALIFIER_VERB.search(opener):
        return start, comma
    return None


def _is_auto_unasserted_emission(clause, event, *, source, qualifier_policy):
    if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES:
        front = _get_auto_fronted_report_span(clause, event.start())
        if front and _is_auto_predicate_qualifier(source[front[0]:front[1]], qualifier_policy=qualifier_policy):
            if qualifier_policy is True:
                raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
            return True
    # A fronted adjunct can itself name a real event ("if during the trial
    # which the radio announced, ..."). The condition governs its main predicate.
    before = clause[:event.start()].rsplit(",", 1)[-1]
    if _AUTO_DEVICE_CONDITION.search(before):
        for relative in _AUTO_ADJUNCT_RELATIVE.finditer(clause + ","):
            if relative.end(1) <= event.start() < relative.end():
                before = clause[relative.end(1):event.start()]
                break
    # A following clause may ask its own question. Only an attached condition
    # (including one introduced directly after a comma) governs this event.
    tail = _AUTO_DATE_COMPLEMENT.split(clause[event.end():], 1)[0]
    continuation, comma, following = tail.partition(",")
    conditional = bool(_AUTO_DEVICE_CONDITION.search(before) or (comma and re.match(r"\s*had\s+", before, re.I))
                       or re.search(r"\b(?:if|unless)\b", continuation, re.I)
                       or re.match(r"\s*(?:only\s+)?(?:if|unless)\b", following, re.I))
    if conditional and qualifier_policy is True:
        # "as if on cue", "even if nobody listened", ", if the log is right" and
        # a real condition share these words. None denies the emission, so the
        # fresh policy never lets one force speech (#2625 round 33).
        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
    return bool(_AUTO_NEGATIVE_DEVICE.search(before) or conditional)


def _iter_auto_evidence_clauses(prior, boundary, host=None, *, ordered=False, joined=False, scoped=False,
                                qualifier_policy=False, past_day=_AUTO_PAST_DAY):
    """Yield ordered device evidence with its enclosing clause and dating context.

    A complete aside is blanked from its host clause, so an attached modifier
    never dates the host's event, and is then evaluated as its own span. Its
    silence also needs an asserted host, and a past host dates that silence
    and any event in a relative aside that gives no date of its own. A
    fronted relative ends at its comma only when nothing between them is an
    emitter or a silence; otherwise that comma may close the main clause, and
    a date before that evidence may belong to the relative, so it dates no
    event.
    """
    fresh = qualifier_policy is True
    asides = _get_auto_closed_asides(prior, fresh=fresh)
    if ordered:
        outer = []
        for span in asides:
            if not outer or span[0] >= outer[-1][1]:
                outer.append(span)
        asides = outer
    text = _blank_auto_spans(prior, asides)
    unclear = []
    unasserted_starts = set()
    emission, silence = _get_auto_device_patterns(joined, fresh)
    if fresh and _AUTO_UNCERTAIN_EMISSION.search(_mask_auto_abbreviation_dots(text, spans=True)):
        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
    scan = _mask_auto_abbreviation_dots(text) if fresh else text
    for match in _AUTO_ADJUNCT_RELATIVE.finditer(scan):
        relative = text[match.end(1):match.end()]
        evidence = emission.search(relative) or silence.search(relative)
        suffix = text[match.end() + 1:].lstrip()
        state = silence.search(suffix) if ordered and evidence else None
        direct_state = state and state["subject"] and _AUTO_DEVICE_MODIFIERS.fullmatch(suffix[:state.start()])
        absence = (joined and state and state.start() == 0 and state[0].lower().startswith("no")
                   and _AUTO_DEVICE_ABSENCE_TAIL.match(suffix, state.end()))
        if direct_state or absence:
            if joined:
                # Splitting the two predicates must retain the governing matrix
                # ("claimed that during ...", "if during ...") of the second.
                lead_parts = re.split(boundary, scan[:match.start()], flags=re.I)
                lead = text[match.start() - len(lead_parts[-1]):match.start()]
                matrix = lead + suffix[:state.end()]
                if not _is_auto_asserted_state(matrix, len(matrix), len(matrix), "", qualifier_policy=qualifier_policy):
                    unasserted_starts.add(match.end() + 1)
            text = text[:match.end()] + ";" + text[match.end() + 1:]
            scan = scan[:match.end()] + ";" + scan[match.end() + 1:]
        if evidence:
            unclear += [day.span() for day in past_day.finditer(text, match.end(1), match.end(1) + evidence.start())]
        else:
            text = _blank_auto_spans(text, [(match.end(1), match.end())])
            scan = _blank_auto_spans(scan, [(match.end(1), match.end())])
    dating = _blank_auto_spans(text, unclear)
    offset = 0
    parts = re.split(f"({boundary})", scan, flags=re.I)
    for part, terminator in zip(parts[::2], [*parts[1::2], ""]):
        clause = text[offset:offset + len(part)]
        source = prior[offset:offset + len(part)]
        clause_host = host
        if offset in unasserted_starts:
            clause_host = (False, bool(host and host[1]), bool(host and host[2]))
        dates = dating[offset:offset + len(clause)]
        children = [(start - offset, end - offset) for start, end in asides
                    if offset <= start < offset + len(clause)]
        if not ordered:
            yield clause, source, terminator, host, dates, host is None, _get_auto_device_mentions(clause)
        cursor = 0
        if joined:
            # Scan the complete host once. A predicate interrupted by a child
            # takes effect when its final word appears, after that child.
            events = _get_auto_device_mentions(clause, joined=True, fresh=fresh)
            if scoped and events:
                # Children still contribute their own events in source order.
                # Only a qualifier interrupting this predicate governs its assertion.
                qualifiers = [start for start, stop in children
                              if _is_auto_predicate_qualifier(
                                  _get_auto_aside_inner(prior, offset + start, offset + stop),
                                  qualifier_policy=qualifier_policy)]
                if qualifier_policy is True and any(match.start() < start < end for end, kind, match in events
                                                    if kind == "emission" for start in qualifiers):
                    raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
                events = [(end, kind, match) for end, kind, match in events
                          if not any(match.start() < start < end for start in qualifiers)
                          and not (kind == "emission" and _is_auto_unasserted_emission(
                              clause, match, source=source, qualifier_policy=qualifier_policy))]
            pending = iter(events)
            mention = next(pending, None)
        for local, end in [*children, (len(clause), len(clause))]:
            if ordered:
                if joined:
                    mentions = []
                    while mention is not None and mention[0] <= local:
                        mentions.append(mention)
                        mention = next(pending, None)
                else:
                    mentions = _get_auto_device_mentions(clause, cursor, local)
                yield clause, source, terminator, clause_host, dates, host is None and cursor == 0, mentions
            if local == len(clause):
                break
            inner = _get_auto_aside_inner(prior, offset + local, offset + end)
            asserted = (clause_host is None or clause_host[0]) and _is_auto_asserted_state(
                clause, local, local, terminator, qualifier_policy=qualifier_policy, source=source)
            if scoped and _AUTO_REPORT_CONTENT.search(clause[:local]):
                # A child supplying the contents of a report inherits its uncertainty.
                asserted = False
            past = (host is not None and host[1]) or bool(past_day.search(clause))
            yield from _iter_auto_evidence_clauses(
                inner, boundary, (asserted, past, bool(_AUTO_RELATIVE_ASIDE.match(inner))),
                ordered=ordered, joined=joined, scoped=scoped, qualifier_policy=qualifier_policy, past_day=past_day)
            cursor = end
        offset += len(clause) + len(terminator)


def _has_competing_auto_utterance(prior, confirmation, *, bind_events=True, bind_states=False, local_dates=False, main_clause=False, aside_spans=False, ordered=False, joined=False, scoped=False, qualifier_policy=False):
    """Return whether another emitter may have produced the confirmed sound.

    ``bind_events`` (device_event_v1) separates concessions and clears matching
    emitters on a same-device mute or an absence. ``bind_states`` (the current
    policy) additionally dates that silence and requires the narration to
    assert it: past silence clears only past events, and an embedded,
    reported, conditional or questioned silence clears nothing.
    ``aside_spans`` (the current policy) evaluates each complete aside in its
    own span; ``main_clause`` (main_clause_v1) deleted asides instead.
    """
    if qualifier_policy is True and _AUTO_COMMA_INTERRUPTED_EMISSION.search(
            _mask_auto_abbreviation_dots(prior, spans=True)):
        # "The radio, as the sun rose, played": the aside hides the emission
        # from the patterns below, which would force speech (#2625 round 32).
        raise AutoQuoteRoleAbstention(EMISSION_FRAME_QUALIFIER)
    heard = _AUTO_SOURCE_PLACE.search(confirmation)
    active = set()
    # Keep a timing subordinator on its own clause so a report inside
    # "while ..., the radio ..." cannot qualify the main device predicate.
    while_boundary = r"(?=\bwhile\b)" if qualifier_policy in _AUTO_TIMED_QUALIFIER_POLICIES else r"\bwhile\b"
    boundary = rf"[.!?;]|{while_boundary}|\b(?:but|whereas|and(?: then)?)\b"
    if bind_events:
        # Separate a fronted concession from its main event. An ordinary
        # date adjunct ("Yesterday, the radio spoke") belongs to that event.
        if qualifier_policy is True:
            masked = _mask_auto_abbreviation_dots(prior)
            chars = list(prior)
            for match in re.finditer(r"\balthough\b([^,.!?;]*),", masked, flags=re.I):
                chars[match.end() - 1] = ";"
            prior = "".join(chars)
        else:
            prior = re.sub(r"\balthough\b([^,.!?;]*),", r"although\1;", prior, flags=re.I)
        boundary += r"|\balthough\b"
    past_day = _AUTO_PAST_DAY if bind_states else re.compile(r"\byesterday\b", re.I)
    if qualifier_policy is True:
        past_day = _AUTO_FRESH_PAST_DAY
    if main_clause:
        prior = _AUTO_EVENT_ASIDE.sub(" ", prior)
        prior = _AUTO_ADJUNCT_RELATIVE.sub(r"\1", prior)
    if aside_spans:
        spans = _iter_auto_evidence_clauses(
            prior, boundary, ordered=ordered, joined=joined, scoped=scoped,
            qualifier_policy=qualifier_policy, past_day=past_day)
    else:
        parts = re.split(f"({boundary})", prior, flags=re.I)
        spans = ((clause, clause, terminator, None, clause, True, _get_auto_device_mentions(clause)) for clause, terminator in zip(parts[::2], [*parts[1::2], ""]))
    for clause, source, terminator, host, dating, first, mentions in spans:
        past = bool(past_day.search(clause))
        # An aside's own time words neither reset nor clear its host's events.
        dated = re.search(r"\btoday\b", clause, re.I)
        if first and _AUTO_TIME_TRANSITION.search(clause):
            active.clear()
        if first and dated:
            active = {item for item in active if not item[1]}
        for _, kind, mention in mentions:
            if kind == "emission":
                event = mention
                place = _AUTO_SOURCE_PLACE.search(clause)
                if (place and heard and (place["isolated"] or heard["isolated"])
                        and place["room"].casefold() != heard["room"].casefold()):
                    continue
                if local_dates:
                    past = _has_past_auto_event_date(dating, event, past_day)
                    if past and qualifier_policy is True:
                        _reject_auto_qualified_event_date(dating, event, source)
                    past = past or bool(host and host[2] and host[1] and not dated)
                active.add((_get_auto_device_identity(clause[:event.start()], event["owner"]), past))
                continue
            state = mention
            if bind_states:
                # The subject's determiner phrase belongs to the silence clause.
                phrase = _AUTO_DEVICE_MODIFIERS.search(clause[:state.start()]) if state["subject"] else None
                if not _is_auto_asserted_state(clause, phrase.start() if phrase else state.start(),
                                               state.end(), terminator, qualifier_policy=qualifier_policy, source=source) or (host and not host[0]):
                    continue
            if local_dates:
                past = _has_past_auto_event_date(clause, state, past_day) or bool(host and host[1] and not dated)
            # Silence dated to a past day says nothing about a later event.
            silenced = (lambda item: item[1]) if bind_states and past else (lambda item: True)
            if bind_events and kind == "absence":
                noun = state["modified"].casefold()
                active = {item for item in active if item[0] is None or item[0][-1] != noun or not silenced(item)}
            if not state["subject"]:
                continue
            device = _get_auto_device_identity(clause[:state.start()], state["subject"], definite=True)
            if bind_events and device and device[0] == "same":
                matches = {key for key, _ in active if key and key[-1] == device[-1]}
                if len(matches) == 1 and len(device) == 2:
                    device = matches.pop()
            if device is None:
                continue
            active = {item for item in active if item[0] != device or not silenced(item)}
    if re.search(r"\btoday\b", confirmation, re.I):
        active = {item for item in active if not item[1]}
    return bool(active)
