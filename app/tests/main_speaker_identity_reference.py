"""Selected speaker-identity algorithms from 7a0cc2b95 for differential tests.

This reference shares current helpers and constants. It models the old
source-only indexes, cycle stop, one-hop canonical lookup and repair ranking.
The attribution tests reconstruct single-word tags and gate decisions. They
also compare selected outputs recorded from the original tree (#2498).
"""
import collections
import unicodedata

from silent_word_characters import remove_silent_word_characters
from luke_identity_keys import (_CANDRABINDU_ANUSVARA, _IDENTITY_MARK_SCRIPTS,
                                _OPTIONAL_IDENTITY_MARKS)
from repair_voice_config import TYPE_RANK, entry_of, voice_signature


# ---------------------------------------------------------------------------
# main's `speaker_identity.py`
# ---------------------------------------------------------------------------
def _is_identity_mark(char):
    if unicodedata.category(char) not in ("Mn", "Mc"):
        return False
    name = unicodedata.name(char, "")
    if any(word in name for word in _OPTIONAL_IDENTITY_MARKS):
        return False
    return any(name.startswith(script + " ") for script in _IDENTITY_MARK_SCRIPTS)


def main_identity_key(value):
    """main's `_identity_key`: NFC, casefold, no accent fold."""
    normalized = unicodedata.normalize("NFC", str(value or "")).casefold()
    key = []
    marks = []
    for char in normalized:
        if char == "_" or char.isalnum():
            if marks:
                key.extend(sorted(marks))
                marks = []
            key.append(char)
        elif _is_identity_mark(char):
            marks.append(_CANDRABINDU_ANUSVARA.get(char, char))
    if marks:
        key.extend(sorted(marks))
    return "".join(key)


def main_normalized_label(value):
    return " ".join(remove_silent_word_characters(str(value or "")).split())


def main_speaker_label_index(labels):
    index = {}
    for label in sorted(labels):
        key = main_identity_key(label)
        if key:
            index.setdefault(key, label)
    return index


def main_resolve_speaker_label(name, labels):
    return main_speaker_label_index(labels).get(main_identity_key(name))


def main_get_validated_alias_map(value):
    if not isinstance(value, dict):
        raise ValueError("alias registry must be an object of string-to-string mappings")
    if len(value) > 10000:
        raise ValueError("alias registry count exceeds 10000")
    result = {}
    targets = {}
    for variant, canonical in value.items():
        if not isinstance(variant, str) or not isinstance(canonical, str):
            raise ValueError("alias registry keys and targets must be strings")
        variant, canonical = variant.strip(), canonical.strip()
        if max(len(variant), len(canonical)) > 1024:
            raise ValueError("alias registry name length exceeds 1024")
        if not variant or not canonical:
            raise ValueError("alias registry keys and targets must be nonempty")
        if variant in result and result[variant] != canonical:
            raise ValueError(f"alias registry has conflicting targets for '{variant}'")
        key = main_identity_key(variant)
        target = main_identity_key(canonical)
        if key in targets and targets[key] != target:
            raise ValueError(
                f"alias registry has conflicting normalized targets for '{variant}'")
        targets[key] = target
        result[variant] = canonical
    return result


def main_is_group_speaker_label(name):
    import re
    n = (name or "").upper()
    if "/" in n or "&" in n or "+" in n:
        return True
    if re.search(r"\bAND\b", n):
        return True
    if re.search(r"\b(DUAL|CHORUS|TWINS|CROWD|GROUP|UNISON|BOTH|EVERYONE|TOGETHER|VOICES)\b", n):
        return True
    return False


def main_is_speaker_merge_allowed(variant, canonical):
    protected_keys = {main_identity_key(name) for name in (
        "NARRATOR", "NARRATION", "NARRATIVE", "UNKNOWN")}
    if (main_identity_key(variant) in protected_keys
            or main_identity_key(canonical) in protected_keys):
        return False
    if (main_is_group_speaker_label(variant)
            or main_is_group_speaker_label(canonical)):
        first = main_normalized_label(
            unicodedata.normalize("NFC", variant).casefold())
        second = main_normalized_label(
            unicodedata.normalize("NFC", canonical).casefold())
        return first == second
    return True


def main_get_alias_roots(mapping, *, allowed_edge=None):
    index = {}
    for variant in sorted(mapping):
        index.setdefault(main_identity_key(variant), variant)
    roots, cyclic = {}, set()
    for variant in mapping:
        current, seen = variant, set()
        while current not in seen:
            if current in roots:
                roots.update((alias, roots[current]) for alias in seen)
                break
            if current in cyclic:
                cyclic.update(seen)
                break
            seen.add(current)
            canonical = mapping[current]
            following = index.get(main_identity_key(canonical))
            terminal = following if following is not None else canonical
            if allowed_edge is not None and not allowed_edge(current, terminal):
                roots.update((alias, terminal) for alias in seen)
                break
            if following is None or following == current:
                roots.update((alias, canonical) for alias in seen)
                break
            current = following
        else:
            cyclic.update(seen)
    return {variant: roots[variant] for variant in mapping if variant in roots}, cyclic


def main_get_validated_alias_graph(value):
    mapping = main_get_validated_alias_map(value)
    _, cyclic = main_get_alias_roots(mapping)
    if cyclic:
        raise ValueError("alias registry contains a cycle reached from " +
                         ", ".join(sorted(cyclic)))
    return mapping


def main_get_resolved_speaker_merge_map(mapping):
    mapping = main_get_validated_alias_map(mapping)
    _, cyclic = main_get_alias_roots(mapping)
    index = {}
    for variant in sorted(mapping):
        index.setdefault(main_identity_key(variant), variant)
    resolved = {}
    for variant in mapping:
        if variant in cyclic:
            continue
        current = target = variant
        while True:
            canonical = mapping[current]
            if not main_is_speaker_merge_allowed(current, canonical):
                break
            target = canonical
            following = index.get(main_identity_key(canonical))
            if following is None or following == current:
                break
            current = following
        if target != variant and main_is_speaker_merge_allowed(variant, target):
            resolved[variant] = target
    return resolved


def main_get_safe_alias_proposals(proposal_maps, roster, existing_aliases=None,
                                  flatten=True):
    current = main_get_validated_alias_graph(
        {} if existing_aliases is None else existing_aliases)
    human_roots, _ = main_get_alias_roots(
        current, allowed_edge=main_is_speaker_merge_allowed)
    human_keys = {main_identity_key(variant) for variant in current}
    human_keys.update(main_identity_key(root) for root in human_roots.values())
    choices, conflicts = {}, set()
    for proposals in proposal_maps:
        for variant, canonical in main_get_validated_alias_map(proposals).items():
            key = main_identity_key(variant)
            if key in human_keys or key in conflicts:
                continue
            if not main_is_speaker_merge_allowed(variant, canonical):
                continue
            previous = choices.get(key)
            if previous and main_identity_key(previous[1]) != main_identity_key(canonical):
                choices.pop(key)
                conflicts.add(key)
                continue
            choices.setdefault(key, (variant, canonical))
    proposed = dict(choices.values())
    combined = dict(proposed)
    combined.update(current)
    roots, cyclic = main_get_alias_roots(
        combined, allowed_edge=main_is_speaker_merge_allowed)
    allowed_roots = list(roster) + list(human_roots.values())
    safe = {}
    for variant in proposed:
        if variant in cyclic:
            continue
        canonical = roots[variant]
        root = main_resolve_speaker_label(canonical, allowed_roots)
        if root is None:
            continue
        if variant != root and main_is_speaker_merge_allowed(variant, root):
            safe[variant] = root if flatten else proposed[variant]
    return safe


# ---------------------------------------------------------------------------
# main's `repair_voice_config.py`
# ---------------------------------------------------------------------------
def main_canonical(name, aliases):
    if not name:
        return ""
    validated = main_get_validated_alias_map({} if aliases is None else aliases)
    matched = main_speaker_label_index(validated).get(main_identity_key(name))
    return (validated[matched] if matched is not None else name).upper()


def main_find_splits(config, aliases, line_counts):
    """Group and rank split voices as in 7a0cc2b95, including the review reason."""
    # main's key here is its own identity key; use it, not head's fold.
    def identity_key(value):
        return main_identity_key(value)
    groups = collections.defaultdict(list)
    displays = {}
    validated = main_get_validated_alias_map({} if aliases is None else aliases)
    label_index = main_speaker_label_index(validated)
    for key in config:
        if isinstance(config.get(key), dict):
            display = (validated[label_index[main_identity_key(key)]]
                       if main_identity_key(key) in label_index else key).upper()
            displays[key] = display
            identity = identity_key(display)
            group = ("identity", identity) if identity else ("empty", display)
            groups[group].append(key)
    splits = []
    for keys in sorted(groups.values(), key=lambda keys: min(displays[key] for key in keys)):
        canon = min(displays[key] for key in keys)
        if len(keys) < 2:
            continue
        sigs = {k: voice_signature(entry_of(config, k)) for k in keys}
        if len(set(sigs.values())) < 2:
            continue
        ranks = {}
        for key in keys:
            entry = entry_of(config, key)
            rank = TYPE_RANK.get(entry.get("type"), 0)
            if entry.get("type") == "custom":
                try:
                    seed = int(entry.get("seed", -1))
                except (TypeError, ValueError, OverflowError):
                    seed = -1
                if seed >= 0:
                    rank = TYPE_RANK["design"]
            ranks[key] = rank
        ranked = sorted(keys, key=lambda k: (ranks[k], line_counts.get(k, 0)),
                        reverse=True)
        winner = ranked[0]
        by_lines = max(keys, key=lambda k: line_counts.get(k, 0))
        disputed = (by_lines != winner
                    and line_counts.get(by_lines, 0) > line_counts.get(winner, 0))
        reason = "richer voice configuration"
        if disputed:
            reason += (f"; NOTE {by_lines!r} has more lines "
                       f"({line_counts.get(by_lines, 0)} vs "
                       f"{line_counts.get(winner, 0)})")
        best_rank = max(ranks.values())
        ambiguous = (best_rank >= TYPE_RANK["design"] and
                     len({sigs[k] for k in keys if ranks[k] == best_rank}) > 1)
        if ambiguous:
            reason = ("AMBIGUOUS - conflicting deliberate voice configurations; "
                      "needs a human choice")
        splits.append({"canonical": canon, "keys": ranked, "winner": winner,
                       "reason": reason, "disputed": disputed, "ambiguous": ambiguous,
                       "lines": {k: line_counts.get(k, 0) for k in ranked},
                       "signatures": {k: sigs[k] for k in ranked}})
    return splits


# ---------------------------------------------------------------------------
# main's `generate_personas.py` flow and `tts.get_resolved_speaker`
# ---------------------------------------------------------------------------
def main_get_validated_voice_alias_map(voice_config):
    if not isinstance(voice_config, dict):
        raise ValueError("voice configuration must be an object")
    return main_get_validated_alias_graph({
        speaker: voice["alias_of"] for speaker, voice in voice_config.items()
        if isinstance(voice, dict) and voice.get("alias_of") not in (None, "")})


def main_get_exact_alias_match(speaker, existing_names):
    if not speaker:
        return None
    allowed = [name for name in existing_names
               if speaker.strip().casefold() == name.strip().casefold()
               or main_is_speaker_merge_allowed(speaker, name)]
    return main_resolve_speaker_label(speaker, allowed)


def main_persona_flow(voice_config, selected_speakers):
    """main's step 1-3 with `--alias-check` off; returns what it would write."""
    config = {name: dict(entry) if isinstance(entry, dict) else entry
              for name, entry in voice_config.items()}
    original_aliases = main_get_validated_voice_alias_map(config)
    proposals = {}
    for speaker in selected_speakers:
        match = main_get_exact_alias_match(
            speaker, [name for name in config if name != speaker])
        if match:
            proposals[speaker] = match
    resolved = main_get_safe_alias_proposals(
        [proposals], list(config) + list(selected_speakers), original_aliases)
    for speaker, target in resolved.items():
        entry = config.get(speaker, {})
        entry.update({"alias_of": target, "seed": entry.get("seed", -1)})
        config[speaker] = entry
    unique = [speaker for speaker in selected_speakers
              if speaker not in resolved
              and main_resolve_speaker_label(speaker, original_aliases) is None]
    return {"resolved": resolved, "unique": unique, "config": config}


def main_tts_resolved(speaker, voice_config):
    """main's `tts.get_resolved_speaker` (alias_of/alias, `.strip()` gate)."""
    name, seen = speaker, set()
    for _ in range(16):
        if name in seen:
            return "RAISE VoiceAliasResolutionError"
        seen.add(name)
        entry = (voice_config or {}).get(name)
        if not entry:
            return name
        if not isinstance(entry, dict):
            return "RAISE VoiceAliasResolutionError"
        alias = entry.get("alias_of") or entry.get("alias")
        if not (isinstance(alias, str) and alias.strip()):
            return name
        name = alias
    return "RAISE VoiceAliasResolutionError"


def main_is_same_tag_identity(speaker, expected, established_pool):
    """main's `pass_quality._is_same_tag_identity` with main's own keys."""
    from pass_quality import (_DIFFERENT_PERSON_EXTRA_WORDS,
                              _MARRIED_WOMAN_TITLES, _get_speaker_title_and_words,
                              _get_title_key)
    if main_resolve_speaker_label(speaker, [expected]):
        return True
    sp_titles, sp_raw_words = _get_speaker_title_and_words(speaker)
    exp_titles, exp_raw_words = _get_speaker_title_and_words(expected)
    sp_words = [key for key in (main_identity_key(word)
                                for word in sp_raw_words) if key]
    exp_words = [key for key in (main_identity_key(word)
                                 for word in exp_raw_words) if key]
    if not sp_words or not exp_words:
        return False
    if sp_titles and exp_titles and sp_titles != exp_titles:
        return False
    if sp_words == exp_words:
        sp_married = bool(_MARRIED_WOMAN_TITLES.intersection(sp_titles))
        exp_married = bool(_MARRIED_WOMAN_TITLES.intersection(exp_titles))
        return sp_married == exp_married
    if main_resolve_speaker_label(expected, established_pool):
        return False
    if (exp_titles and len(exp_words) == 1 and not sp_titles
            and len(sp_words) == 1):
        return True
    if len(exp_words) > len(sp_words):
        return False
    extra_words = [word for word in sp_words
                   if word not in exp_words
                   and not (_get_title_key(word) == "sr"
                            and "sister" in exp_titles)]
    if any(_get_title_key(word) in _DIFFERENT_PERSON_EXTRA_WORDS
           for word in extra_words):
        return False
    short, full = ((exp_words, sp_words) if len(exp_words) <= len(sp_words)
                   else (sp_words, exp_words))
    return full[:len(short)] == short or full[-len(short):] == short
