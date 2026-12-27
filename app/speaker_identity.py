"""Safe in-run speaker identity stabilization and uncertain-variant reporting.

Limits
------
- Order-only mark variants merge: `_identity_key` sorts each run of kept
  combining marks after a base letter so typing-order equivalents in Thai, Lao
  and Khmer share one key. As a consequence, Tibetan subjoined-letter stacks
  (`སྒྲ`/`སྲྒ`, `ཀྲྭ`/`ཀྭྲ`) and Myanmar medial stacks (`ကျွ`/`ကွျ`) that carry
  the same set of marks in opposite orders also merge (same as before #2347,
  when combining marks were stripped altogether).
- Saved voice configs and alias registries keyed under pre-#2347 labels that
  matched only because required combining marks were stripped (for example a
  missing vowel sign, tone mark or anusvara) no longer match under the
  mark-preserving key; explicit aliases are required if one character used both
  spellings.
- Accents are optional in Latin, Greek and Cyrillic, so `_identity_key` folds a
  precomposed accented letter to its NFD base. Vietnamese `ê`/`â`/`ă` and their
  stacked tone forms therefore merge with the plain letter too: `Lê`/`Le`,
  `Trần`/`Tran`, `Đặng`/`Đang` (`Đ`/`đ` keeps its stroke and does not fold).
  The same rule folds Ukrainian `ї` onto `і` (which keeps `и` distinct) and
  Belarusian `ў` onto `у`, which are separate letters rather than optional
  accents in those alphabets.
  Accented letters in every other script keep their key.
- Dotless `ı` folds onto `i` in both keys (#2665), so `Kılıç`, `KILIÇ` and
  `Kiliç` are one speaker. Python upper-cases `ı` and `i` to the same `I`, and
  `KILIÇ`/`Kiliç` already shared main's key, so the two lower-case spellings
  cannot be kept apart without splitting a name from its own upper case.
- Roster pairs that already shared a key before #2378 (case, punctuation and
  spacing variants such as `Mrs Harville`/`Mrs. Harville`) still canonicalise
  onto the first roster spelling exactly as they did. A key the accent fold
  newly collapsed is split by main's key first: each group keeps main's own
  first-match canonical, so a matching entry is canonicalised exactly as on
  main, and one review row still reports the fold-only collision. An entry
  whose main key names no group (a spelling only the fold joined) keeps its
  spelling and is reported instead of being silently rewritten.
- `resolve_speaker_label` and `get_speaker_label_index` share one resolution
  order: main's pre-#2378 key first, so a pair main already collapsed (case,
  punctuation, spacing) keeps main's sorted-first spelling. The accent-folded
  key is used only when main's key names no label, so a fold-only pair keeps the
  spelling that was asked for (`JOSÉ` -> `JOSÉ`, `JOSE` -> `JOSE`). Iterating
  `get_speaker_label_index` still yields one entry per folded-key group with the
  sorted-first label, for callers that group labels rather than resolve one;
  iteration and lookup are deliberately different views (see `_SpeakerLabelIndex`).
- THE ACCENT FOLD IS A FALLBACK, NEVER A LINK AROUND MAIN'S KEY (Rule 15).
  Every lookup and every alias/chain traversal asks one question: does main's
  pre-#2378 key find a match anywhere in the names known to this operation
  (cast canonicals, cast aliases, alias-registry sources AND targets, roster
  labels)? If it does, the answer is main's answer and the fold is not followed.
  The fold may link two names only when main's key finds nothing. `JOSE` is a
  cast canonical, so the alias edge `{"JOSÉ": "ANNA"}` never pulls it into
  `ANNA`; and in `{"AL": "JOSÉ", "JOSE": "BOB"}` the target `JOSÉ` stops the
  walk, so `AL` stays on `JOSÉ` and only `JOSE` reaches `BOB`, exactly as main.
  Alias membership ("does this spelling already carry an alias decision?")
  uses the same order (`resolve_alias_source`): a source is followed and stops a
  name from being a new character, while a target or a project speaker main's key
  finds is a character of its own, even when a fold-only edge or a human
  `alias_of` decision names the accented spelling. The human-key guard in
  `get_safe_alias_proposals` stays deliberately conservative — it refuses a
  fold-only automatic alias that touches a human decision's folded identity —
  and the persona path then designs the dropped speaker, so no voice is lost
  (#2464 r7 B3). A proposal main's key already made (`Jose -> JOSE`) is not
  refused by that guard; only the fold's own links are. Targeted persona
  generation applies the same rule to the configured entries: a spelling the
  voice config already carries keeps its own direct voice, and only a speaker
  with no entry of its own may be served by the accent sibling (#2464 A1).
- Exact source-tag evidence outranks the fold (#2464 A2). When the roster (with
  the alias targets) establishes both spellings as different characters, a
  source tag written as one of them contradicts an answer naming the other,
  even though their folded keys match; the fold remains a fallback for a
  spelling the roster does not establish. Normal case/composed spellings,
  explicit aliases, and the unique fallback are unchanged. Source-tag and
  answer lookup share one form/identity index (#2509): an undotted tag whose
  fold only reaches an alias's bare form keeps the source-attested spelling
  instead of the alias target, and a dotted answer prefers exact personal-name
  evidence over a fold-only alias hop. An exact saved alias target still wins.
- A legacy alias registry may spell one variant with and without an accent when
  the chain still has one target (`{"JOSÉ": "JOSE", "JOSE": "ALICE"}`). The
  graph keeps main's behaviour and resolves the chain; the redundant edge is
  reported as a row by `get_alias_identity_review_rows` instead of raising. Two
  different targets for one folded identity are now refused (a new fail-loud
  refusal, because the fold is what makes the ambiguity visible). A fold
  collision that only joins a target spelling to a source spelling
  (`{"AL": "JOSÉ", "JOSE": "BOB"}`) is also reported, because validation now
  passes it without the fold moving either name.
"""


import copy
import re
from difflib import SequenceMatcher

from luke_alias_graph import (
    MAX_ALIAS_COUNT,
    MAX_ALIAS_NAME_LENGTH,
    get_accent_fold_alias_review_rows,
    get_alias_identity_review_rows,
    get_alias_name_set,
    get_alias_resolution_index,
    get_joined_names,
    get_resolved_speaker_merge_map,
    get_safe_alias_proposals,
    get_saveable_alias_graph,
    get_validated_alias_graph,
    get_validated_alias_map,
    resolve_alias_source,
)
from luke_group_labels import (
    has_group_speaker_separator,
    is_group_mention,
    is_group_speaker_head,
    is_group_speaker_label,
    is_speaker_merge_allowed,
)
from luke_identity_keys import (
    _identity_key,
    _main_identity_key,
    get_case_folded,
    get_look_alike_key,
    get_main_speaker_identity_key,
    get_normalized_speaker_label,
    get_person_key,
    get_speaker_identity_key,
    get_speaker_label_index,
    is_abugida_character,
    resolve_speaker_label,
)
from silent_word_characters import remove_silent_word_characters

__all__ = (
    "MAX_ALIAS_COUNT",
    "MAX_ALIAS_NAME_LENGTH",
    "build_speaker_consistency_report",
    "get_accent_fold_alias_review_rows",
    "get_alias_identity_review_rows",
    "get_alias_name_set",
    "get_alias_resolution_index",
    "get_case_folded",
    "get_joined_names",
    "get_look_alike_key",
    "get_main_speaker_identity_key",
    "get_normalized_speaker_label",
    "get_person_key",
    "get_resolved_speaker_merge_map",
    "get_safe_alias_proposals",
    "get_saveable_alias_graph",
    "get_speaker_identity_key",
    "get_speaker_label_index",
    "get_validated_alias_graph",
    "get_validated_alias_map",
    "has_group_speaker_separator",
    "is_abugida_character",
    "is_group_mention",
    "is_group_speaker_head",
    "is_group_speaker_label",
    "is_speaker_merge_allowed",
    "remove_silent_word_characters",
    "resolve_alias_source",
    "resolve_speaker_label",
    "stabilize_speaker_identities",
)


def stabilize_speaker_identities(entries, established_speakers=None):
    """Return copied entries with only exact normalized variants canonicalized."""
    repaired = copy.deepcopy(entries)
    canonicals = []
    canonical_keys = {}
    identity_index = {}
    roster_by_key = {}
    changes = []
    review = []
    for speaker in established_speakers or []:
        # Roster labels are the caller's own answer and are returned as given,
        # so this trims the ends only; internal spacing is kept (unlike entry
        # labels below, which collapse to one space per gap).
        value = remove_silent_word_characters(str(speaker or "")).strip()
        if value and get_normalized_speaker_label(value) and value not in canonical_keys:
            canonicals.append(value)
            key = _identity_key(value)
            canonical_keys[value] = key
            roster_by_key.setdefault(key, []).append(value)
    # Two distinct roster labels sharing one non-empty identity key are only a
    # collision when the #2378 accent fold is what joined them. Pairs main
    # already collapsed (case, punctuation, spacing; `Mrs Harville`/`Mrs.
    # Harville`) keep main's first-match canonicalisation (#2464 H1). For a key
    # the fold newly joined, split its spellings by main's own key first: each
    # group still carries main's first-match canonical, so an entry matching one
    # group canonicalises exactly as on main, and the fold-only collision is
    # reported below (#2464 F1).
    fold_collided_groups = {}
    main_identity_index = {}
    for key, values in roster_by_key.items():
        groups = {}
        for value in values:
            groups.setdefault(_main_identity_key(value), []).append(value)
        if key and len(groups) > 1:
            fold_collided_groups[key] = groups
            for group in groups.values():
                main_identity_index.setdefault(_main_identity_key(group[0]), group[0])
        else:
            identity_index[key] = values[0]

    # Every spelling AS WRITTEN, before canonicalization rewrites it. The
    # first loop collapses variants onto whichever arrived first, so by the
    # time it finishes the better-formed spelling may have vanished - which is
    # exactly how `ROWAN` disappeared behind `R OWAN`.
    seen = []
    reported_fold_keys = set()
    for index, entry in enumerate(repaired, 1):
        if not isinstance(entry, dict):
            continue
        original = str(entry.get("speaker") or "")
        # U+00AD/U+2060 are invisible inside a name (#2316), so the model's
        # "SON<SHY>YA" is the stored spelling "SONYA", never a second speaker.
        # Entry labels collapse to one space per gap, unlike roster labels above.
        stripped = get_normalized_speaker_label(original)
        if stripped:
            seen.append(stripped)
        key = _identity_key(stripped) if stripped else ""
        fold_collision = bool(key) and key in fold_collided_groups
        # An empty-looking label is never looked up or canonicalised, not even
        # against a punctuation-only label whose `_identity_key` is also "".
        if not stripped:
            exact = None
        elif fold_collision:
            # Main's key names the group its canonicalisation targeted. An entry
            # whose main key names no roster group is a spelling only the fold
            # joined, so it keeps its spelling and is reported below.
            exact = main_identity_index.get(_main_identity_key(stripped))
        else:
            exact = identity_index.get(key)
        if exact:
            canonical = exact
        else:
            canonical = stripped
            if canonical:
                key = _identity_key(canonical)
                if key not in fold_collided_groups:
                    candidates = _uncertain_candidates(canonical, canonicals,
                                                       canonical_keys)
                    if candidates:
                        review.append({"entry_number": index, "speaker": canonical,
                                       "candidates": candidates})
                if canonical not in canonical_keys:
                    canonicals.append(canonical)
                    canonical_keys[canonical] = key
                if key not in fold_collided_groups:
                    identity_index.setdefault(key, canonical)
        # One record per colliding key, not one per line carrying it: a chunk
        # repeating the same pair must not duplicate the row. The row names the
        # other main-key groups of this folded key, so it still reports a pair
        # whose entry was canonicalised exactly as main did (F1).
        if fold_collision and key not in reported_fold_keys:
            reported_fold_keys.add(key)
            own_main_key = _main_identity_key(stripped)
            candidates = [
                {"speaker": group[0], "similarity": 1.0}
                for main_key, group in sorted(fold_collided_groups[key].items())
                if main_key != own_main_key]
            review.append({"entry_number": index, "speaker": canonical,
                           "candidates": candidates})
        if canonical and canonical != original:
            entry["speaker"] = canonical
            changes.append({"type": "speaker_identity", "entry_number": index,
                            "before": original, "after": canonical})

    # FIRST SEEN IS NOT BEST FORMED. Two spellings of one name collapse to
    # whichever arrived first, and on seriesa18 that was `R OWAN` - the model
    # emitted the split form 86 times and `ROWAN` 16, the split one came
    # first, and all 102 lines took its spelling. 137 more in seriesa23. Those
    # lines match no voice assignment, because nothing in the cast is called
    # "R OWAN".
    #
    # Among spellings that are already the SAME identity (_identity_key ignores
    # spacing and punctuation), prefer the one with the fewest gaps: a name
    # broken mid-word carries an extra space that the intact spelling does not.
    # Roster names keep priority - they are the caller's own answer - and
    # genuinely multi-word names are unaffected, because every spelling of them
    # has the same gaps.
    roster = {_identity_key(name) for name in (established_speakers or [])}
    best = {}
    for order, name in enumerate(seen):
        key = _identity_key(name)
        if key in roster:
            continue
        rank = (len(str(name).split()), order)
        if key not in best or rank < best[key][0]:
            best[key] = (rank, name)
    for index, entry in enumerate(repaired, 1):
        if not isinstance(entry, dict):
            continue
        current = str(entry.get("speaker") or "")
        # Empty-looking labels are never rewritten, whatever other spellings
        # share their folded identity key ("-" and "..." fold to "").
        if not get_normalized_speaker_label(current):
            continue
        chosen = best.get(_identity_key(current), (None, None))[1]
        if chosen and chosen != current:
            entry["speaker"] = chosen
            changes.append({"type": "speaker_spelling", "entry_number": index,
                            "before": current, "after": chosen})
    # A SPLIT NAME WITH NO SURVIVING ALTERNATIVE. Preferring the better
    # spelling only helps while both are present. In a finished script they are
    # not: generation collapsed `ROWAN` onto `R OWAN` line by line, so the
    # saved artifact holds 67 of the broken form and none of the good one.
    #
    # For that case the book itself is the evidence. If a speaker looks like a
    # name broken after its first letter, and the joined form actually occurs
    # in the prose of these entries, the joined form is the name - seriesa18's
    # text says "Rowan" 123 times and "R owan" never. Without that corroboration
    # nothing is joined: "J SMITH" is a person, not a typo, and guessing would
    # invent a character.
    prose = get_case_folded(remove_silent_word_characters(" ".join(
        str(e.get("text") or "") for e in repaired
        if isinstance(e, dict))))
    for entry in repaired:
        if not isinstance(entry, dict):
            continue
        name = " ".join(str(entry.get("speaker") or "").split())
        if _identity_key(name) in roster or not re.fullmatch(r"[A-Za-z]\s[A-Za-z]{2,}", name):
            continue
        joined = remove_silent_word_characters(name.replace(" ", ""))
        # `joined` is ASCII by the regex above, so folding it is a no-op kept
        # for symmetry with the folded `prose`.
        if re.search(r"(?<!\w)" + re.escape(get_case_folded(joined)) + r"(?!\w)", prose):
            entry["speaker"] = joined
            changes.append({"type": "speaker_split_repair",
                            "before": name, "after": joined})

    # Append better spellings in first-seen order. The final_names filter
    # below drops both superseded spellings and prose-repaired split names.
    canonical_names = set(canonicals)
    for _, name in best.values():
        if name not in canonical_names:
            canonicals.append(name)
            canonical_names.add(name)
    final_speakers = [str(entry["speaker"]) for entry in repaired
                      if isinstance(entry, dict)
                      and get_normalized_speaker_label(entry.get("speaker"))]
    final_names = set(final_speakers)
    canonicals = [name for name in canonicals
                  if _identity_key(name) in roster or name in final_names]
    canonical_names = set(canonicals)
    for name in final_speakers:
        if name not in canonical_names:
            canonicals.append(name)
            canonical_names.add(name)
    return {"entries": repaired, "changes": changes, "review": review,
            "speakers": canonicals}


def build_speaker_consistency_report(entries, identity_review=None):
    """Summarize speaker usage and uncertain variants without merging them."""
    usage = {}
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            continue
        speaker = str(entry.get("speaker") or "").strip()
        # The helper decides emptiness here, but the usage row keeps the
        # trimmed spelling: collapsing would merge "ALICE  BOB" and "ALICE BOB".
        if not get_normalized_speaker_label(speaker):
            continue
        item = usage.setdefault(speaker, {"speaker": speaker, "entry_count": 0,
                                          "first_entry_numbers": []})
        item["entry_count"] += 1
        if len(item["first_entry_numbers"]) < 5:
            item["first_entry_numbers"].append(index)
    suggestions = []
    seen = set()
    for item in identity_review or []:
        key = (item.get("speaker"), tuple(candidate.get("speaker")
               for candidate in item.get("candidates", [])))
        if key in seen:
            continue
        seen.add(key)
        suggestions.append({"speaker": item.get("speaker"),
                            "candidates": item.get("candidates", []),
                            "example_entry_number": item.get("entry_number")})
    return {"speaker_count": len(usage),
            "speakers": sorted(usage.values(), key=lambda item: item["speaker"]),
            "review_suggestions": suggestions}


def _uncertain_candidates(speaker, canonicals, identity_keys=None):
    key = _identity_key(speaker)
    results = []
    for canonical in canonicals:
        candidate_key = (identity_keys[canonical] if identity_keys is not None
                         else _identity_key(canonical))
        ratio = SequenceMatcher(None, key, candidate_key).ratio()
        if ratio >= 0.90 or _is_extended_person_name(speaker, canonical):
            results.append({"speaker": canonical, "similarity": round(ratio, 4)})
    return sorted(results, key=lambda item: (-item["similarity"], item["speaker"]))


def _is_extended_person_name(first, second):
    relation_words = {"mother", "father", "sister", "brother", "daughter", "son"}
    first_words = re.findall(r"[\w]+",
                             get_case_folded(remove_silent_word_characters(first)), re.UNICODE)
    second_words = re.findall(r"[\w]+",
                              get_case_folded(remove_silent_word_characters(second)), re.UNICODE)
    shorter, longer = sorted((first_words, second_words), key=len)
    return (len(shorter) == 1 and len(longer) == 2 and shorter[0] == longer[0]
            and not any(word.isdigit() or word in relation_words for word in longer))
