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
import functools
import re
import unicodedata
from difflib import SequenceMatcher

from silent_word_characters import remove_silent_word_characters
from validation_reporting import get_log_safe_value


MAX_ALIAS_COUNT = 10000
MAX_ALIAS_NAME_LENGTH = 1024


def _get_alias_shape_map(value):
    """Validate shape and normalize strings, without identity conflict rules.

    Automatic proposals are not a human registry: two fold-equal spellings may
    arrive with different targets, and the caller's own conflict guard drops
    the ambiguous one instead of refusing the whole run (#2464 r7 B3).
    """
    if not isinstance(value, dict):
        raise ValueError("alias registry must be an object of string-to-string mappings")
    if len(value) > MAX_ALIAS_COUNT:
        raise ValueError(f"alias registry count exceeds {MAX_ALIAS_COUNT}")
    result = {}
    for variant, canonical in value.items():
        if not isinstance(variant, str) or not isinstance(canonical, str):
            raise ValueError("alias registry keys and targets must be strings")
        variant, canonical = variant.strip(), canonical.strip()
        if max(len(variant), len(canonical)) > MAX_ALIAS_NAME_LENGTH:
            raise ValueError(f"alias registry name length exceeds {MAX_ALIAS_NAME_LENGTH}")
        if not get_normalized_speaker_label(variant) or not get_normalized_speaker_label(canonical):
            raise ValueError("alias registry keys and targets must be nonempty")
        if variant in result and result[variant] != canonical:
            raise ValueError(f"alias registry has conflicting targets for '{variant}'")
        result[variant] = canonical
    return result


def get_validated_alias_map(value):
    """Return a normalized copy of a string-to-string alias registry."""
    result = _get_alias_shape_map(value)
    groups = {}
    for variant, canonical in result.items():
        groups.setdefault(_identity_key(variant), []).append((variant, canonical))
    # Main's own conflict rule, per main-key group: two variants main already
    # read as one name may not point at two different identities. This refuses
    # `{"JOSE": "ALICE", "jose": "JOSE"}` (L1) and
    # `{"JOSE": "ALICE", "jose": "JOSÉ", "JOSÉ": "ALICE"}` (L2) with main's
    # exact message before the accent fold can soften either one.
    for key, sources in _get_alias_source_groups(result).items():
        if len(sources) < 2:
            continue
        chained = _get_chained_respelling_sources(result, key, sources)
        if len({_main_identity_key(result[source]) for source in sources
                if source not in chained}) > 1:
            raise ValueError(
                f"alias registry has conflicting normalized targets for '{sources[-1]}'")
    # A pair that only the fold collapsed is different: a legacy registry may
    # hold `{"JOSÉ": "JOSE", "JOSE": "ALICE"}`, which main read as one chain to
    # ALICE. Keep that readable (both spellings resolve to the one target) and
    # report the redundant edge as a review row instead of raising on a file
    # main accepted. Two different targets for one folded identity
    # (`{"JOSÉ": "ALICE", "JOSE": "BOB"}`) are now refused: the fold makes the
    # ambiguity visible, so this is a new fail-loud refusal, not main's.
    for key, edges in groups.items():
        if len(edges) < 2:
            continue
        targets = {_identity_key(canonical) for _, canonical in edges}
        if len(targets) < 2:
            continue
        if len(targets - {key}) > 1:
            raise ValueError(
                f"alias registry has conflicting normalized targets for '{edges[0][0]}'")
    return result


def get_accent_fold_alias_review_rows(rows):
    """Keep rows whose variants differ before the optional accent fold."""
    return [row for row in rows
            if len({_main_identity_key(name) for name in row["variants"]}) > 1]


def get_alias_identity_review_rows(value):
    """One review row per folded identity whose names main kept apart.

    `{"JOSÉ": "JOSE", "JOSE": "ALICE"}` passes `get_validated_alias_map` and
    resolves exactly as on main, but its first edge is now an identity edge.
    Rows name every colliding spelling and the target each one carries, so a
    review shows the fold collision that main could not see (L2) instead of the
    collision being silent. Input that main itself refused still raises.

    A target spelling is part of the collision too (#2464 r6). In
    `{"AL": "JOSÉ", "JOSE": "BOB"}` the target `JOSÉ` and the source `JOSE`
    share one folded identity while main keeps them apart; validation passes
    it, and the fold must not move `JOSÉ` onto `JOSE`'s edge, so this row is the
    only report. A row appears only when the colliding names carry at least two
    different target identities: `{"JOSÉ": "ALICE", "JOSE": "ALICE"}` is one
    target and stays silent.
    """
    mapping = get_validated_alias_map(value)
    names = get_alias_name_set(mapping)
    # A source follows its edge; a name that is only a target (or a roster
    # label) stops on itself under the fold-is-a-fallback rule.
    edges = {name: mapping.get(name, name) for name in names}
    groups = {}
    for name in names:
        if not name:
            continue
        groups.setdefault(_identity_key(name), []).append(name)
    rows = []
    for key in sorted(groups):
        colliding = sorted(groups[key])
        if len({_identity_key(edges[name]) for name in colliding}) < 2:
            continue
        rows.append({"variants": colliding,
                     "targets": {name: edges[name] for name in colliding}})
    return get_accent_fold_alias_review_rows(rows)


# Characters that render as nothing but whose category is not Cf, so the
# emptiness rule keeps them as one explicit list (Rule 15): variation selectors,
# CGJ, the Hangul fillers, the reserved U+2060-U+206F block and the
# tag/variation-selector planes. Category Cf itself is derived from the running
# Unicode at first use, so a Cf code point added by a future interpreter (for
# example U+0890/U+0891) is invisible without editing this tuple.
# Punctuation is deliberately absent: "-" or "..." is a label the review flow
# must still see, never an invisible name.
_INVISIBLE_SPEAKER_EXTRA_RANGES = (
    (0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
    (0x2060, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFFB), (0xE0000, 0xE0FFF),
)


@functools.lru_cache(maxsize=1)
def _get_cf_speaker_codepoints():
    """Every category-Cf code point of the running Unicode, built at first use.

    The scan walks all 1,114,112 code points once (about 95 ms on this
    interpreter), then every later call is a cached frozenset lookup (about
    0.008 ms). It is a one-time process cost, not a per-label one (#2464 rev5
    N5).
    """
    return frozenset(codepoint for codepoint in range(0x110000)
                     if unicodedata.category(chr(codepoint)) == "Cf")


def _is_invisible_speaker_character(char):
    """True for a character that renders as nothing (Cf plus the extras)."""
    codepoint = ord(char)
    return (codepoint in _get_cf_speaker_codepoints()
            or any(start <= codepoint <= end
                   for start, end in _INVISIBLE_SPEAKER_EXTRA_RANGES))


def get_normalized_speaker_label(value):
    """Main's label normalization, plus one emptiness answer (#2408).

    For a non-empty label the returned string is exactly what main returned:
    soft hyphens and word joiners are deleted and whitespace runs collapse to
    one space, but a ZWJ or ZWSP inside a real name is part of that name and is
    kept byte for byte (Sinhala `ශ්‍රී`, Malayalam `അവന്‍`, Devanagari `क्‍ष`).
    The invisible-character set is consulted only to decide emptiness: a label
    made entirely of invisible characters, or of whitespace between them,
    carries no speaker name (#2408, #2464 B2).
    """
    normalized = " ".join(remove_silent_word_characters(str(value or "")).split())
    # A label of characters that render as nothing - category Cf (ZWNJ, BOM,
    # bidi controls), Default_Ignorable Mn (VS16, CGJ) or a Hangul filler -
    # carries no name either. The one set above answers both classes, so an
    # empty-looking label can never be looked up or canonicalised. Whitespace
    # between two invisible runs is skipped, or `"\ufe0f \ufe0f"` would pass as
    # a name. An invisible character inside a real name is kept.
    if all(char.isspace() or _is_invisible_speaker_character(char)
           for char in normalized):
        return ""
    return normalized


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
    # exactly how `RUDEUS` disappeared behind `R UDEUS`.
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
    # whichever arrived first, and on seriesa18 that was `R UDEUS` - the model
    # emitted the split form 86 times and `RUDEUS` 16, the split one came
    # first, and all 102 lines took its spelling. 137 more in seriesa23. Those
    # lines match no voice assignment, because nothing in the cast is called
    # "R UDEUS".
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
    # not: generation collapsed `RUDEUS` onto `R UDEUS` line by line, so the
    # saved artifact holds 67 of the broken form and none of the good one.
    #
    # For that case the book itself is the evidence. If a speaker looks like a
    # name broken after its first letter, and the joined form actually occurs
    # in the prose of these entries, the joined form is the name - seriesa18's
    # text says "Rudeus" 123 times and "R udeus" never. Without that corroboration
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


_IDENTITY_MARK_SCRIPTS = (
    # Brahmic abugidas: the vowel signs and viramas are part of a name.
    "DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL",
    "TELUGU", "KANNADA", "MALAYALAM", "SINHALA", "BRAHMI", "KAITHI",
    "KHOJKI", "KHUDAWADI", "MULTANI", "SHARADA", "SIDDHAM", "TIRHUTA",
    "GRANTHA", "NEWA", "BHAIKSUKI", "MARCHEN", "MASARAM GONDI",
    "GUNJALA GONDI", "SOYOMBO", "ZANABAZAR SQUARE", "NANDINAGARI",
    "DIVES AKURU", "CHAKMA", "MODI", "TAKRI", "AHOM", "DOGRA",
    "SAURASHTRA", "SYLOTI NAGRI", "MEETEI MAYEK", "KHAROSHTHI", "LEPCHA",
    "LIMBU", "BUGINESE", "REJANG", "MAKASAR",
    # Scripts whose vowel or tone marks are required, added after the first
    # pass left them folded: Thaana vowels (ހަސަން/ހުސެން), Kayah Li tones,
    # Miao vowels and tones, Wancho and Nyiakeng Puachue Hmong tones, N'Ko and
    # Bassa Vah tones. Mahajani is not here: its only mark is the nukta, which
    # folds like every nukta. Kawi, Tulu-Tigalari and Gurung Khema have no
    # combining marks before Unicode 15/16; naming them now is harmless and
    # they are correct once the interpreter's Unicode tables include them.
    "THAANA", "KAYAH LI", "MIAO", "WANCHO", "NYIAKENG PUACHUE HMONG",
    "NKO", "BASSA VAH", "KAWI", "TULU-TIGALARI", "GURUNG KHEMA",
    # Southeast-Asian abugidas.
    "THAI", "LAO", "TIBETAN", "MYANMAR", "KHMER", "BALINESE", "JAVANESE",
    "SUNDANESE", "BATAK", "CHAM", "TAGALOG", "HANUNOO", "BUHID", "TAGBANWA",
    "TAI THAM", "TAI VIET", "NEW TAI LUE",
)

# Marks that name a decoration or a sound a writer may add or omit for the
# same name. They fold exactly as main folded every mark, so `ज़ोया`/`जोया`
# (nukta), the Vedic stress accents and the Tibetan tone/decoration marks do
# not split one character into two. The nasal signs are NOT here: anusvara is
# identity-bearing (रंजीत/रजीत are different names), and candrabindu is the
# same nasal mark in another spelling, mapped onto anusvara below.
_OPTIONAL_IDENTITY_MARKS = (
    "NUKTA", "ARDHACANDRA",
    "STRESS", "GRAVE ACCENT", "ACUTE ACCENT",
    "SANDHI", "CANDRA WITH ORNAMENT",
    "RTAGS", "NGAS BZUNG", "ASTROLOGICAL", "TSA -PHRU",
    "UDAAT", "YAKASH", "SYMBOL", "CRYPTOGRAMMIC",
    "YAMAKKAN", "OVERLINE",
)

# Alternate nasal signs (candrabindu, inverted candrabindu, combining anusvara
# above, Gurmukhi tippi and adak bindi, Zanabazar Square candrabindu with
# ornament) are written where the script's plain anusvara/bindi is meant
# (`चाँद`/`चांद`, `ਸਿੰਘ`/`ਸਿਂਘ`). Map each onto its own script's plain anusvara
# so spelling variants share a key, while a name with no nasal mark still
# splits (`चाँद`/`चाद`, `ਸਿੰਘ`/`ਸਿਘ`).
_CANDRABINDU_ANUSVARA = {
    "\u0900": "\u0902",   # Devanagari inverted candrabindu -> anusvara
    "\u0901": "\u0902",   # Devanagari
    "\u0981": "\u0982",   # Bengali
    "\u0a01": "\u0a02",   # Gurmukhi adak bindi -> bindi
    "\u0a70": "\u0a02",   # Gurmukhi tippi -> bindi
    "\u0a81": "\u0a82",   # Gujarati
    "\u0b01": "\u0b02",   # Oriya
    "\u0c00": "\u0c02",   # Telugu combining candrabindu above -> anusvara
    "\u0c01": "\u0c02",   # Telugu
    "\u0c04": "\u0c02",   # Telugu combining anusvara above -> anusvara
    "\u0c81": "\u0c82",   # Kannada
    "\u0cf3": "\u0c82",   # Kannada combining anusvara above right -> anusvara
    "\u0d00": "\u0d02",   # Malayalam combining anusvara above -> anusvara
    "\u0d01": "\u0d02",   # Malayalam
    "\u0d81": "\u0d82",   # Sinhala
    "\ua8c5": "\ua880",   # Saurashtra
    "\U00011000": "\U00011001",   # Brahmi
    "\U00011080": "\U00011081",   # Kaithi
    "\U00011100": "\U00011101",   # Chakma
    "\U00011180": "\U00011181",   # Sharada
    "\U000111cf": "\U00011181",   # Sharada inverted candrabindu -> anusvara
    "\U00011300": "\U00011302",   # Grantha combining anusvara above -> anusvara
    "\U00011301": "\U00011302",   # Grantha
    "\U00011443": "\U00011444",   # Newa
    "\U000114bf": "\U000114c0",   # Tirhuta
    "\U000115bc": "\U000115bd",   # Siddham
    "\U0001193c": "\U0001193b",   # Dives Akuru
    "\U00011a35": "\U00011a38",   # Zanabazar Square
    "\U00011a36": "\U00011a38",   # Zanabazar Square candrabindu with ornament -> anusvara
    "\U00011c3c": "\U00011c3d",   # Bhaiksuki
    "\U00011cb6": "\U00011cb5",   # Marchen
    "\U00011f00": "\U00011f01",   # Kawi
}


@functools.lru_cache(maxsize=4096)
def _is_identity_mark(char):
    """True for a combining mark that changes a letter in an abugida.

    `\\w` does not match combining marks, so the old fold dropped them
    everywhere and different Devanagari names shared a key (`राम`/`रमा`). The
    marks that must survive are those of `_IDENTITY_MARK_SCRIPTS` - the vowel
    signs and viramas of the Brahmic and Southeast-Asian abugidas, plus the
    required tone/vowel marks of Thaana, N'Ko, Bassa Vah and the later scripts.
    Within those scripts, a mark whose function is optional - the nukta, the
    Vedic stress accents, sandhi, candra with ornament and the Tibetan
    tone/decoration marks - folds away exactly as it did before, because a
    writer may add or omit it for the same name. Everywhere else a
    mark is an optional diacritic too: Latin/Greek/Cyrillic accents (including
    the ones casefold introduces, such as İ's dot), Arabic harakat, Hebrew
    niqqud. Cached per character: the classification runs `unicodedata.name`
    per input character, which dominated the fold on long strings.
    """
    if unicodedata.category(char) not in ("Mn", "Mc"):
        return False
    name = unicodedata.name(char, "")
    if any(word in name for word in _OPTIONAL_IDENTITY_MARKS):
        return False
    return is_abugida_character(char)


@functools.lru_cache(maxsize=4096)
def is_abugida_character(char):
    """True for a letter or mark of one of `_IDENTITY_MARK_SCRIPTS`.

    The one list of scripts whose combining marks belong to the letter before
    them: `_is_identity_mark` keeps their required marks in the key, and
    `find_nicknames` keeps every one of their marks inside a name word (#2666).
    """
    name = unicodedata.name(char, "")
    return any(name.startswith(script + " ") for script in _IDENTITY_MARK_SCRIPTS)


# Malayalam atomic chillu letters (Unicode 5.1 and 9.0) and the sequence older
# text uses for the same letter: consonant, virama, ZWJ (#2705).
_MALAYALAM_CHILLU_SEQUENCES = str.maketrans({
    chillu: base + "\u0d4d\u200d" for chillu, base in (
        ("\u0d54", "\u0d2e"), ("\u0d55", "\u0d2f"), ("\u0d56", "\u0d34"),
        ("\u0d7a", "\u0d23"), ("\u0d7b", "\u0d28"), ("\u0d7c", "\u0d30"),
        ("\u0d7d", "\u0d32"), ("\u0d7e", "\u0d33"), ("\u0d7f", "\u0d15"))})


def get_case_folded(text):
    """Casefold, with the Turkish/Azerbaijani dotless `ı` folded onto `i` (#2665).

    `casefold` turns `I` into `i` but leaves `ı` alone, so `Kılıç` and its upper
    case `KILIÇ` folded apart. Shared by speaker-name comparisons across the app,
    so names that differ only by case or by `ı`/`i` compare equal everywhere.

    Dotted `İ` casefolds to `i` plus U+0307, and `lower()` (the stored voice
    library key) gives the same. The dot after `i` is dropped, so `İbrahim`,
    `IBRAHIM` and `ibrahim` fold together, as they already did in the identity
    key (#2705). A Malayalam atomic chillu folds to the consonant, virama and
    ZWJ that older text writes for the same letter (#2705).
    """
    return re.sub("i\u0307+", "i", text.casefold().replace("\u0131", "i")).translate(
        _MALAYALAM_CHILLU_SEQUENCES)


def get_look_alike_key(text):
    """Return `text` without the differences a reader cannot see on screen.

    Two spellings with one key here may render alike: NFC and NFD forms, a
    Malayalam atomic chillu and the consonant, virama and ZWJ that older text
    writes for it (#2705), `i` with and without a combining dot above, and
    invisible format characters such as ZWJ. Case, `ı` against `i` and `ß`
    against `ss` stay apart, because a reader can see them. A refusal that
    names such spellings uses this to decide which ones also need their code
    points (#2717).
    """
    # Compatibility decomposition expands ligatures and maps µ to μ.
    # Keep this display comparison separate from speaker identity.
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = re.sub("[iı]\u0307+", "i", text).translate(_MALAYALAM_CHILLU_SEQUENCES)
    return "".join(char for char in text if unicodedata.category(char) != "Cf")


_OPTIONAL_ACCENT_SCRIPTS = ("LATIN ", "GREEK ", "CYRILLIC ")


@functools.lru_cache(maxsize=4096)
def _fold_optional_accent(char):
    """Drop precomposed accents when the NFD base is Latin, Greek or Cyrillic.

    Every other script keeps its precomposed character intact so kana dakuten
    and handakuten (カ vs ガ), Hangul syllables, Indic precomposed letters and
    Arabic/Hebrew forms keep their existing keys (#2378).
    """
    decomposed = unicodedata.normalize("NFD", char)
    if len(decomposed) > 1 and unicodedata.name(decomposed[0], "").startswith(
            _OPTIONAL_ACCENT_SCRIPTS):
        return decomposed[0]
    return char


def _identity_key_impl(value, *, fold_optional_accents, case_fold=get_case_folded):
    normalized = case_fold(unicodedata.normalize("NFC", str(value or "")))
    key = []
    marks = []
    for char in normalized:
        if char == "_" or char.isalnum():
            if marks:
                key.extend(sorted(marks))
                marks = []
            key.append(char if ord(char) < 128 or not fold_optional_accents
                       else _fold_optional_accent(char))
        elif _is_identity_mark(char):
            marks.append(_CANDRABINDU_ANUSVARA.get(char, char))
    if marks:
        key.extend(sorted(marks))
    return "".join(key)


def _identity_key(value):
    """Fold a speaker name to a comparable identity key.

    NFC runs before casefold so composed and decomposed accents compare equal;
    precomposed Latin/Greek/Cyrillic letters then fold to their NFD base
    (optional accents such as José/Jose share one key while other scripts keep
    their composed forms, #2378), and combining marks are kept only when they
    are identity-bearing (see `_is_identity_mark`). Spacing and punctuation
    always fold. A run of kept marks after one letter is sorted into one fixed
    order because NFC does not reorder class-0 signs against tone marks: Thai
    `กิ่` and `ก่ิ`, Lao `ກິ່`/`ກ່ິ` and Khmer `កំុ`/`កុំ` are the same spelling
    typed two ways, and sorting each run makes them one key without merging
    names that carry different marks.
    """
    return _identity_key_impl(value, fold_optional_accents=True)


def _main_identity_key(value):
    """The key main produced before #2378: the same fold minus the accent one.

    `stabilize_speaker_identities` uses it to split a folded roster key back
    into main's own canonicalisation groups, `get_cast_from_data` to report only
    the duplicates the fold newly created, and the alias graph to keep main's
    cycle refusal. Keep it in step with `_identity_key`; it is not persisted.
    """
    return _identity_key_impl(value, fold_optional_accents=False)


def _get_pre_fold_key(value):
    """Main's key as it was before #2706: plain `casefold`, no `ı` or chillu fold."""
    return _identity_key_impl(value, fold_optional_accents=False, case_fold=str.casefold)


def _get_alias_source_groups(aliases):
    """Only sources sharing a main key can form a respelling chain."""
    groups = {}
    for source in aliases:
        groups.setdefault(_main_identity_key(source), []).append(source)
    return groups


def _get_chained_respelling_sources(aliases, key, sources):
    """Return the sources whose respelling edge leads on to another source.

    Before the fold, `{"KILIÇ": "Kılıç", "Kılıç": "Hero"}` was one chain to
    `Hero` (#2717). Now both spellings share main's key, and the edge
    `KILIÇ -> Kılıç` stays inside that key. It names one speaker twice, so the
    alias map neither counts it as a second target nor follows it in place of
    the edge that leaves the name.

    The edge is skipped only when its target is a source too, compared by the
    key from before the fold, so an NFD or lower-case spelling of `Kılıç`
    still counts. An edge that ends on a character stays a target:
    `{"KILIÇ": "Kılıç", "kiliç": "Mara"}` points one name at `Kılıç` and at
    `Mara`, and main refused it.
    """
    previous = {source: _get_pre_fold_key(source) for source in sources}
    source_keys = set(previous.values())
    chained = set()
    for source in sources:
        target = aliases[source]
        if _main_identity_key(target) == key:
            old_target = _get_pre_fold_key(target)
            if old_target != previous[source] and old_target in source_keys:
                chained.add(source)
    return chained


def get_speaker_identity_key(value):
    """Public pure identity fold for callers outside this module (#2332)."""
    return _identity_key(value)


def get_main_speaker_identity_key(value):
    """Public pre-#2378 identity fold, for callers outside this module (#2464 N8).

    Main's own key, before the accent fold. `three_pass_generate` uses it to
    split a fold-collapsed cast group back into main's groups; the alias graph
    uses it to keep main's cycle refusal. Keep it in step with
    `get_speaker_identity_key`; it is not persisted.
    """
    return _main_identity_key(value)


def _get_speaker_resolution_indexes(labels):
    """Build the two ordered indexes behind the one resolution order.

    This is the order `stabilize_speaker_identities` already uses (one shared
    rule, #2464 B1): main's pre-#2378 key answers first, so every pair main
    matched resolves to exactly the spelling main chose - including the
    sorted-first spelling for case/punctuation/spacing pairs. The folded key
    answers only when main's key names nothing, which is a pair the #2378 fold
    alone joined (`JOSÉ`/`JOSE`); the query then keeps its own spelling rather
    than being pulled to the other one.
    """
    main_index, folded_index = {}, {}
    for label in sorted(labels):
        main_key = _main_identity_key(label)
        if main_key:
            main_index.setdefault(main_key, label)
        folded_key = _identity_key(label)
        if folded_key:
            folded_index.setdefault(folded_key, label)
    return main_index, folded_index


class _SpeakerLabelIndex(dict):
    """The folded-key groups plus the shared main-key-first resolution order.

    `get_speaker_label_index` returns this mapping. ITERATION AND LOOKUP ARE
    TWO DIFFERENT VIEWS ON PURPOSE (#2464 rev5 N2). Iterating it (and
    `items()`/`values()`/`len()`) yields one entry per accent-folded key with
    the sorted-first label, for callers that GROUP labels
    (`generate_personas.unique_identity`). Resolving a name through `resolve`,
    `get` or `[]` uses the one order from `_get_speaker_resolution_indexes`, so
    no caller keeps a second copy of it (Rule 15, #2464 B1/F2). For
    `["JOSÉ", "Jose"]`, `list(items()) == [("jose", "JOSÉ")]` while
    `index["jose"] == "Jose"`: the first answers "which group is this?", the
    second "which label did main's key choose?". A caller must not iterate and
    then look up by the iterated key; no current caller does.
    """

    def __init__(self, labels):
        main_index, folded_index = _get_speaker_resolution_indexes(labels)
        super().__init__(folded_index)
        self._main_index = main_index
        self._folded_index = folded_index

    def resolve(self, name):
        """Return the label `name` resolves to, main's key first."""
        found = self._main_index.get(_main_identity_key(name))
        if found is None:
            found = self._folded_index.get(_identity_key(name))
        return found

    def get(self, name, default=None):
        found = self.resolve(name)
        return default if found is None else found

    def __getitem__(self, name):
        found = self.resolve(name)
        if found is None:
            raise KeyError(name)
        return found

    def __contains__(self, name):
        return self.resolve(name) is not None


def get_speaker_label_index(labels):
    """Index normalized identities with the shared main-key-first order.

    Iterating the result yields one entry per accent-folded key (the
    sorted-first label) for callers that group labels. Resolving a name through
    `resolve`, `get` or `[]` asks main's pre-#2378 key first and the folded key
    only when main's key names nothing, exactly like `resolve_speaker_label`.
    """
    return _SpeakerLabelIndex(labels)


def resolve_speaker_label(name, labels):
    """Resolve a label using main's identity first, then the #2378 accent fold."""
    return get_speaker_label_index(labels).resolve(name)


class _AliasResolutionIndex:
    """The one ordered index every alias lookup and chain traversal asks.

    Three answers, all from the same known-name set (#2464 r6, Rule 15):

    * `resolve(name)` is the general lookup: main's pre-#2378 key first, the
      folded key only when main's key names nothing. Used by tag/form lookups
      and by `get_canonical_name`, exactly like `_SpeakerLabelIndex.resolve`.
    * `get_next_source(name)` is the chain traversal: if main's key finds any
      known name, main's own source index answers — a source is followed, and a
      target or cast/roster label stops the walk. Only when main's key finds
      nothing may the folded source index link a fold-only edge. This is what
      keeps a target spelling from being pulled onto a source's edge (B2) and a
      cast canonical from being pulled through a fold-only alias (B1). It is
      also the alias-*membership* answer a caller asks before treating a name
      as a new character (`generate_personas`' persona filter): a source means
      the name already has an alias decision, and a project speaker main keeps
      separate answers None (#2464 r7 B3).
    * `known_names` is the set both answers see: registry sources and targets
      plus every cast/roster label the caller passed.
    """

    def __init__(self, aliases, known_names=()):
        aliases = aliases or {}
        self._aliases = aliases
        self._known_names = get_alias_name_set(aliases) | set(known_names or ())
        self._known_index = None
        self._main_sources = {}
        self._folded_sources = {}
        # A respelling edge that leads on to another source (`KILIÇ` ->
        # `Kılıç` -> `Hero`) stays inside one main key, so the source whose
        # edge leaves the name answers for that key (#2717). Otherwise the
        # first source by name answers, as on main.
        groups = _get_alias_source_groups(aliases)
        chained = set()
        for key, sources in groups.items():
            if len(sources) > 1:
                chained.update(_get_chained_respelling_sources(aliases, key, sources))
                # Without an exit, keep the first source's target spelling.
                # With an exit, only a chained respelling may yield to it.
                if any(_main_identity_key(aliases[s]) != key for s in sources):
                    sources = [s for s in sources if s not in chained]
            if key:
                self._main_sources[key] = min(sources)
        # Keep the previous priority between different accent siblings,
        # then use the selected main group's spelling for a folded query.
        for source in sorted(aliases, key=lambda name: (name in chained, name)):
            folded_key = _identity_key(source)
            if folded_key and folded_key not in self._folded_sources:
                self._folded_sources[folded_key] = self._main_sources.get(
                    _main_identity_key(source), source)
        self._known_main_keys = set(groups)
        self._known_main_keys.update(_main_identity_key(name)
                                     for name in self._known_names - aliases.keys())

    def resolve(self, name):
        """Return the label `name` resolves to, main's key first."""
        if self._known_index is None:
            self._known_index = get_speaker_label_index(self._known_names)
        return self._known_index.resolve(name)

    def get_next_source(self, name):
        """Return the alias source `name` continues through, or None to stop."""
        if not name:
            return None
        main_key = _main_identity_key(name)
        if main_key and main_key in self._known_main_keys:
            return self._main_sources.get(main_key)
        folded_key = _identity_key(name)
        return self._folded_sources.get(folded_key) if folded_key else None


def get_alias_name_set(mapping):
    """Every name an alias mapping mentions: its sources AND its targets.

    This is the known-name set the fold rule needs (#2464 r6). Main's key on a
    target is still a match, so a target spelling must stop a fold-only hop;
    an alias traversal that indexed sources only would move the target.
    """
    mapping = mapping or {}
    return set(mapping) | set(mapping.values())


def get_alias_resolution_index(aliases, known_names=()):
    """Build the one ordered index an alias traversal or alias lookup asks.

    Sources and targets of the registry are always included, plus every
    cast/roster label the caller knows. The folded key is a fallback in this
    index exactly as in `_SpeakerLabelIndex.resolve`: a name main's key finds
    anywhere in the set is answered by main's key, and the fold is consulted
    only when main's key names nothing.
    """
    return _AliasResolutionIndex(aliases, known_names)


def resolve_alias_source(name, mapping, known_names=()):
    """Return the alias source `name` resolves to, or None.

    The one alias-traversal answer for callers that hold a registry and need
    the source label to look up (`dedupe_speakers`, `_get_alias_roots`,
    `get_resolved_speaker_merge_map`). It is main's answer whenever main's key
    finds anything in sources, targets or `known_names`; a target spelling is
    not a source, so the caller sees None and stops instead of following a
    fold-only hop through that target.

    It is also the alias-*membership* answer (`generate_personas`' persona
    filter): a source means the name already carries an alias decision, while a
    target or a project speaker main's key finds is its own new character.
    """
    return get_alias_resolution_index(mapping, known_names).get_next_source(name)


def _get_alias_chain_source(name, index):
    """One alias-traversal decision: the source `name` continues through."""
    return index.get_next_source(name)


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


_GROUP_PREPOSITIONS = frozenset({
    "of", "in", "with", "from", "on", "off", "at", "by", "for", "to", "without",
    "into", "onto", "upon", "over", "under", "near", "behind", "beside",
    "about", "around", "between", "through", "outside", "inside", "aboard",
})
_GROUP_PAREN_TAG_RE = re.compile(
    r"\(\s*(?:DUAL|CHORUS|UNISON|TOGETHER|VOICES|BOTH|EVERYONE)\s*\)"
)
_GROUP_KEYWORD_RE = re.compile(
    r"\b(?:DUAL|CHORUS|TWINS|CROWD|GROUP|UNISON|BOTH|EVERYONE|TOGETHER|VOICES)\b"
)
_GROUP_COLLECTIVE_ADJUNCT_KEYWORDS = frozenset({"chorus", "crowd", "group"})
_GROUP_RELATIVE_PRONOUNS = frozenset({"who", "whom", "whose", "which", "that", "where", "when"})
_GROUP_WORD_TOKEN_RE = re.compile(r"[^\W_]+")
_GROUP_HYPHENS = "-\u2010\u2011\u2012\u2013\u2212"
_GROUP_HYPHENATED_SPAN_RE = re.compile(
    rf"[^\W_]+(?:[{re.escape(_GROUP_HYPHENS)}][^\W_]+)+"
)
_GROUP_SPELLING_HYPHENS = "-\u2010\u2011\u2212"
_GROUP_DIGIT_SEPARATOR_RE = re.compile(r"[,\u00a0\u202f\u2009\u066c\uff0c]")
_GROUPED_DIGITS = rf"\d{{1,3}}(?:{_GROUP_DIGIT_SEPARATOR_RE.pattern}\d{{3}})+"
_GROUP_WORD_PART = rf"(?:{_GROUPED_DIGITS}[^\W_]*|[^\W_]+)"
_GROUP_COMPOUND_TOKEN_RE = re.compile(rf"{_GROUP_WORD_PART}(?:-{_GROUP_WORD_PART})*")
_GROUP_DIGIT_COUNT_RE = re.compile(rf"{_GROUPED_DIGITS}|\d+")
_GROUP_CARDINAL_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_GROUP_CARDINAL_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_GROUP_CARDINAL_SCALES = {
    "dozen": 12, "score": 20, "hundred": 100, "thousand": 1000, "million": 1_000_000,
    "billion": 10**9, "trillion": 10**12, "quadrillion": 10**15, "quintillion": 10**18,
    "sextillion": 10**21, "septillion": 10**24, "octillion": 10**27,
    "nonillion": 10**30, "decillion": 10**33,
}
_GROUP_UNIT_ORDINALS = frozenset({
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
})
_GROUP_TENS_OR_TEENS_ORDINALS = frozenset({
    "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth",
    "sixteenth", "seventeenth", "eighteenth", "nineteenth",
    "twentieth", "thirtieth", "fortieth", "fiftieth", "sixtieth",
    "seventieth", "eightieth", "ninetieth",
})
_GROUP_SCALE_ORDINALS = frozenset(f"{scale}th" for scale in _GROUP_CARDINAL_SCALES)
_GROUP_AGE_APPROXIMATORS = frozenset({"something", "odd", "plus", "ish"})
_GROUP_COUNT_LABEL_PREFIXES = frozenset({"number", "unit"})
_COMPOUND_TAIL_WORD_RE = re.compile(r"\s+([^\W_]+)")
_GROUP_ARTICLES = frozenset({"a", "an", "the"})
_GROUP_POSTNOMINAL_MODIFIERS = frozenset({
    "backstage", "upstairs", "downstairs", "abroad", "nearby",
    "present", "available", "tonight", "today", "asleep", "awake",
    "waiting", "seated", "still",
})
_GROUP_PRE_MODIFIER_ADVERBS = frozenset({
    "almost", "half", "still", "already", "very", "quite",
})
_GROUP_LOCATION_INTENSIFIERS = frozenset({"just", "right", "far"})
_GROUP_NON_PARTICIPLE_ING_WORDS = frozenset({
    "thing", "bring", "fling", "sling", "sting", "cling", "swing", "bling",
    "string", "spring", "darling", "sibling", "fledgling", "foundling",
    "hireling", "weakling", "underling", "changeling", "earthling", "sapling",
    "yearling", "sterling", "shilling", "ceiling", "morning", "evening",
    "something", "anything", "everything", "nothing", "plaything",
    "herring", "starling", "whiting", "pudding", "wedding", "building",
    "dwelling", "being", "feeling", "viking", "eking", "meaning", "warning",
    "opening", "ending", "timing", "setting", "browning", "harding", "manning",
    "fielding", "golding", "kipling", "rowling", "turing", "irving", "fleming",
    "keating", "dowling", "spalding", "lansing", "cushing", "channing",
    "cumming", "burling", "stirling",
})
_GROUP_SHORT_ADVERBS = frozenset({"ably", "duly", "idly"})
_GROUP_NON_ADVERB_LY_WORDS = frozenset({
    "sally", "kelly", "billy", "molly", "polly", "dolly", "holly", "lilly",
    "nelly", "sully", "willy", "emily", "cicely", "kimberly", "beverly",
    "ashley", "bailey", "bradley", "riley", "wesley", "stanley", "shirley",
    "harley", "charley", "marley", "presley", "bentley", "shelly", "folly",
    "rally", "belly", "jelly", "bully", "gully", "early", "daily", "elderly",
    "friendly", "orderly", "lovely", "lonely", "likely", "deadly", "lively",
    "costly", "sickly",
})
_GROUP_SINGULAR_ROLE_HEADS = frozenset({
    "leader", "director", "member", "conductor", "monitor", "soloist", "guide",
    "therapist", "medic", "doctor", "nurse", "guard", "soldier", "officer",
    "warden", "steward", "usher", "porter", "clerk", "aide", "assistant",
    "attendant", "agent", "inspector", "detective", "liaison", "secretary",
    "treasurer", "president", "librarian", "archivist", "historian", "scholar",
    "teacher", "instructor", "mentor", "tutor", "trainer", "coach", "student",
    "pupil", "apprentice", "intern", "recruit", "volunteer", "veteran",
    "organist", "pianist", "violinist", "cellist", "flutist", "vocalist",
    "chorister", "accompanist", "choreographer", "musician", "performer",
    "composer", "producer", "actor", "actress", "mistress", "soprano", "alto",
    "tenor", "baritone", "bass", "chief", "boss", "head", "lead", "star",
    "host", "child", "lady", "gentleman", "parent", "mother", "father",
    "brother", "sister", "son", "daughter", "cousin", "uncle", "aunt",
    "friend", "neighbor", "neighbour", "stranger", "visitor", "guest",
    "partner", "rival", "elder", "chaplain", "priest", "surgeon", "physician",
    "dentist", "pharmacist", "scientist", "engineer", "architect", "mechanic",
    "technician", "counselor", "counsellor", "advisor", "analyst", "critic",
    "lawyer", "attorney", "judge", "constable", "sheriff", "bailiff",
    "prosecutor", "diplomat", "envoy", "ambassador", "chancellor", "dean",
    "principal", "mayor", "governor", "senator", "minister", "pilot", "driver",
    "chef", "cook", "butler", "maid", "servant", "tailor", "barber",
    "carpenter", "smith", "sentry", "spy", "scout", "founder", "owner",
    "sponsor", "patron", "client", "patient", "witness", "observer",
    "spectator", "bystander", "onlooker", "delegate", "representative",
    "supervisor", "coordinator", "controller", "organizer", "planner",
    "operator", "handler", "announcer", "presenter", "reporter", "editor",
    "author", "poet", "bard", "artist", "painter", "sculptor", "drummer",
    "trumpeter", "sergeant", "lieutenant", "commander", "marshal", "corporal",
    "admiral", "general", "colonel", "major", "knight", "squire", "duke",
    "lord", "prince", "king", "queen", "princess", "baron", "earl",
    "person", "citizen", "villager", "resident", "passenger", "prisoner",
    "inmate", "suspect", "victim", "survivor", "hero", "heroine", "matron",
})
_GROUP_SINGULAR_ROLE_SUFFIXES = (
    "person", "man", "woman", "boy", "girl", "master", "mistress",
    "keeper", "maker", "watcher", "worker", "holder", "bearer", "seeker",
    "finder", "caller", "teller", "writer", "singer", "dancer", "player",
    "speaker", "leader", "director", "conductor", "manager", "officer",
    "captain", "member", "liaison", "hand",
)
_GROUP_OR_PLURAL_HEAD_WORDS = frozenset({
    "family", "families", "couple", "couples", "pair", "pairs", "duo", "trio", "quartet", "quintet",
    "people", "folk", "folks", "men", "women", "gentlemen", "ladies", "children", "kids",
    "boys", "girls", "parents", "siblings", "brothers", "sisters", "sons", "daughters",
    "cousins", "relatives", "friends", "neighbors", "neighbours", "strangers", "visitors",
    "guests", "servants", "maids", "workers", "soldiers", "guards", "officers", "sailors",
    "students", "pupils", "villagers", "citizens", "others", "elders", "members",
    "passengers", "prisoners", "witnesses", "speakers", "onlookers", "bystanders",
    "triplets", "quadruplets", "team", "crew", "gang", "band", "party", "committee",
    "council", "court", "jury", "audience", "mob", "staff", "class", "clan", "tribe",
    "household", "troop", "troops", "squad", "company", "assembly", "congregation",
    "clergy", "police", "priests", "bandits", "choir", "panel",
    "knights", "fans", "supporters", "followers", "admirers", "doctors",
})
_GROUP_TITLE_PLURAL_EXCEPTIONS = frozenset({"friends", "boys"})
_GROUP_TITLE_ASSOCIATE_PLURALS = frozenset({"fans", "admirers", "supporters", "followers"})
_GROUP_TITLE_MODIFIER_TITLES = frozenset({"lady", "lord"})
_GROUP_PLURAL_DETERMINERS = frozenset({
    "all", "both", "some", "several", "many", "few", "these", "those",
})
_GROUP_LEADING_DETERMINERS_WITH_COUNT = frozenset({
    "a", "my", "your", "his", "her", "its", "our", "their",
})
_GROUP_EXCLUDED_PERSONAL_TITLES = frozenset({
    "mr", "mrs", "miss", "ms", "dr", "sir", "lady", "lord", "captain", "capt",
    "major", "colonel", "col", "general", "gen", "professor", "prof", "rev",
    "lt", "sgt", "fr", "st", "father", "mother", "uncle", "aunt",
})
_GROUP_POSSESSIVE_RE = re.compile(r"(?:'S|\u2019S|S'|S\u2019)\s+")
_GROUP_CROSS_POSSESSIVE_AND_RE = re.compile(r"\b\w+\s+AND\b")
_GROUP_SINGULAR_MEN_WORDS = frozenset({
    "specimen", "abdomen", "regimen", "stamen", "acumen", "bitumen",
    "cyclamen", "dolmen", "foramen", "albumen", "brahmen", "carmen",
})
_GROUP_SINGULAR_S_ENDINGS = ("ss", "us", "is", "os", "as")
_GROUP_SINGULAR_S_WORDS = frozenset({"corps", "series", "species", "news", "lens"})
_GROUP_SINGULAR_S_NAMES = frozenset({
    "charles", "james", "agnes", "giles", "miles", "jules", "frances",
    "moses", "jacques", "georges", "hans", "lars", "niels", "jens", "anders",
})
_GROUP_SINGULAR_SURNAMES = frozenset({"holmes", "jones", "adams"})


def _split_cardinal_token(word):
    """Return cardinal atoms for one hyphen-normalized token, or None if not a pure cardinal."""
    atoms = []
    for part in word.split("-"):
        if _GROUP_DIGIT_COUNT_RE.fullmatch(part):
            atoms.append(int(_GROUP_DIGIT_SEPARATOR_RE.sub("", part)))
        elif (part in _GROUP_CARDINAL_UNITS
              or part in _GROUP_CARDINAL_TENS
              or part in _GROUP_CARDINAL_SCALES):
            atoms.append(part)
        else:
            return None
    return tuple(atoms)


def _eval_cardinal_atoms(atoms):
    """Evaluate a cardinal atom sequence to a non-negative integer, or None when invalid."""
    total = 0
    current = 0
    has_current = False
    after_scale = False
    for atom in atoms:
        if isinstance(atom, int):
            if has_current:
                return None
            current = atom
            has_current = True
            after_scale = False
        elif atom in _GROUP_CARDINAL_TENS:
            if has_current and current % 100 != 0:
                return None
            current += _GROUP_CARDINAL_TENS[atom]
            has_current = True
            after_scale = False
        elif atom in _GROUP_CARDINAL_UNITS:
            value = _GROUP_CARDINAL_UNITS[atom]
            if has_current and not (
                (current % 100 == 0 and value > 0)
                or (current % 100 >= 20 and current % 10 == 0 and 1 <= value <= 9)
            ):
                return None
            current += value
            has_current = True
            after_scale = False
        else:
            scale = _GROUP_CARDINAL_SCALES[atom]
            multiplier = current if has_current else 1
            if scale in (12, 20, 100):
                if has_current and (current >= 100 or after_scale):
                    return None
                current = multiplier * scale
                has_current = True
            else:
                total += multiplier * scale
                current = 0
                has_current = False
            after_scale = True
    return total + current


def _consume_cardinal_span(tokens, start):
    """Consume the longest valid cardinal span at ``start``; return ``(value, end)`` or ``(None, start)``."""
    first = _split_cardinal_token(tokens[start])
    if first is None:
        return None, start
    best_val = _eval_cardinal_atoms(first)
    if best_val is None:
        return None, start
    atoms = list(first)
    end = start + 1
    while end < len(tokens):
        nxt = _split_cardinal_token(tokens[end])
        if nxt is None:
            break
        candidate = atoms + list(nxt)
        val = _eval_cardinal_atoms(candidate)
        if val is None:
            break
        atoms = candidate
        best_val = val
        end += 1
    return best_val, end


def _iter_unprefixed_cardinal_spans(tokens):
    """Yield ``(start, end, value)`` for maximal cardinal spans not preceded by ``number``/``unit``."""
    i = 0
    while i < len(tokens):
        value, end = _consume_cardinal_span(tokens, i)
        if value is not None:
            if not (i and tokens[i - 1] in _GROUP_COUNT_LABEL_PREFIXES):
                yield i, end, value
            i = end
        else:
            i += 1


def _has_plural_modifier(modifiers):
    """Return ``(has_plural, starts_with_plural)`` for hyphen-normalized modifier tokens."""
    has_plural = False
    starts_with_plural = False
    for start, _, value in _iter_unprefixed_cardinal_spans(modifiers):
        if value >= 2:
            has_plural = True
            if start == 0:
                starts_with_plural = True
    for i, word in enumerate(modifiers):
        if word in _GROUP_PLURAL_DETERMINERS:
            has_plural = True
            if i == 0:
                starts_with_plural = True
    return has_plural, starts_with_plural


def _normalize_group_dashes(text, *, separate_names=False):
    """Normalize spelling hyphens to ``-``; map other Unicode dashes to space when separating."""
    separator = " " if separate_names else "-"
    return "".join(
        "-" if char in _GROUP_SPELLING_HYPHENS else separator if unicodedata.category(char) == "Pd" else char
        for char in text
    )


def _is_hyphenated_compound_ordinal(value, part):
    """True when ``part`` completes a valid hyphenated English ordinal after ``value``."""
    if part in _GROUP_SCALE_ORDINALS:
        return True
    if part in _GROUP_UNIT_ORDINALS:
        return value >= 20 and value % 10 == 0
    if part in _GROUP_TENS_OR_TEENS_ORDINALS:
        return value % 100 == 0
    return False


def _is_hyphenated_compound_age(rest):
    """True when ``rest`` finishes a singular compound age ending in ``old``."""
    if len(rest) < 2 or rest[-1] != "old":
        return False
    prefix = rest[:-2]
    if not prefix:
        return (_consume_cardinal_span(rest, 0)[0] is None
                and rest[0] not in _GROUP_PLURAL_DETERMINERS)
    return (prefix == ["or", "so"]
            or (len(prefix) == 1 and prefix[0] in _GROUP_AGE_APPROXIMATORS))


def _iter_group_tokens(text):
    """Separate leading counts from words, keeping true hyphenated adjectives and ordinals intact."""
    for word in _GROUP_COMPOUND_TOKEN_RE.findall(_normalize_group_dashes(text.lower(), separate_names=True)):
        parts = word.split("-")
        while len(parts) > 1:
            if parts[0] in _GROUP_PLURAL_DETERMINERS:
                if parts[0] == "many" and len(parts) == 2 and parts[1].endswith("ed"):
                    break
                yield parts[0]
                parts = parts[1:]
                continue
            value, count_end = _consume_cardinal_span(parts, 0)
            if value is None or count_end == len(parts):
                break
            rest = parts[count_end:]
            # Keep singular modifiers intact: TWO-FACED, TWENTY-FIRST(-RANKED), and (THIRTY-SOMETHING-)YEAR-OLD.
            if ((len(rest) == 1 and (rest[0].endswith("ed")
                                     or _is_hyphenated_compound_ordinal(value, rest[0])))
                    or (len(rest) == 2 and _is_hyphenated_compound_ordinal(value, rest[0])
                        and rest[1].endswith("ed"))
                    or _is_hyphenated_compound_age(rest)):
                break
            yield "-".join(parts[:count_end])
            parts = rest
        yield "-".join(parts)


def _is_present_participle(word):
    """True when ``word`` looks like an English present participle rather than a noun."""
    return len(word) >= 5 and word.endswith("ing") and word not in _GROUP_NON_PARTICIPLE_ING_WORDS


def _is_adverb_modifier(word):
    """True when ``word`` looks like an ``-ly`` adverb rather than a noun or name."""
    if word in _GROUP_SHORT_ADVERBS:
        return True
    return (len(word) >= 5 and word.endswith("ly")
            and word not in _GROUP_OR_PLURAL_HEAD_WORDS
            and word not in _GROUP_NON_ADVERB_LY_WORDS)


def _is_trailing_participle(word_matches, head_text):
    """True when the final token in ``word_matches`` is a trailing participial modifier."""
    last = word_matches[-1]
    if not _is_present_participle(last.group().lower()):
        return False
    if word_matches[-2].group().lower() in _GROUP_ARTICLES:
        return False
    return not (last.start() > 0 and head_text[last.start() - 1] in _GROUP_HYPHENS)


def _strip_trailing_modifiers(head_text, word_matches):
    """Pop trailing postnominal modifiers, participles, and modifying adverbs."""
    trimmed = False
    while len(word_matches) > 1:
        last = word_matches[-1].group().lower()
        if last in _GROUP_POSTNOMINAL_MODIFIERS or _is_trailing_participle(word_matches, head_text):
            word_matches.pop()
            trimmed = True
            while (len(word_matches) > 1
                   and _is_adverb_modifier(word_matches[-1].group().lower())):
                word_matches.pop()
            continue
        if (len(word_matches) > 2
                and _is_adverb_modifier(last)
                and (word_matches[-2].group().lower() in _GROUP_POSTNOMINAL_MODIFIERS
                     or _is_trailing_participle(word_matches[:-1], head_text))):
            word_matches.pop()
            word_matches.pop()
            trimmed = True
            continue
        break
    return word_matches, trimmed


def _is_singular_role_head(word):
    """True when ``word`` denotes a singular person role modified by a collective noun."""
    if word in _GROUP_OR_PLURAL_HEAD_WORDS or _GROUP_KEYWORD_RE.fullmatch(word.upper()):
        return False
    return word in _GROUP_SINGULAR_ROLE_HEADS or word.endswith(_GROUP_SINGULAR_ROLE_SUFFIXES)


def _get_compound_modifier_spans(head_text):
    """Return ``(start, end)`` spans of hyphenated tokens with a compound-modifier preposition."""
    spans = []
    for span in _GROUP_HYPHENATED_SPAN_RE.finditer(head_text):
        if any(
            part.group().lower() in _GROUP_PREPOSITIONS
            and _is_compound_modifier_preposition(head_text, part.start(), part.end())
            for part in _GROUP_WORD_TOKEN_RE.finditer(head_text, span.start(), span.end())
        ):
            spans.append((span.start(), span.end()))
    return tuple(spans)


def _has_non_modifier_group_keyword(word_matches, head_text):
    """True when any base group keyword in ``word_matches`` is not modifying a singular role."""
    phrase = [match.group().lower() for match in word_matches]
    head = phrase[-1]
    compound_spans = None
    for idx, word in enumerate(phrase):
        if not _GROUP_KEYWORD_RE.fullmatch(word.upper()):
            continue
        if word not in _GROUP_COLLECTIVE_ADJUNCT_KEYWORDS:
            return True
        if not _is_singular_role_head(head):
            return True
        for match in word_matches[idx + 1:-1]:
            tok = match.group().lower()
            if tok in _GROUP_PREPOSITIONS or tok in _GROUP_ARTICLES:
                if compound_spans is None:
                    compound_spans = _get_compound_modifier_spans(head_text)
                if any(start <= match.start() < end for start, end in compound_spans):
                    continue
                return True
            if (tok in _GROUP_POSTNOMINAL_MODIFIERS
                    or tok in _GROUP_RELATIVE_PRONOUNS
                    or _is_present_participle(tok)
                    or (len(tok) >= 4 and tok.endswith("ed"))):
                return True
    return False


def _is_titled_group_head(phrase, head):
    """True when a phrase containing a personal title prefix still denotes a group."""
    title_idx = max(i for i, tok in enumerate(phrase[:-1]) if tok in _GROUP_EXCLUDED_PERSONAL_TITLES)
    if head in _GROUP_TITLE_ASSOCIATE_PLURALS:
        return True
    after_title = phrase[title_idx + 1:]
    is_titled_occupation = (
        (phrase[title_idx] in _GROUP_TITLE_MODIFIER_TITLES and len(after_title) == 1)
        or (len(after_title) >= 3 and sum(len(tok) > 1 for tok in after_title) >= 2)
    )
    return (is_titled_occupation
            and head in _GROUP_OR_PLURAL_HEAD_WORDS
            and head.endswith("s")
            and head not in _GROUP_TITLE_PLURAL_EXCEPTIONS)


def _is_compound_modifier_preposition(label, start, end):
    """True when a hyphen-attached preposition belongs to a compound modifier or prefix."""
    before_hyphen = start > 0 and label[start - 1] in _GROUP_HYPHENS
    after_hyphen = end < len(label) and label[end] in _GROUP_HYPHENS
    if not before_hyphen and not after_hyphen:
        return False
    if not before_hyphen:
        # IN-CROWD can itself be the noun. After an established plural head,
        # ON-CALL or OUTSIDE-THE-GATE instead starts a description.
        prefix = _GROUP_WORD_TOKEN_RE.findall(label[:start].lower())
        if all(word in _GROUP_ARTICLES
               or word in _GROUP_PLURAL_DETERMINERS
               or _consume_cardinal_span([word], 0)[0] is not None
               for word in prefix):
            return True
        head_prefix, has_possessive, _ = get_speaker_head_after_possessive(label[:start])
        if is_plural_speaker_head(head_prefix, preposition=label[start:end].lower(),
                                  has_possessive=has_possessive):
            return False
    # Look beyond the whole hyphenated token. A following noun makes it
    # pre-nominal; modifiers before a preposition, article, postnominal
    # modifier, trailing participle, or clause end do not.
    following = _COMPOUND_TAIL_WORD_RE.search(label, end)
    skipped_modifier = False
    while following:
        word = following.group(1).lower()
        if word in _GROUP_PREPOSITIONS or word in _GROUP_POSTNOMINAL_MODIFIERS:
            return False
        nxt = _COMPOUND_TAIL_WORD_RE.match(label, following.end())
        nxt_word = nxt.group(1).lower() if nxt else None
        if _is_present_participle(word):
            skipped_modifier = True
            following = nxt
            continue
        if word not in _GROUP_OR_PLURAL_HEAD_WORDS and (
                _is_adverb_modifier(word) or word in _GROUP_PRE_MODIFIER_ADVERBS):
            skipped_modifier = True
            following = nxt
            continue
        if (word not in _GROUP_OR_PLURAL_HEAD_WORDS
                and word in _GROUP_LOCATION_INTENSIFIERS
                and nxt_word
                and (nxt_word in (_GROUP_PREPOSITIONS | _GROUP_POSTNOMINAL_MODIFIERS)
                     or nxt_word in _GROUP_PRE_MODIFIER_ADVERBS
                     or _is_present_participle(nxt_word)
                     or _is_adverb_modifier(nxt_word))):
            following = nxt
            continue
        if (skipped_modifier
                and (word in _GROUP_ARTICLES
                     or (word not in _GROUP_OR_PLURAL_HEAD_WORDS
                         and not _GROUP_KEYWORD_RE.fullmatch(word.upper())
                         and (not nxt_word
                              or nxt_word in (_GROUP_PREPOSITIONS | _GROUP_ARTICLES))))):
            return False
        return True
    return False


def get_speaker_label_head(label):
    """Return the phrase before the first preposition and the preposition itself."""
    for match in _GROUP_WORD_TOKEN_RE.finditer(label):
        word = match.group().lower()
        if word not in _GROUP_PREPOSITIONS:
            continue
        if _is_compound_modifier_preposition(label, match.start(), match.end()):
            continue
        prefix = _GROUP_WORD_TOKEN_RE.findall(label[:match.start()].lower())
        if (word != "of" and prefix and all(tok in _GROUP_ARTICLES for tok in prefix)
                and _COMPOUND_TAIL_WORD_RE.search(label, match.end())):
            continue
        return label[:match.start()], word
    return label, None


def has_group_speaker_marker(label):
    """Check separators and explicit performance tags anywhere in an uppercase label."""
    return "/" in label or "&" in label or "+" in label or bool(_GROUP_PAREN_TAG_RE.search(label))


def get_speaker_head_after_possessive(head_text):
    """Strip leading possessives from an uppercase head phrase and flag cross-possessive AND."""
    possessives = list(_GROUP_POSSESSIVE_RE.finditer(head_text))
    if not possessives:
        return head_text, False, False
    has_cross_and = bool(_GROUP_CROSS_POSSESSIVE_AND_RE.search(
        head_text[possessives[0].end():possessives[-1].start()]))
    return head_text[possessives[-1].end():], True, has_cross_and


def is_plural_speaker_head(head_text, *, preposition=None, has_possessive=False,
                           any_preposition_quantifier=False):
    """True when an uppercase speaker head phrase denotes multiple or collective speakers."""
    word_matches = list(_GROUP_WORD_TOKEN_RE.finditer(head_text))
    if not word_matches:
        return False
    word_matches, trimmed = _strip_trailing_modifiers(head_text, word_matches)
    if trimmed:
        head_text = head_text[:word_matches[-1].end()]
    phrase = [match.group().lower() for match in word_matches]
    head = phrase[-1]
    if any(tok in _GROUP_EXCLUDED_PERSONAL_TITLES for tok in phrase[:-1]):
        return _is_titled_group_head(phrase, head)
    head_tokens = list(_iter_group_tokens(head_text))
    modifiers = head_tokens[:-1]
    has_plural_determiner, starts_with_plural_count = _has_plural_modifier(modifiers)
    if head in _GROUP_EXCLUDED_PERSONAL_TITLES and not has_plural_determiner:
        return False
    if preposition == "of" or any_preposition_quantifier:
        if (head in (_GROUP_PLURAL_DETERMINERS | {"most"})
                and (preposition == "of" or has_possessive
                     or phrase[0] == "the" or len(head_tokens) == 1
                     or phrase[0] in _GROUP_PLURAL_DETERMINERS)):
            return True
        if any(
            end == len(head_tokens) and value >= 2
            and (preposition == "of" or start == 0 or has_possessive
                 or phrase[0] == "the" or phrase[0] in _GROUP_PLURAL_DETERMINERS
                 or (head_tokens[0] in _GROUP_LEADING_DETERMINERS_WITH_COUNT
                     and head in _GROUP_CARDINAL_SCALES))
            for start, end, value in _iter_unprefixed_cardinal_spans(head_tokens)
        ):
            return True
    if head in _GROUP_OR_PLURAL_HEAD_WORDS:
        return True
    # Preserve name boundaries (AIDE—WES) separately from the normalized
    # count tokens. An explicit count can qualify a compound like TWO EX–MRS.
    last_word = next(
        (word for word in reversed(head_text.split()) if _GROUP_WORD_TOKEN_RE.search(word)),
        "")
    last_word = _normalize_group_dashes(last_word, separate_names=not has_plural_determiner)
    if not has_plural_determiner:
        last_word = last_word.rsplit(" ", 1)[-1].rstrip("-")
    single_word_before_prep = bool(preposition and len(head_text.split()) == 1)
    if not (has_possessive or phrase[0] in ("the", "other", "most")
            or starts_with_plural_count
            or single_word_before_prep
            or (has_plural_determiner and (
                "-" in last_word
                or phrase[0] in _GROUP_LEADING_DETERMINERS_WITH_COUNT))):
        return False
    if len(head) >= 6 and head.endswith("men") and head not in _GROUP_SINGULAR_MEN_WORDS:
        return True
    head_len = len(last_word) if "-" in last_word and len(head) >= 2 else len(head)
    return (head_len >= 4 and head.endswith("s")
            and head not in _GROUP_SINGULAR_S_WORDS
            and head not in _GROUP_SINGULAR_S_NAMES
            and (has_plural_determiner or head not in _GROUP_SINGULAR_SURNAMES)
            and not head.endswith(_GROUP_SINGULAR_S_ENDINGS))


def is_group_speaker_label(name):
    """True if a speaker label denotes multiple characters speaking together
    (e.g. 'RAM AND REM', 'EMILIA/PUCK (DUAL)', 'TWINS', 'CROWD'). Such labels must
    never be merged into a single character — that would collapse two voices into one."""
    n = (name or "").upper()
    if has_group_speaker_marker(n):
        return True
    if re.search(r"\bAND\b", n):
        return True
    if not _GROUP_KEYWORD_RE.search(n):
        return False
    head, preposition = get_speaker_label_head(n)
    word_matches = list(_GROUP_WORD_TOKEN_RE.finditer(head))
    if not word_matches:
        # Direction phrases such as IN UNISON have no speaker before the preposition.
        return True
    head, has_possessive, _ = get_speaker_head_after_possessive(head)
    word_matches = list(_GROUP_WORD_TOKEN_RE.finditer(head))
    if word_matches:
        trimmed_matches, _ = _strip_trailing_modifiers(head, word_matches)
        if _has_non_modifier_group_keyword(trimmed_matches, head):
            return True
    return is_plural_speaker_head(
        head, preposition=preposition, has_possessive=has_possessive,
        any_preposition_quantifier=True)


def is_speaker_merge_allowed(variant, canonical):
    """Protect narration and groups, allowing the same group's spelling.

    Protected labels are compared by the same NFC/casefold/word identity the
    alias index uses, so ``UN-KNOWN``/``un known`` cannot be used as a spelling
    variant to launder a merge into UNKNOWN (#2203-adjacent reserved-edge bug).
    """
    protected_keys = {_identity_key(name) for name in (
        "NARRATOR", "NARRATION", "NARRATIVE", "UNKNOWN")}
    if (_identity_key(variant) in protected_keys
            or _identity_key(canonical) in protected_keys):
        return False
    if is_group_speaker_label(variant) or is_group_speaker_label(canonical):
        first = get_normalized_speaker_label(
            get_case_folded(unicodedata.normalize("NFC", variant)))
        second = get_normalized_speaker_label(
            get_case_folded(unicodedata.normalize("NFC", canonical)))
        return first == second
    return True


def _get_alias_roots(mapping, *, allowed_edge=None):
    """Return terminal labels and variants whose paths reach a cycle.

    Every step asks the shared ordered index over the registry's sources AND
    targets (`get_alias_resolution_index`), so the fold is a fallback here too:
    a target or a cast label main's key finds stops the walk, and only a name
    main's key cannot find may follow a fold-only edge (#2464 r6 B2). That keeps
    main's answer for `{"AL": "JOSÉ", "JOSE": "BOB"}`: `AL` stops on `JOSÉ`
    and only `JOSE` reaches `BOB`. With allowed_edge, traversal stops at an edge
    it refuses and reports that edge's canonical as the terminal label. Callers
    that pass no predicate keep the permissive legacy read behaviour.
    """
    index = get_alias_resolution_index(mapping)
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
            following = _get_alias_chain_source(canonical, index)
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


def get_validated_alias_graph(value):
    """Return a structurally valid alias map, refusing existing cycles."""
    mapping = get_validated_alias_map(value)
    _, cyclic = _get_alias_roots(mapping)
    if cyclic:
        raise ValueError("alias registry contains a cycle reached from " +
                         ", ".join(sorted(cyclic)))
    return mapping


def get_saveable_alias_graph(value):
    """Validate an alias graph for publication, refusing protected merges.

    Reads stay permissive (get_validated_alias_graph, get_resolved_speaker_merge_map)
    so a legacy registry holding an UNKNOWN edge remains readable and never folds
    that edge. Only a write that introduces a protected narrator/UNKNOWN/group
    merge is refused, on either side of the pair.
    """
    mapping = get_validated_alias_graph(value)
    for variant, canonical in mapping.items():
        if not is_speaker_merge_allowed(variant, canonical):
            raise ValueError(f"protected speaker mapping '{variant}' -> '{canonical}' cannot be saved")
    return mapping


def get_resolved_speaker_merge_map(mapping):
    """Flatten alias chains; omit cycles and every alias leading into one.

    Every edge is checked with is_speaker_merge_allowed, not only the two
    endpoints (#1801): resolution stops before a protected narrator/group
    edge, so flattening cannot launder one. An unprotected prefix survives.
    """
    mapping = get_validated_alias_map(mapping)
    _, cyclic = _get_alias_roots(mapping)
    for variant in sorted(cyclic):
        print(f"  [skip] alias cycle reached from {get_log_safe_value(variant, allow_label=False)}")
    # Same traversal decision as `_get_alias_roots`: the ordered index over
    # sources and targets, so a target/roster label stops a fold-only hop
    # (#2464 r6 B2).
    index = get_alias_resolution_index(mapping)
    resolved = {}
    for variant in mapping:
        if variant in cyclic:
            continue
        current = target = variant
        while True:   # terminates: variants outside `cyclic` reach a root
            canonical = mapping[current]
            if not is_speaker_merge_allowed(current, canonical):
                break
            target = canonical
            following = _get_alias_chain_source(canonical, index)
            if following is None or following == current:
                break
            current = following
        if target != variant and is_speaker_merge_allowed(variant, target):
            resolved[variant] = target
    return resolved


def get_safe_alias_proposals(proposal_maps, roster, existing_aliases=None, flatten=True):
    """Return safe proposals, protecting existing human keys and roots.

    A human decision covers its own main keys outright. A folded collision
    protects a proposal only when the fold is what made it (the variant and its
    target do not share main's key), so an accent/case pair main already linked
    is not refused because some other human root happens to fold onto it
    (#2464 r7 B3). This guard is a write rule and stays conservative; the
    persona path designs any speaker it drops.

    With flatten=False, retain proposed edges after validating their terminal
    roots so a later locked check can follow intervening human root changes.
    """
    current = get_validated_alias_graph({} if existing_aliases is None else existing_aliases)
    human_roots, _ = _get_alias_roots(current, allowed_edge=is_speaker_merge_allowed)
    human_keys = {_identity_key(variant) for variant in current}
    human_keys.update(_identity_key(root) for root in human_roots.values())
    # Main's own guard, per main key: the spellings a human decision already
    # covers. The folded guard below is only consulted for a proposal the fold
    # itself made (`main_key(variant) != main_key(canonical)`), so a main-key
    # alias such as `Jose -> JOSE` is never refused because a different human
    # root (`Josè`) shares its folded identity (#2464 r7 B3).
    human_main_keys = {_main_identity_key(variant) for variant in current}
    human_main_keys.update(_main_identity_key(root)
                           for root in human_roots.values())
    choices, conflicts = {}, set()
    for proposals in proposal_maps:
        # Main-key proposals first: when two spellings of one folded identity
        # propose the same character, the pair main's key already links is the
        # one to follow. A fold-only variant must not take the alias from the
        # exact spelling the script actually used (#2464 r7 B3).
        ranked = sorted(
            _get_alias_shape_map(proposals).items(),
            key=lambda pair: _main_identity_key(pair[0]) != _main_identity_key(pair[1]))
        for variant, canonical in ranked:
            key = _identity_key(variant)
            main_key = _main_identity_key(variant)
            fold_only = main_key != _main_identity_key(canonical)
            if (main_key in human_main_keys
                    or (fold_only and key in human_keys) or key in conflicts):
                continue
            if not is_speaker_merge_allowed(variant, canonical):
                print(f"  [skip] protected speaker mapping {get_log_safe_value(variant, allow_label=False)}"
                      f" -> {get_log_safe_value(canonical, allow_label=False)}")
                continue
            previous = choices.get(key)
            if previous and _identity_key(previous[1]) != _identity_key(canonical):
                choices.pop(key)
                conflicts.add(key)
                print(f"  [skip] conflicting automatic alias targets for {get_log_safe_value(variant, allow_label=False)}")
                continue
            choices.setdefault(key, (variant, canonical))
    proposed = dict(choices.values())
    combined = dict(proposed)
    combined.update(current)
    roots, cyclic = _get_alias_roots(combined, allowed_edge=is_speaker_merge_allowed)
    allowed_roots = list(roster) + list(human_roots.values())
    safe = {}
    for variant in proposed:
        if variant in cyclic:
            print(f"  [skip] alias cycle reached from {get_log_safe_value(variant, allow_label=False)}")
            continue
        canonical = roots[variant]
        root = resolve_speaker_label(canonical, allowed_roots)
        if root is None:
            print(f"  [skip] alias target {get_log_safe_value(canonical, allow_label=False)} is not a roster or human-approved root")
            continue
        if variant != root and is_speaker_merge_allowed(variant, root):
            safe[variant] = root if flatten else proposed[variant]
    return safe
