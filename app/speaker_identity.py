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
from itertools import groupby

from english_noun_heads import HUMAN_ROLE_NOUNS
from lazy_regex import lazy_compile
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


@functools.lru_cache(maxsize=4096)
def get_person_key(name):
    """The words of a name without case and accents, and the text between them unchanged.

    `get_speaker_identity_key` alone also drops spaces and punctuation, so it reads
    ANNA BELL and ANN ABELL as one name. An empty key names nobody.
    """
    runs = groupby(get_normalized_speaker_label(name),
                   lambda char: char.isalnum() or unicodedata.category(char)[0] in "MC")
    return tuple(get_speaker_identity_key("".join(run)) if is_word else "".join(run)
                 for is_word, run in runs)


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


_GROUP_KEYWORD_RE = lazy_compile(r"\b(DUAL|CHORUS|TWINS|CROWD|GROUP|UNISON|BOTH|EVERYONE|TOGETHER|VOICES)\b")

# Singular person nouns that HUMAN_ROLE_NOUNS lacks. Saved chunk layouts depend on that set, so add new nouns here.
# Leave out a noun that can also name a group, a plural or a count: VOICE, HEAD, HOST, YOUTH, CHIEF, COUNT, TENOR.
_EXTRA_PERSON_NOUNS = frozenset("""
    agent banker baron bartender boss captain chairman coach coachman colonel conductor director doctor driver duchess
    duke elder engineer fellow footman founder genius gentleman governor guide heckler heiress hero hostess jester king
    lad lady landlady landlord leader lieutenant lord manager master member minister newcomer official owner peasant
    person photographer pickpocket president prince princess prisoner queen reporter schoolmaster scout secretary
    soloist speaker spokesman superintendent tinker
""".split())

# Each word of a label that mentions a group becomes one letter: N person noun, T title, D determiner, P preposition,
# K or C group word. "-" is a counting word, which keeps the group answer wherever it stands.
_LABEL_WORD_CLASSES = {
    # GUARD can be a body of guards. The other four are plurals.
    **{noun.upper(): "N" for noun in _EXTRA_PERSON_NOUNS | (
        HUMAN_ROLE_NOUNS - {"children", "guard", "men", "people", "women"})},
    **dict.fromkeys("MR MR. MRS MRS. MS MS. MISS DR DR. SIR".split(), "T"),
    **dict.fromkeys("THE A AN THIS THAT MY YOUR HIS HER OUR THEIR".split(), "D"),
    # The prepositions in cast_list, without WITH and BY: those can bring in a second speaker.
    **dict.fromkeys("OF IN FROM ON AT FOR TO WITHOUT INTO ONTO UPON OVER UNDER NEAR BEHIND BESIDE ABOUT AROUND "
                    "BETWEEN THROUGH".split(), "P"),
    **dict.fromkeys("TWINS CROWD GROUP".split(), "K"),
    "CHORUS": "C",
    # A test checks these against the number tables in cast_list. ONE is left out: ONE MAN IN THE CROWD is one person.
    **dict.fromkeys("EVERY EACH ANY NO EITHER NEITHER ALL SOME SEVERAL MANY FEW MOST THESE THOSE WHICHEVER WHATEVER "
                    "MULTIPLE VARIOUS NUMEROUS SUNDRY COUPLE ZERO TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN "
                    "TWELVE THIRTEEN FOURTEEN FIFTEEN SIXTEEN SEVENTEEN EIGHTEEN NINETEEN TWENTY THIRTY FORTY FIFTY "
                    "SIXTY SEVENTY EIGHTY NINETY DOZEN HUNDRED THOUSAND MILLION BILLION TRILLION QUADRILLION "
                    "QUINTILLION SEXTILLION SEPTILLION OCTILLION NONILLION DECILLION".split(), "-"),
}
# The head is a title and a name, or a person noun after at most a determiner, an owner and one describing word.
# Only objects may follow: OF THE OLD KING, IN THE CHORUS, IN CROWD. "IN CHORUS" means people speak together. A word
# right before the group word can be part of a group's name: THE MAN IN THE MOON GROUP.
_ONE_PERSON_SHAPE_RE = lazy_compile(r"(?:T[NW]|D?(?:[NTW]?O)?W?N|DNN)(?:P(?:D[LNW]{1,2}|DC|D?K))*")


def _get_label_word_class(word):
    """Return a word's letter from the table. Other words are O for an owner, L for a plural look or W if plain.
    A word with any other character, with a group word inside it, or made of counting words is "-"."""
    stem = re.sub(r"'S?\Z", "", word)
    kind = _LABEL_WORD_CLASSES.get(stem)
    if kind is None:
        if not re.fullmatch(r"[A-Z]+(?:-[A-Z]+)*", stem) or _GROUP_KEYWORD_RE.search(stem):
            return "-"
        if "-" in stem and all(part == "ONE" or _LABEL_WORD_CLASSES.get(part) == "-" for part in stem.split("-")):
            return "-"      # TWENTY-ONE, but not TWO-FACED or TWENTY-FIRST
        kind = "L" if re.search(r"(?:[A-RTV-Z]S|MEN|CHILDREN|PEOPLE)\Z", stem) else "W"
    return kind if stem == word else "O"


def _is_one_person_label(label):
    """True if an upper-case label that mentions a group clearly names one person, as in 'A MAN IN THE CROWD'."""
    words = label.replace("\u2019", "'").split()
    shape = "".join(map(_get_label_word_class, words))
    # THE MOTHER FATHER is two people. ELDER and FELLOW only describe the noun after them.
    if shape.startswith("DNN") and words[1] not in ("ELDER", "FELLOW"):
        return False
    return bool(_ONE_PERSON_SHAPE_RE.fullmatch(shape))


_ASCII_GROUP_SEPARATORS = ("/", "&", "+")
_GROUP_ALWAYS_SEPARATORS = _ASCII_GROUP_SEPARATORS + ("／", "＆", "＋")
# A middle dot can join parts of one name. Treat katakana and initials as evidence for that reading.
_MIDDLE_DOT_RE = lazy_compile("[\u30fb\uff65]")
_FOREIGN_NAME_PART_RE = lazy_compile("[\u30a1-\u30fa\u30fc-\u30fe\uff66-\uff9f]|^.?$")
# A Chinese transliteration sometimes uses the Japanese dot instead of ·.
# Look for two distinct transcription syllables in one part. 李华・张华 shares just 华. A recognized full name can contain two, as in 刘德华.
_ZH_TRANSCRIPTION_SYLLABLES = frozenset(
    "阿埃艾爱愛奥奧安昂巴贝貝比宾賓波布查丹德迪顿頓多尔爾法菲夫弗福格哈赫华華吉杰傑卡凯凱科克肯拉莱萊兰蘭"
    "雷勒莉丽麗里利廉卢盧罗羅洛马馬玛瑪梅米姆娜尼诺諾帕佩普乔喬契萨薩莎史斯索塔特托瓦威维維沃希亚亞伊约約泽澤兹茲")
_HAN_NAME_PART_RE = lazy_compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
# Two familiar family names can form a pair. A family and a given name form one speaker.
_JA_STANDALONE_SURNAMES = frozenset(
    ("佐藤 鈴木 高橋 田中 山本 山田 渡辺 伊藤 中村 加藤 清水 三浦 金子 久保 佐々木 吉田 斎藤 斉藤 池田 "
     "松本 井上 山口 木村 阿部 山崎 中島 前田 後藤 岡田 中川 石井 福田 太田 西村 坂本 青木 近藤 "
     "村上 藤田 橋本 山下 岡本 長谷川 藤井 松田 小川 中野 佐野 小野 原田 和田 石田 小林 石川 遠藤 藤原 "
     # These end like a given name: 松平・太郎 is one person.
     "松平 相馬 有馬 但馬 対馬 朝比奈 庄司 中里 大平 小平 安里 古里 尼子 益子 佐治 高平 富平 永里 吉里 米里 庄子 "
     "織田 豊臣 徳川 武田 上杉 明智 真田 伊達 毛利 島津 宮本 工藤 斎木 竹内 森田 柴田 酒井 横山 内田 高木 安藤 丸山 今井 "
     "河野 大野 菅原 千葉 野口 松井 渡部 服部 福島 星野 桜井 新井 上田 杉山 大塚 平野 増田 小島 坂田 志村").split()
)
# A title can stand before the dot: 課長補佐・鈴木一郎, 大学教授・张爱玲. A long label is therefore no evidence of a name.
# Ask for a known family name in front. 石川県知事 and 山口組長 are titles.
_JA_FULL_NAME_RE = lazy_compile(
    f"(?!伊達[男女者])(?:{'|'.join(sorted(_JA_STANDALONE_SURNAMES))})(?![県市町村区城組家藩])[一-龯々ぁ-ん]{{1,3}}"
)
_ZH_COMPOUND_SURNAME = "欧阳|歐陽|司马|司馬|诸葛|諸葛|上官"
# 程序员, 史学家 and 万事通 start with a rare family name too. So a full name must start with one of these.
_ZH_FULL_NAME_RE = lazy_compile(
    f"(?:(?:{_ZH_COMPOUND_SURNAME})[一-龯]{{1,2}}"
    "|[王李张張刘劉陈陳杨楊黄黃赵趙吴吳周徐孙孫马馬朱胡郭何林罗羅郑鄭梁谢謝宋许許韩韓冯馮邓鄧程曹彭曾肖蕭萧袁潘蒋蔣蔡余杜叶葉苏蘇"
    "魏吕呂丁沈姚卢盧姜崔谭譚陆陸汪廖贾賈韦韋邹鄒孟秦邱尹薛贺賀顾顧龚龔邵钱錢关關][一-龯]{2})"
)
# A noun can end like a given name: 元夫, 婿養子, 长子, 小舅子. A name can end like a role: 健人, 隼人. So each side of a dot
# must be a word from a short list. Any other word proves nothing, and the label then stays one person as before #3588.
_JA_GIVEN_START = (
    "幸裕良文清佳和秀勇優真俊友英洋広由春信正美茂忠利理眞尚宏浩克康勝芳晴龍徳久明松義昌弘哲孝純悠昭道成光一恵隆恭豊圭"
    "健智敏武治栄知竜富祐雅三静重淳雄寛泰満善政嘉千直伸保吉史章喜寿恒秋邦敬晃博修敦憲祥輝愛菊実佑里照建靖順京啓郁達朝"
    "藤常陽聖繁安剛辰盛貴誠功守慶将留仁幹典朋賢紀周貞篤雪景麻捷基鈴晶逸拓綾時庸玲充進米聡彰欣慎益淑房顕経潤亮匡禎香桃"
    "節謙高桂東礼寅琢彦彩夏福悦育諒志翔暢鶴佐耕晋得沙範素則永亀花涼廣数睦岩源徹儀麗加滋浅瑞薫平宣惠紘皓榮梨奈太澄衛弥"
    "昇亜延庄壽結梅総菜"
)
_JA_PERSON_NAME_RE = lazy_compile(
    # These words from the lists are nouns too. The last line has このこ and むすこ written with 子.
    "(?!(?:丈夫|勇夫|太夫|太子|太太|英雄|花郎|義子|実子|孝子|季子|里子|三子|可愛子|三助|高一|与太郎?"
    "|[こあどそ]の子|(?:わが|よい|いい|むす|ふた|すて|まい)子)$)"
    f"(?:[{_JA_GIVEN_START}][子介助馬美香奈恵雄彦一夫治也太輝菜乃里樹司平夏織衣]"
    f"|[{_JA_GIVEN_START}][{_JA_GIVEN_START}日々][子美香奈恵菜里織衣]|[{_JA_GIVEN_START}]?[一二三四五六七八九十太次史士志吾悟]郎"
    f"|[{_JA_GIVEN_START}]之[介助]|大[介助輝樹]|[ぁ-ん]{{1,2}}子)"
)
_ZH_DOT_SURNAMES = frozenset("王李张張刘劉陈陳杨楊黄黃赵趙吴吳周徐孙孫马馬朱胡郭郑鄭谢謝杜曹钱錢关關崔贺賀许許")
_ZH_SHORT_NAME_RE = lazy_compile(f"[{''.join(sorted(_ZH_DOT_SURNAMES))}][一-龯]")
# These nouns start with a family name. Keep names like 周树人, and titles after a name like 李夫人 and 王大人.
_ZH_PERSON_NOUN_RE = lazy_compile(
    "王[后妃爷爺子女族者母父兄弟上侯公将將国國储儲臣親孙孫姫姬]|[孙孫][子女儿兒娘媳婿婆]|[马馬][夫贼賊方丁主喰子倌匪帮幫贩販童仔弁番借]"
    "|[胡朱黄黃][人兵匪商僧女姬儿兒巾士童牛毛]|[谢謝贺賀]客|[赵趙郑鄭陈陳吴吳][人兵军軍]|[关關][兵吏员員]|曹[长長士司]|周公|徐娘"
    "|[一-龯]{2}[家者子员員匠兵贼賊]|[一-龯][^夫大树樹]人|[一-龯][^大]夫|[一-龯]帮主|曾祖[父母]|王太[后妃]|林务官|黄[花脸][女婆]"
)
_INDEXED_SPEAKER_RE = lazy_compile(r"[一-龯々]+(?:[A-Za-zＡ-Ｚａ-ｚ]|\d+)|[一-龯々]{2,}[甲乙丙丁]")      # Not 园丁 or 马丁.
_JA_HONORIFIC_ENDINGS = ("さん", "さま", "ちゃん", "くん", "様", "君", "氏")
_JA_EXPLICIT_SINGLE_COUNT_RE = lazy_compile(r"(?<![0-9一二三四五六七八九十百千])(?:ひとり|[一1][人名])$")
_HAS_CJK_OR_KANA_RE = lazy_compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_HAS_LATIN_OR_CYRILLIC_RE = lazy_compile(r"[A-Za-z\u00c0-\u024f\u0400-\u04ff]")
_MULTILINGUAL_PAREN_TAG_RE = lazy_compile(
    r"(?:\(\s*(?:合唱|齐声|齊聲|合声|合聲|斉唱|全員|全员|众人|眾人|みんな|二人|两人|兩人|一起|共同|"
    r"双人|雙人|多人|複数|群衆|群众|CHŒUR|CHOEUR|CHOR|CORO|ХОР|ХОРОМ|TOUS|TOUTES|ENSEMBLE|UNISSON|"
    r"ALLE|ZUSAMMEN|GEMEINSAM|EINSTIMMIG|TODOS|TODAS|JUNTOS|JUNTAS|UNÍSONO|UNISONO|ВСЕ|ВМЕСТЕ|"
    r"УНИСОН|TUTTI|TUTTE|INSIEME)\s*\)"
    r"|\uff08\s*(?:合唱|齐声|齊聲|合声|合聲|斉唱|全員|全员|众人|眾人|みんな|二人|两人|兩人|一起|共同|"
    r"双人|雙人|多人|複数|群衆|群众|CHŒUR|CHOEUR|CHOR|CORO|ХОР|ХОРОМ|TOUS|TOUTES|ENSEMBLE|UNISSON|"
    r"ALLE|ZUSAMMEN|GEMEINSAM|EINSTIMMIG|TODOS|TODAS|JUNTOS|JUNTAS|UNÍSONO|UNISONO|ВСЕ|ВМЕСТЕ|"
    r"УНИСОН|TUTTI|TUTTE|INSIEME)\s*\uff09)"
)
_CJK_CONJUNCTION_RE = lazy_compile(r"以及|および|及び|ならびに|並びに|[和与與及跟と]")
# 和 and 与 are also part of names and words: 佐々木与次郎, 佐藤和佳奈, 古埃及女王. So a person must follow: a frequent
# family name, 老王 or 小李, or (not after 及) a noun for a person.
_ZH_PERSON_START_RE = lazy_compile(
    "[王李张張刘劉陈陳杨楊黄黃赵趙吴吳周徐孙孫马馬朱胡郭何高林罗羅郑鄭梁谢謝宋唐许許韩韓冯馮邓鄧曹彭曾肖蕭萧田董袁潘于蒋蔣蔡余杜"
    "叶葉程苏蘇魏吕呂丁任沈姚卢盧姜崔钟鐘谭譚陆陸汪范金石廖贾賈韦韋付方白邹鄒孟熊秦邱江尹薛闫閻段雷侯龙龍史陶黎贺賀顾顧毛郝龚龔"
    f"邵万萬钱錢严嚴覃武戴莫孔向汤湯关關鲁魯施洪倪老小阿他她我你]|{_ZH_COMPOUND_SURNAME}"
    "|[一两兩二三四五六七八九十几幾1-9][个個名位]")
_ZH_PERSON_END_RE = lazy_compile("(?:[兵士人尚王后母父亲親长長师師爷爺]|公主|女儿|女兒|儿子|兒子|孩子|[男女][子孩])$")
# Require a person, not just an ending shared with adjectives like 迷人 and 修长.
_ZH_LISTED_PERSON_RE = lazy_compile(
    "(?:[兵士王后母父师師爷爺员員者民们們男女军軍官客匠徒仆僕僧]|[猎獵老商妇婦夫主仆僕军軍客]人|[船班校队隊村组組][长長]"
    "|和尚|[父母][亲親]|公主|[女儿兒孩][儿兒子]|孩|[学學医醫先]生|小姐|太太)$"
    f"|^[老小阿][{''.join(sorted(_ZH_DOT_SURNAMES))}]$|^[一两兩二三四五六七八九十几幾1-9][个個名位]"
)
# These describe, although they start like a name or end like a noun for a person.
_ZH_PERSON_LIKE_ADJECTIVES = frozenset((
    "好客 爱民 愛民 亲民 親民 落后 落後 马虎 馬虎 周到 周正 周密 周全 谢顶 謝頂 关切 關切 张狂 張狂 张扬 張揚 黄瘦 黃瘦 胡闹 胡鬧 郑重 鄭重"
).split())
_JA_NA_ADJECTIVES = frozenset((
    "無口 冷静 沈着 冷酷 陽気 陰気 元気 内気 温厚 温和 誠実 頑固 短気 傲慢 強欲 臆病 真面目 不真面目 生真面目 几帳面 無愛想 無表情 "
    "大柄 小柄 細身 長身 色白 色黒 病弱 屈強 寡黙 聡明 優雅 上品 下品 親切 正直 純粋 乱暴 残忍 冷淡 気弱 勝気 能天気"
).split())
# 若い and 静かで describe. あおい and まい can be names, so a short modifier needs a kanji.
_JA_LISTED_MODIFIER_RE = lazy_compile(
    "(?=.*[一-龯]|.{4})[一-龯々ぁ-んァ-ヺー]+(?:[いくてでのなうぐすつぬふぶむる]|くも)|[ぁ-ん]*[一-龯々][一-龯々ぁ-ん]*た"
)
_JA_REPEATED_MODIFIER_RE = lazy_compile(r"([ぁ-んァ-ヺー]{2})\1")
_ZH_WORD_WITH_CONJUNCTION_RE = lazy_compile(
    "(?<=[温溫柔缓緩祥随隨谐諧共饱飽总總调調])和|和[尚善蔼藹睦气氣国國平服事]|(?<=高)跟鞋|"
    "(?<=[埃普])及|及[时時格]|(?<=[参參])[与與]|[与與][謝谢]野")
_CJK_PAIR_ATOMS = frozenset("他她我你男女父母兄弟姐妹")
# Two of these beside a dot are two people. Trades are left out: 作家・詩人 and 俳優・歌手 can be one person.
_CJK_DOT_ROLES = _CJK_PAIR_ATOMS | frozenset((
    "娘 息子 姫 王 王子 王女 王妃 国王 國王 女王 王后 皇帝 皇后 公主 勇者 魔王 师父 師父 師匠 弟子 徒弟 上司 部下 新郎 新婦 新娘 花婿 花嫁 "
    "姉 丈夫 妻子 夫 妻 未婚夫 未婚妻 儿子 兒子 女儿 女兒 父亲 父親 母亲 母親 祖父 祖母 爷爷 爺爺 奶奶 爸爸 妈妈 媽媽 哥哥 弟弟 姐姐 妹妹 "
    "老师 老師 学生 學生 先生 生徒 男人 女人 男子 女子 少年 少女 男孩 女孩 男孩子 女孩子 男の子 女の子 御曹司 売り子 生徒会長 副会長 "
    "太太 姨太太 老太太 老头子 老頭子 老婆子 老头 老頭 老太婆 老汉 老漢 老奶奶 老爷爷 老爺爺 老婆 "
    "英雄 許嫁 大夫 农夫 農夫 小伙子"
).split())
# Pair bare jobs with jobs only. 王 is a king in 王・王妃 but a surname in 课长・王.
_CJK_DOT_JOBS = frozenset("部長 課長 社長 医者 看護師 店長 课长 部长 局长 处长".split())
_JA_SPOKEN_ROLES = _CJK_DOT_ROLES | _CJK_DOT_JOBS | frozenset("嬢 奥 神 客 旦那 運転手 隊長 校長 船長 刑事 巡査".split())
# と also ties a clause to one noun: 花子と話していた男, 原田と呼ばれた男. A verb stands right before the last noun then.
# 美つ子 is a name.
_JA_CLAUSE_NOUN_RE = lazy_compile(
    "(?![一-龯々][ぁ-ん][子枝江美代]$)[一-龯々][ぁ-ん]*[うくぐすつぬふぶむるただ][一-龯々ァ-ヺー]+$")
_JA_HIRAGANA_NAMES = frozenset("さくら ひなた たろう はなこ じろう みさき あかり あおい ゆき はるか まこと 赤ずきん".split())
_JA_MAX_HIRAGANA_NAME = max(map(len, _JA_HIRAGANA_NAMES))
_JA_HIRAGANA_RA_PLURALS = frozenset(
    "かれら ぼくら おれら わしら きみら おまえら やつら あいつら こいつら そいつら こどもら ひとら おとこら おんなら これら それら あれら".split()
)
_JA_PLURAL_STEMS = tuple(
    "私 僕 俺 彼 彼女 君 人 男 女 子供 子ども 村人 兵士 衛兵 兵 市民 町民 住民 魔物 生徒 学生 仲間 友人 家族 兄弟 姉妹 "
    "老人 若者 少年 少女 騎士 盗賊 使用人 侍女 客 警官 娘 息子 弟子 男子 女子 王子 親 者 奴 我".split()
)
# Match whole labels here. 藤原親子 and 金子達 are names.
_CJK_EXACT_GROUP_WORDS = frozenset((
    "皆 众 衆 親子 子達 两个 兩個 甲乙 丙丁 军民 軍民 僧俗 一男一女 父母 爸爸妈妈 爸爸媽媽 师兄弟 師兄弟 双胞胎姐妹 雙胞胎姐妹"
).split())
_ZH_HOUSEHOLD_RE = lazy_compile(r"一家(?:[两兩二三四五六七八九十几幾2-9]|[1-9]\d+)口人?")
_JA_TACHI_WORDS = frozenset({"いたち", "かまいたち", "おいたち", "ついたち"})
_JA_ONE_RELATIVE_RE = lazy_compile(
    "お?(?:[母父](?:親|さん|上)?|親|祖[母父]|乳母|妻|夫|師匠?|主人|隊長)"
)
# A count can govern an adjective and its noun across 的: 两个年轻的士兵.
# A count in a possessor, such as 两位警察, does not count the head noun.
_ZH_COUNTED_ADJECTIVES = frozenset((
    "年轻 年輕 年老 年幼 年长 年長 高大 矮小 受伤 受傷 勇敢 聪明 聰明 美丽 美麗 漂亮 英俊 强壮 強壯 "
    "疲惫 疲憊 疲倦 愤怒 憤怒 陌生 可爱 可愛 著名 善良 忠诚 忠誠 穿制服 穿黑衣 穿白衣 "
    "热心 熱心 普通 幸运 幸運 刚到 剛到 退休 已经退休 已經退休 红头发 紅頭髮 经验丰富 經驗豐富 身着和服 身著和服 "
    "温柔 溫柔 体贴 體貼 温和 溫和 高个子 高個子 长头发 長頭髮 严肃 嚴肅 认真 認真 威猛 沉默 冷酷 "
    "白发 白髮 长须 長鬚 胖胖的 和气 和氣 贪婪 貪婪 狡猾"
).split())
# These nouns name a crowd, but 一名观众 and 女观众 are one person.
_ZH_SINGLE_COUNT_RE = lazy_compile("[一1][个個名位]")
_ZH_CROWD_NOUN_RE = lazy_compile("(?:老百姓|官兵|[群民听聽观觀会會教帮幫][众眾])$")
_ZH_ADJECTIVE_PREFIX_RE = lazy_compile("^(?:很|非常|十分|最|更|比较|比較|特别|特別|刚刚|剛剛)")
_ZH_COLORED_FEATURE_RE = lazy_compile("(?:长着|長著)?[红紅棕褐黄黃黑白蓝藍绿綠灰](?:色)?(?:眼睛|头发|頭髮)")
_ZH_DURATIVE_MODIFIER_RE = lazy_compile(r"[一-龯][着著][一-龯]+")
_ZH_COORDINATED_MODIFIER_RE = lazy_compile(r"(?![一二两兩三四五六七八九十百千几幾][个個名位群队隊班])[一-龯]+")
_ZH_CLOTHING_RE = lazy_compile(r"(?:穿|戴)[一-龯]{0,4}(?:裙|衣|服|帽子|眼镜|眼鏡)")
_CJK_GROUP_SUFFIX_WORDS = tuple((
    "众人 眾人 人群 群众 群眾 大家 大伙儿 大伙 大夥兒 大夥 所有人 全部人 全员 全員 全体 全體 "
    "一家人 全家人 全家 一家子 一家老小 双胞胎 雙胞胎 孪生兄弟 孿生兄弟 孪生姐妹 孿生姐妹 双生子 雙生子 "
    "夫妻 夫妇 夫婦 两口子 兩口子 小两口 老两口 情侣 情侶 兄妹 姐弟 父子 母女 母子 父女 祖孙 祖孫 婆媳 师徒 師徒 主仆 主僕 "
    "俩人 倆人 两人 兩人 二人 三人 四人 五人 六人 七人 八人 九人 十人 数人 數人 几人 幾人 多人 诸人 諸人 群人 "
    "一伙人 一夥人 一群人 一帮人 一幫人 一班人 一队人 一隊人 一行人 一众人 一眾人 "
    "齐声 齊聲 合唱团 合唱團 合唱 合声 合聲 异口同声 異口同聲 诸位 諸位 各位 老百姓 民众 民眾 大众 大眾 "
    "听众 聽眾 观众 觀眾 会众 會眾 教众 教眾 帮众 幫眾 官兵 警卫队 警衛隊 军队 軍隊 部队 部隊 卫队 衛隊 "
    "商队 商隊 船队 船隊 车队 車隊 小队 小隊 队伍 隊伍 团队 團隊 团伙 團夥 陪审团 陪審團 委员会 委員會 议会 議會 警方 "
    "みんな 皆さん みなさん 皆様 みなさま 皆さま 一同 人々 ひとびと 群衆 大衆 観衆 聴衆 観客 連中 一味 一団 一族 家族 一家 両親 騎士団 男女老少 "
    "カップル ペア 双子 ふたご 三つ子 四つ子 斉唱 異口同音 両方 両者 双方 両名 諸君 方々 かたがた "
    "数名 複数人 複数名 複数 大勢 老若男女 男女 ふたり さんにん よにん 二名 三名 四名 五名 二人組 三人組 四人組"
).split())
_CJK_COUNT_CLASSIFIER_PREFIX_RE = lazy_compile(
    r"^(?:(?:两|兩|二|三|四|五|六|七|八|九|十|百|千|万|萬|几|幾|数|數|多|[2-9]|[1-9]\d+)(?:个|個|名|位(?!尼|中将|少将|局|殿|入道))"
    r"|(?:一群|一伙|一夥|一帮|一幫|一[队隊班](?!副?[队隊班]?(?:[长長]|主任)|老[师師]$|[队隊][员員]$)"
    r"|一众|一眾|[一这這那][对對](?!一|[门門])|全体|全體|所有(?!者)|全部|各位|诸位|諸位|複数|大勢|多数))"
    r"(?=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff])"
)
_CJK_DIGIT_OR_PAIR_PREFIX_RE = lazy_compile(
    r"^(?:(?:[2-9]|[1-9]\d+)(?:[人名](?!目|[队隊][长長])|人組|兄弟|姐妹|姊妹|姉妹)"
    r"|(?:两|兩|二|三|四|五|六|七|八|九|十|几|幾|数|數|多)(?:兄弟|姐妹|姊妹|姉妹|兄妹|姐弟|父子|母女|母子|父女|夫妻|夫妇|夫婦|双胞胎|雙胞胎))"
)
_CJK_LIANG_PREFIX_RE = lazy_compile("^[两兩][人男女老少村民士兵侍卫衛护護强強盗盜贼賊孩丫和道仆僕商官将將僧姐妹兄弟]")   # Not 两广总督.
_CJK_ZHONG_PREFIX_RE = lazy_compile(
    r"^[众眾诸諸](?:人|将|將|兵|僧|官|大?臣|贼|賊|匪|徒|弟子|村民|宾客|賓客|护卫|護衛|侍卫|侍衛|卫兵|衛兵|士兵|丫鬟|位|兄弟|姐妹|长老|長老|百姓|乡亲|鄉親)"
)
_JA_PLURAL_NO_PREFIXES = frozenset(
    "二人 三人 四人 五人 六人 七人 八人 九人 十人 数人 何人 ふたり さんにん よにん 二名 三名 四名 五名 数名 複数 大勢 多く すべて 全て 多数".split()
)
_JA_DIGIT_NO_PREFIX_RE = lazy_compile(r"^(?:[2-9]|[1-9]\d+)[人名]$")

_EU_WORD_RE = lazy_compile(r"[^\W\d_]+|\d+")
_COORDINATION_DEGREE_WORDS = {
    "et": frozenset("tres assez plus moins fort".split()),
    "und": frozenset("etwas leicht sehr besonders ziemlich".split()),
    "и": frozenset("очень крайне весьма довольно немного".split()),
}
_EU_CONJUNCTIONS = frozenset(_COORDINATION_DEGREE_WORDS)
_FR_APPOSITIVE_OCCUPATIONS = frozenset((
    "acteur architecte artisan auteur boucher charpentier cuisinier dramaturge ecrivain historien musicien peintre poete sculpteur"
).split())
_FR_SINGULAR_DETERMINERS = frozenset("le la l un une ce cet cette".split())
_FR_PERSON_STARTS = frozenset((
    "mon ma ton ta son sa notre votre leur lui elle eux elles moi toi nous vous celui celle "
    "frere soeur pere mere fils fille roi reine prince princesse acteur actrice danseur danseuse"
).split())
# Cast labels arrive in capitals, so case alone cannot tell two names from two adjectives.
_FR_PERSON_NAMES = frozenset((
    "andre jose rene jean paul pierre jacques louis bernard rose marie anne louise jeanne francoise dupont durant durand martin"
).split())
# A pair of adjectives beside one of these nouns describes that person, also without an article: HOMME GRAND ET MINCE.
_FR_PERSON_NOUNS = frozenset((
    "homme femme garcon fille fillette vieillard enfant dame demoiselle officier soldat policier serveur serveuse servante "
    "marin matelot paysan paysanne etudiant etudiante medecin moine pretre"
).split())
_DE_PERSON_NOUNS = frozenset((
    "mann frau junge madchen kind herr dame greis greisin knabe bursche ritter reiter konig konigin wirt wirtin bauer "
    "bauerin soldat magd diener dienerin fremder bettler hexe zwerg wachter koch kochin lehrer lehrerin handler polizist "
    "arzt arztin nachbar nachbarin matrose kellner kellnerin"
).split())
_RU_ADJECTIVE_PREFIXES = _COORDINATION_DEGREE_WORDS["и"] | frozenset((
    "один одна этот эта тот та мой моя твой твоя наш наша ваш ваша некий некая самый самая самое наиболее"
).split())
# These end like an adjective or like the case after В and С.
_RU_NAMES_IN_Y = frozenset((
    "сергей андрей алексей николай дмитрий юрий василий григорий евгений аркадий георгий анатолий валерий виталий матвей тимофей"
).split())
# What follows one of these belongs to the person before it: DER MANN MIT HUT UND MANTEL.
_EU_ATTRIBUTE_PREPOSITIONS = frozenset("mit in im ohne fur en avec sans a au aux dans sous pour в во с со без".split())
_EU_RELATION_NOUNS = frozenset((
    "sohn tochter mutter vater bruder schwester enkel enkelin neffe nichte onkel tante witwe freund freundin huter "
    "fils fille mere pere frere soeur oncle tante cousin cousine epouse neveu niece veuve ami amie "
    "hijo hija madre padre hermano hermana tio tia abuelo abuela primo prima nieto nieta sobrino sobrina viuda amigo amiga"
).split())
_DE_KIN_ENDINGS = ("sohn", "tochter", "mutter", "vater", "bruder", "schwester", "enkel", "enkelin", "neffe", "nichte", "onkel", "tante")
_DE_FAMILY_NAMES = frozenset("muller meyer meier schmidt schmitt schneider schulz schultz fischer weber wagner becker hoffmann".split())
_DE_PERSON_NAMES = _DE_FAMILY_NAMES | frozenset("hans grete peter karl klaus otto max anna fritz heinz werner helga".split())
_DE_ORDINAL_STEMS = ("erst", "zweit", "dritt", "viert", "funft", "sechst", "siebt", "acht", "neunt", "zehnt")
_RU_ADJECTIVE_ENDINGS = (("ый", "ий", "ой"), ("ая", "яя"), ("ое", "ее"))
_RU_ORDINAL_RE = lazy_compile("(?:перв|втор|трет|четв[её]рт|пят|шест|седьм|восьм|девят|десят)(?:ый|ой|ий|ая|яя|ое|ее)")
# These pairs describe two people: СТАРШИЙ И МЛАДШИЙ БРАТ, DIE KLEINE UND GROSSE SCHWESTER.
_EU_CONTRASTING_STEMS = (("старш", "младш"), ("стар", "молод"), ("лев", "прав"), ("высок", "низк"), ("толст", "тонк"), ("умн", "глуп"),
                         ("klein", "gro"), ("alt", "jung"), ("petit", "grand"), ("vieux", "jeune"), ("vieille", "jeune"),
                         ("bon", "mechant"), ("gentil", "mechant"))
_DE_NOBLE_TITLES = frozenset("furst furstin graf grafin herzog herzogin konig konigin prinz prinzessin".split())
_EU_PERSONAL_TITLES = frozenset((
    "mr mrs miss ms dr sir lady lord prof rev capt col gen sgt lt monsieur mme madame mlle mademoiselle herr frau fraulein fraeulein "
    "senor senora senorita don dona signor signora senhor senhora "
    "господин госпожа мистер миссис доктор профессор"
).split())
# Y joins two family names of one person too: ORTEGA Y GASSET. So an article, a title or a first name must follow.
_ES_PERSON_STARTS = frozenset((
    "el la los las un una su sus mi don dona senor senora senorita fray sor maria jose juan luis carlos ana pedro pablo "
    "miguel antonio francisco manuel javier diego jorge fernando rafael andres alberto alejandro ramiro sancho lola "
    "ines isabel carmen elena lucia marta laura rosa teresa julia clara sofia pilar dolores mercedes paula sara eva "
    "beatriz catalina blanca luisa juana josefa ignacio enrique ricardo roberto felipe tomas vicente joaquin"
).split())
# A plural noun ends the label of a group if the label has only that noun or starts with one of these words. So JOHN DONNE,
# HANS VOLK and ОТЕЦ ДЕВОЧКИ are one person each.
_EU_LEADING_WORDS = frozenset((
    "le la l les un une ce cet cette ces mes tes ses nos vos leurs der die das den dem ein eine el los las una unos unas "
    "sus mis tus il lo i gli uno o a os as um uma uns umas meus minhas seus suas meine deine seine ihre unsere eure "
    "мои твои его ее их наши ваши свои эти те"
).split())
_EU_BARE_NAMES = frozenset("amis donne jurado pareja coro volk kinder heere jungen damen bande gens conseil menge".split())
_EU_PREPOSITIONS = frozenset((
    "d di da do della dello dell de du des a au aux dans en avec sur sous par pour chez entre sans del con sin por para al sobre bajo "
    "desde hacia nel nella dei degli delle dos das no na com sem "
    "von vom in im aus mit bei beim zu zum zur auf an am fur uber unter vor hinter neben zwischen durch ohne "
    "из в во на с со у от к ко о об при для без под над перед за между среди через"
).split())
_DE_GENITIVE_STARTS = frozenset("der einer meiner deiner seiner ihrer unserer eurer".split())   # DER ANFÜHRER EINER BANDE
_EU_PARTITIVE_PREPOSITIONS = _DE_GENITIVE_STARTS | {"de", "des", "von", "из"}
_EU_PARTITIVE_QUANTIFIERS = frozenset((
    "deux trois quatre cinq sept huit neuf dix plusieurs quelques tous toutes "
    "zwei drei vier funf sechs sieben acht neun zehn alle beide einige mehrere viele "
    "dos tres cuatro cinco siete ocho nueve diez varios varias algunos algunas muchos muchas todos todas ambos ambas "
    "два две три четыре пять двое трое четверо пятеро оба обе все несколько многие"
).split())
_EU_EXACT_PHRASES = frozenset({
    ("tout", "le", "monde"), ("la", "police"), ("le", "couple"), ("le", "jury"),
    ("la", "policia"), ("das", "paar"), ("ein", "paar"), ("das", "team"), ("die", "jury"),
})
_EU_COLLECTIVE_OR_PLURAL_HEADS = frozenset((
    # French
    "foule foules choeur choeurs chœur chœurs groupe groupes famille familles paire paires quatuor "
    "jumeaux jumelles triples tous toutes ensemble unisson peuple gens bande troupe troupes equipage equipe "
    "assemblee conseil comite clerge armee gardes soldats hommes femmes enfants freres soeurs sœurs "
    "garcons filles amis amies voisins voisines serviteurs domestiques marins eleves etudiants citoyens "
    "passants invites prisonniers temoins spectateurs auditeurs ouvriers officiers pretres paysans "
    # German (umlauts preserved, plus ASCII ae/oe/ue variants)
    "menge menschenmenge chor gruppe gruppen familie familien ehepaar quartett zwillinge drillinge vierlinge "
    "alle beide zusammen gemeinsam einstimmig leute volk truppe truppen mannschaft besatzung komitee "
    "ausschuss gericht publikum versammlung gemeinde klerus polizei armee gefolge schar meute sippe haushalt "
    "geschwister eltern großeltern grosseltern soldaten wachen männer maenner frauen kinder menschen herren "
    "damen jungen jungs brüder brueder schwestern mütter muetter väter vaeter söhne soehne töchter toechter "
    "freunde freundinnen nachbarn nachbarinnen fremden offiziere matrosen studenten mitglieder passagiere "
    "gefangenen zeugen banditen stimmen bauern knechte heere kameraden kollegen kunden patienten kaufleute "
    "landleute gäste gaeste mägde maegde ältesten aeltesten übrigen uebrigen gefährten gefaehrten anderen "
    # Spanish / Italian / Portuguese
    "multitud muchedumbre gentio coro grupo familia pareja gemelos gemelas mellizos mellizas todos todas "
    "juntos juntas ambos ambas unisono gente pandilla tropa tropas tripulacion equipo consejo jurado asamblea "
    "clero soldados guardias hombres mujeres ninos ninas chicos chicas padres hermanos hermanas hijos hijas "
    "amigos amigas vecinos vecinas aldeanos aldeanas ciudadanos sirvientes criados criadas marineros "
    "estudiantes prisioneros testigos invitados visitantes bandidos sacerdotes oficiales voces ancianos jovenes "
    "otros otras folla gruppo gemelli gemelle guardie soldati uomini donne bambini tutti tutte insieme "
    "multidao guardas homens mulheres criancas gemeos gemeas "
    # Russian (Cyrillic, ё folded to е)
    "толпа толпы хор группа группы семья семейство пара парочка дуэт трио квартет близнецы двойняшки тройняшки "
    "все оба обе вместе хором унисон народ люди публика аудитория зрители слушатели банда шайка отряд команда "
    "экипаж войско войска армия полиция стража охрана совет комитет суд присяжные собрание духовенство прислуга "
    "челядь родня родственники родители супруги двое трое четверо пятеро шестеро семеро несколько многие "
    "остальные прочие другие голоса солдаты стражники охранники часовые мужчины женщины дети ребята мальчики "
    "девочки девушки юноши братья сестры сыновья дочери друзья подруги соседи жители крестьяне сельчане "
    "горожане граждане слуги горничные рабочие работники офицеры матросы моряки ученики студенты гости "
    "посетители незнакомцы путники пассажиры пленники узники свидетели прохожие очевидцы разбойники бандиты "
    "священники монахи старики старухи старейшины воины рыцари господа дамы мужики бабы члены"
).split())
_DE_PLURAL_DETERMINERS = frozenset((
    "die alle beide einige mehrere viele wenige diese jene unsere eure ihre seine meine "
    "zwei drei vier fünf funf sechs sieben acht neun zehn"
).split())
_DE_ZERO_PLURAL_NOUNS = frozenset((
    "wächter waechter mädchen maedchen besucher diener arbeiter schüler schueler dorfbewohner stadtbewohner "
    "bewohner bürger buerger sprecher zuschauer zuhörer zuhoerer priester räuber raeuber ritter lehrer "
    "sänger saenger tänzer taenzer jäger jaeger fischer händler haendler künstler kuenstler wanderer "
    "reisenden angestellten verwandten bekannten alten"
).split())
_FR_PLURAL_DETERMINERS = frozenset(
    "les plusieurs quelques tous toutes deux trois quatre cinq sept huit neuf dix".split()
)
_FR_EXTRA_PLURAL_HEADS = frozenset((
    "villageois bourgeois voix autres anciens jeunes vieux pauvres riches morts "
    "deux trois quatre cinq six sept huit neuf dix "
    "voyageurs chasseurs pecheurs moines chevaliers seigneurs dames messieurs bandits parents"
).split())
_FR_EXCLUDED_S_WORDS = frozenset((
    "jones adams charles james giles miles jules thomas davis lewis harris williams evans rogers brooks "
    "collins edwards hughes sanders myers ross bates hayes corps news series species lens paris louis denis "
    "mars alexis boris morris curtis travis ellis willis francis frances agnes moses jacques georges hans lars "
    "niels jens anders"
).split())
_ES_PLURAL_DETERMINERS = frozenset((
    "los las estos estas esos esas aquellos aquellas varios varias algunos algunas muchos muchas "
    "pocos pocas todos todas ambos ambas dos tres cuatro cinco seis siete ocho nueve diez"
).split())
_ES_NAME_TAILS = frozenset("santos passos reis anjos ramos casas vegas palmas heras angeles rios arcos".split())   # DOS PASSOS
_FR_PLURAL_ENDINGS = ("eurs", "iers", "iens", "istes", "euses", "ieres", "iennes")     # LES and DIX are first names too: LES ROBERTS.
_ES_EXTRA_PLURAL_HEADS = frozenset("dos tres cuatro cinco seis siete ocho nueve diez".split())
_RU_PLURAL_DETERMINERS = frozenset(
    "два две три четыре пять шесть семь восемь девять десять двое трое четверо пятеро оба обе все несколько многие эти те".split()
)
_EU_GROUP_STARTS = (_EU_LEADING_WORDS | _DE_PLURAL_DETERMINERS | _FR_PLURAL_DETERMINERS
                    | _ES_PLURAL_DETERMINERS | _RU_PLURAL_DETERMINERS)


def _get_dot_speaker_kind(part):
    """Require the same kind of speaker on both sides of an ambiguous dot."""
    honorific = next((ending for ending in _JA_HONORIFIC_ENDINGS if part.endswith(ending)), "")
    if honorific:
        # お母さん・花子さん is a role and a name.
        stem = part.removesuffix(honorific).removeprefix("お")
        return "role" if stem in _JA_SPOKEN_ROLES else "marked"
    if part in _CJK_DOT_JOBS:
        return "job"
    if part in _CJK_DOT_ROLES:
        return "role"
    if part in _JA_STANDALONE_SURNAMES:
        return "surname"
    if _INDEXED_SPEAKER_RE.fullmatch(part):
        return "marked"
    if (part in _JA_HIRAGANA_NAMES or part in ("直人", "和人", "美咲")
            or _JA_PERSON_NAME_RE.fullmatch(part) or _JA_FULL_NAME_RE.fullmatch(part)):
        return "name"
    if not _ZH_PERSON_NOUN_RE.fullmatch(part) and (_ZH_FULL_NAME_RE.fullmatch(part) or _ZH_SHORT_NAME_RE.fullmatch(part)):
        return "name"
    if part.isascii() and part.isalpha():
        return "latin"
    return None


def _is_zh_modifier_list(modifier):
    # 优雅、高贵 describes one person. A person before 的, as in 张三、李四的妻子,
    # is evidence of a list of people instead.
    modifier = _CJK_COUNT_CLASSIFIER_PREFIX_RE.sub("", _ZH_SINGLE_COUNT_RE.sub("", modifier.strip()))
    items = (item.strip().removesuffix("的") for item in modifier.split("、"))
    return not any("的" in item or (item[-2:] not in _ZH_PERSON_LIKE_ADJECTIVES
                                   and (_get_dot_speaker_kind(item) or _ZH_LISTED_PERSON_RE.search(item)))
                   for item in items)


def _is_cjk_modifier_list(text):
    left, separator, right = text.rpartition("的")
    if separator and right and "、" not in right:
        return _is_zh_modifier_list(left)
    if re.fullmatch("(?:院|校|系)[长長]、教授[一-龯]{2,4}", text):
        return True
    parts = [part.strip() for part in text.split("、")]
    # Repeated mimetic words describe the noun after の. Its own count still applies.
    modifier, _, noun = parts[-1].partition("の")
    if (noun and _JA_REPEATED_MODIFIER_RE.fullmatch(modifier)
            and all(_JA_REPEATED_MODIFIER_RE.fullmatch(part) for part in parts[:-1])):
        return True
    return (all(part in _JA_NA_ADJECTIVES or _JA_LISTED_MODIFIER_RE.fullmatch(part) and not _get_dot_speaker_kind(part)
                for part in parts[:-1])
            and bool(re.fullmatch("[一-龯々ぁ-んァ-ヺー]+[いたなのるう][一-龯々ァ-ヺー]+[ぁ-ん]*", parts[-1])))


def has_group_speaker_separator(name):
    """True if ``name`` contains an explicit multi-speaker separator (#3588).

    Recognizes ASCII (``/``, ``&``, ``+``), fullwidth (``／``, ``＆``, ``＋``),
    and CJK enumeration separators (``、``, ``・``, ``･``). Keeps foreign names joined
    with ``・`` (``ノラ・ベルク``, ``ジョン・H・ワトソン``) unblocked.
    """
    text = unicodedata.normalize("NFC", remove_silent_word_characters(str(name or ""))).strip()
    if not text:
        return False
    if any(sep in text for sep in _GROUP_ALWAYS_SEPARATORS) or ("、" in text and not _is_cjk_modifier_list(text)):
        return True
    parts = [part.strip() for part in _MIDDLE_DOT_RE.split(text)]
    if len(parts) < 2:
        return False
    if all(part in _ZH_DOT_SURNAMES for part in parts):
        return True
    if any(_FOREIGN_NAME_PART_RE.search(part) and part not in _CJK_DOT_ROLES for part in parts):
        return False
    if all(_HAN_NAME_PART_RE.fullmatch(part) for part in parts):
        if any(len(_ZH_TRANSCRIPTION_SYLLABLES.intersection(part)) >= 2
               and not _ZH_FULL_NAME_RE.fullmatch(part) for part in parts):
            return False
    kind = _get_dot_speaker_kind(parts[0])
    return kind is not None and all(_get_dot_speaker_kind(part) == kind for part in parts[1:])


def _is_cjk_or_katakana_or_alnum(char):
    code = ord(char)
    return (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF
            or 0x30A1 <= code <= 0x30FA or code == 0x30FC
            or (code < 0x3040 and char.isalnum()))


def _has_cjk_top_level_conjunction(text):
    # Only inspect the neighbors of each conjunction. A long label can contain many of them.
    first_owner = max(text.find("的"), text.find("の"))
    person_noun = _ZH_PERSON_END_RE.search(text)
    honorific = next((ending for ending in _JA_HONORIFIC_ENDINGS if text.endswith(ending)), "")
    clause = _JA_CLAUSE_NOUN_RE.search(text.removesuffix(honorific))
    for match in _CJK_CONJUNCTION_RE.finditer(text):
        conj = match.group(0)
        start, end = match.span()
        if not start or end == len(text) or start < first_owner:
            continue
        spaced = text[start - 1].isspace() and text[end].isspace()
        if conj in ("以及", "および", "及び", "ならびに", "並びに") or (spaced and conj != "と"):
            return True
        left, right = start, end
        while left and text[left - 1].isspace():
            left -= 1
        while right < len(text) and text[right].isspace():
            right += 1
        if conj == "と":
            if clause and right <= clause.start():
                continue
            if spaced:
                return True
            if (text.endswith(_JA_HONORIFIC_ENDINGS, 0, left)
                    and text.endswith(_JA_HONORIFIC_ENDINGS, right)):
                return True
            # An internal と is common in one name. Require a known name on each hiragana side.
            left_name = left <= _JA_MAX_HIRAGANA_NAME and text[:left] in _JA_HIRAGANA_NAMES
            right_name = len(text) - right <= _JA_MAX_HIRAGANA_NAME and text[right:] in _JA_HIRAGANA_NAMES
            if ((left_name or _is_cjk_or_katakana_or_alnum(text[left - 1]))
                    and (right_name or _is_cjk_or_katakana_or_alnum(text[right]))):
                return True
        elif left == 1 and right == len(text) - 1:
            if text[0] in _CJK_PAIR_ATOMS and text[-1] in _CJK_PAIR_ATOMS:
                return True
            if conj in ("与", "與") and _ZH_PERSON_START_RE.match(text) and _ZH_PERSON_START_RE.match(text, right):
                return True
        elif (left >= 2 and len(text) - right >= 2
              and not _ZH_WORD_WITH_CONJUNCTION_RE.match(text, start)
              and (_ZH_PERSON_START_RE.match(text, right) or (conj != "及" and person_noun))):
            return True
    return False


def _is_zh_description(modifier):
    if "、" in modifier:
        return _is_zh_modifier_list(modifier)
    if modifier.startswith("又"):
        # 又高又瘦 describes one subject. 又一位 introduces another count.
        terms = modifier[1:].split("又")
        return len(terms) >= 2 and all(_ZH_COORDINATED_MODIFIER_RE.fullmatch(term) for term in terms)
    words = [_ZH_ADJECTIVE_PREFIX_RE.sub("", word.strip()) for word in re.split("而且|而|且|又", modifier)]
    return all(word in _ZH_COUNTED_ADJECTIVES or _ZH_COLORED_FEATURE_RE.fullmatch(word)
               or _ZH_DURATIVE_MODIFIER_RE.fullmatch(word) or _ZH_CLOTHING_RE.fullmatch(word) for word in words)


def _has_counted_zh_modifier(prefix, count_pattern=_CJK_COUNT_CLASSIFIER_PREFIX_RE):
    """Follow adjectives back to their count. Stop at the first possible owner."""
    for modifier in reversed(prefix.split("的")):
        modifier = modifier.strip()
        count = count_pattern.match(modifier)
        if count:
            modifier = modifier[count.end():]
        if not _is_zh_description(modifier):
            return False
        if count:
            return True
    return False


def _is_cjk_group_speaker_label(text):
    text = text.rstrip("。．.!！?？")
    if _MULTILINGUAL_PAREN_TAG_RE.search(text.upper()):
        return True
    if _has_cjk_top_level_conjunction(text):
        return True
    head = text
    if "的" in head:
        left, right = head.rsplit("的", 1)
        left, right = left.strip(), right.strip()
        if right:
            if _has_counted_zh_modifier(left):
                return True
            if _ZH_CROWD_NOUN_RE.fullmatch(right) and _has_counted_zh_modifier(left, _ZH_SINGLE_COUNT_RE):
                return False
            head = right
    if "之" in head[1:-1]:
        head = head.rsplit("之", 1)[1]
    if "の" in head:
        left, right = head.split("の", 1) if "、" in head else head.rsplit("の", 1)
        left, right = left.strip(), right.strip()
        if left and right:
            role, separator, name = right.removesuffix("です").partition("である")
            # In 二人の娘である花子 the count belongs to the description.
            # Still check the named subject for its own plural markers.
            if role and name:
                head = name
            elif ((left in _JA_PLURAL_NO_PREFIXES or _JA_DIGIT_NO_PREFIX_RE.match(left))
                  and "を" not in right  # 三人の子を持つ母
                  and not (not separator and _JA_ONE_RELATIVE_RE.fullmatch(role))
                  and not _JA_EXPLICIT_SINGLE_COUNT_RE.search(right)):
                return True
            else:
                head = right
    if not head:
        return False
    if head in _CJK_EXACT_GROUP_WORDS or _ZH_HOUSEHOLD_RE.fullmatch(head):
        return True
    if head in ("哥们", "哥們", "爷们", "爺們", "纯爷们", "純爺們", "老娘们", "老娘們", "书法大家", "書法大家"):
        return False
    if len(head) >= 2 and head[-1] in ("们", "們", "俩", "倆") and _is_cjk_or_katakana_or_alnum(head[-2]):
        return True
    if len(head) >= 3 and head.endswith("たち") and head not in _JA_TACHI_WORDS:
        return True
    if len(head) >= 2 and head.endswith("ら"):
        if head in _JA_HIRAGANA_RA_PLURALS:
            return True
        if head != "自ら" and (0x4E00 <= ord(head[-2]) <= 0x9FFF
                             or 0x30A1 <= ord(head[-2]) <= 0x30FA or head[-2] == "\u30fc"):
            return True
    if head.endswith(("達", "等", "共", "ども")):
        stem = head[:-2] if head.endswith("ども") else head[:-1]
        if stem.endswith(_JA_PLURAL_STEMS) and not (stem.endswith("人") and _ZH_SHORT_NAME_RE.fullmatch(stem)):
            return True
    if ((_ZH_SINGLE_COUNT_RE.match(head) and _ZH_CROWD_NOUN_RE.search(head))
            or (head[0] in "男女" and _ZH_CROWD_NOUN_RE.fullmatch(head, 1))):
        return False
    if head.endswith("スペア"):
        return False
    if not head.startswith("第") and any(head.endswith(word) for word in _CJK_GROUP_SUFFIX_WORDS):
        return True
    if _CJK_COUNT_CLASSIFIER_PREFIX_RE.match(head) or _CJK_DIGIT_OR_PAIR_PREFIX_RE.match(head):
        return True
    if _CJK_LIANG_PREFIX_RE.match(head):
        return True
    if _CJK_ZHONG_PREFIX_RE.match(head):
        return True
    return False


def _fold_eu_word(word):
    folded = word.lower().replace("ё", "е").replace("œ", "oe")
    return "".join(
        _fold_optional_accent(char) if ord(char) >= 128 else char
        for char in folded
    )


def _belongs_to_one_person(words, folded, index, prep_index):
    """Does the conjunction continue one person's description or name their relatives?"""
    if words[index] == "и" and prep_index > index:
        # СЫН ИВАНА И МАРИИ. ЦАРЬ ИВАН И МАРИЯ and ДЕТИ ИВАНА И МАРИИ are groups.
        left, right = words[index - 1], words[index + 1]
        return (index == 2 and len(words) == 4 and not words[0].endswith(("ы", "и", "е"))
                and words[0] not in _RU_PLURAL_DETERMINERS
                and left[-1] in "аяыи" and right[-1] in "аяыи" and (left[-1] in "ыи" or right[-1] in "ыи"))
    if prep_index >= index:
        return False
    head, prep, following = folded[prep_index - 1], folded[prep_index], folded[index + 1]
    if (prep == "de" and index == len(words) - 2 and folded[index - 1] in _FR_PERSON_NAMES and following in _FR_PERSON_NAMES
            and folded[0] in _FR_SINGULAR_DETERMINERS):
        return True  # LE CHIEN DE JEAN ET MARIE
    if (prep in ("de", "von", "des") and (head in _EU_RELATION_NOUNS or prep != "de" and head.endswith(_DE_KIN_ENDINGS))
            and folded[0] not in _FR_PLURAL_DETERMINERS):  # LES FILS DE JEAN ET MARIE
        if index == len(words) - 2:
            return following not in _EU_GROUP_STARTS
        # DER SOHN DES GRAFEN UND DER GRÄFIN, but DER SOHN DES GRAFEN UND DER WIRT.
        return (prep == "des" and index == len(words) - 3
                and (following == "des" or following == "der" and folded[-1].endswith("in")))
    if (prep == "von" and index == len(words) - 2 and (folded[0] in ("der", "ein") or folded[0] in ("die", "eine") and head.endswith("in"))
            and _DE_NOBLE_TITLES.isdisjoint(folded[:prep_index])):
        return following not in _DE_PERSON_NOUNS and following not in _DE_NOBLE_TITLES  # DER LEHRER VON MAX UND MORITZ
    if prep not in _EU_ATTRIBUTE_PREPOSITIONS:
        return False
    if words[index] == "und" and following in ("dem", "den", "einem", "einen", "einer"):
        return True  # A second speaker would take the nominative.
    if prep == "sans" and folded[index - 1] in _EU_RELATION_NOUNS and following in _EU_RELATION_NOUNS:
        return True
    if (following in _EU_GROUP_STARTS or following in _EU_PERSONAL_TITLES or following in _EU_COLLECTIVE_OR_PLURAL_HEADS
            or following in _EU_RELATION_NOUNS):
        return False
    if words[index] == "и":
        # A second speaker is in the nominative: ЧЕЛОВЕК В ШЛЯПЕ И ИВАН, but В ШЛЯПЕ И ОЧКАХ.
        right = words[index + 1]
        return right not in _RU_NAMES_IN_Y and (right.endswith(("е", "и", "х", "м", "й", "ю", "го"))
                                                or prep == "без")
    if words[index] == "und" and index < len(words) - 2:
        # MIT HUT UND LANGEM MANTEL, but not UND HAUPTMANN WEBER.
        return (prep == "mit" and index == len(words) - 3 and following not in _DE_PERSON_NAMES
                and (following.endswith("em") or index == prep_index + 3
                     and folded[prep_index + 1].endswith(("em", "en", "er")) and following.endswith(("en", "er"))))
    return not (following in _DE_PERSON_NOUNS or following in _DE_PERSON_NAMES or following in _FR_PERSON_NOUNS
                or following in _FR_PERSON_STARTS or following in _FR_PERSON_NAMES)


def _has_coordinated_adjectives(words, folded, index, listed):
    # Find the adjective after the conjunction, skipping a degree word or phrase.
    conjunction = words[index]
    if conjunction not in _EU_CONJUNCTIONS:
        return False
    terms = words if conjunction == "и" else folded
    # In EIN GROSSER, SCHLANKER UND BLONDER MANN the whole list occupies one
    # adjective position. Keep the original indices for the noun and its complement.
    position = index - listed
    right_at = index + 1
    if conjunction == "et" and words[right_at:right_at + 2] == ["un", "peu"] and right_at + 2 < len(words):
        right_at += 2
    elif terms[right_at] in _COORDINATION_DEGREE_WORDS[conjunction] or (conjunction == "et" and terms[right_at].endswith("ment")):
        # Before a French noun leave room for that noun: FORT ROI vs FORT COURAGEUSE ÉCUYÈRE.
        needs_noun = conjunction == "et" and position == 2 and words[0] in _FR_SINGULAR_DETERMINERS
        if right_at + 1 + needs_noun < len(words):
            right_at += 1
    left, right = terms[index - 1], terms[right_at]
    if any((left.startswith(a) and right.startswith(b)) or (left.startswith(b) and right.startswith(a))
           for a, b in _EU_CONTRASTING_STEMS):
        return False
    after_right = len(words) - right_at - 1
    if conjunction == "и":
        if left in _RU_NAMES_IN_Y or right in _RU_NAMES_IN_Y:
            return False
        noun = words[right_at + 1] if after_right else words[0]
        if noun in _EU_PREPOSITIONS or _RU_ORDINAL_RE.fullmatch(right) or noun.endswith(("ы", "и", "ые", "ие")):
            return False
        if position >= 2 and words[0] in _RU_ADJECTIVE_PREFIXES:
            position -= 1
        if (position == 1 and after_right) or (index >= 2 and position <= 2 and not after_right):
            return any(left.endswith(endings) and right.endswith(endings) for endings in _RU_ADJECTIVE_ENDINGS)
        return (position == 2 and words[0].isdecimal() and left in ("й", "я", "е")
                and right.startswith(("последн", "единственн")))
    if conjunction == "und":
        article = words[0]
        if left in _DE_PERSON_NAMES and right in _DE_PERSON_NAMES:
            return False
        if not after_right:
            if right in _DE_PERSON_NOUNS or right in _EU_RELATION_NOUNS or right in _EU_COLLECTIVE_OR_PLURAL_HEADS:
                return False
            if (position == 3 and article in ("ein", "eine")) or (position == 2 and folded[0] in _DE_PERSON_NOUNS):
                return True
            return words == ["der", "dichter", "und", "denker"]
        if (right in _EU_LEADING_WORDS
                or left.startswith(_DE_ORDINAL_STEMS) and right.startswith(_DE_ORDINAL_STEMS)
                or {left[:4], right[:4]} == {"link", "rech"}):
            return False
        # DIE MUTTER UND TOCHTER KELLER: -er and -es mark an adjective after "ein".
        if position == 1 and folded[right_at + 1] in _DE_PERSON_NOUNS:
            endings = ("er", "es", "e")
        elif position != 2:
            return False
        elif article in ("den", "einen"):
            endings = ("en",)
        elif article == "ein":
            endings = ("er", "es")
        elif article in ("der", "die", "das", "eine", "dieser", "diese", "dieses", "jener", "jene", "jenes"):
            endings = ("e",)
        else:
            return False
        return any(left.endswith(end) and right.endswith(end) for end in endings)
    # French allows adjectives before or after a noun. Without an article,
    # require the noun itself to identify a person, as in HOMME GRAND ET MINCE.
    if words[0] not in _FR_SINGULAR_DETERMINERS:
        if words[0] in _EU_GROUP_STARTS:
            return False
        if (_FR_PERSON_NOUNS.isdisjoint(folded[:min(2, index)])
                and not (position == 1 and after_right == 1 and folded[-1] in _FR_PERSON_NOUNS)):
            return False
        position += 1
    if (right in _EU_LEADING_WORDS or right in _FR_PLURAL_DETERMINERS or right in _FR_PERSON_STARTS
            or left in _FR_PERSON_NOUNS or right in _FR_PERSON_NOUNS):
        return False
    if position == 2 and after_right == 1:
        return left not in _FR_PERSON_STARTS and right not in _FR_PERSON_NAMES
    if position >= 3 and not (left in _FR_PERSON_NAMES and right in _FR_PERSON_NAMES):
        # A trailing physical description can start with À, AU, or AUX.
        return after_right == 0 or (
            after_right >= 2 and left not in _FR_PERSON_NAMES and right not in _FR_PERSON_NAMES
            and words[right_at + 1] in ("de", "d", "du", "des", "à", "au", "aux"))
    return False


def _is_european_group_speaker_label(text):
    if _MULTILINGUAL_PAREN_TAG_RE.search(text.upper()):
        return True
    matches = list(_EU_WORD_RE.finditer(text))
    if not matches:
        return False
    raw_words = [match.group(0).lower() for match in matches]
    folded_words = [_fold_eu_word(word) for word in raw_words]
    prep_index = len(folded_words)
    for i in range(1, len(folded_words) - 1):
        if folded_words[i] in _EU_PREPOSITIONS or folded_words[i] in _DE_GENITIVE_STARTS:
            prep_index = i
            break
    head_raw = raw_words[:prep_index]
    head_folded = folded_words[:prep_index]
    if len(folded_words) >= 3:
        listed = 0
        for i in range(1, len(folded_words) - 1):
            if i >= 2 and text[matches[i - 2].end():matches[i - 1].start()].strip() == ",":
                listed += 1
            else:
                listed = 0
            # Compare the word as written: й folds to и, and 1-й гость is one guest.
            word = raw_words[i]
            if word not in _EU_CONJUNCTIONS and word != "y":
                continue
            if (text.startswith((".", "．"), matches[i].end()) or _has_coordinated_adjectives(raw_words, folded_words, i, listed)
                    or _belongs_to_one_person(raw_words, folded_words, i, prep_index)):
                continue
            if (word == "et" and i >= 2 and i == len(raw_words) - 2
                    and folded_words[i - 1] in _FR_APPOSITIVE_OCCUPATIONS
                    and folded_words[i + 1] in _FR_APPOSITIVE_OCCUPATIONS
                    and text[matches[i - 2].end():matches[i - 1].start()].strip() == ","):
                continue
            if prep_index < i and folded_words[i + 1] in _EU_PREPOSITIONS:
                continue  # LE ROI DE FRANCE ET DE NAVARRE
            if word == "und" and folded_words[i + 1] == "zu" and i + 2 < len(raw_words):
                continue
            if prep_index + 1 < i and i == len(raw_words) - 2:
                # A compound title can end in two place names or two children's names.
                if (word == "und" and folded_words[prep_index] == "von"
                        and (not _DE_NOBLE_TITLES.isdisjoint(head_folded)
                             or folded_words[prep_index + 1:prep_index + 3] == ["und", "zu"])
                        and folded_words[-1] not in _DE_NOBLE_TITLES and folded_words[-1] not in _DE_PERSON_NOUNS):
                    continue
            # Two initials before a surname, except Я ("I") as in Я и Пётр.
            if (word == "и" and i == 1 and len(raw_words) == 3 and len(raw_words[-1]) > 1
                    and raw_words[0] != "я" and re.fullmatch("[а-яё]", raw_words[0])):
                continue
            if word in _EU_CONJUNCTIONS and (folded_words[i - 1], folded_words[i + 1]) != ("von", "zu"):
                return True
            if word == "y" and folded_words[i + 1] in _ES_PERSON_STARTS:
                return True
    if prep_index < len(folded_words) and folded_words[prep_index] in _EU_PARTITIVE_PREPOSITIONS:
        if head_folded[-1] in _EU_PARTITIVE_QUANTIFIERS:
            return True
    if head_folded[0] in _EU_PERSONAL_TITLES:
        return False
    if tuple(head_folded) in _EU_EXACT_PHRASES:
        return True
    last_raw = head_raw[-1].replace("ё", "е")
    last_folded = head_folded[-1]
    if len(head_folded) == 1:
        if last_folded in _EU_BARE_NAMES:
            return False
    elif not (head_folded[0] in _EU_GROUP_STARTS or head_raw[0] in _DE_PLURAL_DETERMINERS
              or head_raw[0].endswith(("ые", "ие"))):
        return False
    if last_raw in _EU_COLLECTIVE_OR_PLURAL_HEADS or last_folded in _EU_COLLECTIVE_OR_PLURAL_HEADS:
        return True
    if len(last_raw) >= 8 and last_raw.endswith("innen"):
        return True
    if len(head_folded) >= 2:
        first_raw = head_raw[0].replace("ё", "е")
        first_folded = head_folded[0]
        if first_raw in _DE_PLURAL_DETERMINERS or first_folded in _DE_PLURAL_DETERMINERS:
            if last_raw in _DE_ZERO_PLURAL_NOUNS:
                return True
        if first_folded in _FR_PLURAL_DETERMINERS:
            if last_folded in _FR_EXTRA_PLURAL_HEADS:
                return True
            if (len(last_folded) >= 4 and last_folded[-1] in ("s", "x")
                    and last_folded not in _FR_EXCLUDED_S_WORDS
                    and (first_folded not in ("les", "dix") or last_folded.endswith(_FR_PLURAL_ENDINGS))
                    and not last_folded.endswith(("ss", "us", "is", "os", "as"))):
                return True
        if first_folded in _ES_PLURAL_DETERMINERS:
            if last_folded in _ES_EXTRA_PLURAL_HEADS:
                return True
            if (len(last_folded) >= 4 and last_folded.endswith("s")
                    and last_folded not in _FR_EXCLUDED_S_WORDS | _ES_NAME_TAILS
                    and not last_folded.endswith(("ss", "us", "is"))):
                return True
        if first_raw in _RU_PLURAL_DETERMINERS:
            return True
    return False


def is_group_mention(name):
    """True if a label contains a group word, even if it names one person, as in 'A MAN IN THE CROWD'."""
    return bool(_GROUP_KEYWORD_RE.search((name or "").upper()))


def _is_english_group_label(name):
    """The rule before #3588. A cast on disk was saved under it, so loading one must not refuse more than this."""
    return any(sep in name for sep in _ASCII_GROUP_SEPARATORS) or _has_english_group_words(name)


def _has_english_group_words(name):
    n = (name or "").upper()
    if re.search(r"\bAND\b", n):
        return True
    return is_group_mention(n) and not _is_one_person_label(n)


def is_group_speaker_label(name):
    """True if a speaker label denotes multiple characters speaking together
    (e.g. 'ALICE AND BOB', 'MARA/COLE (DUAL)', 'TWINS', 'CROWD', '众人',
    '村人たち', 'les gardes', 'die Soldaten', 'los soldados', 'толпа'). Such
    labels must never be merged into a single character — that would collapse
    two voices into one.
    A label that mentions a group but clearly names one person is not a group (#3576, #3588).
    Prefer one person for ambiguous labels to avoid splitting that person's voice."""
    return has_group_speaker_separator(name) or is_group_speaker_head(name)


def is_group_speaker_head(name):
    """Check words after the caller has checked separators on the full label.

    The cast builder also strips possessives and prepositional phrases before this step.
    """
    cleaned = unicodedata.normalize("NFC", remove_silent_word_characters(str(name or ""))).strip()
    if not cleaned:
        return False
    if _has_english_group_words(cleaned):
        return True
    if _HAS_CJK_OR_KANA_RE.search(cleaned) and _is_cjk_group_speaker_label(cleaned):
        return True
    return bool(_HAS_LATIN_OR_CYRILLIC_RE.search(cleaned)) and _is_european_group_speaker_label(cleaned)


def is_speaker_merge_allowed(variant, canonical, *, saved=False):
    """Protect narration and groups, allowing the same group's spelling.

    Protected labels are compared by the same NFC/casefold/word identity the
    alias index uses, so ``UN-KNOWN``/``un known`` cannot be used as a spelling
    variant to launder a merge into UNKNOWN (#2203-adjacent reserved-edge bug).
    ``saved`` keeps the old group rule for stored cast and registry aliases.
    """
    protected_keys = {_identity_key(name) for name in (
        "NARRATOR", "NARRATION", "NARRATIVE", "UNKNOWN")}
    if (_identity_key(variant) in protected_keys
            or _identity_key(canonical) in protected_keys):
        return False
    is_group = _is_english_group_label if saved else is_group_speaker_label
    if is_group(variant) or is_group(canonical):
        first = get_normalized_speaker_label(
            get_case_folded(unicodedata.normalize("NFC", variant)))
        second = get_normalized_speaker_label(
            get_case_folded(unicodedata.normalize("NFC", canonical)))
        # LES ELEVES and LES ÉLÈVES are one group, as JOSE and JOSÉ are one person.
        return first == second or _fold_eu_word(first) == _fold_eu_word(second)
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


def get_saveable_alias_graph(value, *, previous=None, retain_protected=False):
    """Validate an alias graph for publication, refusing protected merges.

    Reads stay permissive (get_validated_alias_graph, get_resolved_speaker_merge_map)
    so a legacy registry holding an UNKNOWN edge remains readable and never folds
    that edge. A previously valid multilingual group edge may be retained by
    the editor, without adding or changing an edge on its resolution path.
    A caller adding just one edge may retain previously protected edges too.
    """
    mapping = get_validated_alias_graph(value)
    try:
        previous = _get_alias_shape_map(previous) if previous is not None else {}
    except ValueError:
        previous = {}
    legacy = []
    for variant, canonical in mapping.items():
        if is_speaker_merge_allowed(variant, canonical):
            continue
        if previous.get(variant) != canonical:
            raise ValueError(f"protected speaker mapping '{variant}' -> '{canonical}' cannot be saved")
        if is_speaker_merge_allowed(variant, canonical, saved=True):
            legacy.append(variant)
        elif not retain_protected:
            raise ValueError(f"protected speaker mapping '{variant}' -> '{canonical}' cannot be saved")
    if legacy:
        _require_unchanged_legacy_alias_paths(mapping, previous, legacy)
    return mapping


def _require_unchanged_legacy_alias_paths(mapping, previous, legacy):
    """Check the aliases that can reach a legacy edge or follow it."""
    index = get_alias_resolution_index(mapping)
    following = {variant: _get_alias_chain_source(target, index) for variant, target in mapping.items()}
    parents = {}
    for variant, target in following.items():
        if target is not None and target != variant:
            parents.setdefault(target, []).append(variant)

    upstream = list(legacy)
    # Keep the saved link responsible for each refusal, including indirect paths.
    affected = {variant: variant for variant in legacy}
    for variant in upstream:
        for parent in parents.get(variant, ()):
            if parent not in affected:
                affected[parent] = affected[variant]
                upstream.append(parent)

    for variant in legacy:
        target = following[variant]
        while target is not None and target not in affected:
            affected[target] = variant
            target = following[target]

    for alias in mapping:
        if alias in affected and previous.get(alias) != mapping[alias]:
            source = affected[alias]
            raise ValueError(f"Cannot save '{alias}' -> '{mapping[alias]}': it changes the saved "
                             f"group alias '{source}' -> '{mapping[source]}'.")


def get_joined_names(mapping):
    """-> {joined name: the name it ends up with}. A chain A -> B -> C gives A and B the name C.

    For names that are spelled exactly as in the script and on the voice cards. A cycle is refused,
    so the answer never depends on the order of `mapping`."""
    joined = {}
    for name in mapping:
        path = [name]
        while mapping.get(path[-1]) not in (None, path[-1]):
            path.append(mapping[path[-1]])
            if path[-1] in path[:-1]:
                raise ValueError("Voice-config alias cycle: " + " -> ".join(path[path.index(path[-1]):]))
        if len(path) > 1:
            joined[name] = path[-1]
    return joined


def get_resolved_speaker_merge_map(mapping, *, saved=False):
    """Flatten alias chains; omit cycles and every alias leading into one.

    Every edge is checked with is_speaker_merge_allowed, not only the two
    endpoints (#1801): resolution stops before a protected narrator/group
    edge, so flattening cannot launder one. An unprotected prefix survives.
    Use the original group rule when applying an already saved registry.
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
            if not is_speaker_merge_allowed(current, canonical, saved=saved):
                break
            target = canonical
            following = _get_alias_chain_source(canonical, index)
            if following is None or following == current:
                break
            current = following
        if target != variant and is_speaker_merge_allowed(variant, target, saved=saved):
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
