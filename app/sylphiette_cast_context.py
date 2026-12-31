"""Window surround builders, entry window iteration, cast loading, and roster helpers.

Layer 2 of the three_pass_generate split (#4261); depends on sylphiette_three_pass_settings.
"""

from json_depth import SCRIPT_MAX_JSON_DEPTH, loads_bounded
from collections import OrderedDict
import hashlib
import json
import re
import threading
import unicodedata
from bracket_roles import is_bracket_system_row
from speaker_identity import (
    get_main_speaker_identity_key,
    get_normalized_speaker_label,
    get_speaker_identity_key,
    is_speaker_merge_allowed,
)
from silent_word_characters import remove_silent_word_characters
from pass_quality import NAME_ATTESTATION_ATTESTED, get_name_attestation_verdict
from review_script import normalize_text
from review_startup import get_safe_file_name

from sylphiette_three_pass_settings import BATCH_SIZE


def build_window_surround(segmented, window_indices, chars):
    """Up to `chars` characters of the segmented text on each side of a window,
    as {"before", "after"} strings for the attribution prompt. SPOKEN entries
    get their quote marks back (the segmenter strips them) so the model can
    tell speech from narration in the evidence. Empty strings when chars is 0
    or the window touches the book's edge."""
    if not chars or not window_indices:
        return {"before": "", "after": ""}

    def gather(indices, take_from_end):
        out, total = [], 0
        for i in indices:
            entry = segmented[i]
            if entry is None:
                continue
            text = entry.get("text") or ""
            if entry.get("type") == "SPOKEN":
                text = f"\u201c{text}\u201d"
            if total + len(text) > chars:
                continue
            out.append(text)
            total += len(text) + 1
        return " ".join(reversed(out) if take_from_end else out)

    first, last = window_indices[0], window_indices[-1]
    return {"before": gather(range(first - 1, -1, -1), True) if first else "",
            "after": gather(range(last + 1, len(segmented)), False)}


def build_instruct_surround(entries, indices, chars):
    """Contiguous additional prose outside the target envelope, each side bounded.

    Immediate boundary entries are already present in the batch JSON. Sparse
    interior adjacency is likewise supplied there, rather than relabelled as
    text before/after the entire request. Clip the nearest remaining paragraph
    at the limit; never join passages across omitted source text.
    """
    surround = {"before": "", "after": ""}
    if not chars or not indices:
        return surround
    first, last = min(indices), max(indices)
    for side, adjacent, step in (("before", first - 1, -1), ("after", last + 1, 1)):
        # Do not cross a missing diagnostic source entry.
        if not 0 <= adjacent < len(entries) or entries[adjacent] is None:
            continue
        parts, remaining = [], chars
        for index in range(adjacent + step, -1 if step < 0 else len(entries), step):
            entry = entries[index]
            if entry is None:
                break
            text = entry.get("text") or ""
            if not text:
                continue
            separator = 1 if parts else 0
            available = remaining - separator
            if available <= 0:
                break
            clipped = len(text) > available
            parts.append(text[-available:] if clipped and step < 0 else text[:available])
            remaining -= separator + min(len(text), available)
            if clipped:
                surround[side + "_clipped"] = True
            if clipped or not remaining:
                break
        surround[side] = " ".join(reversed(parts) if step < 0 else parts)
    if surround["before"] or surround["after"]:
        surround["additional"] = True
    return surround


def iter_entry_windows(entries, batch_size=BATCH_SIZE, target_chars=0):
    """Yield complete source windows; a single entry may exceed the soft target."""
    if isinstance(target_chars, bool) or not isinstance(target_chars, int) or not 0 <= target_chars <= 1000000:
        raise ValueError("character target must be an integer between 0 and 1000000")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch size must be a positive integer")
    window, size = [], 0
    for index, entry in enumerate(entries):
        length = len(str(entry.get("text") or "")) if isinstance(entry, dict) else 0
        if window and ((target_chars and size + length > target_chars)
                       or (not target_chars and len(window) >= batch_size)):
            yield window
            window, size = [], 0
        window.append((index, entry))
        size += length
    if window:
        yield window


def iter_unique_entry_batches(entries, batch_size=BATCH_SIZE, target_chars=0):
    """Color each source window into duplicate-free calls with stable indices."""
    for window in iter_entry_windows(entries, batch_size, target_chars):
        batches = []
        for index, entry in window:
            if not isinstance(entry, dict):
                continue
            key = normalize_text(str(entry.get("text") or ""))
            for batch, seen in batches:
                if key not in seen:
                    batch.append((index, entry))
                    seen.add(key)
                    break
            else:
                batches.append(([(index, entry)], {key}))
        for batch, _ in batches:
            yield batch


def get_missing_attribute_contexts(entries, indices, batch_size, window_bounds=None):
    """Read-only adjacent evidence omitted from the current source-window batch."""
    if not indices:
        return []
    if window_bounds is None:
        start = indices[0] // batch_size * batch_size
        end = min(start + batch_size, len(entries))
    else:
        start, end = window_bounds[indices[0]]
    return get_missing_entry_contexts(entries, indices, (start, end))


def get_missing_entry_contexts(entries, indices, bounds=None, neighbor_contexts=None):
    """Read-only neighbors outside a batch, retaining inherited edge evidence.

    Pass 2 supplies source-window bounds; pass 3 retains book-wide continuity.
    On runtime subdivision, inherited contexts supply the parent batch's edges.
    """
    included = set(indices)
    start, end = bounds if bounds is not None else (0, len(entries))
    contexts = []
    for index in indices:
        context = dict(neighbor_contexts[index]) if neighbor_contexts else {}
        for key, neighbor in (("previous_context", index - 1),
                              ("next_context", index + 1)):
            if start <= neighbor < end and neighbor not in included and key not in context:
                context[key] = entries[neighbor]
        contexts.append(context)
    return contexts


def get_entry_window_bounds(entries, batch_size, target_chars):
    """Map source indices to their unchanged physical batching windows."""
    return {index: (window[0][0], window[-1][0] + 1)
            for window in iter_entry_windows(entries, batch_size, target_chars)
            for index, _ in window}


MIN_ROSTER_ATTESTATIONS = 3


def build_roster(entries, source_text=None):
    """Ordered unique UPPERCASE speaker names seen so far, excluding NARRATOR and
    the UNKNOWN placeholder — fed to pass 2 for naming consistency.

    When source_text is given, a name must also be attested in the prose. The
    roster is the propagation vector for a hallucinated speaker: once a bad name
    is in it, every later batch is told that name is an established character.
    On seriesa16 a single invention at entry 11 spread to entry 1,106. Gating
    admission contains the damage to the one entry that produced it.
    """
    return attested_new_speakers(entries, set(), source_text)


def attested_new_speakers(entries, roster_seen, source_text):
    """Speakers in ``entries`` that belong in the roster and are not in it yet.

    The incremental counterpart to build_roster, which rescans everything. Both
    ask the same question with the same threshold, so the running roster and a
    rebuilt one cannot disagree - they previously did, because the incremental
    path applied no gate at all and admitted any accepted speaker.

    Returns the names to add; the caller owns the roster and updates it, so
    nothing here mutates what it is given.
    """
    new = []
    for entry in entries:
        # A name the model returned carrying U+00AD/U+2060 is the same speaker
        # as the plain spelling (#2316). Fold here, the one place a label enters
        # the roster, so one character cannot become two rows.
        speaker = remove_silent_word_characters(
            (entry.get("speaker") or "").strip()).upper()
        if (not get_normalized_speaker_label(speaker)
                or speaker in ("NARRATOR", "UNKNOWN")
                or speaker in roster_seen or speaker in new
                or entry.get("attribution_unchecked")
                # SYSTEM is the book's choice, not a name the prose attests (#2838).
                or is_bracket_system_row(entry)):
            continue
        if (get_name_attestation_verdict(speaker, source_text, MIN_ROSTER_ATTESTATIONS)
                != NAME_ATTESTATION_ATTESTED):
            continue
        new.append(speaker)
    return new


def load_cast(path):
    """A supplied cast list: [{"name": str, "aliases": [str, ...]}, ...], bare or
    under "cast" as build_cast_list.py writes it.

    Returns {"names", "alias_groups", "alias_to_name", "known_names",
    "identity_collisions", "sha256"}, all upper-case except
    `identity_collisions`. The names go on the pass-2 roster ahead of the
    attested ones, bypassing MIN_ROSTER_ATTESTATIONS, because a person or a
    separate pass (experiments/build_cast_list.py) supplied them: the
    capitalisation gate can never admit "the stranger", which is how The
    Invisible Man's protagonist lost 99 lines to UNKNOWN in stage 0
    (2026-09-28). A malformed file raises.

    `identity_collisions` lists the accent-only cast collisions the #2378 fold
    joins and main accepted (see `get_cast_identity_collisions`): one row per
    colliding canonical or alias identity, with `kind`, `variants` and, for an
    alias two characters claim, `owners`. The cast list routes return these
    rows for review without refusing the cast (#2468).

    If two people share a family name, `alias_groups` also has the given name
    that tells them apart, for Step 2 only (#4626). The file stays as it is.
    """
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        cast = get_cast_from_data(loads_bounded(raw.decode("utf-8"), max_depth=SCRIPT_MAX_JSON_DEPTH))
    except ValueError as exc:
        raise ValueError(f"cast file {get_safe_file_name(path)}: {exc}") from exc
    return {**get_cast_with_family_cues(cast), "sha256": hashlib.sha256(raw).hexdigest()}


def get_cast_with_family_cues(cast):
    """``cast`` from get_cast_from_data, with ROBERT for ROBERT LEBRUN if MADAME LEBRUN is in the cast too (#4626).

    An answer ROBERT counts as his, because the prompt says that it is his name.
    """
    from paul_cast_names import get_family_cues
    groups = [[*labels, *cues] for labels, cues in zip(cast["alias_groups"], get_family_cues(cast["alias_groups"]), strict=True)]
    owners = {alias: name for name, *aliases in groups for alias in aliases}
    return {**cast, "alias_groups": groups, "alias_to_name": owners, "known_names": frozenset(cast["names"]) | frozenset(owners)}


def is_cast_alias_allowed(alias, name, *, saved=False):
    """May ``alias`` be another name for cast member ``name``? Narration,
    UNKNOWN and group labels never merge into a character (#1913).
    ``saved``: the cast is on disk already, so only the rule before #3588 may refuse it."""
    return is_speaker_merge_allowed(alias, name, saved=saved) and alias != "UNKNOWN"


def get_cast_identity_collisions(names, alias_to_name):
    """Accent-only cast identity collisions main accepted, for review.

    Main refused only exact duplicate labels (after trim, upper-case and
    silent-character removal). The #2378 accent fold also joins accented and
    plain spellings (`JOSÉ`/`JOSE`); refusing those would reject a cast main
    loaded, so they are returned here instead and loading continues. Grouping
    uses `get_main_speaker_identity_key`, the pre-#2378 fold, so case/punctuation/spacing
    duplicates (`MR. SMITH`/`MR SMITH`, `LADY ST CLOUD`/`LADY ST. CLOUD`)
    stay exactly what main allowed and produce no row. One row per colliding
    canonical or alias identity: `{"kind", "variants"}` plus `"owners"` for an
    alias claimed by two characters.
    """
    rows = []
    canonicals = {}
    for name in names:
        canonicals.setdefault(get_speaker_identity_key(name), {}).setdefault(
            get_main_speaker_identity_key(name), name)
    for groups in canonicals.values():
        if len(groups) > 1:
            rows.append({"kind": "canonical",
                         "variants": [groups[key] for key in sorted(groups)]})
    aliases = {}
    for alias, owner in alias_to_name.items():
        aliases.setdefault(get_speaker_identity_key(alias), {}).setdefault(
            get_main_speaker_identity_key(alias), (alias, owner))
    for groups in aliases.values():
        if len({owner for _, owner in groups.values()}) > 1:
            rows.append({"kind": "alias",
                         "variants": [groups[key][0] for key in sorted(groups)],
                         "owners": {alias: owner
                                    for alias, owner in groups.values()}})
    for alias, owner in alias_to_name.items():
        for main_key, name in canonicals.get(get_speaker_identity_key(alias), {}).items():
            if main_key != get_main_speaker_identity_key(alias) and owner != name:
                rows.append({"kind": "alias_canonical",
                             "variants": sorted([alias, name])})
    return sorted(rows, key=lambda row: (row["kind"], row["variants"]))


def get_cast_from_data(data, *, saved=True, kept=frozenset()):
    """The one cast validator, for a file (load_cast) and an edited list (the
    app's POST /api/cast_list) alike. Returns load_cast's dict without the
    file hash, which only a file has. Readers keep the alias rules that
    admitted existing casts. Builds and edits pass saved=False (#3588). An edit
    also passes the pairs already on disk as ``kept``; those keep the old rule.

    Duplicate labels are refused only when main refused them (the same label
    twice after trim/upper/silent-removal); an accent-only collision main
    loaded is returned in `identity_collisions` for review, not raised."""
    if isinstance(data, dict):          # cast_list.py output: {"cast": [...], "provenance"}
        data = data.get("cast")
    if not isinstance(data, list) or not data:
        raise ValueError("must be a non-empty JSON list")
    names, groups, alias_to_name = [], [], {}
    for item in data:
        if (not isinstance(item, dict) or not isinstance(item.get("name"), str)
                or not get_normalized_speaker_label(item["name"])
                or not isinstance(item.get("aliases", []), list)
                or not all(isinstance(a, str) for a in item.get("aliases", []))):
            raise ValueError(f"bad entry {item!r}")
        name = remove_silent_word_characters(item["name"].strip().upper())
        if not name:
            raise ValueError(f"bad entry {item!r}")
        # Main refused only the same label twice. Refusing by identity key here
        # would also reject case/punctuation pairs main loaded (`MR. SMITH`/
        # `MR SMITH`, `LADY ST CLOUD`/`LADY ST. CLOUD`), so the exact label is
        # the refusal key and `get_cast_identity_collisions` reports only the
        # accent-only duplicates the fold newly created (F2).
        if name in names:
            raise ValueError(f"duplicate canonical cast name: {name}")
        aliases = []
        for alias in item.get("aliases", []):
            alias = remove_silent_word_characters(alias.strip().upper())
            if get_normalized_speaker_label(alias) and alias != name:
                aliases.append(alias)
        names.append(name)
        groups.append([name] + aliases)
        for alias in aliases:
            if not is_cast_alias_allowed(alias, name, saved=saved or (alias, name) in kept):
                raise ValueError(f"protected cast alias: {alias} -> {name}")
            if alias in alias_to_name and alias_to_name[alias] != name:
                raise ValueError(f"duplicate cast alias ownership: {alias}")
            alias_to_name[alias] = name
    for alias, name in alias_to_name.items():
        if alias in names:
            raise ValueError(f"cast alias collides with canonical name: {alias} -> {name}")
    return {"names": names, "alias_groups": groups, "alias_to_name": alias_to_name,
            "known_names": frozenset(names) | frozenset(alias_to_name),
            "identity_collisions": get_cast_identity_collisions(names, alias_to_name)}


def get_cast_alias_pairs(data):
    """The (alias, name) pairs of a cast file that generation reads, or none if it refuses the file."""
    try:
        return frozenset(get_cast_from_data(data)["alias_to_name"].items())
    except (TypeError, ValueError):
        return frozenset()


def _get_comparable_text(text):
    """``text`` in upper case without invisible characters. An accent stays, because a name with another accent is another spelling."""
    text = unicodedata.normalize("NFC", remove_silent_word_characters(text)).upper()
    return re.sub("[\u2018\u2019\u02bc\u00b4`]", "'", re.sub("[\u2010-\u2015]", "-", text))  # A model often writes the plain sign.


def _get_name_index(text):
    """``text`` for a name search: in upper case, and as the keys of its words."""
    text = _get_comparable_text(text)
    return text, {get_speaker_identity_key(word) for word in set(re.findall(r"[^\W_]+", text))}


def _has_words(label, index):
    """True if the text has each word of ``label``, with or without its accents. Chinese has no spaces, so 黛玉 can be a part of a word."""
    text, words = index
    return all(get_speaker_identity_key(word) in words
               or word in text and any(char.isalpha() and char.lower() == char.upper() for char in word)
               for word in re.findall(r"[^\W_]+", _get_comparable_text(label)))


def _get_unknown_words(label, index):
    """The words of ``label`` that the text doesn't have. ASCII letters are never misread, so a plain TOM beside は is no such word."""
    words = [_get_comparable_text(word) for word in label.split() if not word.isascii()]
    return [word for word in words if word not in index[0]]


def is_cast_from_older_reading(document, raw):
    """True if an older version of the app misread the book ``raw`` and the cast file ``document`` still shows it (#4705).

    A cast is found by the hash of the book's bytes, so it stays when the app learns to read those bytes better. Another
    hash of the prepared text alone is no reason: most updates change that text and leave the names as they are. So the
    file must have a misread name, or the cast must lack a name that only the new reading can confirm.
    """
    provenance = document.get("provenance") if isinstance(document, dict) else None
    built_from = provenance.get("prepared_source_sha256") if isinstance(provenance, dict) else None
    if not isinstance(built_from, str):
        return False  # The user typed or approved this cast, or the build is older than the hash.
    from source_encoding import get_decoded_source_text, get_legacy_source_text, get_normalized_source_newlines
    current, previous = get_decoded_source_text(raw)[0], get_legacy_source_text(raw)[0]
    if current == previous.removeprefix("\ufeff"):
        return False
    import paul_cast_names
    from paul_cast_names import get_cast_label_attestation
    from paul_cast_parsing import _ABSENT_NAME_REASON, _is_private_dropped_alias_reason
    from paul_cast_parts import _finalize_whole_book_cast
    from three_pass_generate import get_prepared_generation_text
    cast = get_cast_from_data(document)["known_names"]
    names = [word for label in cast for word in label.split()]

    def get_rows(key, *fields):
        rows = provenance[key] if isinstance(provenance.get(key), list) else []
        rows = [tuple(map(row.get, fields)) for row in rows if isinstance(row, dict)]
        return [row for row in rows if all(isinstance(value, str) for value in row)]

    refused = get_rows("refused_names", "name", "reason")
    # No build adds an alias for a group, such as THE TWINS.
    dropped = [row for row in get_rows("dropped_aliases", "alias", "reason", "name")
               if paul_cast_names._is_build_alias_allowed(row[0], "CHARACTER")]
    # A spelling change cannot settle a recorded ownership dispute.
    disputed = {get_speaker_identity_key(alias) for alias, reason, _ in dropped
                if reason in ("more than one character claims it", "contested in an earlier window")}
    dropped = [row for row in dropped if get_speaker_identity_key(row[0]) not in disputed]
    left_out = {row[:2] for row in refused + dropped}

    # The decision needs the text that a build reads, and to prepare that text takes seconds. This look at the raw text ends
    # most checks. Preparation can repair a misread apostrophe, but no letter.
    new, old = _get_name_index(current), _get_name_index(previous)
    if not any(_get_unknown_words(name, new) for name in names) and (
            not any(_is_private_dropped_alias_reason(reason) or _get_unknown_words(label, new) for label, reason in left_out)
            or any(name.isalpha() and not name.isascii() and _has_words(name, new) and not _has_words(name, old) for name in names)):
        return False

    def get_prepared(reading):
        return get_prepared_generation_text(get_normalized_source_newlines(reading), provenance.get("strip_front_matter"))[0]

    try:
        text = get_prepared(current)
        if hashlib.sha256(text.encode()).hexdigest() == built_from:
            return False
        before = get_prepared(previous)
    except ValueError:
        return False  # Generation refuses this book, or it refused the old reading, and then no cast comes from it.
    new, old = _get_name_index(text), _get_name_index(before)

    def get_misread_words(label):
        return [word for word in _get_unknown_words(label, new) if word in old[0]]

    if any(map(get_misread_words, cast)):
        return True
    # A build confirms a name without its accents, so WĘGRZYN can come from the misread Wêgrzyn. STANISŁAW can't.
    if any(_has_words(name, new) and not _has_words(name, old) for name in names):
        return False  # The build read the book as this version does, or the user corrected the names.
    in_cast, words_in_cast = set(map(get_speaker_identity_key, cast)), _get_name_index(" ".join(cast))[1]

    def is_missing(word):
        """True if a new build could keep the misread ``word``. The refused PAN WÊGRZYN is no problem if the cast has WĘGRZYN.
        NÕVÉR is none if the book has only a nővér with a small letter, because a new build refuses that word too."""
        key = get_speaker_identity_key(word)
        return not word.isalpha() or key not in words_in_cast and (key not in new[1] or get_cast_label_attestation(word, text))

    with paul_cast_names.book_text_cache_scope():  # The server must not keep a whole book.
        if any(is_missing(part) for label, _ in left_out for word in get_misread_words(label) for part in re.split("[-'.]", word) if part):
            return True
        # The builder gets the rows that the old build left out, now with the new text. It decides which names a new build would add.
        rows = {name: [] for name, reason in refused if reason == _ABSENT_NAME_REASON}
        for alias, reason, name in dropped:
            if reason == _ABSENT_NAME_REASON and get_speaker_identity_key(name) in in_cast:
                rows.setdefault(name, []).append(alias)
            # Without a saved owner, a description alone is weak evidence for adding a character.
            elif _is_private_dropped_alias_reason(reason) and paul_cast_names._get_label_kind(alias, text) == "name":
                rows.setdefault(name, []).append(alias)
        rebuilt = _finalize_whole_book_cast([{"name": name, "aliases": aliases} for name, aliases in rows.items()], text)[0]
        return any(get_speaker_identity_key(label) not in in_cast and not get_cast_label_attestation(label, before)
                   for row in rebuilt for label in (row["name"], *row["aliases"]))


class DigestCache:
    """The last few small results by the digests of everything that they depend on. Never keep a book in it.

    The lock guards only the entries. Two threads that miss the same key both compute, and no thread waits for a book.
    """

    def __init__(self, maxsize):
        self._maxsize = maxsize
        self._entries = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, compute):
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key]
        result = compute()      # An error is no result, so the next caller tries again.
        with self._lock:
            self._entries[key] = result
            self._entries.move_to_end(key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)
        return result


_OLDER_READING_VERDICTS = DigestCache(64)


def get_older_reading_verdict(document, raw, source_sha256):
    """is_cast_from_older_reading, asked once for the same book and cast (#4783). ``source_sha256`` is the hash of ``raw``.

    The hash of the whole document covers the names, the refused rows and the strip_front_matter choice of the build.
    """
    cast_sha256 = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
    return _OLDER_READING_VERDICTS.get((source_sha256, cast_sha256), lambda: is_cast_from_older_reading(document, raw))
