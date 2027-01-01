"""Where the generated script diverges from the source (issue #522 s7.4/7.5).

The text-integrity checks report *how much* text was lost or gained; this
says *where*. Both sides use the same word boundaries before lowercasing and
stripping punctuation, so dialogue split into entries compares like its source.
"""
import bisect
import re
from rapidfuzz.distance import Levenshtein

from dialogue_spans import PAIRED
from generate_script import split_into_chunk_records
from review_script import normalize_text
from silent_word_characters import remove_silent_word_characters

CONTEXT_WORDS = 3
_WORD_BOUNDARIES = str.maketrans({
    mark: " " for mark in "".join(opening + closing for opening, closing in PAIRED) + "–—"
})
_EN_DASH_BETWEEN_WORDS = re.compile(r'(?<=[^\W_])–(?=[^\W_])')


def get_comparison_words(text):
    """Keep dialogue boundaries before stripping punctuation from either side.

    Removing an unspaced closing quote/dash joins words in the whole source,
    while separate script entries still have two words. Apostrophes and ASCII
    hyphens retain normalize_text's existing within-word treatment. An en dash
    directly between two alphanumeric characters is treated like a hyphen and
    removed; every other en dash and every em dash remains a word boundary.
    """
    text = remove_silent_word_characters(text)
    text = _EN_DASH_BETWEEN_WORDS.sub("", text)
    return normalize_text(text.translate(_WORD_BOUNDARIES)).split()


def _words_with_owners(entries):
    """-> (words, owner) where owner[i] is the index of the entry word i came from."""
    words, owner = [], []
    for index, entry in enumerate(entries):
        for w in get_comparison_words(entry.get("text") or ""):
            words.append(w)
            owner.append(index)
    return words, owner


def _source_chunk_starts(source_text):
    """Word offset at which each chunk of the source begins, for hunk labels."""
    starts, total = [], 0
    for record in split_into_chunk_records(source_text):
        starts.append(total)
        total += len(get_comparison_words(record["text"]))
    return starts


def word_diff(source_text, entries, context=CONTEXT_WORDS):
    """-> {"hunks": [...], "totals": {...}}: one hunk per differing region."""
    source_words = get_comparison_words(source_text)
    script_words, owner = _words_with_owners(entries)
    starts = _source_chunk_starts(source_text)
    hunks = []
    totals = {"source_words": len(source_words), "script_words": len(script_words),
              "deleted": 0, "inserted": 0, "replaced": 0}
    for opcode in Levenshtein.opcodes(source_words, script_words):
        tag, i1, i2, j1, j2 = opcode.tag, opcode.src_start, opcode.src_end, opcode.dest_start, opcode.dest_end
        if tag == "equal":
            continue
        kind = {"delete": "deleted", "insert": "inserted", "replace": "replaced"}[tag]
        totals[kind] += max(i2 - i1, j2 - j1)
        hunks.append({
            "kind": tag,
            "source_pos": i1,
            "chunk": bisect.bisect_right(starts, i1) if starts else 1,
            "entry_index": owner[j1] if j1 < len(owner) else (owner[j1 - 1] if owner and j1 else None),
            "source_before": " ".join(source_words[max(0, i1 - context):i1]),
            "source_words": " ".join(source_words[i1:i2]),
            "source_after": " ".join(source_words[i2:i2 + context]),
            "script_words": " ".join(script_words[j1:j2]),
        })
    return {"hunks": hunks, "totals": totals, "chunks_total": len(starts)}
