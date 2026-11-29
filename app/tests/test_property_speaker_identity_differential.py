"""Differential property test: the fold is a fallback, main's key is the answer.

Every lookup and every alias/chain traversal must return main's answer whenever
main's pre-#2378 key finds a match anywhere in the names the operation knows
(cast canonicals, cast aliases, registry sources AND targets, roster labels).
The fold may link names only when main's key finds nothing (#2464 r6).

The baseline is main's own algorithm reconstructed from the public
``get_main_speaker_identity_key``: the same source-only index, the same
key-level cycle stop and the same one-hop ``canonical()``. Each property either
requires exact equality (main's key matched) or proves that the only difference
is an intended fold-only link: head's chain extends main's by at least one hop
whose canonical spelling main's key cannot find. Any other difference fails.

Synthetic names only. The example budget is the shared bounded profile
(30 examples); the report runs the same generator at 20,000 examples.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from hypothesis import assume, given, strategies as st

from tests import hypothesis_profile
from pass_quality import (_resolve_alias_canonical, get_attribution_tag_evidence,
                          get_exact_attribution_shift_repair)
from repair_voice_config import canonical as head_canonical
from review_script import dedupe_speakers
from speaker_identity import (get_alias_name_set, get_alias_resolution_index,
                              get_main_speaker_identity_key as _main_key,
                              get_resolved_speaker_merge_map,
                              get_speaker_identity_key,
                              resolve_speaker_label)

# The brief's base spellings: accent/case variants of three names.
_BASE = ("JOSE", "JOSÉ", "Jose", "josé", "ANNA", "BOB", "AL")
_QUERIES = _BASE + ("Anna", "Bob", "Al", "jose", "josé")
_TAG_NAMES = tuple(name for name in _BASE if name[:1].isupper())


# --------------------------------------------------------------------------
# main's algorithms, reconstructed from the public pre-#2378 key. Each is the
# exact shape main used: source-only indexes, main's key, main's cycle stop.
# --------------------------------------------------------------------------
def _main_index(labels):
    index = {}
    for label in sorted(labels):
        key = _main_key(label)
        if key:
            index.setdefault(key, label)
    return index


def _main_resolve(name, labels):
    return _main_index(labels).get(_main_key(name))


def _main_resolve_alias(name, aliases):
    if not aliases or not name:
        return name
    index = _main_index(aliases)     # sources only, exactly main
    current, seen = name, set()
    key = _main_key(current)
    while key and key not in seen and key in index:
        seen.add(key)
        current = aliases[index[key]]
        key = _main_key(current)
    return current


def _main_roots(mapping):
    index = _main_index(mapping)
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
            following = index.get(_main_key(canonical))
            if following is None or following == current:
                roots.update((alias, canonical) for alias in seen)
                break
            current = following
        else:
            cyclic.update(seen)
    return roots, cyclic


def _main_merge_map(mapping):
    _, cyclic = _main_roots(mapping)
    index = _main_index(mapping)
    resolved = {}
    for variant in mapping:
        if variant in cyclic:
            continue
        current = target = variant
        while True:
            canonical = mapping[current]
            target = canonical
            following = index.get(_main_key(canonical))
            if following is None or following == current:
                break
            current = following
        if target != variant:
            resolved[variant] = target
    return resolved


def _main_canonical(name, aliases):
    if not name:
        return ""
    matched = _main_index(aliases).get(_main_key(name))
    return (aliases[matched] if matched is not None else name).upper()


def _main_dedupe_mapping(speakers, registry):
    resolved = _main_merge_map(registry)
    forced = {}
    for actual in speakers:
        variant = _main_resolve(actual, resolved)
        canonical = resolved.get(variant)
        if canonical and actual != canonical:
            forced[actual] = canonical
    return forced


def _main_tag_proof(tag, known_names, aliases):
    """main's `get_attribution_tag_proofs` proof for one single-word tag."""
    forms = set(known_names) | set(aliases) | set(aliases.values())
    form_index = _main_index(forms)
    identities = {}
    for label in set(known_names) | set(aliases):
        matched = form_index.get(_main_key(label))
        if matched is not None:
            identities.setdefault(matched, set()).add(
                _main_resolve_alias(label, aliases))
    candidates = identities.get(form_index.get(_main_key(tag)), set())
    return next(iter(candidates)) if len(candidates) == 1 else None


def _main_same_identity(first, second):
    """main's `_is_same_tag_identity` reduced to single-word labels."""
    if _main_resolve(first, [second]):
        return True
    return _main_key(first) == _main_key(second)


def _main_gate_accepts(answer, expected, aliases, known_names):
    if expected is None or answer.upper() in ("", "UNKNOWN", "NARRATOR"):
        return expected is None
    canonical = _main_resolve_alias(answer.upper(), aliases)
    expected_canonical = _main_resolve_alias(expected, aliases)
    pool = set(known_names) | set(aliases.values())
    if _main_resolve(canonical, pool) and not _main_same_identity(
            canonical, expected_canonical):
        return False
    return True


# --------------------------------------------------------------------------
# Generator and fold-difference proof helpers.
# --------------------------------------------------------------------------
@st.composite
def contexts(draw):
    """A roster, a cast name set and a valid alias registry from the base names."""
    roster = tuple(sorted(set(draw(st.lists(st.sampled_from(_BASE), max_size=4)))))
    cast = tuple(sorted(set(draw(st.lists(st.sampled_from(_BASE), max_size=3)))))
    aliases = {}
    for source in draw(st.lists(st.sampled_from(_BASE), max_size=3, unique=True)):
        target = draw(st.sampled_from(_BASE))
        if target != source:
            aliases[source] = target
    try:
        from speaker_identity import get_validated_alias_graph
        aliases = get_validated_alias_graph(aliases)
    except ValueError:
        assume(False)
    return roster, cast, aliases


def _known(roster, cast, aliases):
    return set(roster) | set(cast) | get_alias_name_set(aliases)


def _head_chain(mapping, start, index):
    chain, current = [start], start
    while True:
        source = index.get_next_source(current)
        if source is None:
            return chain
        current = mapping[source]
        if current in chain:
            return chain
        chain.append(current)


def _main_chain(mapping, start):
    chain, current = [start], start
    index = _main_index(mapping)
    while True:
        following = index.get(_main_key(mapping[current])) if current in mapping else None
        if following is None or following == current:
            return chain
        current = following
        if current in chain:
            return chain
        chain.append(current)


def _extra_hops_are_fold_only(mapping, start, head_chain, main_chain):
    """True when each head-only hop starts at a spelling main's key cannot find."""
    if main_chain != head_chain[:len(main_chain)] or len(head_chain) <= len(main_chain):
        return False
    names = get_alias_name_set(mapping)
    main_keys = {_main_key(name) for name in names if _main_key(name)}
    index = get_alias_resolution_index(mapping)
    current = head_chain[len(main_chain) - 1]
    for expected in head_chain[len(main_chain):]:
        source = index.get_next_source(current)
        if source is None or _main_key(current) in main_keys:
            return False
        current = mapping[source]
        if current != expected:
            return False
    return True


class DifferentialResolutionTests(unittest.TestCase):
    @given(context=contexts())
    def test_label_and_alias_resolution_match_main_where_mains_key_matches(self, context):
        roster, cast, aliases = context
        known = _known(roster, cast, aliases)
        index = get_alias_resolution_index(aliases, set(roster) | set(cast))
        for query in _QUERIES:
            with self.subTest(query=query):
                main = _main_resolve(query, known)
                if main is not None:
                    self.assertEqual(main, resolve_speaker_label(query, known))
                if main is not None:
                    self.assertEqual(_main_resolve_alias(query, aliases),
                                     _resolve_alias_canonical(query, aliases, index))
                if _main_resolve(query, get_alias_name_set(aliases)) is not None:
                    self.assertEqual(_main_canonical(query, aliases),
                                     head_canonical(query, aliases))

    @given(context=contexts())
    def test_merge_map_matches_main_or_takes_only_fold_only_hops(self, context):
        roster, cast, aliases = context
        head = get_resolved_speaker_merge_map(aliases)
        main = _main_merge_map(aliases)
        if head == main:
            return
        index = get_alias_resolution_index(aliases)
        for variant in aliases:
            main_chain = _main_chain(aliases, variant)
            head_chain = _head_chain(aliases, variant, index)
            if main.get(variant) != head.get(variant):
                self.assertTrue(
                    _extra_hops_are_fold_only(aliases, variant, head_chain,
                                              main_chain),
                    (aliases, variant, main_chain, head_chain))

    @given(context=contexts())
    def test_dedupe_matches_main_or_renames_only_a_fold_only_link(self, context):
        from unittest.mock import patch
        roster, cast, aliases = context
        speakers = sorted(set(roster) | set(cast) | get_alias_name_set(aliases))
        if not speakers:
            assume(False)
        with tempfile.TemporaryDirectory(prefix="aa2-diff-") as directory:
            registry_path = Path(directory) / "aliases.json"
            registry_path.write_text(json.dumps(aliases), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), \
                    patch("review_script.call_llm_for_object", return_value={}):
                head, _renamed, _changes = dedupe_speakers(
                    None, "synthetic",
                    [{"speaker": name, "text": "One line."}
                     for name in speakers],
                    registry_path=str(registry_path))
        main = _main_dedupe_mapping(speakers, aliases)
        if head == main:
            return
        index = get_alias_resolution_index(aliases)
        for name in speakers:
            if head.get(name) == main.get(name):
                continue
            main_chain = _main_chain(aliases, name)
            head_chain = _head_chain(aliases, name, index)
            self.assertTrue(
                _extra_hops_are_fold_only(aliases, name, head_chain, main_chain),
                (aliases, name, main, head, main_chain, head_chain))


class DifferentialAttributionTests(unittest.TestCase):
    @given(context=contexts(), tag=st.sampled_from(_TAG_NAMES))
    def test_tag_evidence_matches_main_where_mains_key_matches(self, context, tag):
        roster, cast, aliases = context
        known = _known(roster, cast, aliases) | {
            name.upper() for name in _known(roster, cast, aliases)}
        forms = known | set(aliases) | set(aliases.values())
        main_proof = _main_tag_proof(tag, known, aliases)
        head_evidence = get_attribution_tag_evidence(
            [{"type": "SPOKEN", "text": "Yes,"}],
            f'“Yes,” said {tag}.', known, aliases)
        if _main_resolve(tag, forms) is not None:
            expected = {} if main_proof is None else {0: main_proof}
            self.assertEqual(expected, head_evidence, (known, aliases, tag))
        # Accept/refuse: main's reference for every known answer.
        for answer in sorted(known):
            main_ok = _main_gate_accepts(answer, main_proof, aliases, known)
            head_ok = _head_gate_passed(answer, main_proof, aliases, known)
            if head_ok == main_ok:
                continue
            # The only intended difference is the fold's own identity join:
            # head accepts two known spellings that main kept apart because the
            # fold is the identity rule for the comparison (#2462 related case).
            expected_canonical = _main_resolve_alias(main_proof or "", aliases)
            self.assertTrue(head_ok and not main_ok,
                            (known, aliases, answer, main_proof))
            self.assertEqual(get_speaker_identity_key(answer),
                             get_speaker_identity_key(expected_canonical))

    @given(context=contexts(), tag=st.sampled_from(_TAG_NAMES))
    def test_exact_shift_repair_writes_mains_speaker_or_a_fold_only_target(
            self, context, tag):
        roster, cast, aliases = context
        known = _known(roster, cast, aliases)
        forms = known | set(aliases) | set(aliases.values())
        main_proof = _main_tag_proof(tag, known, aliases)
        if main_proof is None:
            return
        if _main_resolve(tag, forms) is None:
            return
        frozen = [{"type": "SPOKEN", "text": "Yes,", "uid": "q"},
                  {"type": "NARRATOR", "text": f"said {tag}.", "uid": "t"}]
        source = f'“Yes,” said {tag}.'
        from pass_quality import (get_attribution_snapshot_digest,
                                  get_attribution_tag_proofs,
                                  get_attribution_tag_evidence_projection)
        proofs, continuations = get_attribution_tag_proofs(
            frozen, source, known, aliases)
        evidence = get_attribution_tag_evidence_projection(proofs, continuations)
        snapshot = get_attribution_snapshot_digest(
            [frozen, sorted(known), [], aliases])
        result = get_exact_attribution_shift_repair(
            frozen, [{"n": 0, "speaker": "NARRATOR"},
                     {"n": 1, "speaker": main_proof}],
            source, proofs, evidence, snapshot,
            established_names=known, speaker_aliases=aliases)
        repairs = result.get("accepted_metadata", {}).get("repairs")
        if not repairs:
            return
        self.assertEqual(_main_resolve_alias(main_proof, aliases),
                         repairs[0]["speaker"])


def _head_gate_passed(answer, expected, aliases, known_names):
    """`validate_attribution` for one SPOKEN line, without pytest."""
    from pass_quality import validate_attribution
    report = validate_attribution(
        [{"type": "SPOKEN", "text": "Yes,"}],
        [{"n": 0, "speaker": answer}],
        source_text='“Yes,” said something.',
        known_names=known_names,
        tag_evidence={} if expected is None else {0: expected},
        speaker_aliases=aliases)
    return report["passed"]


class ProfileTests(unittest.TestCase):
    def test_this_modules_property_tests_use_the_bounded_profile(self):
        import sys
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        expected = {
            "DifferentialResolutionTests."
            "test_label_and_alias_resolution_match_main_where_mains_key_matches",
            "DifferentialResolutionTests."
            "test_merge_map_matches_main_or_takes_only_fold_only_hops",
            "DifferentialResolutionTests."
            "test_dedupe_matches_main_or_renames_only_a_fold_only_link",
            "DifferentialAttributionTests."
            "test_tag_evidence_matches_main_where_mains_key_matches",
            "DifferentialAttributionTests."
            "test_exact_shift_repair_writes_mains_speaker_or_a_fold_only_target",
        }
        self.assertEqual(expected, set(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
