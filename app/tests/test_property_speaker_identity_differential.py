"""Differential property test: the fold is a fallback, main's key is the answer.

Every lookup and every alias/chain traversal must return main's answer whenever
main's pre-#2378 key finds a match anywhere in the names the operation knows
(cast canonicals, cast aliases, registry sources AND targets, roster labels).
The fold may link names only when main's key finds nothing (#2464 r6).

The baseline is the vendored main algorithm in
`tests.main_speaker_identity_reference`: main's source-only indexes, main's
pre-#2378 identity key, main's key-level cycle stop, main's one-hop
`canonical()`, main's protected-edge merge map and main's persona/repair flow.
The single-word tag and validation helpers below approximate those paths.
The recorded cases check actual proof offsets, gate decisions and split reasons
from 7a0cc2b95. Each property either requires exact equality (main's key matched)
or proves the only difference is an intended fold-only link: head's chain
extends main's at a spelling main's key cannot find, a persona proposal links
fold-equal spellings, or two config keys that share one folded identity are
grouped by the repair. The render lookup additionally follows a script
spelling to the one stored key its identity names (#2497), so that spelling
reaches the existing alias entry main's exact lookup missed.

Synthetic names only. The example budget is the shared bounded profile
(30 examples); the report runs a seeded generator against the real trees.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import assume, example, given, strategies as st

from tests import hypothesis_profile
from tests import main_speaker_identity_reference as main_ref
from pass_quality import (_resolve_alias_canonical, get_attribution_tag_evidence,
                          get_exact_attribution_shift_repair)
from repair_voice_config import (apply_merges, canonical as head_canonical,
                                 find_splits as head_find_splits)
from review_script import dedupe_speakers
from speaker_identity import (get_alias_name_set, get_alias_resolution_index,
                              get_main_speaker_identity_key as _main_key,
                              get_resolved_speaker_merge_map,
                              get_safe_alias_proposals, get_speaker_identity_key,
                              get_validated_alias_graph, resolve_speaker_label)
from voice_collisions import get_person_key, is_split_person
import generate_personas
import tts

# The brief's spellings plus the classes gate 3 named: multiword, mixed case,
# protected labels, Cyrillic and kana. Greek accents and decomposition variants
# arrive through the mark strategies of `_QUERIES` below.
_BASE = ("JOSE", "JOSÉ", "Jose", "josé", "Josè", "JOSÈ", "ANNA", "Ana", "AÑA",
         "BOB", "AL", "MARÍA", "MARIA", "Sofía", "SOFIA", "JOSE MARIA",
         "MARIA JOSE", "AL SMITH", "ИВАН", "ИВАН\u0301", "ΘΕΟΔΩΡΟΣ",
         "ΘΕΟΔΩΡΟΣ\u0301", "カ", "ガ", "UNKNOWN", "NARRATOR")
_QUERIES = _BASE + ("Anna", "Bob", "Al", "jose", "josé", "jose maria")
_TAG_NAMES = tuple(name for name in _BASE
                   if name[:1].isupper() and " " not in name)


# --------------------------------------------------------------------------
# main's tag/gate shapes, built on the vendored main key. These cover the
# single-word tags the generator draws; the full sentence machinery is
# unchanged by this PR and is exercised by the attribution modules.
# --------------------------------------------------------------------------
def _main_index(labels):
    return main_ref.main_speaker_label_index(labels)


def _main_resolve(name, labels):
    return main_ref.main_resolve_speaker_label(name, labels)


def _main_resolve_alias(name, aliases):
    """main's `pass_quality._resolve_alias_canonical` (source-only, one key)."""
    if not aliases or not name:
        return name
    index = _main_index(aliases.keys())
    current, seen = name, set()
    key = main_ref.main_identity_key(current)
    while key and key not in seen and key in index:
        seen.add(key)
        current = aliases[index[key]]
        key = main_ref.main_identity_key(current)
    return current


def _main_merge_map(mapping):
    return main_ref.main_get_resolved_speaker_merge_map(mapping)


def _main_canonical(name, aliases):
    return main_ref.main_canonical(name, aliases)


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
    """main's single-word tag proof, with main's own form construction."""
    from pass_quality import (_MARRIED_WOMAN_TITLES, _SOURCE_SPEECH_TAG,
                              _get_speaker_title_and_words)
    # main only reads a tag the sentence-level tag matcher recognizes. Without
    # this guard the reconstruction could claim evidence main abstains on
    # (#2464 r8, reference N6). A trailing stress mark can be part of the tag.
    if not _SOURCE_SPEECH_TAG.match(f" said {tag}."):
        return None
    aliases = aliases or {}
    claimed_keys = {}
    for other in sorted(set(known_names) | set(aliases) | set(aliases.values()), key=str):
        other_key = main_ref.main_identity_key(other)
        if other_key:
            claimed_keys.setdefault(
                other_key,
                main_ref.main_identity_key(_main_resolve_alias(other, aliases)))
    form_canonicals = []
    for label in set(known_names) | set(aliases):
        canonical = _main_resolve_alias(label, aliases)
        canonical_key = main_ref.main_identity_key(canonical)
        titles, words = _get_speaker_title_and_words(label)
        forms = [label]
        if words:
            forms.extend([words[0], words[-1]])
            if len(words) > 1 and not _MARRIED_WOMAN_TITLES.intersection(titles):
                stripped = " ".join(words)
                claimed = claimed_keys.get(main_ref.main_identity_key(stripped))
                if claimed is None or claimed == canonical_key:
                    forms.append(stripped)
            title_count = len(label.split()) - len(words)
            if title_count:
                forms.append(" ".join(label.split()[:title_count + 1]))
        form_canonicals.extend((form, canonical) for form in forms)
    form_index = _main_index(form for form, _ in form_canonicals)
    identities = {}
    for form, canonical in form_canonicals:
        matched = form_index.get(main_ref.main_identity_key(form))
        if matched is not None:
            identities.setdefault(matched, set()).add(canonical)
    candidates = identities.get(form_index.get(main_ref.main_identity_key(tag)), set())
    if len(candidates) == 1:
        return next(iter(candidates))
    if not candidates:
        # The test source always writes the tag (`“Yes,” said <tag>.`), which is
        # main's `is_attested_name` path. Ambiguous identities still abstain.
        return tag.upper()
    return None


def _main_same_identity(first, second, established_pool=()):
    return main_ref.main_is_same_tag_identity(first, second, established_pool)


def _main_gate_accepts(answer, expected, aliases, known_names):
    """main's `validate_attribution` for one SPOKEN line (one-item shape).

    Copied from main: NARRATOR/empty is refused, UNKNOWN is the deliberately
    accepted unresolved placeholder, and the source-tag contradiction is only
    checked for a non-reserved answer. All answers here come from `known_names`,
    so main's attestation check does not fire.
    """
    speaker = answer.strip()
    if not speaker or speaker.upper() == "NARRATOR":
        return False
    if speaker.upper() == "UNKNOWN":
        return True
    if expected:
        canonical = _main_resolve_alias(speaker.upper(), aliases)
        expected_canonical = _main_resolve_alias(expected, aliases)
        pool = set(known_names) | set(aliases.values())
        if (_main_resolve(canonical, pool)
                and not _main_same_identity(canonical, expected_canonical, pool)):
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
        aliases = get_validated_alias_graph(aliases)
    except ValueError:
        assume(False)
    return roster, cast, aliases


@st.composite
def voice_configs(draw):
    """A voice config (direct entries and alias_of edges) and its script speakers."""
    keys = draw(st.lists(st.sampled_from(_BASE), min_size=2, max_size=4, unique=True))
    config = {}
    for key in keys:
        others = [name for name in keys if name != key]
        if others and draw(st.booleans()):
            config[key] = {"alias_of": draw(st.sampled_from(others)),
                           "seed": draw(st.sampled_from([-1, 5]))}
        else:
            config[key] = {"type": "custom",
                           "voice": draw(st.sampled_from(["Ryan", "Eric", "Serena"])),
                           "seed": draw(st.sampled_from([-1, 5]))}
    try:
        generate_personas.get_validated_voice_alias_map(config)
    except ValueError:
        assume(False)
    speakers = tuple(draw(st.lists(st.sampled_from(_BASE), min_size=1, max_size=3)))
    return config, speakers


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


def _reaches_alias_loop(voices, speaker):
    """Walk the saved cards by hand, so that a wrong refusal can't prove itself."""
    name, seen = tts.get_voice_config_key(speaker, voices), set()
    while name not in seen:
        seen.add(name)
        name = voices.get(name, {}).get("alias_of")
        if name is None:
            return False
    return True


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


def _head_persona_flow(voice_config, selected_speakers):
    """The production steps 1-3 of generate_personas with no model call."""
    config = {name: dict(entry) if isinstance(entry, dict) else entry
              for name, entry in voice_config.items()}
    original = generate_personas.get_validated_voice_alias_map(config)
    proposals = {}
    for speaker in selected_speakers:
        match = generate_personas.get_exact_alias_proposal(speaker, config)
        if match:
            proposals[speaker] = match
    resolved = get_safe_alias_proposals(
        [proposals], list(config) + list(selected_speakers), original)
    unique = generate_personas.get_unique_speakers(
        selected_speakers, resolved, config, original)
    return proposals, resolved, unique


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
        roster, cast, aliases = context
        speakers = sorted(set(roster) | set(cast) | get_alias_name_set(aliases))
        if not speakers:
            assume(False)
        with tempfile.TemporaryDirectory(prefix="aa2-diff-") as directory:
            registry_path = Path(directory) / "aliases.json"
            registry_path.write_text(json.dumps(aliases), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), \
                    patch("cliff_speaker_dedupe.call_llm_for_object", return_value={}):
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


class DifferentialPersonaAndRepairTests(unittest.TestCase):
    @example(config=(
        {"Jose": {"alias_of": "JOSE", "seed": -1},
         "JOSE": {"alias_of": "Jose", "seed": -1}},
        ("Jose",),
    ))
    @example(config=(
        {"AL": {"alias_of": "Jose", "seed": -1},
         "Jose": {"alias_of": "JOSE", "seed": -1},
         "JOSE": {"alias_of": "Jose", "seed": -1}},
        ("Al",),
    ))
    @example(config=(
        {"AL": {"alias_of": "Jose", "seed": -1},
         "Jose": {"type": "custom", "voice": "Ryan", "seed": -1}},
        ("Al",),
    ))
    @example(config=(
        {"JOSE": {"type": "custom", "voice": "Ryan", "seed": -1},
         "ИВАН\u0301": {"alias_of": "JOSE", "seed": -1},
         "JOSÉ": {"type": "custom", "voice": "Ryan", "seed": -1}},
        ("ИВАН",),
    ))
    @example(config=(
        {"JOSE": {"type": "custom", "voice": "Ryan", "seed": -1}},
        ("Jos\u00c9",),
    ))
    @given(config=voice_configs())
    def test_persona_selection_gives_every_speaker_a_voice(self, config):
        voices, speakers = config
        head_proposals, head_resolved, head_unique = _head_persona_flow(voices, speakers)
        main = main_ref.main_persona_flow(voices, speakers)
        head_config = {name: dict(entry) if isinstance(entry, dict) else entry
                       for name, entry in voices.items()}
        for speaker, target in head_resolved.items():
            head_config[speaker] = {**head_config.get(speaker, {}),
                                    "alias_of": target}
            head_config[speaker].setdefault("seed", -1)
        # Every script speaker ends the run with either an alias, a designed
        # persona, an existing voice entry, or a render-time accent/case fold
        # that resolves to one (#3414, owner decision 2026-12-17). This is the
        # B3 invariant: a proposal the human-key guard drops must be designed.
        for speaker in speakers:
            try:
                render_target = tts.get_resolved_speaker(speaker, head_config)
            except tts.VoiceAliasResolutionError:
                # A pre-existing alias cycle in `voices` is correctly refused at
                # render time (#3917); persona selection must not introduce one.
                self.assertTrue(_reaches_alias_loop(voices, speaker), (voices, speakers, speaker))
                continue
            self.assertTrue(
                speaker in head_resolved or speaker in head_unique
                or speaker in voices
                or (render_target != speaker and render_target in head_config),
                (voices, speakers, head_resolved, head_unique, render_target))
        for speaker, target in head_resolved.items():
            if speaker in main["resolved"]:
                continue
            # head added a fold-only alias: main's key of the speaker must find
            # no other configured name, and the target must be fold-equal.
            other_keys = {_main_key(name) for name in voices if name != speaker}
            self.assertNotIn(_main_key(speaker), other_keys,
                             (voices, speakers, speaker, target))
            self.assertEqual(get_speaker_identity_key(speaker),
                             get_speaker_identity_key(target),
                             (voices, speakers, speaker, target))
        # Never lose a persona main designed without giving the speaker a voice.
        for speaker in main["unique"]:
            if speaker in head_unique:
                continue
            self.assertIn(speaker, head_resolved,
                          (voices, speakers, main["unique"], head_unique))

    @example(config=(
        {"Jose": {"alias_of": "JOSE", "seed": -1},
         "JOSE": {"alias_of": "Jose", "seed": -1}},
        ("Jose",),
    ))
    @example(config=(
        {"AL": {"alias_of": "Jose", "seed": -1},
         "Jose": {"alias_of": "JOSE", "seed": -1},
         "JOSE": {"alias_of": "Jose", "seed": -1}},
        ("Al",),
    ))
    @example(config=(
        {"AL": {"alias_of": "Jose", "seed": -1},
         "Jose": {"type": "custom", "voice": "Ryan", "seed": -1}},
        ("Al",),
    ))
    @example(config=(
        {"Jose": {"type": "custom", "voice": "Ryan", "seed": -1},
         "JOSE": {"type": "custom", "voice": "Eric", "seed": -1}},
        ("JOSÉ",),
    ))
    @example(config=(
        {"JOSÉ": {"type": "custom", "voice": "Ryan", "seed": -1},
         "josé": {"type": "custom", "voice": "Eric", "seed": -1}},
        ("JOSE",),
    ))
    @example(config=(
        {"Jose": {"type": "custom", "voice": "Ryan", "seed": -1},
         "JOSE": {"type": "custom", "voice": "Eric", "seed": -1}},
        ("Jose",),
    ))
    @example(config=(
        {"Jose": {"type": "custom", "voice": "Ryan", "seed": -1},
         "JOSE": {"type": "custom", "voice": "Ryan", "seed": -1}},
        ("JOSÉ",),
    ))
    @given(config=voice_configs())
    def test_voice_lookup_matches_main_or_follows_an_intended_fold(self, config):
        voices, speakers = config
        _proposals, resolved, _unique = _head_persona_flow(voices, speakers)
        main = main_ref.main_persona_flow(voices, speakers)
        head_config = {name: dict(entry) if isinstance(entry, dict) else entry
                       for name, entry in voices.items()}
        for speaker, target in resolved.items():
            head_config[speaker] = {**head_config.get(speaker, {}),
                                    "alias_of": target}
            head_config[speaker].setdefault("seed", -1)
        for speaker in speakers:
            try:
                head_voice = tts.get_resolved_speaker(speaker, head_config)
            except tts.VoiceAliasResolutionError:
                head_voice = "RAISE VoiceAliasResolutionError"
            main_voice = main_ref.main_tts_resolved(speaker, main["config"])
            if head_voice == main_voice:
                continue
            if head_voice == "RAISE VoiceAliasResolutionError":
                # A folded spelling may reach a pre-existing alias cycle in
                # `voices` that main's exact lookup never entered (#3917).
                self.assertTrue(_reaches_alias_loop(voices, speaker), (voices, speakers, speaker))
                stored = tts.get_voice_config_key(speaker, voices)
                self.assertNotEqual(speaker, stored, (voices, speakers, speaker))
                self.assertEqual(get_speaker_identity_key(stored),
                                 get_speaker_identity_key(speaker),
                                 (voices, speakers, speaker, stored))
                self.assertEqual(speaker, main_voice, (voices, speakers, speaker))
                continue
            if (get_person_key(head_voice) == get_person_key(main_voice)
                    and is_split_person(voices, head_voice)):
                # #3413: main linked one of a person's two voices to the other.
                # Head links neither, so the speaker keeps its saved answer.
                self.assertEqual(tts.get_resolved_speaker(speaker, voices), head_voice,
                                 (voices, speakers, speaker))
                continue
            if speaker in resolved:
                # #3413: a spelling without an entry takes its person's one voice.
                # Main could not reach it, because more than one entry holds it.
                self.assertNotIn(speaker, voices, (voices, speakers, speaker))
                self.assertEqual(get_person_key(speaker), get_person_key(resolved[speaker]),
                                 (voices, speakers, speaker))
                self.assertEqual(speaker, main_voice, (voices, speakers, speaker))
                continue
            # #2497: the render lookup now resolves a script spelling to the
            # stored key main's own identity already grouped with it (main's
            # key first, then a unique accent fold), then follows that entry's
            # alias. Main's exact lookup missed the spelling entirely. A fold
            # shared by stored keys with two voices stays unresolved in
            # `get_voice_config_key`, so no separately configured voice is
            # chosen for another (#3698).
            stored = tts.get_voice_config_key(speaker, voices)
            self.assertNotEqual(speaker, stored, (voices, speakers, speaker))
            self.assertEqual(get_speaker_identity_key(stored),
                             get_speaker_identity_key(speaker),
                             (voices, speakers, speaker, stored))
            self.assertEqual(speaker, main_voice, (voices, speakers, speaker))

    @example(context=(("ANNA", "JOSÉ"), (), {"ANNA": "JOSE"}))
    @given(context=contexts())
    def test_find_splits_matches_mains_keys_and_only_groups_fold_pairs(self, context):
        roster, cast, aliases = context
        config = {name: {"type": "custom",
                         "voice": "Eric" if index % 2 else "Ryan",
                         "seed": -1}
                  for index, name in enumerate(sorted(set(roster) | set(cast)))}
        if len(config) < 2:
            return
        counts = {name: index + 1 for index, name in enumerate(config)}
        head_splits = head_find_splits(config, aliases, counts)
        main_splits = main_ref.main_find_splits(config, aliases, counts)
        # A configured key is a known name, so its display is main's answer.
        for name in config:
            self.assertEqual(main_ref.main_canonical(name, aliases).upper(),
                             head_canonical(name, aliases, list(config)).upper(),
                             (config, aliases, name))
        head_groups = {frozenset(split["keys"]) for split in head_splits}
        main_groups = {frozenset(split["keys"]) for split in main_splits}
        # head only ever groups more: every split main reported is still one
        # group, possibly together with fold-equal keys.
        for group in main_groups:
            self.assertTrue(any(group <= head for head in head_groups),
                            (config, aliases, main_splits, head_splits))
        for group in head_groups - main_groups:
            # Owner decision 2026-12-17 (#3418): names differing only by accent
            # or case are one person, so an alias target (JOSE) may join an
            # accented voice key (JOSÉ). Fold after resolving each key's alias.
            keys = {
                get_speaker_identity_key(main_ref.main_canonical(name, aliases))
                for name in group
            }
            self.assertEqual(1, len(keys), (config, aliases, group))

    @given(context=contexts())
    def test_repair_apply_only_merges_what_the_head_splits_report(self, context):
        roster, cast, aliases = context
        config = {name: {"type": "custom",
                         "voice": "Eric" if index % 2 else "Ryan",
                         "seed": -1}
                  for index, name in enumerate(sorted(set(roster) | set(cast)))}
        counts = {name: index for index, name in enumerate(config)}
        splits = head_find_splits(config, aliases, counts)
        merged = apply_merges(config, splits)
        self.assertEqual(set(config), set(merged))
        for split in splits:
            winner = split["winner"]
            for key in split["keys"]:
                self.assertEqual(merged[key], config[winner], (config, aliases, split))
        untouched = [name for name in config
                     if not any(name in split["keys"] for split in splits)]
        for name in untouched:
            self.assertEqual(config[name], merged[name])


class RecordedBaselineTests(unittest.TestCase):
    """Synthetic outputs from the production functions at 7a0cc2b95 (#2498)."""

    def test_split_review_reasons(self):
        for kind, reason in (
                ("custom", "richer voice configuration; NOTE 'Mira' has more lines (5 vs 3)"),
                ("clone", "AMBIGUOUS - conflicting deliberate voice configurations; needs a human choice")):
            config = {"MIRA": {"type": "lora", "adapter_id": "a"},
                      "Mira": {"type": kind, "voice": "b", "adapter_id": "b"}}
            counts = {"MIRA": 3, "Mira": 5}
            baseline = main_ref.main_find_splits(config, {}, counts)
            self.assertEqual(reason, baseline[0]["reason"])
            self.assertEqual(baseline, head_find_splits(config, {}, counts))

    def test_tag_proof_and_gate_with_separate_accent_siblings(self):
        from pass_quality import get_attribution_tag_proofs, validate_attribution
        entries = [{"type": "SPOKEN", "text": "Yes,"}]
        source = "“Yes,” said José."
        names = {"JOSE", "JOSÉ", "ROSE", "MIRA"}
        for alias, expected, accepted in (("JOSÉ", "ROSE", {"JOSÉ", "ROSE"}),
                                          ("JOSE", "JOSÉ", {"JOSÉ"})):
            aliases = {alias: "ROSE"}
            proof = get_attribution_tag_proofs(entries, source, names, aliases)[0][0]
            self.assertEqual((expected, [1, 5], [6, 16], [12, 16]),
                             (proof["speaker"], proof["quote_bounds"],
                              proof["reporting_tag_bounds"], proof["name_bounds"]))
            for answer in names:
                report = validate_attribution(
                    entries, [{"n": 0, "speaker": answer}], source_text=source,
                    known_names=names, speaker_aliases=aliases)
                self.assertEqual(answer in accepted, report["passed"], report)
                self.assertEqual([] if answer in accepted else ["speaker_contradicts_source_tag"],
                                 [finding["code"] for finding in report["findings"]])


class DifferentialAttributionTests(unittest.TestCase):
    # The old key already ignores the combining stress mark on ИВАН (#3700).
    # Only the accent fallback joins JOSE to JOSÉ when JOSE is absent (#3914).
    @example(context=((), (), {"JOSÉ": "JOSE", "ИВАН\u0301": "JOSE"}), tag="ИВАН")
    @example(context=((), (), {"JOSÉ": "BOB"}), tag="JOSE")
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
        elif not any(get_person_key(name) == get_person_key(tag)
                     and _main_resolve(name, aliases) is None for name in known):
            # At a final period a new accent match needs a whole, direct
            # roster name. An alias alone cannot supply the evidence.
            self.assertEqual({}, head_evidence, (known, aliases, tag))
        # Accept/refuse: main's reference for every known answer.
        for answer in sorted(known):
            main_ok = _main_gate_accepts(answer, main_proof, aliases, known)
            head_ok = _head_gate_passed(answer, main_proof, aliases, known)
            if head_ok == main_ok:
                continue
            # The only intended difference is the fold's own identity join:
            # head accepts two known spellings that main kept apart because the
            # fold is the identity rule for the comparison (#2462 related case).
            self.assertTrue(head_ok and not main_ok,
                            (known, aliases, answer, main_proof))
            index = get_alias_resolution_index(
                aliases, set(known) | set(aliases.values()))
            answer_canonical = _resolve_alias_canonical(answer.upper(), aliases, index)
            expected_canonical = _resolve_alias_canonical(main_proof or "", aliases, index)
            answer_words = {get_speaker_identity_key(word)
                            for word in answer_canonical.split()}
            expected_words = {get_speaker_identity_key(word)
                              for word in expected_canonical.split()}
            self.assertTrue(expected_words and expected_words <= answer_words,
                            (known, aliases, answer, main_proof,
                             answer_canonical, expected_canonical))
            pool = set(known) | set(aliases.values())
            answer_identity = resolve_speaker_label(answer_canonical, pool)
            expected_identity = resolve_speaker_label(expected_canonical, pool)
            self.assertFalse(
                answer_identity is not None and expected_identity is not None
                and answer_identity != expected_identity
                and get_speaker_identity_key(answer_canonical)
                == get_speaker_identity_key(expected_canonical),
                (known, aliases, answer, main_proof,
                 answer_canonical, expected_canonical,
                 answer_identity, expected_identity))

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


class DeterministicPersonaRepairTests(unittest.TestCase):
    """The gate-3 B3/M1 inputs, plus their controls, against vendored main.

    These are the cases the report's larger seeded run found; keeping them
    deterministic means CI pins the exact flow that lost a voice without
    needing the generator to hit the shape again.
    """

    CASES = (
        # (name, voice config, script speakers)
        ("alias_source_plain", {"ANNA": {"type": "custom", "voice": "Ryan"},
                                "JOSÉ": {"alias_of": "ANNA", "seed": -1}}, ["JOSE"]),
        ("alias_source_both_spellings", {"ANNA": {"type": "custom", "voice": "Ryan"},
                                         "JOSÉ": {"alias_of": "ANNA", "seed": -1}},
         ["JOSÉ", "JOSE"]),
        ("true_explicit_alias", {"ANNA": {"type": "custom", "voice": "Ryan"},
                                 "JOSE": {"alias_of": "ANNA", "seed": -1}}, ["JOSE"]),
        ("multiword_alias_source", {"ANNA": {"type": "custom", "voice": "Ryan"},
                                    "MARÍA": {"alias_of": "ANNA", "seed": -1}},
         ["MARIA", "Maria"]),
        ("multiword_both_spellings", {"JOSE MARIA": {"type": "custom", "voice": "Ryan"},
                                      "JOSÉ MARÍA": {"alias_of": "JOSE MARIA", "seed": -1}},
         ["JOSE MARIA", "JOSÉ MARÍA"]),
        ("fold_merge_no_human_alias", {"ANNA": {"type": "custom", "voice": "Ryan"},
                                       "JOSÉ": {"type": "custom", "voice": "Eric"}},
         ["JOSE"]),
        # #2464 A1: the target has its own configured entry, so the accent
        # sibling must not claim it. Main designs the target and keeps both
        # direct voices; both directions of the pair are checked.
        ("configured_pair_plain_target", {"JOSE": {"type": "custom", "voice": "Ryan",
                                                   "seed": 4},
                                          "JOSÉ": {"type": "custom", "voice": "Eric",
                                                   "seed": 5}},
         ["JOSE"]),
        ("configured_pair_accent_target", {"JOSE": {"type": "custom", "voice": "Ryan",
                                                    "seed": 4},
                                           "JOSÉ": {"type": "custom", "voice": "Eric",
                                                    "seed": 5}},
         ["JOSÉ"]),
    )

    def test_persona_selection_and_voice_entries(self):
        for name, voices, speakers in self.CASES:
            with self.subTest(name=name):
                config = {key: dict(value) for key, value in voices.items()}
                _proposals, resolved, unique = _head_persona_flow(config, speakers)
                main = main_ref.main_persona_flow(config, speakers)
                head_config = {key: dict(value) for key, value in config.items()}
                for speaker, target in resolved.items():
                    head_config[speaker] = {**head_config.get(speaker, {}),
                                            "alias_of": target}
                for speaker in speakers:
                    # Every script speaker has a voice after the run.
                    self.assertTrue(speaker in resolved or speaker in unique
                                    or speaker in config, (name, speaker))
                    head_voice = tts.get_resolved_speaker(speaker, head_config)
                    main_voice = main_ref.main_tts_resolved(speaker, main["config"])
                    if name == "fold_merge_no_human_alias":
                        # The disclosed #2378 merge: JOSE takes JOSÉ's voice.
                        self.assertEqual("JOSÉ", head_voice)
                        continue
                    stored = tts.get_voice_config_key(speaker, head_config)
                    if stored != speaker:
                        # #2497: main's exact lookup missed the spelling; head
                        # reaches the saved alias entry the script spelling
                        # already names.
                        self.assertEqual("ANNA", head_voice, (name, speaker))
                        self.assertEqual(speaker, main_voice, (name, speaker))
                    else:
                        self.assertEqual(main_voice, head_voice, (name, speaker))
                    self.assertEqual(speaker in main["resolved"],
                                     speaker in resolved, (name, speaker))
                if name != "fold_merge_no_human_alias":
                    self.assertEqual(sorted(main["unique"]), sorted(unique), name)

    def test_repair_report_and_apply_keep_configured_voices(self):
        cases = (
            ("m1_seeded", {"ANNA": {"type": "custom", "voice": "Ryan", "seed": -1},
                           "JOSE": {"type": "custom", "voice": "Eric", "seed": 5}}),
            ("m1_unseeded", {"ANNA": {"type": "custom", "voice": "Ryan", "seed": -1},
                             "JOSE": {"type": "custom", "voice": "Eric", "seed": -1}}),
            ("legit_split", {"Anastasia": {"type": "lora", "voice": "Ryan",
                                           "seed": "-1",
                                           "adapter_id": "husky_tenor_30s_m_fantasy"},
                             "ANASTASIA": {"type": "custom", "voice": "Eric",
                                           "seed": "-1"}}),
            ("alias_target_accent_fold", {"ANNA": {"type": "custom", "voice": "Ryan", "seed": -1},
                                          "JOSÉ": {"type": "custom", "voice": "Eric", "seed": -1}}),
        )
        for name, config in cases:
            with self.subTest(name=name):
                if name.startswith("m1"):
                    aliases = {"JOSÉ": "ANNA"}
                    counts = {key: 1 for key in config}
                elif name == "alias_target_accent_fold":
                    aliases = {"ANNA": "JOSE"}
                    counts = {"ANNA": 1, "JOSÉ": 2}
                else:
                    aliases = {}
                    counts = {"Anastasia": 68, "ANASTASIA": 2}
                head_splits = head_find_splits(config, aliases, counts)
                main_splits = main_ref.main_find_splits(config, aliases, counts)
                if name.startswith("m1"):
                    self.assertEqual([], head_splits)
                    self.assertEqual(main_splits, head_splits)
                    self.assertEqual(config, apply_merges(config, head_splits))
                elif name == "alias_target_accent_fold":
                    self.assertEqual([], main_splits)
                    self.assertEqual(1, len(head_splits))
                    self.assertEqual(["ANNA", "JOSÉ"], sorted(head_splits[0]["keys"]))
                    self.assertEqual("JOSÉ", head_splits[0]["winner"])
                else:
                    self.assertEqual(1, len(head_splits))
                    self.assertEqual(
                        [(split["canonical"], split["keys"], split["winner"])
                         for split in main_splits],
                        [(split["canonical"], split["keys"], split["winner"])
                         for split in head_splits])

    def test_fold_only_canonical_source_and_known_key_control(self):
        registry = {"Josè": "BOB", "AL": "JOSÉ"}
        self.assertEqual("BOB", head_canonical("JOSE", registry))
        self.assertEqual("JOSE", head_canonical("JOSE", registry, ["JOSE"]))
        self.assertEqual(_main_canonical("JOSE", registry), "JOSE")


class DeterministicAccentTagEvidenceTests(unittest.TestCase):
    """#2464 A2: exact accent tag evidence beats the fold on a split roster.

    Sol gate 4 reproduced `attribute_batch` returning JOSE for a source that
    says José while the roster carries both spellings. The gate must contradict
    the other established identity exactly as main does, and keep accepting the
    fold's unique fallback when only one spelling is established.
    """

    def test_stressed_alias_before_a_period_needs_a_roster_entry(self):
        # #3700: pin the answer independently of the reference and the matcher.
        aliases = {"JOSÉ": "JOSE", "ИВАН\u0301": "JOSE"}
        entries = [{"type": "SPOKEN", "text": "Yes,"}]
        source = "“Yes,” said ИВАН."
        known = {"JOSÉ", "JOSE", "ИВАН\u0301"}
        self.assertEqual("JOSE", _main_tag_proof("ИВАН", known, aliases))
        self.assertEqual({0: "JOSE"}, get_attribution_tag_evidence(
            entries, source, known, aliases))
        self.assertEqual({}, get_attribution_tag_evidence(
            entries, source, {"JOSÉ", "JOSE"}, aliases))

    def test_split_roster_contradicts_like_main_and_the_fallback_survives(self):
        from pass_quality import validate_attribution
        entry = [{'type': 'SPOKEN', 'text': 'Yes,'}]
        split = {'JOSE', 'JOSÉ', 'BOB'}
        cases = (
            # (source, tag evidence, answer, roster, accepted, main proof)
            ('“Yes,” said José.', 'JOSÉ', 'JOSE', split, False, 'JOSÉ'),
            ('“Yes,” said Jose.', 'JOSE', 'JOSÉ', split, False, 'JOSE'),
            ('“Yes,” said José.', 'JOSÉ', 'JOSÉ', split, True, 'JOSÉ'),
            ('“Yes,” said Jose.', 'JOSE', 'JOSE', split, True, 'JOSE'),
            ('“Yes,” said José.', 'JOSE', 'JOSÉ', {'JOSE'}, True, None),
            ('“Yes,” said Jose.', 'JOSÉ', 'JOSE', {'JOSÉ'}, True, None),
        )
        for source, evidence, answer, roster, accepted, main_proof in cases:
            with self.subTest(source=source, answer=answer, roster=roster):
                report = validate_attribution(
                    entry, [{'n': 0, 'speaker': answer}],
                    source_text=source, known_names=roster)
                self.assertEqual(accepted, report['passed'], report)
                if accepted:
                    continue
                self.assertEqual('speaker_contradicts_source_tag',
                                 report['findings'][0]['code'])
                self.assertEqual(evidence, report['findings'][0]['expected'])
                self.assertFalse(_main_gate_accepts(
                    answer, main_proof, {}, roster))

    def test_folded_alias_and_dotted_lookup_keep_mains_spelling(self):
        # #2509: the differential only compared single-word tags. These rows
        # pin the two alias cases the #2464 gate left open, against the same
        # main reference the other properties use.
        from pass_quality import (get_attribution_snapshot_digest,
                                  get_attribution_tag_evidence,
                                  get_attribution_tag_proofs,
                                  get_exact_attribution_shift_repair,
                                  validate_attribution)

        def gate(answer, roster, aliases, source):
            return validate_attribution(
                [{'type': 'SPOKEN', 'text': 'Yes,'}],
                [{'n': 0, 'speaker': answer}], source_text=source,
                known_names=roster, speaker_aliases=aliases)['passed']

        # N1: `Mr. Jose` proves the exact personal name JOSE; the same answer
        # spelling must pass instead of following `MR. JOSÉ -> ANNA`.
        dotted_roster = {'JOSE', 'ANNA', 'MR. JOSÉ'}
        dotted_aliases = {'MR. JOSÉ': 'ANNA'}
        dotted_source = '“Yes,” said Mr. Jose.'
        self.assertEqual({0: 'JOSE'}, get_attribution_tag_evidence(
            [{'type': 'SPOKEN', 'text': 'Yes,'}], dotted_source,
            dotted_roster, dotted_aliases))
        for answer in ('MR. JOSE', 'JOSE', 'ANNA', 'MR. JOSÉ'):
            with self.subTest(case='dotted', answer=answer):
                main_ok = _main_gate_accepts(
                    answer, 'JOSE', dotted_aliases, dotted_roster)
                self.assertEqual(main_ok, gate(
                    answer, dotted_roster, dotted_aliases, dotted_source))

        # N2: with only the alias `MR. JOSE -> ANNA`, the undotted `José` keeps
        # the written JOSÉ, exactly as main; the unaccented spelling still
        # follows the saved alias. The reference's single-word proof
        # reproduces main's JOSÉ.
        copied_roster = {'ANNA', 'MR. JOSE'}
        copied_aliases = {'MR. JOSE': 'ANNA'}
        # An undotted mention supplies the name evidence needed by both
        # the differential and the exact-shift repair (#2918).
        accented_source = '“Yes,” said José. José waited.'
        self.assertEqual(
            {0: _main_tag_proof('José', copied_roster, copied_aliases)},
            get_attribution_tag_evidence(
                [{'type': 'SPOKEN', 'text': 'Yes,'}], accented_source,
                copied_roster, copied_aliases))
        for answer in ('ANNA', 'JOSÉ', 'MR. JOSE'):
            with self.subTest(case='undotted', answer=answer):
                main_ok = _main_gate_accepts(
                    answer, 'JOSÉ', copied_aliases, copied_roster)
                self.assertEqual(main_ok, gate(
                    answer, copied_roster, copied_aliases, accented_source))

        # Both shared paths: the native gate above and the exact-shift repair.
        frozen = [{'type': 'SPOKEN', 'text': 'Yes,', 'uid': 'q'},
                  {'type': 'NARRATOR', 'text': 'said Mr. Jose.', 'uid': 't'}]
        proofs, continuations = get_attribution_tag_proofs(
            frozen, dotted_source, dotted_roster, dotted_aliases)
        evidence = {0: 'JOSE'}
        snapshot = get_attribution_snapshot_digest(
            [frozen, sorted(dotted_roster), [], dotted_aliases])
        result = get_exact_attribution_shift_repair(
            frozen, [{'n': 0, 'speaker': 'NARRATOR'},
                     {'n': 1, 'speaker': 'MR. JOSE'}],
            dotted_source, proofs, evidence, snapshot,
            established_names=dotted_roster, speaker_aliases=dotted_aliases)
        self.assertEqual('JOSE', result['accepted_metadata']['repairs'][0]['speaker'])
        copied_frozen = [frozen[0], {**frozen[1], 'text': 'said José.'}]
        copied_proofs, _ = get_attribution_tag_proofs(
            copied_frozen, accented_source, copied_roster, copied_aliases)
        copied_snapshot = get_attribution_snapshot_digest(
            [copied_frozen, sorted(copied_roster), [], copied_aliases])
        shifted = get_exact_attribution_shift_repair(
            copied_frozen, [{'n': 0, 'speaker': 'NARRATOR'},
                            {'n': 1, 'speaker': 'JOSÉ'}],
            accented_source, copied_proofs, {0: 'JOSÉ'}, copied_snapshot,
            established_names=copied_roster, speaker_aliases=copied_aliases)
        self.assertEqual('JOSÉ', shifted['accepted_metadata']['repairs'][0]['speaker'])
        refused = get_exact_attribution_shift_repair(
            copied_frozen, [{'n': 0, 'speaker': 'NARRATOR'},
                            {'n': 1, 'speaker': 'ANNA'}],
            accented_source, copied_proofs, {0: 'JOSÉ'}, copied_snapshot,
            established_names=copied_roster, speaker_aliases=copied_aliases)
        self.assertNotIn('accepted_metadata', refused)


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
            "DifferentialPersonaAndRepairTests."
            "test_persona_selection_gives_every_speaker_a_voice",
            "DifferentialPersonaAndRepairTests."
            "test_voice_lookup_matches_main_or_follows_an_intended_fold",
            "DifferentialPersonaAndRepairTests."
            "test_find_splits_matches_mains_keys_and_only_groups_fold_pairs",
            "DifferentialPersonaAndRepairTests."
            "test_repair_apply_only_merges_what_the_head_splits_report",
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
