"""Speaker alias validation, resolution index, cycle checks, and safe proposals."""

from luke_group_labels import is_speaker_merge_allowed
from luke_identity_keys import (
    _get_pre_fold_key,
    _identity_key,
    _main_identity_key,
    get_normalized_speaker_label,
    get_speaker_label_index,
    resolve_speaker_label,
)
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
