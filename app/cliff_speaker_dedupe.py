"""Speaker deduplication and voice_config remapping helpers for script review.

Third layer of the review_script split (#4261); depends on cliff_review_source_order and cliff_review_checkpoint.
"""
import errno
import os
import stat
from core import SPEAKER_MERGE_MARKER
import json
import time
import copy
from bisect import bisect_right
from dataclasses import replace
from collections import Counter
from functools import cache, partial
from completed_review_receipt import get_review_sidecar_identity
from generate_script import LLMGenParams, call_llm_for_object
from lora_evidence import get_tts_model_settings
from voice_config_store import (_MAX_VOICE_CONFIG_DEPTH, VoiceConfigTooLargeError, get_voice_config_write_options,
                                is_voice_config_depth_exceeded)
from json_metadata import safe_load_json
from utils import file_lock, atomic_json_write
from speaker_identity import (
    get_normalized_speaker_label,
    resolve_alias_source,
    resolve_speaker_label,
    is_group_speaker_label,
    is_speaker_merge_allowed,
    get_resolved_speaker_merge_map,
    get_validated_alias_graph,
    get_safe_alias_proposals,
)
from review_startup import record_failure, get_safe_file_name, get_safe_error
from bracket_roles import is_bracket_system_row

from cliff_review_source_order import _loads_bounded_json
from cliff_review_checkpoint import SPEAKER_DEDUPE_SYSTEM_PROMPT


def _get_standalone_sidecar_bytes(data, *, encoder=None):
    """Match atomic_json_write's native text newlines for newly written companions."""
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, cls=encoder)
    return text.replace('\n', os.linesep).encode('utf-8')


def _collect_speaker_samples(entries, max_per_speaker=4):
    samples = {}
    for e in entries:
        if is_bracket_system_row(e):
            continue
        sp = (e.get("speaker") or e.get("type") or "").strip()
        txt = (e.get("text") or "").strip()
        if not get_normalized_speaker_label(sp) or not txt:
            continue
        lines = samples.setdefault(sp, [])
        if len(lines) < max_per_speaker:
            lines.append(txt[:160])
    return samples


class DedupeResult(tuple):
    """The usual three-tuple plus the alias identity this operation committed."""

    alias_identity: dict[str, str | None] | None
    alias_bytes: dict | None
    alias_expected: dict[str, str | None] | None

    def __new__(cls, mapping, renamed, changes, alias_identity=None, alias_bytes=None,
                alias_expected=None):
        result = super().__new__(cls, (mapping, renamed, changes))
        result.alias_identity = alias_identity
        result.alias_bytes = alias_bytes
        result.alias_expected = alias_expected
        return result


def dedupe_speakers(client, model_name, entries, registry_path=None,
                    max_tokens=2000, temperature=0.2, context_length=None, params=None,
                    registry_staging=None, stage_aliases=False):
    """Ask the LLM to merge speaker labels that are the same character.
    Does not mutate `entries` - the caller applies the returned changes. If
    `registry_path` is given, the shared canonical names there are fed to the
    model and updated, so the same character keeps one canonical name across
    multiple books (a series).
    Returns (mapping, renamed_count, changes), where changes is a list of
    (index, key, new_value) tuples to apply to the caller's own entries list.

    This stage runs AFTER the review's last batch, so it reports its own
    progress under SPEAKER_MERGE_MARKER instead of leaving the finished
    "Reviewing batch N/N" line as the newest marker (#2037). Every whole label
    list goes to the model in ONE call, so its count is that call's number:
    "call 1/1". The lines are plain stdout like the review's own, so they land
    in the task log the UI reads and in the downloadable review log."""
    import hashlib
    started = time.monotonic()
    samples = _collect_speaker_samples(entries)
    speakers = sorted(samples.keys())
    if not speakers:
        return DedupeResult({}, 0, [])

    planned_calls = 1 if len(speakers) >= 2 else 0
    plan = "1 model call" if planned_calls else "no model call needed"
    print(f"{SPEAKER_MERGE_MARKER} {len(speakers)} speaker label(s), {plan}", flush=True)

    # Load existing alias map / cross-book canonical registry. Entries here are
    # treated as KNOWN aliases and applied deterministically (this is how a
    # nickname file from find_nicknames.py gets honored on a re-run).
    def get_current_registry():
        if not registry_path or not os.path.exists(registry_path):
            return {}
        try:
            with open(registry_path, "r", encoding="utf-8-sig") as f:
                current = _loads_bounded_json(f.read())
            get_validated_alias_graph(current)
            return current
        except (ValueError, OSError) as e:
            raise ValueError(f"Invalid alias registry at {get_safe_file_name(registry_path)}: {e}") from e

    initial_registry = get_current_registry()
    registry = get_resolved_speaker_merge_map(initial_registry, saved=True)
    existing_canonicals = sorted(set(registry.values())) if registry else []

    def _resolve_label(name):
        """Return the actual speaker label that `name` refers to (using the
        same normalization generation uses), or None."""
        return resolve_speaker_label(name, samples.keys())

    def get_script_merges(stored, proposed=None):
        resolved = proposed | stored if proposed else stored
        clean = {}
        for actual in speakers:
            variant = resolve_alias_source(actual, resolved, speakers)
            canonical = resolved.get(variant)
            if not canonical or actual == canonical:
                continue
            # A saved link can keep its old rule, but a punctuation-insensitive
            # lookup must not extend that rule to a newly matched group.
            saved = variant in stored and (is_group_speaker_label(variant) or not is_group_speaker_label(actual))
            if is_speaker_merge_allowed(actual, canonical, saved=saved):
                clean[actual] = canonical
        return clean

    forced_map = get_script_merges(registry)

    catalog_lines = []
    for sp in speakers:
        sample_str = " | ".join(samples[sp])
        catalog_lines.append(f'- "{sp}": {sample_str}')
    user_parts = []
    if existing_canonicals:
        user_parts.append("EXISTING CANONICAL NAMES (reuse these exact spellings when applicable):")
        user_parts.append(", ".join(existing_canonicals))
        user_parts.append("")
    if forced_map:
        user_parts.append("KNOWN ALIASES (already confirmed — apply these and reuse the spelling):")
        user_parts.append(json.dumps(forced_map, ensure_ascii=False))
        user_parts.append("")
    user_parts.append("SPEAKER LABELS IN THIS SCRIPT:")
    user_parts.extend(catalog_lines)
    user_parts.append("\nReturn the JSON merge map now.")
    user_prompt = "\n".join(user_parts)

    mapping = {}
    if planned_calls:
        print(f"{SPEAKER_MERGE_MARKER} call 1/1 - asking the model", flush=True)
    call_started = time.monotonic()
    try:
        call_params = replace(params or LLMGenParams(), max_tokens=max_tokens,
                              temperature=temperature,
                              context_length=(context_length if context_length is not None
                                              else params.context_length if params else None),
                              hard_max_tokens=12000,
                              task_max_tokens=max_tokens, task_hard_max_tokens=12000,
                              request_output_ceiling=12000)
        result = (call_llm_for_object(
            client, model_name, SPEAKER_DEDUPE_SYSTEM_PROMPT, user_prompt, call_params,
            label="SPEAKER DEDUPE") if len(speakers) >= 2 else {})
        # call_llm_for_object returns {} for an accepted (possibly empty) object
        # and [] when every attempt failed, so this is the one place the two are
        # distinguishable - say which happened instead of reporting the failure
        # as a 0-label success.
        mapping = result if isinstance(result, dict) else {}
        if planned_calls:
            outcome = (f"{len(mapping)} label(s) proposed" if isinstance(result, dict)
                       else "no usable response - applying known aliases only")
            print(f"{SPEAKER_MERGE_MARKER} call 1/1 finished in "
                  f"{time.monotonic() - call_started:.1f}s - {outcome}", flush=True)
    except Exception as e:
        # LLM unavailable — still apply the known aliases from the file
        if planned_calls:
            print(f"{SPEAKER_MERGE_MARKER} call 1/1 failed after "
                  f"{time.monotonic() - call_started:.1f}s ({type(e).__name__}: {e}) - "
                  f"applying known aliases only", flush=True)
        print(f"  Speaker dedupe LLM step failed ({e}); applying known aliases only.")

    # Sanitize: drop no-ops, self-maps, and any NARRATOR merges
    proposals = []
    for variant, canonical in mapping.items():
        if not isinstance(variant, str) or not isinstance(canonical, str):
            continue
        variant, canonical = variant.strip(), canonical.strip()
        if not get_normalized_speaker_label(variant) or not get_normalized_speaker_label(canonical):
            continue
        actual = _resolve_label(variant)
        if not actual or actual == canonical:
            continue
        # A removed human alias must not be restored by the in-flight model.
        if resolve_alias_source(actual, initial_registry, speakers) is not None:
            continue
        proposals.append({actual: canonical})

    def get_updated_registry(current):
        accepted = get_safe_alias_proposals(proposals, speakers, current)
        updated = dict(current)
        updated.update(accepted)
        # Resolve stored chains separately so a proposal cannot inherit their old rule.
        stored = get_resolved_speaker_merge_map(current, saved=True)
        resolved = get_resolved_speaker_merge_map(updated) if accepted else {}
        return updated, get_script_merges(stored, resolved)

    alias_identity = None
    alias_bytes = None
    alias_expected = None
    if registry_path:
        # Revalidate while locked before deriving either saved aliases or the
        # changes returned to the caller. Keep human registry entries verbatim.
        with file_lock(registry_path):
            current_registry = get_current_registry()
            updated_registry, clean_map = get_updated_registry(current_registry)
            if registry_staging is not None:
                from project_scope_files import capture_scope_file
                parent = os.path.dirname(os.path.abspath(registry_path))
                _, raw = capture_scope_file(parent, os.path.basename(registry_path),
                                             limit=4 * 1024**2, include_bytes=True)
                # Tie the decisions above to the exact bytes that will be
                # compared again under the publication lock.
                try:
                    captured = _loads_bounded_json(raw.decode('utf-8-sig')) if raw is not None else {}
                except (ValueError, UnicodeError) as e:
                    raise ValueError(
                        f"Invalid alias registry at {get_safe_file_name(registry_path)}: {e}"
                    ) from e
                if captured != current_registry:
                    raise ValueError('Alias registry changed during review')
                registry_staging.update(path=os.path.abspath(registry_path), before=raw,
                    after=(json.dumps(updated_registry, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
                           if updated_registry != current_registry else None))
            else:
                # Direct callers keep the historical contract of persisting
                # accepted aliases. main() opts into staging so standalone
                # publication can commit companions with the script.
                from project_scope_files import capture_scope_file
                parent = os.path.dirname(os.path.abspath(registry_path))
                _, observed_alias = capture_scope_file(parent,
                    os.path.basename(registry_path), limit=4 * 1024**2,
                    include_bytes=True)
                alias_expected = ({'path': os.path.abspath(registry_path),
                    'sha256': hashlib.sha256(observed_alias).hexdigest()
                    if observed_alias is not None else None})
                if updated_registry != current_registry:
                    alias_bytes = updated_registry
                    alias_payload = _get_standalone_sidecar_bytes(alias_bytes)
                else:
                    alias_payload = observed_alias
                    alias_bytes = None
                if not stage_aliases and updated_registry != current_registry:
                    atomic_json_write(updated_registry, registry_path,
                                      allow_nonatomic_fallback=False)
                alias_identity = ({'path': os.path.abspath(registry_path),
                                   'sha256': hashlib.sha256(alias_payload).hexdigest()}
                                  if alias_payload is not None
                                  else {'path': os.path.abspath(registry_path), 'sha256': None})
    else:
        _, clean_map = get_updated_registry({})

    if not clean_map:
        print(f"{SPEAKER_MERGE_MARKER} no duplicate names found in "
              f"{time.monotonic() - started:.1f}s", flush=True)
        return DedupeResult({}, 0, [], alias_identity, alias_bytes, alias_expected)

    renamed = 0
    changes = []
    for i, e in enumerate(entries):
        if is_bracket_system_row(e):
            continue
        sp = (e.get("speaker") or e.get("type") or "").strip()
        if sp in clean_map:
            key = "speaker" if "speaker" in e else "type"
            changes.append((i, key, clean_map[sp]))
            renamed += 1

    for variant, canonical in clean_map.items():
        print(f"  [MERGE] '{variant}' -> '{canonical}'")

    print(f"{SPEAKER_MERGE_MARKER} {len(clean_map)} label(s) merged, {renamed} "
          f"entries updated in {time.monotonic() - started:.1f}s", flush=True)
    return DedupeResult(clean_map, renamed, changes, alias_identity, alias_bytes, alias_expected)


# What makes a card's voice. A join takes all of it from one card: a mixture would be a voice that nobody chose.
_CARD_STATES = ("character_style", "default_style", "style_timeline", "versions", "narrator_strategy")
_CARD_VOICE_FIELDS = frozenset((
    "type", "voice", "seed", "ref_audio", "ref_text", "description", "adapter_id", "adapter_path",
    "adapter_generation_sha256", "members", "version_timeline", "active_version", "active_candidate",
    "alias_of", "alias", "ready", "voice_status", *_CARD_STATES))


# The first voice of AVAILABLE_VOICES in app-core.js. A browser shows it for a character without a card.
_PAGE_DEFAULT_VOICE = "Aiden"


# What a card keeps of the voice that a preset replaced. The page never writes these for a character without a card.
_REPLACED_VOICE_FIELDS = ("ref_audio", "adapter_id", "adapter_path", "members")


def _has_own_voice(name, card):
    """Whether somebody chose the voice on the card of `name`, or linked it to another one.

    One edit on the Voices page saves the first voice of its list with seed -1 for every character without
    a card, its button for stable seeds gives each of them the seed of its name, and a card can hold only a
    note or a state. Nobody chose those voices. Any other preset was picked. So was the first one if it
    replaced another kind of voice, or came with a cast: only a cast or a suggestion writes `voice_gender`."""
    from tts import get_voice_alias, voice_category
    from utils import character_voice_seed
    if not isinstance(card, dict):
        return False
    if get_voice_alias(card) or voice_category(card) != "custom" or card.get("version_timeline"):
        return True
    if "voice" not in card:
        return False
    return (card["voice"] not in (None, "", _PAGE_DEFAULT_VOICE)
            or str(card.get("seed")) not in ("None", "", "-1", str(character_voice_seed(name)))
            or any(card.get(field) for field in (*_CARD_STATES, *_REPLACED_VOICE_FIELDS)) or "voice_gender" in card
            or bool(card.get("ready")) or card.get("voice_status") in ("assigned", "reviewed", "approved"))


def _is_voice_finished(card):
    """Whether the recording, the adapter, the description or the group of the kind of voice that was picked is there."""
    from tts import voice_category
    if not isinstance(card, dict):
        return False
    needed = {"clone": ("ref_audio", "ref_text"), "lora": ("adapter_path",), "design": ("description",), "ensemble": ("members",)}
    return all(card.get(field) for field in needed.get(voice_category(card), ()))


def _is_voice_missing(card, is_usable):
    """Whether generation refuses every line of this card, because the voice that was picked is not there yet.

    The local model speaks a design voice without a description, and a voice change can bring a finished voice."""
    from tts import active_version_id, get_voice_alias, get_voice_change_lines, get_voice_config_for_version, voice_category
    if not isinstance(card, dict):
        return False
    try:
        used = [get_voice_config_for_version(card, active_version_id(card, line)) for line in get_voice_change_lines({"": card})]
    except (AttributeError, TypeError, ValueError):  # a damaged voice change, which generation reports
        used = [card]
    return not (any(get_voice_alias(voice) or _is_voice_finished(voice) for voice in (card, *used))
                or any(isinstance(voice, dict) and voice_category(voice) == "design" and (is_usable is None or is_usable(voice))
                       for voice in used))


def _is_voice_usable(card, config, busy_folders=None):
    """Whether the TTS mode of the settings speaks this kind of voice, and its files are still there.

    None means the recording or adapter could not be checked and may still be usable.
    `busy_folders` collects the folders whose adapter list another program holds: one wait for each of them."""
    from adapter_publication import get_adapter_publication_recovery_command
    from lora_evidence import GENERATION_FILES
    from tts import _resolve_asset_path, voice_category
    from tts_capabilities import get_tts_backend_capabilities
    from voice_manifest import (ensure_adapter_asset_file_info, get_adapter_asset_family,
                                get_resolved_adapter_path, get_saved_recording_file_info)
    kind, folder, resolved_path = voice_category(card), None, None
    busy = set() if busy_folders is None else busy_folders

    def get_folder(target_path):
        folder = get_adapter_asset_family(target_path) if kind == "clone" else os.path.dirname(target_path)
        return os.path.normcase(os.path.realpath(folder)) if folder is not None else None

    def has_lora_files(adapter):
        for name in GENERATION_FILES:
            info = os.stat(os.path.join(adapter, name))
            if not stat.S_ISREG(info.st_mode) or not info.st_size:
                return False
        return True

    def get_usability_while_busy(target_path):
        try:
            if kind == "lora":
                try:
                    os.lstat(target_path)
                except FileNotFoundError:  # The adapter may have a new name.
                    return None
                return has_lora_files(target_path)
            info = get_saved_recording_file_info(target_path)
        except TimeoutError:
            return None
        except (OSError, ValueError):
            return False
        return None if info is None else info.st_size > 0

    try:
        if kind not in get_tts_backend_capabilities(get_tts_model_settings(config)["mode"])["voice_categories"]:
            return False
        path = {"clone": card.get("ref_audio"), "lora": card.get("adapter_path")}.get(kind)
        if not path:
            return True
        path = path if os.path.isabs(path) else _resolve_asset_path(path)
        if kind == "lora":
            path = os.path.abspath(path)
        resolved_path = path
        if kind == "lora" and os.path.basename(resolved_path).startswith("builtin_"):  # downloaded when a line needs it
            return True
        # On Python 3.10 even manifest discovery can time out. Never repeat it in the timeout handler.
        folder = get_folder(resolved_path)
        if folder in busy:
            return get_usability_while_busy(resolved_path)
        if kind == "clone":
            info, _ = ensure_adapter_asset_file_info(resolved_path, recording=True, for_join=True)
            return info.st_size > 0
        try:
            return has_lora_files(get_resolved_adapter_path(resolved_path))
        except ValueError:
            # Recovery after a crash moves whole folders. Until it has run, judge the files under the saved name (#4235).
            if get_adapter_publication_recovery_command(os.path.dirname(resolved_path)):
                return get_usability_while_busy(resolved_path)
            return has_lora_files(get_resolved_adapter_path(resolved_path))  # it finished just now, or the list is damaged
    except TimeoutError as error:
        if error.errno == errno.ETIMEDOUT or folder is None or resolved_path is None:
            return None
        # A lock timeout still allows a metadata check on the saved path.
        busy.add(folder)
        return get_usability_while_busy(resolved_path)
    except (AttributeError, OSError, TypeError, ValueError):  # damaged settings must not stop the review
        return False


# What `is_usable` reads of a card. Two cards that are equal here have one answer.
_USABILITY_FIELDS = ("type", "ref_audio", "ref_text", "adapter_path", "description")


def _get_spoken_lines(reviewed_entries):
    """-> {speaker: the numbers of this speaker's lines}. A saved book can still use an older layout."""
    from project import get_saved_chunk_layouts, group_into_chunks
    spoken = {}
    for layout in get_saved_chunk_layouts(reviewed_entries):
        for index, row in enumerate(group_into_chunks(reviewed_entries, **layout)):
            spoken.setdefault(row["speaker"], set()).add(index)
    return spoken


def _get_used_changes(changes, lines):
    """-> the ones of these sorted `changes` that one of these `lines` uses."""
    return {changes[bisect_right(changes, line) - 1] for line in lines}


def _get_spoken_changes(cfg, get_spoken_lines):
    """-> {speaker: the voice changes that a line of this speaker uses}."""
    from timeline_anchors import resolve_timeline_anchors
    from tts import get_voice_change_lines
    changes = get_voice_change_lines(resolve_timeline_anchors(cfg))
    return {speaker: _get_used_changes(changes, lines) for speaker, lines in get_spoken_lines().items()}


def _get_take_change_lines(*casts):
    """-> line 0 and each line where a card of these resolved casts changes to another saved version or delivery clip."""
    from timeline_anchors import get_style_timeline_index
    lines = {0}
    for card in (card for cards in casts for card in cards.values() if isinstance(card, dict)):
        timeline = card.get("version_timeline")
        for point in timeline if isinstance(timeline, (list, tuple)) else ():
            try:
                lines.add(get_style_timeline_index(point))
            except (AttributeError, ValueError):
                continue  # Generation reports a damaged point to its own speaker.
    return sorted(lines)


def _build_retry_component_finder(cfg, mapping, remaining_speakers):
    """Build iterative union-find components over cards, joins, links, and shared speaker identities (#4723)."""
    from speaker_identity import get_joined_names, get_person_key, get_speaker_identity_key
    from tts import get_ensemble_member_names, get_voice_alias, get_voice_config_for_version, voice_category

    parent = {}

    def find(node):
        if node not in parent:
            return None
        root = node
        while parent[root] != root:
            root = parent[root]
        cur = node
        while cur != root:
            nxt = parent[cur]
            parent[cur] = root
            cur = nxt
        return root

    def union(a, b):
        if a not in parent:
            parent[a] = a
        if b not in parent:
            parent[b] = b
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    known = set(cfg) if isinstance(cfg, dict) else set()
    if mapping:
        try:
            joins = get_joined_names(mapping)
        except ValueError:
            joins = mapping
        known.update(joins)
        known.update(joins.values())
    else:
        joins = {}
    for sp in remaining_speakers or ():
        known.add(sp)
    for name in known:
        parent.setdefault(name, name)

    if isinstance(cfg, dict):
        for name, card in cfg.items():
            if not isinstance(card, dict):
                continue
            versions = card.get("versions")
            for version in (None, *(versions if isinstance(versions, dict) else ())):
                try:
                    state = get_voice_config_for_version(card, version)
                except (AttributeError, TypeError, ValueError):
                    continue
                alias = get_voice_alias(state)
                if alias and alias in known:
                    union(name, alias)
                elif isinstance(state, dict) and voice_category(state) == "ensemble":
                    for member in get_ensemble_member_names(state):
                        if member in known:
                            union(name, member)
    for src, dst in joins.items():
        union(src, dst)
    by_person = {}
    by_identity = {}
    for name in list(parent):
        person = get_person_key(name)
        if person:
            first = by_person.setdefault(person, name)
            if first != name:
                union(first, name)
        identity = get_speaker_identity_key(name)
        if identity:
            first = by_identity.setdefault(identity, name)
            if first != name:
                union(first, name)
    return find


def _remapped_voice_config(cfg, mapping, *, keep_sources=(), is_usable=None, **options):
    """Return (remapped_config, moved) without touching `cfg`. `_get_voice_remap_plan` has the rules and the options.

    A join can take the voice of another speaker, who borrows from the joined card or joins another name (#4647).
    The card that this speaker needs then stays, one card at a time, as long as no other line
    loses its voice or a chosen voice for it."""
    usable_check = None
    if is_usable:
        checked = {}

        def is_usable_once(card):  # each plan asks about the same recordings and adapters
            key = repr([card.get(field) for field in _USABILITY_FIELDS] if isinstance(card, dict) else card)
            if key not in checked:
                checked[key] = is_usable(card)
            return checked[key]

        usable_check = is_usable_once

    get_spoken_lines = cache(partial(_get_spoken_lines, options.get("reviewed_entries", ())))
    shared_cache = {}
    get_plan = partial(_get_voice_remap_plan, cfg, mapping, is_usable=usable_check,
                       get_spoken_lines=get_spoken_lines,
                       get_spoken_changes=cache(partial(_get_spoken_changes, cfg, get_spoken_lines)),
                       _shared=shared_cache, **options)
    kept = set(keep_sources or ())
    result, moved, silent, needed = get_plan(keep_sources=kept)
    find_component = _build_retry_component_finder(cfg, mapping, options.get("remaining_speakers", ())) if needed else None
    failed_by_component = {}
    while needed:
        chosen = None
        for name in needed:
            comp = find_component(name) if find_component is not None else None
            if comp is not None and name in failed_by_component.get(comp, ()):
                continue
            try:
                plan = get_plan(keep_sources={*kept, name}, accepted=(result, silent))
            except (AttributeError, TypeError, ValueError):  # a damaged card must not stop a join that has a plan
                if comp is not None:
                    failed_by_component.setdefault(comp, set()).add(name)
                continue
            if plan[2] < silent:
                chosen = name
                break
            if comp is not None:
                failed_by_component.setdefault(comp, set()).add(name)
        if chosen is None:
            break
        kept.add(chosen)
        comp = find_component(chosen) if find_component is not None else None
        if comp is None:
            failed_by_component.clear()
        else:
            failed_by_component.pop(comp, None)
        result, moved, silent, needed = plan
    return result, moved


def _get_voice_remap_plan(cfg, mapping, *, get_spoken_lines, get_spoken_changes, keep_sources=(), remaining_speakers=(),
                          original_speakers=None, is_usable=None, reviewed_entries=(), accepted=None, _shared=None):
    """Return (remapped_config, moved, silent, needed).

    `silent` has each speaker and voice change without a voice, where the speaker or a name joined into them had one.
    `needed` has the joined names whose cards may give one of these lines its voice, if they stay.
    With `accepted`, the config and the `silent` of an earlier plan, `silent` also has the harm that this plan adds.

    Joining Al into Alice keeps Alice's saved spelling, if she has one. Who speaks with it:
    1. the joined card that Alice was linked to;
    2. Alice herself, if somebody chose a voice for her and a line can use it;
    3. the first usable joined voice, then an unresolved one, then one whose links loop on some lines (#4438);
    4. nobody was chosen: Alice's card, filled up from the joined cards.
    That voice is taken whole. Notes that only a joined card has are added, and so are the voices that
    were saved to choose from and the lines that use a whisper or shout recording. Links and groups that
    named Al follow Alice unless a saved voice still needs Al's card. A missing link stays visible for repair.

    `remaining_speakers` names everyone in the edited script. A card may still serve another spelling.
    `original_speakers` distinguishes a newly introduced spelling from one already in the script.
    `reviewed_entries` locates the lines that still use a partly working voice after the join.
    `is_usable` tells about a card what the cards cannot tell: whether the files and the TTS mode allow it.
    A recording that might resolve later can fill an empty slot if no usable voice can be confirmed.
    `keep_sources` names joined speakers whose card stays in the file.
    A cycle in `mapping` fails loud. Rule 17: the caller owns `cfg`, and the result shares nothing with it.
    """
    from delivery_clips import get_spoken_version_id, is_delivery_version_id
    from replaced_voice_lines import get_person_words, get_voice_card_entry
    from speaker_identity import get_joined_names, get_person_key, get_speaker_identity_key
    from timeline_anchors import TIMELINE_KEYS, get_style_timeline_index, resolve_timeline_anchors
    from tts import (VERSION_OVERLAY_EXCLUDED, active_version_id, get_chunk_render_voice_selection,
                     get_effective_saved_alias, get_ensemble_member_names, get_materialized_voice_entry,
                     get_resolved_speaker, get_shared_voice_name, get_version_fields, get_voice_alias,
                     get_voice_change_lines, get_voice_config_for_version, get_voice_config_key,
                     get_voice_render_identity, is_narrator_name, iter_dispatch_voice_names,
                     resolve_flat_ensemble_members, voice_category)
    from voice_candidates import get_refused_fields
    from voice_collisions import get_saved_spellings, get_split_people, is_split_person

    if is_voice_config_depth_exceeded(cfg):
        raise ValueError("Voice configuration nesting exceeds maximum supported depth")

    shared = {} if _shared is None else _shared

    # Read changes at their actual lines. Keep the original points, including
    # their fallback indices, on every card that we write back.
    if "scheduled" not in shared:
        shared["scheduled"] = resolve_timeline_anchors(cfg)
    scheduled = shared["scheduled"]

    def get_scheduled(voices):
        return scheduled if voices is cfg or voices is scheduled else resolve_timeline_anchors(voices)

    cfg_stored_keys = shared.setdefault("cfg_stored_keys", {})

    def get_stored_key(speaker, voices):
        if voices is scheduled or voices is cfg:
            if speaker in cfg_stored_keys:
                return cfg_stored_keys[speaker]
            try:
                key = get_voice_config_key(speaker, scheduled)
            except AttributeError:
                key = None
            cfg_stored_keys[speaker] = key
            return key
        try:
            return get_voice_config_key(speaker, voices)
        except AttributeError:  # Generation reports a malformed legacy style on its own line.
            return None

    # Record the old bindings before moving any cards. Saved links and
    # ensemble members name exact keys, just as they do in the renderer.
    script_joins = get_joined_names(mapping)
    remaining, unbound = {}, {}
    for speaker in remaining_speakers if script_joins else ():
        key = get_stored_key(speaker, scheduled)
        if key in cfg:
            remaining.setdefault(key, set()).add(speaker)
        elif key == speaker:
            unbound[speaker] = get_person_key(speaker)
    sources, protected, script_sources = {}, set(), {}
    for name, root in script_joins.items():
        try:
            source, _ = get_voice_card_entry(scheduled, name, same_person_only=True)
        except AttributeError:  # Leave the implicated saved cards available for repair.
            continue
        if source is not None:
            script_sources[name] = source
            if source not in sources or name == source:
                sources[source] = root
            if name in (keep_sources or ()):
                protected.add(source)

    by_root = {}
    for source, root in sources.items():
        by_root.setdefault(root, []).append(source)

    def _inspect_voices_graph(voices):
        """Precompute card reference edges, alias edges, and per-card change lines for one resolved map."""
        edges, alias_edges, card_lines, bad_cards, narrator_cards = {}, {}, {}, set(), set()
        for key, card in voices.items():
            if is_narrator_name(key):
                narrator_cards.add(key)
            if not isinstance(card, dict):
                continue
            if card.get("narrator_strategy"):
                narrator_cards.add(key)
            lines_for_card = set()
            for field in (*TIMELINE_KEYS, "delivery_lines"):
                points = card.get(field)
                if not points:
                    continue
                if not isinstance(points, (list, tuple)):
                    bad_cards.add(key)
                    continue
                for point in points:
                    try:
                        lines_for_card.add(get_style_timeline_index(point))
                    except (AttributeError, TypeError, ValueError):
                        bad_cards.add(key)
            if lines_for_card:
                card_lines[key] = lines_for_card
            versions = card.get("versions")
            if versions is not None and not isinstance(versions, dict):
                bad_cards.add(key)
            for version in (None, *(versions if isinstance(versions, dict) else ())):
                try:
                    state = get_voice_config_for_version(card, version)
                except (AttributeError, TypeError, ValueError):
                    bad_cards.add(key)
                    continue
                if not isinstance(state, dict):
                    continue
                if state.get("narrator_strategy"):
                    narrator_cards.add(key)
                alias = get_voice_alias(state)
                if alias:
                    edges.setdefault(key, set()).add(alias)
                    alias_edges.setdefault(key, set()).add(alias)
                elif voice_category(state) == "ensemble":
                    members = get_ensemble_member_names(state)
                    if members:
                        edges.setdefault(key, set()).update(members)
        return edges, alias_edges, card_lines, bad_cards, narrator_cards

    voices_graph_cache = {}
    if "scheduled_graph" not in shared:
        shared["scheduled_graph"] = _inspect_voices_graph(scheduled)
    voices_graph_cache[id(scheduled)] = (scheduled, shared["scheduled_graph"])

    def get_voices_graph(voices):
        cached = voices_graph_cache.get(id(voices))
        if cached is not None and cached[0] is voices:
            return cached[1]
        info = _inspect_voices_graph(voices)
        voices_graph_cache[id(voices)] = (voices, info)
        return info

    def get_subgraph_info(voices, names):
        """-> (reached_keys, local_lines_or_None, is_pure_subgraph).

        `is_pure_subgraph` is False when a narrator/narrator_strategy or malformed timeline is reached,
        so callers fall back to global change lines with zero semantic drift.
        """
        edges, _, card_lines, bad_cards, narrator_cards = get_voices_graph(voices)
        pending = []
        for n in names:
            if n is not None:
                pending.append(n)
                stored = get_stored_key(n, voices)
                if stored is not None and stored != n:
                    pending.append(stored)
        reached = set()
        lines = {0}
        pure = True
        while pending:
            key = pending.pop()
            if key in reached:
                continue
            reached.add(key)
            if key in narrator_cards or key in bad_cards or is_narrator_name(key):
                pure = False
            if key in card_lines:
                lines.update(card_lines[key])
            if key not in voices:
                stored = get_stored_key(key, voices)
                if stored is not None and stored not in reached:
                    pending.append(stored)
            pending.extend(edges.get(key, ()))
        return reached, (sorted(lines) if pure else None), pure

    def can_reach_alias_cycle(start, target=None):
        """Whether `start` can reach `target` or any cycle in `scheduled`'s static alias graph."""
        cache_cycles = shared.setdefault("cfg_alias_cycle", {})
        cache_key = (start, target)
        if cache_key in cache_cycles:
            return cache_cycles[cache_key]
        _, alias_edges, _, bad_cards, _ = shared["scheduled_graph"]
        if start in bad_cards or (target is not None and start == target):
            cache_cycles[cache_key] = True
            return True
        state = {}  # 1: visiting, 2: done-no-cycle
        stack = [(start, iter(alias_edges.get(start, ())))]
        state[start] = 1
        while stack:
            node, it = stack[-1]
            try:
                nxt = next(it)
            except StopIteration:
                state[node] = 2
                stack.pop()
                continue
            if nxt not in scheduled:
                stored = get_stored_key(nxt, scheduled)
                if stored is not None:
                    nxt = stored
            if nxt in bad_cards or (target is not None and nxt == target) or state.get(nxt) == 1:
                cache_cycles[cache_key] = True
                return True
            if nxt not in state:
                state[nxt] = 1
                stack.append((nxt, iter(alias_edges.get(nxt, ()))))
        cache_cycles[cache_key] = False
        return False

    def get_line_voices(voices, name, line):
        speaker, cards, _ = get_chunk_render_voice_selection(voices, name, {}, line)
        voice = cards.get(speaker)
        if not voice or not isinstance(voice, dict):
            return ()
        members = resolve_flat_ensemble_members(cards, voice) if voice_category(voice) == "ensemble" else ()
        line_voices = (voice, *(cards[member] for member in members))
        return line_voices if all(isinstance(item, dict) for item in line_voices) else ()

    cfg_has_voice_cache = shared.setdefault("cfg_has_voice", {})
    cfg_line_usable_cache = shared.setdefault("cfg_line_usable", {})

    def has_voice(voices, name, line):
        if voices is scheduled:
            key = (name, line)
            if key in cfg_has_voice_cache:
                return cfg_has_voice_cache[key]
            try:
                val = bool(get_line_voices(voices, name, line))
            except (AttributeError, TypeError, ValueError):
                val = False
            cfg_has_voice_cache[key] = val
            return val
        try:
            return bool(get_line_voices(voices, name, line))
        except (AttributeError, TypeError, ValueError):  # damaged card, loop or missing member
            return False

    def get_lost_voices(before, after, names, moved=None):
        """Speakers losing a working interval, including after selecting a saved version."""
        before, after = get_scheduled(before), get_scheduled(after)
        global_lines = None

        def get_all_lines():
            nonlocal global_lines
            if global_lines is None:
                global_lines = sorted(set(get_voice_change_lines(before)).union(get_voice_change_lines(after)))
            return global_lines

        def loses_interval(old, new, name, target, check_lines):
            return any(not has_voice(new, target, line) and has_voice(old, name, line) for line in check_lines)

        lost = set()
        for name in names:
            target = moved.get(name, name) if moved else name
            reached_before, lines_before, pure_before = get_subgraph_info(before, (name,))
            reached_after, lines_after, pure_after = get_subgraph_info(after, (target,))
            if (name == target and pure_before and pure_after
                    and get_stored_key(name, before) == get_stored_key(target, after)
                    and all(before.get(k) == after.get(k) for k in reached_before)):
                continue
            check_lines = (sorted(set(lines_before) | set(lines_after))
                           if pure_before and pure_after else get_all_lines())
            # Compare surviving speakers and the donor whose voice moved.
            # Other removed spellings yield to the destination's own voice.
            if ((name == target or adopted[joined[name]] is cfg[name])
                    and loses_interval(before, after, name, target, check_lines)):
                lost.add(name)
                continue
            versions = before[name].get("versions") if isinstance(before.get(name), dict) else None
            if not isinstance(versions, dict):
                continue
            for version, state in versions.items():
                if not isinstance(state, dict) or is_delivery_version_id(version):  # a clip is another take, no saved voice
                    continue
                old = {**before, name: get_voice_config_for_version(before[name], version)}
                card = after.get(target)
                saved = card.get("versions") if isinstance(card, dict) else None
                selected = (get_voice_config_for_version(card, version)
                            if isinstance(saved, dict) and isinstance(saved.get(version), dict) else None)
                if loses_interval(old, {**after, target: selected}, name, target, check_lines):
                    lost.add(name)
                    break
        return lost

    cfg_usability_cache = shared.setdefault("cfg_voice_usability", {})
    cfg_can_speak_any_cache = shared.setdefault("cfg_can_speak_any", {})
    change_lines_cache = {}

    def get_cached_change_lines(voices):
        if voices is scheduled:
            if "cfg_change_lines" not in shared:
                shared["cfg_change_lines"] = get_voice_change_lines(scheduled)
            return shared["cfg_change_lines"]
        cached = change_lines_cache.get(id(voices))
        if cached is not None and cached[0] is voices:
            return cached[1]
        result_lines = get_voice_change_lines(voices)
        change_lines_cache[id(voices)] = (voices, result_lines)
        return result_lines

    def get_voice_usability(name, voices=cfg, *, previous=None):
        """Whether generation can use the voice of `name` on every line. One that it refuses must not replace a voice that works.

        Returns True when verified usable, False when refused, or None when an adapter lock prevented checking.
        The renderer itself says which cards it reads, so links, groups and voice changes count at every depth."""
        if voices is cfg and previous is None and name in cfg_usability_cache:
            return cfg_usability_cache[name]
        is_base_cfg = voices is cfg and previous is None
        voices = get_scheduled(voices)
        card = voices[name]
        if not isinstance(card, dict) or get_refused_fields(card) or not isinstance(card.get("character_style") or "", str):
            if is_base_cfg:
                cfg_usability_cache[name] = False
            return False
        used = {}
        try:
            all_lines = get_cached_change_lines(voices)
            _, local_lines, pure = get_subgraph_info(voices, (name,))
            if previous is not None:
                _, prev_lines, prev_pure = get_subgraph_info(previous, (name,))
                check_lines = sorted(set(local_lines) | set(prev_lines)) if pure and prev_pure else all_lines
            else:
                check_lines = local_lines if pure else all_lines
            for line in check_lines:
                if previous is not None and not has_voice(previous, name, line):
                    continue  # A redirect need not fix an unrelated broken preset.
                line_voices = get_line_voices(voices, name, line)
                if not line_voices:
                    if is_base_cfg:
                        cfg_usability_cache[name] = False
                    return False
                for voice in line_voices:
                    used[repr([voice.get(field) for field in _USABILITY_FIELDS])] = voice
        except (AttributeError, TypeError, ValueError):  # a damaged card, links that form a loop, or a member without a voice
            if is_base_cfg:
                cfg_usability_cache[name] = False
            return False
        unresolved = False
        for voice in used.values():
            if not _is_voice_finished(voice):
                if is_base_cfg:
                    cfg_usability_cache[name] = False
                return False
            if is_usable is None:
                continue
            usable = is_usable(voice)
            if usable is None:
                unresolved = True
            elif not usable:
                if is_base_cfg:
                    cfg_usability_cache[name] = False
                return False
        verdict = None if unresolved else True
        if is_base_cfg:
            cfg_usability_cache[name] = verdict
        return verdict

    def can_speak(name, voices=cfg):
        return get_voice_usability(name, voices) is not False

    def is_line_usable(voices, name, line):
        """Whether generation can use the voice of `name` on this single line."""
        if voices is scheduled:
            key = (name, line)
            if key in cfg_line_usable_cache:
                return cfg_line_usable_cache[key]
        try:
            line_voices = get_line_voices(voices, name, line)
        except (AttributeError, TypeError, ValueError):
            if voices is scheduled:
                cfg_line_usable_cache[(name, line)] = False
            return False
        if not line_voices:
            if voices is scheduled:
                cfg_line_usable_cache[(name, line)] = False
            return False
        for voice in line_voices:
            if not _is_voice_finished(voice):
                if voices is scheduled:
                    cfg_line_usable_cache[(name, line)] = False
                return False
            if is_usable is not None and is_usable(voice) is False:
                if voices is scheduled:
                    cfg_line_usable_cache[(name, line)] = False
                return False
        if voices is scheduled:
            cfg_line_usable_cache[(name, line)] = True
        return True

    def can_speak_any_line(name, voices=cfg):
        """Whether `name` has a valid card that can speak on at least one change line."""
        if voices is cfg and name in cfg_can_speak_any_cache:
            return cfg_can_speak_any_cache[name]
        is_base_cfg = voices is cfg
        voices = get_scheduled(voices)
        card = voices.get(name)
        if not isinstance(card, dict) or get_refused_fields(card) or not isinstance(card.get("character_style") or "", str):
            if is_base_cfg:
                cfg_can_speak_any_cache[name] = False
            return False
        try:
            all_lines = get_cached_change_lines(voices)
        except (AttributeError, TypeError, ValueError):
            if is_base_cfg:
                cfg_can_speak_any_cache[name] = False
            return False
        _, local_lines, pure = get_subgraph_info(voices, (name,))
        verdict = any(is_line_usable(voices, name, line) for line in (local_lines if pure else all_lines))
        if is_base_cfg:
            cfg_can_speak_any_cache[name] = verdict
        return verdict

    def is_circular(voices, name, line, seen=()):
        """Whether the links of `name` on this line lead back to a name on the way, or to one in `seen`."""
        seen = set(seen)
        while name:
            if name in seen:
                return True
            seen.add(name)
            try:
                name = get_effective_saved_alias(voices, name, line)
            except (AttributeError, TypeError, ValueError):
                return False  # A damaged change is not evidence of a loop.
        return False

    def get_voice_without_loops(name, root):
        """The voice of `name` for `root`, if only a loop of links stops it on some lines. None: something else is wrong.

        `root` speaks as `name` did. On a line in a loop, `root` keeps the voice from before that line.
        If the first line is in a loop, the first voice of `name` starts there."""
        own = cfg.get(name)
        if not isinstance(own, dict) or not can_reach_alias_cycle(name, root):
            return None
        # A delivery clip is another take for one line. The join moves it separately.
        plain = {key: {**card, "delivery_lines": None} if isinstance(card, dict) else card for key, card in cfg.items()}
        voices, points = get_scheduled(plain), {}
        for key, card in voices.items():
            for field in TIMELINE_KEYS if isinstance(card, dict) else ():
                for point in card[field] if isinstance(card.get(field), (list, tuple)) else ():
                    try:
                        points[key, field, get_style_timeline_index(point)] = point
                    except (AttributeError, ValueError):
                        pass  # Generation reports a damaged point to its own speaker.
        lines = sorted({0, *(line for _, _, line in points)})

        def get_card_effect(card, line):
            """What a card on the way to the voice does on this line: it links to another card, or it speaks."""
            entry = get_materialized_voice_entry({name: card}, name, line)
            return get_voice_alias(entry) or get_voice_render_identity(entry)

        def get_line_uid(line):
            """The saved identity of this line, from a change that is heard here. A change on another card does not count."""
            for key, member in iter_dispatch_voice_names(voices, name, line):
                for field in () if member else ("version_timeline", "style_timeline"):
                    point = points.get((key, field, line))
                    if point is None or not point.get("from_uid"):
                        continue
                    card = voices[key]
                    others = [other for other in card[field] if other != point]
                    if get_card_effect(card, line) != get_card_effect({**card, field: others}, line):
                        return point["from_uid"]
            return None

        heard, spoken, proposals = [], [], []
        loops = get_linked_card(own, root)[1]
        for line in lines:
            if has_voice(voices, name, line):
                owner, cards, _ = get_chunk_render_voice_selection(voices, name, {}, line)
                if not isinstance(cards[owner], dict):
                    return None
                if not heard or get_voice_render_identity(cards[owner]) != spoken[-1]:
                    heard.append((line, owner, cards[owner]))
            elif is_circular(voices, name, line):
                loops = True
            else:
                return None
            spoken.append(get_voice_render_identity(heard[-1][2]) if heard else None)
        if not heard or not loops:
            return None
        spoken = [voice or get_voice_render_identity(heard[0][2]) for voice in spoken]
        if isinstance(own.get("versions"), dict):  # Her card can stay as it is, without the link that closes the loop.
            proposals.append({**own, "versions": get_joined_versions(own, get_scheduled({**plain, root: own}), root, lines)})
        # Otherwise each voice on the way to her voice becomes a saved change of `root`.
        flat = {key: value for key, value in heard[0][2].items()
                if key not in (*TIMELINE_KEYS, "versions", "active_version", "active_candidate")}
        versions, timeline = {}, []
        for line, owner, voice in heard[1:]:
            saved = active_version_id(voices[owner], line)
            version = saved or f"voice_{line}"
            while version in versions:
                version = f"{version}_{line}"
            # The change has every field that can be heard, so nothing of the first voice is left.
            versions[version] = {**(get_version_fields(voices[owner], saved) or {}), **get_voice_render_identity(voice, canonical=False)}
            uid = get_line_uid(line)
            timeline.append({**({"from_uid": uid} if uid else {}), "from_index": line, "version_id": version})
        if versions:
            flat.update(versions=versions, version_timeline=timeline)
        for card in (*proposals, flat):
            trial = get_scheduled({**plain, root: {**card, "delivery_lines": None}})
            # A card without its link can fall back to a voice that nobody heard, such as the default one.
            if can_speak(root, trial) and spoken == [
                    get_voice_render_identity(get_line_voices(trial, root, line)[0]) for line in lines]:
                return card
        return None

    def is_broken(voices, name, *, require_all, speaker=None):
        """Check each change the speaker uses. A new spelling must work at every change.

        Without the script, leave a partly working voice with its owner. Generation reports missing recordings."""
        try:
            voices = get_scheduled(voices)
            lines = get_voice_change_lines(voices)
            if speaker and reviewed_entries and not require_all and len(lines) > 1:
                failed = {line for line in lines if not has_voice(voices, name, line)}
                if not failed or len(failed) == len(lines):
                    return bool(failed)
                return not failed.isdisjoint(get_spoken_changes().get(speaker, ()))
            check = all if require_all else any
            return not check(has_voice(voices, name, line) for line in lines)
        except AttributeError:  # Generation reports a malformed legacy style on its own line.
            return False

    def get_reachable(starts, edges):
        pending, seen = list(starts), set()
        while pending:
            name = pending.pop()
            if name not in seen:
                seen.add(name)
                pending.extend(edges.get(name, ()))
        return seen

    def get_saved_references(card):
        versions = card.get("versions")
        for version in (None, *(versions if isinstance(versions, dict) else ())):
            state = get_voice_config_for_version(card, version)
            alias = get_voice_alias(state)
            members = get_ensemble_member_names(state) if not alias and voice_category(state) == "ensemble" else None
            yield version, alias, members

    # A borrower can be renamed in the same review. Follow saved links
    # before a new spelling can overwrite the card an outside speaker uses.
    borrowers, base_borrowers = {}, {}
    cfg_edges, cfg_groups, cfg_group_owners = {}, set(), []
    if by_root:
        for name, card in cfg.items():
            if isinstance(card, dict):
                for version, alias, members in get_saved_references(card):
                    if alias:
                        cfg_edges.setdefault(name, set()).add(alias)
                    elif members is not None:
                        cfg_groups.add(name)
                        cfg_group_owners.append((name, version, members))
                        cfg_edges.setdefault(name, set()).update(members)
                    for ref in (alias,) if alias else members or ():
                        borrowers.setdefault(ref, set()).add(name)
                        if version is None:
                            base_borrowers.setdefault(ref, set()).add(name)
    cfg_leads_to_group = get_reachable(cfg_groups, borrowers)

    def card_leads_to_group(card):
        if not isinstance(card, dict):
            return False
        for _, alias, members in get_saved_references(card):
            if members is not None:
                return True
            if alias and alias in cfg_leads_to_group:
                return True
        return False

    def is_borrowed(target, names):
        owners = get_reachable(borrowers.get(target, ()), borrowers)
        return any(owner not in names and (owner in remaining or owner in sources) for owner in owners)

    def is_unfinished(name):
        """A plain link to an empty or missing-file card is also unfinished. Keep selectable versions intact."""
        try:
            for key, member in iter_dispatch_voice_names(scheduled, name, 0):
                card = cfg.get(key)
                if (member or not card or not isinstance(card, dict)
                        or any(card.get(field) for field in ("versions", *TIMELINE_KEYS))):
                    return False
                if not get_voice_alias(card):
                    return (_is_voice_missing(card, is_usable)
                            or (key != name and is_usable is not None and is_usable(card) is False))
        except (AttributeError, TypeError, ValueError):
            return False  # A damaged change is not an empty card.
        return False

    def follows_join(name, targets):
        """Every scheduled voice reaches one of the joined names by a link, not as a group member."""
        try:
            return all(any(key != name and not member and script_joins.get(key) in targets
                           for key, member in iter_dispatch_voice_names(scheduled, name, line))
                       for line in get_voice_change_lines(scheduled))
        except (TypeError, ValueError):  # A damaged change cannot confirm a join.
            return False

    joined, shared_targets, cards_of_roots, unfinished_fallbacks = {}, {}, {}, {}
    destinations = Counter(get_person_words(name) for name in by_root)
    new_cards = {}
    for root, names in by_root.items():
        try:
            target, _ = get_voice_card_entry(scheduled, root, same_person_only=True)
            preset = None
            # When two joins introduce different spellings of one person,
            # let them agree on a card before filling an unfinished voice.
            if (target not in (None, root) and destinations[get_person_words(root)] == 1
                    and is_unfinished(target) and not is_borrowed(target, names)):
                donors = [name for name in names if name in script_joins and name not in protected
                          and isinstance(cfg[name], dict) and not get_voice_alias(cfg[name])]
                preset = (next((name for name in donors if can_speak(name)), None)
                          or next((name for name in donors if can_speak_any_line(name)), None))
            new_spelling = original_speakers is not None and root not in original_speakers and root not in cfg
            unused = new_spelling and not (remaining.get(target, set()) - {root})
            # Only an exact source can displace a partly working voice on
            # the lines of an existing speaker. A new spelling must work throughout.
            exact = set(names) & script_joins.keys()
            if (preset is None and target not in (None, root) and cfg[target]
                    and is_broken(cfg, target, require_all=new_spelling, speaker=root if exact else None)):
                target = None
            # A new spelling need not inherit an unused card if the surviving
            # and incoming speakers agree. Never overrule an exact choice.
            if ((target is None or unused) and is_split_person(scheduled, root)
                    and set(names).isdisjoint(get_saved_spellings(cfg, root))):
                active = {key for key in get_saved_spellings(cfg, root) if key in remaining.get(key, ())}
                incoming = {name for name in names if _has_own_voice(name, cfg[name])} if new_spelling else set()
                choices = active | (incoming or set(names))
                # Exact links into this join follow its chosen voice. The
                # completed plan checks whether those links can actually move.
                joining_targets = active | {root}
                # When all of them are links, they may already share a voice.
                comparable = {name for name in choices if not follows_join(name, joining_targets)} or choices
                exact_choices = comparable & (active | exact)
                if (active and get_shared_voice_name(scheduled, root, comparable) is not None
                        and all(can_speak(name) for name in choices)):
                    target = None
                elif (target is None and active and exact
                      and get_shared_voice_name(scheduled, root, exact_choices) is not None
                      and all(can_speak(name) for name in exact)):
                    # A fallback source must not veto an exact join whose
                    # voice already agrees with the surviving spelling.
                    names = [name for name in names if name in exact]
                # Two saved cards that no line uses must not cost the joined
                # speaker a voice that works. Without the script, keep both.
                elif target is None and (active or original_speakers is None):
                    if new_spelling and active and exact and not any(can_speak(name) for name in names):
                        active_key = get_shared_voice_name(scheduled, root, active)
                        if active_key is not None and can_speak(active_key):
                            cards_of_roots[root] = active_key
                    continue
        except AttributeError:
            continue
        names = [name for name in names if name != target]
        if not names:
            cards_of_roots[root] = target
            continue
        # Two joins can introduce Carol and CAROL together. With no card
        # for either, choose once, just as for two joins into Carol.
        if target is None and (person := get_person_key(root)):
            target = new_cards.setdefault(person, root)
        elif preset is not None and target is not None:
            unfinished_fallbacks[target] = preset
        elif target is not None and (remaining.get(target, set()) - {root}
                                     or (target != root and is_borrowed(target, names))):
            # A fallback destination can lend its old voice through an exact
            # link, even when no other line has that speaker's spelling.
            shared_targets[root] = target
            target = root
        cards_of_roots[root] = target or root
        joined.update(dict.fromkeys(names, target or root))
    # An unresolved spelling still in the script needs the same new
    # voice, even if removing a card makes a different fallback possible.
    for key, speakers in remaining.items():
        # A broken fallback may still have a saved version the user can select.
        if not isinstance(cfg[key], dict) or cfg[key].get("versions"):
            continue
        for speaker in speakers - {key}:
            person = get_person_key(speaker)
            if person in new_cards and is_broken(cfg, key, require_all=False):
                unbound[speaker] = person
    for speaker, person in unbound.items():
        if person in new_cards:
            cards_of_roots.setdefault(speaker, new_cards[person])
    kept = {*remaining, *protected, *joined.values()}
    moves = {name: root for name, root in joined.items() if name not in kept}

    def breaks_working_group(target, candidate_card):
        """Whether giving `target` `candidate_card` breaks a surviving group that currently works.

        A group with an unfinished member can't play yet, so nothing of it can break (#4599)."""
        if not cfg_group_owners or not card_leads_to_group(candidate_card):
            return False
        trial = get_scheduled({**cfg, target: candidate_card})
        try:
            lines = sorted(set(get_voice_change_lines(scheduled)) | set(get_voice_change_lines(trial)))
        except (AttributeError, TypeError, ValueError):
            return False
        for owner, version, members in cfg_group_owners:
            if owner == target or target not in get_reachable(members, cfg_edges):
                continue
            if owner in moves and moves[owner] == target:
                if not any(b not in {owner, target} and b not in moves
                           for b in get_reachable((owner,), borrowers)):
                    continue
            if version is None:
                if any(is_line_usable(scheduled, owner, line) and not is_line_usable(trial, owner, line)
                       for line in lines):
                    return True
            else:
                before_sel = {**scheduled, owner: get_voice_config_for_version(scheduled[owner], version)}
                after_sel = {**trial, owner: get_voice_config_for_version(trial[owner], version)}
                if any(is_line_usable(before_sel, owner, line) and not is_line_usable(after_sel, owner, line)
                       for line in lines):
                    return True
        return False

    def get_linked_card(card, root, *, version=False):
        """Return the last linked card joined into `root` and whether the links form a loop."""
        found, seen, keep_link = None, set(), False
        while (name := get_voice_alias(card)) is not None:
            if card.get("versions") or any(card.get(key) for key in TIMELINE_KEYS):
                # Keep the owner's changes, but still follow the live link to detect a loop.
                keep_link = True
            if name in seen:
                return None, True
            seen.add(name)
            card = cfg.get(name)
            if version and isinstance(card, dict):
                if card.get("version_timeline"):
                    return None, False  # A version overlay cannot carry another card's timeline.
                # Unscheduled presets do not change a live link. Follow it
                # up to the old owner, whose next link can still change later.
                if get_voice_alias(card):
                    if name == root and root in replaced:
                        return card, False
                elif card.get("versions") or card.get("style_timeline"):
                    return None, False
            if moves.get(name) == root or version and name == root and root in replaced:
                found = card
        return (found if not keep_link and isinstance(found, dict) and found else None), False

    def get_joined_card(root):
        """The proposed card, whether it replaces the old voice, and whose voice it takes."""
        own_key = shared_targets.get(root, root)
        own, names = cfg.get(own_key), [name for name in joined if joined[name] == root]

        @cache
        def get_dependents(versions):
            links = borrowers if versions else base_borrowers
            direct = (owner for key in (root, *names) for owner in links.get(key, ()))
            return get_reachable(direct, links)

        def speaks_through(name, *, versions=True):
            """Does this voice depend on a joined name, directly or through another card?"""
            return name in get_dependents(versions)

        def speaks_all_lines(name):
            """Can this voice speak every line that would use it after the join? Without the script, one line is enough."""
            if can_speak(name) or not reviewed_entries:
                return can_speak_any_line(name)
            linked_names = get_dependents(True)
            users = {root, *linked_names, *(joined[key] for key in linked_names & joined.keys())}
            people = {get_person_key(user) for user in users} - {None}
            changes = {line for speaker, lines in get_spoken_changes().items()
                       if speaker in users or get_person_key(speaker) in people for line in lines}
            return bool(changes) and all(is_line_usable(scheduled, name, line) for line in changes)

        cards = [cfg[name] for name in names if isinstance(cfg[name], dict)]
        if not isinstance(own, dict) or not own:
            own = None
        linked, cyclic = get_linked_card(own, root)
        # A scheduled version can clear a circular link before the first line that uses it.
        if cyclic:
            cyclic = is_broken(cfg, own_key, require_all=not reviewed_entries, speaker=root)
        voice, donor = linked, None
        chosen = linked is not None or _has_own_voice(own_key, own)
        if cyclic or not chosen or linked is None and _is_voice_missing(own, is_usable):
            # A protected speaker can only fill an empty place. An ordinary
            # shared source can supply a voice without moving its card.
            unresolved_voice, looping = None, []
            # Prefer a voice independent of the join. A saved change can still
            # borrow the previous voice when there is no independent donor.
            for name in sorted(names, key=speaks_through):
                if (not (name in moves or own is None or name in remaining and name not in protected)
                        or not _has_own_voice(name, cfg[name])):
                    continue
                if breaks_working_group(root, cfg[name]):
                    continue
                usable = get_voice_usability(name)
                if usable is False or get_linked_card(cfg[name], root)[1]:
                    looping.append(name)
                if usable is False or speaks_through(name, versions=False):
                    continue
                if usable is True:
                    voice = cfg[name]
                    break
                # An unchecked LoRA needs a complete set of files. Prefer a single recording in a tie.
                if unresolved_voice is None or (voice_category(unresolved_voice) == "lora" and voice_category(cfg[name]) == "clone"):
                    unresolved_voice = cfg[name]
            else:
                voice = None if cyclic else unresolved_voice
                # Alice keeps her own versions when her link loops, so she cannot take the versions of a repaired card.
                if voice is None and not (cyclic and own is not None and own.get("versions")):
                    for name in looping:
                        if ((repaired := get_voice_without_loops(name, root)) is not None
                                and not breaks_working_group(root, repaired)):
                            voice, donor = repaired, cfg[name]
                            break
                # A partly working voice beats an unfinished card that cannot speak on any line (#4246).
                if voice is None and linked is None and own is not None and _is_voice_missing(own, is_usable):
                    for name in sorted(names, key=speaks_through):
                        if (not (name in moves or name in remaining and name not in protected)
                                or not _has_own_voice(name, cfg[name])
                                or speaks_through(name, versions=False)
                                or breaks_working_group(root, cfg[name])):
                            continue
                        if can_speak_any_line(name):
                            voice = cfg[name]
                            break
        if root in unfinished_fallbacks and (
                voice is None or linked is not None and (
                    _is_voice_missing(linked, is_usable)
                    or (is_usable is not None and is_usable(linked) is False))):
            # The link of the old card may lead to an unfinished or missing-file card that joins too.
            candidate = unfinished_fallbacks[root]
            if not breaks_working_group(root, cfg[candidate]):
                voice, linked = cfg[candidate], None
        # A link through a joined card can come back to its owner on a later line.
        # Keep a working source even if its voice is the default.
        if voice is None:
            first = own_key if own else next((name for name in names if isinstance(cfg[name], dict)), None)
            alias = get_voice_alias(cfg.get(first))
            if cyclic:
                voice = next((cfg[name] for name in names if name in moves and not _has_own_voice(name, cfg[name])
                              and get_voice_usability(name) is True and not speaks_through(name)
                              and not breaks_working_group(root, cfg[name])), None)
            elif (alias and (own is None or alias in names and not own.get("versions"))
                    and is_broken(cfg, first, require_all=not reviewed_entries, speaker=root)):
                voice = next((cfg[name] for name in names if name in moves and can_speak(name)
                              and not speaks_through(name)
                              and not breaks_working_group(root, cfg[name])), None)
        if voice is None and own is None:
            if not cards:
                return (cfg[root] if root in cfg else cfg[names[0]]), False, None
            # A voice that somebody chose beats a default one, also if it reads a joined card (#4599).
            chosen_cards = [cfg[name] for name in sorted(names, key=speaks_through)
                            if _has_own_voice(name, cfg[name]) and speaks_all_lines(name)]
            fallback = None if chosen_cards else (
                next((cfg[name] for name in names if name in moves and can_speak(name)
                      and not speaks_through(name) and not breaks_working_group(root, cfg[name])), None)
                or next((cfg[name] for name in names if name in moves and can_speak_any_line(name)
                         and not speaks_through(name) and not breaks_working_group(root, cfg[name])), None)
            )
            if fallback is not None:
                voice = fallback
            elif not chosen_cards and own_key in cfg and cfg[own_key] is not None and not isinstance(cfg[own_key], dict):
                return cfg[own_key], False, None
            else:
                first = (chosen_cards or cards)[0]
                own = get_linked_card(first, root)[0] or first
                chosen = bool(chosen_cards)  # then a default card adds only its notes
        adopted = donor or voice or own
        if voice is None:
            result = dict(own or {})
        elif cyclic and own is not None and own.get("versions") and voice.get("versions"):
            # Both speakers own versions, possibly with the same ID. Borrow the
            # working voice so each speaker can still select their own presets.
            donor = next(name for name in names if cfg[name] is voice)
            result = get_redirected_card(own, donor)
            adopted = own
        else:
            result = {key: value for key, value in (own or {}).items() if key not in _CARD_VOICE_FIELDS}
            result.update((key, value) for key, value in voice.items() if key in _CARD_VOICE_FIELDS)
            if own is not None and linked is None:  # states that were set before a voice was
                result.update((key, own[key]) for key in _CARD_STATES if own.get(key) and not result.get(key))
                if cyclic and own.get("version_timeline"):
                    result["version_timeline"] = own["version_timeline"]
        for name, card in ((name, cfg[name]) for name in names if isinstance(cfg[name], dict)):
            only_notes = chosen or voice is not None or _has_own_voice(name, card)
            for key, value in card.items():
                if not (only_notes and key in _CARD_VOICE_FIELDS):
                    result.setdefault(key, value)
        if voice_category(result) != "design" and not result.get("description"):  # then nothing speaks from it: a note
            result.update([("description", card["description"]) for card in (own, *cards)
                           if card is not None and card.get("description")][:1])
        # The speaking card comes last, so its recording, its choice for a line and its saved voice win.
        sources = [*{id(card): card for card in (donor or voice, own, *cards) if card is not None}.values()][::-1]
        clips, lines, saved = ([card[key] for card in sources if key in card] for key in ("delivery_clips", "delivery_lines", "candidates"))
        if len(clips) > 1 and all(isinstance(part, dict) for part in clips):
            result["delivery_clips"] = {name: clip for part in clips for name, clip in part.items()}
        if len(lines) > 1 and all(isinstance(part, list) for part in lines):
            result["delivery_lines"] = [line for part in lines for line in part]
        if len(saved) > 1 and all(isinstance(part, list) for part in saved):
            result["candidates"] = list({repr(item.get("candidate_id") if isinstance(item, dict) else item): item
                                         for part in saved for item in part}.values())
        return result, voice is not None and linked is None, adopted

    def get_renamed_card(card, new_names, *, version=False):
        """The card with the new names in its link and its group. Alice speaks once in a group that had her and Al."""
        if not isinstance(card, dict) or not new_names:
            return card
        renamed = dict(card)
        alias, members = get_voice_alias(card), get_ensemble_member_names(card)
        if alias in new_names:
            # An overlay's legacy alias cannot override an inherited alias_of.
            # Keep the spelling of the field on both sides of that overlay.
            if (version or card.get("versions")) and not card.get("alias_of"):
                renamed["alias"] = new_names[alias]
            else:
                renamed.pop("alias", None)
                renamed["alias_of"] = new_names[alias]
        if not new_names.keys().isdisjoint(members):
            renamed["members"] = []
            for name in members:
                if name not in new_names:
                    renamed["members"].append(name)
                elif new_names[name] not in [*members, *renamed["members"]]:
                    renamed["members"].append(new_names[name])
        return renamed

    def get_redirected_card(card, target):
        """Redirect the live link without overriding an explicit link on a saved voice."""
        result = get_renamed_card(card, {get_voice_alias(card): target})
        versions = card.get("versions")
        if isinstance(versions, dict):
            for version, state in versions.items():
                if not get_voice_alias(state):
                    continue
                old = get_voice_alias(get_voice_config_for_version(card, version))
                # A base alias_of takes priority over an overlay's legacy alias.
                if old and old != get_voice_alias(get_voice_config_for_version(result, version)):
                    if result["versions"] is versions:
                        result["versions"] = dict(versions)
                    result["versions"][version] = {**state, "alias_of": old}
        return result

    def get_version_link(card, version):
        """Only the version's own link counts. A base alias_of can mask a legacy alias."""
        alias = get_voice_alias(card["versions"][version])
        return alias if alias and alias == get_voice_alias(get_voice_config_for_version(card, version)) else None

    def get_saved_state(card, version, owner):
        state = card["versions"][version]
        alias = get_version_link(card, version)
        if not alias:
            return state
        linked, _ = get_linked_card(state, owner, version=True)
        if linked is cfg.get(owner) and (prior := get_voice_alias(linked)):
            return get_renamed_card(state, {alias: prior}, version=True)
        if linked is not None:  # the state spoke as a joined name, and that voice has no card of its own now
            state = {**{key: value for key, value in state.items() if key not in _CARD_VOICE_FIELDS},
                     "type": "custom", "voice": "Ryan", "seed": -1, "character_style": "", "default_style": "",
                     "adapter_generation_sha256": None,  # nothing of the voice under the state may stay
                     **{key: value for key, value in linked.items()
                        if key in _CARD_VOICE_FIELDS and key not in VERSION_OVERLAY_EXCLUDED}}
            if get_voice_alias(card) and not get_voice_alias(linked):
                state.update(alias_of="", alias="")  # A direct voice must clear both inherited links.
        return state

    def get_joined_versions(card, voices, root, changes):
        """Keep each overlay, dropping only links that loop whenever the version plays."""
        versions = dict(card["versions"])
        lines = {}

        try:
            for line in changes:
                version = active_version_id(voices[root], line)
                # A delivery clip uses the saved version's fields for one line.
                if version not in versions:
                    version = get_spoken_version_id(version)
                lines.setdefault(version, []).append(line)
        except (TypeError, ValueError):
            return versions  # Generation reports a malformed timeline.
        for version, state in versions.items():
            alias = get_version_link(card, version)
            if alias and all(is_circular(voices, alias, line, {root}) for line in lines.get(version, changes)):
                versions[version] = {key: value for key, value in state.items() if key not in ("alias_of", "alias")}
        return versions

    def get_redirects(cards, moves, owners):
        """Only redirect a link when the destination can take the missing card's place.

        The graph includes every saved state. A line ID can move a change and a version
        with no scheduled lines can be selected again. All these links name exact keys.
        """
        if not moves:
            return {}, set(), {}
        edges, reverse = {}, {}
        saved, groups, members, timed = set(), set(), set(), set()
        saved_members, base_groups = set(), {}
        def base_link_reaches(start, target):
            cur, seen = start, set()
            while cur and cur not in seen:
                if cur == target:
                    return True
                seen.add(cur)
                cur = get_voice_alias(cards.get(cur))
            return False

        for name, card in cards.items():
            if not isinstance(card, dict):
                continue
            if any(card.get(key) for key in TIMELINE_KEYS):
                timed.add(name)
            versions = card.get("versions")
            for version, alias, group_members in get_saved_references(card):
                if alias:
                    refs = {alias}
                    if (version is not None and get_voice_alias(versions[version])
                            and (alias not in moves or get_person_key(name) != get_person_key(moves[alias]))
                            and not (name in moves and base_link_reaches(alias, name)
                                     and _has_own_voice(moves[name], cards.get(moves[name])))):
                        saved.add(alias)
                elif group_members is not None:
                    refs = set(group_members)
                    groups.add(name)
                    members.update(refs)
                    if version is not None:
                        saved_members.update(refs)
                    else:
                        base_groups[name] = group_members
                else:
                    continue
                edges.setdefault(name, set()).update(refs)
                for ref in refs:
                    reverse.setdefault(ref, set()).add(name)

        # A speaker can return. Keep the original card and its dependencies
        # unless the joined voice took that speaker's versions and timeline.
        history = {name for name in moves if isinstance(cards[name], dict)
                   and (cards[name].get("versions") or cards[name].get("version_timeline"))
                   and (name in keep_history or cards[name] is not adopted[joined[name]])}
        used = get_reachable((cards.keys() - moves.keys()) | history, edges)
        required = get_reachable(timed, reverse)
        for name in required & moves.keys():
            person = get_person_key(moves[name])
            links = get_reachable(reverse.get(name, ()), reverse)
            if person and all(get_person_key(owner) == person for owner in links):
                required.remove(name)
            elif (name in script_joins and isinstance(cards[name], dict) and cards[name].get("version_timeline")
                  and get_voice_usability(moves[name], cards) is True):
                required.remove(name)
        active = get_reachable(owners, edges)
        # A surviving spelling can use the source through an exact alias.
        # Moving that link to a different person can split the old speaker.
        for name, target in moves.items():
            person = get_person_key(name)
            if (person and person != get_person_key(target)
                    and any(get_person_key(owner) == person for owner in reverse.get(name, set()) & active)):
                required.add(name)
            # A borrowed link can return to another spelling of the borrower.
            # Keep that shared voice when both spellings still speak.
            prior_voice = get_voice_alias(cfg[name])
            if prior_voice in remaining and get_person_key(prior_voice) != get_person_key(target):
                person = get_person_key(prior_voice)
                if person and any(owner != prior_voice and owner in remaining
                                  and get_person_key(owner) == person and get_voice_alias(cfg[owner]) == name
                                  for owner in reverse.get(name, ())):
                    required.add(name)
            # A spelling fallback finds the joined speaker's card, but an
            # unrelated speaker's exact link still names that old voice.
            if name in script_joins or cards[name] == cards[target]:
                continue
            person = get_person_key(target)
            # The other speaker may get a new name in this review too.
            linked = get_reachable(reverse.get(name, ()), reverse) & owners
            if any(get_voice_alias(cards[owner]) and get_person_key(owner) != person for owner in linked):
                required.add(name)
        # A saved voice can need the old card through an intermediate
        # alias. Only independent live links may move in that case.
        candidates = (script_joins.keys() & moves.keys() & reverse.keys()) - required
        # A preset protects its selected link or members, not its owner's
        # other links. Downstream cards can also override a link on any line.
        pinned = set()
        if candidates and (saved or members):
            voices = get_scheduled(cards)
            lines = get_voice_change_lines(voices)
            for start in saved | members:
                try:
                    for line in lines:
                        pinned.update(key for key, _ in iter_dispatch_voice_names(voices, start, line))
                except (AttributeError, TypeError, ValueError):
                    # Keep dependencies of a damaged timeline available for repair.
                    pinned.update(get_reachable((start,), edges))
        required.update(history | (timed & pinned & candidates))
        # A group keeps its members when redirecting one would change
        # its card or combine two parts, even two copies of the same voice.
        for group in active & base_groups.keys():
            direct_members = base_groups[group]
            counts = Counter(moves.get(member, member) for member in direct_members)
            for member in get_reachable(direct_members, edges) & moves.keys():
                target = moves[member]
                if counts[target] > 1 or cards[member] != cards[target]:
                    required.add(member)
        saved_paths = get_reachable(saved, edges)
        for name in saved_paths & moves.keys():
            if (cards[name] != cards[moves[name]]
                    and not (_is_voice_missing(cards[name], is_usable) and can_speak(moves[name], cards))):
                required.add(name)
        for group in base_groups.keys() & saved_paths:
            saved_members.update(base_groups[group])
        required.update(get_reachable(saved_members, edges))

        # A redirect must neither close a loop nor put a group inside a group.
        # Include the other planned redirects when following a crossed join.
        for name, root in moves.items():
            edges.setdefault(name, set()).add(root)
            reverse.setdefault(root, set()).add(name)
        in_group = get_reachable(members, edges)
        leads_to_group = get_reachable(groups, reverse)
        for root in set(moves.values()):
            paths = get_reachable([root], edges)
            # A broken alias on the destination must not strand a working
            # link on a different card.
            try:
                broken = get_resolved_speaker(root, cards, match_script_spelling=False) not in cards
            except ValueError:
                broken = True
            blocked = {name for name, target in moves.items() if target == root and (broken or name in paths)}
            required.update(blocked)
            if broken:
                candidates -= blocked
        nested = {name for name, root in moves.items() if name in in_group and root in leads_to_group}
        self_member = {name for name, root in moves.items()
                       if root in base_groups and name in get_reachable(base_groups[root], edges)}
        redirects = {name: root for name, root in moves.items()
                     if (isinstance(cards.get(root), dict) or root not in cfg)
                     and (name not in used or (name not in required and name not in nested))}
        retained = moves.keys() - redirects.keys() - self_member
        follow = {owner: set() for owner in owners if (alias := get_voice_alias(cards.get(owner))) in retained
                  and get_person_key(owner) == get_person_key(moves[alias])}
        for name in candidates & retained:
            for owner in reverse[name] - pinned:
                if get_voice_alias(cards[owner]) == name:
                    borrowers = get_reachable(reverse.get(owner, ()), reverse)
                    if moves[name] not in borrowers:
                        follow[owner] = borrowers
        return redirects, used - cards.keys(), follow

    proposed, replaced, adopted = {}, set(), {}
    for root in dict.fromkeys(joined.values()):
        proposed[root], changed, adopted[root] = get_joined_card(root)
        if changed:
            replaced.add(root)
    old_keys = {speaker: key for key, speakers in remaining.items() for speaker in speakers if cfg[key]}
    exact_joins = {joined[name] for name in script_joins.keys() & joined.keys()}
    deferred, keep_history = set(), set()

    def get_plan():
        """Resolve spelling copies, alias paths and members before testing the exact cards we would save."""
        unchanged = {root: key for root, key in shared_targets.items() if proposed.get(root) == cfg[key]}
        cards = {**cfg, **{root: card for root, card in proposed.items() if root not in unchanged}}
        redirects = {name: unchanged.get(root, root) for name, root in moves.items() if root not in deferred}
        for root in set(redirects.values()) | (replaced - deferred - unchanged.keys()):
            # When both speakers own versions the live voice stays on its
            # donor. Its versions need the same check for a link back to root.
            alias = get_voice_alias(cards[root])
            if alias and root not in replaced:
                continue
            # An outside link supplies only the base voice. The transferred
            # presets still belong to the joined card.
            owner = alias if joined.get(alias) == root else root
            card = cards[owner]
            if isinstance(card, dict) and isinstance(card.get("versions"), dict):
                cards[owner] = {**card, "versions": {key: get_saved_state(card, key, root)
                                                    for key in card["versions"]}}

        # The old owner may have had no card to copy into a transferred preset.
        # Check the resulting links at their actual changes before redirecting names.
        scheduled_cards = get_scheduled(cards)
        changes = get_voice_change_lines(scheduled_cards)
        repaired = {}
        for root in proposed.keys() - deferred - unchanged.keys():
            card = cards[root]
            if isinstance(card, dict) and isinstance(card.get("versions"), dict):
                repaired[root] = {**card, "versions": get_joined_versions(card, scheduled_cards, root, changes)}
        cards.update(repaired)

        # A surviving spelling can need a copy of the old voice. When the
        # old voice was a link into the join, its card is now the joined one.
        # A card with no chosen or finished voice must not win over the voice of an exact join.
        bindings = {**old_keys, **{speaker: unchanged.get(key, key) for speaker, key in cards_of_roots.items()}}
        for speaker, key in old_keys.items():
            if (speaker not in cards_of_roots and key in replaced and key not in deferred and cards[key] != cfg[key]
                    and key not in exact_joins):
                cards[speaker] = cfg[key]
                bindings[speaker] = speaker
        gone, missing, follow = get_redirects(cards, redirects, set(bindings.values()))
        result = {}
        for name, card in cards.items():
            if name in gone:
                continue
            result[name] = get_renamed_card(card, gone)
            if gone and isinstance(card, dict) and isinstance(card.get("versions"), dict):
                result[name]["versions"] = {key: get_renamed_card(state, gone, version=True)
                                            for key, state in card["versions"].items()}

        # One redirect can close a loop or exceed the alias limit for a
        # distant borrower. Check just that path against the accepted changes.
        for name in result:
            if name not in follow:
                continue
            alias = get_voice_alias(result.get(name))
            target = redirects[alias]
            if name != target:
                card = get_redirected_card(result[name], target)
                trial = {**result, name: card}
                # The target counts too: a link of its saved group must not lead back to it (#4599).
                affected = {name, target} | (follow[name] & result.keys())
                if (get_voice_usability(name, trial, previous=get_scheduled(result)) is not False
                        and not get_lost_voices(result, trial, affected)):
                    result[name] = card

        # Adding an exact key may make a different spelling ambiguous. Each
        # pass binds at least one spelling permanently or finishes the check.
        expected = {speaker: key for speaker, key in bindings.items() if key in result}
        conflicts = []
        while cards_of_roots:
            effective = get_scheduled(result)
            added = False
            for speaker, key in expected.items():
                exact = speaker in missing and speaker in cards_of_roots
                if speaker not in result and (exact or get_stored_key(speaker, effective) != key):
                    result[speaker], added = result[key], True
            if added:
                continue
            try:
                conflicts = get_split_people(effective, expected, cards_of_roots)
            except AttributeError:
                break  # A malformed legacy style is checked on its own line.
            # The editor also checks unused spellings if one is missing.
            # Bind those speakers explicitly, then recheck the whole plan.
            for spellings, _ in conflicts:
                for speaker in spellings:
                    if speaker not in result:
                        result[speaker], added = result[expected[speaker]], True
            if not added:
                break
        return result, conflicts, gone, unchanged

    def with_voice_fields(base_card, winner_card):
        merged = {k: v for k, v in (base_card or {}).items() if k not in _CARD_VOICE_FIELDS}
        merged.update((k, v) for k, v in winner_card.items() if k in _CARD_VOICE_FIELDS)
        if (voice_category(merged) != "design" and not merged.get("description")
                and isinstance(base_card, dict) and base_card.get("description")):
            merged["description"] = base_card["description"]
        return merged

    def is_borrowed_by_other_person(key, person):
        return any(get_person_key(owner) != person
                   and ((owner in remaining or owner in sources) if remaining_speakers else owner not in moves)
                   for owner in get_reachable(borrowers.get(key, ()), borrowers))

    cfg_line_sound_cache = shared.setdefault("cfg_line_sound", {})

    def get_line_sound(voices, speaker, line):
        """-> (what the line is heard with, whether somebody chose it). None: generation can't use it.

        The seed counts only for a voice that is designed from a description. Any other voice gets one for each speaker.
        A delivery clip, such as a whisper, counts as the recording it was made for, as in `get_voice_sound`."""
        if voices is scheduled and (speaker, line) in cfg_line_sound_cache:
            return cfg_line_sound_cache[(speaker, line)]
        if not is_line_usable(voices, speaker, line):
            if voices is scheduled:
                cfg_line_sound_cache[(speaker, line)] = None
            return None
        owner, cards, _ = get_chunk_render_voice_selection(voices, speaker, {}, line)
        sounds = []
        for voice in get_line_voices(voices, speaker, line):
            sound = {**get_voice_render_identity(voice), "ref_text": None}
            if voice_category(voice) != "design":
                sound["seed"] = None
            clips = voice.get("delivery_clips")
            clip = clips.get(str(voice.get("delivery_clip"))) if isinstance(clips, dict) else None
            if isinstance(clip, dict):
                sound["ref_audio"] = clip.get("for_ref_audio")
            sounds.append(sound)
        result_sound = sounds, _has_own_voice(owner, {**cards[owner], "version_timeline": None})
        if voices is scheduled:
            cfg_line_sound_cache[(speaker, line)] = result_sound
        return result_sound

    def get_harm(before, after):
        """-> each line that loses its voice or a chosen voice from `before` to `after`, and each person who gets two.

        No silent line is worth that. But a speaker may get back the voice that they had before the join."""
        before, after = get_scheduled(before), get_scheduled(after)
        harm, changes = set(), _get_take_change_lines(scheduled, before, after)
        for speaker in remaining_speakers:
            reached_before, lines_before, pure_before = get_subgraph_info(before, (speaker,))
            reached_after, lines_after, pure_after = get_subgraph_info(after, (speaker,))
            if (pure_before and pure_after
                    and get_stored_key(speaker, before) == get_stored_key(speaker, after)
                    and all(before.get(k) == after.get(k) for k in reached_before)):
                continue
            speaker_changes = _get_used_changes(changes, get_spoken_lines().get(speaker, ())) if reviewed_entries else changes
            if pure_before and pure_after:
                _, lines_sched, pure_sched = get_subgraph_info(scheduled, (speaker,))
                if pure_sched:
                    local = sorted(set(lines_before) | set(lines_after) | set(lines_sched))
                    evaluated = {}
                    for line in speaker_changes:
                        bucket = local[bisect_right(local, line) - 1]
                        if bucket not in evaluated:
                            old, new = get_line_sound(before, speaker, bucket), get_line_sound(after, speaker, bucket)
                            if old is None or new and (new[0] == old[0] or not old[1]):
                                evaluated[bucket] = False
                            else:
                                own = get_line_sound(scheduled, speaker, bucket)
                                evaluated[bucket] = not new or not own or new[0] != own[0]
                        if evaluated[bucket]:
                            harm.add((speaker, line))
                    continue
            for line in speaker_changes:
                old, new = get_line_sound(before, speaker, line), get_line_sound(after, speaker, line)
                if old is None or new and (new[0] == old[0] or not old[1]):
                    continue
                own = get_line_sound(scheduled, speaker, line)
                if not new or not own or new[0] != own[0]:
                    harm.add((speaker, line))
        divided = [{get_person_key(names[0]) for names, _ in get_split_people(voices, remaining_speakers, remaining_speakers)}
                   for voices in (before, after)]
        return harm | divided[1] - divided[0]

    def get_silent_lines(voices, deferred_causes):
        """-> `silent` and `needed`, see above."""
        def get_way(cards, speaker, line):
            return iter_dispatch_voice_names(cards, get_stored_key(speaker, cards), line)

        def is_usable_at_lines(cards, name, lines_to_check):
            _, local, pure = get_subgraph_info(cards, (name,))
            if not pure:
                return {line: is_line_usable(cards, name, line) for line in lines_to_check}
            by_bucket = {}
            out = {}
            for line in lines_to_check:
                bucket = local[bisect_right(local, line) - 1]
                if bucket not in by_bucket:
                    by_bucket[bucket] = is_line_usable(cards, name, bucket)
                out[line] = by_bucket[bucket]
            return out

        donors = {speaker: {speaker, *(name for name, root in script_joins.items() if root == speaker)}
                  for speaker in remaining_speakers}
        starts = set()
        try:
            voices, changes = get_scheduled(voices), get_cached_change_lines(scheduled)
            spoken = get_spoken_changes() if reviewed_entries else None
            silent = set()
            for speaker, speaker_donors in donors.items():
                speaker_lines = changes if spoken is None else [line for line in changes if line in spoken.get(speaker, ())]
                if not speaker_lines:
                    continue
                after_usable = is_usable_at_lines(voices, speaker, speaker_lines)
                candidate_lines = [line for line in speaker_lines if not after_usable[line]]
                if not candidate_lines:
                    continue
                donor_usable = [is_usable_at_lines(scheduled, name, candidate_lines) for name in speaker_donors]
                for line in candidate_lines:
                    if any(table[line] for table in donor_usable):
                        silent.add((speaker, line))
            for speaker, line in silent:
                own = cfg.get(get_stored_key(speaker, scheduled))
                # A chosen voice that was broken before the join stays for repair, whatever happens to the other cards.
                if (not isinstance(own, dict) or _is_voice_missing(own, is_usable)
                        or get_way(voices, speaker, line) != get_way(scheduled, speaker, line)):
                    starts.update(donors[speaker])
            if accepted and silent < accepted[1]:
                silent |= get_harm(accepted[0], voices)
        except (AttributeError, TypeError, ValueError):  # Generation reports a damaged voice change.
            return {"damaged"} if accepted else set(), []
        reached = get_reachable(starts, cfg_edges)
        active_people = {get_person_key(sp) for sp in (*remaining, *cards_of_roots)} - {None, ()}
        active_identities = {get_speaker_identity_key(sp) for sp in (*remaining, *cards_of_roots)} - {""}

        def can_keeping_help(name):
            source = script_sources.get(name)
            if source is None or source in protected:
                return False
            target = joined.get(source)
            if target is None:
                return False
            return (source in borrowers
                    or source in cfg_groups
                    or source in deferred_causes
                    or adopted.get(target) is cfg.get(source)
                    or unfinished_fallbacks.get(target) == source
                    or get_person_key(source) in active_people
                    or get_speaker_identity_key(source) in active_identities)

        return silent, [name for name in script_joins if name in reached and can_keeping_help(name)]

    affected = get_reachable(set(joined) | set(joined.values()), borrowers) & cfg.keys()
    unified_people = set()
    deferred_causes = set()
    while True:
        result, conflicts, gone, unchanged_targets = get_plan()
        # A borrowed version can point back to the new owner. Check the
        # actual voices at each change, since two links may never play together.
        lost = get_lost_voices(cfg, result, affected, gone)
        # The scheduled change can be safe even if selecting it on the new
        # owner at an earlier line would loop. Keep that choice on its source.
        if lost_history := (lost & gone.keys()) - keep_history:
            keep_history.update(lost_history)
            continue
        related = {root for name, root in joined.items() if lost and root not in deferred
                   and not lost.isdisjoint(get_reachable((name, root), borrowers))}
        # Undo as few joins as possible, because another one may be fine without those (#4599). First come the joins into
        # a speaker who lost a voice, then those into any saved card. A name without a card would lose its only voice.
        broken = related & lost or related & cfg.keys() or related
        if broken:
            for name, root in joined.items():
                if root in broken and (
                    adopted.get(root) is cfg.get(name)
                    or not lost.isdisjoint(get_reachable((name,), borrowers))
                ):
                    deferred_causes.add(name)
            for key in broken:
                if key in cfg:
                    proposed[key] = cfg[key]
                else:
                    proposed.pop(key, None)
            deferred.update(broken)
            continue
        retry = False
        for spellings, saved_names in conflicts:
            targets = {cards_of_roots[n] for n in spellings if n in cards_of_roots} & (proposed.keys() - deferred)
            if not targets:
                continue
            person = get_person_key(spellings[0])
            if person and person not in unified_people:
                # An unfinished saved card must not silence a working joined voice (#4246).
                existing = get_saved_spellings(cfg, spellings[0])
                playable = ([k for k in proposed if k in targets and can_speak(k, result)]
                            or [k for k in proposed if k in targets and can_speak_any_line(k, result)])
                others = set(saved_names) - targets
                if existing and playable and all(is_unfinished(k) for k in existing):
                    winner_key = next((k for k in playable if _has_own_voice(k, proposed[k]) and k in cfg), None) \
                        or next((k for k in playable if _has_own_voice(k, proposed[k])), playable[0])
                    winner = proposed[winner_key]
                    update_keys = targets | (others & set(existing))
                    if (not any(breaks_working_group(k, winner) for k in update_keys)
                            and not any(any(owner in remaining and get_person_key(owner) != person
                                            and has_voice(scheduled, owner, 0)
                                            for owner in get_reachable(borrowers.get(k, ()), borrowers))
                                        for k in others & set(existing))):
                        for k in update_keys:
                            proposed[k] = with_voice_fields(cfg.get(k) if isinstance(cfg.get(k), dict) else None, winner)
                        unified_people.add(person)
                        retry = True
                        continue
                # A sibling spelling's separate unset default card must not veto an exact join's chosen voice (#4246).
                exact_winners = [k for k in proposed if k in targets and k in exact_joins
                                 and k in cfg and isinstance(cfg[k], dict) and not _has_own_voice(k, cfg[k])
                                 and _has_own_voice(k, proposed[k]) and can_speak(k, result)]
                if exact_winners and len(exact_winners) == len(targets) and others:
                    from voice_collisions import is_one_voice
                    winner = proposed[exact_winners[0]]
                    if (is_one_voice(result, exact_winners)
                            and all(other in cfg and isinstance(cfg[other], dict)
                                    and not _has_own_voice(other, cfg[other])
                                    and not is_borrowed_by_other_person(other, person)
                                    and not breaks_working_group(other, winner)
                                    for other in others)):
                        for other in others:
                            proposed[other] = with_voice_fields(cfg[other], winner)
                        unified_people.add(person)
                        retry = True
                        continue
            try:
                previous = get_shared_voice_name(scheduled, spellings[0], {old_keys[n] for n in spellings if n in old_keys})
            except AttributeError:
                previous = None
            # Defer each destination at most once. Its source cards stay,
            # so rebuild references before checking another conflict.
            deferred_causes.update(name for name, root in joined.items() if root in targets)
            for key in targets:
                original = shared_targets.get(key, key)
                if cfg.get(original):
                    proposed[key] = cfg[original]
                elif previous is not None:
                    proposed[key] = cfg[previous]
                else:
                    proposed.pop(key, None)
            deferred.update(targets)
            retry = True
        if not retry:
            break

    gone_roots = set(gone.values())
    moved = len(gone) + len({root for name, root in joined.items()
                            if name not in gone and root not in gone_roots
                            and root not in unchanged_targets
                            and root in proposed and (root not in cfg or result[root] != cfg[root])})
    if not moved and result != cfg:
        moved = len(result.keys() - cfg.keys()) + sum(
            1 for key in result.keys() & cfg.keys() if result[key] != cfg[key]
        )
    try:
        return copy.deepcopy(result), moved, *get_silent_lines(result, deferred_causes)
    except RecursionError as error:
        raise ValueError("Voice configuration nesting exceeds maximum supported depth") from error


def _remap_voice_config(voice_config_path, mapping, *, return_identity=False, strict=False,
                        expected_sha256=None, stage_only=False, keep_sources=(), remaining_speakers=(),
                        original_speakers=None, is_usable=None, reviewed_entries=()):
    """Rename voice keys; optionally stage bytes for a shared commit."""
    import hashlib
    def result(moved, identity=None, staged=None):
        if stage_only:
            return moved, identity, staged
        return (moved, identity) if return_identity else moved
    if not voice_config_path or not mapping:
        return result(0, get_review_sidecar_identity(voice_config_path))
    if not os.path.exists(voice_config_path) and not strict:
        return result(0, get_review_sidecar_identity(voice_config_path))
    # Hold the lock across the whole read-modify-write so this can't lose an
    # update to (or clobber) a concurrent write from the UI, e.g. "apply cast
    # to multiple books" writing the same companion voice_config.json.
    try:
        with file_lock(voice_config_path):
            if strict:
                present = os.path.exists(voice_config_path)
                if not present:
                    if expected_sha256 is None:
                        return result(0, get_review_sidecar_identity(voice_config_path))
                    raise OSError(
                        f"Review stopped: the required voice config {get_safe_file_name(voice_config_path)} "
                        "disappeared before remapping. The old script was kept; retry.")
                with open(voice_config_path, 'rb') as stream:
                    raw = stream.read()
                try:
                    cfg = _loads_bounded_json(raw, limit=_MAX_VOICE_CONFIG_DEPTH)
                except (ValueError, UnicodeError) as error:
                    raise ValueError(
                        f"Invalid voice configuration at {get_safe_file_name(voice_config_path)}: "
                        f"{get_safe_error(error)}"
                    ) from error
                if not isinstance(cfg, dict):
                    raise ValueError(f"Invalid voice configuration at {get_safe_file_name(voice_config_path)}")
            else:
                try:
                    cfg = safe_load_json(voice_config_path)
                except RecursionError:
                    cfg = None
                if cfg is not None and (not isinstance(cfg, dict) or is_voice_config_depth_exceeded(cfg)):
                    cfg = None
            if cfg is None:
                return result(0, get_review_sidecar_identity(voice_config_path))
            cfg, moved = _remapped_voice_config(cfg, mapping, keep_sources=keep_sources,
                                                 remaining_speakers=remaining_speakers,
                                                 original_speakers=original_speakers, is_usable=is_usable,
                                                 reviewed_entries=reviewed_entries)
            options = {}
            if moved:
                try:
                    options = get_voice_config_write_options(cfg, voice_config_path)
                except VoiceConfigTooLargeError as error:
                    if strict:
                        raise
                    print(f"  Warning: failed to write {get_safe_file_name(voice_config_path)}: {error}")
                    moved = 0
            staged = cfg if moved else None
            staged_payload = _get_standalone_sidecar_bytes(cfg, **options) if moved else None
            if moved and not stage_only:
                try:
                    atomic_json_write(cfg, voice_config_path, allow_nonatomic_fallback=False, **options)
                except OSError as e:
                    if e.errno == errno.EXDEV:
                        # The strict writer refused a cross-device publish. Stop
                        # before the review publishes its output: the in-memory
                        # remap has not reached disk, so the voice config is still
                        # the last good version.
                        record_failure('voice_config_remap_write_exdev', e, task='review',
                                       resource=voice_config_path, operation='remap_voice_config')
                        raise OSError(errno.EXDEV,
                            f"Review stopped: the voice config could not be written atomically "
                            f"at {get_safe_file_name(voice_config_path)} (errno {errno.EXDEV}, EXDEV cross-device "
                            "link). Keep the data directory on one filesystem, then retry. "
                            "The voice config on disk is unchanged.") from e
                    if moved and strict:
                        # A required remap that cannot be written must stop the
                        # review before it publishes a renamed script whose
                        # voice keys were left behind.
                        raise OSError(
                            f"Review stopped: the required voice remap could not be "
                            f"written to {get_safe_file_name(voice_config_path)} ({get_safe_error(e)}). The old voice file "
                            "was kept; retry after the storage error is resolved.") from e
                    print(f"  Warning: failed to write {get_safe_file_name(voice_config_path)}: {get_safe_error(e)}")
                    moved = 0
                    staged = None
            if stage_only:
                identity = ({'path': os.path.abspath(voice_config_path),
                             'sha256': hashlib.sha256(staged_payload).hexdigest()}
                            if staged is not None and staged_payload is not None
                            else get_review_sidecar_identity(voice_config_path))
                return result(moved, identity, staged)
            return result(moved, get_review_sidecar_identity(voice_config_path))
    except TimeoutError as e:
        if mapping and strict:
            raise OSError(
                f"Review stopped: the required voice remap could not lock "
                f"{get_safe_file_name(voice_config_path)} ({get_safe_error(e)}). The old voice file was kept; retry "
                "after the competing writer finishes.") from e
        print(f"  Warning: could not lock {get_safe_file_name(voice_config_path)} for speaker remap ({get_safe_error(e)}); skipping.")
        return result(0, get_review_sidecar_identity(voice_config_path))
