"""Advanced persona generation in three separate parts (#4307).

Part 1 ("personas") reads the script and saves a persona file for each character. Part 2 ("descriptions") writes the
description of a voice from each saved persona. Part 3 ("voices") makes the voices from the saved descriptions.

The results of parts 1 and 2 stay beside the persona files, and never go on a voice card: a description there makes the
character one that has a voice (`tts.voice_is_set`), so part 3 would skip it and the audio would use a voice that nobody made.
"""

import copy
import os
from typing import Literal, get_args
from json_depth import STATE_MAX_JSON_DEPTH
from json_metadata import safe_load_json
from review_startup import get_safe_error
from utils import atomic_json_write, file_lock, is_path_inside
from elinalise_persona_llm import _as_list, _collect_ref_narration
from elinalise_advanced_personas import (
    _character_ref_path,
    compile_persona_text,
    ensure_character_ref_lines,
    get_compile_options,
    get_persona_refs_dir,
    get_state_advanced_prompt,
    get_state_evidence,
    get_state_label,
    get_state_narration_window,
    run_persona_discovery,
)

PersonaStage = Literal["all", "personas", "descriptions", "voices"]
PERSONA_STAGES = get_args(PersonaStage)


def get_target_label(speaker, state_target=None):
    return speaker if state_target is None else get_state_label(speaker, state_target)


def get_short_list(names):
    """The names for a message. A long list ends with the number of names that it leaves out."""
    shown = ", ".join(names[:10])
    return shown if len(names) <= 10 else f"{shown} and {len(names) - 10} more"


class PersonaSteps:
    """What the finished parts saved for the characters of one book, and for each of their settled states."""

    def __init__(self, root, book_id, script_sha256):
        self.root, self.script_sha256 = root, script_sha256
        self.dir = get_persona_refs_dir(root, book_id)
        self.path = os.path.join(self.dir, "persona_steps.json")

    def _get_characters(self):
        data = safe_load_json(self.path, default={}, raise_on_recursion=True, max_depth=STATE_MAX_JSON_DEPTH)
        characters = data.get("characters") if isinstance(data, dict) else None
        return characters if isinstance(characters, dict) else {}

    def get_records(self, targets):
        """For each (speaker, state) pair its saved results, or None while part 1 has no current persona for it."""
        characters = self._get_characters()
        return [self._get_valid_record(characters.get(speaker), state_target) for speaker, state_target in targets]

    def get_record(self, speaker, state_target=None):
        return self.get_records([(speaker, state_target)])[0]

    def _get_valid_record(self, records, state_target):
        record = records.get(_get_record_key(state_target)) if isinstance(records, dict) else None
        if not isinstance(record, dict) or record.get("persona_state") != state_target:
            return None
        ref = record.get("persona_ref")
        if not isinstance(ref, str) or not ref:
            return None
        path = os.path.join(self.root, ref)
        try:
            if (not is_path_inside(path, self.dir)
                    or os.path.realpath(path) == os.path.realpath(self.path)
                    or not isinstance(safe_load_json(path), dict)):
                return None
        except ValueError:  # no file can have this name: it holds a NUL byte or half a surrogate pair
            return None
        return {**record, **{field: record[field] if isinstance(record.get(field), str) else ""
                             for field in ("description", "ref_text")}}

    def get_ref_dir(self, record):
        return os.path.dirname(os.path.join(self.root, record["persona_ref"]))

    def get_traits(self, record):
        """What the persona file says about the character, for the user to read."""
        persona = safe_load_json(os.path.join(self.root, record["persona_ref"]), default={})
        return {field: _as_list(persona.get(field))[:8] for field in ("personality", "voice_clues", "features")}

    def is_outdated(self, record):
        """Whether the script changed after the persona was made. A state ends with its own lines, so it has none of this."""
        return record["persona_state"] is None and record.get("script_sha256") != self.script_sha256

    def _update_records(self, speakers, change):
        os.makedirs(self.dir, exist_ok=True)
        with file_lock(self.path):
            characters = copy.deepcopy(self._get_characters())
            for speaker in speakers:
                if not isinstance(characters.get(speaker), dict):
                    characters[speaker] = {}
                change(speaker, characters[speaker])
            atomic_json_write({"version": 1, "characters": characters}, self.path, allow_nonatomic_fallback=False)

    def save_personas(self, speakers, state_target, ref_dir):
        """Save where the new personas are. A description that was written from an older persona goes."""
        def replace(speaker, records):
            records[_get_record_key(state_target)] = {
                "persona_ref": os.path.relpath(_character_ref_path(ref_dir, speaker), self.root).replace("\\", "/"),
                "persona_state": state_target, "script_sha256": self.script_sha256}
        self._update_records(speakers, replace)

    def save_description(self, speaker, state_target, description, ref_text=None):
        """Save the text of a voice beside its persona. Without `ref_text` the voice keeps the line that it speaks."""
        def replace(_speaker, records):
            key = _get_record_key(state_target)
            if self._get_valid_record(records, state_target) is None:
                raise KeyError(key)
            record = records[key]
            record["description"] = description
            if ref_text is not None:
                record["ref_text"] = ref_text
        self._update_records([speaker], replace)

    # The full run makes voices. It also saves its results for a later part, but no voice may fail because of that.
    def keep_personas(self, speakers, state_target, ref_dir):
        return _print_storage_errors(self.save_personas, speakers, state_target, ref_dir)

    def keep_description(self, speaker, state_target, description, ref_text):
        _print_storage_errors(self.save_description, speaker, state_target, description, ref_text)


def _get_record_key(state_target):
    return "" if state_target is None else state_target["version_id"]


def _print_storage_errors(save, *args):
    try:
        save(*args)
        return True
    except (OSError, LookupError, ValueError, RecursionError) as error:
        print(f"Warning: this result was not kept for the separate persona parts: {_get_error_name(error)}")
        return False


def _get_error_name(error):
    # A file error is safe to show. Other errors can quote the book or the answer of the LLM.
    return get_safe_error(error) if isinstance(error, OSError) else type(error).__name__


def get_missing_input_message(stage, targets):
    """Why a part cannot start, and what to do about it."""
    names = get_short_list([get_target_label(*target) for target in targets])
    if stage == "descriptions":
        return f'No saved persona for: {names}. Run "1. Personas" first, then run this part again.'
    return (f'No saved voice description for: {names}. Run "2. Voice descriptions" first, '
            'or write one under "Saved personas and voice descriptions", then run this part again.')


def get_unfinished_targets(steps, stage, targets):
    """The targets without a saved result of this part. A voice is on its card, so part 3 has them all."""
    def is_finished(record):
        if record is None or stage == "voices":
            return False
        return bool(record["description"]) if stage == "descriptions" else not steps.is_outdated(record)
    return [target for target, record in zip(targets, steps.get_records(targets), strict=True) if not is_finished(record)]


def get_targets_without_input(steps, stage, targets):
    """The targets that lack what this part needs from the part before it."""
    if stage not in ("descriptions", "voices"):
        return []
    return [target for target, record in zip(targets, steps.get_records(targets), strict=True)
            if record is None or (stage == "voices" and not record["description"])]


def run_persona_part(script, targets, samples, steps, client, model_name, root, args, **options):
    """Run part 1 or 2 for `targets`, the (speaker, state) pairs of `get_run_targets`, and save each result.
    No voice card changes. -> the labels of the failed targets"""
    if args.stage == "personas":
        return _make_personas(script, targets, samples, steps, client, model_name, root, args, **options)
    return _write_descriptions(script, targets, samples, steps, client, model_name, args, **options)


def _make_personas(script, targets, samples, steps, client, model_name, root, args,
                   context_length=None, llm_config=None, book_id=None, **_prompts):
    window = get_state_narration_window(args)
    # The characters without states share the batches of the whole script. Each state reads its own lines only.
    jobs = [([speaker], state_target) for speaker, state_target in targets if state_target is not None]
    regular = [speaker for speaker, state_target in targets if state_target is None]
    if regular:
        jobs.append((regular, None))
    failures = []
    for number, (speakers, state_target) in enumerate(jobs, 1):
        labels = [get_target_label(speaker, state_target) for speaker in speakers]
        print(f"Personas {number}/{len(jobs)}: {get_short_list(labels)}")
        try:
            entries, lines = (script, samples) if state_target is None else get_state_evidence(
                script, speakers[0], state_target, window)
            ref_dir, has_answer = run_persona_discovery(
                entries, speakers, client, model_name, root, args, context_length, llm_config, book_id)
            if not has_answer:
                # The full run goes on with bare lines here, and stops at the next LLM call. This part has no next call.
                print(f"The LLM gave no usable answer about {get_short_list(labels)}. No persona was saved for them.")
                failures.extend(labels)
                continue
            for speaker in speakers:
                ensure_character_ref_lines(ref_dir, speaker, lines, get_compile_options(args)["context_lines"])
            steps.save_personas(speakers, state_target, ref_dir)
            print(f"Personas saved: {get_short_list(labels)}")
        except (OSError, LookupError, ValueError, RuntimeError, RecursionError) as error:
            print(f"Personas failed for {get_short_list(labels)}: {_get_error_name(error)}")
            failures.extend(labels)
    return failures


def _write_descriptions(script, targets, samples, steps, client, model_name, args,
                        system_prompt=None, advanced_prompt=None, context_length=None, llm_config=None, **_run):
    window = get_state_narration_window(args)
    failures = []
    for number, (speaker, state_target) in enumerate(targets, 1):
        label = get_target_label(speaker, state_target)
        print(f"Voice description {number}/{len(targets)}: {label}")
        try:
            record = steps.get_record(speaker, state_target)
            if record is None:
                print(f"Voice description failed for {label}: missing saved persona")
                failures.append(label)
                continue
            if steps.is_outdated(record):
                print(f'The script changed after the persona of {label} was made. Run "1. Personas" to read it again.')
            entries, lines, prompt = script, samples, advanced_prompt
            if state_target is not None:
                entries, lines = get_state_evidence(script, speaker, state_target, window)
                prompt = get_state_advanced_prompt(advanced_prompt, speaker, state_target)
            description, ref_text = compile_persona_text(
                client, model_name, steps.get_ref_dir(record), speaker, lines, system_prompt, prompt,
                context_length, llm_config, **get_compile_options(args),
                narration_lines=_collect_ref_narration(entries, speaker))
            if not description:
                failures.append(label)
                continue
            steps.save_description(speaker, state_target, description, ref_text)
            print(f"Voice description saved for {label}")
        except (OSError, LookupError, ValueError, RuntimeError, RecursionError) as error:
            print(f"Voice description failed for {label}: {_get_error_name(error)}")
            failures.append(label)
    return failures
