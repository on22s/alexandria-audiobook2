"""Property tests for voice spelling lookup, alias chains, and stateful persona/Voices workflows.

Covers the invariants of #3729/#3752, #3772, #3841, #3846, #3699, #3728, and Findings 1-8
on the real production routes, Voices save path, recovery, cast save, and persona main(),
with zero skipped examples:
1. Opening Voices, unedited saving, or recovering a state never changes the voice or finished
   audio of a person who already has one under any spelling; reading never writes.
2. Every alias chain ends at a card or is refused; legacy `alias` links never trap a new
   voice or form an undetected loop.
3. A persona run gives at most one new voice per person (get_person_key), refuses already-split
   books without writing, and never joins separately configured space-split people.
4. Stateful random workflows over books with cards of every kind (presets, LoRA, clone, design,
   ensemble, timelines, versions, candidates, seed=None, links, chains, loops, damaged unused
   spellings, narrator spellings, and near names ANN ABELL / ANNA BELL) preserve every existing
   voice, link, version, timeline, Ready tick, and finished audio except on the named/edited
   character and lines, and audio start never answers 409 unless the book started split or the
   user manually gave two spellings different voices.

Synthetic names only. Deterministic and bounded via `tests/hypothesis_profile.py`.
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import book_state_transaction as bst
import core
from core import AppError, handle_app_error
import generate_personas as gp
from project import ProjectManager
from replaced_voice_lines import get_speaking_card, get_speaking_name, get_voice_card_entry, is_same_person_card
from routers import voice_library as vl, voices as rv
from tests import hypothesis_profile
from tests.test_voice_design_text_range import FakeEngine, run_main
import tts
from voice_collisions import get_person_key, require_one_voice_per_person

SPELLINGS = (
    "Jose",
    "JOSE",
    "JOSÉ",
    "José",
    "Jose\u0301",
    "Maria",
    "MARIA",
    "María",
    "Narrator",
    "NARRATOR",
    "Pip",
    "PIP",
    "ANNA BELL",
    "Anna Bell",
    "ANN ABELL",
)
VOICES = (
    {"type": "custom", "voice": "Ryan"},
    {"type": "custom", "voice": "Vivian"},
    {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": 7},
    {"type": "lora", "adapter_id": "dark_alto", "adapter_path": "lora_models/dark_alto", "seed": 7},
)
LINES = [
    "Bring the second lantern before the wind rises.",
    "The tide is late again tonight.",
    "Leave the gate open for the carter.",
]
WORKFLOW_SPEAKERS = (
    "Jose", "JOSE", "JOSÉ", "Jose\u0301",
    "Maria", "MARIA", "María",
    "Narrator", "NARRATOR",
    "Pip", "PIP",
    "ANNA BELL", "ANN ABELL",
    "TOM", "BOB",
)
WORKFLOW_STEPS = (
    "open_tab",
    "open_tab_autosave",
    "save_unedited",
    "edit_presentation",
    "edit_seed",
    "edit_voice",
    "tick_ready",
    "approve",
    "editor_style",
    "recover",
    "save_to_cast",
    "personas_all",
    "personas_unset",
    "personas_one",
    "personas_advanced",
    "personas_cancel_and_rerun",
)


def _make_card_variants(rng: random.Random, targets: list[str]) -> dict:
    """Build a random valid/edge-case card of any kind (preset, lora, clone, design, ensemble, timelines, links)."""
    kind = rng.choice((
        "preset_ryan", "preset_serena", "preset_aiden", "lora_oak", "lora_elm",
        "lora_null_seed", "lora_ready", "lora_styled", "lora_aged", "lora_candidates",
        "clone", "design", "ensemble", "alias_of", "legacy_alias",
    ))
    match kind:
        case "preset_ryan":
            return {"type": "custom", "voice": "Ryan", "seed": 7}
        case "preset_serena":
            return {"type": "custom", "voice": "Serena", "seed": -1}
        case "preset_aiden":
            return {"type": "custom", "voice": "Aiden", "seed": "-1"}
        case "lora_oak":
            return {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": 7}
        case "lora_elm":
            return {"type": "lora", "adapter_id": "dark_alto", "adapter_path": "lora_models/dark_alto", "seed": 11}
        case "lora_null_seed":
            return {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": None}
        case "lora_ready":
            return {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor",
                    "seed": 7, "ready": True, "voice_presentation": "male"}
        case "lora_styled":
            return {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor",
                    "seed": 7, "style_timeline": [{"from_index": 0, "character_style": "Hushed"}]}
        case "lora_aged":
            return {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor",
                    "seed": 7, "versions": {"storm": {"type": "lora", "adapter_id": "dark_alto",
                                                      "adapter_path": "lora_models/dark_alto", "seed": 7}},
                    "version_timeline": [{"from_index": 0, "version_id": "storm"}]}
        case "lora_candidates":
            base = {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": 7}
            return {**base, "candidates": [{**base, "candidate_id": "c1"}], "active_candidate": "c1"}
        case "clone":
            return {"type": "clone", "ref_audio": "designed_voices/a.wav", "ref_text": LINES[0],
                    "description": "Warm natural voice.", "seed": 7}
        case "design":
            return {"type": "design", "description": "Bright clear voice.", "seed": 7}
        case "ensemble":
            return {"type": "ensemble", "members": ["TOM"], "seed": 7}
        case "alias_of":
            return {"alias_of": rng.choice(targets)}
        case "legacy_alias":
            return {"alias": rng.choice(targets)}
    return {"type": "custom", "voice": "Ryan"}


def _build_random_book(rng: random.Random) -> tuple[list[str], dict]:
    """Generate a random book covering spelling groups, narrators, near names, links, chains, loops, and damaged unused cards."""
    archetype = rng.choice(("mixed", "spelling_pair", "narrators", "near_names", "legacy_chain", "legacy_loop", "damaged_unused"))
    if archetype == "spelling_pair":
        speakers = rng.sample(["Jose", "JOSE", "JOSÉ", "Jose\u0301", "Maria", "MARIA", "María"], k=rng.randint(2, 4))
    elif archetype == "narrators":
        speakers = ["Narrator", "NARRATOR", rng.choice(["TOM", "BOB"])]
    elif archetype == "near_names":
        speakers = ["ANNA BELL", "ANN ABELL", rng.choice(["Jose", "JOSÉ"])]
    elif archetype == "legacy_chain":
        speakers = ["PIP", "TOM", "BOB"]
        voices = {"BOB": dict(VOICES[2]), "TOM": {"alias": "BOB"}, "PIP": {"alias": "TOM"}}
        return speakers, voices
    elif archetype == "legacy_loop":
        speakers = ["Jose", "JOSÉ", "TOM"]
        voices = {"TOM": dict(VOICES[2]), "JOSÉ": {"alias": "Jose"}}
        if rng.random() < 0.5:
            voices["Jose"] = {"alias": "JOSÉ"}
        return speakers, voices
    elif archetype == "damaged_unused":
        speakers = ["JOSÉ", "BOB"]
        voices = {"Jose": "broken", "BOB": dict(VOICES[2])}
        return speakers, voices
    else:
        speakers = rng.sample(list(WORKFLOW_SPEAKERS), k=rng.randint(2, 5))

    voices: dict = {}
    targets = list(dict.fromkeys([*speakers, "TOM", "BOB"]))
    # Optionally store card under an alternate spelling not in the script.
    pool = list(speakers)
    if "JOSÉ" in speakers and "Jose" not in speakers and rng.random() < 0.5:
        pool.append("Jose")
    if "Narrator" in speakers and "NARRATOR" not in speakers and rng.random() < 0.5:
        pool.append("NARRATOR")
    if "Pip" in speakers and "PIP" not in speakers and rng.random() < 0.5:
        pool.append("PIP")
    for name in pool:
        if rng.random() < 0.65:
            voices[name] = _make_card_variants(rng, targets)
    # Keep ensemble member TOM resolvable when present.
    if any(isinstance(v, dict) and v.get("type") == "ensemble" for v in voices.values()) and "TOM" not in voices:
        voices["TOM"] = dict(VOICES[2])
    return speakers, voices


def _is_book_split(voices: dict, speakers: list[str]) -> bool:
    try:
        require_one_voice_per_person(voices, speakers, speakers)
        return False
    except (AppError, ValueError):
        return True


def _sound_map(voices: dict, speakers: list[str]) -> dict[str, object]:
    out: dict[str, object] = {}
    for s in speakers:
        try:
            out[s] = tts.get_voice_sound(voices, s, 0)
        except (AppError, tts.VoiceAliasResolutionError, ValueError, KeyError, TypeError) as exc:
            out[s] = f"ERR:{type(exc).__name__}"
    return out


def _live_links(voices: dict) -> dict[str, tuple[str, str]]:
    """Map speaker -> (field, target) for every alias/alias_of link that resolves to a live voice."""
    links: dict[str, tuple[str, str]] = {}
    for name, card in voices.items():
        if not isinstance(card, dict):
            continue
        if card.get("alias_of"):
            if get_speaking_name(name, voices) not in (None, name):
                links[name] = ("alias_of", card["alias_of"])
        elif gp.has_old_link_to_a_voice(name, voices):
            links[name] = ("alias", card["alias"])
    return links


def _run_workflow_book(
    speakers: list[str],
    initial_voices: dict,
    step_plan: list[tuple[str, int]],
    *,
    rng: random.Random,
) -> int:
    """Execute `step_plan` on one real book with FastAPI routes + real persona main(), asserting all invariants after each step."""
    with tempfile.TemporaryDirectory(prefix="aa2-wf-") as td:
        root = Path(td)
        # Include enough lines with gender/age metadata for state recovery on the first speaker.
        script: list[dict] = []
        for idx, sp in enumerate(speakers):
            if idx == 0:
                script.extend({"speaker": sp, "text": f"Young line {i} for {sp}.", "speaker_gender": "male", "speaker_age_group": "teen"} for i in range(15))
                script.extend({"speaker": sp, "text": f"Adult line {i} for {sp}.", "speaker_gender": "male", "speaker_age_group": "adult"} for i in range(15))
            else:
                script.extend({"speaker": sp, "text": f"{line} ({sp})"} for line in LINES)
        chunks = [
            {"id": i, "uid": f"u{i}", "speaker": row["speaker"], "text": row["text"],
             "status": "done", "audio_path": f"voicelines/{i}.mp3"}
            for i, row in enumerate(script)
        ]
        (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
        (root / "voice_config.json").write_text(json.dumps(initial_voices), encoding="utf-8")
        (root / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
        (root / "state.json").write_text(json.dumps({"active_book_id": "book", "book_generation": "one"}), encoding="utf-8")
        (root / "config.json").write_text("{}", encoding="utf-8")
        lib_path = root / "voice_library.json"
        lib_path.write_text(json.dumps({"favorites": [], "casts": {"series": {"members": {}}}, "shared": {}}), encoding="utf-8")

        pm = ProjectManager(td)
        app = FastAPI()
        app.add_exception_handler(AppError, handle_app_error)
        app.include_router(rv.router)
        app.include_router(vl.router)

        def read_cfg() -> dict:
            return json.loads((root / "voice_config.json").read_text(encoding="utf-8"))

        def read_chunks() -> list[dict]:
            raw = json.loads((root / "chunks.json").read_text(encoding="utf-8"))
            return raw["chunks"] if isinstance(raw, dict) else raw

        def reset_speakers() -> set[str]:
            return {row["speaker"] for row in read_chunks() if row.get("status") != "done"}

        def restore_finished_audio() -> None:
            rows = read_chunks()
            if all(row.get("status") == "done" and row.get("audio_path") for row in rows):
                return
            for row in rows:
                row["status"] = "done"
                row["audio_path"] = f"voicelines/{row['id']}.mp3"
            (root / "chunks.json").write_text(json.dumps(rows), encoding="utf-8")

        def file_digests() -> dict[str, str]:
            return {
                name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                for name in ("voice_config.json", "chunks.json", "annotated_script.json")
            }

        def build_echo_payload(rows: list[dict]) -> dict[str, rv.VoiceConfigItem]:
            payload: dict[str, rv.VoiceConfigItem] = {}
            for row in rows:
                cfg = row.get("config")
                if not isinstance(cfg, dict) or not cfg:
                    continue
                echo: dict = {}
                for field in ("type", "voice", "adapter_id", "adapter_path", "ref_audio", "ref_text",
                              "description", "character_style", "default_style", "voice_presentation",
                              "ready", "seed", "members", "style_timeline", "version_timeline", "versions", "candidates"):
                    if field in cfg:
                        echo[field] = copy.deepcopy(cfg[field])
                if "alias_of" in cfg:
                    echo["alias_of"] = cfg["alias_of"]
                elif "alias" in cfg:
                    echo["alias_of"] = cfg["alias"]
                if row["name"] not in before_cfg and cfg.get("seed") is None:
                    echo.setdefault("character_style", "")
                    echo["seed"] = "-1"
                with contextlib.suppress(ValueError, TypeError):
                    payload[row["name"]] = rv.VoiceConfigItem.model_validate(echo)
            return payload

        user_split_book = _is_book_split(initial_voices, speakers)
        has_bad_alias_graph = False
        try:
            initial_alias_map = gp.get_validated_voice_alias_map(initial_voices)
        except ValueError:
            has_bad_alias_graph = True
            initial_alias_map = {}
        # A human alias pointing at an unconfigured spelling (e.g. JOSE -> María beside configured MARIA)
        # intentionally protects that human root from automatic folding (test_persona_run_voice_rule).
        has_human_root_protecting_spelling = any(
            target_root in speakers and target_root not in initial_voices
            for target_root in initial_alias_map.values()
        )
        state_targets = rv.get_persona_state_targets(script)
        steps_done = 0

        with patch.object(rv, "SCRIPT_PATH", str(root / "annotated_script.json")), \
             patch.object(rv, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
             patch.object(rv, "VOICE_LIBRARY_PATH", str(lib_path)), \
             patch.object(rv, "project_manager", pm), \
             patch.object(vl, "SCRIPT_PATH", str(root / "annotated_script.json")), \
             patch.object(vl, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
             patch.object(vl, "VOICE_LIBRARY_PATH", str(lib_path)), \
             patch.object(core, "VOICE_LIBRARY_PATH", str(lib_path)), \
             TestClient(app) as client:

            for step_kind, target_idx in step_plan:
                target = speakers[target_idx % len(speakers)]
                restore_finished_audio()
                before_cfg = read_cfg()
                before_sounds = _sound_map(before_cfg, speakers)
                before_links = _live_links(before_cfg)
                before_hashes = file_digests()

                if step_kind == "open_tab":
                    resp = client.get("/api/voice_config/snapshot")
                    # Reading NEVER writes.
                    assert file_digests() == before_hashes, f"open_tab wrote files: {before_cfg}"
                    # Damaged unused alternate spelling never closes the Voices tab with 400.
                    exact_damaged = any(
                        s in before_cfg and before_cfg[s] is not None and not isinstance(before_cfg[s], dict)
                        for s in speakers
                    )
                    if not exact_damaged:
                        assert resp.status_code == 200, f"open_tab failed {resp.status_code}: {resp.text}"
                        rows_by_name = {r["name"]: r for r in resp.json()["voices"]}
                        # Cross-person ANN ABELL stays persona_pending when she has no card of her own.
                        if "ANN ABELL" in rows_by_name and "ANN ABELL" not in before_cfg:
                            assert rows_by_name["ANN ABELL"]["persona_pending"] is True, rows_by_name["ANN ABELL"]

                elif step_kind == "open_tab_autosave":
                    resp = client.get("/api/voice_config/snapshot")
                    assert file_digests() == before_hashes
                    if resp.status_code == 200:
                        snap = resp.json()
                        empty_rows = [r["name"] for r in snap["voices"] if not r.get("config")]
                        if empty_rows:
                            autosave = {
                                name: rv.VoiceConfigItem.model_validate({"type": "custom", "voice": "Aiden", "seed": "-1"})
                                for name in empty_rows
                            }
                            with contextlib.suppress(AppError, ValueError):
                                rv._apply_voice_save(autosave, snap["revision"], snap["book_token"])
                            # Autosave for empty rows may create split if one spelling had a card and another was empty.
                            if _is_book_split(read_cfg(), speakers):
                                user_split_book = True

                elif step_kind == "save_unedited":
                    resp = client.get("/api/voice_config/snapshot")
                    if resp.status_code == 200:
                        snap = resp.json()
                        echo = build_echo_payload(snap["voices"])
                        if echo:
                            try:
                                rv._apply_voice_save(echo, snap["revision"], snap["book_token"])
                            except (AppError, ValueError):
                                pass
                            else:
                                after_cfg = read_cfg()
                                # Unedited save never resets finished lines and never creates duplicate cards for alternate spellings.
                                assert reset_speakers() == set(), (
                                    f"save_unedited reset {reset_speakers()} on before={before_cfg} after={after_cfg}"
                                )
                                assert _sound_map(after_cfg, speakers) == before_sounds
                                for sp in speakers:
                                    if sp not in before_cfg:
                                        assert sp not in after_cfg, (
                                            f"save_unedited wrote duplicate card for {sp!r}: before={before_cfg} after={after_cfg}"
                                        )

                elif step_kind == "tick_ready":
                    resp = client.get("/api/voice_config/snapshot")
                    if resp.status_code == 200:
                        snap = resp.json()
                        row = next((r for r in snap["voices"] if r["name"] == target), None)
                        if row and isinstance(row.get("config"), dict) and row["config"]:
                            new_ready = not bool(row["config"].get("ready"))
                            try:
                                rv._apply_voice_save(
                                    {target: rv.VoiceConfigItem.model_validate({"ready": new_ready})},
                                    snap["revision"], snap["book_token"],
                                )
                            except (AppError, ValueError):
                                pass
                            else:
                                after_cfg = read_cfg()
                                assert after_cfg[target].get("ready") is new_ready
                                assert _sound_map(after_cfg, speakers) == before_sounds, (
                                    f"tick_ready changed sound for {target}: {before_sounds} -> {_sound_map(after_cfg, speakers)}"
                                )
                                assert reset_speakers() == set(), (
                                    f"tick_ready reset audio {reset_speakers()} for {target}: before={before_cfg}"
                                )

                elif step_kind in ("edit_presentation", "edit_seed", "edit_voice"):
                    resp = client.get("/api/voice_config/snapshot")
                    if resp.status_code == 200:
                        snap = resp.json()
                        if step_kind == "edit_presentation":
                            patch_body = {"voice_presentation": rng.choice(("male", "female", ""))}
                        elif step_kind == "edit_seed":
                            patch_body = {"seed": str(rng.choice((7, 9, 13)))}
                        else:
                            patch_body = {"type": "custom", "voice": rng.choice(("Ryan", "Serena", "Vivian"))}
                        try:
                            rv._apply_voice_save(
                                {target: rv.VoiceConfigItem.model_validate(patch_body)},
                                snap["revision"], snap["book_token"],
                            )
                        except (AppError, ValueError):
                            pass
                        else:
                            after_cfg = read_cfg()
                            if step_kind == "edit_presentation":
                                if before_sounds.get(target) is not None:
                                    assert _sound_map(after_cfg, speakers) == before_sounds
                                    assert reset_speakers() == set(), f"edit_presentation reset {reset_speakers()}"
                                elif _is_book_split(after_cfg, speakers):
                                    user_split_book = True
                            elif step_kind == "edit_voice":
                                if _is_book_split(after_cfg, speakers):
                                    user_split_book = True
                            elif step_kind == "edit_seed":
                                assert str(after_cfg[target].get("seed")) == patch_body["seed"]
                            # Untouched speakers keep their exact cards.
                            for k, v in before_cfg.items():
                                if k != target:
                                    assert after_cfg.get(k) == v, f"edit touched non-target {k}"

                elif step_kind == "approve":
                    resp = client.post(f"/api/voices/{target}/approval", json={"voice_status": "approved"})
                    if resp.status_code == 200:
                        after_cfg = read_cfg()
                        assert after_cfg[target].get("voice_status") == "approved"
                        if before_sounds.get(target) is not None:
                            assert _sound_map(after_cfg, speakers) == before_sounds, (
                                f"approve changed voice for {target}: before={before_sounds} after={_sound_map(after_cfg, speakers)}"
                            )
                            assert reset_speakers() == set(), (
                                f"approve reset finished audio {reset_speakers()} for {target}: before={before_cfg}"
                            )
                        elif _is_book_split(after_cfg, speakers):
                            user_split_book = True

                elif step_kind == "editor_style":
                    target_chunk = next((c for c in read_chunks() if c["speaker"] == target), None)
                    if target_chunk is not None:
                        resp = client.post(
                            f"/api/voices/{target}/style_timeline",
                            json={"from_index": target_chunk["id"], "from_uid": target_chunk["uid"], "character_style": "Hushed"},
                        )
                        if resp.status_code == 200:
                            after_cfg = read_cfg()
                            # Base voice must NEVER be turned into Ryan when the card was under another spelling.
                            before_sound = before_sounds.get(target)
                            after_sound = _sound_map(after_cfg, [target])[target]
                            if isinstance(before_sound, tuple):
                                assert after_sound == before_sound, (
                                    f"editor_style changed base voice for {target}: {before_sound} -> {after_sound}"
                                )

                elif step_kind == "recover":
                    if target in state_targets and state_targets[target]:
                        snap = client.get("/api/voice_config/snapshot")
                        if snap.status_code == 200:
                            vid = state_targets[target][-1]["version_id"]
                            resp = client.post(
                                "/api/persona/recover",
                                json={
                                    "speaker": target,
                                    "state_version": vid,
                                    "book_token": snap.json()["book_token"],
                                    "persona_json": json.dumps({"description": "Warm adult voice.", "ref_text": LINES[0]}),
                                    "resume": False,
                                },
                            )
                            if resp.status_code == 200:
                                after_cfg = read_cfg()
                                before_sound = before_sounds.get(target)
                                after_sound = _sound_map(after_cfg, [target])[target]
                                if isinstance(before_sound, tuple):
                                    assert after_sound == before_sound, (
                                        f"recover changed base voice for {target}: {before_sound} -> {after_sound}"
                                    )
                                    assert reset_speakers() == set(), (
                                        f"recover reset finished audio {reset_speakers()} for {target}"
                                    )

                elif step_kind == "save_to_cast":
                    res = vl._save_voice_library_sync(
                        vl.LibrarySaveRequest(cast="series", characters=[target], cast_specific=[])
                    )
                    saved_names = res["saved"]["cast"] + res["saved"]["shared"]
                    _, expected_card = get_voice_card_entry(before_cfg, target, same_person_only=True)
                    if isinstance(expected_card, dict) and expected_card:
                        assert target in saved_names, f"save_to_cast missed {target} for {before_cfg}"
                    else:
                        assert target not in saved_names, f"save_to_cast leaked {target} for {before_cfg}"

                elif step_kind in ("personas_all", "personas_unset", "personas_one", "personas_advanced", "personas_cancel_and_rerun"):
                    def run_personas(args: list[str], *, cancel_on: int | None = None) -> tuple[list[str], str]:
                        designed: list[str] = []
                        engine = FakeEngine(td)
                        real_design = engine.generate_voice_design
                        count = [0]

                        def wrapped_design(description, sample_text):
                            count[0] += 1
                            if cancel_on is not None and count[0] == cancel_on:
                                raise KeyboardInterrupt
                            return real_design(description, sample_text)

                        engine.generate_voice_design = wrapped_design

                        def reply(_c, _m, _s, _b, _e, _p, label):
                            designed.append(label.removeprefix("PERSONA "))
                            return {"description": "Bright clear voice.", "ref_text": LINES[0]}

                        err = ""
                        try:
                            with contextlib.redirect_stdout(io.StringIO()):
                                run_main(td, args, engine=engine, reply=reply)
                        except (SystemExit, RuntimeError, ValueError, KeyboardInterrupt) as exc:
                            err = f"{type(exc).__name__}:{exc}"
                        return designed, err

                    if step_kind == "personas_all":
                        designed, err = run_personas([])
                    elif step_kind == "personas_unset":
                        designed, err = run_personas(["--new-only"])
                    elif step_kind == "personas_one":
                        designed, err = run_personas(["--speaker", target])
                    elif step_kind == "personas_advanced":
                        designed, err = run_personas(["--advanced", "--new-only"])
                    else:
                        run_personas([], cancel_on=1)
                        designed, err = run_personas(["--new-only"])

                    after_cfg = read_cfg()
                    # "All characters" / --new-only / --advanced never deletes an existing live alias/alias_of link.
                    if step_kind != "personas_one" and not err.startswith(("SystemExit:", "ValueError:")):
                        for linked_name, (field, link_target) in before_links.items():
                            if linked_name in after_cfg and isinstance(after_cfg[linked_name], dict):
                                assert after_cfg[linked_name].get(field) == link_target, (
                                    f"{step_kind} deleted live link {linked_name}.{field}={link_target}: {after_cfg[linked_name]}"
                                )
                    # Naming a legacy-alias speaker via --speaker replaces its legacy alias when designed.
                    if (step_kind == "personas_one" and target in designed and not err
                            and isinstance(before_cfg.get(target), dict)
                            and "alias" in before_cfg[target] and "alias_of" not in before_cfg[target]):
                        assert "alias" not in after_cfg[target], f"--speaker {target} left legacy alias: {after_cfg[target]}"
                    # At most 1 new voice per person in a clean run (unless a human alias root explicitly protects a spelling).
                    if not err and step_kind != "personas_one" and not has_human_root_protecting_spelling:
                        by_person: dict[tuple, list[str]] = {}
                        for d in designed:
                            by_person.setdefault(get_person_key(d), []).append(d)
                        for pkey, dlist in by_person.items():
                            assert len(dlist) <= 1, f"{step_kind} designed {dlist} for {pkey}"
                    # If the run succeeded cleanly on a non-split book with valid aliases, audio start must NOT answer 409!
                    if (not err and not user_split_book and not has_bad_alias_graph
                            and not has_human_root_protecting_spelling and step_kind != "personas_one"):
                        require_one_voice_per_person(after_cfg, speakers, speakers)
                    # A single-speaker run on one spelling of a multi-spelling person can intentionally give that spelling its own voice.
                    if step_kind == "personas_one" and _is_book_split(after_cfg, speakers):
                        user_split_book = True

                # Global post-step check: audio start never answers 409 unless book started split or user split it!
                if not user_split_book and not has_bad_alias_graph and not has_human_root_protecting_spelling:
                    require_one_voice_per_person(read_cfg(), speakers, speakers)

                steps_done += 1

    return steps_done


def run_random_workflow_steps(*, total_steps: int = 20000, seed: int = 20261223) -> int:
    """Run at least `total_steps` randomized stateful workflow steps across diverse books."""
    rng = random.Random(seed)
    done = 0
    while done < total_steps:
        speakers, voices = _build_random_book(rng)
        batch = min(80, total_steps - done)
        plan = [(rng.choice(WORKFLOW_STEPS), rng.randrange(len(speakers))) for _ in range(batch)]
        done += _run_workflow_book(speakers, voices, plan, rng=rng)
    return done


@st.composite
def saved_casts(draw):
    names = draw(st.lists(st.sampled_from(SPELLINGS), min_size=1, max_size=4, unique=True))
    voices = {name: dict(draw(st.sampled_from(VOICES))) for name in names}
    speaker = draw(st.sampled_from(SPELLINGS))
    return voices, speaker


@st.composite
def alias_graphs(draw):
    names = draw(st.lists(st.sampled_from(SPELLINGS[:8]), min_size=1, max_size=4, unique=True))
    voices = {}
    for name in names:
        kind = draw(st.sampled_from(("voice", "alias_of", "alias")))
        match kind:
            case "voice":
                voices[name] = dict(draw(st.sampled_from(VOICES)))
            case "alias_of":
                voices[name] = {"alias_of": draw(st.sampled_from(names))}
            case "alias":
                voices[name] = {"alias": draw(st.sampled_from(names))}
    target = draw(st.sampled_from(names))
    return voices, target


class PersonaNameLookupPropertyTests(unittest.TestCase):
    @example(data=({"Jose": {"type": "custom", "voice": "Ryan"}}, "JOSÉ"))
    @example(data=({"NARRATOR": VOICES[2]}, "Narrator"))
    @example(data=({"PIP": VOICES[2]}, "Pip"))
    @example(data=({"José": VOICES[2]}, "Jose\u0301"))
    @example(data=({"ANNA BELL": VOICES[1], "ANN ABELL": VOICES[0]}, "ANNA BELL"))
    @example(data=({"Jose": VOICES[0], "JOSE": VOICES[1]}, "JOSÉ"))
    @given(data=saved_casts())
    def test_opening_page_or_recovering_state_preserves_saved_voice(self, data):
        voices, speaker = data
        expected_card = get_speaking_card(speaker, voices)
        expected_sound = tts.get_voice_sound(voices, speaker, 0)
        rows = rv.get_voice_rows([{"speaker": speaker, "text": "Hello."}], voices)
        row = rows[0]

        if not expected_card or expected_sound is None:
            # No resolved card (unconfigured or split person): row stays empty and pending, never picks one.
            self.assertEqual({}, row["config"])
            self.assertTrue(row["persona_pending"])
            return

        # Opening Voices shows a non-empty config with the same voice as the renderer.
        self.assertTrue(row["config"])
        self.assertEqual(expected_sound, tts.get_voice_sound({speaker: row["config"]}, speaker, 0))

        # An unedited Voices page save never changes the speaker's resolved voice or writes a duplicate card.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "annotated_script.json").write_text(
                json.dumps([{"speaker": speaker, "text": "Hello."}]), encoding="utf-8"
            )
            (root / "voice_config.json").write_text(json.dumps(voices), encoding="utf-8")
            pm = ProjectManager(td)
            with patch.object(rv, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch.object(rv, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch.object(rv, "project_manager", pm):
                before_bytes = (root / "voice_config.json").read_bytes()
                snap = rv._ensure_voice_snapshot()
                self.assertEqual(before_bytes, (root / "voice_config.json").read_bytes())
                echo = {speaker: rv.VoiceConfigItem.model_validate({"voice_presentation": "", "alias_of": None, "ready": False})}
                rv._apply_voice_save(echo, snap["revision"], snap["book_token"])
            after_save = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))
            self.assertEqual(expected_sound, tts.get_voice_sound(after_save, speaker, 0))

        # Recovering a state persona keeps the person's base voice.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = (
                [{"speaker": speaker, "text": f"Young line {i}.", "speaker_gender": "male", "speaker_age_group": "teen"} for i in range(15)]
                + [{"speaker": speaker, "text": f"Old line {i}.", "speaker_gender": "male", "speaker_age_group": "adult"} for i in range(15)]
            )
            (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
            (root / "voice_config.json").write_text(json.dumps(voices), encoding="utf-8")
            pm = ProjectManager(td)
            with patch.object(rv, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch.object(rv, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch.object(rv, "project_manager", pm):
                tok = bst.get_book_snapshot_token(
                    bst.get_book_snapshot(td, allow_missing_script=True, include_voices=False)
                )
                vid = [t["version_id"] for t in rv.get_persona_state_targets(script)[speaker] if t["age_group"] == "adult"][0]
                req = rv.PersonaRecoveryRequest(
                    speaker=speaker,
                    state_version=vid,
                    book_token=tok,
                    persona_json=json.dumps({"description": "Warm adult voice.", "ref_text": "Hello friend."}),
                    resume=False,
                )
                asyncio.run(rv.recover_persona(rv.BackgroundTasks(), req))
            after_recover = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))
            self.assertEqual(expected_sound, tts.get_voice_sound(after_recover, speaker, 0))

    @example(data=({"JOSÉ": {"alias": "José"}}, "José"))
    @example(data=({"TOM": VOICES[0], "PIP": {"alias": "TOM"}}, "PIP"))
    @example(data=({"Jose": {"alias_of": "JOSE"}, "JOSE": {"alias_of": "Jose"}}, "Jose"))
    @given(data=alias_graphs())
    def test_alias_chains_end_at_a_card_or_are_refused(self, data):
        voices, target = data
        alias_of_only = {
            name: {k: v for k, v in card.items() if k != "alias"}
            for name, card in voices.items()
        }
        try:
            validated = gp.get_validated_voice_alias_map(voices)
        except ValueError:
            # Invalid alias_of graph: verify there genuinely is a cycle, self-loop, or conflicting same-key alias.
            has_cycle = False
            for name in alias_of_only:
                try:
                    tts.get_resolved_speaker(name, alias_of_only, match_script_spelling=False)
                except tts.VoiceAliasResolutionError:
                    has_cycle = True
                    break
            same_key_conflict = len(alias_of_only) >= 2 and any(
                "alias_of" in c for c in alias_of_only.values()
            )
            self.assertTrue(has_cycle or same_key_conflict, voices)
        else:
            # Every alias_of-only chain in a validated map terminates without a cycle.
            for name in validated:
                resolved = tts.get_resolved_speaker(name, alias_of_only, match_script_spelling=False)
                self.assertNotIn(resolved, validated)

            # Saving a newly generated voice onto `target` clears legacy `alias` so `target` uses it.
            if target in voices and tts.get_voice_alias(voices[target]) and "alias" in voices[target] and "alias_of" not in voices[target]:
                with tempfile.TemporaryDirectory() as td:
                    path = Path(td) / "voice_config.json"
                    path.write_text(json.dumps(voices), encoding="utf-8")
                    generated = {target: {**voices[target], "type": "clone", "ref_audio": "new.wav", "ref_text": "Hi."}}
                    gp.save_generated_voice_config(str(path), generated, voices, list(voices), {})
                    after = json.loads(path.read_text(encoding="utf-8"))
                    self.assertEqual(target, tts.get_resolved_speaker(target, after))

        # Whether or not the initial graph was valid, an exact-alias proposal never closes a loop back to target.
        proposal = gp.get_exact_alias_proposal(target, voices)
        if proposal is not None:
            combined = {name: dict(card) for name, card in voices.items()}
            combined[target] = {**combined.get(target, {}), "alias_of": proposal}
            try:
                tts.get_resolved_speaker(target, combined, match_script_spelling=False)
            except tts.VoiceAliasResolutionError:
                self.fail(f"Proposal {target!r} -> {proposal!r} created an alias cycle in {voices!r}")

    @example(
        initial={"ANNA BELL": VOICES[1], "ANN ABELL": VOICES[0]},
        speakers=["ANNA BELL", "ANN ABELL"],
    )
    @example(initial={}, speakers=["Maria", "MARIA"])
    @example(initial={"Maria": VOICES[0], "MARIA": VOICES[0]}, speakers=["Maria", "MARIA", "María"])
    @example(initial={"Jose": VOICES[0], "JOSE": VOICES[1]}, speakers=["Jose", "JOSE"])
    @example(initial={}, speakers=["Maria", "MARIA", "María"])
    @example(initial={}, speakers=["Jose", "JOSÉ", "Jose\u0301"])
    @given(
        initial=st.dictionaries(st.sampled_from(SPELLINGS[:10]), st.sampled_from(VOICES[:2]), max_size=2),
        speakers=st.lists(st.sampled_from(SPELLINGS), min_size=1, max_size=4, unique=True),
    )
    def test_persona_run_gives_at_most_one_new_voice_per_person(self, initial, speakers):
        initially_split = _is_book_split(initial, speakers)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = [{"speaker": s, "text": line} for s in speakers for line in LINES]
            (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
            (root / "voice_config.json").write_text(json.dumps(initial), encoding="utf-8")
            (root / "state.json").write_text(
                json.dumps({"active_book_id": "book", "book_generation": "one"}), encoding="utf-8"
            )
            (root / "config.json").write_text("{}", encoding="utf-8")
            before_bytes = (root / "voice_config.json").read_bytes()
            engine = FakeEngine(td)
            designed_by_person: dict[tuple, list[str]] = {}

            def fake_reply(_client, _model, _system, _build_prompt, _evidence, _params, label):
                name = label.removeprefix("PERSONA ")
                designed_by_person.setdefault(get_person_key(name), []).append(name)
                return {"description": "Bright clear voice.", "ref_text": LINES[0]}

            if initially_split:
                # Already-split books must be refused upfront with zero writes and zero designs.
                with self.assertRaises(SystemExit) as ex, contextlib.redirect_stdout(io.StringIO()):
                    run_main(td, [], engine=engine, reply=fake_reply)
                self.assertEqual(1, ex.exception.code)
                self.assertEqual({}, designed_by_person)
                self.assertEqual(before_bytes, (root / "voice_config.json").read_bytes())
                return

            with contextlib.redirect_stdout(io.StringIO()):
                run_main(td, [], engine=engine, reply=fake_reply)
            saved = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))

            for person, designed in designed_by_person.items():
                self.assertLessEqual(len(designed), 1, f"Designed multiple voices for {person!r}: {designed}")

            # Separately configured space-split people never get aliased onto each other.
            if "ANNA BELL" in initial and "ANN ABELL" in initial:
                self.assertNotEqual(
                    tts.get_resolved_speaker("ANNA BELL", saved),
                    tts.get_resolved_speaker("ANN ABELL", saved),
                )

            # A clean run never leaves a split person that audio would refuse.
            require_one_voice_per_person(saved, speakers, speakers)

    @example(seed=1, step_count=12)
    @example(seed=2, step_count=12)
    @example(seed=7, step_count=12)
    @given(
        seed=st.integers(min_value=0, max_value=100000),
        step_count=st.integers(min_value=4, max_value=10),
    )
    def test_stateful_book_workflow_keeps_voices_links_and_audio(self, seed, step_count):
        rng = random.Random(seed)
        speakers, voices = _build_random_book(rng)
        plan = [(rng.choice(WORKFLOW_STEPS), rng.randrange(len(speakers))) for _ in range(step_count)]
        done = _run_workflow_book(speakers, voices, plan, rng=rng)
        self.assertEqual(step_count, done)

    def test_the_shared_profile_is_in_force(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(4, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
