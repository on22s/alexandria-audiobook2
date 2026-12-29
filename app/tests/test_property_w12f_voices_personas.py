"""Property tests for Wave 12F voices and personas fixes (#4500, #4507, #4513).

1. #4500: Ensemble drift voice grouping and scope voice plans preserve member card multiplicity,
   matching `ProjectManager.get_chunk_voice_inputs` for any member alias assignment.
2. #4507: Applying a LoRA voice suggestion via `/api/suggest_voices/apply` clears any stale
   legacy `default_style` and never leaks it into `tts.get_lora_served_instruct`.
3. #4513: Shared-version filtering (`get_shared_versions`, `get_card_with_shared_versions`,
   `StatePublisher`, and `recover_persona`) always strips idle `persona_state` versions while
   keeping manual, active, and timeline-referenced versions on non-interned version IDs.

Synthetic names and lines only. Deterministic and bounded via `tests/hypothesis_profile.py`.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest

from hypothesis import example, given, strategies as st

import book_state_transaction as bst
from elinalise_voice_config import get_card_with_shared_versions, get_shared_versions
from project import ProjectManager
from project_scope_voices import get_chunk_voice_inputs, get_scope_voice_plan
from routers import voices as rv
from tests import hypothesis_profile
from tests.refactor_patch_helpers import patch_family
from tests.test_voices_apply_and_personas import _suggestion_fixture
from tests.voice_route_family import VOICE_ROUTE_MODULES
import tts
from utils import atomic_json_write
import voice_drift

BASE_MEMBERS = ("ANNA", "CARL", "DORA")
SLOT_NAMES = ("M0", "M1", "M2", "M3")
LORA_CARD = {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": 7}
MANUAL_CARD = {"type": "custom", "voice": "Vivian"}
STATE_IDS = ("state_alpha_01", "state_beta_02", "state_gamma_03")


class W12FVoicesPersonasPropertyTests(unittest.TestCase):
    @example(
        assign_a=("ANNA", "ANNA", "CARL"),
        assign_b=("ANNA", "CARL", "CARL"),
    )
    @example(
        assign_a=("ANNA", "CARL", "DORA"),
        assign_b=("DORA", "ANNA", "CARL"),
    )
    @given(
        assign_a=st.lists(st.sampled_from(BASE_MEMBERS), min_size=2, max_size=4).map(tuple),
        assign_b=st.lists(st.sampled_from(BASE_MEMBERS), min_size=2, max_size=4).map(tuple),
    )
    def test_ensemble_member_multiplicity_matches_manager_in_drift_and_scope(self, assign_a, assign_b):
        slot_count = min(len(assign_a), len(assign_b))
        assign_a, assign_b = assign_a[:slot_count], assign_b[:slot_count]
        members = list(SLOT_NAMES[:slot_count])
        voices = {
            "CROWD": {"type": "ensemble", "members": members},
            "ANNA": {"type": "custom", "voice": "Ryan"},
            "CARL": {"type": "custom", "voice": "Serena"},
            "DORA": {"type": "custom", "voice": "Aiden"},
        }
        for slot, target_a, target_b in zip(members, assign_a, assign_b, strict=True):
            voices[slot] = {
                "alias_of": target_a,
                "versions": {"line_1": {"alias_of": target_b}},
                "version_timeline": [{"from_index": 1, "version_id": "line_1"}],
            }
        chunks = [
            {"id": 0, "uid": "u0", "speaker": "CROWD", "text": "Synthetic line 0.", "status": "done", "audio_path": "a0.wav"},
            {"id": 1, "uid": "u1", "speaker": "CROWD", "text": "Synthetic line 1.", "status": "done", "audio_path": "a1.wav"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            manager = ProjectManager(tmp)
            for idx, row in enumerate(chunks):
                self.assertEqual(
                    manager.get_chunk_voice_inputs(voices, row, idx),
                    get_chunk_voice_inputs(voices, row, idx),
                )
        groups, keys = voice_drift.get_drift_voice_groups(chunks, voices)
        same_multiset = sorted(assign_a) == sorted(assign_b)
        self.assertEqual(same_multiset, keys[0] == keys[1])
        self.assertEqual(1 if same_multiset else 2, len(groups))

        plan = get_scope_voice_plan(voices, chunks, 1)
        effective_crowd = plan["retained"][0]["effective_voices"]["CROWD"]
        if len(set(assign_b)) < len(assign_b):
            self.assertEqual(sorted(assign_b), effective_crowd.get("member_cards"))
        else:
            self.assertNotIn("member_cards", effective_crowd)

    @example(prior_type="custom", legacy_style="Legacy gruff", new_style="", adapter_type="lora")
    @example(prior_type="clone", legacy_style="Old clone", new_style=" ", adapter_type="builtin_lora")
    @example(prior_type="lora", legacy_style="Hidden", new_style="Calm", adapter_type="lora")
    @given(
        prior_type=st.sampled_from(("custom", "clone", "lora", "builtin_lora", "")),
        legacy_style=st.text(alphabet="abcXYZ -", min_size=1, max_size=16).filter(str.strip),
        new_style=st.text(alphabet="abcXYZ ", max_size=16),
        adapter_type=st.sampled_from(("lora", "builtin_lora")),
    )
    def test_suggest_apply_never_leaks_legacy_default_style_into_served_lora_instruct(
        self, prior_type, legacy_style, new_style, adapter_type
    ):
        prior_card = {"default_style": legacy_style}
        if prior_type == "custom":
            prior_card.update({"type": "custom", "voice": "Ryan"})
        elif prior_type == "clone":
            prior_card.update({"type": "clone", "ref_audio": "designed_voices/ref.wav", "ref_text": "Hi."})
        elif prior_type in ("lora", "builtin_lora"):
            prior_card.update({
                "type": prior_type,
                "adapter_id": "old_adapter",
                "adapter_path": f"{'builtin_lora' if prior_type == 'builtin_lora' else 'lora_models'}/old_adapter",
            })
        else:
            prior_card["voice"] = "Ryan"

        catalog = [{"adapter_id": "warm_alto", "name": "Warm Alto", "type": adapter_type}]
        with _suggestion_fixture() as (root, client), \
             patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=catalog):
            cfg_path = root / "voice_config.json"
            atomic_json_write({"Hero": prior_card}, str(cfg_path))
            res = client.post("/api/suggest_voices/apply", json={
                "character": "Hero",
                "suggestion": {
                    "adapter_id": "warm_alto",
                    "book_id": "active-book",
                    "character_style": new_style,
                },
            })
            self.assertEqual(200, res.status_code, res.text)
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))["Hero"]
            self.assertEqual("", saved.get("default_style"))
            self.assertEqual(
                f"Line {new_style.strip()}".strip(),
                tts.get_lora_served_instruct(saved, "Line"),
            )

    @example(active=None, timeline=[])
    @example(active="state_alpha_01", timeline=[("state_beta_02", True)])
    @given(
        active=st.sampled_from((None, *STATE_IDS)),
        timeline=st.lists(st.tuples(st.sampled_from(STATE_IDS), st.booleans()), max_size=4),
    )
    def test_recover_persona_and_shared_helper_strip_only_idle_persona_states(self, active, timeline):
        # Construct fresh non-interned active string to guard against identity (`is`) bugs.
        fresh_active = "".join(list(active)) if active is not None else None
        versions = {
            "manual_keep": MANUAL_CARD,
            **{
                sid: {"persona_state": {"speaker": "Amelie", "version_id": sid}, "type": "custom", "voice": "Serena"}
                for sid in STATE_IDS
            },
        }
        source = {
            **LORA_CARD,
            "versions": versions,
            "active_version": fresh_active,
            "version_timeline": [
                {"from_index": i, "version_id": f"delivery:whisper:{sid}" if is_clip else sid}
                for i, (sid, is_clip) in enumerate(timeline)
            ],
        }
        expected_keys = {"manual_keep", *(({active} if active is not None else set())), *(sid for sid, _ in timeline)}
        self.assertEqual(expected_keys, set(get_shared_versions(source)))
        self.assertEqual(expected_keys, set(get_card_with_shared_versions(source)["versions"]))

        speaker = "AMELIE\u0301"
        script = (
            [{"speaker": speaker, "text": f"Young line {i}.", "speaker_gender": "female", "speaker_age_group": "teen"} for i in range(15)]
            + [{"speaker": speaker, "text": f"Old line {i}.", "speaker_gender": "female", "speaker_age_group": "adult"} for i in range(15)]
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
            (root / "voice_config.json").write_text(json.dumps({"Amelie": source}), encoding="utf-8")
            pm = ProjectManager(td)
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "project_manager", pm):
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
                res = asyncio.run(rv.recover_persona(rv.BackgroundTasks(), req))
                self.assertEqual("saved", res["status"])
            saved = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))
            self.assertEqual(expected_keys | {vid}, set(saved[speaker]["versions"]))
            self.assertEqual(source, saved["Amelie"])

    def test_the_shared_profile_is_in_force(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(3, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
