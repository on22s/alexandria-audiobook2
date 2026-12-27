"""Property test: loading and saving any list of cards without an edit keeps the file identical.

Covers valid and damaged cards across all voice types, non-male/female built-in
LoRA labels (#3681), and damaged card metadata (#3866) through the real
app-core.js card renderer/collector and the real /api/voice_config/save route.
All names and lines are synthetic.
"""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

from project import ProjectManager
from routers import voices
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from tests import hypothesis_profile
from tests.frontend_source import build_frontend_js_dir

APP_DIR = Path(__file__).resolve().parent.parent
CORE_JS = (build_frontend_js_dir() / 'app-core.js')
PAGE_FIXTURE = Path(__file__).resolve().with_name("voice_card_page_save_fixture.js")

BUILTIN_MODELS = [
    {"id": "builtin_m", "name": "Male Builtin", "gender": "male", "builtin": True, "downloaded": True,
     "adapter_path": "builtin_lora/builtin_m", "description": "Deep."},
    {"id": "builtin_f", "name": "Female Builtin", "gender": "female", "builtin": True, "downloaded": True,
     "adapter_path": "builtin_lora/builtin_f", "description": "Bright."},
    {"id": "builtin_u", "name": "Unknown Builtin", "gender": "unknown", "builtin": True, "downloaded": True,
     "adapter_path": "builtin_lora/builtin_u", "description": "Neutral."},
    {"id": "builtin_nb", "name": "Nonbinary Builtin", "gender": "nonbinary", "builtin": True, "downloaded": True,
     "adapter_path": "builtin_lora/builtin_nb", "description": "Warm."},
    {"id": "builtin_none", "name": "Unlabelled Builtin", "builtin": True, "downloaded": True,
     "adapter_path": "builtin_lora/builtin_none", "description": "Plain."},
    {"id": "warm_tenor", "name": "Warm Tenor", "description": "Trained."},
]

SAFE_TEXT = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "Zs"), min_codepoint=32, max_codepoint=126),
    min_size=0, max_size=24,
).map(lambda value: value.strip())

VALID_SEEDS = st.one_of(st.just("-1"), st.just(-1), st.integers(min_value=0, max_value=999),
                        st.integers(min_value=0, max_value=999).map(str))

DAMAGED_METADATA = st.one_of(
    st.just({}),
    st.just({"candidates": 5}),
    st.just({"candidates": 0}),
    st.just({"candidates": False}),
    st.just({"candidates": True}),
    st.just({"candidates": ""}),
    st.just({"candidates": "corrupt"}),
    st.just({"candidates": {"one": 1}}),
    st.just({"candidates": None}),
    st.just({"candidates": [None]}),
    st.just({"candidates": [5, "x"]}),
    st.just({"candidates": [{"candidate_id": "c1", "type": "custom", "voice": "Ryan"}]}),
    st.just({"adapter_generation_sha256": "not-a-hex-pin"}),
    st.just({"persona_status": 5}),
    st.just({"voice_status": None}),
    st.just({"active_candidate": 42}),
    st.just({"age_group": ["adult"]}),
)


@st.composite
def voice_card_strategy(draw):
    kind = draw(st.sampled_from(["custom", "clone", "lora", "builtin_lora", "design"]))
    seed = draw(VALID_SEEDS)
    if kind == "custom":
        card = {
            "type": "custom",
            "voice": draw(st.sampled_from(["Aiden", "Ryan", "Serena", "Vivian"])),
            "character_style": draw(SAFE_TEXT),
            "seed": seed,
        }
    elif kind == "clone":
        card = {
            "type": "clone",
            "ref_audio": "designed_voices/sample.wav",
            "ref_text": draw(SAFE_TEXT) or "Hello there.",
            "description": draw(SAFE_TEXT),
            "seed": seed,
        }
    elif kind == "lora":
        card = {
            "type": "lora",
            "adapter_id": "warm_tenor",
            "adapter_path": "lora_models/warm_tenor",
            "character_style": draw(SAFE_TEXT),
            "seed": seed,
        }
    elif kind == "builtin_lora":
        model = draw(st.sampled_from(BUILTIN_MODELS[:5]))
        card = {
            "type": "builtin_lora",
            "adapter_id": model["id"],
            "adapter_path": model["adapter_path"],
            "character_style": draw(SAFE_TEXT),
            "seed": seed,
        }
    else:
        card = {
            "type": "design",
            "description": draw(SAFE_TEXT) or "Calm narrator.",
            "seed": seed,
        }
    if draw(st.booleans()):
        card["ready"] = draw(st.booleans())
    if draw(st.booleans()):
        card["voice_presentation"] = draw(SAFE_TEXT)
    extra = draw(DAMAGED_METADATA)
    card.update(extra)
    return card


VOICE_BOOK_STRATEGY = st.dictionaries(
    keys=st.sampled_from(["ANNA", "BOB", "CARL", "DORA"]),
    values=voice_card_strategy(),
    min_size=1, max_size=4,
)

# (control, field in the file, what is chosen on the card)
DETAIL_EDITS = [("alias-select", "alias_of", "BOB"), ("alias-select", "alias_of", ""),
                ("voice-presentation", "voice_presentation", "Warm"), ("voice-presentation", "voice_presentation", ""),
                ("voice-ready", "ready", [""]), ("voice-ready", "ready", []),
                ("voice-select", "voice", "Serena"), ("voice-select", "voice", "Ryan"),
                ("character-style", "character_style", "Calm"), ("character-style", "character_style", "")]


class UneditedVoicesSavePropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(
            __import__(__name__, fromlist=["*"])
        )
        self.assertTrue(configured)
        for name, value in configured.items():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, value, name)

    @given(cards=VOICE_BOOK_STRATEGY)
    @example(cards={
        "ANNA": {"type": "custom", "voice": "Ryan", "character_style": "", "seed": "-1", "candidates": 5},
        "BOB": {"type": "custom", "voice": "Serena", "character_style": "", "seed": "-1"},
    })
    @example(cards={
        "ANNA": {"type": "builtin_lora", "adapter_id": "builtin_u", "adapter_path": "builtin_lora/builtin_u", "seed": "-1"},
    })
    @example(cards={
        "ANNA": {"type": "builtin_lora", "adapter_id": "builtin_none", "adapter_path": "builtin_lora/builtin_none", "seed": "-1"},
        "BOB": {"type": "custom", "voice": "Ryan", "character_style": "", "seed": "-1", "candidates": "bad"},
    })
    def test_loading_and_saving_without_edits_returns_exact_same_file(self, cards):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = [{"speaker": name, "text": f"{name} speaks here."} for name in cards]
            (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
            config_path = root / "voice_config.json"
            config_path.write_text(json.dumps(cards, indent=2) + "\n", encoding="utf-8")
            before_bytes = config_path.read_bytes()

            app = FastAPI()
            app.include_router(voices.router)
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(config_path)), \
                 patch_family(VOICE_ROUTE_MODULES, "project_manager", ProjectManager(td)), \
                 TestClient(app) as client:
                snapshot = client.get("/api/voice_config/snapshot")
                self.assertEqual(200, snapshot.status_code, snapshot.text)
                snap = snapshot.json()
                page = subprocess.run(
                    ["node", str(PAGE_FIXTURE), str(CORE_JS)],
                    input=json.dumps({
                        "voices": snap["voices"],
                        "models": BUILTIN_MODELS,
                        "steps": [{}],
                        "switched": False,
                    }),
                    capture_output=True, text=True, encoding="utf-8", timeout=60,
                )
                self.assertEqual(0, page.returncode, page.stderr)
                payload = json.loads(page.stdout)[0]
                saved = client.post("/api/voice_config/save", json={
                    "voices": payload, "revision": snap["revision"], "book_token": snap["book_token"],
                })
                self.assertEqual(200, saved.status_code, saved.text)
                self.assertEqual(before_bytes, config_path.read_bytes())

    @given(edits=st.lists(st.sampled_from(DETAIL_EDITS), min_size=1, max_size=5))
    @example(edits=[("alias-select", "alias_of", "BOB"), ("alias-select", "alias_of", "")])
    @example(edits=[("voice-ready", "ready", [""]), ("voice-ready", "ready", [])])
    @example(edits=[("voice-presentation", "voice_presentation", "Warm"), ("voice-presentation", "voice_presentation", "")])
    def test_the_file_holds_what_the_card_shows_after_any_saved_edits(self, edits):
        """The page is not redrawn between the saves, so an undone edit has to be saved too."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            card = {"type": "custom", "voice": "Ryan", "seed": 7}
            (root / "annotated_script.json").write_text(json.dumps([{"speaker": name, "text": "Hello."} for name in ("ANNA", "BOB")]))
            config_path = root / "voice_config.json"
            config_path.write_text(json.dumps({"ANNA": card, "BOB": card}))
            app = FastAPI()
            app.include_router(voices.router)
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(config_path)), \
                 patch_family(VOICE_ROUTE_MODULES, "project_manager", ProjectManager(td)), \
                 TestClient(app) as client:
                snap = client.get("/api/voice_config/snapshot").json()
                page = subprocess.run(
                    ["node", str(PAGE_FIXTURE), str(CORE_JS)],
                    input=json.dumps({"voices": snap["voices"], "models": [], "switched": False,
                                      "steps": [{"ANNA": {control: value}} for control, _key, value in edits]}),
                    capture_output=True, text=True, encoding="utf-8", timeout=60)
                self.assertEqual(0, page.returncode, page.stderr)
                revision = snap["revision"]
                for payload in json.loads(page.stdout):
                    saved = client.post("/api/voice_config/save", json={
                        "voices": payload, "revision": revision, "book_token": snap["book_token"]})
                    self.assertEqual(200, saved.status_code, saved.text)
                    revision = saved.json()["revision"]
            stored = json.loads(config_path.read_text())["ANNA"]
            for key, value in {key: value for _control, key, value in edits}.items():
                self.assertEqual(value or None, ([""] if key == "ready" else stored[key]) if stored.get(key) else None, key)


if __name__ == "__main__":
    unittest.main()
