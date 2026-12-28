"""A tripwire: no code may ask the voices of a book for an exact name and miss the card of another spelling (#3729).

The script says `ZOË`, and the saved card has the name `Zoe`. The voices of the book come as a dict that writes down each
place in the app that asks for `ZOË` itself. All buttons of the Voices tab, the cast routes and the persona runs go
over that book. Each place must be in `KNOWN_PLACES` with the reason why it may ask for the exact name. If this test
finds a new place, call `get_voice_card_entry` there. If a route for a `{speaker}` is new, add a request for it here.

`dict(voices)` and `{**voices}` make a plain dict, and nobody watches that one. Synthetic names only.
"""
import collections
import contextlib
import copy
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import core
import generate_personas as gp
from replaced_voice_lines import get_voice_card_entry
from routers import voice_library as vl, voices as rv
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from tests.test_property_voice_workflow import ALTO, Book, CLONE, PRESET, RUNS, take_step, TENOR
import tts
import utils
import voice_config_store

APP = Path(tts.__file__).parent
SPEAKER = "ZO\u00cb"
CARD = {**CLONE, "ready": True, "voice_presentation": "female", "versions": {"old": {**CLONE, "ref_audio": "designed_voices/old.wav"}},
        "candidates": [{**CLONE, "candidate_id": "one"}, {**TENOR, "candidate_id": "two"}], "active_candidate": "one",
        "style_timeline": [{"from_index": 1, "from_uid": "u1", "character_style": "Hushed"}]}
VOICES = {"Zoe": CARD, "Narrator": CARD, "Ben": PRESET, "Tom": {"alias_of": SPEAKER}}
SPEAKERS = [SPEAKER, "NARRATOR", "BEN"]
# The shared lookup itself may ask for the exact name first.
LOOKUPS = {"get_voice_config_key", "get_voice_card_entry", "get_speaking_name", "get_speaking_card", "get_resolved_speaker",
           "get_configured_narrator_spelling"}
# (file, function): (how many lines ask for an exact name, why they may)
KNOWN_PLACES = {
    ("elinalise_speaker_aliases.py", "has_old_link_to_a_voice"): (1, "only the card of the name itself can have an old link of the name"),
    ("elinalise_voice_config.py", "publish"): (2, "a new card has no states from before this run"),
    ("elinalise_advanced_personas.py", "run_advanced_persona_generation"): (1, "asks whether the card that the shared lookup found is that of the name"),
    ("elinalise_voice_config.py", "save_generated_voice_config"): (1, "compares one card before, during and after the run"),
    ("voice_library.py", "_require_undamaged_voices"): (1, "a damaged card of another spelling does not stop a cast"),
    ("rudeus_voice_save_preview.py", "build_single_voice_proposal"): (1, "refuses a damaged card that has the exact name"),
    ("rudeus_voice_save_preview.py", "apply_updates"): (1, "asks whether the card that the shared lookup found is that of the name"),
    # Two functions have this name. One of the lines refuses to clear a damaged timeline that another spelling has.
    ("rudeus_voice_mutations.py", "update"): (4, "asks whether the card that the shared lookup found is that of the name"),
    ("voices.py", "update"): (2, "asks whether the card that the shared lookup found is that of the name"),
}


class WatchedVoices(dict):
    places = collections.defaultdict(set)
    is_busy = False

    def _watch(self, name):
        if WatchedVoices.is_busy or not isinstance(name, str) or dict.__contains__(self, name):
            return
        WatchedVoices.is_busy = True
        try:
            if get_voice_card_entry(dict(self), name, same_person_only=True)[0] is None:
                return
            frame = sys._getframe(2)
            while frame and Path(frame.f_code.co_filename).parent not in (APP, APP / "routers"):
                frame = frame.f_back
            line = frame and frame.f_lineno
            while frame and frame.f_code.co_name.startswith("<"):  # Python 3.12 and later have no frame for a comprehension
                frame = frame.f_back
            if frame and frame.f_code.co_name not in LOOKUPS:
                self.places[Path(frame.f_code.co_filename).name, frame.f_code.co_name].add(line)
        finally:
            WatchedVoices.is_busy = False

    def get(self, name, default=None):
        self._watch(name)
        return super().get(name, default)

    def setdefault(self, name, default=None):
        self._watch(name)
        return super().setdefault(name, default)

    def pop(self, name, *default):
        self._watch(name)
        return super().pop(name, *default)

    def __contains__(self, name):
        self._watch(name)
        return super().__contains__(name)

    def __missing__(self, name):
        self._watch(name)
        raise KeyError(name)

    def copy(self):
        return WatchedVoices(self)

    def __deepcopy__(self, memo):
        return WatchedVoices({name: copy.deepcopy(card, memo) for name, card in self.items()})


def get_watched_reader(read):
    def read_watched(path, *arguments, **options):
        found = read(path, *arguments, **options)
        return WatchedVoices(found) if Path(path).name.endswith("voice_config.json") and type(found) is dict else found
    return read_watched


def get_watched_snapshot(read):
    def read_watched(*arguments, **options):
        found = read(*arguments, **options)
        return {**found, "voices": WatchedVoices(found["voices"])} if type(found.get("voices")) is dict else found
    return read_watched


ROW = "/api/voices/{speaker}"
LINE = {"from_index": 1, "from_uid": "u1"}
ROW_REQUESTS = {
    ("POST", f"{ROW}/versions"): {"version_id": "sick", "config": ALTO},
    ("DELETE", f"{ROW}/versions/{{version_id}}"): {},
    ("POST", f"{ROW}/versions/{{version_id}}/select"): {},
    ("POST", f"{ROW}/candidates"): {"candidate_id": "three", "config": ALTO},
    ("POST", f"{ROW}/candidates/{{candidate_id}}/select"): {},
    ("DELETE", f"{ROW}/candidates/{{candidate_id}}"): {},
    ("POST", f"{ROW}/candidates/{{candidate_id}}/favorite"): {"favorite": True},
    ("POST", f"{ROW}/style_timeline"): {**LINE, "character_style": "Bright"},
    ("DELETE", f"{ROW}/style_timeline/{{from_index}}"): {"from_uid": "u1"},
    ("GET", f"{ROW}/design_lines"): {},
    ("GET", f"{ROW}/state_timeline"): {},
    ("POST", f"{ROW}/version_timeline"): {"points": [{**LINE, "version_id": "old"}]},
    ("DELETE", f"{ROW}/version_timeline"): {"expected_timeline_revision": rv._get_version_timeline_revision(CARD)},
    ("POST", f"{ROW}/delivery_lines"): {"lines": [{**LINE, "clip": None}]},
    ("POST", f"{ROW}/delivery_clips/{{clip}}"): {"ref_audio": "designed_voices/a.wav", "ref_text": "Bring the lantern."},
    ("POST", f"{ROW}/delivery_clips/{{clip}}/preview"): {},
    ("POST", f"{ROW}/delivery_clips/{{clip}}/freeze"): {"preview_file": "a.wav"},
    ("DELETE", f"{ROW}/delivery_clips/{{clip}}"): {},
    ("POST", f"{ROW}/approval"): {"voice_status": "approved"},
    ("POST", f"{ROW}/persona-voice-audit"): {"suggestion_reason": "It fits."},
}
PATH_VALUES = {"version_id": "old", "candidate_id": "two", "from_index": 1, "clip": "whisper"}
# This book has no clip files, so these requests end with a refusal after the lookup.
REFUSED = {path for _, path in ROW_REQUESTS if "delivery_clips" in path}
CASTS = "/api/voice_library"


class ExactNameTripwireTests(unittest.TestCase):
    def setUp(self):
        for home, name, wrap in ((voice_config_store, "read_voice_config", get_watched_reader), (utils, "safe_load_json", get_watched_reader),
                                 (gp, "get_book_snapshot", get_watched_snapshot)):
            real = getattr(home, name)
            for module in [gp, *VOICE_ROUTE_MODULES] if home is gp else list(sys.modules.values()):
                if (getattr(module, "__dict__", None) or {}).get(name) is real:
                    watched = patch.object(module, name, wrap(real))
                    watched.start()
                    self.addCleanup(watched.stop)

    @contextlib.contextmanager
    def open_book(self):
        """-> the book and the state of the page that it shows"""
        count_lines, member = core._script_line_counts, {"name": "zoe", "config": ALTO}
        with tempfile.TemporaryDirectory(prefix="exact-name-") as folder, Book(folder, SPEAKERS, copy.deepcopy(VOICES)).patched() as book, \
                patch.object(vl, "_script_line_counts", lambda path=None: count_lines(path or str(book.root / "annotated_script.json"))), \
                patch_family(VOICE_ROUTE_MODULES, "_script_line_counts", lambda: count_lines(str(book.root / "annotated_script.json"))), \
                patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=[{**TENOR, "name": "Warm tenor"}]):
            book.write("chunks", book.finished)
            book.write("voice_library", {"favorites": [], "shared": {}, "casts": {"series": {"members": {"zoe": member}}}})
            yield book, book.open_page()

    def test_no_place_forgets_the_card_of_another_spelling(self):
        self.assertEqual(ROW_REQUESTS.keys(), {(method, route.path) for route in rv.router.routes for method in route.methods if ROW in route.path},
                         "Each route for a speaker needs a request in this test.")
        WatchedVoices.places.clear()
        for speaker in SPEAKERS[:2]:
            for (method, path), values in ROW_REQUESTS.items():
                with self.subTest(path, method=method, speaker=speaker), self.open_book() as (book, page):
                    values = {"book_token": page["book_token"], **values}
                    response = book.client.request(method, path.format(speaker=speaker, **PATH_VALUES), **{"json" if method == "POST" else "params": values})
                    self.assertEqual(path in REFUSED, not response.is_success, response.text)
            for step in ("open", "autosave", "echo", "cast", "voice", "link", "seed", "ready", "recover", *RUNS):
                with self.subTest(step, speaker=speaker), self.open_book() as (book, page):
                    *_, end = take_step(book, page, book.read(), step, speaker, random.Random(1))
                    self.assertEqual("", end)
            for path, values in (
                    (f"{CASTS}/match", {"name": "series"}), (f"{CASTS}/apply", {"cast": "series", "mapping": {speaker: "zoe"}}),
                    ("/api/narrator/strategy", {"strategy": "gender"}), ("/api/narrator/preview", {"strategy": "gender"}),
                    ("/api/voice_config/seed_unseeded", {}), ("/api/voice_config/single-voice-preview", {"source_speaker": speaker}),
                    ("/api/suggest_voices/apply", {"character": speaker, "suggestion": {"adapter_id": TENOR["adapter_id"]}, "clear_overrides": True})):
                with self.subTest(path, speaker=speaker), self.open_book() as (book, page):
                    response = book.client.post(path, json={"book_token": page["book_token"], "revision": page["revision"], **values})
                    self.assertTrue(response.is_success, response.text)
                    self.assertNotEqual([], response.json().get("applied"), "The request must reach the card of the speaker.")
        found = {place: len(lines) for place, lines in WatchedVoices.places.items()}
        self.assertEqual({place: count for place, (count, _reason) in KNOWN_PLACES.items()}, found, dict(WatchedVoices.places))


if __name__ == "__main__":
    unittest.main()
