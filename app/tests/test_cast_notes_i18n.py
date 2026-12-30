"""The notes of a cast are in the language of the page (#3748).

The server writes each note in English into `warnings`, and says in `warning_items` which note it is. The page has the
same sentences in every language. The tests send the real requests and run the real page code. All names are synthetic.
"""
from html import unescape
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from core import AppError
from routers import voice_library
from routers.voice_library import CAST_NOTES, CastNote
from tests.test_cast_apply_keeps_voices import BASS, TENOR
from tests.test_damaged_cast_and_books import HEALTHY, LibraryCase
from tests.test_voice_collisions import ERIC, RYAN
from voice_candidates import NARRATOR_SELECTIONS

FIXTURE = Path(__file__).with_name("cast_notes_fixture.js")
STATIC = Path(__file__).parent.parent / "static"
CATALOGS = {locale: json.loads((STATIC / f"i18n/ui.{locale}.json").read_text(encoding="utf-8"))
            for locale in ("en", "es-419", "ja", "zh-CN")}
VALUES = {"name": '"ANNA {other}"', "other": '"BEN"', "alias": '"BEN"', "version": '"old"', "kept": '"old (2)"', "cast": "series",
          "versions": '"old", "ill"', "names": '"ANNA", "BEN"', "members": '"Cleo"', "book": "one", "shown": "gender_age",
          "wanted": "chapter", "previous": "focus"}


def run_page(locale, **values):
    """-> what the page shows and sends in this language."""
    page = subprocess.run(["node", str(FIXTURE)], input=json.dumps({"locale": locale, **values}),
                          capture_output=True, text=True, encoding="utf-8", timeout=30)
    if page.returncode:
        raise AssertionError(page.stderr)
    return json.loads(page.stdout)


def translate(locale, item):
    """What a reader of this language must see: the sentence, and the labels and the reason in it."""
    catalog, values = CATALOGS[locale], dict(item["message_values"])
    for field in {"shown", "wanted", "previous"} & {*values}:
        values[field] = catalog["voices.narrator." + values[field].replace("_", "-")]
    if "reason" in values:
        key = values["reason"]["message_key"]
        values["reason"] = catalog[key].format(**values["reason"]["message_values"]) if key else values["reason"]["detail"]
    return catalog[item["message_key"]].format(**values)


def get_answer(notes):
    return {"warnings": [*notes], "warning_items": voice_library.get_note_items(notes)}


def get_every_note():
    refusals = (AppError(409, "The saved script one.json is damaged or cannot be read. Restore it from a backup, then try again.",
                         key="error.voice.cast_script_damaged", values={"file": "one.json"}),
                HTTPException(400, "A sentence without a key."))
    for key, english in CAST_NOTES.items():
        values = {field: value for field, value in VALUES.items() if f"{{{field}}}" in english}
        for refusal in refusals if "{reason}" in english else [None]:
            yield CastNote(key, **values, **({"reason": refusal} if refusal else {}))


class SentenceTests(unittest.TestCase):
    def test_the_server_and_the_page_have_the_same_sentences(self):
        for locale, catalog in CATALOGS.items():
            self.assertEqual([*sorted(CAST_NOTES)], sorted(key for key in catalog if key.startswith("voice.cast.note.")), locale)
        self.assertEqual(CAST_NOTES, {key: CATALOGS["en"][key] for key in CAST_NOTES})
        self.assertEqual(NARRATOR_SELECTIONS, {key: CATALOGS["en"]["voices.narrator." + key.replace("_", "-")]
                                               for key in NARRATOR_SELECTIONS})

    def test_the_page_shows_every_note_in_its_language(self):
        notes = [*get_every_note()]
        self.assertEqual(len(CAST_NOTES) + 2, len(notes))
        for locale in CATALOGS:
            with self.subTest(locale):
                expected = [translate(locale, note.item) for note in notes]
                self.assertEqual(expected, run_page(locale, notes=get_answer(notes))["notes"])
                self.assertEqual(locale == "en", expected == notes)

    def test_every_narrator_selection_has_its_label(self):
        notes = [CastNote("voice.cast.note.selection_changed", name='"NARRATOR"', shown=key, previous="global")
                 for key in NARRATOR_SELECTIONS]
        self.assertEqual([translate("ja", note.item) for note in notes], run_page("ja", notes=get_answer(notes))["notes"])

    def test_a_note_that_the_page_does_not_know_stays_in_english(self):
        note = CastNote("voice.cast.note.states_stay", names='"ANNA"')
        newer = {"detail": "A newer note.", "message_key": "voice.cast.note.newer", "message_values": {}}
        odd = {**note.item, "message_values": {"names": '"ANNA"', "shown": "a newer selection"}}
        for label, answer, expected in (
                ("a newer note", {"warnings": ["A newer note."], "warning_items": [newer]}, ["A newer note."]),
                ("a server without items", {"warnings": [str(note)]}, [str(note)]),
                ("an item of another note", {"warnings": ["Other.", str(note)], "warning_items": [note.item]}, ["Other.", str(note)]),
                ("a newer selection", {"warnings": [str(note)], "warning_items": [odd]}, [translate("ja", note.item)]),
                ("no notes", {}, [])):
            with self.subTest(label):
                self.assertEqual(expected, run_page("ja", notes=answer)["notes"])


class AnswerTests(LibraryCase):
    def test_a_reason_without_a_key_keeps_its_sentence(self):
        note = CastNote("voice.cast.note.labels_failed", cast="series", reason=HTTPException(400, "A plain sentence."))
        self.assertEqual({"cast": "series", "reason": {"detail": "A plain sentence.", "message_key": None, "message_values": {}}},
                         note.item["message_values"])

    def check_items(self, answer, *keys):
        self.assertEqual([f"voice.cast.note.{key}" for key in keys], [item["message_key"] for item in answer["warning_items"]])
        self.assertEqual(answer["warnings"], [item["detail"] for item in answer["warning_items"]])
        self.assertEqual(answer["warnings"], [translate("en", item) for item in answer["warning_items"]])

    def test_each_answer_names_its_notes(self):
        self.write_pools({"anna": {**HEALTHY, "name": "Anna"}, "cleo": "x"})
        book = {"ANNA": {**ERIC, "alias_of": "BEN"}, "BEN": BASS}
        self.write_book(book, ["ANNA", "BEN"])
        self.save_book("one", book, ["ANNA", "BEN"])
        (self.books / "two.json").write_bytes(b"[{")
        match = self.get_answer("POST", "/api/voice_library/match", name="series")
        self.check_items(match, "members_damaged")
        many = self.get_answer("POST", "/api/voice_library/match_bulk", name="series", script_names=["one", "two", "gone", "a\u200bb"])
        self.check_items(many, *["book_left_out"] * 3, "members_damaged")
        self.assertEqual([("two", "error.voice.cast_script_damaged"), ("gone", "error.voice.cast_script_missing"),
                          ("a\u200bb", "error.voice.cast_book_file_name")],
                         [(item["message_values"]["book"], item["message_values"]["reason"]["message_key"])
                          for item in many["warning_items"][:3]])
        self.assertEqual({"file": "two.json"}, many["warning_items"][0]["message_values"]["reason"]["message_values"])
        body = {"cast": "series", "mapping": {"ANNA": "anna"}}
        with patch.object(voice_library, "_remember_applied_labels", side_effect=TimeoutError("busy")):
            one = self.get_answer("POST", "/api/voice_library/apply", **body, book_token=match["book_token"])
            rows = self.get_answer("POST", "/api/voice_library/apply_bulk", **body, script_names=["one", "gone"])
        self.assertEqual(["series"] * 4, [answer["cast"] for answer in (match, many, one, rows)])
        for answer in (one, rows, rows["results"][0]):
            self.check_items(answer, "alias_ended", "labels_busy")
        self.assertEqual({"name": "gone", "applied": [], "count": 0, "error": "Saved script not found", "status_code": 404,
                          "message_key": "error.voice.cast_script_missing"}, rows["results"][1])
        # The Casting page shows both answers in its language.
        for locale in ("en", "zh-CN"):
            with self.subTest(locale):
                page = run_page(locale, match={**match, "proposals": [{"character": "ANNA", "match": {"key": "anna", "exact": True}}]},
                                apply=one)
                self.assertEqual(([translate(locale, item) for item in match["warning_items"]],
                                  [translate(locale, item) for item in one["warning_items"]]), (page["review"], page["result"]))
        # The Voices tab too. After a save to saved books it shows the notes of each book, and those of the review again.
        proposals = [{"character": "ANNA", "line_count": 1, "match": {"key": "anna", "exact": True}}]
        for locale in CATALOGS:
            with self.subTest(locale, tab="voices"):
                answers = {"match": {**match, "proposals": proposals}, "apply": one, "apply_bulk": rows,
                           "match_bulk": {**many, "proposals": proposals}}
                shown = run_page(locale, tab=answers)["tab"]
                expected = {name: [translate(locale, item) for item in answer["warning_items"]] for name, answer in (
                    ("match", match), ("apply", one), ("match_bulk", many), ("apply_bulk", rows["results"][0]))}
                # A toast has the notes if the user left the review during the save (#4593, #4656).
                toasts = [message.split("\n")[1:] for _, message in run_page(locale, tab=answers, leave=True)["toasts"]]
                reason = CATALOGS[locale]["speaker_review.source.missing"]
                self.assertEqual([expected["apply"], [reason.format(label="one", reason=note) for note in expected["apply_bulk"]]],
                                 [toasts[0], toasts[1][:-1]])
                expected["apply_bulk"] += expected["match_bulk"]
                self.assertEqual(expected, {name: [*map(unescape, notes)] for name, notes in shown.items()})

    def test_the_labels_warning_says_why(self):
        self.write_pools({"anna": {**HEALTHY, "name": "Anna"}})
        self.save_book("one", {}, ["ANNA"])
        for error, key, reason in ((OSError(28, "private"), "labels_failed", "error.voice.disk_full"),
                                   (RuntimeError("private"), "labels_failed_log", None)):
            with self.subTest(key), patch.object(voice_library, "_remember_applied_labels", side_effect=error), \
                    self.assertLogs(voice_library.logger, "WARNING"):
                answer = self.get_answer("POST", "/api/voice_library/apply_bulk", cast="series", mapping={"ANNA": "anna"},
                                         script_names=["one"])
                self.check_items(answer, key)
                values = answer["warning_items"][0]["message_values"]
                self.assertEqual(("series", reason), (values["cast"], values.get("reason", {}).get("message_key")))
                self.assertNotIn("private", json.dumps(answer))

    def test_an_answer_without_notes_has_an_empty_list(self):
        self.write_pools({"anna": {**HEALTHY, "name": "Anna", "config": TENOR}})
        self.write_book({"ANNA": RYAN}, ["ANNA"])
        self.save_book("one", {"ANNA": RYAN}, ["ANNA"])
        match = self.get_answer("POST", "/api/voice_library/match", name="series")
        body = {"cast": "series", "mapping": {"ANNA": "anna"}}
        for answer in (match, self.get_answer("POST", "/api/voice_library/match_bulk", name="series", script_names=["one"]),
                       self.get_answer("POST", "/api/voice_library/apply", **body, book_token=match["book_token"]),
                       self.get_answer("POST", "/api/voice_library/apply_bulk", **body, script_names=["one"])):
            self.check_items(answer)


if __name__ == "__main__":
    unittest.main()
