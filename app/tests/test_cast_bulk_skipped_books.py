"""A cast goes only to the saved books that its review showed (#4227).

Match leaves out a book that it can't read. If that book can be read again before the user clicks Apply, nobody has
reviewed it. The tests send the real requests, and the page tests also run the real page code. All text is synthetic.
"""
import json
from pathlib import Path
import subprocess

from tests.frontend_source import build_frontend_js_dir
from tests.test_damaged_cast_and_books import HEALTHY, LibraryCase

CHANGED = "The cast or book changed. Reopen Apply cast before submitting these matches."
FIXTURE = Path(__file__).with_name("cast_bulk_skipped_books_fixture.js")


class SkippedBookTests(LibraryCase):
    def setUp(self):
        super().setUp()
        self.write_pools({"anna": {**HEALTHY, "name": "Anna"}})
        for name in ("one", "two"):
            self.save_book(name, {}, ["ANNA"])

    def match_books(self, *names):
        return self.get_answer("POST", "/api/voice_library/match_bulk", name="series", script_names=[*names])

    def apply_books(self, names, **body):
        return self.get_answer("POST", "/api/voice_library/apply_bulk", cast="series", mapping={"ANNA": "anna"},
                               script_names=[*names], **body)["results"]

    def run_page(self, books, match, apply):
        """-> the review and the result that the page shows, and what it sends to Apply."""
        page = subprocess.run(["node", str(FIXTURE), str(build_frontend_js_dir() / "app-core.js")],
                              input=json.dumps({"books": books, "match": match, "apply": apply}),
                              capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, page.returncode, page.stderr)
        return json.loads(page.stdout)

    def match_without_book_two(self):
        """Match while Book Two can't be read, and then restore it."""
        script = self.books / "two.json"
        readable = script.read_bytes()
        script.write_bytes(b"[{")
        match = self.match_books("one", "two")
        script.write_bytes(readable)
        self.assertEqual(1, match["book_count"])
        return match

    def test_the_page_applies_only_the_reviewed_book_and_still_names_the_other(self):
        before = self.saved_file("two").read_bytes()
        match = self.match_without_book_two()
        [warning] = match["warnings"]
        self.assertIn("Book 'two' was left out", warning)
        body = self.run_page(["one", "two"], match, {"results": []})["body"]
        self.assertEqual({"cast": "series", "mapping": {"ANNA": "anna"}, "script_names": ["one"], "book_tokens": match.get("book_tokens")}, body)
        self.assertEqual(["one"], [*body["book_tokens"]])
        reply = self.get_answer("POST", "/api/voice_library/apply_bulk", **body)
        self.assertEqual([("one", ["ANNA"])], [(row["name"], row["applied"]) for row in reply["results"]])
        self.assertEqual(before, self.saved_file("two").read_bytes())
        page = self.run_page(["one", "two"], match, reply)
        self.assertIn("1 selected book<", page["review"])
        self.assertIn("Applied to 1 book ", page["result"])
        for panel in (page["review"], page["result"]):
            self.assertEqual(1, panel.count(warning), panel)

    def test_a_review_of_every_book_shows_no_warning(self):
        match = self.match_books("one", "two")
        page = self.run_page(["one", "two"], match, {"results": self.apply_books(["one", "two"], book_tokens=match["book_tokens"])})
        self.assertEqual(["one", "two"], page["body"]["script_names"])
        self.assertIn("Applied to 2 books", page["result"])
        for panel in (page["review"], page["result"]):
            self.assertNotIn("alert-warning", panel)

    def test_the_page_shows_a_warning_as_text(self):
        page = self.run_page(["one"], {**self.match_books("one"), "warnings": ["<b>two</b>"]}, {"results": []})
        for panel in (page["review"], page["result"]):
            self.assertIn("&lt;b>two&lt;/b>", panel)

    def test_the_server_refuses_a_book_that_the_match_skipped(self):
        tokens = self.match_without_book_two()["book_tokens"]
        before = self.saved_file("two").read_bytes()
        one, two = self.apply_books(["one", "two"], book_tokens=tokens)
        self.assertEqual(["ANNA"], one["applied"])
        self.assertEqual({"name": "two", "applied": [], "count": 0, "error": CHANGED, "status_code": 409,
                          "message_key": "safety.voice.cast_changed_apply"}, two)
        self.assertEqual(before, self.saved_file("two").read_bytes())
        self.assertEqual([two, two], [*self.apply_books(["two"], book_tokens=tokens), *self.apply_books(["two"], book_tokens={})])
        self.assertEqual(["ANNA"], self.apply_books(["two"], book_tokens=self.match_books("two")["book_tokens"])[0]["applied"])  # a new match

    def test_the_server_refuses_a_book_with_other_characters_than_the_review_showed(self):
        self.save_book("two", {}, ["ANNA", "BEN"])
        tokens = self.match_books("one", "two")["book_tokens"]
        before = self.saved_file("two").read_bytes()
        for speakers, applied in ((["ANNA"], []), (["BEN"], []), (["ANNA", "BEN", "CARA"], []), (["BEN", "ANNA", "ANNA"], ["ANNA"])):  # the last has the same characters
            with self.subTest(speakers=speakers):
                self.save_book("two", {}, speakers)
                [row] = self.apply_books(["two"], book_tokens=tokens)
                self.assertEqual((applied, None if applied else CHANGED), (row["applied"], row.get("error")))
                self.assertEqual(not applied, before == self.saved_file("two").read_bytes())

    def test_a_request_without_tokens_works_as_before(self):
        self.match_without_book_two()
        for body in ({}, {"book_tokens": None}):
            self.assertEqual([["ANNA"], ["ANNA"]], [row["applied"] for row in self.apply_books(["one", "two"], **body)])
