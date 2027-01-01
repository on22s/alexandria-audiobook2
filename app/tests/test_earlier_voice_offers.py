"""The old voice is on offer when a rebuilt cast list renames or separates a character (#3777).

A new script has new names, so the card of the old name has a voice and no lines. The cast list knows which characters
the old name belongs to. The tests send the real requests and run the real page code. All text is synthetic.
"""
import io
import itertools
import json
from pathlib import Path
import shutil
import tracemalloc
from unittest.mock import patch

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given
from hypothesis import strategies as st

import badigadi_artifacts
import badigadi_llm
from cast_list import get_cast_list_path
import generate_script
from paul_cast_parsing import (_ABSENT_NAME_REASON, _DESCRIPTION_JOIN_REASON, _GROUP_MERGE_DROPPED_REASON, _HELD_NAME_REASON,
                               _SEPARATE_SPEAKER_REASON, _SHARED_DESCRIPTION_REASON)
from routers import ruijerd_script_review, voice_library
from tests import test_incremental_cast as builds, test_voice_collisions as collisions
from tests.refactor_patch_helpers import patch_family
from tests.test_cast_apply_keeps_voices import BASS, TENOR, ApplyCase
from tests.test_cast_notes_i18n import CATALOGS, run_page
from tests.test_voice_collisions import ERIC, custom
from utils import atomic_json_write, character_voice_seed, file_lock

OFFERS = "/api/voice_library/earlier_voices"
PLAIN = custom("Aiden", seed="-1", alias_of=None)  # what the page saves for a character that nobody touched
OLD = {**TENOR, "description": "A dry old gardener.", "character_style": "slow", "seed": 7}
CHANGED = "error.voice.earlier_voice_changed"
YARD = "A MAN IN THE YARD"
DISPUTED = "more than one character claims it"
SEPARATED = (_SHARED_DESCRIPTION_REASON, _DESCRIPTION_JOIN_REASON, _GROUP_MERGE_DROPPED_REASON)


def get_seeded(name):
    """What the button for stable seeds makes of a card that nobody touched."""
    return {**PLAIN, "seed": character_voice_seed(name)}


def row(name, *aliases):
    return {"name": name, "aliases": [*aliases]}


def dropped(alias, name, reason=_SHARED_DESCRIPTION_REASON):
    return {"alias": alias, "name": name, "reason": reason}


class OfferCase(ApplyCase):
    def setUp(self):
        super().setUp()
        self.source = self.root / "book.txt"
        self.source.write_text("Synthetic text.", encoding="utf-8")
        state = json.loads((self.root / "state.json").read_text(encoding="utf-8"))
        atomic_json_write({**state, "input_file_path": str(self.source)}, str(self.root / "state.json"))

    def write_cast(self, *rows, dropped_aliases=(), **provenance):
        path = get_cast_list_path(str(self.source), str(self.root))
        (self.root / "cast_lists").mkdir(exist_ok=True)
        atomic_json_write({"cast": [*rows], "provenance": {"written": 1, "dropped_aliases": [*dropped_aliases], **provenance}}, path)
        return path

    def build_cast(self, text, *windows):
        """Run the real cast command on the source of the open book. Each window has the rows of one reply.
        If the builder then asks about two names, the model does not know."""
        parts = [f"Window {index}. {text}\n\n" for index in range(len(windows))]
        self.source.write_text("".join(parts), encoding="utf-8")
        path = Path(get_cast_list_path(str(self.source), str(self.root)))
        path.parent.mkdir(exist_ok=True)
        mode = ["--incremental", "--source-chars", str(len(parts[0]))] if len(windows) > 1 else ["--no-incremental"]
        output = io.StringIO()
        with patch_family((badigadi_artifacts, badigadi_llm, generate_script), "get_response_log_path",
                          return_value=str(self.root / "responses.log")):
            code = builds.IncrementalCastTests.run_main(self, self.source, path, builds.Client([*windows, []]),
                                                        *mode, "--no-strip-front-matter", output=output)
        self.assertEqual(0, code, output.getvalue())
        return json.loads(path.read_text(encoding="utf-8"))

    def edit_cast(self, *rows):
        """Save these rows with the cast editor."""
        self.replace(ruijerd_script_review, DATA_DIR=str(self.root))
        with collisions.api_client(ruijerd_script_review.router) as client:
            saved = client.post("/api/cast_list", json={"cast": [*rows]})
        self.assertEqual(200, saved.status_code, saved.text)

    def get_offers(self):
        with collisions.api_client(voice_library.router) as client:
            response = client.get(OFFERS)
        self.assertEqual(200, response.status_code, response.text)
        return response.json()

    def names(self):
        return [(offer["name"], offer["speakers"]) for offer in self.get_offers()["offers"]]

    def give(self, name, speaker, token=None):
        with collisions.api_client(voice_library.router) as client:
            return client.post(OFFERS + "/apply", json={
                "book_token": token or self.get_offers()["book_token"], "name": name, "speaker": speaker})


class OfferTests(OfferCase):
    def test_a_renamed_character_can_get_its_old_voice(self):
        self.write_cast(row("MR. HOLT", "THE GARDENER"), row("ANNA"))
        self.write_book({"ANNA": BASS, "THE GARDENER": OLD}, ["MR. HOLT", "ANNA"])
        self.assertEqual([{"name": "THE GARDENER", "speakers": ["MR. HOLT"], "persona": "A dry old gardener."}],
                         self.get_offers()["offers"])

    def test_a_card_of_somebody_else_does_not_count(self):
        """The name differs only by its space, but ANNA BELL is another person."""
        self.write_cast(row("ANN ABELL", "THE GARDENER"))
        self.write_book({"ANNA BELL": BASS, "THE GARDENER": OLD}, ["ANN ABELL"])
        self.assertEqual([("THE GARDENER", ["ANN ABELL"])], self.names())

    def test_both_characters_of_a_separated_row_can_get_the_voice(self):
        """The builder writes the label and the row that it left in either order."""
        for label, rows, gone in (
                ("the description keeps the card", [row("A MAN IN THE YARD"), row("TOM")], [dropped("TOM", "A MAN IN THE YARD")]),
                ("the name left the description", [row("TOM"), row("HARRY")],
                 [dropped("A MAN IN THE YARD", "TOM"), dropped("HARRY", "A MAN IN THE YARD")]),
                ("another name of the same row", [row("TOM", "TOMMY"), row("HARRY")],
                 [dropped("A MAN IN THE YARD", "TOMMY"), dropped("A MAN IN THE YARD", "HARRY")])):
            with self.subTest(label):
                self.write_cast(*rows, dropped_aliases=gone)
                speakers = [item["name"] for item in rows if item["name"] != "A MAN IN THE YARD"]
                self.write_book({"A MAN IN THE YARD": OLD}, [*speakers, speakers[-1]])
                self.assertEqual([("A MAN IN THE YARD", speakers[::-1])], self.names())  # the most lines come first
        self.write_book({"A MAN IN THE YARD": OLD, "TOM": BASS}, ["TOM", "HARRY"])  # TOM has a voice, but not this one
        self.assertEqual([("A MAN IN THE YARD", ["HARRY"])], self.names())

    def test_there_is_no_offer_without_a_reason(self):
        renamed = [row("MR. HOLT", "THE GARDENER"), row("ANNA")]
        for label, voices, speakers in (
                ("the old name still speaks", {"THE GARDENER": OLD}, ["MR. HOLT", "The Gardener"]),
                ("an alias makes the old card speak", {"THE GARDENER": OLD, "MR. HOLT": {**PLAIN, "alias_of": "THE GARDENER"}}, ["MR. HOLT"]),
                ("another character speaks with the old card", {"THE GARDENER": OLD, "ANNA": {**PLAIN, "alias_of": "THE GARDENER"}}, ["MR. HOLT", "ANNA"]),
                ("the new name has a voice", {"THE GARDENER": OLD, "MR. HOLT": BASS}, ["MR. HOLT"]),
                ("the new name has another preset", {"THE GARDENER": OLD, "MR. HOLT": ERIC}, ["MR. HOLT"]),
                ("the new name has a persona", {"THE GARDENER": OLD, "MR. HOLT": {**PLAIN, "description": "Calm."}}, ["MR. HOLT"]),
                ("nobody chose the old voice", {"THE GARDENER": PLAIN}, ["MR. HOLT"]),
                ("the old name has only the stable seed of the page", {"THE GARDENER": get_seeded("THE GARDENER")}, ["MR. HOLT"]),
                ("the old card speaks as somebody else", {"THE GARDENER": {**OLD, "alias_of": "ANNA"}}, ["MR. HOLT"]),
                ("the old card is damaged", {"THE GARDENER": {**OLD, "versions": 5}}, ["MR. HOLT"]),
                ("the new card is damaged", {"THE GARDENER": OLD, "MR. HOLT": {**PLAIN, "candidates": 5}}, ["MR. HOLT"]),
                ("the names have no connection", {"THE GARDENER": OLD}, ["ANNA"]),
                ("a name that the cast list does not have", {"THE POSTMAN": OLD}, ["MR. HOLT"])):
            with self.subTest(label):
                self.write_cast(*renamed)
                self.write_book(voices, speakers)
                self.assertEqual([], self.names())

    def test_the_first_preset_of_a_new_name_is_no_voice(self):
        self.write_cast(row("MR. HOLT", "THE GARDENER"))
        for card in ({}, PLAIN, get_seeded("MR. HOLT"), {**PLAIN, "candidates": [{**ERIC, "candidate_id": "mine"}]}):
            with self.subTest(card=card):
                self.write_book({"THE GARDENER": OLD, **({"MR. HOLT": card} if card else {})}, ["MR. HOLT"])
                self.assertEqual([("THE GARDENER", ["MR. HOLT"])], self.names())

    def test_a_book_without_a_readable_cast_list_has_no_offers(self):
        path = self.write_cast(row("MR. HOLT", "THE GARDENER"))
        self.write_book({"THE GARDENER": OLD}, ["MR. HOLT"])
        self.assertEqual(1, len(self.names()))
        deep = b'{"cast": [{"name": "MR. HOLT", "aliases": ["THE GARDENER"]}], "x": ' + b"[" * 70 + b"]" * 70 + b"}"
        for content, error in ((b"[{", "ValueError"), (b'{"cast": []}', "ValueError"), (b'{"cast": 5}', "ValueError"),
                               (b"[" * 5000, "JSONDepthError"), (deep, "JSONDepthError")):
            with self.subTest(content=content[:9], error=error), open(path, "wb") as file:
                file.write(content)
                file.flush()
                with self.assertLogs(voice_library.logger, "WARNING") as logs:
                    self.assertEqual([], self.names())
                self.assertIn(f"the cast list cannot be read: {error}", logs.output[-1])
                self.assertNotIn(str(self.root), "".join(logs.output))
        self.write_book({"THE GARDENER": OLD, "5": BASS}, ["MR. HOLT", "TOM"])  # a number is no name
        for provenance in (None, 5, {"dropped_aliases": 5}, {"dropped_aliases": [5, {}, {"alias": 5, "name": "TOM"}, {"alias": " ", "name": "TOM"}]}):
            with self.subTest(provenance=provenance):
                atomic_json_write({"cast": [row("MR. HOLT", "THE GARDENER")], "provenance": provenance}, path)
                self.assertEqual(1, len(self.names()))
        atomic_json_write([row("MR. HOLT", "THE GARDENER")], path)  # a list that a person wrote
        self.assertEqual(1, len(self.names()))
        for gone in (path, str(self.source)):
            with self.subTest(gone=gone[-9:]):
                (self.root / gone).unlink()
                with self.assertNoLogs(voice_library.logger, "WARNING"):  # most books have no cast list
                    self.assertEqual([], self.names())

    def test_a_book_without_a_source_or_a_script_has_no_offers(self):
        self.write_cast(row("MR. HOLT", "THE GARDENER"))
        self.write_book({"THE GARDENER": OLD}, ["MR. HOLT"])
        state = (self.root / "state.json").read_bytes()
        (self.root / "state.json").write_text('{"active_book_id":"book","book_generation":"one"}', encoding="utf-8")
        self.assertEqual([], self.names())
        (self.root / "state.json").write_bytes(state)
        self.script.unlink()
        self.assertEqual([], self.names())

    def test_only_a_reason_for_a_separated_row_leads_to_an_offer(self):
        listed = [{"key": "amanintheyard", "label": YARD}]
        for reason, disputes, offered in (
                (_SHARED_DESCRIPTION_REASON, None, True), (_DESCRIPTION_JOIN_REASON, None, True), (_GROUP_MERGE_DROPPED_REASON, None, True),
                (DISPUTED, listed, True), (DISPUTED, None, False), (DISPUTED, [{"key": "tom", "label": "TOM"}], False),
                (DISPUTED, 5, False), (DISPUTED, [5, {}, {"key": [YARD]}, *listed], True),
                (_ABSENT_NAME_REASON, listed, False), (_SEPARATE_SPEAKER_REASON, None, False), (_HELD_NAME_REASON, None, False),
                (None, listed, False), ([_SHARED_DESCRIPTION_REASON], None, False)):
            with self.subTest(reason=reason, disputes=disputes):
                guess = dropped("THE GARDENER", "TOM", _ABSENT_NAME_REASON)  # a refused guess does not hide the next record
                self.write_cast(row("TOM"), dropped_aliases=[guess, dropped(YARD, "TOM", reason)], contested_aliases=disputes)
                self.write_book({YARD: OLD}, ["TOM"])
                self.assertEqual([(YARD, ["TOM"])] if offered else [], self.names())

    def test_the_rows_that_the_builder_separates_lead_to_offers_and_its_refusals_do_not(self):
        there = 'Tom spoke. Harry spoke. Mabel spoke. "Good morning," said a man in the yard. A man in the yard waved. Tom and Harry laughed.'
        absent = "Tom spoke. Harry spoke. Mabel spoke. Tom left. Harry left. Tom and Harry laughed."
        tom, harry, mabel = row("TOM", YARD), row("HARRY", YARD), row("MABEL")
        for label, text, windows, reason, offered in (
                ("two parts of the book disagree", there, [[tom], [harry, mabel]], DISPUTED, ["TOM", "HARRY"]),
                ("two rows disagree in a whole-book build", there, [[tom, harry, mabel]], DISPUTED, ["TOM", "HARRY"]),
                ("a whole-book build also has a guess that is not in the text", there,
                 [[row("TOM", "THE GARDENER", YARD), row("HARRY", YARD, "THE GARDENER"), mabel]], DISPUTED, ["TOM", "HARRY"]),
                ("a description joined two names", there, [[row(YARD, "TOM")], [row(YARD, "HARRY"), mabel]],
                 _DESCRIPTION_JOIN_REASON, ["TOM", "HARRY"]),
                ("the description got its own row", there, [[tom], [row("TOM"), row(YARD), row("HARRY"), mabel]],
                 _SHARED_DESCRIPTION_REASON, ["TOM"]),
                ("the label is not in the text", absent, [[tom], [harry, mabel]], _ABSENT_NAME_REASON, []),
                ("the label is not in the text of a whole book", absent, [[tom, harry, mabel]], DISPUTED, [])):
            with self.subTest(label):
                cast = self.build_cast(text, *windows)
                self.assertEqual({"TOM", "HARRY", "MABEL"}, {item["name"] for item in cast["cast"]} - {YARD})
                self.assertEqual([], [item["aliases"] for item in cast["cast"] if item["aliases"]])
                self.assertEqual({reason}, {item["reason"] for item in cast["provenance"]["dropped_aliases"]})
                if reason == DISPUTED:
                    expected = [{"key": "amanintheyard", "label": YARD}] if offered else []
                    self.assertEqual(expected, cast["provenance"].get("contested_aliases", []))
                before = self.write_book({YARD: OLD}, ["TOM", "HARRY", "MABEL"])
                self.assertEqual([(YARD, offered)] if offered else [], self.names())
                self.assertEqual(before, self.config.read_bytes())
                response = self.give(YARD, "TOM")
                if offered:
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual(OLD, {key: self.read_voices()["TOM"][key] for key in OLD})
                else:
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertEqual(before, self.config.read_bytes())

    def test_a_disputed_name_that_becomes_a_character_of_its_own_keeps_its_voice(self):
        text = "".join(f'{name} spoke. "Good day," said {name}. ' for name in ("Miles", "The stranger", "Clara Hart", "The crowd"))
        cast = self.build_cast(text, [row("THE STRANGER", "MILES"), row("THE CROWD", "MILES", "CLARA HART"), row("CLARA HART")])
        self.assertEqual(["THE STRANGER", "THE CROWD", "CLARA HART", "MILES"], [item["name"] for item in cast["cast"]])
        self.assertIn(dropped("MILES", "THE STRANGER", DISPUTED), cast["provenance"]["dropped_aliases"])
        self.assertNotIn("contested_aliases", cast["provenance"])
        before = self.write_book({"MILES": OLD}, ["THE STRANGER", "THE CROWD", "CLARA HART"])
        self.assertEqual([], self.names())
        self.assertEqual(409, self.give("MILES", "THE STRANGER").status_code)
        self.assertEqual(before, self.config.read_bytes())

    def test_a_rejected_model_suggestion_cannot_offer_or_transfer_a_voice(self):
        for old_name, reason in (("THE GARDENER", _ABSENT_NAME_REASON), ("NARRATOR", _SEPARATE_SPEAKER_REASON)):
            with self.subTest(reason=reason):
                self.write_cast(row("MR. HOLT"), dropped_aliases=[dropped(old_name, "MR. HOLT", reason)])
                self.write_book({old_name: OLD}, ["MR. HOLT"])
                before = self.config.read_bytes()
                self.assertEqual([], self.names())
                self.assertEqual(409, self.give(old_name, "MR. HOLT").status_code)
                self.assertEqual(before, self.config.read_bytes())

    def test_a_roster_edit_can_resolve_a_whole_book_voice_dispute(self):
        text = "Tom spoke. Harry spoke. Mabel spoke. A man in the yard waved. Tom and Harry laughed."
        speakers = ["TOM", "HARRY", "MABEL"]
        rows = [row(name) for name in speakers]
        self.replace(ruijerd_script_review, DATA_DIR=str(self.root))
        for replacement, expected, refused in (
                ([*rows, row(YARD)], [], "TOM"),
                ([*rows[:2], row("MABEL", YARD)], ["MABEL"], "TOM"),
                ([*rows, row("OTTO")], ["TOM", "HARRY"], "MABEL")):
            with self.subTest(replacement=replacement):
                self.build_cast(text, [row("TOM", YARD), row("HARRY", YARD), row("MABEL")])
                before = self.write_book({YARD: OLD}, speakers)
                self.assertEqual([(YARD, ["TOM", "HARRY"])], self.names())
                with collisions.api_client(ruijerd_script_review.router) as client:
                    saved = client.post("/api/cast_list", json={"cast": replacement})
                self.assertEqual(200, saved.status_code, saved.text)
                self.assertEqual([(YARD, expected)] if expected else [], self.names())
                self.assertEqual(409, self.give(YARD, refused).status_code)
                self.assertEqual(before, self.config.read_bytes())
                if expected:
                    self.assertEqual(200, self.give(YARD, expected[-1]).status_code)
                    self.assertEqual(OLD, {key: self.read_voices()[expected[-1]][key] for key in OLD})

    def test_a_roster_edit_can_resolve_a_voice_dispute_between_two_parts_of_the_book(self):
        text = "Tom spoke. Harry spoke. Mabel spoke. A man in the yard waved. Tom and Harry laughed."
        self.build_cast(text, [row("TOM", YARD)], [row("HARRY", YARD), row("MABEL")])
        before = self.write_book({YARD: OLD}, ["TOM", "HARRY", "MABEL"])
        self.assertEqual([(YARD, ["TOM", "HARRY"])], self.names())
        self.replace(ruijerd_script_review, DATA_DIR=str(self.root))
        with collisions.api_client(ruijerd_script_review.router) as client:
            saved = client.post("/api/cast_list", json={"cast": [row("TOM", YARD), row("HARRY"), row("MABEL")]})
        self.assertEqual(200, saved.status_code, saved.text)
        self.assertEqual([(YARD, ["TOM"])], self.names())
        self.assertEqual(409, self.give(YARD, "HARRY").status_code)
        self.assertEqual(before, self.config.read_bytes())
        self.assertEqual(200, self.give(YARD, "TOM").status_code)

    def build_with_a_separated_description(self, build):
        """-> the rows of a real build that separated the description from somebody. TOM, HARRY and MABEL are in each one.
        The open book has these three and OTTO, and the description has a voice."""
        text = 'Tom spoke. Harry spoke. Mabel spoke. "Good morning," said a man in the yard. Tom and Harry laughed.'
        tom, harry, mabel, yard = row("TOM"), row("HARRY"), row("MABEL"), row(YARD)
        windows, reason, home, offered = {
            "a description joined two names": (
                [[row(YARD, "TOM")], [row(YARD, "HARRY"), mabel]], _DESCRIPTION_JOIN_REASON, YARD, ["TOM", "HARRY"]),
            "two names shared the description": (
                [[row("TOM", YARD), mabel], [tom, yard, harry], [row("HARRY", YARD)]], _SHARED_DESCRIPTION_REASON, YARD, ["TOM", "HARRY"]),
            "the builder gave the description to HARRY": (
                [[row("HARRY", YARD), mabel], [tom, row(YARD, "TOM")]], _DESCRIPTION_JOIN_REASON, "HARRY", ["TOM", "HARRY"]),
            "the builder gave HARRY to the description": (
                [[row("TOM", YARD), yard, mabel], [row(YARD, "HARRY")]], _SHARED_DESCRIPTION_REASON, YARD, ["TOM", "HARRY"])}[build]
        cast = self.build_cast(text, *windows)
        self.assertEqual({reason}, {item["reason"] for item in cast["provenance"]["dropped_aliases"]})
        self.assertEqual([home], [item["name"] for item in cast["cast"] if YARD in (item["name"], *item["aliases"])])
        self.write_book({YARD: OLD}, ["TOM", "HARRY", "MABEL", "OTTO"])
        self.assertEqual([(YARD, offered)], self.names())
        return cast["cast"]

    BUILDS_FOR_HARRY = ("the builder gave the description to HARRY", "the builder gave HARRY to the description")
    BUILDS = ("a description joined two names", "two names shared the description", *BUILDS_FOR_HARRY)

    def test_a_roster_edit_can_give_a_separated_description_to_one_character(self):
        """The characters that the builder separated from the description have no claim to its voice any more (#4690)."""
        for build in self.BUILDS:
            for owner in ("MABEL", "OTTO", "TOM", "HARRY"):
                if owner == "HARRY" and build in self.BUILDS_FOR_HARRY:
                    continue  # HARRY had it from the builder: the user changed nothing
                with self.subTest(build, owner=owner):
                    self.build_with_a_separated_description(build)
                    self.edit_cast(*(row(name, *[YARD] * (name == owner)) for name in ("TOM", "HARRY", "MABEL", "OTTO")))
                    self.assertEqual([(YARD, [owner])], self.names())
                    before = self.config.read_bytes()
                    for other in {"TOM", "HARRY", "MABEL", "OTTO"} - {owner}:
                        response = self.give(YARD, other)
                        self.assertEqual((409, CHANGED), (response.status_code, response.json().get("message_key")), other)
                    self.assertEqual(before, self.config.read_bytes())
                    self.assertEqual(200, self.give(YARD, owner).status_code)
                    self.assertEqual(OLD, {key: self.read_voices()[owner][key] for key in OLD})

    def test_the_description_can_also_get_the_name_of_the_character(self):
        """One row is one person. It makes no difference which of the two names comes first in it, or if the build knew both."""
        for build in self.BUILDS:
            for owner in ("MABEL", "TOM", "OTTO"):
                with self.subTest(build, owner=owner):
                    self.build_with_a_separated_description(build)
                    self.edit_cast(row(YARD, owner), *(row(name) for name in ("TOM", "HARRY", "MABEL") if name != owner))
                    self.assertEqual([(YARD, [owner])], self.names())
                    self.assertEqual(409, self.give(YARD, "HARRY").status_code)
                    self.assertEqual(200, self.give(YARD, owner).status_code)

    def test_another_spelling_of_the_description_counts_in_each_row(self):
        """The editor saves two spellings of one name with a warning. The order of the rows decides nothing."""
        old_name, typed = "THE FIANCÉE", "THE FIANCEE"
        rows = [row("TOM"), row(old_name), row("MABEL", typed)]
        for order in itertools.permutations(rows):
            with self.subTest([item["name"] for item in order]):
                self.write_cast(row("TOM"), row(old_name), row("MABEL"), dropped_aliases=[dropped(old_name, "TOM")])
                self.write_book({old_name: OLD}, ["TOM", "MABEL"])
                self.assertEqual([(old_name, ["TOM"])], self.names())
                self.edit_cast(*order)
                self.assertEqual([(old_name, ["MABEL"])], self.names())
                self.write_cast(*order, dropped_aliases=[dropped(old_name, "TOM")])  # the same rows, not from the user
                self.edit_cast(*order)
                self.assertEqual([(old_name, ["TOM", "MABEL"])], self.names())

    def test_a_roster_edit_of_something_else_keeps_the_offers_of_a_separated_description(self):
        """Without a new owner, each record still counts. In two of the builds, HARRY has the description only through his row."""
        for build in self.BUILDS:
            for edit, change in (("nothing", lambda rows: rows), ("one more character", lambda rows: [*rows, row("OTTO")]),
                                 ("another order", lambda rows: rows[::-1]),
                                 ("another alias", lambda rows: [
                                     item if item == row(YARD) else row(item["name"], *item["aliases"], item["name"] + " REED") for item in rows])):
                with self.subTest(build, edit=edit):
                    self.edit_cast(*change(self.build_with_a_separated_description(build)))
                    self.assertEqual([(YARD, ["TOM", "HARRY"])], self.names())
                    self.assertEqual(200, self.give(YARD, "TOM").status_code)
            for edit, own_row in (("the description is in no row", []), ("the description has a row of its own", [row(YARD)])):
                with self.subTest(build, edit=edit):
                    self.build_with_a_separated_description(build)
                    self.edit_cast(row("TOM"), row("HARRY"), row("MABEL"), *own_row)
                    self.assertEqual([(YARD, ["TOM"] if build in self.BUILDS_FOR_HARRY else ["TOM", "HARRY"])], self.names())

    def test_a_new_alias_without_lines_keeps_an_earlier_voice_on_offer(self):
        for name, alternate, text in (
                (YARD, "THE MAN IN THE YARD",
                 "Tom spoke. Harry laughed. Mabel listened. I saw a man in the yard. Later I saw a man in the yard."),
                ("AN NGUYEN", "NGUYEN VAN AN",
                 "Tom spoke. Harry laughed. Mabel listened. I recognized An Nguyen at once. I asked An Nguyen about the house.")):
            with self.subTest(name=name):
                built = self.build_cast(text, [row(name, "TOM")], [row(name, "HARRY"), row("MABEL")])
                self.assertEqual({_DESCRIPTION_JOIN_REASON},
                                 {item["reason"] for item in built["provenance"]["dropped_aliases"]})
                self.write_book({name: OLD}, ["TOM", "HARRY", "MABEL"])
                self.assertEqual([(name, ["TOM", "HARRY"])], self.names())
                self.edit_cast(*(row(name, alternate) if item["name"] == name else item for item in built["cast"]))
                self.assertEqual([(name, ["TOM", "HARRY"])], self.names())
                self.assertEqual(200, self.give(name, "TOM").status_code)

    def test_a_name_without_lines_does_not_decide_who_the_new_owner_is(self):
        """It hides no offer, and beside MABEL or HARRY it brings no old offer back."""
        tom, harry, mabel, cook, otto = row("TOM"), row("HARRY", YARD), row("MABEL"), row("MABEL", "THE COOK", "MAY"), row("OTTO", YARD)
        cards = {"OTTO": BASS, "OTTO REED": {**PLAIN, "alias_of": "OTTO"}}
        for label, built, edited, speakers, offered in (
                ("an alias of MABEL goes to him", [tom, cook, row(YARD)], [tom, mabel, row(YARD, "THE COOK")], ["MABEL"], ["TOM"]),
                ("another alias of MABEL goes to him", [tom, cook, row(YARD)], [tom, mabel, row(YARD, "MAY")], ["MABEL"], ["TOM"]),
                ("the alias has lines", [tom, cook, row(YARD)], [tom, mabel, row(YARD, "THE COOK")], ["THE COOK"], ["THE COOK"]),
                ("MABEL gets one more alias", [tom, harry, mabel], [tom, row("MABEL", YARD, "MISS MABEL")], ["MABEL"], ["MABEL"]),
                ("MABEL gets a longer name", [tom, harry, mabel], [tom, row("MISS MABEL", "MABEL", YARD)], ["MABEL"], ["MABEL"]),
                ("HARRY gets one more alias", [tom, row("HARRY"), row(YARD, "THE BAKER")], [tom, row("HARRY", YARD, "HARRY REED")], ["HARRY"], ["HARRY"]),
                ("one of two descriptions has lines", [tom, row(YARD, "THE GUARD")], [tom, row(YARD, "THE GUARD", "THE SMITH")],
                 ["THE GUARD"], ["TOM", "THE GUARD"]),
                ("HARRY gets a longer name, and he is the tall man", [tom, harry, row("THE TALL MAN")],
                 [tom, row("HARRY REED", YARD, "THE TALL MAN")], ["HARRY"], ["TOM"]),
                ("HARRY gets a longer name, and an alias of MABEL", [tom, harry, cook], [tom, row("HARRY REED", YARD, "MAY"), mabel], ["HARRY"], ["TOM"]),
                ("the tall man gets one more alias", [tom, harry, row("THE TALL MAN")], [tom, row("THE TALL MAN", YARD, "THE VERY TALL MAN")],
                 ["THE TALL MAN"], ["THE TALL MAN"]),
                ("OTTO is new, and only his card is there", [tom, row(YARD)], [tom, otto], [], ["TOM"]),
                ("OTTO is new and has lines", [tom, row(YARD)], [tom, otto], ["OTTO"], ["OTTO"]),
                ("OTTO REED uses the card of OTTO", [tom, row(YARD)], [tom, otto], ["OTTO REED"], ["TOM"])):
            with self.subTest(label):
                self.write_cast(*built, dropped_aliases=[dropped("TOM", name, _DESCRIPTION_JOIN_REASON) for name in (YARD, "THE GUARD")])
                self.edit_cast(*edited)
                self.write_book({YARD: OLD, **({} if speakers == ["OTTO"] else cards)}, ["TOM", *speakers])
                self.assertEqual([(YARD, offered)], self.names())
                self.assertEqual(200 if "TOM" in offered else 409, self.give(YARD, "TOM").status_code)

    def test_a_name_of_the_build_shows_who_got_a_label_without_an_article(self):
        """OTTO can be the name of OLD MAN. But the build knew THE COOK, and MAY beside MABEL REED, as MABEL."""
        for others in ([], ["THE BAKER"]):
            for owner, rows, offered in (("THE COOK", [row("MABEL", "MAY"), row("THE COOK", "OLD MAN", *others)], ["THE COOK"]),
                                         ("MABEL REED", [row("MABEL REED", "MAY", "OLD MAN", *others)], ["MABEL REED"]),
                                         ("OTTO", [row("MABEL", "MAY", "THE COOK"), row("OTTO", "OLD MAN", *others)], ["TOM", "OTTO"]),
                                         ("OTTO", [row("MABEL", "MAY"), row("OTTO", "OLD MAN", "THE COOK", *others)], ["TOM", "OTTO"])):
                with self.subTest(owner, rows=rows):
                    self.write_cast(row("TOM"), row("MABEL", "MAY", "THE COOK"), row("OLD MAN", *others),
                                    dropped_aliases=[dropped("TOM", "OLD MAN", _DESCRIPTION_JOIN_REASON)])
                    self.edit_cast(row("TOM"), *rows)
                    self.write_book({"OLD MAN": OLD}, ["TOM", owner])
                    self.assertEqual([("OLD MAN", offered)], self.names())

    def test_a_new_owner_without_lines_can_lose_an_alias(self):
        """MABEL keeps her main name, so she is still the character of the build. One save and two saves give the same offers."""
        text = ("Tom spoke. Harry nodded. I saw a man in the yard. Later I saw a man in the yard. "
                "Mabel came inside. I thanked Mabel Reed. Mabel answered.")
        tom, harry, mabel = row("TOM"), row("HARRY"), row("MABEL", "MABEL REED")
        builds = {_DESCRIPTION_JOIN_REASON: [[row(YARD, "TOM"), mabel], [row(YARD, "HARRY"), mabel]],
                  _SHARED_DESCRIPTION_REASON: [[row("TOM", YARD), mabel], [tom, harry, row(YARD), mabel],
                                               [row("HARRY", YARD), mabel]]}
        for reason, speakers, saves in itertools.product(builds, ([], ["MABEL"]), (
                [row("MABEL", YARD)], [row("MABEL", "MABEL REED", YARD), row("MABEL", YARD)])):
            with self.subTest(reason, speakers=speakers, saves=len(saves)):
                built = self.build_cast(text, *builds[reason])
                self.assertEqual({reason}, {item["reason"] for item in built["provenance"]["dropped_aliases"]})
                self.assertIn(mabel, built["cast"])
                self.write_book({YARD: OLD}, ["TOM", "HARRY", *speakers])
                self.assertEqual([(YARD, ["TOM", "HARRY"])], self.names())
                for saved in saves:
                    self.edit_cast(tom, harry, saved)
                    self.assertEqual([(YARD, speakers)] if speakers else [], self.names())
                    self.assertEqual([409, 409], [self.give(YARD, name).status_code for name in ("TOM", "HARRY")])
                if speakers:
                    self.assertEqual(200, self.give(YARD, "MABEL").status_code)
                # If only her alias goes to the description, that says nothing about MABEL.
                self.write_book({YARD: OLD}, ["TOM", "HARRY", *speakers])
                self.edit_cast(tom, harry, row("MABEL"), row(YARD, "MABEL REED"))
                self.assertEqual([(YARD, ["TOM", "HARRY"])], self.names())
                self.assertEqual(200, self.give(YARD, "TOM").status_code)

    def test_a_character_without_lines_came_with_its_main_name_or_all_other_names(self):
        """MAY alone is not MABEL if she can still be somewhere else. THE COOK alone is MABEL only if that is the main name now, and
        nothing else is left of her. Only TOM and another man have lines."""
        cook, tall = row("MABEL", "MAY", "THE COOK"), row("THE TALL MAN", "THE LODGER")
        for name, others in itertools.product((YARD, "OLD MAN"), ([], ["THE BAKER"])):
            him = [name, *others]
            for offered, edits in (([], (
                    [row("MABEL", *him), tall], [row("MABEL", *him), row("MAY"), row("THE COOK"), tall],
                    [row("MABEL", "MABEL REED", *him), tall], [row("MABEL", *him), row("OTTO"), tall],
                    [row(*him, "MABEL"), tall], [row(*him, "MABEL"), row("MAY", "THE COOK"), tall],
                    [row("MAY", *him), tall], [row("MABEL REED", "MAY", *him), tall], [row(*him, "MAY"), tall], [row("THE COOK", *him), tall],
                    [cook, row("THE TALL MAN", *him)], [cook, row("THE TALL MAN", *him), row("THE LODGER")],
                    [cook, row(*him, "THE TALL MAN")], [cook, row(*him, "THE TALL MAN"), row("OTTO")], [cook, row("THE LODGER", *him)])),
                                   (["TOM"], (
                    [row("MABEL", "MAY"), row(*him, "THE COOK"), tall], [row("MABEL", "MAY"), row("THE COOK", *him), tall],
                    [row("MABEL", "THE COOK"), row(*him, "MAY"), tall], [row("MABEL", "THE COOK"), row("MAY", *him), tall],
                    [row("MISS MABEL"), row(*him, "MAY"), tall], [row("MISS MABEL"), row("THE COOK", *him), tall], [row(*him, "THE COOK"), tall],
                    [cook, row("THE TALL MAN"), row(*him, "THE LODGER")], [cook, row(*him, "THE TALL MAN"), row("THE LODGER")],
                    [cook, row(*him, "MABEL REED"), tall], [row("MABEL REED", *him), tall]))):
                for rows in edits:
                    with self.subTest(name, rows=rows):
                        self.write_cast(row("TOM"), cook, tall, row(*him),
                                        dropped_aliases=[dropped("TOM", name, _DESCRIPTION_JOIN_REASON)])
                        self.edit_cast(row("TOM"), *rows)
                        self.write_book({name: OLD}, ["TOM", "THE BUTLER"])
                        self.assertEqual([(name, offered)] if offered else [], self.names())

    def test_the_main_name_of_the_row_tells_a_new_owner_from_a_new_name(self):
        """HARRY is gone, and MABEL has no lines. HARRY REED can be his new name. If he has no lines, the main name decides."""
        both = ["TOM", "HARRY REED"]
        for name, (new_rows, silent, speaking) in itertools.product((YARD, "OLD MAN"), (
                ([["MABEL", 0, "HARRY REED"]], [], both), ([["HARRY REED", 0, "MABEL"]], ["TOM"], both),
                ([[0, "HARRY REED", "MABEL"]], ["TOM"], both), ([["MABEL", 0], ["HARRY REED"]], [], []))):
            rows = [row(*(name if label == 0 else label for label in labels)) for labels in new_rows]
            for (speakers, offered), harry in itertools.product(((["TOM"], silent), (both, speaking)), (["HARRY", name], [name, "HARRY"])):
                with self.subTest(harry=harry, rows=rows, speakers=speakers):
                    self.write_cast(row("TOM"), row(*harry), row("MABEL", "MAY"),
                                    dropped_aliases=[dropped("TOM", name, _DESCRIPTION_JOIN_REASON)])
                    self.edit_cast(row("TOM"), *rows)
                    self.write_book({name: OLD}, speakers)
                    self.assertEqual([(name, offered)] if offered else [], self.names())

    def test_one_name_with_two_spellings_does_not_hide_a_new_owner(self):
        """The two rows of the build have the same key for their main name. The whole second row came to the description."""
        for after in (["THE FIANCEE", "THE COOK", YARD], ["THE FIANC\u00c9E", YARD, "THE COOK"]):
            with self.subTest(after=after):
                self.write_cast(row("TOM"), row("THE FIANC\u00c9E", YARD), row("THE FIANCEE", "THE COOK"),
                                dropped_aliases=[dropped("TOM", YARD, _DESCRIPTION_JOIN_REASON)])
                self.edit_cast(row("TOM"), row(*after))
                self.write_book({YARD: OLD}, ["TOM"])
                self.assertEqual([], self.names())

    def test_a_silent_alias_with_a_shared_key_does_not_move_the_canonical_owner(self):
        for reason, (canonical, alias) in itertools.product(
                (_DESCRIPTION_JOIN_REASON, _SHARED_DESCRIPTION_REASON), (("MR. SMITH", "MR SMITH"), ("RENÉ", "RENE"))):
            with self.subTest(reason=reason, canonical=canonical):
                tom, other = row("TOM"), row(canonical, "ALEX SMITH")
                record = ("TOM", YARD) if reason == _DESCRIPTION_JOIN_REASON else (YARD, "TOM")
                self.write_cast(tom, row(YARD), row("ROBERT SMITH", alias), other,
                                dropped_aliases=[dropped(*record, reason=reason)])
                self.write_book({YARD: OLD}, ["TOM"])
                self.assertEqual([(YARD, ["TOM"])], self.names())
                self.edit_cast(tom, row("ROBERT SMITH"), other, row(YARD, alias))
                self.assertEqual([(YARD, ["TOM"])], self.names())
                self.assertEqual(200, self.give(YARD, "TOM").status_code)
                self.write_book({YARD: OLD}, ["TOM"])
                self.edit_cast(tom, row("ROBERT SMITH", alias), row(canonical, YARD))
                self.assertEqual([], self.names())
                self.assertEqual(409, self.give(YARD, "TOM").status_code)

    def test_a_new_silent_alias_does_not_move_an_existing_canonical_with_the_same_key(self):
        tom, anna = row("TOM"), row("ANNA BELL", "ANNA")
        self.write_cast(tom, row(YARD), anna, dropped_aliases=[dropped("TOM", YARD, _DESCRIPTION_JOIN_REASON)])
        self.write_book({YARD: OLD}, ["TOM"])
        self.edit_cast(tom, anna, row(YARD, "ANN ABELL"))
        self.assertEqual([(YARD, ["TOM"])], self.names())
        self.assertEqual(200, self.give(YARD, "TOM").status_code)

    def test_a_remaining_alias_has_to_move_when_the_old_canonical_is_gone(self):
        tom, june = row("TOM"), row("JUNE")
        records = [dropped("TOM", YARD, _DESCRIPTION_JOIN_REASON)]
        self.write_cast(tom, row(YARD), row("MABEL", "MAY", "MABEL REED"), june, dropped_aliases=records)
        self.write_book({YARD: OLD}, ["TOM"])
        self.edit_cast(tom, row("JUNE", "MAY"), row(YARD, "MÁY"))
        self.assertEqual([(YARD, ["TOM"])], self.names())
        self.assertEqual(200, self.give(YARD, "TOM").status_code)

    def test_a_whole_row_can_move_when_another_row_keeps_a_different_spelling(self):
        tom, other = row("TOM"), row("THE FIANCÉE", "THE LADY")
        self.write_cast(tom, row(YARD), row("THE FIANCEE", "THE COOK"), other,
                        dropped_aliases=[dropped("TOM", YARD, _DESCRIPTION_JOIN_REASON)])
        self.write_book({YARD: OLD}, ["TOM"])
        self.edit_cast(tom, row(YARD, "THE FIANCEE", "THE COOK"), other)
        self.assertEqual([], self.names())
        self.assertEqual(409, self.give(YARD, "TOM").status_code)

    def test_a_canonical_name_can_move_in_either_unicode_form(self):
        composed, decomposed = "RENÉ", "RENE\u0301"
        pair = ((composed, decomposed), (decomposed, composed))
        for reason, (saved, edited) in itertools.product(SEPARATED, pair):
            with self.subTest(reason=reason, saved=saved):
                tom, other = row("TOM"), row("RENE", "ROBIN")
                yard, owner = row(YARD), row(saved, "RAY")
                record = (YARD, "TOM") if reason != _DESCRIPTION_JOIN_REASON else ("TOM", YARD)
                self.write_cast(tom, yard, owner, other, dropped_aliases=[dropped(*record, reason=reason)])
                self.write_book({YARD: OLD}, ["TOM"])
                old_token = self.get_offers()["book_token"]
                self.edit_cast(tom, row(edited, YARD), other)
                self.assertEqual([], self.names())
                before = self.config.read_bytes()
                for token in (None, old_token):
                    refusal = self.give(YARD, "TOM", token)
                    self.assertEqual((409, CHANGED), (refusal.status_code, refusal.json().get("message_key")))
                    self.assertEqual(before, self.config.read_bytes())
                self.edit_cast(tom, yard, owner, other)
                self.assertEqual([(YARD, ["TOM"])], self.names())

    def test_a_speaker_with_a_shared_key_gets_only_the_offers_of_their_row(self):
        tom, harry = row("TOM"), row("HARRY")
        for canonical, alias in (("MR. SMITH", "MR SMITH"), ("RENÉ", "RENE")):
            for other_first in (True, False):
                with self.subTest(canonical=canonical, other_first=other_first):
                    owner = row(canonical, "ALEX")
                    other = row("ROBERT", alias, "BOB")
                    self.write_cast(tom, harry, row(YARD), owner, other,
                                    dropped_aliases=[dropped(YARD, name) for name in ("TOM", "HARRY")])
                    self.write_book({YARD: OLD}, ["TOM", "HARRY", canonical])
                    for rows, eligible in (
                            ([owner, row("ROBERT", "BOB"), row(YARD, alias)], ["TOM", "HARRY"]),
                            ([row(canonical, YARD), other], [canonical])):
                        ordered = rows[::-1] if other_first else rows
                        self.edit_cast(tom, harry, *ordered)
                        token = self.get_offers()["book_token"]
                        self.assertEqual([(YARD, eligible)], self.names())
                        before = self.config.read_bytes()
                        for speaker in {"TOM", "HARRY", canonical} - set(eligible):
                            refusal = self.give(YARD, speaker, token)
                            self.assertEqual((409, CHANGED), (refusal.status_code, refusal.json().get("message_key")))
                            self.assertEqual(before, self.config.read_bytes())
                        response = self.give(YARD, eligible[0], token)
                        self.assertEqual(200, response.status_code, response.text)
                        self.assertEqual(OLD, {key: self.read_voices()[eligible[0]][key] for key in OLD})
                        self.config.write_bytes(before)

    @given(pair=st.sampled_from((("MR. SMITH", "MR SMITH"), ("RENÉ", "RENE"), ("ANNA BELL", "ANN ABELL"))),
           reason=st.sampled_from(SEPARATED), reverse=st.booleans(), speaks=st.booleans())
    @example(pair=("MR. SMITH", "MR SMITH"), reason=_SHARED_DESCRIPTION_REASON, reverse=False, speaks=True)
    def test_a_description_can_move_between_two_existing_rows_with_the_same_key(self, pair, reason, reverse, speaks):
        former, owner = pair
        record = ("TOM", YARD) if reason == _DESCRIPTION_JOIN_REASON else (YARD, "TOM")
        before = [row("TOM"), row(former, YARD), row(owner)]
        after = [row("TOM"), row(former), row(owner, YARD)]
        document = {"cast": after[::-1] if reverse else after, "provenance": {
            "built_cast": before, "dropped_aliases": [dropped(*record, reason)]}}
        expected = [{"name": YARD, "speakers": [owner]}] if speaks else []
        speakers = ["TOM", former, owner] if speaks else ["TOM", former]
        self.assertEqual(expected, voice_library.get_earlier_voices(document, {YARD: OLD}, speakers))

    def test_spacing_and_case_do_not_change_which_row_owns_a_name(self):
        tom, other, yard = row("TOM"), row("MR SMITH", "BOB"), row(YARD)
        owner = row("MR. SMITH", "ALEX")
        for speakers in (["TOM"], ["TOM", "Mr. Smith"]):
            with self.subTest(speakers=speakers):
                self.write_cast(tom, owner, other, yard, dropped_aliases=[dropped(YARD, "TOM")])
                self.write_book({YARD: OLD}, speakers)
                for spelling in ("  mr.   smith  ", "Mr.\tSmith", "MR. SMITH"):
                    self.edit_cast(tom, row(spelling, YARD), other)
                    self.assertEqual([(YARD, speakers[1:])] if speakers[1:] else [], self.names())
                    self.assertEqual(409, self.give(YARD, "TOM").status_code)
                self.edit_cast(tom, owner, other, yard)
                self.assertEqual([(YARD, ["TOM"])], self.names())
        self.write_cast(tom, owner, other, yard, dropped_aliases=[dropped(YARD, " mr.  smith ")])
        self.write_book({YARD: OLD}, ["Mr. Smith", "MR SMITH"])
        self.assertEqual([(YARD, ["Mr. Smith"])], self.names())
        self.assertEqual(409, self.give(YARD, "MR SMITH").status_code)

    def test_the_old_voice_and_the_reverse_offer_belong_to_one_spelling(self):
        for name, other in (("ANN ABELL", "ANNA BELL"), ("MR. SMITH", "MR SMITH"), ("RENÉ", "RENE"), ("AN NA", "ANNA")):
            with self.subTest(name=name):
                left, right = row("TOM", name), row("HARRY", other)
                self.write_cast(left, right, row(YARD), dropped_aliases=[dropped(YARD, name)])
                self.write_book({name: OLD}, ["TOM", "HARRY", YARD])
                self.assertEqual([(name, ["TOM", YARD])], self.names())
                self.edit_cast(right, left, row(YARD))
                before = self.config.read_bytes()
                self.assertEqual(409, self.give(name, "HARRY").status_code)
                self.assertEqual(before, self.config.read_bytes())
                self.assertEqual(200, self.give(name, "TOM").status_code)
                self.write_book({other: OLD}, ["TOM", "HARRY", YARD])
                self.assertEqual([(other, ["HARRY"])], self.names())
                self.assertEqual(409, self.give(other, YARD).status_code)
                self.write_book({other: OLD, name: BASS}, [name, "HARRY"])
                self.assertEqual([(other, ["HARRY"])], self.names())
                self.write_book({other: OLD}, [name, "HARRY"])  # The renderer now uses the other card for name.
                self.assertEqual([], self.names())

    def test_a_silent_alias_cannot_replace_a_removed_spelling_of_another_row(self):
        tom = row("TOM")
        self.write_cast(tom, row(YARD), row("MABEL", "MAY"), row("JUNE", "MÁY"), dropped_aliases=[dropped(YARD, "TOM")])
        self.write_book({YARD: OLD}, ["TOM"])
        self.edit_cast(tom, row(YARD, "MÁY"), row("JUNE"))
        self.assertEqual([(YARD, ["TOM"])], self.names())
        self.assertEqual(200, self.give(YARD, "TOM").status_code)
        # Both Unicode forms are present in the build. Only one leaves the row.
        peer = row("RENE", "ROBIN")
        self.write_cast(tom, row(YARD), row("RENÉ", "RENE\u0301", "RAY"), peer, dropped_aliases=[dropped(YARD, "TOM")])
        self.write_book({YARD: OLD}, ["TOM"])
        self.edit_cast(tom, row("RENÉ", "RAY"), peer, row(YARD, "RENE\u0301"))
        self.assertEqual([(YARD, ["TOM"])], self.names())
        self.edit_cast(tom, row("RENÉ", YARD), row("RAY", "RENE\u0301"), peer)
        self.assertEqual([], self.names())

    def test_a_description_with_extra_spaces_in_the_record_still_moves(self):
        self.write_cast(row("TOM"), row(YARD), row("MABEL"),
                        dropped_aliases=[dropped("  a   man in the yard ", "TOM", _GROUP_MERGE_DROPPED_REASON)])
        self.write_book({YARD: OLD}, ["TOM"])
        self.assertEqual([(YARD, ["TOM"])], self.names())
        self.edit_cast(row("TOM"), row("MABEL", YARD))
        self.assertEqual([], self.names())
        self.assertEqual(409, self.give(YARD, "TOM").status_code)

    def test_an_accented_initial_stays_an_initial_in_either_unicode_form(self):
        composed, decomposed = "A É RAFFLES", "A E\u0301 RAFFLES"
        for saved, edited in ((composed, decomposed), (decomposed, composed)):
            with self.subTest(saved=saved):
                self.write_cast(row("TOM"), row(saved), row("MABEL"),
                                dropped_aliases=[dropped("TOM", saved, _GROUP_MERGE_DROPPED_REASON)])
                self.edit_cast(row("TOM"), row("MABEL", edited))
                self.write_book({saved: OLD}, ["TOM", "MABEL"])
                self.assertEqual([(saved, ["TOM", "MABEL"])], self.names())
                self.assertEqual(200, self.give(saved, "TOM").status_code)

    def test_a_default_seed_belongs_to_the_saved_spelling_of_the_card(self):
        self.write_cast(row("RENÉ", YARD), row("RENE"))
        self.write_book({YARD: OLD, "RENÉ": get_seeded("RENÉ")}, ["Rene\u0301"])
        self.assertEqual([(YARD, ["Rene\u0301"])], self.names())
        self.assertEqual(200, self.give(YARD, "Rene\u0301").status_code)

    def test_a_wide_edited_row_shares_its_links_between_speakers(self):
        aliases = [f"ALIAS {number}" for number in range(1000)]
        document = {"cast": [row("TOM"), row("MABEL", YARD, *aliases)], "provenance": {
            "built_cast": [row("TOM"), row("MABEL", *aliases), row(YARD)], "dropped_aliases": [dropped(YARD, "TOM")]}}
        tracemalloc.start()
        try:
            offers = voice_library.get_earlier_voices(document, {YARD: OLD}, ["TOM", "MABEL", *aliases])
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertEqual([{"name": YARD, "speakers": ["MABEL", *aliases]}], offers)
        self.assertLess(peak, 4 * 1024**2)

    def test_a_new_name_with_lines_does_not_hide_a_character_of_the_build(self):
        """THE BAKER still has the description, and OTTO alone can be his name. If a name of MABEL comes too, OTTO is a new owner."""
        both = ["TOM", "OTTO"]
        for rows, silent, speaking in (
                ([row("THE BAKER", YARD, "OTTO")], ["TOM"], both), ([row("OTTO", "THE BAKER", YARD)], ["TOM"], both),
                ([row("THE BAKER", YARD, "OTTO", "THE LODGER"), row("THE TALL MAN")], ["TOM"], both),
                ([row("OTTO", "MAY", "THE BAKER", YARD), row("MABEL", "MISS MABEL")], ["TOM"], ["OTTO"]),
                ([row("OTTO", "MABEL", "THE BAKER", YARD), row("MAY")], [], ["OTTO"]),
                ([row("OTTO", "THE LODGER", "THE BAKER", YARD)], ["TOM"], both),
                ([row("OTTO", "THE TALL MAN", "THE BAKER", YARD), row("THE LODGER")], ["TOM"], both),
                ([row("THE TALL MAN", "OTTO", "THE BAKER", YARD), row("THE LODGER")], [], ["OTTO"])):
            for speakers, offered in ((["TOM"], silent), (both, speaking)):
                with self.subTest(rows=rows, speakers=speakers):
                    self.write_cast(row("TOM"), row("THE BAKER", YARD), row("MABEL", "MAY", "MISS MABEL"), row("THE TALL MAN", "THE LODGER"),
                                    dropped_aliases=[dropped("TOM", YARD, _DESCRIPTION_JOIN_REASON)])
                    self.edit_cast(row("TOM"), *rows)
                    self.write_book({YARD: OLD}, speakers)
                    self.assertEqual([(YARD, offered)] if offered else [], self.names())

    def test_a_character_with_a_new_name_keeps_its_offers(self):
        """A new name for a row is no new place for the other names of the row, also if the old name is gone."""
        new_names = (["HARRY REED", "HARRY", YARD], ["HARRY REED", YARD], [YARD, "HARRY REED"])
        for build, names in itertools.product(self.BUILDS_FOR_HARRY, new_names):
            with self.subTest(build, names=names):
                self.build_with_a_separated_description(build)
                self.edit_cast(row("TOM REED", "TOM"), row(*names), row("MABEL"))
                self.write_book({YARD: OLD}, ["TOM REED", "HARRY REED", "MABEL"])
                self.assertEqual([(YARD, ["TOM REED", "HARRY REED"])], self.names())
        self.build_with_a_separated_description(self.BUILDS_FOR_HARRY[0])
        self.edit_cast(row("TOM"), row(YARD, "HARRY"), row("MABEL"))  # the two names of one row change places
        self.write_book({YARD: OLD, "HARRY": BASS}, ["TOM", "MABEL"])
        self.assertEqual([(YARD, ["TOM"])], self.names())

    def test_a_person_keeps_the_description_from_the_builder_until_it_leaves_the_row(self):
        edits = (("MABEL is HARRY", [row("TOM"), row("HARRY", YARD, "MABEL")], ["TOM", "HARRY", "MABEL"]),
                 ("HARRY is MABEL", [row("TOM"), row("MABEL", "HARRY", YARD)], ["TOM", "HARRY", "MABEL"]),
                 ("MABEL gets it, and HARRY is gone", [row("TOM"), row("MABEL", YARD)], ["MABEL"]),
                 # If HARRY was first in the row, the editor sends the same rows when the user types OTTO over HARRY.
                 ("OTTO gets it, and HARRY is gone", [row("TOM"), row("OTTO", YARD), row("MABEL")], ["TOM", "OTTO"]))
        for build, (label, rows, offered) in itertools.product(self.BUILDS_FOR_HARRY, edits):
            with self.subTest(build, edit=label):
                self.build_with_a_separated_description(build)
                self.edit_cast(*rows)
                self.assertEqual([(YARD, offered)], self.names())

    def test_the_voice_of_a_character_stays_on_offer_for_the_separated_description(self):
        """TOM had the lines of the description before the builder separated them. No edit of TOM changes that."""
        for build, (label, rows, offered) in itertools.product(self.BUILDS[:2], (
                ("nothing", [row("TOM"), row("MABEL")], [YARD]), ("a new name", [row("TOM REED", "TOM"), row("MABEL")], [YARD, "TOM REED"]),
                ("MABEL is TOM", [row("TOM", "MABEL")], [YARD, "MABEL"]), ("TOM is MABEL", [row("MABEL", "TOM")], [YARD, "MABEL"]))):
            with self.subTest(build, edit=label):
                self.build_with_a_separated_description(build)
                self.edit_cast(*rows, row("HARRY"), row(YARD))
                self.write_book({"TOM": OLD}, [YARD, "HARRY", "MABEL", "TOM REED"])
                self.assertEqual([("TOM", offered)], self.names())
        self.write_cast(row("HARRY", "TOM"), row(YARD), dropped_aliases=[dropped("TOM", YARD, _DESCRIPTION_JOIN_REASON)])
        self.edit_cast(row("HARRY"), row("TOM"), row(YARD))  # TOM is not HARRY
        self.assertEqual([("TOM", [YARD])], self.names())
        for name in (YARD, "OLD MAN"):
            self.write_cast(row("TOM"), row(name), row("THE GUARD"), dropped_aliases=[
                dropped("TOM", other, _DESCRIPTION_JOIN_REASON) for other in (name, "THE GUARD")])
            self.write_book({"TOM": OLD}, [name, "THE GUARD"])
            for names in ((name, "TOM"), ("TOM", name)):  # The user says who TOM is. That says nothing about the guard.
                with self.subTest(names=names):
                    self.edit_cast(row(*names), row("THE GUARD"))
                    self.assertEqual([("TOM", [name, "THE GUARD"])], self.names())

    def test_each_description_of_a_row_goes_with_the_row(self):
        old_names = [YARD, "THE OLD MAN"]
        self.write_cast(row("HARRY"), row("TOM"), row(*old_names), dropped_aliases=[dropped(name, "HARRY") for name in old_names])
        self.write_book(dict.fromkeys(old_names, OLD), ["HARRY", "TOM"])
        self.assertEqual([(name, ["HARRY"]) for name in old_names], self.names())
        self.edit_cast(row("HARRY"), row("TOM"), *map(row, old_names))  # still nobody
        self.assertEqual([(name, ["HARRY"]) for name in old_names], self.names())
        for owner in ("TOM", "OTTO"):  # OTTO is new
            self.edit_cast(*(row(name, *(old_names if name == owner else [])) for name in ("HARRY", "TOM", "OTTO")))
            self.write_book(dict.fromkeys(old_names, OLD), ["HARRY", "TOM", "OTTO"])
            self.assertEqual([(name, [owner]) for name in old_names], self.names())

    def test_a_second_description_without_a_record_is_not_the_owner(self):
        """The builder can leave THE BAKER in the row of the description, with a record only for each name that left it."""
        text = "Tom spoke. Harry spoke. Mabel spoke. A man in the yard waved. The baker waved. Tom and Harry laughed."
        both, tom, harry, mabel = [YARD, "THE BAKER"], row("TOM"), row("HARRY"), row("MABEL")
        for label, edited, offered in (
                ("MABEL gets the row", [tom, harry, row("MABEL", *both)], ["MABEL"]),
                ("MABEL in the row", [tom, harry, row(*both, "MABEL")], ["MABEL"]),
                ("TOM gets the row", [row("TOM", *both), harry, mabel], ["TOM"]),
                ("MABEL gets one of the two", [tom, harry, row("MABEL", YARD), row("THE BAKER")], ["MABEL"]),
                ("MABEL gets the other", [tom, harry, row(YARD), row("MABEL", "THE BAKER")], ["TOM", "HARRY"]),
                ("OTTO gets one of the two", [tom, harry, mabel, row("OTTO", YARD), row("THE BAKER")], ["OTTO"]),
                # These two can be a new name of the baker.
                ("OTTO gets the row", [tom, harry, mabel, row("OTTO", *both)], ["TOM", "HARRY", "OTTO"]),
                ("one more alias", [tom, harry, mabel, row(*both, "THE OLD BAKER")], ["TOM", "HARRY"])):
            with self.subTest(label):
                built = self.build_cast(text, [row(YARD, "TOM"), row(YARD, "THE BAKER"), row(YARD, "HARRY"), mabel])
                self.assertIn(row(*both), built["cast"])
                self.assertEqual({"TOM", "HARRY", YARD}, {item[key] for item in built["provenance"]["dropped_aliases"] for key in ("alias", "name")})
                self.write_book({YARD: OLD}, ["TOM", "HARRY", "MABEL", "OTTO"])
                self.assertEqual([(YARD, ["TOM", "HARRY"])], self.names())
                self.edit_cast(*edited)
                self.assertEqual([(YARD, offered)], self.names())
        guard, tall = ["THE GUARD", YARD], row("THE TALL MAN")
        for built, edited, offered in (
                (row("HARRY", *both), [harry, row("MABEL", *both)], ["MABEL"]),
                (row("HARRY", *both), [harry, row("MABEL", YARD)], ["MABEL"]),
                (row("HARRY", *both), [row("HARRY", *both, "MABEL")], ["TOM", "HARRY", "MABEL"]),
                (row("HARRY", *both), [row("HARRY REED", *both)], ["TOM", "HARRY REED"]),
                (row("HARRY", *both), [harry, row("OTTO", *both)], ["TOM", "OTTO"]),
                (row("HARRY", *both), [harry, row("OTTO", YARD)], ["TOM", "OTTO"]),
                (row("HARRY", *both), [harry, row("OTTO", YARD), row("THE BAKER")], ["OTTO"]),
                (row("THE GUARD", "HARRY", YARD), [harry, row(*guard, "THE OLD GUARD")], ["TOM"]),
                (row("THE GUARD", "HARRY", YARD), [harry, row("OTTO", *guard)], ["TOM", "OTTO"]),
                (row("THE GUARD", "HARRY", YARD), [harry, row("MABEL", *guard)], ["MABEL"]),
                (row(*both), [row("MABEL"), row(*both, "THE TALL MAN")], [])):
            with self.subTest(built=built, edited=edited):
                self.write_cast(tom, built, mabel, tall, dropped_aliases=[dropped("TOM", YARD, _DESCRIPTION_JOIN_REASON)])
                self.edit_cast(tom, *edited)
                self.write_book({YARD: OLD}, ["TOM", "HARRY", "MABEL", "OTTO", "HARRY REED"])
                self.assertEqual([(YARD, offered)] if offered else [], self.names())

    def test_a_label_without_an_article_goes_with_the_row(self):
        """The record of OLD MAN tells that the builder saw no clear name in him. Without a record, he can be a man such as HAL."""
        labels = [YARD, "OLD MAN"]
        for built, owner, offered in ((row(*labels), "MABEL", ["MABEL"]), (row("HARRY", *labels), "MABEL", ["MABEL"]),
                                      (row(*labels), "OTTO", ["TOM", "OTTO"])):
            for label in labels:
                with self.subTest(label, built=built, owner=owner):
                    self.write_cast(row("TOM"), built, row("MABEL"), dropped_aliases=[dropped(name, "TOM") for name in labels])
                    self.edit_cast(row("TOM"), row("HARRY"), row(owner, *labels))
                    self.write_book({label: OLD}, ["TOM", "MABEL", "OTTO"])
                    self.assertEqual([(label, offered)], self.names())
        self.write_cast(row("TOM"), row(*labels), row("MABEL"), dropped_aliases=[dropped("TOM", YARD, _DESCRIPTION_JOIN_REASON)])
        self.edit_cast(row("TOM"), row("MABEL", *labels))
        self.write_book({YARD: OLD}, ["TOM", "MABEL"])
        self.assertEqual([(YARD, ["TOM", "MABEL"])], self.names())

    def test_an_alias_that_changes_its_row_is_no_new_owner(self):
        """THE COOK is MABEL in the build. Without her, the label is one more alias of the baker or of OLD MAN."""
        for name, others in ((YARD, ["THE BAKER"]), ("OLD MAN", [])):
            for added, rest, offered in ((["THE COOK"], [row("MABEL")], ["TOM"]), (["MABEL"], [row("THE COOK")], ["MABEL"]),
                                         (["THE COOK", "MABEL"], [], ["MABEL"]), (["THE TALL MAN", "THE LODGER"], [row("MABEL", "THE COOK")], []),
                                         (["THE LODGER"], [row("MABEL", "THE COOK"), row("THE TALL MAN")], ["TOM"])):
                with self.subTest(name, added=added):
                    self.write_cast(row("TOM"), row(name, *others), row("MABEL", "THE COOK"), row("THE TALL MAN", "THE LODGER"),
                                    dropped_aliases=[dropped("TOM", name, _DESCRIPTION_JOIN_REASON)])
                    self.edit_cast(row("TOM"), row(name, *others, *added), *rest)
                    self.write_book({name: OLD}, ["TOM", "MABEL"])
                    self.assertEqual([(name, offered)] if offered else [], self.names())

    def test_a_description_that_stays_with_its_character_keeps_its_offers(self):
        """The user changes who else is in the row. That is no new owner of the description."""
        for name in (YARD, "OLD MAN"):
            guard, hal = [row("THE GUARD", "HARRY", name), row("MABEL")], [row("HARRY", "HAL", name)]
            for label, built, edited, offered in (
                    ("the guard is MABEL", guard, [row("HARRY", name), row("MABEL", "THE GUARD")], ["TOM", "HARRY"]),
                    ("the same, and a new name", guard, [row("HARRY REED", name), row("MABEL", "THE GUARD")], ["TOM", "HARRY REED"]),
                    ("the old woman is MABEL", [row(name, "THE OLD WOMAN"), row("MABEL")], [row(name), row("MABEL", "THE OLD WOMAN")], ["TOM"]),
                    ("HAL is not HARRY", hal, [row("HARRY"), row("HAL", name, "HAL REED")], ["TOM", "HAL"]),
                    ("HAL is MABEL", [*hal, row("MABEL")], [row("HARRY"), row("MABEL", "HAL", name)], ["TOM", "HAL", "MABEL"]),
                    ("HARRY is not HAL", hal, [row("HAL"), row("HARRY", name, "HARRY REED")], ["TOM", "HARRY", "HARRY REED"]),
                    ("the same, and a new name", hal, [row("HAL"), row("HARRY REED", name)], ["TOM", "HARRY REED"]),
                    ("a new name, and he is the tall man", [row("HARRY", name), row("THE TALL MAN")],
                     [row("HARRY REED", name, "THE TALL MAN")], ["TOM", "HARRY REED"]),
                    ("a new name, and he is MABEL", [row("HARRY", name), row("MABEL")],
                     [row("MABEL", "HARRY REED", name)], ["TOM", "HARRY REED", "MABEL"])):
                with self.subTest(label, name=name, built=built):
                    self.write_cast(row("TOM"), *built, dropped_aliases=[dropped("TOM", name, _DESCRIPTION_JOIN_REASON)])
                    self.edit_cast(row("TOM"), *edited)
                    self.write_book({name: OLD}, ["TOM", "HARRY", "HAL", "HARRY REED", "MABEL"])
                    self.assertEqual([(name, offered)], self.names())

    def test_a_new_character_can_be_the_old_one_with_a_new_name(self):
        """The rows of the build don't tell who OTTO is, if a name of the row is gone. So TOM keeps the offer. MABEL is not HARRY."""
        for label, built, edits in (("HAL is gone", row("HARRY", "HAL", YARD), [[row("HARRY")]]),
                                    ("HARRY got a new name", row("HARRY", YARD), [[row("HARRY REED", YARD)], [row("HARRY REED")]])):
            for owner, offered in (("OTTO", ["TOM", "OTTO"]), ("MABEL", ["MABEL"])):
                with self.subTest(label, owner=owner):
                    self.write_cast(row("TOM"), built, row("MABEL"), dropped_aliases=[dropped("TOM", YARD, _DESCRIPTION_JOIN_REASON)])
                    for rows in edits[:-1]:
                        self.edit_cast(row("TOM"), *rows, row("MABEL"))
                    self.edit_cast(row("TOM"), *edits[-1], *(row(name, *[YARD] * (name == owner)) for name in ("MABEL", "OTTO")))
                    self.write_book({YARD: OLD}, ["TOM", "HARRY", "HARRY REED", "MABEL", "OTTO"])
                    self.assertEqual([(YARD, offered)], self.names())

    def test_a_character_can_have_a_name_that_the_builder_did_not_see_as_one(self):
        """WILL and MIA are also words, and A can be an initial. A new alias of such a character changes nothing."""
        for name in ("WILL", "MIA REED", "A. J. RAFFLES", "A J RAFFLES", "A J. RAFFLES", "THE", "THEO", "ANNA"):
            with self.subTest(name):
                self.write_cast(row(name, YARD), row("HARRY", "THE GUARD"), row("TOM"), dropped_aliases=[
                    dropped("TOM", YARD, _DESCRIPTION_JOIN_REASON), dropped(name, "THE GUARD", _SHARED_DESCRIPTION_REASON)])
                self.edit_cast(row(name + " SENIOR", name, YARD), row("HARRY", "THE GUARD"), row("TOM"))
                self.write_book({YARD: OLD, name: BASS}, ["TOM", "HARRY", name + " SENIOR"])
                self.assertEqual([(YARD, ["TOM", name + " SENIOR"]), (name, ["HARRY", name + " SENIOR"])], self.names())

    def test_each_label_of_a_record_can_be_a_description(self):
        for label, rows, offered in (("HARRY is MABEL", [row("MABEL", "HARRY", YARD)], ["THE DOCTOR", "HARRY", "MABEL"]),
                                     ("MABEL gets it", [row("HARRY"), row("MABEL", YARD)], ["MABEL"]),
                                     ("OTTO gets it", [row("HARRY"), row("MABEL"), row("OTTO", YARD)], ["OTTO"])):
            for labels in (("THE DOCTOR", YARD), (YARD, "THE DOCTOR")):
                with self.subTest(label, record=labels):
                    self.write_cast(row("HARRY", YARD), row("MABEL"), row("THE DOCTOR"),
                                    dropped_aliases=[dropped(*labels, _SHARED_DESCRIPTION_REASON)])
                    self.edit_cast(*rows, row("THE DOCTOR"))
                    self.write_book({YARD: OLD}, ["THE DOCTOR", "HARRY", "MABEL", "OTTO"])
                    self.assertEqual([(YARD, offered)], self.names())

    def test_a_label_without_an_article_can_be_a_name(self):
        """So OTTO can be the new name of OLD MAN, and TOM keeps the offer. MABEL was another character in the build."""
        for name, names, offered in (("OLD MAN", ["MABEL", "OLD MAN"], ["MABEL"]), ("OLD MAN", ["OLD MAN", "MABEL"], ["MABEL"]),
                                     ("OLD MAN", ["OTTO", "OLD MAN"], ["TOM", "OTTO"]), ("OLD MAN", ["OLD MAN", "OTTO"], ["TOM", "OTTO"]),
                                     ("OLD MAN", ["OTTO", "OLD MAN", "MABEL"], ["MABEL", "OTTO"]),
                                     ("AN OLD MAN", ["MABEL", "AN OLD MAN"], ["MABEL"]),
                                     ("AN OLD MAN", ["AN OLD MAN", "MABEL"], ["MABEL"]), ("AN OLD MAN", ["OTTO", "AN OLD MAN"], ["OTTO"]),
                                     ("THE G-MAN", ["OTTO", "THE G-MAN"], ["OTTO"]), ("A 9-YEAR-OLD BOY", ["OTTO", "A 9-YEAR-OLD BOY"], ["OTTO"]),
                                     ("A 9 YEAR OLD BOY", ["OTTO", "A 9 YEAR OLD BOY"], ["OTTO"]),
                                     ("THE M.P.", ["OTTO", "THE M.P."], ["OTTO"]), ("A T-SHIRT VENDOR", ["OTTO", "A T-SHIRT VENDOR"], ["OTTO"]),
                                     ("A U.S. MARSHAL", ["OTTO", "A U.S. MARSHAL"], ["OTTO"]),
                                     ("A J RAFFLES", ["OTTO", "A J RAFFLES"], ["TOM", "OTTO"])):
            for labels, reason in ((("TOM", name), _DESCRIPTION_JOIN_REASON), ((name, "TOM"), _SHARED_DESCRIPTION_REASON)):
                with self.subTest(names=names, record=labels):
                    self.write_cast(row("TOM"), row(name), row("MABEL"), dropped_aliases=[dropped(*labels, reason)])
                    self.edit_cast(row("TOM"), row(*names))
                    self.write_book({name: OLD}, ["TOM", "MABEL", "OTTO"])
                    self.assertEqual([(name, offered)], self.names())

    def test_the_place_in_the_record_can_be_wrong_for_a_label_without_an_article(self):
        """A legacy record without explicit kinds has no book text. An old cast can have TOM in the place of a description,
        and an opaque label like WILL in the place of a name, while a detectable article-free description like OLD MAN still
        closes the old offer when reassigned (#4780)."""
        for alias, name, reason, offered in (("HARRY", "TOM", _DESCRIPTION_JOIN_REASON, ["MABEL"]),
                                             ("THE BAKER", "WILL", _SHARED_DESCRIPTION_REASON, ["THE BAKER", "MABEL"]),
                                             ("THE BAKER", "OLD MAN", _SHARED_DESCRIPTION_REASON, ["MABEL"])):
            with self.subTest(name):
                self.write_cast(row(alias), row(name), row("MABEL"), dropped_aliases=[dropped(alias, name, reason)])
                self.edit_cast(row(alias), row("MABEL", name))
                self.write_book({name: OLD}, [alias, "MABEL"])
                self.assertEqual([(name, offered)], self.names())

    def test_a_clear_name_can_be_in_the_place_of_a_description(self):
        """MABEL had the shared label and TOBY HART here, so each record has her name last. A merge of her row is no new owner."""
        text = "Mabel spoke. Miss Vane spoke. Toby Hart spoke. A man in the crowd waved. The guard waved."
        crowd, mabel, vane = "A MAN IN THE CROWD", row("MABEL"), row("MISS VANE")
        for names in (("MISS VANE", "MABEL"), ("MABEL", "MISS VANE")):
            with self.subTest(names=names):
                built = self.build_cast(text, [row(crowd, "MABEL", "THE GUARD")], [mabel, vane], [row(crowd, "TOBY HART", "THE GUARD")])
                self.assertIn(
                    {**dropped("TOBY HART", "MABEL", _DESCRIPTION_JOIN_REASON), "alias_kind": "name", "name_kind": "name"},
                    built["provenance"]["dropped_aliases"],
                )
                self.write_book({"MABEL": OLD}, ["MISS VANE", "TOBY HART"])
                self.assertEqual([("MABEL", ["TOBY HART"])], self.names())
                self.edit_cast(row(*names), *(item for item in built["cast"] if item["name"] not in names))
                self.assertEqual([("MABEL", ["MISS VANE", "TOBY HART"])], self.names())

    def test_a_record_of_a_group_can_have_a_name_or_the_description_last(self):
        """The builder writes the same reason for TOM in the row of HARRY and of THE MEN. So OLD MEN can also be a name."""
        for name, rows, offered in (("HARRY", [row("HARRY REED", "HARRY"), row("MABEL")], ["TOM", "HARRY REED"]),
                                    ("HARRY", [row("HARRY", "MABEL")], ["TOM", "MABEL"]),
                                    ("OLD MEN", [row("MABEL", "OLD MEN")], ["TOM", "MABEL"]),
                                    ("THE MEN", [row("MABEL", "THE MEN")], ["MABEL"]),
                                    ("THE MEN", [row("THE MEN", "MABEL")], ["MABEL"])):
            with self.subTest(name, rows=rows):
                self.write_cast(row("TOM"), row(name), row("MABEL"), dropped_aliases=[dropped("TOM", name, _GROUP_MERGE_DROPPED_REASON)])
                self.edit_cast(row("TOM"), *rows)
                self.write_book({name: OLD}, ["TOM", "MABEL", "HARRY REED"])
                self.assertEqual([(name, offered)], self.names())

    def test_an_edit_does_not_change_the_offers_of_a_disputed_name(self):
        """A dispute is over when the name gets a row. Until then, a new name or a merge of another character is no answer."""
        for rows, offered in (([row("TOM REED", "TOM"), row("HARRY"), row("MABEL")], [YARD, "TOM REED"]),
                              ([row("HARRY"), row("MABEL", "TOM")], [YARD, "MABEL"])):
            with self.subTest(rows=rows):
                self.write_cast(row("TOM"), row("HARRY"), row("MABEL"), contested_aliases=[{"key": "amanintheyard", "label": YARD}],
                                dropped_aliases=[dropped(YARD, "TOM", DISPUTED), dropped(YARD, "HARRY", DISPUTED)])
                self.edit_cast(*rows)
                self.write_book({"TOM": OLD}, [YARD, "MABEL", "TOM REED"])
                self.assertEqual([("TOM", offered)], self.names())
        self.write_cast(row("TOM"), row("THE OLD MAN"), row("MABEL"), contested_aliases=[{"key": "amanintheyard", "label": YARD}],
                        dropped_aliases=[dropped("TOM", "THE OLD MAN", _DESCRIPTION_JOIN_REASON), dropped(YARD, "THE OLD MAN", DISPUTED)])
        self.edit_cast(row("TOM"), row("MABEL", "THE OLD MAN"))  # The man in the yard can still be the old man.
        self.write_book({"THE OLD MAN": OLD}, ["TOM", YARD, "MABEL"])
        self.assertEqual([("THE OLD MAN", [YARD, "MABEL"])], self.names())

    def test_a_roster_edit_that_is_undone_brings_the_offers_back(self):
        for build in self.BUILDS:
            with self.subTest(build):
                built = self.build_with_a_separated_description(build)
                for owner in ("MABEL", "OTTO"):
                    self.edit_cast(*(row(name, *[YARD] * (name == owner)) for name in ("TOM", "HARRY", "MABEL", "OTTO")))
                    self.assertEqual([(YARD, [owner])], self.names())
                self.edit_cast(*built)
                self.assertEqual([(YARD, ["TOM", "HARRY"])], self.names())

    def test_an_edited_cast_without_readable_rows_of_its_build_keeps_the_offers(self):
        """An edit before #4690 left no such rows. Nobody knows then who put the description where it is."""
        for rows in (None, 5, [], [5], [{"name": 5}], [row("TOM"), row("TOM")], {"cast": 5}):
            with self.subTest(rows=rows):
                self.write_cast(row("TOM"), row("MABEL", YARD), dropped_aliases=[dropped(YARD, "TOM")], edited="2026-12-30", built_cast=rows)
                self.write_book({YARD: OLD}, ["TOM", "MABEL"])
                self.assertEqual([(YARD, ["TOM", "MABEL"])], self.names())

    def test_an_edit_counts_in_a_cast_that_an_older_version_edited(self):
        for old_rows in ([row("TOM"), row("HARRY"), row(YARD), row("MABEL")], [row("TOM"), row("HARRY", YARD), row("MABEL")]):
            with self.subTest(rows=old_rows):
                self.write_cast(*old_rows, dropped_aliases=[dropped(YARD, "TOM"), dropped(YARD, "HARRY")], edited="2026-12-30")
                self.write_book({YARD: OLD}, ["TOM", "HARRY", "MABEL"])
                self.edit_cast(*old_rows, row("OTTO"))
                self.assertEqual([(YARD, ["TOM", "HARRY"])], self.names())
                self.edit_cast(row("TOM"), row("HARRY"), row("MABEL", YARD))
                self.assertEqual([(YARD, ["MABEL"])], self.names())

    def test_an_edit_can_replace_a_cast_with_a_lone_surrogate(self):
        gone = [dropped(YARD, "TOM")]
        for damaged in (row("\ud800"), row("MABEL", "AL\udfff")):
            with self.subTest(damaged=damaged):
                path = Path(self.write_cast(row("TOM"), dropped_aliases=gone))
                previous = json.loads(path.read_text(encoding="utf-8"))
                previous["cast"].append(damaged)
                path.write_text(json.dumps(previous), encoding="utf-8")
                clean = [row("TOM"), row("MABEL", "STAR 🌟")]
                self.edit_cast(*clean)
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(clean, saved["cast"])
                self.assertEqual(gone, saved["provenance"]["dropped_aliases"])
                self.assertNotIn("built_cast", saved["provenance"])
                self.edit_cast(row("TOM"))
                self.assertEqual(clean, json.loads(path.read_text(encoding="utf-8"))["provenance"].get("built_cast"))

    def test_the_first_edit_keeps_the_rows_of_the_build(self):
        gone, extra = [dropped(YARD, "TOM")], {**row("TOM"), "note": [[["deep"]]]}
        path = self.write_cast(extra, row(YARD), dropped_aliases=gone)
        for rows in ([row("TOM", YARD)], [row("TOM"), row("MABEL", YARD)]):
            self.edit_cast(*rows)
            saved = json.loads(Path(path).read_text(encoding="utf-8"))
            self.assertEqual((rows, [row("TOM"), row(YARD)], gone),
                             (saved["cast"], saved["provenance"]["built_cast"], saved["provenance"]["dropped_aliases"]))
        for label, content in (("no name left a row", {"cast": [row("TOM")], "provenance": {"written": 1}}),
                               ("no provenance", {"cast": [row("TOM")]}), ("a list that a person wrote", [row("TOM")]),
                               ("a cast that generation refuses", {"cast": [row("TOM"), row("TOM")], "provenance": {"dropped_aliases": gone}})):
            with self.subTest(label):
                atomic_json_write(content, path)
                self.edit_cast(row("TOM"), row("MABEL", YARD))
                self.assertNotIn("built_cast", json.loads(Path(path).read_text(encoding="utf-8"))["provenance"])

    def test_a_wide_row_of_the_build_does_not_take_memory_for_each_alias_again(self):
        """The aliases of one row have the same row. With a copy for each alias, 1,000 aliases took 33 MB for one answer."""
        aliases = [f"ALIAS {number}" for number in range(1000)]
        path = self.write_cast(row("TOM"), row("MABEL"), row(YARD, *aliases), dropped_aliases=[dropped(YARD, "TOM")])
        self.edit_cast(row("TOM"), row("MABEL", YARD))
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        self.assertEqual(aliases, document["provenance"]["built_cast"][2]["aliases"])
        tracemalloc.start()
        try:
            offers = voice_library.get_earlier_voices(document, {YARD: OLD}, ["TOM", "MABEL"])
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertEqual([{"name": YARD, "speakers": ["MABEL"]}], offers)
        self.assertLess(peak, 4 * 1024**2)

    PLACES = (None, YARD, "TOM", "HARRY", "MABEL")

    @given(built=st.sampled_from(PLACES), before=st.sampled_from(PLACES), now=st.sampled_from(PLACES), led=st.booleans(), leads=st.booleans(),
           claims=st.dictionaries(st.sampled_from(("TOM", "HARRY", "MABEL")), st.sampled_from(SEPARATED), min_size=1))
    @example(built=YARD, before=YARD, now="MABEL", led=False, leads=False, claims=dict.fromkeys(("TOM", "HARRY"), _DESCRIPTION_JOIN_REASON))
    @example(built=YARD, before=YARD, now="MABEL", led=False, leads=True, claims=dict.fromkeys(("TOM", "HARRY"), _SHARED_DESCRIPTION_REASON))
    @example(built="HARRY", before="MABEL", now="HARRY", led=False, leads=True, claims={"TOM": _DESCRIPTION_JOIN_REASON})
    @example(built=None, before="TOM", now=YARD, led=False, leads=False, claims=dict.fromkeys(("TOM", "HARRY"), _SHARED_DESCRIPTION_REASON))
    def test_only_a_new_owner_of_the_description_decides_whose_voice_it_is(self, built, before, now, led, leads, claims):
        """Whatever the builder wrote and the user saved in between, the last save counts. ``led`` and ``leads``: the
        description is the main name of the row that it shares, in the cast of the builder and in the last save."""
        speakers = ["TOM", "HARRY", "MABEL"]

        def rows(owner, leads=False):
            shared = row(YARD, owner) if leads else row(owner, YARD)
            return [*(shared if name == owner else row(name) for name in speakers), *[row(YARD)] * (owner == YARD)]
        # The builder writes the description first for one reason and last for the others.
        gone = [dropped(*((YARD, name) if reason == _SHARED_DESCRIPTION_REASON else (name, YARD)), reason) for name, reason in claims.items()]
        self.write_cast(*rows(built, led), dropped_aliases=gone)
        self.write_book({YARD: OLD}, speakers)
        offered = [name for name in speakers if name in claims or name == built]
        self.assertEqual([(YARD, offered)], self.names())
        self.edit_cast(*rows(before))
        self.edit_cast(*rows(now, leads))
        if now in (None, YARD):
            offered = [name for name in speakers if name in claims]
        elif now != built:
            offered = [name for name in speakers if name == now]
        self.assertEqual([(YARD, offered)] if offered else [], self.names())

    def test_a_book_without_a_readable_source_has_no_offers(self):
        self.write_cast(row("MR. HOLT", "THE GARDENER"))
        before = self.write_book({"THE GARDENER": OLD}, ["MR. HOLT"])
        with patch.object(voice_library, "get_cast_list_path", side_effect=PermissionError("private")):
            self.assertEqual([], self.names())
            self.assertEqual(409, self.give("THE GARDENER", "MR. HOLT").status_code)
        self.assertEqual(before, self.config.read_bytes())


class GiveTests(OfferCase):
    def test_the_character_gets_the_voice_and_persona_and_the_old_card_stays(self):
        self.write_cast(row("TOM"), row("HARRY"), dropped_aliases=[dropped("A MAN IN THE YARD", "TOM"), dropped("A MAN IN THE YARD", "HARRY")])
        kept = {"candidates": [{**ERIC, "candidate_id": "mine"}]}
        before = {"A MAN IN THE YARD": OLD, "TOM": {**PLAIN, **kept}, "HARRY": PLAIN, "ANNA": BASS}
        self.write_book(before, ["TOM", "HARRY", "ANNA"])
        self.assertEqual([("A MAN IN THE YARD", ["TOM", "HARRY"])], self.names())
        response = self.give("A MAN IN THE YARD", "TOM")
        self.assertEqual((200, {"status": "applied", "name": "A MAN IN THE YARD", "speaker": "TOM"}),
                         (response.status_code, response.json()), response.text)
        after = self.read_voices()
        self.assertEqual({name: card for name, card in before.items() if name != "TOM"},
                         {name: card for name, card in after.items() if name != "TOM"})
        self.assertEqual(OLD, {field: after["TOM"][field] for field in OLD})
        self.assertIn("mine", [item["candidate_id"] for item in after["TOM"]["candidates"]])
        self.assertEqual([], self.names())  # the voice belongs to one of the two

    def test_a_character_without_a_card_gets_one(self):
        for old_name, speaker in (("THE GARDENER", "MR. HOLT"), ("庭師", "ホルト"), ("L'ÉTRANGER", "ANDRÉ")):
            with self.subTest(speaker):
                self.write_cast(row(speaker, old_name))
                self.write_book({old_name: OLD}, [speaker])
                self.assertEqual(200, self.give(old_name, speaker).status_code)
                self.assertEqual({old_name, speaker}, {*self.read_voices()})
                self.assertEqual("tenor", self.read_voices()[speaker]["adapter_id"])

    def test_a_stale_offer_is_refused_even_when_its_names_stay_eligible(self):
        for edit in ("voice", "persona", "cast", "source"):
            with self.subTest(edit=edit):
                self.write_cast(row("MR. HOLT", "THE GARDENER"))
                self.write_book({"THE GARDENER": OLD}, ["MR. HOLT"])
                token = self.get_offers()["book_token"]
                if edit == "cast":
                    self.write_cast(row("MR. HOLT", "THE GARDENER"), row("ANNA"))
                elif edit == "source":
                    self.source.write_text("Another synthetic text.", encoding="utf-8")
                    self.write_cast(row("MR. HOLT", "THE GARDENER"))
                else:
                    changed = {**OLD, **(BASS if edit == "voice" else {"description": "A new description."})}
                    self.write_book({"THE GARDENER": changed}, ["MR. HOLT"])
                self.assertEqual([("THE GARDENER", ["MR. HOLT"])], self.names())
                before = self.config.read_bytes()
                response = self.give("THE GARDENER", "MR. HOLT", token)
                self.assertEqual((409, CHANGED), (response.status_code, response.json().get("message_key")))
                self.assertEqual(before, self.config.read_bytes())
                self.assertEqual(200, self.give("THE GARDENER", "MR. HOLT").status_code)

    def test_an_offer_that_named_more_characters_is_refused(self):
        self.write_cast(row("TOM"), row("HARRY"), dropped_aliases=[dropped(YARD, "TOM"), dropped(YARD, "HARRY")])
        self.write_book({YARD: OLD}, ["TOM", "HARRY"])
        token = self.get_offers()["book_token"]
        self.write_book({YARD: OLD, "HARRY": BASS}, ["TOM", "HARRY"])
        self.assertEqual([(YARD, ["TOM"])], self.names())
        self.assertEqual(409, self.give(YARD, "TOM", token).status_code)
        self.assertEqual(200, self.give(YARD, "TOM").status_code)

    def test_the_cast_list_cannot_change_between_the_check_and_the_copy(self):
        path = self.write_cast(row("MR. HOLT", "THE GARDENER"))
        before = self.write_book({"THE GARDENER": OLD}, ["MR. HOLT"])
        token = self.get_offers()["book_token"]
        with file_lock(path):  # somebody edits the cast list
            response = self.give("THE GARDENER", "MR. HOLT", token)
        self.assertEqual((409, "error.book.busy"), (response.status_code, response.json().get("message_key")), response.text)
        self.assertEqual(before, self.config.read_bytes())
        copy, tries = voice_library._apply_cast_mapping, []

        def try_to_edit(*args):
            with self.assertRaises(TimeoutError), file_lock(path, timeout=0):
                pass
            tries.append(args)
            return copy(*args)
        with patch.object(voice_library, "_apply_cast_mapping", side_effect=try_to_edit):
            self.assertEqual(200, self.give("THE GARDENER", "MR. HOLT", token).status_code)
        self.assertEqual(1, len(tries))

    def test_a_voice_that_is_no_longer_on_offer_is_refused(self):
        def cast():
            self.write_cast(row("MR. HOLT", "THE GARDENER"), row("ANNA"))

        def book(**voices):
            self.write_book({"THE GARDENER": OLD, **voices}, ["MR. HOLT", "ANNA"])
        for label, change, name, speaker in (
                ("another cast list", lambda: self.write_cast(row("MR. HOLT"), row("ANNA")), "THE GARDENER", "MR. HOLT"),
                ("no cast list", lambda: shutil.rmtree(self.root / "cast_lists"), "THE GARDENER", "MR. HOLT"),
                ("another voice", lambda: book(**{"MR. HOLT": BASS}), "THE GARDENER", "MR. HOLT"),
                ("another script", lambda: self.write_book({"THE GARDENER": OLD}, ["ANNA", "MR. HOLT"]), "THE GARDENER", "MR. HOLT"),
                ("no script", self.script.unlink, "THE GARDENER", "MR. HOLT"),
                ("a character that is not on offer", lambda: None, "THE GARDENER", "ANNA"),
                ("a voice that is not on offer", lambda: None, "ANNA", "MR. HOLT"),
                ("a voice that does not exist", lambda: None, "ZOE", "MR. HOLT")):
            with self.subTest(label):
                cast()
                book()
                token = self.get_offers()["book_token"]
                change()
                before = self.config.read_bytes()
                response = self.give(name, speaker, token)
                self.assertEqual((409, CHANGED, CATALOGS["en"][CHANGED]), (
                    response.status_code, response.json().get("message_key"), response.json()["detail"]), response.text)
                self.assertEqual(before, self.config.read_bytes())
        cast()
        book()
        for token in ("0" * 64, "f" * 64):
            with self.subTest(token=token):
                self.assertEqual(409, self.give("THE GARDENER", "MR. HOLT", token).status_code)

    def test_a_busy_book_is_refused_and_nothing_is_written(self):
        self.write_cast(row("MR. HOLT", "THE GARDENER"))
        before = self.write_book({"THE GARDENER": OLD}, ["MR. HOLT"])
        token = self.get_offers()["book_token"]
        with patch.object(voice_library, "ensure_book_state", side_effect=TimeoutError("private")), \
                collisions.api_client(voice_library.router) as client:
            for response in (client.get(OFFERS), self.give("THE GARDENER", "MR. HOLT", token)):
                self.assertEqual((409, "error.book.busy"), (response.status_code, response.json().get("message_key")), response.text)
        self.assertEqual(before, self.config.read_bytes())


class PageTests(OfferCase):
    def get_page(self, locale="en", **values):
        return run_page(locale, **values)

    def text(self, locale, key, **values):
        return CATALOGS[locale]["voice.earlier." + key].format(**values)

    def test_the_page_shows_each_offer_and_gives_the_voice(self):
        self.write_cast(row("TOM"), row("HARRY"), row("MR. HOLT", "THE GARDENER"),
                        dropped_aliases=[dropped("A MAN IN THE YARD", "TOM"), dropped("A MAN IN THE YARD", "HARRY")])
        self.write_book({"A MAN IN THE YARD": OLD, "THE GARDENER": BASS}, ["TOM", "HARRY", "MR. HOLT"])
        offers = self.get_offers()
        self.assertEqual(["A dry old gardener.", ""], [offer["persona"] for offer in offers["offers"]])
        for locale in ("en", "es-419", "ja", "zh-CN"):
            with self.subTest(locale):
                give = [self.text(locale, "give", speaker=speaker) for speaker in ("TOM", "HARRY", "MR. HOLT")]
                many = self.text(locale, "intro.several", name="A MAN IN THE YARD", speakers="TOM, HARRY")
                one = self.text(locale, "intro.single", name="THE GARDENER", speakers="MR. HOLT")
                page = self.get_page(locale, offers=[offers, {"book_token": "", "offers": []}], give=give[1])
                self.assertEqual([[[many, "“A dry old gardener.”"], give[:2]], [[one], give[2:]]], page["panel"])
                self.assertEqual([["observe", "voices-list", {"childList": True}], ["flush"],
                                  [OFFERS + "/apply", {"book_token": offers["book_token"], "name": "A MAN IN THE YARD", "speaker": "HARRY"}],
                                  ["reload"]], page["sent"])
                self.assertEqual((True, []), (page["disabled"], page["after"]))
                self.assertEqual([["success", self.text(locale, "done", speaker="HARRY", name="A MAN IN THE YARD")]], page["toasts"])

    def test_a_refusal_is_shown_and_the_offers_load_again(self):
        self.write_cast(row("MR. HOLT", "THE GARDENER"))
        self.write_book({"THE GARDENER": OLD}, ["MR. HOLT"])
        page = self.get_page(offers=[self.get_offers()] * 2, give="Give to MR. HOLT", refused="Changed.")
        self.assertEqual(([["Give the old voice", "Changed."]], []), (page["errors"], page["toasts"]))
        self.assertEqual(page["panel"], page["after"])
        self.assertEqual(["reload"], page["sent"][-1])
        # The voice was given, but the cards cannot load again: both are said, and the offers still follow.
        page = self.get_page(offers=[self.get_offers(), {"book_token": "", "offers": []}], give="Give to MR. HOLT", reloadFails=True)
        self.assertEqual(([["Voice reload failed", "No reload."]], ["success"], []),
                         (page["errors"], [kind for kind, _ in page["toasts"]], page["after"]))

    def test_the_page_works_when_the_offers_do_not_load_and_shows_the_newest_answer(self):
        offer = {"name": "THE GARDENER", "speakers": ["MR. HOLT"], "persona": ""}
        failed = self.get_page(offers=[])
        self.assertEqual(([], []), (failed["panel"], failed["errors"]))
        self.assertEqual(1, len(failed["logs"]))
        late = {"book_token": "", "offers": [offer], "slow": True}
        self.assertEqual([], self.get_page(offers=[late, {"book_token": "", "offers": []}], redraws=2)["panel"])
