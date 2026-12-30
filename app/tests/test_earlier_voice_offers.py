"""The old voice is on offer when a rebuilt cast list renames or separates a character (#3777).

A new script has new names, so the card of the old name has a voice and no lines. The cast list knows which characters
the old name belongs to. The tests send the real requests and run the real page code. All text is synthetic.
"""
import io
import json
from pathlib import Path
import shutil
from unittest.mock import patch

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
