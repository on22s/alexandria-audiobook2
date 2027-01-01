"""Two characters never share a cast row because replies used one description for both of them (#3720).

Each test runs the real cast command on scripted replies. All text is invented.
"""
import io
import json
import tempfile
import unittest
from itertools import permutations, product
from pathlib import Path
from unittest.mock import patch

import paul_cast_identity
import paul_cast_names
from cast_list import get_cast_attested_in_source, get_cast_without_chance_joins
from paul_cast_names import _ATTESTATION_TOKEN_CACHE, _get_attestation_tokens
from tests.refactor_patch_helpers import patch_family
from tests import test_incremental_cast as inc_fixtures
from tests.test_incremental_cast import Client
import badigadi_artifacts
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family

YARD = "A MAN IN THE YARD"
SHARED = "the two names share this label"
JOINED = "only a description joins the two names"


def write_passage(names, others=(), sentence="Now {} spoke."):
    return " ".join(sentence.format(label) for label in (*names, *others))


def write_novel(capitals, share=1, sentences=200):
    """Some hundred different invented words. With ``capitals``, every third one has a capital, like the German nouns.
    With a ``share``, only that part of the nouns has one."""
    words = ["".join(letters) for letters in product("bdfgk", "aeiou", "lmnrt", "aeiou")]
    rows = zip(words[:200], words[200:400], words[400:600], strict=True)
    return " ".join(f"so {word} {other} {noun.title() if capitals and number % 10 < 10 * share else noun}."
                    for number, (word, other, noun) in enumerate(rows) if number < sentences)


class ChanceJoinTests(unittest.TestCase):
    def build(self, windows, text, second_replies=()):
        """Run the cast command. One window is a whole-book build. Return the saved cast, the drop report and the prompts.
        ``second_replies`` has the rows for a window that the build sends again."""
        from three_pass_generate import load_cast
        client, second, seen = Client([]), dict(second_replies), set()

        def answer(_):
            prompt = client.requests[-1]["messages"][0]["content"]
            if "PASSAGES:\n" in prompt:     # A question about two names. This model doesn't know.
                client.replies = iter([[]])
                return
            index = int(prompt.rsplit("Window ", 1)[1][0]) if len(windows) > 1 else 0
            rows = windows[index] if index not in seen or index not in second else second[index]
            seen.add(index)
            client.replies = iter([[{"name": name, "aliases": aliases} for name, aliases in rows]])

        client.action = answer
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            parts = [f"Window {index}. {text}\n\n" for index in range(len(windows))]
            source.write_text("".join(parts), encoding="utf-8")
            mode = ["--incremental", "--source-chars", str(len(parts[0]))] if len(windows) > 1 else ["--no-incremental"]
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / "responses.log")):
                self.log = io.StringIO()
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, *mode, "--no-strip-front-matter", output=self.log)
            self.assertEqual(0, code)
            load_cast(out)      # The next step must accept the file.
            data = json.loads(out.read_text(encoding="utf-8"))
        return ({row["name"]: row["aliases"] for row in data["cast"]},
                [(row["alias"], row["name"], row["reason"]) for row in data["provenance"].get("dropped_aliases", [])],
                [prompt for request in client.requests if "PASSAGES:\n" not in (prompt := request["messages"][0]["content"])])

    def assert_cast(self, expected, windows, text, second_replies=()):
        cast, dropped, _ = self.build(windows, text, second_replies)
        self.assertEqual(expected, cast)
        return dropped

    def test_one_description_for_two_men_joins_nobody(self):
        text = write_passage(["Tom", "Harry"], ["a man in the yard"])
        apart = {YARD: [], "TOM": [], "HARRY": []}
        self.assertEqual([("TOM", YARD, JOINED), ("HARRY", YARD, JOINED)],
                         self.assert_cast(apart, [[(YARD, ["TOM"]), (YARD, ["HARRY"])]], text))
        self.assertEqual([(YARD, "TOM", SHARED), ("HARRY", YARD, JOINED)],
                         self.assert_cast(apart, [[("TOM", [YARD])], [(YARD, ["HARRY"])]], text))

    def test_a_later_reply_with_the_roster_name_and_another_name_is_a_question(self):
        """Two people can be the guest. Without an answer the two names stay apart (#3799)."""
        text = write_passage(["Hawley", "Griffin", "Miss Vane"], ["the guest"])
        for windows in ([[("THE GUEST", [])], [("THE GUEST", ["HAWLEY"])], [("THE GUEST", ["GRIFFIN"])]],
                        [[("THE GUEST", ["HAWLEY"])], [("MISS VANE", [])], [("THE GUEST", ["GRIFFIN"])]],
                        [[("THE GUEST", ["HAWLEY"])], [("The  guest.", ["GRIFFIN"])]]):
            with self.subTest(windows=windows):
                cast, dropped, prompts = self.build([*windows, []], text)
                self.assertEqual({"THE GUEST": [], "HAWLEY": [], "GRIFFIN": []}, {name: cast[name] for name in ("THE GUEST", "HAWLEY", "GRIFFIN")})
                self.assertEqual([("HAWLEY", "THE GUEST", JOINED), ("GRIFFIN", "THE GUEST", JOINED)], dropped)
                self.assertIn("HAWLEY and GRIFFIN share the label THE GUEST.", self.log.getvalue())
                self.assertIn('{"name": "HAWLEY", "aliases": []}', prompts[-1])
        # An alias as the row's name says nothing about the roster's person.
        self.assert_cast({"HAWLEY": [], "THE GUEST": [], "GRIFFIN": []},
                         [[("HAWLEY", ["THE GUEST"])], [("THE GUEST", ["GRIFFIN"])]], text)

    def test_the_next_prompt_shows_two_men_and_their_later_aliases_stay_apart(self):
        text = write_passage(["Tom", "Harry", "Hal", "Tommy"], ["a man in the yard"])
        windows = [[("TOM", [YARD])], [(YARD, ["HARRY"])], [("HARRY", ["HAL"])], [("TOM", ["TOMMY"])]]
        cast, _, prompts = self.build(windows, text)
        self.assertEqual({"TOM": ["TOMMY"], YARD: [], "HARRY": ["HAL"]}, cast)
        self.assertIn("Cast window 3/4", self.log.getvalue())
        self.assertIn("3 established people", self.log.getvalue().split("Cast window 3/4", 1)[1].splitlines()[0])
        for prompt, roster in zip(prompts[1:], ({"TOM": [YARD]}, {"TOM": [], YARD: [], "HARRY": []},
                                                {"TOM": [], YARD: [], "HARRY": ["HAL"]}), strict=True):
            self.assertIn(json.dumps([{"name": name, "aliases": aliases} for name, aliases in roster.items()]), prompt)

    def test_a_later_reply_that_lists_both_men_keeps_the_aliases_of_each(self):
        text = write_passage(["Tom", "Harry", "Hal", "Tommy"], ["a man in the yard"])
        apart = {"TOM": [], YARD: [], "HARRY": ["HAL"]}
        first = [[("TOM", [YARD])], [(YARD, ["HARRY", "HAL"])]]
        for later in ([[("TOM", []), ("HARRY", [])]], [[("TOM", []), ("HARRY", ["HAL"])]], [[("HARRY", ["HAL"]), (YARD, []), ("TOM", [])]],
                      [[("TOM", []), ("HARRY", [])], [("HARRY", ["HAL"])]]):
            with self.subTest(later=later):
                self.assert_cast(apart, first + later, text)
        self.assert_cast(apart, [*first[:1], [(YARD, ["HARRY"])], [("HARRY", ["HAL"])], [("TOM", []), ("HARRY", [])]], text)
        self.assert_cast({**apart, "TOM": ["TOMMY"]}, [*first, [("TOM", ["TOMMY"]), ("HARRY", [])]], text)

    def test_a_plural_label_for_one_man_costs_the_other_no_alias(self):
        """Harry is a known person here, so the build asks the model again, as for each known person."""
        text = write_passage(["Tom", "Harry", "Hal", "Tommy"], ["a man in the yard", "the guards"])
        first = [[("TOM", [YARD])], [(YARD, ["HARRY", "HAL"])]]
        for later in ([("TOM", ["TOMMY"]), ("HARRY", ["THE GUARDS"])], [("HARRY", ["THE GUARDS"]), ("TOM", ["TOMMY"])]):
            with self.subTest(later=later):
                self.assert_cast({"TOM": ["TOMMY"], YARD: [], "HARRY": ["HAL"]}, [*first, later], text,
                                 {2: [("TOM", ["TOMMY"]), ("HARRY", [])]})

    def test_an_alias_as_the_row_name_is_about_the_person_who_has_it(self):
        text = write_passage(["Tom", "Harry", "Hal", "Harrison"], ["a man in the yard"])
        first = [[("TOM", [YARD])], [(YARD, ["HARRY", "HAL"])]]
        self.assert_cast({"TOM": [], YARD: [], "HARRY": ["HAL", "HARRISON"]}, [*first, [("TOM", []), ("HAL", ["HARRISON"])]], text)

    def test_an_alias_as_the_row_name_is_its_own_person_if_the_reply_lists_both(self):
        text = write_passage(["Tom", "Harry", "Hal"], ["a man in the yard"])
        first = [[("TOM", [YARD])], [(YARD, ["HARRY", "HAL"])]]
        for later in ([("HARRY", []), ("HAL", [])], [("HAL", []), ("TOM", []), ("HARRY", [])]):
            with self.subTest(later=later):
                dropped = self.assert_cast({"TOM": [], YARD: [], "HARRY": [], "HAL": []}, [*first, later], text)
                self.assertIn(("HAL", "HARRY", "more than one character claims it"), dropped)

    def test_the_report_names_the_man_who_has_the_refused_alias(self):
        text = write_passage(["Tom", "Harry", "Hal", "Milo"], ["a man in the yard", "a man in the crowd", "the twins"])
        first = [[("TOM", [YARD]), ("MILO", [])], [(YARD, ["HARRY", "HAL"])]]
        taken, claimed = "it is another character's name", "more than one character claims it"
        for rows, drops in (([("HARRY", ["MILO"])], [("MILO", "HARRY", taken)]), ([("HAL", ["MILO"])], [("MILO", "HARRY", taken)]),
                            ([("TOM", ["MILO"])], [("MILO", "TOM", taken)]),
                            ([("TOM", ["MILO"]), ("HARRY", ["MILO"])], [("MILO", "TOM", taken), ("MILO", "HARRY", taken)]),
                            ([("MILO", ["HAL"])], [("HAL", "HARRY", claimed), ("HAL", "MILO", claimed)]),
                            ([("HARRY", ["ZEDLOW"])], [("ZEDLOW", "HARRY", "not attested in source text")]),
                            ([("HARRY", ["THE TWINS"])], [("THE TWINS", "HARRY", "narration, UNKNOWN and groups stay separate speakers")])):
            with self.subTest(rows=rows):
                _, dropped, _ = self.build([*first, rows], text)
                self.assertEqual(drops, [drop for drop in dropped if drop[0] == drops[0][0] and drop[2] not in (SHARED, JOINED)])

    def test_a_group_mention_of_a_man_whose_name_somebody_else_claims_later_is_no_error(self):
        crowd = "A MAN IN THE CROWD"
        text = write_passage(["Tom", "Harry", "Milo"], ["a man in the yard", crowd.lower()])
        first = [[("TOM", [YARD])], [(YARD, ["HARRY"])], [("HARRY", [crowd])]]
        self.assert_cast({"TOM": [], YARD: [], "HARRY": [crowd]}, [*first, []], text)
        # Harry has a row of his own from the second reply on, so Milo can't take his name away any more.
        self.assert_cast({"TOM": [], YARD: [], "HARRY": [crowd], "MILO": []}, [*first, [("MILO", ["HARRY"])]], text)

    def test_the_log_lists_a_move_from_a_name_that_an_earlier_window_refused(self):
        text = write_passage(["Tom", "Harry"], ["a man in the yard"])
        self.build([[("TOM", [YARD])], [(YARD, ["HARRY"])], []], text)
        moves = [line for line in self.log.getvalue().splitlines() if line.startswith("Moved")]
        self.assertEqual(2, len(moves))

        def refuse_tom_once(cast, part, **kwargs):
            kept, dropped, refused = get_cast_attested_in_source(cast, part, **kwargs)
            return kept, dropped, refused + [("TOM", "not attested in source text")] * ("Window 0" in part)

        with patch("paul_cast_parts.get_cast_attested_in_source", side_effect=refuse_tom_once):
            self.build([[("TOM", [YARD])], [(YARD, ["HARRY"])], []], text)
        self.assertEqual(moves, [line for line in self.log.getvalue().splitlines() if line.startswith("Moved")])
        self.assertNotIn("Dropped", self.log.getvalue())

    def test_a_later_reply_still_separates_an_alias_that_the_roster_shows(self):
        text = write_passage(["Tom", "Harry"])
        self.assert_cast({"TOM": [], "HARRY": []}, [[("TOM", ["HARRY"])], [("TOM", []), ("HARRY", [])]], text)

    def test_names_join_rows_in_every_order_that_main_accepts(self):
        text = write_passage(["Anna", "Annchen", "Frau Keller"], ["the old woman"])
        for rows in ([("ANNA", ["ANNCHEN"]), ("ANNA", ["FRAU KELLER"])],
                     [("ANNA", ["ANNCHEN"]), ("ANNA", ["THE OLD WOMAN"]), ("ANNA", ["FRAU KELLER"])]):
            for order in permutations(rows):
                joined = {"ANNA": [alias for _, aliases in order for alias in aliases]}
                with self.subTest(order=order):
                    self.assertEqual([], self.assert_cast(joined, [[row] for row in order], text))
                    self.assertEqual([], self.assert_cast(joined, [list(order)], text))
        for windows, joined in (
                ([[("ANNA", ["ANNCHEN"])], [("ANNCHEN", ["FRAU KELLER"])]], {"ANNA": ["ANNCHEN", "FRAU KELLER"]}),
                ([[("THE OLD WOMAN", ["ANNA"])], [("THE OLD WOMAN", ["FRAU KELLER"])], [("ANNA", ["FRAU KELLER"])]],
                 {"THE OLD WOMAN": ["ANNA", "FRAU KELLER"]}),
                ([[("THE OLD WOMAN", ["ANNA"])], [("THE OLD WOMAN", ["ANNCHEN", "FRAU KELLER"])],
                  [("ANNCHEN", ["ANNA"])]], {"THE OLD WOMAN": ["ANNA", "ANNCHEN", "FRAU KELLER"]})):
            with self.subTest(windows=windows):
                self.assertEqual([], self.assert_cast(joined, windows, text))

    def test_an_alias_does_not_prove_who_a_new_name_is(self):
        """Two relatives can have ANNA or KELLER as an alias. The prompt asks for the roster's name of a known person."""
        text = write_passage(["Anna", "Annchen", "Frau Keller"], ["the old woman"])
        windows = [[("THE OLD WOMAN", ["FRAU KELLER"])], [("FRAU KELLER", ["ANNA"])]]
        self.assert_cast({"THE OLD WOMAN": [], "FRAU KELLER": ["ANNA"], "ANNCHEN": []},
                         [*windows, [("THE OLD WOMAN", ["ANNCHEN", "ANNA"])]], text)
        self.assertEqual([], self.assert_cast({"THE OLD WOMAN": ["FRAU KELLER", "ANNA", "ANNCHEN"]},
                                              [*windows, [("THE OLD WOMAN", ["ANNCHEN", "FRAU KELLER"])]], text))

    def test_each_person_keeps_the_aliases_that_their_own_rows_gave(self):
        text = write_passage(["Tom", "Harry", "Hal", "Tommy", "Clara"], ["a man in the yard", "the baker"])
        windows = [[("TOM", ["TOMMY"]), ("CLARA", [])], [("TOM", [YARD])], [(YARD, ["HARRY", "HAL", "THE BAKER"])]]
        self.assertEqual(
            [(YARD, "TOM", SHARED), ("HARRY", YARD, JOINED), ("HAL", YARD, JOINED), ("THE BAKER", YARD, SHARED)],
            self.assert_cast({"TOM": ["TOMMY"], YARD: [], "HARRY": ["HAL", "THE BAKER"], "CLARA": []}, windows, text))

    def test_a_label_that_is_not_clearly_a_description_still_joins(self):
        for label, written in (("THE COLONEL", ["the Colonel"]), ("COLONEL MOORE", ["colonel Moore"]),
                               ("I", ["I"]), ("BAKER", ["baker", "baker"]), ("CLARA'S BROTHER", ["and Clara's brother"]),
                               ("OLD TOWN", ["old town", "and Old Town", "and Old Town"]),
                               ("THE GUEST", ["and the guest", "and The Guest", "and The Guest", "and The Guest"])):
            text = write_passage(["Tom", "Harry"], written) + " Tom, Baker and Harry sat."
            with self.subTest(label=label):
                self.assertEqual([], self.assert_cast({label: ["TOM", "HARRY"]}, [[(label, ["TOM"]), (label, ["HARRY"])]], text))

    def test_a_title_and_a_name_with_one_description_are_a_question(self):
        text = write_passage(["Tom"], ["the Colonel", "a man in the yard"])
        # The Colonel can be another man in the yard (#3850). Without an answer Tom doesn't get the title.
        self.assert_cast({"THE COLONEL": [], YARD: [], "TOM": []}, [[("THE COLONEL", [YARD])], [(YARD, ["TOM"])]], text)

    def test_only_a_clear_name_becomes_a_person(self):
        text = write_passage(["Tom", "Harry"], ["the old man", "I", "the guest", "and The Guest", "and The Guest", "the baker"])
        for other in ("I", "THE GUEST", "THE BAKER"):
            with self.subTest(other=other):
                self.assertEqual([], self.assert_cast({"THE OLD MAN": [other, "TOM"]}, [
                    [("THE OLD MAN", [other]), ("THE OLD MAN", ["TOM"])]], text))
        self.assert_cast({"THE OLD MAN": ["THE BAKER"], "TOM": [], "HARRY": []},
                         [[("THE OLD MAN", [label]) for label in ("TOM", "THE BAKER", "HARRY")]], text)
        text = "Baker spoke. Now Tom spoke. Now Harry spoke."
        self.assert_cast({"BAKER": ["TOM", "HARRY"]}, [[("BAKER", ["TOM"]), ("BAKER", ["HARRY"])]], text)

    def test_a_name_that_the_book_sometimes_writes_small_is_a_name(self):
        text = write_passage(["Tom"] * 5 + ["tom"] * 2 + ["Harry"], ["a man in the yard"])
        self.assert_cast({YARD: [], "TOM": [], "HARRY": []}, [[(YARD, ["TOM"]), (YARD, ["HARRY"])]], text)

    def test_two_names_with_the_same_last_word_can_be_one_person(self):
        text = write_passage(["Mr. Barlow", "Tom Barlow", "Mr. Ladd"], ["the old man"])
        rows = [("THE OLD MAN", ["MR. BARLOW"]), ("THE OLD MAN", ["TOM BARLOW"])]
        self.assertEqual([], self.assert_cast({"THE OLD MAN": ["MR. BARLOW", "TOM BARLOW"]}, [rows], text))
        rows = [("THE OLD MAN", ["MR. BARLOW"]), ("THE OLD MAN", ["TOM LEE BARLOW"])]
        for order in (rows, rows[::-1]):
            joined = {"THE OLD MAN": [alias for _, aliases in order for alias in aliases]}
            self.assertEqual([], self.assert_cast(joined, [order], text + " Now Tom Lee Barlow spoke."))
        rows = [("THE OLD MAN", ["MR. BARLOW"]), ("THE OLD MAN", ["MR. LADD"])]
        self.assert_cast({"THE OLD MAN": [], "MR. BARLOW": [], "MR. LADD": []}, [rows], text)
        rows = [("THE OLD MAN", ["MR. BARLOW", "THE FAT BAKER"]), ("THE OLD MAN", ["MR. LADD", "THE THIN BAKER"])]
        self.assert_cast({"THE OLD MAN": [], "MR. BARLOW": ["THE FAT BAKER"], "MR. LADD": ["THE THIN BAKER"]},
                         [rows], text + " So the fat baker and the thin baker sat.")
        rows = [("THE OLD MAN", ["MR. B."]), ("THE OLD MAN", ["MR. D."])]      # The dot is not a last name.
        self.assert_cast({"THE OLD MAN": [], "MR. B.": [], "MR. D.": []}, [rows], write_passage(["Mr. B.", "Mr. D."], ["the old man"]))

    def test_a_first_name_and_the_full_name_stay_together(self):
        text = write_passage(["Tom", "Tom Barlow", "Harry"], ["the old man"])
        rows = [("THE OLD MAN", ["TOM"]), ("THE OLD MAN", ["TOM BARLOW"])]
        self.assertEqual([], self.assert_cast({"THE OLD MAN": ["TOM", "TOM BARLOW"]}, [rows], text))
        self.assertEqual([], self.assert_cast({"THE OLD MAN": ["TOM BARLOW", "TOM"]}, [rows[::-1]], text))
        unclear = [("THE OLD MAN", ["TOM"]), ("THE OLD MAN", ["OLD TOM"])]       # The passage has "old Tom" and "Old Tom".
        self.assertEqual([], self.assert_cast({"THE OLD MAN": ["TOM", "OLD TOM"]}, [unclear], text + " So old Tom and Old Tom sat."))
        self.assertEqual([("TOM", "THE OLD MAN", JOINED), ("TOM BARLOW", "THE OLD MAN", JOINED),
                          ("HARRY", "THE OLD MAN", JOINED)],
                         self.assert_cast({"THE OLD MAN": [], "TOM": ["TOM BARLOW"], "HARRY": []},
                                          [[*rows, ("THE OLD MAN", ["HARRY"])]], text))

    def test_a_description_at_the_start_of_a_sentence_joins_nobody(self):
        text = "Now Tom spoke. Now Harry spoke. A man in the yard spoke. A man in the yard sat."
        self.assert_cast({YARD: [], "TOM": [], "HARRY": []}, [[(YARD, ["TOM"]), (YARD, ["HARRY"])]], text)
        text = "Now Tom spoke. Now Harry spoke. The Unseen Guest spoke."
        rows = [("THE UNSEEN GUEST", ["TOM"]), ("THE UNSEEN GUEST", ["HARRY"])]
        self.assert_cast({"THE UNSEEN GUEST": ["TOM", "HARRY"]}, [rows], text)

    def test_the_log_says_that_a_name_moved_and_is_not_lost(self):
        self.build([[(YARD, ["TOM"]), (YARD, ["HARRY"])]], write_passage(["Tom", "Harry"], ["a man in the yard"]))
        self.assertIn(f"Moved HARRY from {YARD}: {JOINED}.", self.log.getvalue())
        self.assertNotIn("Dropped", self.log.getvalue())
        text = write_passage(["Tom", "Harry"], ["a man in the yard"])
        self.build([[("TOM", [YARD])], [(YARD, ["HARRY"])], [("TOM", [])]], text)
        self.assertIn(f"Moved {YARD} from TOM: {SHARED}.", self.log.getvalue())
        self.assertNotIn("Dropped", self.log.getvalue())

    def test_a_two_word_description_at_the_start_of_a_sentence_joins_nobody(self):
        text = "Now Tom spoke. Now Harry spoke. The guest spoke. The guest sat."
        self.assert_cast({"THE GUEST": [], "TOM": [], "HARRY": []}, [[("THE GUEST", ["TOM"]), ("THE GUEST", ["HARRY"])]], text)

    def test_a_title_that_the_book_seldom_writes_small_still_joins(self):
        rows = [[("THE COLONEL", ["TOM"]), ("THE COLONEL", ["HARRY"])]]
        text = write_passage(["Tom", "Harry"], ["and The Colonel"] * 5 + ["and the colonel"] * 2)
        self.assert_cast({"THE COLONEL": ["TOM", "HARRY"]}, rows, text)
        text = write_passage(["Tom", "Harry"], ["and The Colonel"] * 2 + ["and the colonel"] * 5)
        self.assert_cast({"THE COLONEL": [], "TOM": [], "HARRY": []}, rows, text)

    def test_a_group_mention_goes_to_the_person_whose_row_has_it(self):
        crowd = "A MAN IN THE CROWD"
        text = write_passage(["Harry", "Will"], ["the guard", crowd.lower()])
        self.assert_cast({"THE GUARD": [], "HARRY": [crowd], "WILL": []},
                         [[("THE GUARD", ["HARRY", crowd]), ("THE GUARD", ["WILL"])]], text)
        text = write_passage(["Harry", "Tom"], ["the guard", "the old man", crowd.lower()])
        self.assert_cast({"THE OLD MAN": [], "HARRY": [crowd], "THE GUARD": [], "TOM": []},
                         [[("THE OLD MAN", ["HARRY", "THE GUARD"])], [("THE GUARD", ["TOM", "THE OLD MAN"])],
                          [("HARRY", [crowd])]], text)

    def test_a_later_reply_with_a_group_mention_as_the_roster_name_can_be_about_another_man(self):
        crowd, tall = "A MAN IN THE CROWD", "THE TALL MAN"
        text = write_passage(["Hawley", "Griffin"], [crowd.lower(), tall.lower()])
        for first in ([], [[(crowd, [tall])]]):
            with self.subTest(first=first):
                self.assert_cast({crowd: [], tall: [], "HAWLEY": [], "GRIFFIN": []},       # Two scenes, two men (#3798).
                                 [*first, [(crowd, [tall, "HAWLEY"])], [(crowd, [tall, "GRIFFIN"])]], text)

    def test_a_bare_group_mention_in_a_later_reply_joins_nobody(self):
        crowd, tall = "A MAN IN THE CROWD", "THE TALL MAN"
        text = write_passage(["Tom", "Harry"], [crowd.lower(), tall.lower()])
        rows = [(crowd, [tall, "TOM"]), (crowd, [tall, "HARRY"])]
        for later in ([], [[(crowd, [])]]):
            with self.subTest(later=later):
                self.assert_cast({crowd: [], tall: [], "TOM": [], "HARRY": []}, [rows, *later, []], text)

    def test_german_nouns_have_capitals_and_german_names_can_start_small(self):
        novel = write_novel(capitals=True)
        smith = [[("DER SCHMIED", ["HANS"]), ("DER SCHMIED", ["PETER"])]]
        passage = " Nun sprach Hans. Nun sprach Peter. Nun sprach der Schmied."
        self.assert_cast({"DER SCHMIED": [], "HANS": [], "PETER": []}, smith, novel + passage)
        self.assert_cast({"DER SCHMIED": [], "HANS": [], "PETER": []}, smith,
                         novel + passage.replace("Nun sprach der", "Nach dem Essen, der") * 2)
        self.assert_cast({"DER SCHMIED": ["HANS", "PETER"]}, smith, passage)     # Too little text to see the German capitals.
        for novel_text in (write_novel(True, share=.5), write_novel(True, sentences=90)):   # 17% capitals, or 270 words.
            self.assert_cast({"DER SCHMIED": ["HANS", "PETER"]}, smith, novel_text + passage)
        colonel = [[("THE COLONEL", ["TOM"]), ("THE COLONEL", ["HARRY"])]]
        self.assert_cast({"THE COLONEL": ["TOM", "HARRY"]}, colonel,
                         write_novel(capitals=False) + " " + write_passage(["Tom", "Harry"], ["and the Colonel"]))
        noble = [[("VON AARFELD", ["LUDWIG"]), ("VON AARFELD", ["LUTZ"])]]
        passage = " Nun sprach Ludwig. Nun sprach Lutz. Nun sprach Baron von Aarfeld. Nun sprach Baron von Aarfeld. " \
                  "Nun sprach von Aarfeld."
        self.assert_cast({"VON AARFELD": ["LUDWIG", "LUTZ"]}, noble, novel + passage)

    def test_without_capitals_a_rare_label_joins_nobody_unless_it_is_part_of_the_name(self):
        text = "太郎は言った。次郎は言った。" * 3 + "庭の男は笑った。"
        rows = [("庭の男", ["太郎"]), ("庭の男", ["次郎"])]
        self.assert_cast({"庭の男": [], "太郎": [], "次郎": []}, [rows], text)
        self.assert_cast({"庭の男": ["太郎", "次郎"]}, [rows], text + "庭の男は笑った。" * 2)
        rows = [("清", ["太郎"]), ("清", ["次郎"])]     # A count can't confirm one character.
        self.assert_cast({"清": ["太郎", "次郎"]}, [rows], text + "清は笑った。" * 9)
        text = "太郎は言った。田中太郎は言った。" * 3 + "庭の男は笑った。"
        for names in (["太郎", "田中太郎"], ["田中太郎", "太郎"]):
            self.assert_cast({"庭の男": names}, [[("庭の男", [name]) for name in names]], text)
        text = "呂布說。奉先說。" * 3 + "呂奉先笑了。"
        self.assert_cast({"呂奉先": ["呂布", "奉先"]}, [[("呂奉先", ["呂布"]), ("呂奉先", ["奉先"])]], text)

    def test_a_label_that_no_reply_has_stays_in_its_row(self):
        cast = [{"name": "TOM", "aliases": ["HARRY", "CLARA"]}]
        self.assertEqual((cast, [("A", "B", "C")]), get_cast_without_chance_joins(
            cast, [("A", "B", "C")], [[{"name": "TOM", "aliases": ["CLARA"]}]], write_passage(["Tom", "Harry", "Clara"])))
        cast = [{"name": "THE OLD MAN", "aliases": ["TOM", "HARRY"]}]
        replies = [[{"name": "THE OLD MAN", "aliases": [name]} for name in ("TOM", "HARRY")]]
        self.assertEqual((cast, []), get_cast_without_chance_joins(cast, [], replies, write_passage(["Tom", "Harry"])))

    def test_the_step_does_not_change_its_input_and_searches_the_book_only_for_joined_rows(self):
        text = write_passage(["Tom", "Harry"], ["the old man"])
        rows = [{"name": "THE OLD MAN", "aliases": [name]} for name in ("TOM", "HARRY")]
        cast, dropped = [{"name": "THE OLD MAN", "aliases": ["TOM", "HARRY"]}], [("A", "B", "C")]
        before = json.dumps([cast, dropped, rows])
        got, report = get_cast_without_chance_joins(cast, dropped, [rows], text)
        self.assertEqual((3, 3, before), (len(got), len(report), json.dumps([cast, dropped, rows])))
        with patch_family((paul_cast_names, paul_cast_identity), "_get_label_style") as style:
            self.assertEqual((cast, dropped), get_cast_without_chance_joins(cast, dropped, [cast], text))
        style.assert_not_called()

    def test_the_word_index_keeps_the_window_and_the_whole_book(self):
        book, *windows = (f"{word} spoke. " * 2 for word in ("Anna", "Bob", "Carl"))
        index = _get_attestation_tokens(book)[2]
        for window in windows:
            _get_attestation_tokens(window)
            self.assertIs(index, _get_attestation_tokens(book)[2])
        self.assertEqual(2, len(_ATTESTATION_TOKEN_CACHE))

    def test_an_alias_that_two_people_claim_joins_nobody(self):
        text = write_passage(["Tom", "Harry", "Sir", "Will"], ["the old man"])
        windows = [[("TOM", ["THE OLD MAN"])], [("TOM", ["WILL"])], [("THE OLD MAN", ["HARRY"])], [("HARRY", ["WILL"])]]
        # Tom and Harry both claim Will, and both have a name of their own. So Will gets no row, and a message says so.
        self.assertIn(("WILL", "HARRY", "more than one character claims it"),
                      self.assert_cast({"THE OLD MAN": [], "TOM": [], "HARRY": []}, windows, text))
        rows = [("TOM BARLOW", ["THE OLD MAN"]), ("TOM BARLOW", ["TOM"]), ("THE OLD MAN", ["HARRY"]), ("HARRY", ["TOM"])]
        cast, _, _ = self.build([[row] for row in rows], write_passage(["Tom Barlow", "Harry"], ["and Tom", "the old man"]))
        self.assertEqual({"THE OLD MAN": [], "TOM BARLOW": [], "HARRY": []}, cast)


if __name__ == "__main__":
    unittest.main()
