"""Two characters never share a cast row because replies used one description for both of them (#3720).

Each test runs the real cast command on scripted replies. All text is invented.
"""
import json
import tempfile
import unittest
from itertools import permutations, product
from pathlib import Path
from unittest.mock import patch

from cast_list import _ATTESTATION_TOKEN_CACHE, _get_attestation_tokens, get_cast_without_chance_joins
from tests import test_incremental_cast as inc_fixtures
from tests.test_incremental_cast import Client

YARD = "A MAN IN THE YARD"
SHARED = "more than one character claims it"
JOINED = "only a description joins the two names"


def write_passage(names, others=(), sentence="Now {} spoke."):
    return " ".join(sentence.format(label) for label in (*names, *others))


def write_novel(capitals):
    """Some hundred different invented words. With ``capitals``, every third one has a capital, like the German nouns."""
    words = ["".join(letters) for letters in product("bdfgk", "aeiou", "lmnrt", "aeiou")]
    return " ".join(f"so {word} {other} {noun.title() if capitals else noun}."
                    for word, other, noun in zip(words[:200], words[200:400], words[400:600], strict=True))


class ChanceJoinTests(unittest.TestCase):
    def build(self, windows, text):
        """Run the cast command. One window is a whole-book build. Return the exit code, the saved cast, the drop report
        and the prompts."""
        from three_pass_generate import load_cast
        client = Client([])

        def answer(_):
            prompt = client.requests[-1]["messages"][0]["content"]
            index = int(prompt.rsplit("Window ", 1)[1][0]) if len(windows) > 1 else 0
            client.replies = iter([[{"name": name, "aliases": aliases} for name, aliases in windows[index]]])

        client.action = answer
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "book.txt", Path(directory) / "cast.json"
            parts = [f"Window {index}. {text}\n\n" for index in range(len(windows))]
            source.write_text("".join(parts), encoding="utf-8")
            mode = ["--incremental", "--source-chars", str(len(parts[0]))] if len(windows) > 1 else ["--no-incremental"]
            with patch("generate_script.get_response_log_path", return_value=str(Path(directory) / "responses.log")):
                code = inc_fixtures.IncrementalCastTests.run_main(
                    self, source, out, client, *mode, "--no-strip-front-matter")
            self.assertEqual(0, code)
            load_cast(out)      # The next step must accept the file.
            data = json.loads(out.read_text(encoding="utf-8"))
        return ({row["name"]: row["aliases"] for row in data["cast"]},
                [tuple(row.values()) for row in data["provenance"].get("dropped_aliases", [])],
                [request["messages"][0]["content"] for request in client.requests])

    def assert_cast(self, expected, windows, text):
        cast, dropped, _ = self.build(windows, text)
        self.assertEqual(expected, cast)
        return dropped

    def test_one_description_for_two_men_joins_nobody(self):
        text = write_passage(["Tom", "Harry"], ["a man in the yard"])
        apart = {YARD: [], "TOM": [], "HARRY": []}
        self.assertEqual([("TOM", YARD, JOINED), ("HARRY", YARD, JOINED)],
                         self.assert_cast(apart, [[(YARD, ["TOM"]), (YARD, ["HARRY"])]], text))
        for order in (["TOM", "HARRY"], ["HARRY", "TOM"]):
            with self.subTest(order=order):
                self.assertEqual([(name, YARD, JOINED) for name in order],
                                 self.assert_cast(apart, [[(YARD, [name])] for name in order], text))
        self.assertEqual([(YARD, "TOM", SHARED), ("HARRY", "TOM", JOINED)],
                         self.assert_cast(apart, [[("TOM", [YARD])], [(YARD, ["HARRY"])]], text))

    def test_the_next_prompt_shows_two_men_and_their_later_aliases_stay_apart(self):
        text = write_passage(["Tom", "Harry", "Hal", "Tommy"], ["a man in the yard"])
        windows = [[("TOM", [YARD])], [(YARD, ["HARRY"])], [("HARRY", ["HAL"])], [("TOM", ["TOMMY"])]]
        cast, _, prompts = self.build(windows, text)
        self.assertEqual({"TOM": ["TOMMY"], YARD: [], "HARRY": ["HAL"]}, cast)
        for prompt, roster in zip(prompts[1:], ({"TOM": [YARD]}, {"TOM": [], YARD: [], "HARRY": []},
                                                {"TOM": [], YARD: [], "HARRY": ["HAL"]}), strict=True):
            self.assertIn(json.dumps([{"name": name, "aliases": aliases} for name, aliases in roster.items()]), prompt)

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
                ([[("THE OLD WOMAN", ["FRAU KELLER"])], [("FRAU KELLER", ["ANNA"])], [("THE OLD WOMAN", ["ANNCHEN", "ANNA"])]],
                 {"THE OLD WOMAN": ["FRAU KELLER", "ANNA", "ANNCHEN"]}),
                ([[("THE OLD WOMAN", ["ANNA"])], [("THE OLD WOMAN", ["ANNCHEN", "FRAU KELLER"])],
                  [("ANNCHEN", ["ANNA"])]], {"THE OLD WOMAN": ["ANNA", "ANNCHEN", "FRAU KELLER"]})):
            with self.subTest(windows=windows):
                self.assertEqual([], self.assert_cast(joined, windows, text))

    def test_each_person_keeps_the_aliases_that_their_own_rows_gave(self):
        text = write_passage(["Tom", "Harry", "Hal", "Tommy", "Clara"], ["a man in the yard", "the baker"])
        windows = [[("TOM", ["TOMMY"]), ("CLARA", [])], [("TOM", [YARD])], [(YARD, ["HARRY", "HAL", "THE BAKER"])]]
        self.assertEqual(
            [(YARD, "TOM", SHARED), *((label, "TOM", JOINED) for label in ("HARRY", "HAL", "THE BAKER"))],
            self.assert_cast({"TOM": ["TOMMY"], YARD: [], "HARRY": ["HAL", "THE BAKER"], "CLARA": []}, windows, text))

    def test_a_label_that_is_not_clearly_a_description_still_joins(self):
        for label, written in (("THE COLONEL", ["the Colonel"]), ("COLONEL MOORE", ["colonel Moore"]),
                               ("I", ["I"]), ("BAKER", ["baker", "baker"]), ("CLARA'S BROTHER", ["and Clara's brother"]),
                               ("OLD TOWN", ["old town", "and Old Town", "and Old Town"]),
                               ("THE GUEST", ["and the guest", "and The Guest", "and The Guest", "and The Guest"])):
            text = write_passage(["Tom", "Harry"], written) + " Tom, Baker and Harry sat."
            with self.subTest(label=label):
                self.assertEqual([], self.assert_cast({label: ["TOM", "HARRY"]}, [[(label, ["TOM"]), (label, ["HARRY"])]], text))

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

    def test_two_names_with_the_same_last_word_can_be_one_person(self):
        text = write_passage(["Mr. Barlow", "Tom Barlow", "Mr. Ladd"], ["the old man"])
        rows = [("THE OLD MAN", ["MR. BARLOW"]), ("THE OLD MAN", ["TOM BARLOW"])]
        self.assertEqual([], self.assert_cast({"THE OLD MAN": ["MR. BARLOW", "TOM BARLOW"]}, [rows], text))
        rows = [("THE OLD MAN", ["MR. BARLOW"]), ("THE OLD MAN", ["MR. LADD"])]
        self.assert_cast({"THE OLD MAN": [], "MR. BARLOW": [], "MR. LADD": []}, [rows], text)
        rows = [("THE OLD MAN", ["MR. BARLOW"]), ("MR. BARLOW", ["THE FAT BAKER"]),
                ("THE OLD MAN", ["MR. LADD"]), ("MR. LADD", ["THE THIN BAKER"])]
        self.assert_cast({"THE OLD MAN": [], "MR. BARLOW": ["THE FAT BAKER"], "MR. LADD": ["THE THIN BAKER"]},
                         [[row] for row in rows], text + " So the fat baker and the thin baker sat.")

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

    def test_german_nouns_have_capitals_and_german_names_can_start_small(self):
        novel = write_novel(capitals=True)
        smith = [[("DER SCHMIED", ["HANS"]), ("DER SCHMIED", ["PETER"])]]
        passage = " Nun sprach Hans. Nun sprach Peter. Nun sprach der Schmied."
        self.assert_cast({"DER SCHMIED": [], "HANS": [], "PETER": []}, smith, novel + passage)
        self.assert_cast({"DER SCHMIED": [], "HANS": [], "PETER": []}, smith,
                         novel + passage.replace("Nun sprach der", "Nach dem Essen, der") * 2)
        self.assert_cast({"DER SCHMIED": ["HANS", "PETER"]}, smith, passage)     # Too little text to see the German capitals.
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
        with patch("cast_list._get_label_style") as style:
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
        windows = [[("THE OLD MAN", ["TOM"])], [("TOM", ["WILL"])], [("THE OLD MAN", ["HARRY"])], [("HARRY", ["WILL"])]]
        self.assertEqual([("TOM", "THE OLD MAN", JOINED), ("WILL", "THE OLD MAN", SHARED), ("HARRY", "THE OLD MAN", JOINED)],
                         self.assert_cast({"THE OLD MAN": [], "TOM": [], "WILL": [], "HARRY": []}, windows, text))
        rows = [("THE OLD MAN", ["TOM BARLOW"]), ("TOM BARLOW", ["TOM"]), ("THE OLD MAN", ["HARRY"]), ("HARRY", ["TOM"])]
        for order in (rows, rows[2:] + rows[:2]):
            cast, _, _ = self.build([[row] for row in order], write_passage(["Tom Barlow", "Harry"], ["and Tom", "the old man"]))
            self.assertEqual({"THE OLD MAN": [], "TOM BARLOW": [], "TOM": [], "HARRY": []}, cast)


if __name__ == "__main__":
    unittest.main()
