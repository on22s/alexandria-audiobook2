"""Who is who in a cast build: #3796, #3798, #3799, #3800, #3826, #3827, #3828, #3850, #3851, #3973 and #3974.

A whole-book build uses the merge and its last steps. A build in parts uses the same merge for names, and _get_people for
descriptions and titles. The rule for both: two people never get one voice because a label fits both. All texts are invented.
"""
import itertools
import json
import random
import re
import string
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import tests.hypothesis_profile  # noqa: F401  (the bounded profile, also on GitHub)
from hypothesis import example, given
from hypothesis import strategies as st

import cast_list
import paul_cast_identity
import paul_cast_names
import paul_cast_parsing
import paul_cast_parts
from tests.refactor_patch_helpers import patch_family
from speaker_identity import get_speaker_identity_key as get_key
from three_pass_generate import get_cast_from_data

CONTESTED = "more than one character claims it"
CASED, UNCASED = "Now {} spoke. ", "{}は言った。"


def write_text(labels, sentence=CASED):
    """A text with each label of the string ``labels``, which separates them with commas."""
    return "".join(sentence.format(label.strip()) for label in labels.split(",")) * 3


def get_groups(cast):
    return {frozenset((row["name"], *row["aliases"])) for row in cast}


def is_one_row(cast, one, other):
    return any({one, other} <= group for group in get_groups(cast))


class Model:
    """A stand-in model. It gives the prepared rows for each window, and answers a question by the people it knows."""

    def __init__(self, windows, people, clear=True):
        self.windows, self.people, self.clear = windows, [{*map(get_key, person)} for person in people], clear
        self.questions, self.two_people = [], []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        prompt = request["messages"][0]["content"]
        if "PASSAGES:\n" in prompt:
            sides = [json.loads(names) for names in re.findall(r'\["[^\]]*\](?!\})', prompt.split("PASSAGES:\n")[0])[:2]]
            self.questions.append(sides)
            one, other = ({*map(get_key, side)} for side in sides)
            if not self.clear:
                rows = []
            elif any(one & person and other & person for person in self.people):
                rows = [(sides[0][0], [sides[1][0]])]
            else:
                rows = [(side[0], []) for side in sides]
                self.two_people.append(tuple(side[0] for side in sides))
        else:
            rows = self.windows[int(prompt.rsplit("Window ", 1)[1].split(".", 1)[0])]
        content = json.dumps([{"name": name, "aliases": aliases} for name, aliases in rows], ensure_ascii=False)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


def build_parts(windows, text, people=(), clear=True, **options):
    """(cast, dropped, model, windows of the report) of a build in parts. The finished cast must be one that a book accepts.

    ``text`` is the text of each part, or a list with a text of the same length for each part.
    """
    texts = [text] * len(windows) if isinstance(text, str) else text
    parts, model = [f"Window {number}. {part}\n\n" for number, part in enumerate(texts)], Model(windows, people, clear)
    with patch_family((paul_cast_parts, cast_list), "log_malformed_cast_reply"):
        cast, report, dropped = cast_list.request_incremental_cast(model, "fixture", "".join(parts), len(parts[0]), 8000, **options)
    if cast:
        get_cast_from_data(cast)
    return cast, dropped, model, report


def build_whole(rows, text):
    """(cast, dropped) of a whole-book build after the reply ``rows``."""
    cast, dropped, _, _ = paul_cast_parts._finalize_whole_book_cast([{"name": name, "aliases": aliases} for name, aliases in rows], text)
    if cast:
        get_cast_from_data(cast)
    return cast, dropped


GUARD, TALL, CROWD, WOMAN = "THE GUARD", "THE TALL MAN", "A MAN IN THE CROWD", "A WOMAN IN THE CROWD"
COOK = "COOK"        # The text has "the cook" only, so this label is no name, and the build refuses it (#3974).
LANDLADY = "LANDLADY"
NOBODY = (CROWD, WOMAN, "ONE OF THE CROWD", COOK)      # Many people can have such a label in one book.
ENGLISH = write_text("Toby, Toby Hart, Clara Hart, Tobias, Mr. Hart, Hart, Miles, Miles Vane, Milo, Edward, Edward Bell, Harriet Bell, Bell, "
                     "Lionel, Mabel, Ned, Louis, the guard, the tall man, a man in the crowd, a woman in the crowd, one of the crowd, the Captain, "
                     "the Doctor, the old man, the old woman, Your Majesty, my Lord, the guards, the soldiers, the cook, the fat man, the landlady, the Colonel, the porter, Porter")
TWO_TOBYS = ENGLISH + write_text("Toby Vane, Anne Hart")      # Two people can have one first name.
ONE_HART = ENGLISH.replace("Toby Hart", "Toby Vane").replace("Mr. Hart", "Mr. Vane")      # Only Clara has this family name.

# issue: (windows, people that the model knows, rows of the cast, number of questions)
PARTS = {
    "#3796 a Japanese description that comes back often": (
        write_text("庭の男, 太郎, 次郎", UNCASED), [[("庭の男", ["太郎"])], [("庭の男", ["次郎"])]],
        ["太郎", "次郎"], ["庭の男", "太郎", "次郎"], 1),
    "#3796 a Chinese description": (
        write_text("黑衣人, 张三, 李四", "{}说道。"), [[("黑衣人", ["张三"])], [("黑衣人", ["李四"])]],
        ["张三", "李四"], ["黑衣人", "张三", "李四"], 1),
    "#3798 two men in the crowd": (
        ENGLISH, [[(CROWD, ["TOBY"])], [(CROWD, ["MILES"])]], ["TOBY", "MILES"], [CROWD + "|TOBY", "MILES"], 0),
    "#3973 a woman in the crowd and her brother": (
        ENGLISH, [[(WOMAN, ["CLARA HART", "HART"])], [("HART", ["TOBY HART"])]], [], [f"{WOMAN}|CLARA HART", "HART|TOBY HART"], 0),
    "#3973 her brother first": (
        ENGLISH, [[("HART", ["TOBY HART"])], [(WOMAN, ["CLARA HART", "HART"])]], [], [f"{WOMAN}|CLARA HART", "HART|TOBY HART"], 0),
    "#3973 her brother in the crowd too": (
        ENGLISH, [[(CROWD, ["CLARA HART", "HART"])], [(CROWD, ["TOBY HART", "HART"])]], [], [f"{CROWD}|CLARA HART|HART", "TOBY HART"], 0),
    "#3973 a full name in each row": (
        ENGLISH, [[(WOMAN, ["CLARA HART", "HART"])], [("CLARA HART", ["HART"])]], [], [f"CLARA HART|{WOMAN}|HART"], 0),
    "#3973 two people in the crowd with one title": (
        ENGLISH, [[(CROWD, ["MILES VANE", "THE DOCTOR"])], [(CROWD, ["CLARA HART", "THE DOCTOR"])]], [],
        [f"{CROWD}|MILES VANE|THE DOCTOR", "CLARA HART"], 0),
    "#3973 two people in the crowd with one description": (
        ENGLISH, [[(CROWD, ["MABEL", GUARD])], [(CROWD, ["TOBY HART", "TOBY", GUARD])]], [], [CROWD, "MABEL", GUARD, "TOBY HART|TOBY"], 0),
    "#3973 a description and then a name in two rows": (
        ENGLISH, [[(CROWD, ["TOBY HART"])], [("CLARA HART", []), ("TOBY HART", [GUARD]), ("MILES", [GUARD])], [(CROWD, ["CLARA HART", "MABEL", GUARD])],
                  [(CROWD, ["CLARA HART", "MABEL", "HART"])]], [], ["CLARA HART", f"TOBY HART|{GUARD}|{CROWD}", "MILES"], 0),
    "#3974 a refused label before two names": (ENGLISH, [[(COOK, ["HART", "CLARA HART"])], []], [], ["CLARA HART|HART"], 0),
    "#3974 a refused label before a known name": (
        ENGLISH, [[("CLARA HART", [])], [(COOK, ["HART", "CLARA HART", "MABEL"])]], [], ["CLARA HART|HART", "MABEL"], 0),
    "#3974 a refused label before a known short name": (ENGLISH, [[("TOBY", [])], [(COOK, ["HART", "TOBY"])]], [], ["TOBY", "HART"], 0),
    "#3974 a refused label before a name that somebody else has too": (
        ENGLISH, [[("ONE OF THE CROWD", ["MABEL", "HART"]), ("TOBY", [])], [(COOK, ["HART", "TOBY"])]], [], ["ONE OF THE CROWD", "MABEL", "TOBY", "HART"], 0),
    "#3974 a refused group with a known name": (
        ENGLISH, [[("CLARA HART", [])], [("THE HARTS", ["CLARA HART", "HART", "TOBY"])]], [], ["CLARA HART", "TOBY"], 0),
    "#3974 a refused label before a known relative": (
        ENGLISH, [[("HART", ["TOBY HART"])], [(COOK, ["HART", "CLARA HART"])]], [], ["HART|TOBY HART", "CLARA HART"], 0),
    "#3974 a refused label before the family name of two": (
        ENGLISH, [[(COOK, ["HART", "TOBY"])], [("HART", ["CLARA HART"])]], [], ["HART|CLARA HART", "TOBY"], 0),
    "#3974 a refused label before a name of two people": (
        ENGLISH, [[(COOK, ["HART", "TOBY"])], [("HART", ["MABEL"])]], [], ["HART|MABEL", "TOBY"], 0),
    "#3974 a refused label before a short name, and then the full name": (
        ENGLISH, [[(COOK, ["TOBY", "MR. HART"])], [("TOBY", ["TOBY HART"])]], [], ["TOBY|TOBY HART", "MR. HART"], 0),
    "#3973 a family name first and then a relative": (
        ENGLISH, [[(CROWD, ["TOBY HART"])], [(CROWD, ["HART", "MABEL"])]], [], [f"{CROWD}|TOBY HART", "MABEL"], 0),
    "#3974 a refused group with only the family name of somebody": (
        ENGLISH, [[("ONE OF THE CROWD", ["MR. HART", "HART"])], [("THE HARTS", ["MABEL", "HART"])]], [], ["ONE OF THE CROWD", "MR. HART", "MABEL", "HART"], 0),
    "#3974 two refused rows with one short name in two parts": (
        ENGLISH, [[(COOK, ["TOBY HART", "TOBY"])], [(COOK, ["MR. HART", "TOBY"])]], [], ["TOBY HART|TOBY", "MR. HART"], 0),
    "#3974 a refused label before two people, and one is known": (ENGLISH, [[("CLARA HART", [])], [(COOK, ["CLARA HART", "MILES VANE"])]], [], ["CLARA HART", "MILES VANE"], 0),
    "#3974 a refused label before two forms of a name, and then the short one": (
        ENGLISH, [[(COOK, ["TOBY", "TOBY HART"])], [("TOBY", [])]], [], ["TOBY|TOBY HART"], 0),
    "#3974 a refused label before two names, and then a row that joins them": (
        ENGLISH, [[(COOK, ["MABEL", "NED"])], [("NED", ["MABEL"])]], [], ["NED|MABEL"], 0),
    "#3974 a family name, and then a refused label before a full name": (ENGLISH, [[("HART", [])], [(COOK, ["HART", "CLARA HART"])]], [], ["HART", "CLARA HART"], 0),
    "#3974 the short name first": (ENGLISH, [[("TOBY", ["MR. HART"])], [(COOK, ["TOBY", "TOBY HART"])]], [], ["TOBY|MR. HART|TOBY HART"], 0),
    "#3974 one of the crowd and a stranger with her family name": (
        ENGLISH, [[("ONE OF THE CROWD", ["MABEL", "HART"])], [(COOK, ["HART", "TOBY"])]], [], ["ONE OF THE CROWD", "MABEL", "HART", "TOBY"], 0),
    "#3973 a family name and then a full name behind a description": (
        ENGLISH, [[("MABEL", [])], [("HART", ["TOBY", "TOBY HART"]), (GUARD, ["HART", "MABEL", "CLARA HART"])]], [], ["MABEL", "CLARA HART", GUARD, "HART|TOBY|TOBY HART"], 1),
    "#3973 a short name and then a family name behind a description": (
        ENGLISH, [[("MABEL", [])], [("HART", ["TOBY HART"]), (GUARD, ["MABEL", "CLARA", "HART"])]], [], ["MABEL", "CLARA", GUARD, "HART|TOBY HART"], 1),
    "#3974 an answer 'two people', and then a refused label before both names": (
        ENGLISH, [[(GUARD, [])], [("TOBY", [GUARD])], [("TOBY HART", [GUARD])], [(COOK, ["TOBY", "TOBY HART"])]], ["TOBY", "TOBY HART"], [GUARD, "TOBY", "TOBY HART"], 1),
    "#3974 a refused label before both names, and then an answer 'two people'": (
        ENGLISH, [[(COOK, ["TOBY", "TOBY HART"])], [("TOBY", [GUARD, "MR. HART"])], [("TOBY HART", [GUARD])], [(GUARD, [])]],
        ["TOBY|MR. HART", "TOBY HART"], ["TOBY|MR. HART", "TOBY HART", GUARD], 1),
    "#3974 two people with one first name, and somebody else behind the refused label": (
        TWO_TOBYS, [[("TOBY", ["MR. HART"])], [(COOK, ["TOBY VANE", "TOBY", "ANNE HART"])]], [], ["TOBY|MR. HART", "TOBY VANE", "ANNE HART"], 0),
    "#3974 the same with the refused label first": (
        TWO_TOBYS, [[(COOK, ["TOBY VANE", "TOBY", "ANNE HART"])], [("TOBY", ["MR. HART"])]], [], ["TOBY|MR. HART", "TOBY VANE", "ANNE HART"], 0),
    "#3974 two people with one first name, and both are known": (
        TWO_TOBYS, [[("TOBY", ["MR. HART"])], [("TOBY VANE", [])], [(COOK, ["TOBY VANE", "TOBY"])]], [], ["TOBY|MR. HART", "TOBY VANE"], 0),
    "#3974 a first name that somebody else in the cast has": (
        TWO_TOBYS, [[("TOBY HART", ["TOBY"])], [(COOK, ["TOBY VANE", "TOBY"])]], [], ["TOBY HART|TOBY", "TOBY VANE"], 0),
    "#3974 a Korean description behind the refused label is no proof": (
        write_text("박민수, 민수, 김민수, 노인", "그때 {} 말했다. "), [[("노인", ["민수", "박민수"])], [("무명", ["김민수", "노인", "민수"])]], [], ["노인|민수|박민수", "김민수"], 0),
    "#3974 two Hindi family names that end in the same letter": (
        write_text("राम वर्मा, राम शर्मा, राम", "तब {} बोला। "), [[("राम", ["वर्मा"])], [("अनाम", ["राम", "राम शर्मा"])]], [], ["राम|वर्मा", "राम शर्मा"], 0),
    "#3974 a title with a full name, and then a refused label before both names": (
        ENGLISH, [[("MR. HART", ["TOBY HART"])], [(COOK, ["TOBY", "TOBY HART"])]], [], ["MR. HART|TOBY HART|TOBY"], 0),
    "#3974 the same with the refused label first and the family name": (
        ENGLISH, [[(COOK, ["TOBY", "TOBY HART"])], [("HART", ["TOBY HART"])]], [], ["HART|TOBY HART|TOBY"], 0),
    "#3974 a family name with the full name, and then two refused labels": (
        ENGLISH, [[("HART", ["TOBY HART"])], [(LANDLADY, ["TOBY HART"])], [(COOK, ["TOBY", "TOBY HART"])]], [], ["HART|TOBY HART|TOBY"], 0),
    "#3974 a full name that two people claim, and a refused label": (
        ENGLISH, [[("HART", ["TOBY HART", TALL])], [("MR. HART", [TALL])], [(COOK, ["TOBY", "TOBY HART"])]], [], ["HART|TOBY HART|TOBY", "MR. HART"], 0),
    "#3974 a man in the crowd with two names, and a refused label before both": (     # A doubt, so two rows. One row here would join two men in the crowd elsewhere.
        ENGLISH, [[(CROWD, ["TOBY", "HART"])], [(COOK, ["TOBY", "HART"])]], [], [CROWD + "|TOBY", "HART"], 0),
    "#3974 an answer 'two people' about the other label of a row": (
        ENGLISH, [[("TOBY", [GUARD])], [(COOK, ["TOBY HART", "TOBY"])], [("TOBY HART", ["TOBY"])]], ["TOBY|" + GUARD, "TOBY HART"], ["TOBY|" + GUARD, "TOBY HART"], 1),
    "#3974 a short name behind a refused label that two people have": (
        ENGLISH, [[(COOK, ["TOBY HART", "TOBY"])], [("HART", ["TOBY"])], [("MR. HART", ["TOBY"])]], [], ["HART", "MR. HART", "TOBY HART"], 0),
    "#3974 a refused label before the full name of a family name with a first name": (
        ENGLISH, [[("HART", ["TOBY"])], [(COOK, ["HART", "TOBY", "TOBY HART"])]], [], ["HART|TOBY|TOBY HART"], 0),
    "#3974 a refused label before a short Chinese name that somebody else has": (
        write_text("陈先生, 大海, 林大海", "{}说道。"), [[("陈先生", ["大海"])], [("姐妹", ["大海", "林大海"])]], [], ["陈先生", "大海", "林大海"], 0),
    "#3799 the name first": (
        ENGLISH, [[("TOBY", [GUARD])], [(GUARD, ["MILES"])]], ["TOBY", "MILES"], [GUARD, "TOBY", "MILES"], 1),
    "#3799 the name last": (
        ENGLISH, [[(GUARD, ["TOBY"])], [("MILES", [GUARD])]], ["TOBY", "MILES"], [GUARD, "TOBY", "MILES"], 1),
    "#3799 one person": (
        ENGLISH, [[("TOBY", [GUARD])], [(GUARD, ["TOBIAS"])]], ["TOBY|TOBIAS"], [f"TOBY|TOBIAS|{GUARD}"], 1),
    "#3800 a third name that both claim": (
        ENGLISH, [[("TOBY", [TALL])], [(TALL, ["MILES"])], [("TOBY", ["MILO"]), ("MILES", ["MILO"]), ("MILO", [])]],
        ["TOBY", "MILES", "MILO"], [TALL, "TOBY", "MILES", "MILO"], 1),
    "#3827 two people with one family name": (
        ENGLISH, [[(GUARD, ["TOBY HART"])], [(GUARD, ["MR. HART"])]], ["TOBY HART", "MR. HART"], [GUARD, "TOBY HART", "MR. HART"], 1),
    "#3827 one person with one family name": (
        ENGLISH, [[(GUARD, ["TOBY HART"])], [(GUARD, ["MR. HART"])]], ["TOBY HART|MR. HART"], [f"{GUARD}|TOBY HART|MR. HART"], 1),
    "#3828 a character with a row of his own": (
        ENGLISH, [[("EDWARD", [])], [(GUARD, ["TOBY"])], [(GUARD, ["EDWARD"])], [(GUARD, ["MILES"])], [("MILES", ["EDWARD"])]],
        ["EDWARD|MILES", "TOBY"], [GUARD, "TOBY", "EDWARD|MILES"], 2),
    "#3828 a name with a row of its own that two others claim": (
        ENGLISH, [[("TOBY", ["MILES"])], [("MILES", ["MILO"])], [("NED", ["MILES"])]], [], ["TOBY|MILO", "MILES", "NED"], 0),
    "#3850 a title between two names": (
        ENGLISH, [[(GUARD, ["LIONEL"])], [(GUARD, ["THE DOCTOR"])], [(GUARD, ["MABEL"])]],
        ["LIONEL", "MABEL|THE DOCTOR"], [GUARD, "LIONEL", "MABEL|THE DOCTOR"], 3),
    "#3850 a title and a name that the answer keeps apart": (
        ENGLISH, [[(GUARD, ["MABEL"])], [(GUARD, ["THE DOCTOR"])], [("THE DOCTOR", ["MABEL"])]], ["MABEL", "THE DOCTOR"], [GUARD, "MABEL", "THE DOCTOR"], 1),
    "#3851 a title and a name in one reply": (
        ENGLISH, [[(GUARD, ["MABEL"])], [(GUARD, ["THE DOCTOR"]), (GUARD, ["NED"])]],
        ["MABEL|NED", "THE DOCTOR"], [GUARD, "MABEL|NED", "THE DOCTOR"], 2),
    "two descriptions with one name are two people": (
        ENGLISH, [[("THE OLD MAN", ["HART"])], [("THE OLD WOMAN", ["HART"])]],
        ["THE OLD MAN", "THE OLD WOMAN"], ["THE OLD MAN", "THE OLD WOMAN", "HART"], 1),
    "#3826 two descriptions with one name are one person": (
        ENGLISH, [[(GUARD, ["TOBY"])], [(TALL, ["TOBY"])]], [f"{GUARD}|{TALL}|TOBY"], [f"{GUARD}|{TALL}|TOBY"], 1),
    "two descriptions with one name in one reply": (
        ENGLISH, [[(GUARD, ["HART"]), (TALL, ["HART"])], []], [], [GUARD, TALL, "HART"], 0),
    "two sisters with one family name in brackets": (
        write_text("しのぶ, ほのか, 白石", UNCASED), [[("しのぶ", ["白石"])], [("ほのか", ["白石"])]], ["しのぶ", "ほのか"], ["しのぶ", "ほのか"], 0),
    "one teacher for two hiragana names": (
        write_text("先生, しのぶ, 若紫", UNCASED), [[("先生", ["しのぶ"])], [("先生", ["若紫"])]], ["しのぶ", "若紫"], ["先生", "しのぶ", "若紫"], 1),
    "a name with の": (
        write_text("紫の上, 若紫, 老人", UNCASED), [[("老人", ["紫の上"])], [("老人", ["若紫"])]], ["紫の上", "若紫"], ["老人", "紫の上", "若紫"], 1),
    "relatives and a woman in the crowd": (
        ENGLISH, [[("A WOMAN IN THE CROWD", ["HARRIET BELL", "BELL"])], [("EDWARD BELL", ["BELL"])]],
        ["HARRIET BELL", "EDWARD BELL"], ["A WOMAN IN THE CROWD|HARRIET BELL", "EDWARD BELL|BELL"], 0),
    "a title of a named person and of a man in the crowd": (
        ENGLISH, [[("CLARA HART", [CROWD, "THE DOCTOR"])], [(CROWD, ["TOBY", "THE DOCTOR"])]],
        ["CLARA HART", "TOBY"], [f"CLARA HART|{CROWD}|THE DOCTOR", "TOBY"], 0),
    "a title of a man in the crowd and of a person with a name": (      # The man in the crowd can be another doctor.
        ENGLISH, [[(CROWD, ["THE DOCTOR"])], [("THE DOCTOR", ["MABEL"])]], [], [CROWD, "THE DOCTOR|MABEL"], 0),
    "a family name that leads a row and the full name of a relative": (
        ENGLISH, [[(GUARD, ["HART", "MABEL"])], [(GUARD, ["HART", "TOBY HART"])]], ["HART|MABEL", "TOBY HART"], [GUARD, "HART|MABEL", "TOBY HART"], 1),
    "a relative who has a title": (         # HART has a row of his own, so the Captain is another Hart.
        ENGLISH, [[("HART", []), ("THE CAPTAIN", ["THE DOCTOR", "HART"])], []], ["HART", "THE CAPTAIN|THE DOCTOR"], ["HART", "THE CAPTAIN"], 0),
    "one guard twice in one reply": (
        ENGLISH, [[(GUARD, ["TOBY"]), (GUARD, ["MILES", "TOBIAS"]), ("TOBY", ["TOBIAS"])], []],
        ["TOBY|TOBIAS", "MILES"], [GUARD + "|MILES", "TOBY"], 0),
    "a description with a known full name": (
        ENGLISH, [[("MILES VANE", ["MILES"])], [(TALL, ["MILES", "MILES VANE"])]], ["MILES VANE|MILES"], [f"MILES VANE|MILES|{TALL}"], 0),
    "a full name that only a title claims too": (
        ENGLISH, [[("HART", ["TOBY HART"])], [("THE CAPTAIN", ["TOBY HART"])]], [], ["HART|TOBY HART", "THE CAPTAIN"], 1),
    "a new name next to a name that the build knows": (     # EDWARD BELL is known. The tall man can be him or Ned.
        ENGLISH, [[("EDWARD BELL", [])], [(TALL, ["EDWARD BELL", "NED"])]], [], [TALL, "EDWARD BELL", "NED"], 1),
    "a full form of a name that the build knows": (
        ENGLISH, [[("MILES", [])], [(TALL, ["MILES", "MILES VANE"])]], [], [f"MILES|MILES VANE|{TALL}"], 0),
    "a description that an earlier part had with the name": (
        ENGLISH, [[("EDWARD BELL", [TALL])], [(TALL, ["EDWARD BELL", "NED"])]], [], [f"EDWARD BELL|NED|{TALL}"], 0),
    "a first name, a full name and a neighbour with the full name": (
        ENGLISH, [[("THE DOCTOR", ["TOBY", "TOBY HART"]), ("THE OLD MAN", ["TOBY HART"])], []], [], ["THE DOCTOR|TOBY|TOBY HART", "THE OLD MAN"], 0),
    "a name of a neighbour never moves": (     # The second part has Toby and the tall man in two rows.
        ENGLISH, [[("TOBY", [TALL])], [(TALL, ["MILES"]), ("TOBY", [])], [("TOBY", ["MILES"])]], [], [TALL, "TOBY", "MILES"], 0),
    "a name that a person and a guard had never moves": (
        ENGLISH, [[("NED", ["EDWARD"]), (GUARD, ["EDWARD"])], [("HART", [GUARD, "EDWARD", "NED"])]], [], [GUARD, "HART", "NED", "EDWARD"], 2),
    "a title next to a group and a man in the crowd": (
        ENGLISH, [[(CROWD, ["THE CAPTAIN"]), ("THE GUARDS", ["TOBY", "THE CAPTAIN"])], []], [], [CROWD + "|THE CAPTAIN", "THE GUARDS|TOBY"], 0),
    "two titles in one reply": (
        ENGLISH, [[("THE DOCTOR", ["THE CAPTAIN"]), ("THE CAPTAIN", [GUARD])], []], [], ["THE DOCTOR", "THE CAPTAIN", GUARD], 0),
    "a chain of titles": (
        ENGLISH, [[("THE DOCTOR", ["THE CAPTAIN"]), ("YOUR MAJESTY", ["THE DOCTOR"])], []], [], ["THE DOCTOR", "THE CAPTAIN", "YOUR MAJESTY"], 0),
    "a full name that fits two people behind one description": (
        ENGLISH, [[(GUARD, ["TOBY"])], [(GUARD, ["HART"])], [(GUARD, ["TOBY HART"])]],
        ["TOBY", "HART", "TOBY HART"], [GUARD, "TOBY", "HART", "TOBY HART"], 3),
    "relatives that a family name could join": (
        ENGLISH, [[("THE DOCTOR", ["BELL", "HARRIET BELL"])], [(TALL, ["EDWARD BELL", "BELL", "NED"])]], [],
        ["THE DOCTOR|HARRIET BELL|BELL", TALL, "EDWARD BELL|NED"], 1),
    "a name of another person never moves": (
        ENGLISH, [[("BELL", ["HARRIET BELL"])], [("NED", ["EDWARD"])], [("NED", ["BELL"])], [("BELL", ["EDWARD"])]], [],
        ["BELL|HARRIET BELL", "NED"], 1),
    "a full name next to a relative with a row of her own": (       # Clara is in the reply, so TOBY HART is not her full name.
        ENGLISH, [[("CLARA HART", ["HART"])], [("HART", ["THE CAPTAIN"]), ("CLARA HART", ["HART"])],
                  [("THE CAPTAIN", ["TOBY HART"]), ("CLARA HART", ["HART"])]], [], ["CLARA HART|HART", "THE CAPTAIN", "TOBY HART"], 0),
    "a title next to a relative with a row of her own": (       # The third part says that the Captain is not Clara.
        ENGLISH, [[("CLARA HART", ["HART"])], [("HART", ["THE CAPTAIN"]), ("CLARA HART", ["HART"])], [("THE CAPTAIN", []), ("CLARA HART", [])],
                  [("THE CAPTAIN", ["TOBY HART"])]], [], ["CLARA HART|HART", "THE CAPTAIN|TOBY HART"], 0),
    "a relative with the description of a person in the same reply": (
        ENGLISH, [[("THE OLD WOMAN", ["MABEL", "HART"])], [("MABEL", []), ("THE OLD WOMAN", ["TOBY HART"])]], [],
        ["THE OLD WOMAN", "MABEL|HART", "TOBY HART"], 0),
    "a relative next to a row that has the person as an alias": (
        ENGLISH, [[("THE OLD WOMAN", ["CLARA HART", "HART"])], [("MABEL", ["CLARA HART"]), ("THE OLD WOMAN", ["TOBY HART", "HART"])]], [],
        ["THE OLD WOMAN", "CLARA HART", "MABEL", "TOBY HART"], 1),
    "a relative next to a description of the person": (
        ENGLISH, [[("THE OLD WOMAN", ["MABEL", "HART"])], [(GUARD, ["MABEL"]), ("THE OLD WOMAN", ["TOBY HART"])]],
        ["MABEL", "TOBY HART"], ["THE OLD WOMAN", GUARD, "MABEL|HART", "TOBY HART"], 2),
    "a relative with the description and the family name": (
        ENGLISH, [[("THE OLD WOMAN", ["MABEL", "HART"])], [("THE OLD WOMAN", ["TOBY HART", "HART"])]],
        ["MABEL", "TOBY HART"], ["THE OLD WOMAN", "MABEL|HART", "TOBY HART"], 1),
    "two relatives behind two descriptions of one reply": (
        ENGLISH, [[("HART", [])], [("THE DOCTOR", ["HART", "CLARA HART"]), ("THE OLD MAN", ["HART", "TOBY HART"])]], [],
        ["HART", "THE DOCTOR", "CLARA HART", "THE OLD MAN", "TOBY HART"], 2),
    "two relatives with a first name and one family name": (
        ENGLISH, [[("THE DOCTOR", ["HART", "MABEL"]), ("THE OLD MAN", ["HART", "TOBY"])], []], [],
        ["THE DOCTOR|MABEL", "THE OLD MAN|TOBY"], 0),
    "a doctor in the crowd is not always the same doctor": (
        ENGLISH, [[("THE DOCTOR", ["MABEL"])], [(CROWD, ["NED", "THE DOCTOR"])]], [], ["THE DOCTOR|MABEL", CROWD + "|NED"], 0),
    "a guard who has the full name of another row": (       # So HART can be the guard's name or Toby's.
        ENGLISH, [[(GUARD, ["HART", "TOBY HART"]), ("TOBY HART", [])], []], [], [GUARD, "TOBY HART", "HART"], 0),
    "a guard who has the name of another row": (
        ENGLISH, [[(GUARD, ["HART", "TOBY"]), ("HART", ["CLARA HART"])], []], [], [GUARD, "TOBY", "HART|CLARA HART"], 0),
    "a name that a later part takes away from a person": (
        ENGLISH, [[("TOBY", ["MABEL"])], [("TOBY", []), ("THE OLD WOMAN", ["MABEL"])]], [], ["TOBY", "THE OLD WOMAN", "MABEL"], 0),
    "a name that a later part takes away from a guard": (
        ENGLISH, [[(GUARD, ["TOBY", "TOBY HART"])], [(GUARD, ["TOBY", "MABEL"])], [(GUARD, ["TOBY"]), ("THE OLD WOMAN", ["MABEL"])]],
        [], [GUARD, "TOBY|TOBY HART", "THE OLD WOMAN", "MABEL"], 1),
    "a description with two people that the build knows": (
        ENGLISH, [[("TOBY", []), ("MILES", [])], [(TALL, ["TOBY", "MILES"])]], ["TOBY", "MILES"], [TALL, "TOBY", "MILES"], 0),
    "two descriptions, and only one is known to be Toby": (
        ENGLISH, [[(GUARD, [TALL])], [(TALL, ["TOBY"])]], [], [GUARD, TALL, "TOBY"], 1),
    "two people without a name who are strangers": (
        ENGLISH, [[("THE OLD MAN", [TALL])], [("THE OLD WOMAN", [TALL])]], [], ["THE OLD MAN", "THE OLD WOMAN"], 0),
    "two guards without a name": (
        ENGLISH, [[(GUARD, ["THE OLD MAN"])], [(GUARD, ["THE OLD WOMAN"])]], [], [GUARD, "THE OLD MAN", "THE OLD WOMAN"], 1),
    "one person who has two names in each part": (
        write_text("Toby, Tobias, Miles, Miley, the guard"), [[(GUARD, ["TOBY", "TOBIAS"])], [(GUARD, ["MILES", "MILEY"])], [("MILES", [])]],
        ["TOBY|TOBIAS|MILES|MILEY"], [f"{GUARD}|TOBY|TOBIAS|MILES|MILEY"], 1),
    "a relative whose family name leads the row": (
        ENGLISH, [[("CLARA HART", ["HART"])], [("HART", ["TOBY HART"])]], [], ["CLARA HART", "TOBY HART"], 1),
    "a family name says not who the cook is": (
        ENGLISH, [[("HART", ["CLARA HART"])], [("THE COOK", ["HART"])]], [], ["HART|CLARA HART", "THE COOK"], 1),
    "the cook is the person with that family name": (
        ENGLISH, [[("HART", ["CLARA HART"])], [("THE COOK", ["HART"])]], ["CLARA HART|THE COOK"], ["HART|CLARA HART|THE COOK"], 1),
    "a name of one person that somebody else has too": (
        write_text("Anne, Anne Keller, Anne of the Hill, Mabel"), [[("ANNE KELLER", ["ANNE"])], [("MABEL", ["ANNE"])], [("ANNE OF THE HILL", ["ANNE"])], [("ANNE", [])]],
        ["ANNE KELLER|ANNE OF THE HILL", "MABEL"], ["ANNE KELLER|ANNE OF THE HILL", "MABEL", "ANNE"], 2),
    "a guest who is not the colonel next to him": (
        ENGLISH, [[("THE COLONEL", [GUARD]), (GUARD, [])]], [], ["THE COLONEL", GUARD], 0),
    "a cook in the crowd": (ENGLISH, [[("THE COOK", [])], [("THE LANDLADY", [CROWD])]], [], ["THE COOK", f"THE LANDLADY|{CROWD}"], 0),
    "an answer about two names of Toby never joins Clara, whose row HART leads": (
        ENGLISH, [[("TOBY", ["MR. HART", "HART"]), ("HART", ["CLARA HART"])], [("TOBY HART", ["HART"])]], ["TOBY|MR. HART|TOBY HART", "CLARA HART"],
        ["TOBY|MR. HART|TOBY HART", "HART|CLARA HART"], 1),
    "an answer about two names of Toby never joins the landlady, whose row HART leads": (
        ENGLISH, [[("HART", ["THE LANDLADY"]), ("TOBY", ["HART", "TOBY HART"])], [("MR. HART", ["HART"])]], ["TOBY|TOBY HART|MR. HART"],
        ["TOBY|TOBY HART|MR. HART", "HART|THE LANDLADY"], 2),
    "an answer about two names of Toby never gives him the name that the landlady has too": (
        ENGLISH, [[("THE LANDLADY", ["HART"]), ("TOBY", ["HART", "TOBY HART"])], [("MR. HART", ["HART"]), ("HART", ["THE LANDLADY"])]],
        ["TOBY|TOBY HART|MR. HART"], ["TOBY|TOBY HART|MR. HART", "HART|THE LANDLADY"], 2),
    "the shared name goes with the answer": (
        ENGLISH, [[(GUARD, ["TOBY HART"])], [("TOBY", ["TOBY HART"])]], [f"{GUARD}|TOBY"], [f"{GUARD}|TOBY|TOBY HART"], 1),
    "a nickname next to a known name": (
        ENGLISH, [[("TOBY", ["TOBY HART"])], [(TALL, ["TOBY", "NED"])]], ["TOBY|TOBY HART|NED"], [f"{TALL}|TOBY|TOBY HART|NED"], 1),
    "no later row joins two titles after the answer two people": (
        ENGLISH, [[("THE DOCTOR", ["TOBY"])], [("THE CAPTAIN", ["TOBY"])], [("THE CAPTAIN", ["THE DOCTOR"])]], [], ["THE DOCTOR", "THE CAPTAIN", "TOBY"], 1),
    "a doctor who is the captain comes back as the doctor": (
        ENGLISH, [[("THE DOCTOR", ["THE CAPTAIN"])], [("THE DOCTOR", [])]], [], ["THE DOCTOR|THE CAPTAIN"], 0),
    "all names behind a description go together": (
        ENGLISH, [[("HART", [GUARD])], [(GUARD, ["TOBY HART", "TOBY"])]], ["HART", "TOBY HART|TOBY"], ["HART", GUARD, "TOBY HART|TOBY"], 1),
    "a relative before the build knows a full name": (
        ENGLISH, [[("TOBY", ["HART"])], [("HART", ["CLARA HART"])]], [], ["TOBY", "CLARA HART"], 0),
    "two relatives in one reply": (
        ENGLISH, [[("HART", ["CLARA HART"]), ("HART", ["TOBY HART", "TOBY"])]], [], ["CLARA HART", "TOBY HART|TOBY"], 0),
    "all new names of a relative go together": (
        ENGLISH, [[("HART", ["CLARA HART", GUARD])], [(GUARD, ["HART", "TOBY HART", "TOBY"])]],
        ["CLARA HART", "TOBY HART|TOBY"], ["HART|CLARA HART", "TOBY HART|TOBY", GUARD], 1),
    "a family name and a description that two relatives share": (
        ENGLISH, [[("HART", ["CLARA HART", GUARD])], [(GUARD, ["TOBY", "HART"])]], ["CLARA HART", "TOBY"], ["HART|CLARA HART", "TOBY", GUARD], 1),
    "a family name and a description that two relatives share, twice": (
        ENGLISH, [[("HART", ["CLARA HART", GUARD])], [(GUARD, ["TOBY", "HART"]), (GUARD, [])], [(GUARD, ["TOBY", "HART"])]], ["CLARA HART", "TOBY"],
        ["HART|CLARA HART", "TOBY", GUARD], 1),
    "a man in the crowd is not a cook who shares his description": (
        ENGLISH, [[(GUARD, ["THE COOK"])], [(CROWD, ["MABEL", GUARD])]], [], [f"{GUARD}|THE COOK", f"{CROWD}|MABEL"], 0),
    "a relative keeps the row that a family name led": (
        ENGLISH, [[("HART", ["TOBY HART", GUARD])], [("HART", ["CLARA HART"]), ("TOBY HART", [])], [(GUARD, ["CLARA HART", "HART"])]],
        ["CLARA HART", "TOBY HART"], ["HART|TOBY HART", "CLARA HART", GUARD], 0),
    "a part of the full name in the same row is no stranger": (
        ENGLISH, [[("TOBY HART", ["MR. HART"])], [(GUARD, ["TOBY HART", "TOBY"])]], [], [f"TOBY HART|MR. HART|{GUARD}|TOBY"], 0),
    "a family name and then the full name of the same person": (
        ENGLISH, [[("TOBY", ["HART"])], [("HART", ["TOBY HART"])]], [], ["TOBY|HART|TOBY HART"], 0),
    "two rows with the cook in one reply prove nothing about the guard": (
        ENGLISH, [[("THE GUARD", ["THE COOK"])], [("HART", ["THE COOK"]), ("THE COOK", [])]], [], ["THE GUARD", "HART", "THE COOK"], 0),
    "a nickname first, and later the full name": (
        ENGLISH, [[("TOBY", ["TOBIAS"])], [("TOBY", ["TOBY HART"])]], [], ["TOBY|TOBIAS|TOBY HART"], 0),
    "a first name with a title first, and later the full name": (
        ENGLISH, [[("TOBY", ["MR. HART"])], [("TOBY", ["TOBY HART", "HART"])]], [], ["TOBY|MR. HART|TOBY HART|HART"], 0),
    "a nickname first, and later the full name and a title": (
        write_text("Elizabeth, Lizzy, Miss Elizabeth, Elizabeth Bennet"), [[("ELIZABETH", ["LIZZY"])], [("ELIZABETH", ["MISS ELIZABETH", "ELIZABETH BENNET"])]],
        [], ["ELIZABETH|LIZZY|MISS ELIZABETH|ELIZABETH BENNET"], 0),
    "a full name that adds a word in the middle": (
        write_text("Mary Bell, Molly, Mary Ann Bell"), [[("MARY BELL", ["MOLLY"])], [("MARY BELL", ["MARY ANN BELL"])]], ["MOLLY", "MARY ANN BELL"], ["MARY BELL|MOLLY", "MARY ANN BELL"], 1),
    "a Japanese nickname first, and later the full name": (
        write_text("太郎, 若紫, 田中太郎", UNCASED), [[("太郎", ["若紫"])], [("太郎", ["田中太郎"])]], [], ["太郎|若紫|田中太郎"], 0),
    "a Western nickname in Japanese, and later the full name with the first name first": (
        write_text("ノラ, 銀狐, ノラ・ベルク", UNCASED), [[("ノラ", ["銀狐"])], [("ノラ", ["ノラ・ベルク"])]], [], ["ノラ|銀狐|ノラ・ベルク"], 0),
    "a Western family name in Chinese, and later the full name of a relative": (
        write_text("贝克, 安娜, 托马斯·贝克", UNCASED), [[("贝克", ["安娜"])], [("贝克", ["托马斯·贝克"])]], ["安娜", "托马斯·贝克"], ["贝克|安娜", "托马斯·贝克"], 1),
    "a family name with a first name, and later with a title": (
        write_text("Winterbourne, Frederick, Mr. Winterbourne"), [[("WINTERBOURNE", ["FREDERICK"])], [("WINTERBOURNE", ["MR. WINTERBOURNE"])]],
        ["FREDERICK|MR. WINTERBOURNE"], ["WINTERBOURNE|FREDERICK|MR. WINTERBOURNE"], 1),
    "a family name with a first name, and later the full name of a relative": (
        ENGLISH, [[("HART", ["MABEL"])], [("HART", ["CLARA HART"])]], ["MABEL", "CLARA HART"], ["HART|MABEL", "CLARA HART"], 1),
    "a new relative behind a title": (
        ENGLISH, [[("THE DOCTOR", ["MABEL", "MR. HART"]), ("TOBY", ["TOBY HART", "HART"])], [("THE DOCTOR", ["HART", "CLARA HART", "MR. HART"])]],
        [], ["THE DOCTOR", "MABEL|MR. HART", "TOBY|TOBY HART", "CLARA HART"], 1),
    "a full form of a name behind a title of two people": (     # DR. VALE is VALE, and only EDWARD needs a question.
        write_text("Dr. Vale, Vale, Edward, the Doctor"), [[("THE DOCTOR", ["DR. VALE"])], [("THE DOCTOR", ["EDWARD"])], [("THE DOCTOR", ["VALE"])]],
        ["DR. VALE|VALE", "EDWARD"], ["DR. VALE|VALE", "THE DOCTOR", "EDWARD"], 1),
    "a shared name of two known people": (
        ENGLISH, [[("MABEL", ["HART"])], [("TOBY", ["HART"])]], [], ["MABEL", "TOBY"], 0),
    "Your Majesty": (
        ENGLISH, [[("YOUR MAJESTY", ["LOUIS"])], [("YOUR MAJESTY", ["EDWARD"])]], ["LOUIS", "EDWARD"], ["YOUR MAJESTY", "LOUIS", "EDWARD"], 1),
    "my Lord": (
        ENGLISH, [[("MY LORD", ["LOUIS"])], [("MY LORD", ["EDWARD"])]], ["LOUIS", "EDWARD"], ["MY LORD", "LOUIS", "EDWARD"], 1),
    "d'Artagnan is a name": (
        write_text("d'Artagnan, Athos, the musketeer"), [[("THE MUSKETEER", ["D'ARTAGNAN"])], [("THE MUSKETEER", ["ATHOS"])]],
        ["D'ARTAGNAN", "ATHOS"], ["THE MUSKETEER", "D'ARTAGNAN", "ATHOS"], 1),
    "von Aarfeld is a name": (
        write_text("von Aarfeld, Ludwig, der Hauptmann", "Nun sprach {}. "), [[("DER HAUPTMANN", ["VON AARFELD"])], [("DER HAUPTMANN", ["LUDWIG"])]],
        ["VON AARFELD", "LUDWIG"], ["DER HAUPTMANN", "VON AARFELD", "LUDWIG"], 1),
    "a French landlady": (
        write_text("Marie Dupont, M. Dupont, la vieille femme", "Alors {} parla. "),
        [[("LA VIEILLE FEMME", ["MARIE DUPONT"])], [("LA VIEILLE FEMME", ["M. DUPONT"])]],
        ["MARIE DUPONT", "M. DUPONT"], ["LA VIEILLE FEMME", "MARIE DUPONT", "M. DUPONT"], 1),
    "a Spanish guard": (
        write_text("Sofía García, Sr. García, el guarda", "Ahora {} habló. "), [[("EL GUARDA", ["SOFÍA GARCÍA"])], [("EL GUARDA", ["SR. GARCÍA"])]],
        ["SOFÍA GARCÍA", "SR. GARCÍA"], ["EL GUARDA", "SOFÍA GARCÍA", "SR. GARCÍA"], 1),
    "a Russian watchman": (
        write_text("Алексей, Саша, старый сторож", "Тут {} сказал. "), [[("АЛЕКСЕЙ", ["СТАРЫЙ СТОРОЖ"])], [("СТАРЫЙ СТОРОЖ", ["САША"])]],
        ["АЛЕКСЕЙ|САША"], ["АЛЕКСЕЙ|САША|СТАРЫЙ СТОРОЖ"], 1),
}


# reply: rows of the cast. The first group is the cast of the build before #3826, the second has the names that it lost.
WHOLE = {
    "#3826 two descriptions with one name": (ENGLISH, [(GUARD, ["TOBY"]), (TALL, ["TOBY"])], [GUARD, TALL], ["TOBY"]),
    "two descriptions with two names of one person": (
        ENGLISH, [(GUARD, ["TOBY", "MR. HART"]), (TALL, ["TOBY", "MR. HART"])], [GUARD, TALL], ["TOBY"]),
    "two descriptions with a short name and a full name": (
        ENGLISH, [(GUARD, ["TOBY", "TOBY HART"]), (TALL, ["TOBY", "TOBY HART"])], [GUARD, TALL], ["TOBY HART"]),
    "#3798 two men in the crowd who have two names each": (
        ENGLISH, [(CROWD, ["TOBY", "TOBY HART"]), (CROWD, ["MILES", "MILES VANE"])], [CROWD + "|TOBY|TOBY HART"], ["MILES VANE"]),
    "a couple with one family name": (ENGLISH, [("THE OLD MAN", ["HART"]), ("THE OLD WOMAN", ["HART"])], ["THE OLD MAN", "THE OLD WOMAN"], ["HART"]),
    "a German couple": (write_text("Keller, der alte Mann, die alte Frau", "Nun sprach {}. "),
                        [("DER ALTE MANN", ["KELLER"]), ("DIE ALTE FRAU", ["KELLER"])], ["DER ALTE MANN", "DIE ALTE FRAU"], ["KELLER"]),
    "a Chinese couple": (write_text("欧阳, 老板, 老太太", "{}说道。"), [("老板", ["欧阳"]), ("老太太", ["欧阳"])], ["老板", "老太太"], ["欧阳"]),
    "a Chinese couple with a family name of one character": (
        write_text("王夫人, 王熙凤, 王", "{}说道。"), [("王夫人", ["王"]), ("王熙凤", ["王"])], ["王夫人", "王熙凤"], []),
    "a Chinese lady with a family name of one character": (     # 王夫人 can be a description, so her family name gets the row.
        write_text("老板, 老太太, 王夫人, 王", "{}说道。"), [("老板", ["王夫人", "王"]), ("老太太", ["王夫人", "王"])], ["老板", "老太太"], ["王"]),
    "a lady of the palace": (write_text("紫の上, 老人, 少年", UNCASED), [("老人", ["紫の上"]), ("少年", ["紫の上"])], ["老人", "少年"], ["紫の上"]),
    "a teacher of two pupils": (write_text("先生, 老人, 少年", UNCASED), [("老人", ["先生"]), ("少年", ["先生"])], ["老人", "少年"], []),
    "two sisters": (write_text("しのぶ, ほのか, 白石", UNCASED), [("しのぶ", ["白石"]), ("ほのか", ["白石"])], ["しのぶ", "ほのか"], []),
    "a name that a person with a name has too": (ENGLISH, [("HART", ["TOBY HART"]), ("THE CAPTAIN", ["TOBY HART"])], ["HART", "THE CAPTAIN"], ["TOBY HART"]),
    "a name of two people with names": (ENGLISH, [("MABEL", ["HART"]), ("TOBY", ["HART"])], ["MABEL", "TOBY"], []),
    "a name with a row": (ENGLISH, [(GUARD, ["TOBY"]), (TALL, ["TOBY"]), ("TOBY", [])], [GUARD, TALL, "TOBY"], []),
    "#3798 two men in the crowd": (ENGLISH, [(CROWD, ["TOBY"]), (CROWD, ["MILES"])], [CROWD + "|TOBY"], ["MILES"]),
    "#3973 a woman in the crowd and her brother": (
        ENGLISH, [(WOMAN, ["CLARA HART", "HART"]), ("HART", ["TOBY HART"])], [f"{WOMAN}|CLARA HART", "HART|TOBY HART"], []),
    "#3973 one of the crowd and her brother": (
        ENGLISH, [("ONE OF THE CROWD", ["CLARA HART", "HART"]), ("HART", ["TOBY HART"])], ["ONE OF THE CROWD", "HART|TOBY HART"], ["CLARA HART"]),
    "#3973 brother and sister in the crowd": (
        ENGLISH, [(CROWD, ["CLARA HART", "HART"]), (CROWD, ["TOBY HART", "HART"])], [f"{CROWD}|CLARA HART|HART"], ["TOBY HART"]),
    "#3973 a short name after a full name in the crowd": (
        ENGLISH, [(CROWD, ["CLARA HART", "HART"]), (CROWD, ["TOBY", "HART"])], [f"{CROWD}|CLARA HART|HART", "TOBY"], []),
    "#3973 a full name after a short name in the crowd": (
        ENGLISH, [(CROWD, ["TOBY", "HART"]), (CROWD, ["CLARA HART", "HART"])], [f"{CROWD}|TOBY|HART", "CLARA HART"], []),
    "#3973 two rows in the crowd with one description and two more names": (
        ENGLISH, [(WOMAN, [GUARD, "TOBY"]), (WOMAN, ["TOBY HART", "MR. HART", GUARD])], [f"{WOMAN}|{GUARD}|TOBY", "TOBY HART"], []),
    "#3973 a row with only the family name": (ENGLISH, [("HART", []), ("ONE OF THE CROWD", ["MABEL", "HART"])], ["HART", "ONE OF THE CROWD", "MABEL"], []),
    "#3974 a refused label before two names": (ENGLISH, [(COOK, ["HART", "CLARA HART"])], ["CLARA HART|HART"], []),
    "#3974 two refused rows with the family name first": (ENGLISH, [(COOK, ["HART", "MABEL"]), (COOK, ["HART", "TOBY"])], ["MABEL", "TOBY"], []),
    "#3974 a refused label before two descriptions": (ENGLISH, [("MILES", []), (COOK, [GUARD, TALL])], ["MILES"], []),
    "#3974 a refused label before a name of another row": (ENGLISH, [(COOK, ["TOBY", "MILES"]), (GUARD, ["TOBY"])], ["MILES", f"{GUARD}|TOBY"], []),
    "#3974 a refused label before the family name of another row": (
        ENGLISH, [(COOK, ["HART", "CLARA HART"]), ("CLARA HART", [])], ["CLARA HART"], []),
    "#3974 two refused rows with a relative each": (
        ENGLISH, [(COOK, ["HART", "CLARA HART"]), (COOK, ["TOBY HART", "HART"])], ["CLARA HART", "TOBY HART"], []),
    "#3974 two refused rows for one person": (ENGLISH, [(COOK, ["MABEL"]), (COOK, ["CLARA HART", "MABEL"])], ["CLARA HART", "MABEL"], []),
    "#3974 a refused label before two full names": (ENGLISH, [(COOK, ["CLARA HART", "MILES VANE"])], ["CLARA HART", "MILES VANE"], []),
    "#3974 a refused label before two relatives": (ENGLISH, [(COOK, ["CLARA HART", "TOBY HART", "HART"])], ["CLARA HART", "TOBY HART"], []),
    "#3974 Russian sisters": (
        write_text("Ольга, Маша, Ирина, сёстры", "Вот {} вошла. "), [("СЁСТРЫ", ["ОЛЬГА", "МАША", "ИРИНА"])], ["ОЛЬГА", "ИРИНА", "МАША"], []),
    "#3974 two refused rows with one full name": (
        ENGLISH, [(COOK, ["TOBY HART", "HART"]), (COOK, ["TOBY HART", "TOBY"])], ["TOBY HART|HART|TOBY"], []),
    "#3974 two refused rows with one short name": (ENGLISH, [(COOK, ["TOBY", "HART"]), (COOK, ["MABEL", "HART"])], ["TOBY", "MABEL"], []),
    "#3974 two refused rows with one name and two descriptions": (ENGLISH, [(COOK, ["MABEL", GUARD]), (COOK, [TALL, "MABEL"])], ["MABEL"], []),
    "#3974 two refused rows with one Japanese full name": (
        write_text("田中花子, 花子, 田中, 庭の男", UNCASED), [("名無し", ["田中花子", "花子"]), ("名無し", ["田中", "田中花子"])], ["田中花子|花子|田中"], []),
    "#3974 a refused group": (ENGLISH, [("THE HARTS", ["HART", "CLARA HART", "TOBY HART"])], ["CLARA HART", "TOBY HART"], []),
    "#3974 a refused label before a group": (ENGLISH, [(COOK, ["THE GUARDS", "MABEL", "NED"])], ["MABEL", "NED"], []),
    "#3974 a refused label before a description": (ENGLISH, [(COOK, [GUARD, "MABEL"])], ["MABEL"], []),
    "#3974 a refused label before only a description": (ENGLISH, [(COOK, [GUARD])], [GUARD], []),
    "#3974 a refused Russian label": (
        write_text("Клара Берг, Берг, капитан", "Вот {} вошла. "), [("КАПИТАН", ["БЕРГ", "КЛАРА БЕРГ"])], ["КЛАРА БЕРГ|БЕРГ"], []),
    "#3974 two refused rows with one Korean description": (
        write_text("이서준, 박서준, 주인", "그때 {} 말했다. "), [("무명", ["주인", "이서준"]), ("무명", ["주인", "박서준"])], ["이서준", "박서준"], []),
    "#3974 a short name that a refused label and two others have": (
        ENGLISH, [(GUARD, ["MILES", "TOBY"]), (COOK, ["TOBY"]), ("TOBY HART", ["TOBY"]), (GUARD, ["TOBY", "NED"])], [GUARD, "MILES", "NED", "TOBY HART"], []),
    "#3974 a title that a refused label and somebody else have": (
        ENGLISH, [(COOK, ["MR. HART", "NED"]), ("MILES", ["MR. HART"]), (GUARD, ["TOBY HART", "MR. HART"]), (GUARD, ["NED"])],
        ["MILES", GUARD, "TOBY HART", "NED"], []),
    "a full name that two others have": (
        ENGLISH, [(GUARD, ["MILES", "TOBY HART"]), ("HART", ["TOBY HART"]), ("MR. HART", ["TOBY HART"]), (GUARD, ["TOBY HART", "NED"])],
        [GUARD, "MILES", "NED", "HART", "MR. HART"], []),
    "#3974 two men with one description, and a refused label before both": (
        ENGLISH, [("THE OLD MAN", ["MR. HART"]), ("THE OLD MAN", ["MILES VANE"]), (COOK, ["HART", "MR. HART"]), (COOK, ["MILES", "MILES VANE"])],
        ["THE OLD MAN", "MR. HART", "MILES VANE"], []),
    "#3974 one description for a man and somebody with two names, and a refused label before both": (
        ENGLISH, [(LANDLADY, ["TOBY HART"]), ("THE OLD MAN", ["MILES VANE"]), (COOK, ["TOBY HART", "TOBY"]), ("THE OLD MAN", ["MR. HART", "TOBY HART"]), (COOK, ["MILES VANE"])],
        ["THE OLD MAN", "MILES VANE", "MR. HART|TOBY HART"], []),
    "a title that three rows have": (ENGLISH, [("THE DOCTOR", ["THE CAPTAIN"]), ("TOBY", ["THE CAPTAIN"]), ("MILES", ["THE CAPTAIN"])],
                                     ["THE DOCTOR", "TOBY", "MILES"], []),
    "two short names of one person": (ENGLISH, [("TOBY", ["TOBY HART"]), ("HART", ["TOBY HART"])], ["TOBY", "HART"], []),
    "two groups with one name": (ENGLISH, [("THE GUARDS", ["MABEL"]), ("THE SOLDIERS", ["MABEL"])], ["THE GUARDS", "THE SOLDIERS"], ["MABEL"]),
    "a group of two people who have no other row": (ENGLISH, [("THE GUARDS", ["TOBY", "MILES"])], ["THE GUARDS"], ["TOBY", "MILES"]),
    "two groups, and one has another name": (ENGLISH, [("THE GUARDS", ["HART"]), ("THE SOLDIERS", ["HART", "MABEL"])], ["THE GUARDS", "THE SOLDIERS|MABEL"], ["HART"]),
    "a group and a row for one person claim a name": (
        ENGLISH, [("THE GUARDS", ["MABEL", "TOBY HART"]), ("HART", ["TOBY HART"])], ["THE GUARDS|MABEL", "HART"], []),
    "a group and a person who has another name": (     # LOUIS is Edward's, so only the other two need a row.
        ENGLISH, [("THE GUARDS", ["LOUIS", "MILES", "LIONEL"]), ("EDWARD BELL", ["LOUIS"])], ["THE GUARDS", "EDWARD BELL"], ["MILES", "LIONEL"]),
    "a short name of a person with a row": (ENGLISH, [("EDWARD BELL", ["NED"]), (GUARD, ["NED"])], ["EDWARD BELL", GUARD], []),
    "a family name of a person with a row": (ENGLISH, [("THE OLD MAN", ["HART"]), (GUARD, ["HART"]), ("TOBY", ["HART"])], ["THE OLD MAN", GUARD, "TOBY"], []),
    "a pronoun": (write_text("我, 老板, 老太太", "{}说道。"), [("老板", ["我"]), ("老太太", ["我"])], ["老板", "老太太"], []),
    "one reply that says who the guard is": (ENGLISH, [(GUARD, ["TOBY", "MR. HART"]), ("MILES", [])], [f"{GUARD}|TOBY|MR. HART", "MILES"], []),
}


class WholeBookTests(unittest.TestCase):
    def test_only_a_lost_name_changes_the_cast(self):
        for case, (text, rows, before, lost) in WHOLE.items():
            with self.subTest(case=case):
                cast, dropped = build_whole(rows, text)
                self.assertEqual({frozenset(row.split("|")) for row in before + lost}, get_groups(cast))
                self.assertEqual(lost, [row["name"] for row in cast[len(before):]])
                missing = {label for name, aliases in rows for label in (name, *aliases)} - set().union(*get_groups(cast))
                self.assertLessEqual(missing - {COOK, LANDLADY, "THE HARTS", "КАПИТАН", "СЁСТРЫ", "名無し", "무명"}, {alias for alias, _, _ in dropped})


class RefusedNameTests(unittest.TestCase):
    """The task log names each character that the cast doesn't have (#3974)."""

    def get_reasons(self, *labels):
        return cast_list.get_cast_attested_in_source([{"name": label, "aliases": []} for label in labels], ENGLISH)[2]

    def test_a_line_for_each_reason(self):
        self.assertEqual(["Left out COOK, LANDLADY: the text that the model read has this word with a small letter, not as a name.",
                          "Left out DORA, OLD COOK: the text that the model read does not have this name."],
                         cast_list.get_refused_name_lines(self.get_reasons("COOK", "DORA", "LANDLADY", "OLD COOK", "COOK", GUARD)))
        self.assertEqual([], cast_list.get_refused_name_lines([]))

    def test_a_long_list_is_cut_with_a_count(self):
        names = [f"DORA {chr(65 + number)}" for number in range(26)]
        for count, end in ((20, "DORA S, DORA T: "), (21, "DORA S, DORA T and 1 more: "), (26, "DORA S, DORA T and 6 more: ")):
            line, = cast_list.get_refused_name_lines(self.get_reasons(*names[:count]))
            self.assertIn(end, line)
        line, = cast_list.get_refused_name_lines(self.get_reasons("DORA\n" + 100 * "X"))
        self.assertEqual("Left out DORA " + 55 * "X" + "...: the text that the model read does not have this name.", line)

    def test_only_printable_characters_and_one_reason_for_a_name(self):
        self.assertEqual(["Left out COOK: the text that the model read has this word with a small letter, not as a name.",
                          "Left out [31MDORA B: the text that the model read does not have this name."],
                         cast_list.get_refused_name_lines([("COOK", paul_cast_parsing._ABSENT_NAME_REASON), ("\x1b[31MDORA\x00\u202eB", paul_cast_parsing._ABSENT_NAME_REASON), ("COOK", paul_cast_parsing._SMALL_LETTER_NAME_REASON)]))

    def test_a_name_stays_readable_in_each_script_and_never_leaves_an_empty_entry(self):
        for name in ("\u0639\u0644\u06cc\u200c\u0632\u0627\u062f\u0647", "\u0930\u093e\u091c\u0915\u0928\u094d\u200d\u092f\u093e", "ZOE\u0308", "\u738b\u5c0f\u660e"):    # Persian and Hindi join letters with U+200C and U+200D.
            self.assertEqual([f"Left out {name}, DORA: the text that the model read does not have this name."],
                             cast_list.get_refused_name_lines(self.get_reasons("\ue000", name, "\x00\x01", "DORA")))
        self.assertEqual([], cast_list.get_refused_name_lines(self.get_reasons("\ue000")))


class PartsTests(unittest.TestCase):
    def test_the_book_can_show_a_second_hart_before_his_first_row(self):
        text = ENGLISH + "Clara Hart watched as Toby Hart, the guard, unlocked the gate. "
        first = [("CLARA HART", ["HART"])]
        for names, status in ((["HART"], "refused"), (["HART", "CLARA HART"], "completed")):
            with self.subTest(names=names):
                reply = [("HART", [GUARD]), (GUARD, names)]
                cast, _, _, report = build_parts([first, reply, [("TOBY HART", [])]], text)
                self.assertEqual(status, report[1]["status"])
                self.assertEqual(status == "completed", is_one_row(cast, "CLARA HART", GUARD))
                self.assertIn(frozenset({"TOBY HART"}), get_groups(cast))

        only_one = ENGLISH.replace("Toby Hart", "Toby Vane")
        reply = [("HART", [GUARD]), (GUARD, ["HART"])]
        cast, _, _, report = build_parts([first, reply], only_one)
        self.assertEqual("completed", report[1]["status"])
        self.assertTrue(is_one_row(cast, "CLARA HART", GUARD))

        # A sentence-initial capital alone cannot prove a second first name. His later row can.
        text = "Then Clara Hart spoke. Now Hart approached the guard. Toby Hart, the guard, spoke. "
        cast, _, _, report = build_parts([first, reply, [("TOBY HART", [])]], text)
        self.assertEqual(["completed"] * 3, [part["status"] for part in report])
        self.assertEqual({frozenset({"CLARA HART", "HART"}), frozenset({"TOBY HART"}), frozenset({GUARD})},
                         get_groups(cast))

    def test_a_second_hart_does_not_cancel_a_direct_claim_on_the_guard(self):
        """HART [THE GUARD] and THE GUARD [HART] stop counting when Toby Hart appears. They don't say that the guard is not Clara."""
        text = "Then Clara Hart spoke. Now Hart approached the guard. Toby Hart, the guard, spoke. "
        first, repeated = [("CLARA HART", ["HART"])], [("HART", [GUARD]), (GUARD, ["HART"])]
        for name, claim in itertools.product(("CLARA HART", "TOBY HART"), (True, False)):
            direct = [(name, [GUARD]) if claim else (GUARD, [name])]
            for later in ([[("TOBY HART", [])], direct], [direct, [("TOBY HART", [])]]):
                with self.subTest(name=name, windows=later):
                    cast, _, model, report = build_parts([first, repeated, *later], text)
                    self.assertEqual(["completed"] * 4, [part["status"] for part in report])
                    self.assertTrue(is_one_row(cast, name, GUARD))
                    self.assertFalse(is_one_row(cast, "CLARA HART", "TOBY HART"))
                    self.assertEqual([], model.two_people)

    def test_a_surname_can_be_shared_if_its_owner_has_no_fuller_name(self):
        """TOBY [HART] next to CLARA HART: HART alone doesn't say which of the two is the guard."""
        both_in_text = write_text("Toby, Toby Hart, Clara Hart, Hart, the guard")
        only_toby = write_text("Toby, Toby Hart, Hart, the guard")
        only_clara = write_text("Toby, Clara Hart, Hart, the guard")
        first, clara = ("TOBY", ["HART"]), ("CLARA HART", [])
        repeated, named = [("HART", [GUARD]), (GUARD, ["HART"])], [("HART", [GUARD]), (GUARD, ["HART", "TOBY"])]
        for text, windows, status, is_toby in (
                (both_in_text, [[first, clara], repeated], "refused", False),
                (both_in_text, [[first], [*repeated, clara]], "refused", False),
                (both_in_text, [[first], repeated], "refused", False),
                (only_clara, [[first], repeated, [clara]], "completed", False),
                (both_in_text, [[first, clara], named], "completed", True),
                (only_toby, [[first], repeated, [("TOBY HART", [])]], "completed", True)):
            with self.subTest(windows=windows):
                cast, _, _, report = build_parts(windows, text)
                self.assertEqual(status, report[1]["status"])
                self.assertEqual(is_toby, is_one_row(cast, "TOBY", GUARD))
                self.assertFalse(is_one_row(cast, "CLARA HART", GUARD))

    def test_which_labels_make_a_repeated_alias_unclear(self):
        """Only another person's name can. A full name, a description and the person's own name in the other order can't."""
        text = ENGLISH.replace("Toby Hart", "Toby Vane") + write_text("Miss Clara Hart, Nagy Anna, Nagy, the hart keeper")
        for person, other, status in (
                (("MABEL", ["CLARA HART"]), "MISS CLARA HART", "completed"), (("NAGY ANNA", ["NAGY"]), "TOBY", "completed"),
                (("CLARA HART", ["HART"]), "THE HART KEEPER", "completed"), (("TOBY", ["HART"]), "THE HART KEEPER", "completed"),
                (("TOBY", ["HART", "THE HART KEEPER"]), "MILES", "completed"),
                (("TOBY", ["HART"]), "MISS CLARA HART", "refused")):
            with self.subTest(person=person, other=other):
                name, (alias, *_) = person
                cast, _, _, report = build_parts([[person, (other, [])], [(alias, [GUARD]), (GUARD, [alias])]], text)
                self.assertEqual(status, report[1]["status"])
                self.assertEqual(status == "completed", is_one_row(cast, name, GUARD))

    def test_another_row_can_still_prove_a_repeated_description(self):
        """The pair alone doesn't let the guard bring MILES to MABEL. An own row for the guard and Mabel does, as before."""
        first, repeated = [("MABEL", ["CLARA HART"])], [("CLARA HART", [GUARD]), (GUARD, ["CLARA HART"])]
        for proof, is_one in (([], False), ([(GUARD, ["MABEL"])], True)):
            with self.subTest(proof=proof):
                cast, _, _, _ = build_parts([first, repeated, proof, [(GUARD, ["MILES", "MABEL"])]], ENGLISH)
                self.assertEqual(is_one, is_one_row(cast, "MABEL", "MILES"))

    def test_more_windows_do_not_read_the_book_again_for_one_surname(self):
        text = ENGLISH.replace("Toby Hart", "Toby Vane")
        def get_reads(descriptions):
            paul_cast_names._is_part_of_fuller_name_in_text.cache_clear()
            pairs = [[("HART", [label]), (label, ["HART"])] for label in descriptions]
            before = paul_cast_names._is_part_of_fuller_name_in_text.cache_info().misses
            cast, _, _, _ = build_parts([[("CLARA HART", ["HART"])], *pairs], text)
            self.assertEqual({frozenset({"CLARA HART", "HART", *descriptions})}, get_groups(cast))
            return paul_cast_names._is_part_of_fuller_name_in_text.cache_info().misses - before
        self.assertEqual((1, 1), (get_reads([GUARD]), get_reads([GUARD, TALL, "THE OLD MAN", "THE FAT MAN", "THE OLD WOMAN"])))

    def test_group_refusal_cannot_merge_an_unclear_common_word_or_rare_cjk_name(self):
        first = [("MABEL", ["CLARA HART"])]
        repeated = [("CLARA HART", [GUARD]), (GUARD, ["CLARA HART"])]
        group = [(GUARD, ["TOBY", "THE SOLDIERS"])]
        for alias, line in (
                ("MILES", "They walked five miles. Ten miles later, Miles spoke. "),
                ("ROSE", "She rose quickly and held a rose. Then Rose spoke. "),
                ("ERNST", "Das war sehr ernst und blieb ernst. Dann sagte Ernst etwas. ")):
            with self.subTest(alias=alias):
                text = ENGLISH.replace("Now Miles spoke. ", "") + line
                self.assertIsNone(paul_cast_names._get_label_kind(alias, text))
                cast, _, _, report = build_parts([first, repeated, [*group, ("LOUIS", [alias]), ("NED", [])]], text)
                self.assertEqual("refused", report[-1]["status"])
                self.assertFalse(is_one_row(cast, "LOUIS", alias))
                self.assertIn(frozenset({"NED"}), get_groups(cast))

        extra = "太郎は言った。太郎は笑った。太郎は歩いた。太郎は答えた。太郎は叫んだ。白石は言った。"
        pad = " " * len(extra)
        cast, _, _, report = build_parts(
            [first, repeated, [*group, ("太郎", ["白石"]), ("MILES\u00ad VANE", ["THE\u00ad CAPTAIN"])]],
            [ENGLISH + pad, ENGLISH + pad, ENGLISH + extra])
        self.assertEqual("refused", report[-1]["status"])
        self.assertFalse(is_one_row(cast, "太郎", "白石"))
        self.assertIn(frozenset({"MILES VANE", "THE CAPTAIN"}), get_groups(cast))
        self.assertTrue(all("\u00ad" not in label for row in cast for label in (row["name"], *row["aliases"])))

    def test_group_refusal_cannot_merge_a_name_that_starts_with_an_article(self):
        """The book writes Le Blanc with two capitals, but the Captain with one. So LE BLANC can be another person's name."""
        start = [[("MABEL", ["CLARA HART"])], [("CLARA HART", [GUARD]), (GUARD, ["CLARA HART"])]]
        group = (GUARD, ["TOBY", "THE SOLDIERS"])
        text = ENGLISH + write_text("Le Blanc, La Fleur")
        for alias, is_kept in (("LE BLANC", False), ("LA FLEUR", False), ("THE CAPTAIN", True), (TALL, True)):
            with self.subTest(alias=alias):
                cast, _, _, report = build_parts([*start, [group, ("LOUIS", [alias]), ("NED", [])]], text)
                self.assertEqual("refused", report[-1]["status"])
                self.assertEqual(is_kept, is_one_row(cast, "LOUIS", alias))
                self.assertIn(frozenset({"NED"}), get_groups(cast))

    def test_a_contested_alias_leaves_the_other_names_of_the_row(self):
        """THE GUARD [HART, MABEL] still says that the guard is Mabel after Toby claims HART too. The model can confirm it."""
        text = ENGLISH.replace("Toby Hart", "Toby Vane")
        first, contest = [("CLARA HART", ["HART", "MABEL"])], [("TOBY", ["HART"])]
        people = [("CLARA HART", "HART", "MABEL", GUARD), ("TOBY",)]
        for name, is_clara in ((None, False), ("MABEL", True), ("CLARA HART", True)):
            with self.subTest(name=name):
                repeated = [("HART", [GUARD]), (GUARD, ["HART", *filter(None, [name])])]
                cast, _, model, report = build_parts([first, repeated, contest], text, people)
                self.assertEqual(["completed"] * 3, [part["status"] for part in report])
                self.assertEqual(is_clara, is_one_row(cast, "CLARA HART", GUARD))
                self.assertFalse(is_one_row(cast, "TOBY", GUARD))
                self.assertEqual([("CLARA HART", "TOBY")], model.two_people)

    def test_titled_relatives_in_text_refuse_bare_surname(self):
        for lead, extra, other in (
                (("MR. HART", ["HART"]), "", "Mrs. Hart"),
                (("CLARA HART", ["HART", "MISS HART"]), "Miss Hart, ", "Mrs. Hart"),
                (("LORD HART", ["HART"]), "", "Lady Hart")):
            with self.subTest(lead=lead, other=other):
                text = write_text(f"{lead[0].title()}, {extra}{other}, Hart, the guard")
                cast, _, _, report = build_parts([[lead], [("HART", [GUARD]), (GUARD, ["HART"])]], text)
                self.assertEqual("refused", report[1]["status"])
                self.assertFalse(is_one_row(cast, lead[0], GUARD))

    def test_contested_repeated_alias_does_not_cancel_direct_evidence(self):
        text = ENGLISH.replace("Toby Hart", "Toby Vane")
        base_windows = [[("CLARA HART", ["HART"])], [("HART", [GUARD]), (GUARD, ["HART"])], [("TOBY", ["HART"])]]
        for owner in ("CLARA HART", "TOBY"):
            with self.subTest(owner=owner):
                cast, _, model, report = build_parts([*base_windows, [(owner, [GUARD])]], text)
                self.assertEqual(["completed"] * 4, [part["status"] for part in report])
                self.assertTrue(is_one_row(cast, owner, GUARD))
                self.assertEqual([("CLARA HART", "TOBY")], model.two_people)

    def test_preview_handles_legacy_string_spellings_in_prior_persons(self):
        alias, owner = get_key("CLARA HART"), get_key("MABEL")
        prior = {
            owner: (owner, frozenset({alias}), "MABEL"),
            alias: (owner, frozenset({alias}), "MABEL"),
        }
        rows = [{"name": "CLARA HART", "aliases": [GUARD]}, {"name": GUARD, "aliases": ["CLARA HART"]}]
        preview = paul_cast_parts._preview_cast_window(rows, ENGLISH, set(prior), prior, ())
        self.assertIsNone(preview[3])

    @given(order=st.permutations([0, 1, 2, 3]))
    @example(order=[0, 1, 2, 3])
    def test_group_refusal_keeps_only_isolated_names_in_the_partial_cast(self, order):
        first = [("NED", ["THE FAT MAN", "EDWARD", "MILES"]), ("TOBY", [])]
        repeated = [("EDWARD", [COOK, TALL]), (TALL, ["EDWARD", COOK])]
        mixed = [(COOK, ["EDWARD", "THE FAT MAN", "THE SOLDIERS"]), ("EDWARD", ["THE FAT MAN", "LIONEL"]),
                 (TALL, [COOK, "TOBY", "THE SOLDIERS"]), ("MILES VANE", ["THE CAPTAIN"])]
        mixed = [mixed[i] for i in order]
        cast, _, _, report = build_parts([first, repeated, mixed], ENGLISH)
        self.assertEqual([("completed", 1), ("completed", 1), ("refused", cast_list.MAX_ATTEMPTS)],
                         [(part["status"], part["attempts"]) for part in report])
        self.assertIn(frozenset({"MILES VANE", "THE CAPTAIN"}), get_groups(cast))
        self.assertIn(frozenset({"TOBY"}), get_groups(cast))
        self.assertFalse({"LIONEL", "THE SOLDIERS"} & set().union(*get_groups(cast)))

        for extra, later in (([("LOUIS", ["THE CAPTAIN"])], []), ([], [("LOUIS", ["THE CAPTAIN"])])):
            cast, _, _, report = build_parts([first, repeated, mixed + extra, later], ENGLISH)
            self.assertEqual("refused", report[2]["status"])
            self.assertFalse(is_one_row(cast, "MILES VANE", "THE CAPTAIN"))

    def test_recovered_partial_row_reserves_its_name(self):
        first = [("NED", ["THE FAT MAN", "EDWARD", "MILES"]), ("TOBY", []), ("MR. MILES VANE", [])]
        repeated = [("EDWARD", [COOK, TALL]), (TALL, ["EDWARD", COOK])]
        refused = [(COOK, ["EDWARD", "THE FAT MAN", "THE SOLDIERS"]), ("EDWARD", ["THE FAT MAN", "LIONEL"]),
                   (TALL, [COOK, "TOBY", "THE SOLDIERS"]), ("MILES VANE", ["THE CAPTAIN"])]
        cast, _, _, report = build_parts([first, repeated, refused], ENGLISH + write_text("Mr. Miles Vane"))
        self.assertEqual(["completed", "completed", "refused"], [part["status"] for part in report])
        self.assertIn(frozenset({"MR. MILES VANE"}), get_groups(cast))
        self.assertIn(frozenset({"MILES VANE", "THE CAPTAIN"}), get_groups(cast))

    def test_recovered_titled_row_reserves_its_original_key(self):
        first = [("NED", ["THE FAT MAN", "EDWARD", "MILES"]), ("TOBY", []), ("CAPTAIN M. REDWOOD", [])]
        repeated = [("EDWARD", [COOK, TALL]), (TALL, ["EDWARD", COOK])]
        refused = [(COOK, ["EDWARD", "THE FAT MAN", "THE SOLDIERS"]), ("EDWARD", ["THE FAT MAN", "LIONEL"]),
                   (TALL, [COOK, "TOBY", "THE SOLDIERS"]), ("MR. ED WOOD", ["THE CAPTAIN"])]
        cast, _, _, report = build_parts([first, repeated, refused], ENGLISH + write_text("Captain M. Redwood, Mr. Ed Wood"))
        self.assertEqual(["completed", "completed", "refused"], [part["status"] for part in report])
        self.assertIn(frozenset({"CAPTAIN M. REDWOOD"}), get_groups(cast))
        self.assertIn(frozenset({"MR. ED WOOD", "THE CAPTAIN"}), get_groups(cast))

    def test_only_a_steady_group_refusal_after_a_repeat_keeps_a_row(self):
        class Attempts:
            """The rows of one window, with another reply for each attempt."""
            def __init__(self, *replies):
                self.replies = iter(replies)
            def __iter__(self):
                return iter(next(self.replies))

        start = [[("MABEL", ["CLARA HART"])], [("CLARA HART", [GUARD]), (GUARD, ["CLARA HART"])]]
        group, miles = (GUARD, ["TOBY", "THE SOLDIERS"]), ("MILES VANE", ["THE CAPTAIN"])
        steady = [group, miles]
        dispute = [(GUARD, []), ("CLARA HART", [TALL]), (TALL, ["CLARA HART"]), ("LOUIS", ["CLARA HART"]), miles]
        for name, window, is_kept in (
                ("steady", Attempts(steady, steady, steady), True),
                ("a reply that is no cast", Attempts(steady, [("", [])], steady), False),
                ("another owner of the captain", Attempts(steady, steady, [group, ("MILES VANE", []), ("LOUIS", ["THE CAPTAIN"])]), False),
                ("the row changes", Attempts([group, ("MILES VANE", ["THE CAPTAIN", "THE COLONEL"])], steady, steady), False),
                ("rows trade a label", Attempts([group, ("MILES VANE", ["THE COLONEL"]), ("LOUIS", ["THE CAPTAIN"])],
                                                [group, miles, ("LOUIS", ["THE COLONEL"])], [group, miles, ("LOUIS", ["THE COLONEL"])]), False),
                ("no repeated description", [(TALL, ["TOBY", "THE SOLDIERS"]), miles], False),
                ("a dispute, no group", dispute, False)):
            with self.subTest(name):
                cast, _, _, report = build_parts([*start, window], ENGLISH)
                self.assertEqual(("refused", cast_list.MAX_ATTEMPTS), (report[2]["status"], report[2]["attempts"]))
                self.assertEqual(is_kept, frozenset({"MILES VANE", "THE CAPTAIN"}) in get_groups(cast))
                self.assertEqual(is_kept, "MILES VANE" in set().union(*get_groups(cast)))

    def test_a_group_refusal_cannot_introduce_another_merge_or_an_unattested_label(self):
        first = [("MABEL", ["CLARA HART"])]
        repeated = [("CLARA HART", [GUARD]), (GUARD, ["CLARA HART"])]
        group = [(GUARD, ["TOBY", "THE SOLDIERS"])]
        for row in (("LOUIS", ["MILES"]), ("LOUIS", ["THE GUARDS"]), ("LOUIS", [CROWD]), ("LOUIS", ["HE"]),
                    ("LOUIS", ["THE MISSING MAN"]), ("THE CAPTAIN", []), ("THE GUARDS", [])):
            with self.subTest(row=row):
                cast, _, _, report = build_parts([first, repeated, group + [row, ("NED", [])]], ENGLISH + write_text("He"))
                self.assertEqual("refused", report[-1]["status"])
                self.assertEqual({frozenset({"MABEL", "CLARA HART", GUARD}), frozenset({"NED"})}, get_groups(cast))

    def test_a_repeated_description_cannot_silently_absorb_a_new_person(self):
        windows = [[("MABEL", ["CLARA HART"])],
                   [("CLARA HART", [GUARD]), (GUARD, ["CLARA HART"]), ("TOBY", [])],
                   [(GUARD, ["MILES", "MABEL"])]]
        cast, _, model, report = build_parts(windows, ENGLISH)
        self.assertEqual(["completed"] * 3, [part["status"] for part in report])
        self.assertEqual([("MABEL", "MILES")], model.two_people)
        self.assertFalse(is_one_row(cast, "MABEL", "MILES"))
        self.assertIn(frozenset({"MILES"}), get_groups(cast))
        self.assertIn(frozenset({"TOBY"}), get_groups(cast))

    def test_a_repeated_description_cannot_make_a_separate_name_movable(self):
        windows = [[("MABEL", ["CLARA HART"]), (GUARD, [])],
                   [("CLARA HART", [GUARD]), (GUARD, ["CLARA HART"]), ("TOBY", [])],
                   [(GUARD, ["MILES"])], [("CLARA HART", ["MILES"])]]
        cast, _, _, report = build_parts(windows, ENGLISH)
        self.assertEqual(["completed"] * 4, [part["status"] for part in report])
        self.assertFalse(is_one_row(cast, "MABEL", "MILES"))
        self.assertIn(frozenset({"MILES", GUARD}), get_groups(cast))
        self.assertIn(frozenset({"TOBY"}), get_groups(cast))

    def test_repeated_shared_surname_cannot_assign_the_description(self):
        text = ENGLISH + write_text("Nora") + "Clara Hart watched as Toby Hart, the guard, unlocked the gate. "
        for already_known in (False, True):
            with self.subTest(already_known=already_known):
                first = [("CLARA HART", ["HART"])]
                reply = [("HART", [GUARD]), (GUARD, ["HART"])]
                (first if already_known else reply).append(("TOBY HART", []))
                windows = [first, reply, [("TOBY HART", [GUARD]), ("NORA", [])]]
                cast, _, _, report = build_parts(windows, text)
                self.assertEqual(["completed", "refused", "completed"], [part["status"] for part in report])
                self.assertEqual({frozenset(group) for group in (("CLARA HART", "HART"), ("TOBY HART", GUARD), ("NORA",))},
                                 get_groups(cast))

    def test_description_cannot_settle_a_dispute_over_an_alias(self):
        """A second owner, an extra name or a group still needs clarification (#4364)."""
        first = [("MABEL", ["CLARA HART"]), ("MILES", [TALL])]
        for lead, aliases, others in (
                ("MILES", ["CLARA HART"], []),
                ("NED", ["CLARA HART"], []),
                (TALL, ["CLARA HART"], []),
                (CROWD, ["CLARA HART"], []),
                ("THE GUARDS", ["CLARA HART"], []),
                (GUARD, ["CLARA HART", "MILES"], []),
                (GUARD, ["CLARA HART", "NED"], []),
                (GUARD, ["CLARA HART"], [("MILES", ["CLARA HART"])]),
                (GUARD, ["CLARA HART"], [("MILES", [GUARD])]),
                (GUARD, ["CLARA HART"], [(GUARD, ["MILES"])]),
                (GUARD, ["CLARA HART"], [("MABEL", [])])):
            reply = [("CLARA HART", [lead]), (lead, aliases), *others]
            with self.subTest(reply=reply):
                cast, _, _, report = build_parts([first, reply], ENGLISH)
                self.assertEqual("refused", report[-1]["status"])
                self.assertEqual(cast_list.MAX_ATTEMPTS, report[-1]["attempts"])
                self.assertEqual({frozenset(row) for row in (("MABEL", "CLARA HART"), ("MILES", TALL))}, get_groups(cast))

    def test_only_attested_labels_join_the_known_alias(self):
        windows = [[("MABEL", ["CLARA HART"])],
                   [("CLARA HART", [GUARD, "GHOST"]), (GUARD, ["CLARA HART", "UNSEEN"]), ("TOBY", [])]]
        cast, dropped, _, report = build_parts(windows, [ENGLISH, ENGLISH.replace("Clara Hart", "Some woman")])
        self.assertEqual(["completed", "completed"], [part["status"] for part in report])
        self.assertEqual({frozenset({"MABEL", "CLARA HART", GUARD}), frozenset({"TOBY"})}, get_groups(cast))
        self.assertEqual({("GHOST", "CLARA HART"), ("UNSEEN", GUARD)}, {drop[:2] for drop in dropped})

    def test_a_later_claim_on_the_description_still_needs_an_answer(self):
        windows = [[("MABEL", ["CLARA HART"])], [("CLARA HART", ["MABEL"]), (GUARD, ["CLARA HART"])],
                   [("MILES", [GUARD])], [("CLARA HART", ["MILES"])]]
        cast, dropped, model, report = build_parts(windows, ENGLISH)
        self.assertEqual(["completed"] * 4, [part["status"] for part in report])
        self.assertEqual([("MABEL", "MILES")], model.two_people)
        self.assertEqual({frozenset({"MABEL", "CLARA HART"}), frozenset({GUARD}), frozenset({"MILES"})}, get_groups(cast))
        self.assertIn(("CLARA HART", GUARD), {drop[:2] for drop in dropped})
        self.assertNotIn((GUARD, "CLARA HART"), {drop[:2] for drop in dropped})

    def test_repeated_alias_cannot_erase_an_earlier_dispute(self):
        windows = [[("MABEL", ["CLARA HART"]), (GUARD, [])],
                   [("CLARA HART", [GUARD]), (GUARD, ["CLARA HART"]), ("TOBY", [])]]
        cast, _, _, report = build_parts(windows, ENGLISH)
        self.assertEqual("completed", report[-1]["status"])
        self.assertEqual({frozenset({"MABEL", "CLARA HART"}), frozenset({GUARD}), frozenset({"TOBY"})}, get_groups(cast))

        alias, owner, guard = map(get_key, ("CLARA HART", "MABEL", GUARD))
        prior = dict.fromkeys((alias, owner), (owner, frozenset({alias}), {"MABEL", "CLARA HART"}))
        rows = [{"name": "CLARA HART", "aliases": [GUARD]}, {"name": GUARD, "aliases": ["CLARA HART"]}]
        for contested, retry in (({guard}, set()), (set(), {alias})):
            with self.subTest(contested=contested, retry=retry):
                preview = paul_cast_parts._preview_cast_window(rows, ENGLISH, set(prior), prior, contested, retry_disputes=retry)
                self.assertEqual(paul_cast_parsing._AMBIGUOUS_ROW_OWNER_REASON, preview[3])
                self.assertIn(alias, preview[4])

    def test_a_repeated_alias_does_not_authorize_another_name_or_a_group_owner(self):
        for lead, extra in (("MABEL", ["MILES"]), ("THE GUARDS", [])):
            with self.subTest(lead=lead):
                first = [(lead, ["CLARA HART"])]
                reply = [("CLARA HART", [GUARD, *extra]), (GUARD, ["CLARA HART"])]
                cast, _, _, report = build_parts([first, reply], ENGLISH)
                self.assertEqual("refused", report[-1]["status"])
                self.assertEqual([{"name": lead, "aliases": ["CLARA HART"]}], cast)

    def test_a_restated_description_stays_with_its_person(self):
        """#4422: a later part says HART [THE GUARD] and THE GUARD [HART]. Both are what the prompt listed, so nothing changes."""
        clara, hart = "CLARA HART", "HART"
        person = {clara, hart, GUARD, TALL}
        for name, rows in {
                "the pair of the issue": [(hart, [GUARD]), (GUARD, [hart])],
                "the full name leads": [(clara, [GUARD]), (GUARD, [clara])],
                "each row has another name": [(hart, [GUARD]), (GUARD, [clara])],
                "only the name says it": [(clara, [hart, GUARD]), (GUARD, [hart])],
                "only the description says it": [(clara, [hart]), (GUARD, [clara])],
                "three rows": [(clara, [hart]), (hart, [GUARD]), (GUARD, [hart])],
                "two descriptions": [(hart, [GUARD, TALL]), (GUARD, [hart]), (TALL, [hart])],
                "a pair for each description": [(hart, [GUARD]), (GUARD, [hart]), (hart, [TALL]), (TALL, [hart])],
                "descriptions only": [(GUARD, [TALL]), (TALL, [GUARD])],
                "the name and another description": [(hart, [GUARD]), (GUARD, [TALL])],
                "the full name has a row of its own": [(clara, []), (TALL, [hart, GUARD]), (GUARD, [clara])],
                "both names have a row of their own": [(clara, []), (hart, [TALL]), (TALL, [hart, GUARD])]}.items():
            for text in (ENGLISH, ONE_HART):
                for reply in (rows, rows[::-1]):
                    for times in (1, 3):
                        with self.subTest(name, one_hart=text == ONE_HART, first=reply[0][0], times=times):
                            cast, dropped, model, report = build_parts(
                                [[(clara, [hart, GUARD, TALL]), ("TOBY", [])], *[[*reply, ("MILES", [])]] * times], text)
                            self.assertEqual({("completed", 1)}, {(part["status"], part["attempts"]) for part in report})
                            self.assertEqual({frozenset(person), frozenset({"TOBY"}), frozenset({"MILES"})}, get_groups(cast))
                            self.assertEqual(([], []), (model.questions, dropped))

    def test_a_restated_title_or_a_person_without_a_name_stays_too(self):
        for first, rows in (
                (("CLARA HART", ["HART", "THE DOCTOR"]), [("HART", ["THE DOCTOR"]), ("THE DOCTOR", ["HART"])]),
                (("CLARA HART", ["HART", "THE CAPTAIN"]), [("HART", ["THE CAPTAIN"]), ("THE CAPTAIN", ["HART"])]),
                ((GUARD, ["CLARA HART", "HART"]), [("HART", [GUARD]), (GUARD, ["HART"])]),
                ((GUARD, [TALL]), [(GUARD, [TALL]), (TALL, [GUARD])])):
            for reply in (rows, rows[::-1]):
                with self.subTest(first=first, lead=reply[0][0]):
                    cast, dropped, model, _ = build_parts([[first], reply], ENGLISH)
                    self.assertEqual({frozenset({first[0], *first[1]})}, get_groups(cast))
                    self.assertEqual(([], []), (model.questions, dropped))

    def test_a_restated_description_can_bring_a_new_one(self):
        for rows in ([("HART", [GUARD]), (GUARD, ["HART", TALL])], [("CLARA HART", ["HART", GUARD]), (GUARD, ["CLARA HART", TALL])]):
            with self.subTest(rows=rows):
                cast, dropped, model, _ = build_parts([[("CLARA HART", ["HART", GUARD])], rows], ONE_HART)
                self.assertEqual({frozenset({"CLARA HART", "HART", GUARD, TALL})}, get_groups(cast))
                self.assertEqual(([], []), (model.questions, dropped))

    def test_a_restated_description_can_bring_a_new_one_next_to_another_hart(self):
        """The cast says that THE GUARD is CLARA HART. So it doesn't matter that HART alone can be TOBY HART too, or that the pair has no name."""
        first, nameless = ("CLARA HART", ["HART", GUARD, TALL, "THE OLD MAN"]), (GUARD, [TALL])
        for known, rows in (
                (("CLARA HART", ["HART", GUARD]), [("HART", [GUARD]), (GUARD, ["HART", "THE COOK"])]),
                (("CLARA HART", ["HART", GUARD]), [("HART", [GUARD]), (GUARD, ["CLARA HART", "THE COOK"])]),
                (first, [("HART", [GUARD]), (GUARD, ["HART", TALL, "THE OLD MAN", "THE COOK"])]),
                (first, [(TALL, [GUARD]), (GUARD, [TALL, "THE OLD MAN", "THE COOK"])]),
                (first, [(TALL, [GUARD]), (GUARD, [TALL, "THE COOK"]), ("HART", [])]),
                (nameless, [(TALL, [GUARD]), (GUARD, [TALL, "THE COOK"])])):
            for text in (ENGLISH, ONE_HART):
                for reply in itertools.permutations(rows):
                    with self.subTest(text="two Harts" if text == ENGLISH else "one Hart", reply=reply):
                        cast, dropped, model, report = build_parts([[("BELL", []), known], [*reply]], text)
                        self.assertEqual({frozenset({"BELL"}), frozenset({known[0], *known[1], "THE COOK"})}, get_groups(cast))
                        self.assertEqual(("completed", 1, [], []), (report[1]["status"], report[1]["attempts"], model.questions, dropped))

    def test_another_hart_next_to_her_does_not_take_the_restated_descriptions(self):
        """HART has a row of his own here, so he is another man. The cast still says that THE GUARD and THE TALL MAN are CLARA HART."""
        first = [("CLARA HART", ["HART", GUARD, TALL]), ("TOBY", [])]
        hart_leaves = [(TALL, [GUARD]), (GUARD, ["CLARA HART", TALL]), ("HART", [])]
        for hers, *replies in (
                ({GUARD, TALL}, hart_leaves),
                ({GUARD, TALL}, [(TALL, [GUARD]), (GUARD, ["CLARA HART"]), ("HART", ["CLARA HART"])]),
                ({GUARD, TALL, "THE COOK"}, [(TALL, [GUARD]), (GUARD, ["CLARA HART", "THE COOK"]), ("HART", [])]),
                ({GUARD, TALL, "THE COOK"}, hart_leaves, [("CLARA HART", [GUARD, TALL]), (GUARD, ["CLARA HART", "THE COOK"])])):
            for text in (ENGLISH, ONE_HART):
                for reply in itertools.permutations(replies[0]):
                    with self.subTest(text="two Harts" if text == ENGLISH else "one Hart", reply=reply, later=replies[1:]):
                        cast, dropped, model, report = build_parts([first, [*reply], *replies[1:]], text)
                        self.assertEqual({frozenset({"CLARA HART", *hers}), frozenset({"HART"}), frozenset({"TOBY"})}, get_groups(cast))
                        self.assertEqual({("completed", 1)}, {(part["status"], part["attempts"]) for part in report})
                        self.assertEqual([], model.questions)

    def test_the_reply_decides_which_of_the_two_harts_keeps_the_descriptions(self):
        """The cast has HART and CLARA HART as one person. If the reply makes them two, it also says who is THE GUARD. The older label is no reason."""
        for first, hers, other, *later in (((GUARD, ["HART", "CLARA HART", TALL]), "CLARA HART", "HART"),
                                           ((GUARD, ["CLARA HART", "HART", TALL]), "CLARA HART", "HART"),
                                           ((GUARD, ["CLARA HART", "HART", TALL]), "HART", "CLARA HART", [("CLARA HART", []), ("HART", [])]),
                                           (("HART", ["CLARA HART", GUARD, TALL]), "HART", "CLARA HART")):
            for rows in ([(TALL, [GUARD]), (GUARD, [hers, "THE COOK"])], [(hers, [GUARD]), (GUARD, [TALL, "THE COOK"])]):
                for reply in itertools.permutations([*rows, (other, [])]):
                    with self.subTest(first=first, reply=reply, later=later):
                        cast, _, model, report = build_parts([[first, ("TOBY", [])], [*reply], *later], ENGLISH)
                        self.assertEqual({frozenset({hers, GUARD, TALL, "THE COOK"}), frozenset({other}), frozenset({"TOBY"})}, get_groups(cast))
                        self.assertEqual(("completed", []), (report[1]["status"], model.questions))

    def test_a_label_that_both_harts_claim_joins_neither(self):
        """HART [THE TALL MAN] next to THE TALL MAN [CLARA HART] decides nothing about him, and THE COOK can be a new label of either."""
        tall, hers = (TALL, [GUARD]), {"CLARA HART", GUARD, TALL}
        for names, groups, rows, *later in (
                (["HART", "CLARA HART"], ({"CLARA HART", "THE COOK"}, {"HART"}, {GUARD}, {TALL}),
                 [(TALL, ["CLARA HART", GUARD]), ("HART", ["CLARA HART", TALL]), ("CLARA HART", ["THE COOK"])]),
                (["HART", "CLARA HART", "MABEL"], ({"CLARA HART", "THE COOK"}, {"HART"}, {"MABEL"}, {GUARD}, {TALL}),
                 [(TALL, ["CLARA HART", GUARD]), ("HART", [TALL]), ("MABEL", [TALL]), ("CLARA HART", ["THE COOK"])]),
                (["HART", "CLARA HART"], (hers, {"HART"}), [(GUARD, ["CLARA HART", "THE COOK"]), tall, ("HART", ["THE COOK"])]),
                (["HART", "CLARA HART"], (hers, {"HART"}, {"THE COOK"}), [(GUARD, ["CLARA HART", "THE COOK"]), tall, ("HART", [])], [("THE COOK", ["HART", "CLARA HART"])])):
            for reply in itertools.permutations(rows):
                with self.subTest(names=names, reply=reply, later=later):
                    cast, _, _, report = build_parts([[(GUARD, [*names, TALL]), ("TOBY", [])], [*reply], *later], ENGLISH)
                    self.assertEqual({*map(frozenset, groups), frozenset({"TOBY"})}, get_groups(cast))
                    self.assertEqual({"completed"}, {part["status"] for part in report})

    def check_all_orders(self, windows, *groups, questions=None):
        """Each order of the rows of the second window must give these groups. TOBY is in the first window, on his own."""
        first, second, *later = windows
        for reply in itertools.permutations(second):
            with self.subTest(first=first, reply=reply, later=later):
                cast, _, model, report = build_parts([[first, ("TOBY", [])], [*reply], *later], ENGLISH)
                self.assertEqual({*map(frozenset, groups), frozenset({"TOBY"})}, get_groups(cast))
                self.assertEqual({"completed"}, {part["status"] for part in report})
                if questions is not None:
                    self.assertEqual(questions, len(model.questions))

    def test_unnamed_restated_descriptions_do_not_guess_between_split_harts(self):
        """THE GUARD and THE TALL MAN name each other, but no Hart. If HART and CLARA HART are two people, the older label is no reason to choose."""
        pair, cook = [(TALL, [GUARD]), (GUARD, [TALL])], [(TALL, [GUARD]), (GUARD, [TALL, "THE COOK"])]
        harts, split = ({"HART"}, {"CLARA HART"}), [("CLARA HART", []), ("HART", [])]
        for one, other in (("HART", "CLARA HART"), ("CLARA HART", "HART")):
            first = (one, [other, GUARD, TALL])
            for rows, groups, questions in ((pair, ({GUARD}, {TALL}), 0), (cook, ({GUARD}, {TALL}, {"THE COOK"}), 2)):
                self.check_all_orders([first, rows, split], *harts, *groups, questions=questions)
                self.check_all_orders([first, [*rows, *split]], *harts, *groups, questions=0)
            self.check_all_orders([(GUARD, [one, other, TALL]), [*cook, *split]], *harts, {GUARD}, {TALL}, {"THE COOK"}, questions=0)

    def test_a_hart_next_to_an_unnamed_pair_is_not_the_guard(self):
        """HART [] next to the pair says that he is neither of the two, if he is another man than CLARA HART. The next rows then decide."""
        pair, hers, old = [(TALL, [GUARD]), (GUARD, [TALL])], ("CLARA HART", ["HART", GUARD, TALL, "THE OLD MAN"]), "THE OLD MAN"
        split, claims = [("CLARA HART", []), ("HART", [])], [("CLARA HART", [GUARD]), ("HART", [TALL])]
        self.check_all_orders([(GUARD, ["CLARA HART", "HART", TALL]), [*pair, ("HART", [])], claims], {"CLARA HART", GUARD}, {"HART"}, {TALL})
        cook_first = [(TALL, [GUARD]), (GUARD, ["THE COOK", TALL])]
        self.check_all_orders([(GUARD, ["CLARA HART", "HART", TALL]), [*cook_first, ("HART", [])], claims], {"CLARA HART", GUARD}, {"HART"}, {TALL, "THE COOK"})
        # The pair doesn't take THE TALL MAN from HART [THE TALL MAN], and doesn't give him to CLARA HART either.
        for rows in ([("CLARA HART", [])], [("CLARA HART", [GUARD])]):
            self.check_all_orders([hers, [(TALL, [old]), (old, [TALL]), *rows], split, [("HART", [TALL])]], {"CLARA HART"}, {"HART", TALL}, {old})
        self.check_all_orders([hers, [*pair, *split], [("HART", [TALL]), (TALL, [])]], {"CLARA HART"}, {"HART"}, {GUARD}, {TALL})
        # Without a row for a Hart, the pair sets nobody apart. So the next reply can say whose descriptions they are.
        self.check_all_orders([(GUARD, ["CLARA HART", "HART", TALL]), pair, [(GUARD, ["CLARA HART", TALL]), (TALL, [GUARD]), ("HART", [])]],
                              {"CLARA HART", GUARD, TALL}, {"HART"})
        # If nobody ever says whose they are, the two stay one person: a third one, next to both Harts.
        self.check_all_orders([(GUARD, ["CLARA HART", "HART", TALL]), [(TALL, [GUARD]), (GUARD, [TALL, "THE COOK"])], split],
                              {"CLARA HART"}, {"HART"}, {GUARD, TALL, "THE COOK"})

    def test_another_reply_can_name_the_person_of_an_unnamed_pair(self):
        """HART [] or CLARA HART [] next to the pair doesn't part the two descriptions if an earlier or a later reply says whose they are."""
        pair, named = [(TALL, [GUARD]), (GUARD, [TALL])], [(TALL, [GUARD]), (GUARD, ["CLARA HART", TALL])]
        his, hers, together = [("HART", [])], [("CLARA HART", [])], [{"CLARA HART", GUARD, TALL}, {"HART"}]
        for first in (("CLARA HART", ["HART", GUARD, TALL]), (GUARD, ["CLARA HART", "HART", TALL])):
            for later in ([[*named, *his]], [named, [*hers, *his]]):
                for row in (his, hers):
                    self.check_all_orders([first, [*pair, *row], *later], *together)
            self.check_all_orders([first, [*named, *his], [*pair, *his]], *together)
            self.check_all_orders([first, named, [*pair, *his], [*hers, *his]], *together)
        # A name for one of the two is enough. HART [THE TALL MAN] is about another man then.
        self.check_all_orders([(GUARD, ["HART", "CLARA HART", TALL]), [*pair, *his], [("CLARA HART", [GUARD]), (GUARD, ["CLARA HART"]), *his],
                               [("HART", [TALL])]], {"CLARA HART", GUARD}, {"HART", TALL}, questions=1)
        # But a pair about two other descriptions says nothing about these two. So CLARA HART [THE GUARD] still counts.
        old, porter = "THE OLD MAN", "THE PORTER"
        self.check_all_orders([("HART", ["CLARA HART", GUARD, TALL, old, porter]), [*pair, *his], [(old, [porter, "CLARA HART"]), (porter, [old])],
                               [*hers, *his], [("CLARA HART", [GUARD])]], {"CLARA HART", GUARD}, {"HART"}, {TALL}, {old}, {porter})

    def test_pairs_that_name_three_people_decide_nothing(self):
        """THE GUARD's rows name HART, CLARA HART and MABEL. That is no better than two names."""
        old, porter, people = "THE OLD MAN", "THE PORTER", ["CLARA HART", "HART", "MABEL"]
        rows = [(TALL, [GUARD, "CLARA HART"]), (old, [GUARD, "HART"]), (porter, [GUARD, "MABEL"]), (GUARD, [TALL, "THE COOK"])]
        self.check_all_orders([(GUARD, [*people, TALL, old, porter]), rows, [(name, []) for name in people]],
                              *({label} for label in (*people, GUARD, TALL, old, porter, "THE COOK")))

    def test_a_restated_description_can_come_into_dispute_later(self):
        """The rows before the pair can't make THE GUARD the other Hart's, because the two were one person then. The later rows can."""
        split, both = [("CLARA HART", []), ("HART", [])], (GUARD, ["CLARA HART", "HART"])
        for one, other in (("HART", "CLARA HART"), ("CLARA HART", "HART")):
            first, pair = (one, [other, GUARD]), [(one, [GUARD]), (GUARD, [one])]
            for later in ([both], [(GUARD, ["CLARA HART", "HART", "THE COOK"])]):
                self.check_all_orders([first, [*pair, (other, [])], later], {one}, {other}, {GUARD})
                self.check_all_orders([first, pair, split, later], {one}, {other}, {GUARD})
            self.check_all_orders([first, pair, split], {one, GUARD}, {other})
            self.check_all_orders([first, [first], pair, split], {one, GUARD}, {other})
            self.check_all_orders([first, pair, [first], pair, split], {one, GUARD}, {other})
        # THE OLD MAN [THE TALL MAN, HART] in the same reply counts too, before or after the pair.
        rows = [("CLARA HART", [GUARD]), (GUARD, ["CLARA HART", TALL]), ("THE OLD MAN", [TALL, "HART"]), ("HART", [])]
        self.check_all_orders([("CLARA HART", ["HART", GUARD, TALL, "THE OLD MAN"]), rows, split], {"CLARA HART", GUARD}, {"HART"}, {"THE OLD MAN"})

    def test_two_restated_pairs_in_one_reply_do_not_share_their_names(self):
        """CLARA HART [THE GUARD] says nothing about the pair of THE TALL MAN and THE OLD MAN, unless a row has labels of both pairs."""
        old, split = "THE OLD MAN", [("CLARA HART", []), ("HART", [])]
        for one, other in (("HART", "CLARA HART"), ("CLARA HART", "HART")):
            pair = [(one, [GUARD]), (GUARD, [one])]
            self.check_all_orders([(one, [other, GUARD, TALL, old]), [*pair, (TALL, [old, "THE COOK"]), (old, [TALL]), (other, [])]],
                                  {one, GUARD}, {other}, {TALL}, {old}, {"THE COOK"})
            self.check_all_orders([(one, [other, GUARD, "THE COOK"]), [(one, [GUARD]), (GUARD, [one, "THE PORTER"]), (other, ["THE COOK"]),
                                                                     ("THE COOK", [other, old])], split], {one, GUARD, "THE PORTER"}, {other, old}, {"THE COOK"})
        # A new label in both pairs doesn't link them. It can be about either Hart.
        rows = [("CLARA HART", [GUARD]), (GUARD, ["CLARA HART", "THE COOK"]), ("HART", [TALL]), (TALL, ["HART", "THE COOK"])]
        self.check_all_orders([(GUARD, ["CLARA HART", "HART", TALL]), rows, split], {"CLARA HART", GUARD}, {"HART", TALL})
        # THE GUARD [THE OLD MAN] links the two pairs, also if it comes last.
        rows = [("CLARA HART", [GUARD]), (TALL, [old]), (old, [TALL]), (GUARD, [old, "THE COOK"]), ("HART", [])]
        self.check_all_orders([(GUARD, ["HART", "CLARA HART", TALL, old]), rows], {"CLARA HART", GUARD, TALL, old, "THE COOK"}, {"HART"})
        # Linked rows with both names decide nothing.
        rows = [(TALL, [GUARD, "CLARA HART"]), (GUARD, [TALL, "THE PORTER"]), ("HART", [GUARD]), ("CLARA HART", [])]
        self.check_all_orders([(GUARD, ["HART", "CLARA HART", TALL]), rows, split], {"CLARA HART"}, {"HART"}, {GUARD}, {TALL, "THE PORTER"})

    def test_a_second_description_does_not_split_a_restated_name_off(self):
        """THE TALL MAN [CLARA HART] is about CLARA HART. So the pair of HART and THE GUARD is about her too, and not about a HART next to her."""
        first = [("CLARA HART", ["HART", GUARD, TALL]), ("TOBY", [])]
        for rows in ([("HART", [GUARD]), (GUARD, ["CLARA HART", "HART"]), (TALL, ["CLARA HART"])],
                     [("HART", [GUARD]), (GUARD, ["CLARA HART"]), (TALL, ["CLARA HART", "HART"])]):
            for reply in itertools.permutations(rows):
                with self.subTest(reply=reply):
                    cast, _, model, report = build_parts([first, [*reply]], ENGLISH)
                    self.assertEqual(("completed", 1, []), (report[1]["status"], report[1]["attempts"], model.questions))
                    self.assertTrue(is_one_row(cast, "CLARA HART", "HART"))

    def test_a_bare_name_next_to_a_restated_description_stays_with_the_person(self):
        """HART [] is no new person. THE GUARD [CLARA HART, HART] has both names, and THE GUARD [THE TALL MAN] has none that could compete."""
        for rows in ([("CLARA HART", [GUARD]), (GUARD, ["CLARA HART", "HART"])], [(TALL, [GUARD]), (GUARD, [TALL])]):
            for reply in itertools.permutations([*rows, ("HART", [])]):
                with self.subTest(reply=reply):
                    cast, _, model, _ = build_parts([[("CLARA HART", ["HART", GUARD, TALL])], [*reply]], ONE_HART)
                    self.assertEqual({frozenset({"CLARA HART", "HART", GUARD, TALL})}, get_groups(cast))
                    self.assertEqual([], model.questions)

    def test_a_new_description_is_judged_with_the_whole_book(self):
        """The last part has only "the Cook", which can be a name. The rest of the book has "the cook"."""
        rows = [("CLARA HART", []), (TALL, ["HART", GUARD]), (GUARD, ["CLARA HART", "THE COOK"])]
        cast, _, _, report = build_parts([[("CLARA HART", ["HART", GUARD, TALL])], [("CLARA HART", [])], rows],
                                         [ENGLISH, ENGLISH, ENGLISH.replace("the cook", "the Cook")])
        self.assertEqual(("completed", 1), (report[2]["status"], report[2]["attempts"]))
        self.assertTrue(is_one_row(cast, "CLARA HART", GUARD))

    def test_a_question_about_others_keeps_the_restated_description(self):
        restated = [("CLARA HART", ["HART"]), ("HART", [GUARD]), (GUARD, ["HART"])]
        other = ("THE CAPTAIN", ["THE FAT MAN"])
        first = [("CLARA HART", ["HART", GUARD]), ("TOBY", ["THE CAPTAIN"])]
        for windows in ([first, [*restated, other]], [first, restated, [other]]):
            with self.subTest(parts=len(windows)):
                cast, _, model, _ = build_parts(windows, ENGLISH)
                self.assertEqual(1, len(model.questions))
                self.assertIn(frozenset({"CLARA HART", "HART", GUARD}), get_groups(cast))

    def test_a_row_that_does_not_name_the_person_restates_nothing(self):
        """THE GUARD [THE COOK] can be a second guard, although THE TALL MAN [THE GUARD] is known. The reply is unclear, so nobody loses a label."""
        for new in ("THE COOK", "THE CAPTAIN"):
            for reply in itertools.permutations([(TALL, [GUARD]), ("HART", []), (GUARD, [new])]):
                with self.subTest(new=new, reply=reply):
                    cast, _, _, report = build_parts([[("HART", [TALL, GUARD])], [*reply]], ENGLISH)
                    self.assertEqual("refused", report[1]["status"])
                    self.assertEqual({frozenset({"HART", TALL, GUARD})}, get_groups(cast))

    def test_a_pair_that_the_second_try_repeats_keeps_the_description(self):
        """The first try gives the guard to Toby and is refused. That dispute was about the guard, not about HART."""
        class Attempts:
            def __init__(self, *replies):
                self.replies = iter(replies)
            def __iter__(self):
                return iter(next(self.replies))

        pair = [("HART", [GUARD]), (GUARD, ["HART"])]
        cast, _, _, report = build_parts([[("CLARA HART", ["HART", GUARD])], Attempts([("TOBY", [GUARD]), (GUARD, ["TOBY"])], pair)], ENGLISH)
        self.assertEqual(("completed", 2), (report[1]["status"], report[1]["attempts"]))
        self.assertEqual({frozenset({"CLARA HART", "HART", GUARD})}, get_groups(cast))

    def test_two_rows_that_do_not_name_each_other_are_two_people(self):
        """THE GUARD can be a second guard, and two people can have the family name HART."""
        for rows in ([("HART", [GUARD]), (GUARD, [])], [("HART", []), (GUARD, ["HART"])], [("CLARA HART", ["HART"]), (GUARD, ["HART"])],
                     [("CLARA HART", []), (GUARD, [])]):
            with self.subTest(rows=rows):
                cast, _, _, _ = build_parts([[("CLARA HART", ["HART", GUARD])], rows], ENGLISH)
                self.assertEqual({frozenset({"CLARA HART", "HART"}), frozenset({GUARD})}, get_groups(cast))

    def test_a_restated_description_does_not_beat_another_claim(self):
        pair = [("HART", [GUARD]), (GUARD, ["HART"])]
        first = [("CLARA HART", ["HART", GUARD]), ("TOBY", []), ("MILES", [])]
        for name, second, status in (
                ("another person has the description", [*pair, ("TOBY", [GUARD])], "refused"),
                ("another person has the name", [*pair, ("TOBY", ["HART"])], "refused"),
                ("a group has both", [*pair, (CROWD, ["HART", GUARD])], "refused"),
                ("the description has another person", [("HART", [GUARD]), (GUARD, ["HART", "MILES"])], "completed"),
                ("her row has another person", [*pair, ("HART", ["MILES", GUARD])], "completed")):
            for reply in (second, second[::-1]):
                with self.subTest(name, lead=reply[0]):
                    cast, _, _, report = build_parts([first, reply], ENGLISH)
                    self.assertEqual(status, report[1]["status"])
                    for other in ("TOBY", "MILES"):
                        self.assertFalse(is_one_row(cast, "CLARA HART", other))
                        self.assertFalse(is_one_row(cast, GUARD, other))

    def test_weak_evidence_stays_weak_after_the_pair(self):
        """The pair adds no proof, however often it comes. A later direct claim or an unclear one is judged as before."""
        pair = [("HART", [GUARD]), (GUARD, ["HART"])]
        for times in (1, 2, 3):
            with self.subTest(times=times):
                cast, _, _, _ = build_parts([[("CLARA HART", ["HART"])], *[pair] * times, [("TOBY HART", [])]], ENGLISH)
                self.assertFalse(is_one_row(cast, "TOBY HART", GUARD))
                self.assertFalse(is_one_row(cast, "TOBY HART", "CLARA HART"))
                _, _, model, _ = build_parts([[("CLARA HART", ["HART", GUARD])], *[pair] * times, [(GUARD, ["MILES", "MABEL"])]], ENGLISH)
                self.assertTrue(model.questions)

    def test_which_replies_only_restate_a_description(self):
        """Each condition of _get_restated_labels, with the labels that CLARA HART has so far."""
        clara, hart, guard, tall, miles, doctor = map(get_key, ("CLARA HART", "HART", GUARD, TALL, "MILES", "THE DOCTOR"))
        ours, OLD = frozenset({clara, hart, guard}), "THE OLD MAN"
        toby_hart, old, porter = map(get_key, ("TOBY HART", OLD, "THE PORTER"))
        his = frozenset({toby_hart, get_key("TOBY"), old, porter})

        def get_restated(rows, contested=(), retry=(), spellings=("CLARA HART", "HART", GUARD), aliases=(hart, guard), owner=clara):
            prior = {**dict.fromkeys({owner, *aliases}, (owner, frozenset(aliases), spellings)), miles: (miles, frozenset(), {"MILES"}),
                     **dict.fromkeys(his, (toby_hart, his - {toby_hart}, ("TOBY HART", "TOBY", OLD, "THE PORTER")))}
            return paul_cast_identity._get_restated_labels(
                [{"name": name, "aliases": also} for name, also in rows], prior, ENGLISH + write_text("Ghost"), contested, retry)

        pair = [("HART", [GUARD]), (GUARD, ["HART"])]
        self.assertEqual({guard: ("HART", ours)}, get_restated(pair))
        self.assertEqual({guard: ("HART", ours)}, get_restated(pair[::-1]))
        self.assertEqual({guard: ("HART", ours)}, get_restated([("HART", [GUARD]), (GUARD, ["HART", TALL])]))
        self.assertEqual({guard: ("CLARA HART", ours)}, get_restated([("HART", [GUARD]), ("CLARA HART", [GUARD]), (GUARD, ["CLARA HART"])]))
        more, two = ours | {tall}, {"aliases": (hart, guard, tall)}
        self.assertEqual({guard: ("HART", more), tall: ("HART", more)}, get_restated([(TALL, [GUARD, "HART"]), ("HART", [GUARD]), (GUARD, [TALL])], **two))
        # HART [CLARA HART] doesn't say whose descriptions these are, and NED isn't in the pair.
        self.assertEqual({guard: (TALL, more), tall: (GUARD, more)}, get_restated([(GUARD, [TALL]), (TALL, [GUARD]), ("HART", ["CLARA HART"]), ("NED", [])], **two))
        for name, rows, options in (
                ("no second row", [("HART", [GUARD])], {}),
                ("a second guard", [("HART", [GUARD]), (GUARD, [])], {}),
                ("a second guard next to the pair", [*pair, (GUARD, [])], {}),
                ("the other row has no alias", [("HART", []), (GUARD, ["HART"])], {}),
                ("no row names the other", [("CLARA HART", ["HART"]), (GUARD, ["HART"])], {}),
                ("its row has only a new description", [(TALL, [GUARD]), (GUARD, ["THE COOK"])], two),
                ("its other description has another person", [*pair, (GUARD, [TALL]), (TALL, ["MILES"])], two),
                ("its other description has a new title", [(GUARD, [TALL]), (TALL, [GUARD, "THE DOCTOR"])], two),
                ("only a third description says it", [(GUARD, [TALL]), (TALL, ["THE COOK"]), ("THE COOK", [TALL, "THE DOCTOR"])], {"aliases": (hart, guard, tall, get_key("THE COOK"))}),
                ("another person has it", [*pair, ("NED", [GUARD])], {}),
                ("another person has HART", [*pair, ("NED", ["HART"])], {}),
                ("her row names another person", [*pair, ("HART", ["MILES", GUARD])], {}),
                ("its row names another person", [("HART", [GUARD]), (GUARD, ["HART", "MILES"])], {}),
                ("its row has a new name", [("HART", [GUARD]), (GUARD, ["HART", "GHOST"])], {}),
                ("its row has a new title", [("HART", [GUARD]), (GUARD, ["HART", "THE DOCTOR"])], {}),
                ("its row has a group", [("HART", [GUARD]), (GUARD, ["HART", "THE GUARDS"])], {}),
                ("its row has a man in the crowd", [("HART", [GUARD]), (GUARD, ["HART", CROWD])], {}),
                ("HART is in dispute", pair, {"contested": {hart}}),
                ("HART was in dispute in the last try", pair, {"retry": {hart}}),
                ("only HART ties the rows, and HART is in dispute", [("HART", [GUARD]), (GUARD, ["CLARA HART"]), ("CLARA HART", [])], {"contested": {hart}}),
                ("only HART ties the rows, and HART was in dispute", [("HART", [GUARD]), (GUARD, ["CLARA HART"]), ("CLARA HART", [])], {"retry": {hart}}),
                ("a group owns it", pair, {"spellings": ("THE GUARDS", "HART", GUARD)}),
                ("a group with one spelling", pair, {"spellings": "THE GUARDS"}),
                ("a man in the crowd owns it", pair, {"spellings": (CROWD, "HART", GUARD)}),
                ("only one label so far", [(GUARD, ["HART"]), ("HART", [GUARD])], {"aliases": ()})):
            with self.subTest(name):
                self.assertEqual({}, get_restated(rows, **options))
                # Toby's pair in the same reply still counts, whatever is wrong with Clara's.
                self.assertEqual({old: ("TOBY", his)}, get_restated([*rows, ("TOBY", [OLD]), (OLD, ["TOBY"])], **options))
        # The other label is a name if there is one, and a name from the description's own row if there are two.
        self.assertEqual({old: ("TOBY", his), porter: (OLD, his)}, get_restated([(OLD, ["THE PORTER", "TOBY"]), ("THE PORTER", [OLD]), ("TOBY", [OLD])]))
        self.assertEqual({old: ("TOBY HART", his)}, get_restated([("TOBY", [OLD]), ("TOBY HART", [OLD]), (OLD, ["TOBY HART"])]))
        self.assertEqual({guard}, set(get_restated(pair, contested={guard}, retry={guard})))
        self.assertEqual({guard, doctor}, set(get_restated([("HART", [GUARD, "THE DOCTOR"]), (GUARD, ["HART"]), ("THE DOCTOR", ["HART"])], aliases=(hart, guard, doctor))))
        self.assertEqual({guard: (TALL, frozenset({guard, tall})), tall: (GUARD, frozenset({guard, tall}))},
                         get_restated([(GUARD, [TALL]), (TALL, [GUARD])], spellings=(GUARD, TALL), aliases=(tall,), owner=guard))

    def test_each_case_of_the_issues(self):
        for case, (text, windows, people, rows, questions) in PARTS.items():
            with self.subTest(case=case):
                cast, _, model, _ = build_parts(windows, text, [person.split("|") for person in people])
                self.assertEqual({frozenset(row.split("|")) for row in rows}, get_groups(cast))
                self.assertEqual(questions, len(model.questions), model.questions)

    def test_a_person_keeps_the_name_that_the_other_parts_use(self):
        """TOBY HART behind COOK is a new alias of TOBY, whom another part has. The row stays the row of TOBY (#3974)."""
        for windows in ([[("TOBY", [])], [(COOK, ["TOBY HART", "TOBY"])]], [[(COOK, ["TOBY HART", "TOBY"])], [("TOBY", [])]]):
            self.assertEqual([{"name": "TOBY", "aliases": ["TOBY HART"]}], build_parts(windows, ENGLISH)[0])

    def test_a_refused_label_stays_nobody_if_another_part_has_the_name(self):
        """The part with the reply has "the cook", or no Basil. If another part has "old Cook" or Basil, that changes nothing for this reply (#3974)."""
        person = frozenset({"MR. HART", "TOBY HART", "TOBY"})
        for label, old, new in ((COOK, "the cook", "old Cook"), ("BASIL", "Louis", "Basil")):
            for order, later in itertools.product((1, -1), ([("MILES", [])], [(label, [])])):
                with self.subTest(label=label, order=order, later=later):
                    windows = [[("MR. HART", ["TOBY HART"])], [(label[:2] + "\u00ad" + label[2:], ["TOBY", "TOBY HART"])]][::order]
                    cast = build_parts([*windows, later], [ENGLISH, ENGLISH, ENGLISH.replace(old, new)])[0]
                    self.assertEqual({person, frozenset({later[0][0]})}, get_groups(cast))

    def test_an_unclear_answer_does_not_split_a_person(self):
        """Only the answer "two people" keeps the names behind COOK apart. A reply without an answer does not (#3974)."""
        windows = [[(GUARD, [])], [("TOBY", [GUARD])], [("TOBY HART", [GUARD])], [(COOK, ["TOBY", "TOBY HART"])]]
        self.assertIn(frozenset({"TOBY", "TOBY HART"}), get_groups(build_parts(windows, ENGLISH, clear=False)[0]))

    def test_a_refused_label_makes_no_later_reply_fail(self):
        """A failed reply loses the characters of its part. The names behind COOK must not cause that (#3974)."""
        text = ENGLISH + write_text("Mrs. Hart")
        for windows, people in (
                ([[(COOK, [GUARD, "THE DOCTOR", "NED"]), ("TOBY", [GUARD])], [("TOBY", ["HART"]), (GUARD, ["MILES", "THE DOCTOR"]), ("THE DOCTOR", ["NED"])]],
                 {"NED", "TOBY", "MILES"}),
                ([[("MABEL", ["CLARA HART"]), ("TOBY HART", ["MR. HART"])], [(COOK, ["MRS. HART", "HART"])],
                  [("HART", ["MRS. HART", "CLARA HART"]), ("TOBY HART", ["HART"])]], {"MABEL", "TOBY HART", "MRS. HART"})):
            with self.subTest(windows=windows):
                cast, _, _, report = build_parts(windows, text)
                self.assertEqual({"completed"}, {window["status"] for window in report})
                self.assertLessEqual(people, set().union(*get_groups(cast)))

    def test_a_label_that_disappears_is_named_in_a_message(self):
        for case, windows, messages in (
                ("two people with one description", [[("TOBY", [GUARD])], [("MILES", [GUARD])]], [(GUARD, "TOBY", CONTESTED), (GUARD, "MILES", CONTESTED)]),
                ("two people with one title", [[("TOBY", ["THE DOCTOR"])], [("MILES", ["THE DOCTOR"])]],
                 [("THE DOCTOR", "TOBY", CONTESTED), ("THE DOCTOR", "MILES", CONTESTED)]),
                ("two people with one name", [[("TOBY", ["HART"])], [("MILES", ["HART"])]], [("HART", "TOBY", CONTESTED), ("HART", "MILES", CONTESTED)])):
            with self.subTest(case=case):
                cast, dropped, model, _ = build_parts(windows, ENGLISH)
                self.assertEqual({frozenset({"TOBY"}), frozenset({"MILES"})}, get_groups(cast))
                self.assertEqual(sorted(messages), sorted(dropped))
                self.assertEqual([], model.questions)       # The label has no lines of its own, so an answer changes nothing.

    def test_a_message_names_the_row_of_the_reply(self):
        """No reply had TOBY [MILES]. The two names stood in a row for the tall man."""
        for rows in ([[(GUARD, ["TOBY"])], [(TALL, ["TOBY", "MILES"])], [("THE OLD MAN", ["MILES"])]],
                     [[(GUARD, ["TOBY"]), (TALL, ["TOBY", "MILES"]), ("THE OLD MAN", ["MILES"])], []], [[(TALL, ["TOBY", "MILES", CROWD])], []]):
            with self.subTest(rows=rows):
                said = {(alias, name) for window in rows for name, aliases in window for alias in aliases}
                _, dropped, _, _ = build_parts(rows, ENGLISH)
                self.assertLessEqual({drop[:2] for drop in dropped}, said)
                self.assertEqual(len(dropped), len({drop[:2] for drop in dropped}), dropped)

    def test_no_message_for_a_label_that_stays_with_its_person(self):
        for windows in ([[(GUARD, ["TOBY"])], [("TOBY", [GUARD])]], [[(GUARD, [])], [("TOBY", [GUARD])]], [[(GUARD, [TALL, "TOBY"])], [(TALL, ["TOBY"])]]):
            with self.subTest(windows=windows):
                cast, dropped, _, _ = build_parts(windows, ENGLISH)
                self.assertEqual((1, []), (len(cast), dropped))

    def test_two_people_stay_two_people(self):
        """No later reply undoes the answer, and no shared label does."""
        first = [[(GUARD, ["TOBY"])], [(GUARD, ["MILES"])]]
        for later in ([("TOBY", ["MILES"])], [("MILES", ["TOBY"])], [("TOBY", ["TOBIAS"]), ("TOBIAS", ["MILES"])], [(TALL, ["TOBY", "MILES"])],
                      [(CROWD, ["TOBY", "MILES"])], [("THE GUARDS", ["TOBY"])], [(GUARD, ["TOBY", "MILES"])], [("MILES", [GUARD]), ("TOBY", [])]):
            for windows in ([*first, later], [*first, later, later], [first[0], later, first[1]]):
                with self.subTest(windows=windows):
                    cast, _, model, _ = build_parts(windows, ENGLISH, [["TOBY", "TOBIAS"], ["MILES"]])
                    if model.two_people:
                        self.assertFalse(is_one_row(cast, "TOBY", "MILES"), cast)
                    self.assertLessEqual({"TOBY", "MILES"}, set().union(*get_groups(cast)))

    def test_the_model_never_sees_two_people_in_one_row(self):
        """A later reply repeats what the prompt shows, and then it looks like a proof."""
        windows = [[(CROWD, ["MRS. HART", "THE OLD WOMAN"])], [(CROWD, ["THE OLD WOMAN", "HART"]), ("EDWARD BELL", ["BELL", CROWD])], []]
        prompts = []
        with patch.object(paul_cast_parts, "build_incremental_prompt", side_effect=lambda text, cast, **_: prompts.append(cast) or text):
            build_parts(windows, ENGLISH.replace("Mr. Hart", "Mrs. Hart"))
        self.assertFalse(is_one_row(prompts[2], "EDWARD BELL", "HART"), prompts[2])

    def test_a_title_of_many_people_does_not_slow_the_build(self):
        """24 people have the title THE DOCTOR. That is 276 pairs, but only 20 questions, and then one step for the rest."""
        names = [f"PERSON{chr(65 + number)}" for number in range(24)]
        windows = [[("THE DOCTOR", [name])] for name in names]
        text = write_text(", ".join([*(name.title() for name in names), "the Doctor"]))
        with patch.object(paul_cast_parts, "_get_people", wraps=paul_cast_identity._get_people) as get_people:
            cast, _, model, _ = build_parts(windows, text, [[name] for name in names])
        self.assertEqual({frozenset({name}) for name in ["THE DOCTOR", *names]}, get_groups(cast))
        self.assertEqual(cast_list.MAX_NAME_QUESTIONS, len(model.questions))
        self.assertLessEqual(get_people.call_count, 2 * len(windows) + cast_list.MAX_NAME_QUESTIONS)


class LabelKindTests(unittest.TestCase):
    def test_which_labels_are_names(self):
        """Only a clear name connects two replies. None is the safe answer: such a label is a person of its own."""
        french, german, spanish = "Alors {} parla. ", "Nun sprach {} leise. ", "Ahora {} habló. "
        for sentence, kind, labels in (
                (CASED, "name", "Toby, Mr. Hart, d'Artagnan, McLeod, O'Brien"), (CASED, "words", "the guard, his mother, don't know, a man in the yard, a man in the crowd"),
                (CASED, None, "the Doctor, Your Majesty, my Lord, I, The Colonel"), (CASED, "closed", "the guards, the twins, narrator, two men"),
                (german, "name", "von Aarfeld, Frau Keller, Ludwig von Aarfeld"), (german, "words", "der alte mann, von oben"), (german, None, "der Hauptmann, Eure Hoheit"),
                (french, "name", "d'Artagnan, Mme Morrel, monsieur Morrel, Dantès"), (french, None, "le Comte, l'Abbé, Votre Majesté"), (french, "words", "la vieille femme"),
                (spanish, "name", "don Diego, Inés del Río, señor Ortega, señora Ortega"), (spanish, None, "el Capitán"), ("Тут {} сказал. ", "name", "Анна Петровна, Родя, господин Крылов"),
                ("Тут {} сказал. ", "words", "высокий мужчина"), (UNCASED, "name", "田中太郎, しのぶ, ほのか, あやの, のり子, 白石しのぶ, 若紫"),
                (UNCASED, None, "庭の男, 先生, 少年, 紫の上, 隣のおじさん, あのひと, 社長, 門番の男"), ("{}说道。", "name", "林黛玉, 张三, 王熙凤"),
                ("{}说道。", None, "黑衣人, 年轻人, 花园里的男人, 师父, 老板, 王")):
            text = write_text(labels, sentence) * 4
            for label in map(str.strip, labels.split(",")):
                with self.subTest(label=label):
                    self.assertEqual(kind, paul_cast_names._get_label_kind(label.upper(), text))

    def test_a_man_in_the_crowd_is_never_a_name(self):
        """Also if the book gives him capitals. Two people can be that man."""
        self.assertEqual("words", paul_cast_names._get_label_kind(CROWD, write_text("A Man in the Crowd") * 4))

    def test_a_rare_japanese_label_is_never_a_clear_name(self):
        text = "庭野は言った。門番は言った。"
        self.assertEqual([None, None], [paul_cast_names._get_label_kind(label, text) for label in ("庭野", "門番")])


NAMES = ["TOBY", "MILES", "EDWARD", "LIONEL", "HART", "TOBY HART"]
OTHERS = [GUARD, TALL, "THE OLD MAN", CROWD, "THE DOCTOR", "THE CAPTAIN", "THE GUARDS"]


def write_rows(labels):
    return st.lists(st.tuples(st.sampled_from(labels), st.lists(st.sampled_from(labels), max_size=3, unique=True)).map(
        lambda row: (row[0], [alias for alias in row[1] if alias != row[0]])), min_size=1, max_size=4)


def write_first_rows(shared, *people):
    """Two replies that give the label ``shared`` to two people."""
    return st.tuples(*(st.sampled_from([[(shared, [person])], [(person, [shared])]]) for person in people))


rows_strategy = write_rows(NAMES + OTHERS)
# Few labels, so that the replies meet again and again.
windows_strategy = st.lists(st.sampled_from(NAMES + OTHERS), min_size=3, max_size=6, unique=True).flatmap(
    lambda labels: st.lists(write_rows(labels), min_size=2, max_size=5))
# (text, family name, people, labels that fit anybody). The first two people are relatives. A person whose first label is not a
# name has no name at all. The last two are groups.
BOOKS = {
    "English": (ENGLISH, "HART", [["CLARA HART", "MABEL"], ["TOBY HART", "TOBY", "MR. HART"], ["MILES VANE", "MILES"], ["THE COOK", "THE FAT MAN"], ["THE LANDLADY"],
                                  ["THE COLONEL"], ["THE GUARDS"], ["THE SOLDIERS"]], [GUARD, TALL, "THE DOCTOR", "THE CAPTAIN", "PORTER"]),
    "Japanese": (write_text("田中花子, 花子, 田中太郎, 太郎, 田中, 白石しのぶ, しのぶ, 太った男, 傷のある男, 老婆, 社長, 衛兵たち, 庭の男, 先生, 少年, 門番, 群衆の男", UNCASED), "田中",
                 [["田中花子", "花子"], ["田中太郎", "太郎"], ["白石しのぶ", "しのぶ"], ["太った男", "傷のある男"], ["老婆"], ["社長"], ["衛兵たち"]],
                 ["庭の男", "先生", "少年", "門番"])}
GROUPS = ("THE GUARDS", "THE SOLDIERS", "衛兵たち")


@st.composite
def write_true_replies(draw):
    """(book, replies). Each row is a list of labels of one person, with the name of the row first. HART leads a row only next to
    the full name. Up to two people can have a row under a label of NOBODY, also with HART and next to a relative."""
    book = draw(st.sampled_from(sorted(BOOKS)))
    _, family, people, shared = BOOKS[book]
    people = draw(st.one_of(st.lists(st.sampled_from(people), min_size=2, max_size=3, unique_by=tuple),
                            st.sampled_from(people[2:]).map(lambda other: [*people[:2], other])))
    shared = draw(st.lists(st.sampled_from(shared), min_size=1, max_size=2, unique=True))
    in_crowd = draw(st.lists(st.sampled_from(people), max_size=2, unique_by=tuple)) if book == "English" else []
    replies = []
    for _ in range(draw(st.integers(2, 4))):
        replies.append([])
        for person in draw(st.lists(st.sampled_from(people), min_size=1, max_size=3, unique_by=tuple)):
            if person[0] in GROUPS:
                replies[-1].append(person + draw(st.lists(st.sampled_from(shared), max_size=1)))
                continue
            row = draw(st.lists(st.sampled_from(person + shared), min_size=1, max_size=4, unique=True))
            if family in person[0] and not {*person}.isdisjoint(row) and draw(st.booleans()):
                row.insert(0 if person[0] in row and draw(st.booleans()) else len(row), family)
            if person in in_crowd and draw(st.booleans()):
                nobody = draw(st.sampled_from(NOBODY))
                if family in row and draw(st.booleans()):
                    row = [family, *(label for label in row if label != family)]
                if family in row and person[0] not in ("CLARA HART", *row) and nobody != COOK:      # Without a full name, two relatives in the crowd look like one person.
                    row.append(person[0])
                row.insert(0, nobody)
            replies[-1].append(row)
    return book, replies


@st.composite
def write_restating_replies(draw):
    """(first reply, later replies) about Clara. A later reply has one row for her and a row for some of her descriptions. In each
    pair of rows, one names the other. No row has a label that is new or somebody else's, except in the rows of Toby and Miles."""
    names = draw(st.sampled_from([["CLARA HART", "HART", "MABEL"], ["CLARA HART", "HART"], ["HART"], []]))
    texts = draw(st.lists(st.sampled_from([GUARD, TALL, "THE OLD WOMAN", "THE DOCTOR", "THE CAPTAIN"]), min_size=2 - bool(names), max_size=3, unique=True))
    ours = draw(st.permutations(names + texts))
    replies = []
    for _ in range(draw(st.integers(1, 3))):
        lead = draw(st.sampled_from(names or texts))
        shown = draw(st.lists(st.sampled_from([label for label in texts if label != lead]), min_size=1, unique=True))
        others = {label: draw(st.lists(st.sampled_from(ours), unique=True)) for label in [lead, *shown]}
        said = {label: draw(st.sampled_from(["the name", "the description", "both"])) for label in shown}
        rows = [(lead, [*others[lead], *(label for label in shown if said[label] != "the description" or others[lead] in ([], [lead]))])]
        rows += [(label, [*others[label], *([lead] if said[label] != "the name" or others[label] in ([], [label]) else [])]) for label in shown]
        rows = [(name, [label for label in dict.fromkeys(aliases) if label != name]) for name, aliases in rows] + draw(st.lists(st.sampled_from([("TOBY", []), ("MILES", ["MILES VANE"])]), unique_by=lambda row: row[0]))
        replies.append(draw(st.permutations(rows)))
    return (ours[0], ours[1:]), replies


people_strategy = st.lists(st.integers(0, 3), min_size=len(NAMES + OTHERS), max_size=len(NAMES + OTHERS)).map(lambda numbers: [
    [label for label, number in zip(NAMES + OTHERS, numbers, strict=True) if number == person] for person in range(4)])


class CastPropertyTests(unittest.TestCase):
    """Random replies. Each example is a case that failed in an earlier version."""

    @given(first=st.sampled_from([TALL, "MABEL"]), description=st.sampled_from([GUARD, "THE OLD MAN", "THE FAT MAN"]),
           echo=st.booleans(), owner=st.booleans(), order=st.permutations([0, 1, 2]))
    @example(first=TALL, description="THE OLD MAN", echo=True, owner=False, order=[0, 1, 2])
    def test_a_description_repeating_a_known_alias_keeps_the_window(self, first, description, echo, owner, order):
        """#4364: two rows about Clara are one claim. Toby still gets his own voice."""
        prior = [(first, ["MABEL", "CLARA HART"] if first == TALL else ["CLARA HART"])]
        reply = [(COOK, ["TOBY"]), ("CLARA HART", [description if echo else "MABEL"]),
                 (description, ["MABEL", "CLARA HART"] if owner else ["CLARA HART"])]
        cast, dropped, model, report = build_parts([prior, [reply[i] for i in order]], ENGLISH)
        self.assertEqual([("completed", 1)] * 2, [(part["status"], part["attempts"]) for part in report])
        self.assertEqual({frozenset({first, "MABEL", "CLARA HART", description}), frozenset({"TOBY"})}, get_groups(cast))
        self.assertEqual(([], []), (model.questions, dropped))

    @given(replies=write_restating_replies(), text=st.sampled_from([ENGLISH, ONE_HART]))
    @example(replies=(("CLARA HART", ["HART", GUARD]), [[("HART", [GUARD]), (GUARD, ["HART"])]]), text=ENGLISH)
    def test_restated_descriptions_never_leave_their_person(self, replies, text):
        """#4422: later parts that only repeat what is known change nothing, in any order and however often. Toby and Miles stay apart."""
        first, later = replies
        cast, dropped, model, report = build_parts([[first], *later], text)
        others = {frozenset({name, *aliases}) for reply in later for name, aliases in reply if name in ("TOBY", "MILES")}
        self.assertEqual({frozenset({first[0], *first[1]}), *others}, get_groups(cast))
        self.assertEqual({("completed", 1)}, {(part["status"], part["attempts"]) for part in report})
        self.assertEqual(([], []), (model.questions, dropped))

    @given(windows=windows_strategy, people=st.just([]) | people_strategy, clear=st.booleans())
    @example(windows=[[("MILES", [GUARD])], [(GUARD, ["TOBY"]), (TALL, ["TOBY"])]], people=[["TOBY"], ["MILES"]], clear=True)
    @example(windows=[[(GUARD, ["TOBY"]), (GUARD, ["MILES", "TOBIAS"]), ("TOBY", ["TOBIAS"])], []], people=[["TOBY"], ["MILES"]], clear=True)
    @example(windows=[[("EDWARD", [])], [(GUARD, ["TOBY"])], [(GUARD, ["EDWARD"])], [(GUARD, ["MILES"])], [("MILES", ["EDWARD"])]],
             people=[["EDWARD", "MILES"], ["TOBY"]], clear=True)
    @example(windows=[[("THE DOCTOR", ["THE CAPTAIN"])], [("TOBY", ["THE CAPTAIN"])], [("MILES", ["THE CAPTAIN"])]], people=[["TOBY"], ["MILES"]], clear=True)
    def test_a_build_in_parts_joins_nobody_and_loses_nobody(self, windows, people, clear):
        cast, dropped, model, report = build_parts(windows, ENGLISH, people, clear)     # Each label is in one row, or this fails.
        labels = [label for row in cast for label in (row["name"], *row["aliases"])]
        self.assertEqual(len(labels), len({*map(get_key, labels)}))
        for one, other in model.two_people:
            self.assertFalse(is_one_row(cast, one, other), (one, other, cast))
        self.assertLessEqual(len(model.questions), cast_list.MAX_NAME_QUESTIONS)
        self.assertEqual(len(model.questions), len({json.dumps(sides) for sides in model.questions}), model.questions)
        self.assertEqual([], [sides for sides in model.questions if not {*sides[0]}.isdisjoint(sides[1])])
        said = {label for rows, window in zip(windows, report, strict=True) if window["status"] == "completed" for name, aliases in rows for label in (name, *aliases)}
        self.assertEqual(set(), said - {*labels} - {alias for alias, _, _ in dropped})
        self.assert_each_row_keeps_a_name([row for rows, window in zip(windows, report, strict=True) if window["status"] == "completed" for row in rows], cast)

    def assert_each_row_keeps_a_name(self, rows, cast):
        """Each row for one person has a name in the cast, and a row for a group has all its names there. The exception is a name
        of somebody who has another name in the cast: KIT in KITTY HAMILTON [KIT] and THE COOK [KIT]."""
        labels = {label for row in cast for label in (row["name"], *row["aliases"])}
        rows = [({label for label in (name, *aliases) if paul_cast_names._get_label_kind(label, ENGLISH) == "name"}, name.startswith("THE GUARDS")) for name, aliases in rows]
        has_owner = {label for names, is_group in rows if not is_group for label in names
                     if any(other != label and other not in label.split() for other in names & labels)}
        for names, is_group in rows:
            missing = {label for label in names - labels - has_owner if not any(label in other.split() for other in names - {label})}
            if is_group:        # Two names in a row for one person are one person, also in a group.
                missing = {label for label in missing if not any(label in other and not is_it for other, is_it in rows)}
            self.assertFalse(missing and (is_group or names.isdisjoint(labels)), (names, cast))

    @given(replies=write_true_replies(), clear=st.booleans(), limit=st.sampled_from([0, 20]))
    @example(replies=("English", [[["TOBY", "MR. HART"]], [["TOBY", "TOBY HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[["THE OLD MAN", "MABEL", "HART"]], [["MABEL"], ["THE OLD MAN", "TOBY HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[["THE OLD MAN", "MABEL", "HART"]], [[GUARD, "MABEL"], ["THE OLD MAN", "TOBY HART", "HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[["TOBY", "HART", GUARD]], [[GUARD, "CLARA HART", "MABEL", "HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[["CLARA HART", "HART", GUARD]], [[GUARD, "TOBY", "HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[["TOBY", "HART", GUARD]], [[GUARD, "CLARA HART"]], [[GUARD, "CLARA HART", "MABEL", "HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[["THE COOK", GUARD]], [["THE LANDLADY", GUARD]]]), clear=False, limit=20)
    @example(replies=("English", [[["CLARA HART", "HART"]], [["HART", "TOBY HART"]]]), clear=True, limit=20)
    @example(replies=("English", [[["TOBY", "TOBY HART", "HART"]], [["THE DOCTOR", "HART", "TOBY HART"]], [["HART", "MABEL", "CLARA HART"]]]), clear=True, limit=20)
    @example(replies=("English", [[["HART", "CLARA HART"], ["HART", "TOBY HART", "TOBY"]]]), clear=False, limit=20)
    @example(replies=("English", [[["HART", "CLARA HART", GUARD]], [[GUARD, "TOBY", "HART"], [GUARD]], [[GUARD, "TOBY", "HART"], [GUARD]]]), clear=False, limit=20)
    @example(replies=("English", [[["HART", "CLARA HART", "MABEL", GUARD]], [[GUARD, "TOBY", "HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[["HART", "TOBY HART", "TOBY", GUARD]], [["HART", "CLARA HART"], ["TOBY HART"]], [[GUARD, "CLARA HART", "HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[[GUARD, "THE COOK"]], [[CROWD, "CLARA HART", "MABEL", GUARD]]]), clear=False, limit=20)
    @example(replies=("English", [[["HART", "CLARA HART", GUARD]], [[GUARD, "HART", "TOBY HART", "TOBY"]]]), clear=False, limit=20)
    @example(replies=("English", [[[CROWD, "CLARA HART", "HART"]], [["HART", "TOBY HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[[CROWD, "CLARA HART", "HART"]], [[CROWD, "TOBY HART", "HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[["CLARA HART"]], [[CROWD, "CLARA HART", "HART"]], [["HART", "TOBY HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[["CLARA HART"], ["TOBY HART", GUARD], [CROWD, "TOBY HART"]], [[CROWD, "CLARA HART", "MABEL", GUARD]], [[CROWD, "MABEL", "HART"]]]), clear=False, limit=0)
    @example(replies=("English", [[[COOK, "CLARA HART", "HART"]], [["HART", "TOBY HART"]]]), clear=False, limit=20)
    @example(replies=("English", [[["TOBY HART"]], [[COOK, "HART", "CLARA HART"], [COOK, "TOBY HART", "HART"]]]), clear=False, limit=20)
    def test_true_replies_never_join_two_people(self, replies, clear, limit):
        """People with names, relatives, people without names, titles and groups. No answer is needed to keep two of them apart."""
        book, replies = replies
        text, family, people, _ = BOOKS[book]
        with patch.object(paul_cast_parts, "MAX_NAME_QUESTIONS", limit):
            cast, dropped, _, report = build_parts([[(name, aliases) for name, *aliases in reply] for reply in replies], text, people, clear)
        groups, rows = get_groups(cast), [row for reply, window in zip(replies, report, strict=True) if window["status"] == "completed" for row in reply]
        labels = set().union(*groups)
        self.assertEqual(set(), {label for row in rows for label in row} - labels - {alias for alias, _, _ in dropped} - {COOK})
        for group in groups:
            self.assertLessEqual(sum(not group.isdisjoint(person) for person in people), 1, cast)
        for person in people[:3]:       # A person with a name never vanishes.
            its_rows = [row for row in rows if not {*person}.isdisjoint(row)]
            own = {label for row in its_rows for label in row} & {*person, family}
            self.assertFalse(own and own.isdisjoint(labels), (person, cast))
            if not its_rows or not {*NOBODY}.isdisjoint(row[0] for row in its_rows):
                continue
            one_row = {row[0] for row in its_rows} in ({label} for label in person)
            # With an answer to each question, a person whose full name is in each row has one row with all names. Not if HART leads
            # a row, or if a reply has two rows for one description.
            if clear and limit == 20 and all(person[0] in row and row[0] not in person[1:] for row in its_rows) and family not in (
                    row[0] for row in rows) and all(len({row[0] for row in reply}) == len(reply) for reply in replies):
                self.assertLessEqual(own - {family}, labels, (person, cast))
                one_row = True
            if one_row:
                self.assertEqual(1, sum(not group.isdisjoint(person) for group in groups), (person, cast))

    @given(replies=write_true_replies())
    @example(replies=("English", [[[CROWD, "CLARA HART", "HART"]], [[CROWD, "TOBY HART", "HART"]]]))
    @example(replies=("English", [[[CROWD, "THE LANDLADY", GUARD]], [[CROWD, "CLARA HART", "MABEL", GUARD]]]))
    @example(replies=("English", [[[CROWD, "MILES VANE", "THE DOCTOR"]], [[CROWD, "CLARA HART", "THE DOCTOR"]]]))
    @example(replies=("English", [[["CLARA HART", "HART"]], [[CROWD, "CLARA HART", "MABEL", GUARD], [CROWD, "TOBY HART", "TOBY", GUARD, "HART"]]]))
    @example(replies=("English", [[["ONE OF THE CROWD", "CLARA HART", "HART"]], [["HART", "TOBY HART"]]]))
    @example(replies=("English", [[[COOK, "CLARA HART", "HART"]], [[COOK, "TOBY HART", "TOBY"]]]))
    @example(replies=("English", [[[COOK, "TOBY HART", "MR. HART", "HART"]], [["MILES VANE"]], [[COOK, "TOBY HART", "TOBY", "MR. HART"]]]))
    def test_one_true_reply_never_joins_two_people(self, replies):
        """The same rows in one reply for the whole book. A name that leads two rows is left out: such rows are one row there."""
        book, replies = replies
        text, family, people, _ = BOOKS[book]
        rows = {}
        for number, row in enumerate(row for reply in replies for row in reply):
            rows.setdefault((row[0], number if row[0] in NOBODY else 0), row)
        rows = list(rows.values())
        cast, dropped = build_whole([(name, aliases) for name, *aliases in rows], text)
        groups = get_groups(cast)
        for group in groups:
            self.assertLessEqual(sum(not group.isdisjoint(person) for person in people), 1, cast)
        for person in people[:3]:
            its_rows, labels = [row for row in rows if not {*person}.isdisjoint(row)], set().union(*groups)
            own = {label for row in its_rows for label in row if label in person}
            self.assertLessEqual(own - labels, {alias for alias, _, _ in dropped})
            if all(family not in group or any(not group.isdisjoint(other) for other in people) for group in groups):    # Else HART can be this person.
                self.assertFalse(own and own.isdisjoint(labels), (person, cast))

    @given(replies=st.lists(st.lists(st.tuples(st.sampled_from([COOK, "PORTER QUILL"]), st.lists(st.sampled_from(
        ["CLARA HART", "CLARA", "TOBY HART", "TOBY", "MILES VANE", "MILES", "MABEL", "HART"]), min_size=1, max_size=4, unique=True)), max_size=2), min_size=1, max_size=3))
    @example(replies=[[(COOK, ["CLARA HART", "MILES VANE"])]])
    @example(replies=[[(COOK, ["CLARA HART"])], [(COOK, ["CLARA HART", "MILES VANE"])]])
    @example(replies=[[(COOK, ["TOBY", "MABEL", "MILES"])]])
    @example(replies=[[(COOK, ["MABEL", "TOBY HART"]), (COOK, ["CLARA HART", "CLARA", "MABEL"])]])
    def test_a_refused_label_never_joins_two_people(self, replies):
        """The model can put any names behind a label that the book doesn't have, such as OTHER or SISTERS (#3974)."""
        people = [{"CLARA HART", "CLARA"}, {"TOBY HART", "TOBY"}, {"MILES VANE", "MILES"}, {"MABEL"}]
        text = ENGLISH + write_text("Clara")
        for cast in (build_whole([row for reply in replies for row in reply], text)[0], build_parts(replies, text)[0]):
            for group in get_groups(cast):
                self.assertLessEqual(sum(not group.isdisjoint(person) for person in people), 1, cast)
            leads = {}      # Two refused labels with one name are a doubt of their own.
            for name, labels in (row for reply in replies for row in reply):
                for label in labels:
                    leads.setdefault(label, set()).add(name)
            self.assertLessEqual({label for label, names in leads.items() if len(names) == 1 and label not in ("HART", "CLARA", "TOBY", "MILES")},
                                 set().union(*get_groups(cast), set()))

    @given(replies=st.lists(st.lists(st.tuples(st.sampled_from([COOK, COOK, "HART", "TOBY", "MR. HART", "CLARA HART", GUARD]), st.lists(st.sampled_from(
        ["TOBY HART", "TOBY", "MR. HART", "CLARA HART", "MABEL", "HART", GUARD]), max_size=3, unique=True)).map(
        lambda row: (row[0], [alias for alias in row[1] if alias != row[0]])), min_size=1, max_size=2), min_size=1, max_size=3))
    @example(replies=[[("MR. HART", ["TOBY HART"])], [(COOK, ["TOBY", "TOBY HART"])]])
    def test_a_refused_label_does_the_same_if_another_part_has_the_name(self, replies):
        """COOK is refused by the part of its reply. So it doesn't matter if a later part has "old Cook" (#3974)."""
        small, name = (build_parts([*replies, [("MILES", [])]], [ENGLISH] * len(replies) + [last])[0] for last in (ENGLISH, ENGLISH.replace("the cook", "old Cook")))
        self.assertEqual(small, name)

    @given(windows=st.lists(st.tuples(st.sampled_from([[], ["ANNE KELLER"], ["ANNE OF THE HILL"]]), st.sampled_from([[], ["ANNE HART"]]), st.booleans(), st.booleans()).map(
        lambda reply: [("ANNE", [name]) if leads else (name, ["ANNE"]) for names, leads in zip(reply[:2], reply[2:], strict=True) for name in names]).filter(bool),
        min_size=2, max_size=5), is_one=st.booleans())
    @example(windows=[[("ANNE", ["ANNE KELLER"])], [("ANNE", ["ANNE OF THE HILL"])]], is_one=True)
    @example(windows=[[("ANNE KELLER", ["ANNE"])], [("ANNE OF THE HILL", ["ANNE"])]], is_one=True)
    @example(windows=[[("ANNE KELLER", ["ANNE"])], [("ANNE", ["ANNE OF THE HILL"])]], is_one=False)
    def test_the_answers_decide_which_full_names_are_one_person(self, windows, is_one):
        """The replies look the same for one ANNE with two full names and for two relatives. Questions tell them apart. ANNE HART is somebody else."""
        full = {label for rows in windows for name, aliases in rows for label in (name, *aliases)} - {"ANNE"}
        one = full - {"ANNE HART"} if is_one else set()
        people = {frozenset(one), *(frozenset({label}) for label in full - one)} - {frozenset()}
        cast, _, model, report = build_parts(windows, write_text("Anne, Anne Keller, Anne of the Hill, Anne Hart"), [one])
        found = {group & full for group in get_groups(cast)} - {frozenset()}
        for names in found:
            self.assertTrue(any(names <= person for person in people), cast)
        if all(window["status"] == "completed" for window in report):       # A reply that calls two people ANNE can be refused.
            self.assertEqual([], [person for person in people if person.isdisjoint(set().union(*found))])
        self.assertLessEqual(len(model.questions), 3)
        if "ANNE HART" not in full:
            self.assertEqual(people, found)
            if is_one:      # Nobody else is ANNE, so the name comes back.
                self.assertEqual({frozenset({"ANNE", *full})}, get_groups(cast))
            self.assertEqual(len(full) - 1, len(model.questions))

    @given(windows=windows_strategy, seed=st.integers(0, 999))
    @example(windows=[[("TOBY", [TALL])], [("THE OLD MAN", [GUARD])], [(GUARD, [TALL])]], seed=1)
    @example(windows=[[("THE DOCTOR", ["THE CAPTAIN"])], [("TOBY", ["THE DOCTOR"])], [("MILES", ["THE CAPTAIN"])]], seed=1)
    @example(windows=[[("TOBY", []), (GUARD, ["TOBY"]), (GUARD, ["MILES"])]], seed=0)
    @example(windows=[[("MILES", [GUARD]), (GUARD, [])], [("TOBY", ["MILES", GUARD])],
                      [(GUARD, []), ("MILES", [GUARD])]], seed=1)
    def test_the_order_of_the_rows_changes_nobody(self, windows, seed):
        cast, labels, rows = [], {}, []
        for number, window in enumerate(windows):
            reply = [{"name": name, "aliases": aliases} for name, aliases in window]
            for label in (label for name, aliases in window for label in (name, *aliases)):
                labels.setdefault(get_key(label), label)
            named, described, _ = paul_cast_identity._get_reply_rows(reply, cast, cast, {}, ENGLISH)
            rows += [(number, row) for row in described]
            cast, _, _ = cast_list.merge_cast_window(cast, named)
        people, doubts, names = paul_cast_identity._get_people(cast, rows, [], labels, ENGLISH)
        random.Random(seed).shuffle(rows)
        # Keep the shuffle within each reply. Later replies can update an earlier pairing.
        rows.sort(key=lambda pair: pair[0])
        again, doubts_again, names_again = paul_cast_identity._get_people(cast, rows, [], dict(random.Random(seed).sample([*labels.items()], len(labels))), ENGLISH)
        self.assertEqual(get_groups(people), get_groups(again))
        self.assertEqual(names, names_again)
        self.assertEqual(*({(label, frozenset(map(frozenset, sides))) for label, *sides in found} for found in (doubts, doubts_again)))

    def test_later_paired_reply_overrides_earlier_pairing_over_middle_joint_row(self):
        """#4642: the last reply in paired (paul_cast_identity) wins over an earlier pairing."""
        def collect(windows):
            cast, labels, rows = [], {}, []
            for number, window in enumerate(windows):
                reply = [{"name": name, "aliases": aliases} for name, aliases in window]
                for label in (label for name, aliases in window for label in (name, *aliases)):
                    labels.setdefault(get_key(label), label)
                named, described, _ = paul_cast_identity._get_reply_rows(reply, cast, cast, {}, ENGLISH)
                rows += [(number, row) for row in described]
                cast, _, _ = cast_list.merge_cast_window(cast, named)
            return paul_cast_identity._get_people(cast, rows, [], labels, ENGLISH)

        earlier_and_later = [
            [("MILES", [GUARD]), (GUARD, [])],
            [("TOBY", ["MILES", GUARD])],
            [(GUARD, []), ("MILES", [GUARD])],
        ]
        people, _, _ = collect(earlier_and_later)
        self.assertEqual({frozenset({"MILES"}), frozenset({"TOBY"}), frozenset({GUARD})}, get_groups(people))

        # Without reply 2, reply 0 does not postdate reply 1, so TOBY claims THE GUARD.
        earlier_only, _, _ = collect(earlier_and_later[:2])
        self.assertEqual({frozenset({"MILES"}), frozenset({"TOBY", GUARD})}, get_groups(earlier_only))

    @given(rows=rows_strategy)
    @example(rows=[(GUARD, ["TOBY"]), (TALL, ["TOBY"])])
    @example(rows=[(CROWD, ["TOBY", "TOBY HART"]), (CROWD, ["MILES", "EDWARD"])])
    @example(rows=[("THE OLD MAN", ["HART"]), (GUARD, ["HART"]), ("TOBY", ["HART"])])
    @example(rows=[("TOBY", ["MILES", "THE GUARDS"])])
    def test_a_whole_book_build_only_adds_lost_names(self, rows):
        reply = [{"name": name, "aliases": aliases} for name, aliases in rows]
        with patch.object(paul_cast_identity, "_get_lost_names", return_value=[]):
            before, dropped_before = build_whole(rows, ENGLISH)
        cast, dropped = build_whole(rows, ENGLISH)
        self.assertEqual((before, dropped_before), (cast[:len(before)], dropped))
        for row in cast[len(before):]:
            self.assertEqual([], row["aliases"])
            self.assertEqual("name", paul_cast_names._get_label_kind(row["name"], ENGLISH))
            self.assertTrue(any(row["name"] in item["aliases"] for item in reply))
            for item in reply:      # Nobody who claims the name has another name in the cast. TOBY HART says more than HART.
                if row["name"] in item["aliases"] and item["name"] != "THE GUARDS":
                    others = {item["name"], *item["aliases"]} & {label for group in get_groups(before) for label in group}
                    self.assertEqual([], [label for label in others if paul_cast_names._get_label_kind(label, ENGLISH) == "name" and label not in row["name"].split()])
        self.assert_each_row_keeps_a_name(rows, cast)

    @given(shared=st.sampled_from(OTHERS[:4]), names=st.lists(st.sampled_from(NAMES[:4]), min_size=2, max_size=2, unique=True),
           flips=st.tuples(st.booleans(), st.booleans()), whole=st.booleans())
    def test_a_shared_label_without_an_answer_joins_nobody(self, shared, names, flips, whole):
        rows = [(name, [shared]) if flip else (shared, [name]) for name, flip in zip(names, flips, strict=True)]
        cast = build_whole(rows, ENGLISH)[0] if whole else build_parts([[row] for row in rows], ENGLISH, clear=False)[0]
        self.assertFalse(is_one_row(cast, *names), cast)
        self.assertLessEqual({*names}, set().union(*get_groups(cast)))

    @given(windows=st.permutations([*NAMES[:3], *OTHERS[:3], "THE DOCTOR", "THE CAPTAIN"]).flatmap(lambda labels: st.tuples(
        write_first_rows(*labels[:3]), st.lists(write_rows(labels[:4]), min_size=1, max_size=3)).map(lambda parts: [*parts[0], *parts[1]])))
    @example(windows=[[(GUARD, [TALL])], [(GUARD, ["THE OLD MAN"])], [(GUARD, [TALL, "THE OLD MAN"])], [("THE OLD MAN", [GUARD, "THE DOCTOR"]), ("THE DOCTOR", [TALL])]])
    @example(windows=[[(GUARD, ["TOBY"])], [("EDWARD", ["TOBY"])], [(GUARD, ["TOBY", "MILES"])], [("EDWARD", ["MILES", "TOBY", GUARD])]])
    def test_no_later_reply_undoes_the_answer_two_people(self, windows):
        cast, _, model, _ = build_parts(windows, ENGLISH)       # This model says "two people" each time.
        for one, other in model.two_people:
            self.assertFalse(is_one_row(cast, one, other), (one, other, cast))

    def test_refused_unattested_lead_keeps_repeated_single_owner_alias(self):
        """#4251: MABEL survives behind refused COOK without joining TOBY HART or CLARA HART."""
        text = ENGLISH + write_text("Clara")
        rows = [(COOK, ["MABEL", "TOBY HART"]), (COOK, ["CLARA HART", "CLARA", "MABEL"])]
        for cast, dropped in (build_whole(rows, text), build_parts([rows], text)[:2]):
            self.assertEqual({frozenset({"TOBY HART"}), frozenset({"CLARA HART", "CLARA"}), frozenset({"MABEL"})}, get_groups(cast))
            self.assertEqual([], [drop for drop in dropped if drop[0] == "MABEL"])
        for label, extra in (
                ("MABEL", " If you ask Mabel I agree."),
                ("MABEL", " Then I Mabel agreed."),
                ("MABEL", " Now I saw Mabel The end came."),
                ("MABEL", write_text("Miss Mabel")),
                ("HOPE", write_text("Hope") + " I hope Mabel comes."),
                ("WILL", write_text("Will") + " How will Toby know?")):
            with self.subTest(label=label, extra=extra):
                edge_rows = [(COOK, [label, "TOBY HART"]), (COOK, ["CLARA HART", "CLARA", label])]
                cast, _ = build_whole(edge_rows, text + extra)
                self.assertIn(frozenset({label}), get_groups(cast))
        for sep in ("\u00a0", "-", "\u2010", "\u2011"):
            with self.subTest(after_sep=sep):
                edge_rows = [(COOK, ["MABEL", "TOBY HART"]), (COOK, ["CLARA HART", "CLARA", "MABEL"])]
                cast, _ = build_whole(edge_rows, text + f" Now Mabel{sep}Krause spoke.")
                self.assertNotIn(frozenset({"MABEL"}), get_groups(cast))
            with self.subTest(before_sep=sep):
                hart_text = write_text(f"Toby{sep}Hart, Hart, Toby, Mabel, the cook")
                cast_hart, _ = build_whole([(COOK, ["TOBY", "HART"]), (COOK, ["MABEL", "HART"])], hart_text)
                self.assertEqual({frozenset({"TOBY"}), frozenset({"MABEL"})}, get_groups(cast_hart))
        mr_mrs_text = write_text("Mr. Hart, Mrs. Hart, Hart, Toby, Mabel, the cook")
        cast_harts, _ = build_whole([(COOK, ["TOBY", "HART"]), (COOK, ["MABEL", "HART"])], mr_mrs_text)
        self.assertEqual({frozenset({"TOBY"}), frozenset({"MABEL"})}, get_groups(cast_harts))

    def test_german_noun_capital_book_keeps_single_owner_alias(self):
        """#4251: in a German (>300-word noun-capital) book, a noun after a name is not a surname."""
        stems = ("".join(parts) for parts in itertools.product(string.ascii_lowercase, repeat=3))
        nouns = [f"Wort{next(stems)}" for _ in range(160)]
        verbs = [f"sagte{next(stems)}" for _ in range(240)]
        german = " ".join(f"der {noun} {verb} die Angst und das Haus." for noun, verb in zip(nouns, verbs[:160], strict=True))
        german += " " + " ".join(f"und {verb} es." for verb in verbs)
        german += " " + "".join(f"Nun sprach {name}. " * 3 for name in ("Mabel", "Toby Hart", "Clara Hart", "Clara"))
        self.assertTrue(paul_cast_names._is_noun_capital_book(german))
        rows = [("FREMDER", ["MABEL", "TOBY HART"]), ("FREMDER", ["CLARA HART", "CLARA", "MABEL"])]
        noun_text = german + "Weil Mabel Angst hatte, rief sie laut."
        for cast, _ in (build_whole(rows, noun_text), build_parts([rows], noun_text)[:2]):
            self.assertIn(frozenset({"MABEL"}), get_groups(cast))
        surname_text = german + "Dort stand Mabel Krause. Dann kam Mabel Krause."
        for cast, _ in (build_whole(rows, surname_text), build_parts([rows], surname_text)[:2]):
            self.assertNotIn(frozenset({"MABEL"}), get_groups(cast))

    def test_lost_names_does_not_promote_alias_claimed_by_named_lead(self):
        """#4252: TOBY keeps claimed alias MILES out of standalone lost-name promotion."""
        text = "Toby spoke. Miles Vane spoke. The guards stood."
        rows = [("TOBY", ["MILES", "THE GUARDS"])]
        with patch.object(paul_cast_identity, "_get_lost_names", return_value=[]):
            before, _ = build_whole(rows, text)
        cast, _ = build_whole(rows, text)
        self.assertEqual(before, cast)
        self.assertEqual([{"name": "TOBY", "aliases": []}], cast)

    def test_merge_keeps_pair_answered_two_people_apart(self):
        """#4315: a later reply never merges TOBY and MILES after they were answered two people."""
        first = [[(GUARD, ["TOBY"])], [("EDWARD", ["TOBY"])], [(GUARD, ["TOBY", "MILES"])]]
        for later in (
                [("EDWARD", ["MILES", "TOBY", GUARD])],
                [("EDWARD", ["TOBY", "MILES", GUARD])],
                [("EDWARD", ["MILES", GUARD]), ("EDWARD", ["TOBY", GUARD])]):
            with self.subTest(later=later):
                cast, _, model, _ = build_parts([*first, later], ENGLISH)
                self.assertIn(("TOBY", "MILES"), model.two_people)
                for one, other in model.two_people:
                    self.assertFalse(is_one_row(cast, one, other), (one, other, cast))
        for windows in (
                [[("EDWARD", ["NED", "LIONEL"])], [(GUARD, ["TOBY"])], [(GUARD, ["MILES"])],
                 [("NED", ["TOBY", GUARD]), ("LIONEL", ["MILES", GUARD])]],
                [[("EDWARD", ["NED"])], [(GUARD, ["TOBY"])], [(GUARD, ["MILES"])],
                 [("EDWARD", ["NED", "TOBY", GUARD]), ("NED", ["MILES", GUARD])]]):
            with self.subTest(windows=windows):
                cast, _, model, _ = build_parts(windows, ENGLISH)
                self.assertIn(("TOBY", "MILES"), model.two_people)
                for one, other in model.two_people:
                    self.assertFalse(is_one_row(cast, one, other), (one, other, cast))
        # A "two people" answer against an unkept alias in named still blocks absorbing TOBY into EDWARD.
        labels = {get_key(label): label for label in (GUARD, "TOBY", "EDWARD", "NED")}
        cast_in = [{"name": "EDWARD", "aliases": []}, {"name": "TOBY", "aliases": []}]
        named_in = [{"name": "EDWARD", "aliases": ["NED", "TOBY"]}]
        rows_in = [(0, [get_key(GUARD), get_key("TOBY")]),
                   (1, [get_key("EDWARD"), get_key("NED"), get_key("TOBY"), get_key(GUARD)])]
        kept_with_answer = paul_cast_identity._get_cast_for_merge(
            cast_in, named_in, rows_in, [({get_key("NED")}, {get_key("TOBY")}, "two people")], labels, ENGLISH)
        self.assertEqual([{"name": "EDWARD", "aliases": []}, {"name": "TOBY", "aliases": []}], kept_with_answer)
        kept_without_answer = paul_cast_identity._get_cast_for_merge(cast_in, named_in, rows_in, [], labels, ENGLISH)
        self.assertEqual([{"name": "EDWARD", "aliases": []}], kept_without_answer)

    def test_description_row_asks_before_splitting_two_names(self):
        """#4316: THE GUARD grouping CLARA HART and MABEL asks before keeping them separate."""
        windows = [
            [("THE GUARDS", [])],
            [("CLARA HART", []), ("TOBY HART", []), ("THE GUARDS", [])],
            [("CLARA HART", []), (GUARD, [])],
            [(GUARD, ["CLARA HART", "MABEL"]), ("TOBY HART", []), ("THE GUARDS", [])],
        ]
        cast_one, _, model_one, _ = build_parts(windows, ENGLISH, people=[["CLARA HART", "MABEL"]], clear=True)
        self.assertEqual([[["CLARA HART"], ["MABEL"]]], model_one.questions)
        self.assertTrue(is_one_row(cast_one, "CLARA HART", "MABEL"), cast_one)
        self.assertFalse(is_one_row(cast_one, GUARD, "CLARA HART"), cast_one)
        cast_two, _, model_two, _ = build_parts(windows, ENGLISH, people=[["CLARA HART"], ["MABEL"]], clear=True)
        self.assertEqual([[["CLARA HART"], ["MABEL"]]], model_two.questions)
        self.assertFalse(is_one_row(cast_two, "CLARA HART", "MABEL"), cast_two)
        cast_unclear, _, model_unclear, _ = build_parts(windows, ENGLISH, people=[["CLARA HART", "MABEL"]], clear=False)
        self.assertEqual([[["CLARA HART"], ["MABEL"]]], model_unclear.questions)
        self.assertFalse(is_one_row(cast_unclear, "CLARA HART", "MABEL"), cast_unclear)
        group_windows = [
            [("THE GUARDS", []), (GUARD, [])],
            [("CLARA HART", [])],
            [(GUARD, ["CLARA HART", "THE GUARDS"])],
        ]
        cast_group, _, model_group, _ = build_parts(group_windows, ENGLISH, people=[["CLARA HART", "THE GUARDS"]], clear=True)
        self.assertEqual([], model_group.questions)
        self.assertFalse(is_one_row(cast_group, "CLARA HART", "THE GUARDS"), cast_group)
        owned_windows = [
            [("CLARA HART", [TALL])],
            [("CLARA HART", []), (GUARD, [])],
            [("MABEL", [])],
            [(TALL, ["CLARA HART"]), (GUARD, ["CLARA HART", "MABEL"])],
        ]
        _, _, model_owned, _ = build_parts(owned_windows, ENGLISH, people=[["CLARA HART"], ["MABEL"]], clear=True)
        self.assertEqual([], model_owned.questions)
        self_lead_windows = [
            [("CLARA HART", [GUARD])],
            [(GUARD, []), ("MABEL", [])],
            [(GUARD, ["CLARA HART", "MABEL"])],
        ]
        cast_self, _, model_self, _ = build_parts(self_lead_windows, ENGLISH, people=[["CLARA HART", "MABEL"]], clear=True)
        self.assertEqual([[["CLARA HART"], ["MABEL"]]], model_self.questions)
        self.assertTrue(is_one_row(cast_self, "CLARA HART", "MABEL"), cast_self)


if __name__ == "__main__":
    unittest.main()
