"""A plain dash turn beside `—He left. “Go!”—said Paul.` is speech, not narration (#4311)."""
import unittest

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

import generate_script as gs
import pass_quality as pq
import three_pass_generate as tp
from routers import script
from tests import hypothesis_profile  # noqa: F401
from tests.test_issue_3938_monotonic_role_match import _auto_params, _llm_params, _stub_client
from tests.test_nested_dash_dialogue import _rows

QUOTED = "—He left. “Go!”—said Paul."
QUOTED_ROWS = (("N", "—He left."), ("S", "Go!"), ("N", "—said Paul."))


def _get_params(mode):
    if mode == "auto":
        return _auto_params()
    if mode == "llm":
        return _llm_params()
    return gs.LLMGenParams(segmentation=mode, quoted_must_be_spoken=True, unquoted_must_be_narrator=True)


def _get_decision(source, mode):
    """-> (rows, label) that the quote marks give this chunk without a model call, or (None, None)."""
    params = _get_params(mode)
    return tp.quote_regions_decision(mode, source, tp.get_segment_analysis(source, params))[:2]


def _passes_gate(source, rows, mode):
    params = _get_params(mode)
    return pq.get_segment_chunk_quality(source, rows, tp.get_segment_analysis(source, params), params)["passed"]


def _resumes(source, rows, mode, label):
    params = _get_params(mode)
    records = [{"text": source}]
    spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
    checkpoint = dict(stage="segment", chunks_done=1, segmented=rows, resolutions=[label],
                      segment_chunk_counts=[len(rows)])
    try:
        script._get_verified_checkpoint_cut(checkpoint, records, spec)
    except HTTPException as error:
        if error.status_code != 409:
            raise
        return False
    return True


class PlainDashTurnTests(unittest.TestCase):
    def check_certified(self, source, *rows):
        truth = _rows(*rows)
        for mode in ("auto", "lexical"):
            with self.subTest(source=source, mode=mode):
                self.assertEqual((truth, "quote_presegmented"), _get_decision(source, mode))

    def check_reply_decides(self, source, *readings):
        for mode in ("auto", "lexical"):
            with self.subTest(source=source, mode=mode):
                self.assertEqual((None, None), _get_decision(source, mode))
                for rows in readings:
                    self.assertTrue(_passes_gate(source, _rows(*rows), mode), rows)

    def test_a_plain_turn_beside_a_tagged_quotation_is_speech(self):
        stay, go = ("S", "I stay."), ("S", "I go.")
        self.check_certified(f"—I stay.\n{QUOTED}", stay, *QUOTED_ROWS)
        self.check_certified(f"—I stay.\n\n{QUOTED}", stay, *QUOTED_ROWS)
        self.check_certified(f"—I stay.\n—I go.\n{QUOTED}", stay, go, *QUOTED_ROWS)
        self.check_certified(f"{QUOTED}\n—I stay.", *QUOTED_ROWS, stay)
        self.check_certified(f"—I stay.\n{QUOTED}\n—I go.", stay, *QUOTED_ROWS, go)
        self.check_certified(f"She closed the door.\n\n—I stay.\n\n{QUOTED}\n\nNobody spoke.",
                             ("N", "She closed the door."), stay, *QUOTED_ROWS[:2], ("N", "—said Paul.\n\nNobody spoke."))
        self.check_certified(f"—I stay.\nShe smiled.\n{QUOTED}",
                             stay, ("N", "She smiled.\n—He left."), *QUOTED_ROWS[1:])
        self.check_certified(f"—I stay. \nShe smiled.\n{QUOTED}",
                             stay, ("N", "She smiled.\n—He left."), *QUOTED_ROWS[1:])
        self.check_certified(f"—I stay.\r\n{QUOTED}", stay, *QUOTED_ROWS)
        for speech in ("Come here, Paul.", "Paul, wait!", "Yes, sir.", "..."):  # Not credits, with or without a comma.
            self.check_certified(f"—{speech}\n{QUOTED}", ("S", speech), *QUOTED_ROWS)
        self.check_certified(f"—I stay.\r\n\r\n{QUOTED}", stay, *QUOTED_ROWS)
        self.check_certified(f"—I stay.\n{QUOTED}\n—They ran. “Stop!”—cried Ann.",
                             stay, *QUOTED_ROWS[:2], ("N", "—said Paul.\n—They ran."), ("S", "Stop!"), ("N", "—cried Ann."))

    def test_the_dash_the_marks_and_the_language_do_not_change_the_reading(self):
        for plain, lead, speech, tag, marks in (
                ("— I stay.", "— He left.", "Go!", "— said Paul.", "“”"),
                ("–I stay.", "–He left.", "Go!", "–said Paul.", "“”"),
                ("—I stay!", "—He left.", "Go!", "said Paul.", "“”"),
                ("—I stay?", "—He left!", "Go,", "said Paul.", "“”"),
                ("—Go!", "—He left.", "I said ‘no’!", "—said Paul.", "“”"),
                ("—¿Me quedo?", "—Se fue.", "¡Vete!", "—dijo Pablo.", "«»"),
                ("— Je reste.", "— Il est parti.", "Va !", "dit Paul.", "«»"),
                ("— Я остаюсь.", "— Он ушёл.", "Иди!", "— сказал Иван.", "«»")):
            self.check_certified(f"{plain}\n{lead} {marks[0]}{speech}{marks[1]} {tag}",
                                 ("S", plain.lstrip("—– ")), ("N", lead), ("S", speech), ("N", tag))

    def test_a_whole_quotation_on_another_dash_line_changes_nothing(self):
        self.check_certified(f"—I stay.\n—“Run!”\n{QUOTED}",
                             ("S", "I stay."), ("N", "—"), ("S", "Run!"), *QUOTED_ROWS)

    def test_straight_marks_beside_a_dash_turn_go_to_the_model_in_auto_and_the_gate_keeps_the_speech(self):
        """Auto asks the model about straight marks beside any dash turn. The reply cannot narrate the plain one."""
        source = "—I stay.\n—He left. \"Go!\"—said Paul."
        truth = _rows(("S", "I stay."), *QUOTED_ROWS)
        self.assertEqual((truth, "quote_presegmented"), _get_decision(source, "lexical"))
        self.assertEqual((None, None), _get_decision(source, "auto"))
        self.assertTrue(_passes_gate(source, truth, "auto"))
        self.assertFalse(_passes_gate(source, _rows(("N", "—I stay.\n—He left."), *QUOTED_ROWS[1:]), "auto"))

    def test_step_one_and_resume_keep_the_speech_and_refuse_the_narration(self):
        source = f"—I stay.\n{QUOTED}"
        truth = _rows(("S", "I stay."), *QUOTED_ROWS)
        narrated = _rows(("N", "—I stay.\n—He left."), *QUOTED_ROWS[1:])
        for mode, label in (("auto", "quote_presegmented"), ("lexical", "quote_presegmented"), ("llm", "clean")):
            with self.subTest(mode=mode):
                labels = []
                self.assertEqual(truth, tp.segment_chunk_adaptively(
                    _stub_client([truth] if mode == "llm" else []), "stub", source, _get_params(mode),
                    resolution_sink=labels))
                self.assertEqual([label], labels)
                self.assertTrue(_passes_gate(source, truth, mode))
                self.assertFalse(_passes_gate(source, narrated, mode))
                self.assertTrue(_resumes(source, truth, mode, label))
                self.assertFalse(_resumes(source, narrated, mode, label))

    @given(st.lists(st.sampled_from(("I stay.", "Never!", "Who is there?", "We waited all night, and then…",
                                     "¿Quién es?", "Останься со мной.", "It is Paul’s hat.")), min_size=1, max_size=4),
           st.integers(0, 4), st.sampled_from(("—", "–", "— ", "—\xa0")), st.sampled_from(("“”", "«»")),
           st.sampled_from(("—said Paul.", " said Paul.", " — said Paul.")), st.sampled_from(("\n", "\n\n")),
           st.sampled_from(("auto", "lexical")))
    @example(["I stay."], 1, "—", "“”", "—said Paul.", "\n", "auto")
    @example(["I stay."], 1, "—", "“”", "—said Paul.", "\n", "lexical")
    def test_every_plain_turn_is_speech_wherever_the_quotation_stands(
            self, turns, place, dash, marks, tag, gap, mode):
        place = min(place, len(turns))
        lines = [f"{dash}{turn}" for turn in turns]
        quoted = [("N", f"{dash}He left."), ("S", "Go!"), ("N", tag.strip())]
        source = gap.join([*lines[:place], f"{dash}He left. {marks[0]}Go!{marks[1]}{tag}", *lines[place:]])
        truth = _rows(*(("S", turn) for turn in turns[:place]), *quoted, *(("S", turn) for turn in turns[place:]))
        self.assertEqual((truth, "quote_presegmented"), _get_decision(source, mode))


class DashLineThatCanBeNarrationTests(unittest.TestCase):
    check_certified = PlainDashTurnTests.check_certified
    check_reply_decides = PlainDashTurnTests.check_reply_decides

    def test_the_reply_decides_a_credit_a_heading_or_a_list_item(self):
        for line in ("—Alexander Pope", "—Alexander Pope.", "–Alexander Pope.", "–she ran.",
                     "—Alexander Pope, 1815.", "—William Shakespeare, Act III, Scene i.", "—Translated by John Smith.",
                     "—Alexander Pope (1815).", "—The gate, part two.",
                     "—Pope’s Essay on Criticism", "—The Gate—", "—1815.",
                     "—a lamp", "—and you?", "—I stay", "—No."):
            source = f"{line}\n{QUOTED}"
            self.check_reply_decides(source, (("N", line), *QUOTED_ROWS), (("S", line.lstrip("—–")), *QUOTED_ROWS))
            # Base certified this narration, so a save that has it can go on.
            saved = _rows(("N", f"{line}\n—He left."), *QUOTED_ROWS[1:])
            for mode in ("auto", "lexical"):
                for label in ("quote_presegmented", "clean"):
                    with self.subTest(source=source, mode=mode, label=label):
                        self.assertTrue(_resumes(source, saved, mode, label))

    def test_the_reply_decides_a_line_below_words_without_a_stop(self):
        for above, line in (("CHAPTER ONE", "I stay."), ("Then came the Count", "Fosco himself.")):
            self.check_reply_decides(
                f"{above}\n—{line}\n{QUOTED}",
                (("N", above), ("S", line), *QUOTED_ROWS), (("N", f"{above}\n—{line}\n—He left."), *QUOTED_ROWS[1:]))

    def test_the_reply_decides_a_plain_turn_that_wraps(self):
        for source, whole in ((f"—I stay\nwith you.\n{QUOTED}", "I stay\nwith you."),
                              (f"—I stay\nwith you\nand Ann.\n{QUOTED}", "I stay\nwith you\nand Ann."),
                              (f"—I stay. I will wait.\nGoodbye.\n\n{QUOTED}", "I stay. I will wait.\nGoodbye."),
                              (f"{QUOTED}\n—I stay\nwith you.", "I stay\nwith you.")):
            turn = ("S", whole)
            inverted = (("S", "He left."), ("N", "Go!"), ("S", "said Paul."))
            first = source.startswith("—I")
            self.check_reply_decides(source, (turn, *QUOTED_ROWS) if first else (*QUOTED_ROWS, turn))
            for mode in ("auto", "lexical"):
                with self.subTest(source=source, mode=mode):
                    self.assertFalse(_passes_gate(
                        source, _rows(*((turn, *inverted) if first else (*inverted, turn))), mode))

    def test_a_line_that_goes_on_with_the_narration_stays_narration(self):
        for story in ("She took her hat\n—her mother’s hat.", "She took her hat\n—her mother’s hat—and went.",
                      "She took her hat,\n—her mother’s hat—\nand went."):
            self.check_certified(f"{story}\n{QUOTED}", ("N", f"{story}\n—He left."), *QUOTED_ROWS[1:])

    def test_dashes_inside_prose_stay_narration(self):
        for prose in ("The house—old and dark—was empty.", "He waited — a long time — and left.", "She stopped—"):
            self.check_certified(f"{prose}\n{QUOTED}", ("N", f"{prose}\n—He left."), *QUOTED_ROWS[1:])

    def test_a_quotation_off_the_dash_lines_still_decides_the_dashes(self):
        self.check_certified(f"“Wait.”\n—I stay.\n{QUOTED}",
                             ("S", "Wait."), ("N", "—I stay.\n—He left."), *QUOTED_ROWS[1:])
        self.check_certified(f"—I stay.\n{QUOTED}\n“Run!”",
                             ("N", "—I stay.\n—He left."), *QUOTED_ROWS[1:], ("S", "Run!"))
        # In single marks too.
        source = f"‘Wait here,’ said Ann.\n—I stay.\n{QUOTED}"
        rows = _rows(("S", "Wait here,"), ("N", "said Ann.\n—I stay.\n—He left."), *QUOTED_ROWS[1:])
        self.assertEqual((rows, "quote_presegmented"), _get_decision(source, "lexical"))
        self.assertTrue(_passes_gate(source, rows, "auto"))

    def test_a_nested_quotation_beside_the_turn_leaves_both_to_the_reply(self):
        source = f"—I stay.\n—I saw “Emma” there.\n{QUOTED}"
        # Base left both lines to the reply, so a save with either role can go on.
        self.check_reply_decides(source, *(((role, line), ("S", "I saw “Emma” there."), *QUOTED_ROWS)
                                           for role, line in (("S", "I stay."), ("N", "—I stay."))))

    def test_single_marks_alone_leave_the_chunk_to_the_model(self):
        for source, speech, tag in (
                ("—I stay.\n—He left. ‘Go!’—said Paul.", "Go!", "—said Paul."),
                ("—I stay.\n—He left. ‘Go!’ said Paul.", "Go!", "said Paul."),
                ("—I stay.\n—He left. ‘Go,’ Paul.", "Go,", "Paul.")):
            spoken = (("S", "I stay."), ("N", "—He left."), ("S", speech), ("N", tag))
            narrated = (("N", "—I stay.\n—He left."), ("S", speech), ("N", tag))
            self.check_reply_decides(source, spoken, narrated)
            labels = []
            spoken_rows = _rows(*spoken)
            self.assertEqual(spoken_rows, tp.segment_chunk_adaptively(
                _stub_client([spoken_rows]), "stub", source, _get_params("auto"), resolution_sink=labels))
            self.assertEqual(["clean"], labels)
            for rows in (spoken_rows, _rows(*narrated)):
                self.assertTrue(_resumes(source, rows, "auto", "clean"))
        # Each plain line is free, above and below. The tagged line is not.
        tagged = (("N", "—He left."), ("S", "Go!"))
        self.check_reply_decides(
            "—I stay.\n—Never!\n—He left. ‘Go!’ said Paul.\n—I go.",
            (("S", "I stay."), ("S", "Never!"), *tagged, ("N", "said Paul."), ("S", "I go.")),
            (("S", "I stay."), ("N", "—Never!\n—He left."), ("S", "Go!"), ("N", "said Paul."), ("S", "I go.")),
            (("N", "—I stay.\n—Never!\n—He left."), ("S", "Go!"), ("N", "said Paul.\n—I go.")))
        self.assertFalse(_passes_gate(
            "—I stay.\n—He left. ‘Go!’—said Paul.",
            _rows(("S", "I stay."), ("S", "He left."), ("N", "Go!"), ("S", "said Paul.")), "auto"))
        # A single-quoted speech outside the dash lines still keeps the dashes narration (#3130),
        # and a wrapped lowercase dash continuation stays narration in Auto too.
        outside = "‘Wait,’ said Ann.\n—I stay.\n—He left. ‘Go!’—said Paul."
        self.assertFalse(_passes_gate(
            outside, _rows(("S", "Wait,"), ("N", "said Ann."), ("S", "I stay."), *QUOTED_ROWS), "auto"))
        self.assertTrue(_passes_gate(
            outside, _rows(("S", "Wait,"), ("N", "said Ann.\n—I stay.\n—He left."), *QUOTED_ROWS[1:]), "auto"))
        wrapped = "She took her hat,\n—her mother’s hat.\n—He left. ‘Go!’—said Paul."
        self.assertFalse(_passes_gate(
            wrapped, _rows(("N", "She took her hat,"), ("S", "her mother’s hat."), *QUOTED_ROWS), "auto"))
        self.assertTrue(_passes_gate(
            wrapped, _rows(("N", "She took her hat,\n—her mother’s hat.\n—He left."), *QUOTED_ROWS[1:]), "auto"))

    def test_a_line_that_opens_with_single_marks_is_left_to_the_reply(self):
        """Lexical certified this split on base, but Auto refused it. Now the gate of each mode takes only this one."""
        for above in ((), (("S", "I stay."),)):
            source = "\n".join((*(f"—{text}" for _, text in above), "—‘Run!’ Tom said.", QUOTED))
            self.check_reply_decides(source, (*above, ("S", "‘Run!’"), ("N", "Tom said."), *QUOTED_ROWS))
            for wrong in ((("S", "‘Run!’ Tom said."),), (("S", "Run! Tom said."),), (("N", "—‘Run!’ Tom said."),),
                          (("N", "—‘Run!’"), ("S", "Tom said."))):
                for mode in ("auto", "lexical"):
                    with self.subTest(source=source, mode=mode, wrong=wrong):
                        self.assertFalse(_passes_gate(source, _rows(*above, *wrong, *QUOTED_ROWS), mode))
        # Marks around a name do not settle the line, and base accepts a save that narrates it.
        self.check_reply_decides(f"—‘Emma’ is good.\n{QUOTED}", (("S", "‘Emma’ is good."), *QUOTED_ROWS),
                                 (("N", "—‘Emma’ is good."), *QUOTED_ROWS))

    def test_a_quotation_that_wraps_to_the_next_line_stays_a_dash_line(self):
        source = f"—I stay.\n{QUOTED}\n—They ran. “Stop\nnow!”—cried Ann."
        self.check_reply_decides(source, (("S", "I stay."), *QUOTED_ROWS, ("N", "—They ran."), ("S", "Stop\nnow!"),
                                          ("N", "—cried Ann.")))
        for mode in ("auto", "lexical"):
            with self.subTest(mode=mode):
                self.assertFalse(_passes_gate(source, _rows(
                    ("N", "—I stay.\n—He left."), *QUOTED_ROWS[1:], ("N", "—They ran."), ("S", "Stop\nnow!"),
                    ("N", "—cried Ann.")), mode))

    def test_a_turn_with_its_own_clause_still_leaves_the_quotation_to_the_reply(self):
        self.check_reply_decides(f"—I stay —said Ana.\n{QUOTED}", (("S", "I stay"), ("N", "said Ana."), *QUOTED_ROWS))

    def test_a_turn_with_an_open_interruption_is_not_certified(self):
        source = f"—I stay—he went on—with you.\n{QUOTED}"
        self.check_reply_decides(source, (("S", "I stay"), ("N", "—he went on—"), ("S", "with you."), *QUOTED_ROWS))


if __name__ == "__main__":
    unittest.main()
