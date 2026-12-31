"""Regression tests for #4693, #4695 and #4696: which words before a quotation name a speaker.

A wrong label takes the words out of the narration and gives the quotation to a speaker who does not exist. The text is
synthetic, except for one line of The Innocents Abroad (Project Gutenberg 3176, public domain).
"""
import re
import unittest
from unittest import mock

from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

from generate_script import LLMGenParams
import pass_quality as pq
import three_pass_generate as tp
from tests import hypothesis_profile  # noqa: F401 - register the shared profile
from tests.test_issue_4328_skip_source_label import _NON_CARRIED_OPEN, _make_app, _prepare_failed_chunk2

BEFORE = "Mara counted the lanterns. “That makes seven,” she said."
AFTER = "The rain had stopped by morning. “Come in,” Tomas called."
MODES = ("auto", "quotes", "lexical")

# The words before the quotation, the quotation, and what stands behind it.
THOUGHTS = [("Huh?", "What do you mean by that?", ""), ("But…", "Nobody is there.", ""),
            ("Then…", "Ah!", " She slipped on the stair."), ("Tomas?", "He left an hour ago.", ""),
            ("Huh？", "Who said that?", ""), ("What? Tomas", "He left an hour ago.", "")]
PROSE = [("Side Story:", "The Lamp That Wept!", ""),
         ("Special Bonus Tale:", "A Walk in Winter", ""),
         ("Rank Nine Guard:", "Iron Heron", " Tomas Vell (Threat: High)"),
         ("Varrowmere:", "Land of Lamps,", " the coast north of the river."),
         ("Varrowmere:", "Land of Lamps", ", the coast north of the river."),
         ("Varrowmere:", "Land of Lamps", " — the coast north of the river."),
         ("Varrowmere:", "The coast of lamps", ", the name of the north."),
         ("Varrowmere:", "The coast of lamps", " — the name of the north."),
         ("Varrowmere:", "The coast is long.", "\nand its people keep lamps."),
         ("So:\n", "The lamps go out at ten.", ""), ("So:\n\n", "The lamps go out at ten.", ""),
         ("So:", "The lamps go out at ten.", ""), ("SO:\n", "The lamps go out at ten.", ""),
         ("So :", "The lamps go out at ten.", ""), ("Across Varrowmere:", "The lamps go out at ten.", ""),
         ("Nevertheless:", "The lamps go out at ten.", ""), ("Said Tomas:", "Nobody leaves this room.", ""),
         ("Regardless:\n\n", "The lamps go out at ten.", ""),
         ("Quoth Tomas:", "Nobody leaves this room.", ""),
         ("Moreover—", "Nobody leaves this room.", ""), ("Moreover--", "Nobody leaves this room.", ""),
         ("Finally:", "Nobody leaves this room.", ""), ("FURTHERMORE:", "Nobody leaves this room.", ""),
         ("Conversely—", "Nobody leaves this room.", ""), ("Subsequently:", "Nobody leaves this room.", ""),
         ("Admittedly—", "Nobody leaves this room.", ""), ("Ultimately:", "Nobody leaves this room.", ""),
         ("Eventually:", "Nobody leaves this room.", ""), ("Incidentally—", "Nobody leaves this room.", ""),
         ("Moreover Tomas:", "Nobody leaves this room.", ""), ("Besides", "Nobody leaves this room.", ""),
         ("Q: Tomas:", "Nobody leaves this room.", ""), ("Q: Tomas—", "Nobody leaves this room.", ""),
         ("Q： Tomas：", "Nobody leaves this room.", "")]
CUES = [("Coroner:", "Nobody leaves this room.", ""), ("The Judge:\n\n", "Nobody leaves this room.", ""),
        ("CORONER:\n\n", "Nobody leaves this room.", ""), ("???:\n", "Nobody leaves this room.", ""),
        ("She:", "Nobody leaves this room.", ""), ("???", "Nobody leaves this room.", ""),
        ("Girl ???", "Nobody leaves this room.", ""), ("Girl???", "Where am I?", ""), ("Tomas?:", "Nobody leaves this room.", ""),
        ("Anne", "Wait!", ""), ("Coroner:", "Yes", ""), ("Coroner:", "Yes", " Nelora nodded."),
        ("Coroner:", "Nobody leaves this room.", " (He sat down.)"), ("Coroner:", "I am sure of it", "."),
        ("Coroner:", "Nobody leaves", " _this_ room, he meant"  # a line of the book that is longer than the rule reads
         + " and he went on about the room and its doors" * 4),
        ("Coroner:", "I thought that you—", " Nelora coughed"), ("Coroner:", "Yes", "\n\nand then the lamps went out."),
        ("Coroner:", "Yes", "\nThe lamps went out"), ("Coroner:", "Yes", " (He sat down.)"),
        ("Coroner:", "I am sure of it", ". Then the lamps of\nVarrowmere went out."),
        ("Coroner:", "Yes", " Nelora nodded and went\nto the gate."), ("Coroner :", "Yes", ""), ("She :", "Yes", ""),
        ("Q:", "Nobody leaves this room.", ""), ("Finley:", "Nobody leaves this room.", ""),
        ("Old Moreover:", "Nobody leaves this room.", ""), ("Re:Tomas:", "Nobody leaves this room.", "")]


def _get_source(lead, speech, rest, marks="“”"):
    line = f"{lead}{'' if lead.endswith(chr(10)) else ' '}{marks[0]}{speech}{marks[1]}{rest}"
    return "\n\n".join((BEFORE, line, AFTER))


def _get_params(mode):
    return LLMGenParams(segmentation=mode, auto_quote_roles=True, quoted_must_be_spoken=True, unquoted_must_be_narrator=True)


def _get_spoken(source, speech):
    rows = tp.split_outer_quote_regions(source)
    at = next(i for i, row in enumerate(rows) if row["type"] == "SPOKEN" and row["text"] == speech)
    return rows[at - 1]["text"], rows[at]


def _get_labels(source):
    return [row["source_label"] for row in tp.split_outer_quote_regions(source) if row.get("source_label")]


def _get_speaker(source, speech):
    named = tp.get_deterministic_named_entry(_get_spoken(source, speech)[1])
    return named and named["speaker"]


class WordsThatNameNobodyTests(unittest.TestCase):
    def test_words_that_name_nobody_stay_in_the_narration_and_auto_asks_the_model(self):
        for lead, speech, rest in THOUGHTS + PROSE:
            for marks in ("“”", '""'):
                source = _get_source(lead, speech, rest, marks)
                with self.subTest(lead=lead, rest=rest, marks=marks):
                    narration, spoken = _get_spoken(source, speech)
                    self.assertNotIn("source_label", spoken)
                    self.assertTrue(narration.endswith(lead.strip()), narration)
                    self.assertIsNone(tp.get_deterministic_named_entry(spoken))
                    self.assertEqual([(None, None)], [
                        (part, label) for part, label, _ in tp.get_step1_quote_decisions([source], _get_params("auto"))])

    def test_the_live_gate_takes_a_reply_that_keeps_the_words_and_no_reply_that_drops_them(self):
        for lead, speech, rest in (THOUGHTS[0], PROSE[0], PROSE[8], PROSE[11]):
            source = _get_source(lead, speech, rest)
            analysis = next(iter(tp.iter_chunk_quote_analyses([source])))
            rows = [{"type": row["type"], "text": row["text"]} for row in tp.split_outer_quote_regions(source)]
            dropped = [dict(row, text=row["text"].replace(lead.strip(), "").strip()) for row in rows]
            for reply, passed in ((rows, True), (dropped, False)):
                with self.subTest(lead=lead, passed=passed):
                    report = pq.validate_segment_for_controls(
                        source, reply, quote_analysis=analysis, auto_quote_roles=True, bracket_roles=None,
                        model_system=False, quoted_must_be_spoken=True, unquoted_must_be_narrator=True,
                        literal_source_preserving=False)
                    self.assertEqual(passed, report["passed"], report["findings"])

    @given(name=st.sampled_from(["Huh", "But", "Tomas", "Old Tomas", "Zoë"]), end=st.text("?…？", min_size=1, max_size=3),
           gap=st.sampled_from(["", " ", "  "]))
    @example(name="Huh", end="?", gap=" ")  # #4693
    @example(name="But", end="…", gap="")
    @example(name="Tomas", end="???", gap=" ")
    def test_a_thought_without_a_colon_never_names_a_speaker(self, name, end, gap):
        # The three printed question marks are a masked name, including when joined to it.
        self.assertEqual([name + end] if end == "???" else [], _get_labels(f"{BEFORE}\n\n{name}{end}{gap}“I left it here.”"))

    def test_auto_keeps_the_doubtful_cue_at_the_cut(self):
        for name, speech, mark in (("Huh?", "The Lantern Room", "“"), ("But…", "The Lantern Room", "“"),
                                   ("Side Story:", "The Lantern Room", "“"), ("Side Story：", "The Lantern Room", "“"),
                                   ("Side Story:", "I, Robot", "“"),
                                   ("So:", "The lamps still", "“"), ("Quoth Tomas:", "Nobody leaves", "“"),
                                   ("Tomas:\n", "The lamps still", "“"), ("Q: Tomas:", "The Lantern Room", "“"),
                                   ("Moreover—", "The Lantern Room", "“"), ("Moreover—", "The Lantern Room", "「")):
            chunk = f"{name}{'' if name.endswith(chr(10)) else ' '}{mark}{speech}"
            chunks = [chunk, "was still dark.”" if mark == "“" else "was still dark.」"]
            with self.subTest(name=name, mark=mark):
                analysis = next(tp.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))
                self.assertEqual([chunk.index(mark)], analysis.get("source_label_hints"))
                self.assertEqual({"type": "NARRATOR", "text": name.strip()}, analysis["regions"][0])
                self.assertEqual((None, None), tp.quote_regions_decision("auto", chunk, analysis))
                # The earlier reading and pre-doubt replay keep the historical cut decision.
                for opts in ({"earlier_reading": True}, {"before_label_doubts": True}):
                    older = next(tp.iter_chunk_quote_analyses(chunks, auto_quote_roles=True, **opts))
                    self.assertNotIn("source_label_hints", older)
                    self.assertEqual("quote_presegmented_continuation",
                                     tp.quote_regions_decision("auto", chunk, older)[1])
        settled = next(tp.iter_chunk_quote_analyses(["MIRA: “The lamps still", "burn.”"], auto_quote_roles=True))
        self.assertNotIn("source_label_hints", settled)
        self.assertEqual("MIRA", settled["regions"][0]["source_label"])

    def test_auto_keeps_plain_unclosed_continuation_at_the_cut(self):
        # A plain bare word, pre-existing prose heading, or paragraph break before an unclosed quote has no #4693/#4696 doubt.
        for chunk in ("Narrator “Alice speaks across this boundary",
                      "Anne “We walked along the quay",
                      "Girl??? “We walked along the quay",
                      "Chapter Two: “We walked along the quay",
                      "Chapter II\n\n“We walked along the quay",
                      "What?\n\n“We walked along the quay"):
            with self.subTest(chunk=chunk):
                direct = pq.analyze_outer_quote_regions(chunk, auto_quote_roles=True, allow_open_end=True)
                live = next(tp.iter_chunk_quote_analyses([chunk, "until dawn.”"], auto_quote_roles=True))
                for analysis in (direct, live):
                    self.assertNotIn("source_label_hints", analysis)
                    self.assertEqual("quote_presegmented_continuation",
                                     tp.quote_regions_decision("auto", chunk, analysis)[1])
        # A cut inside a prior reporting clause stays continuation too.
        carried = list(tp.iter_chunk_quote_analyses(["He returned Mr.", "Vale: “We walked along the quay", "until dawn.”"],
                                                    auto_quote_roles=True))[1]
        self.assertNotIn("source_label_hints", carried)
        self.assertEqual("quote_presegmented_continuation",
                         tp.quote_regions_decision("auto", "Vale: “We walked along the quay", carried)[1])


class PrintedCueTests(unittest.TestCase):
    def test_a_printed_name_still_names_the_speaker(self):
        for lead, speech, rest in CUES:
            for marks in ("“”", '""'):
                with self.subTest(lead=lead, speech=speech, rest=rest, marks=marks):
                    source = _get_source(lead, speech, rest, marks)
                    name = lead.strip().rstrip(": ")
                    self.assertEqual([name], [label.strip() for label in _get_labels(source)])
                    self.assertEqual("UNKNOWN" if name == "???" else name.upper(), _get_speaker(source, speech))
                    self.assertNotIn(lead.strip(), _get_spoken(source, speech)[0])

    def test_corner_brackets_keep_every_printed_name(self):
        for name in ("Girl?", "Tomas…", "???", "Quest"):
            for marks in ("「」", "『』"):
                with self.subTest(name=name, marks=marks):
                    self.assertEqual([name], _get_labels(f"It was late.\n\n{name} {marks[0]}Find the key.{marks[1]}"))

    def test_the_cue_of_another_turn_settles_a_doubtful_one(self):
        cue = "Coroner: “Nobody leaves this room.”"
        doubtful = {"Tomas": "Tomas: “Thank God Almighty!”", "Nelora": "Nelora:\n\n“The lamps go out at ten.”"}
        for name, line in doubtful.items():
            with self.subTest(name=name):
                self.assertEqual([], _get_labels(f"{BEFORE}\n\n{line}\n\n{AFTER}"))
                self.assertEqual([name, "Coroner"], _get_labels(f"{BEFORE}\n\n{line}\n\n{cue}"))
                self.assertEqual([name, "Coroner"], _get_labels(f"{line}\n\nCoroner: “Nobody leaves this"))
                self.assertEqual(["Coroner", name], _get_labels(f"{BEFORE}\n\n{cue}\n\n{line}"))
                self.assertEqual(["Coroner", name], _get_labels(f"{cue}\n\n{line}\n\n{AFTER}"))
                self.assertEqual([name, "Rin"], _get_labels(f"{line}\n\nRin 「はい。」\n\nRin: “Sit down, both of you.”")[::2])

    def test_names_on_lines_of_their_own_settle_each_other(self):
        for gap in ("\n", "\n\n"):
            with self.subTest(gap=gap):
                self.assertEqual(["Tomas", "Nelora"], _get_labels(
                    f"{BEFORE}\n\nTomas:{gap}“The lamps go out at ten.”\n\nNelora:{gap}“I know they do.”"))

    def test_only_the_near_cue_of_a_turn_settles_a_doubtful_one(self):
        title = "Side Story: “The Lamp That Wept!”"
        cue, far = "Coroner: “Nobody leaves this room.”", "The watch went on past the gate and the lamps burned low. " * 12
        for name, other, labels in (
                ("another title", "Main Story: “The Lamp That Slept!”", []),
                ("a lead-in word", "So: “The lamps go out at ten.”", []),
                ("a heading", "Chapter Two: “The lamps go out at ten.”", []),
                ("a reporting clause", "Quoth Tomas: “The lamps go out at ten.”", []),
                ("a list of words", "One, two and three: “The lamps go out at ten.”", []),
                ("a linking adverb", "Finally: “The lamps go out at ten.”", []),
                ("a quotation followed by prose", "Rin: “The name is strange,” wrote the editor.", []),
                ("a name within a line", "He read “Vell,” Coroner: “Nobody leaves this room.”", ["Coroner"])):
            with self.subTest(name):
                self.assertEqual(labels, _get_labels(f"{BEFORE}\n\n{title}\n\n{other}"))
                self.assertEqual(labels, _get_labels(f"{other}\n\n{title}\n\n{AFTER}"))
        self.assertEqual(["Coroner"], _get_labels(f"{title}\n\n{far}\n\n{cue}"))
        self.assertEqual(["Coroner"], _get_labels(f"{cue}\n\n{far}\n\n{title}"))
        # The mark that closes the far speech starts no speech that reaches as far as the title.
        for text in (f"{cue}\n\n{far}\n\nHe read “Vell” again.\n\n{title}", f"{cue}\n\n{far}\n\n{title}"):
            self.assertEqual(["Coroner"], _get_labels(re.sub("[“”]", '"', text)))

    @given(name=st.sampled_from(["Rin", "Tomas", "Beverly"]), marks=st.sampled_from(['""', "“”"]),
           gap=st.sampled_from(["\n", "\n\n"]), first=st.booleans())
    @example(name="Rin", marks='""', gap="\n\n", first=True)
    def test_a_quotation_followed_by_prose_cannot_turn_a_title_into_a_name(self, name, marks, gap, first):
        title = f"Side Story: {marks[0]}The Lantern Room{marks[1]}"
        line = f"{name}: {marks[0]}The name is strange,{marks[1]} wrote the editor."
        self.assertEqual([], _get_labels(gap.join([title, line] if first else [line, title])))

    def test_the_cue_of_a_long_turn_settles_the_next_one(self):
        # Its speech stands right before the name, however far back it starts.
        for length in (9, 12, 40):
            speech = ("The watch went on past the gate and the lamps burned low. " * length).strip()
            for marks in ("“”", '""', "「」"):
                for gap in (" ", "\n"):
                    with self.subTest(length=length, marks=marks, gap=gap):
                        self.assertEqual(["Tomas", "Nelora"], _get_labels(
                            f"Tomas:{gap}{marks[0]}{speech}{marks[1]}\n\nNelora:\n{marks[0]}I know they do.{marks[1]}"))

    def test_an_indented_script_keeps_its_names(self):
        for indent in ("  ", "\t", "\u3000"):
            with self.subTest(indent=indent):
                self.assertEqual(["Tomas", "Nelora"], _get_labels(
                    f"{indent}Tomas:\n“The lamps go out at ten.”\n\n{indent}Nelora:\n“I know they do.”"))

    def test_a_long_interview_turn_keeps_the_name_on_its_own_line(self):
        names = ["Tomas", "Mara"] * 2
        for length in (588, 600, 869, 2319, 4084, 5219):
            long = ("The watch went on past the gate and the lamps burned low. " * 100)[:length - 1] + "."
            with self.subTest(length=length):
                self.assertEqual(names, _get_labels("\n\n".join(f"{name}:\n“{long}”" for name in names)))
                if length <= 2319:
                    turns = [f"{name}:\n“Nobody leaves this room.”" for name in names]
                    self.assertEqual(names, _get_labels("\n\n".join([turns[0], long, *turns[1:]])))

    def test_an_adjacent_turn_supports_a_stage_direction_or_reporting_clause(self):
        other = "Mara: “Thank you.”"
        for speech, tail in (("Coming right up", "(smiles)"), ("Coming right up", "[bows]"), ("I know,", "he sighed.")):
            with self.subTest(tail=tail):
                turn = f"Tomas: “{speech}” {tail}"
                self.assertEqual([], _get_labels(turn))
                self.assertEqual(["Tomas", "Mara"], _get_labels(f"{turn}\n\n{other}"))
                self.assertEqual(["Mara", "Tomas"], _get_labels(f"{other}\n\n{turn}"))
                self.assertEqual([], _get_labels(f"Side Story: “The Lantern Room”\n\n{turn}"))

    def test_adjacent_stage_direction_turns_support_each_other_without_corroborating_titles(self):
        first = "Tomas: “Coming right up” (smiles)"
        second = "Mara: “Thank you” [bows]"
        title = "Side Story: “The Lantern Room”"
        prose = "Rin: “The name is strange,” wrote the editor."
        self.assertEqual(["Tomas", "Mara"], _get_labels(f"{first}\n\n{second}"))
        self.assertEqual(["Tomas", "Mara"], _get_labels(f'{first.replace("“", chr(34)).replace("”", chr(34))}\n\n'
                                                        f'{second.replace("“", chr(34)).replace("”", chr(34))}'))
        self.assertEqual(["Tomas", "Mara"], _get_labels(f"Tomas:\n“Nobody leaves this room.”\n\n{second}"))
        self.assertEqual(["Tomas", "Mara"], _get_labels(f"{title}\n\n{first}\n\n{second}"))
        self.assertEqual([], _get_labels(f"{first}\n\n{prose}"))
        self.assertEqual([], _get_labels("Potem: “Hello there,” said Bob.\n\nZaraz: “Good morning,” said Alice."))
        for tail in ("(sic), wrote the editor", "wrote the editor (sic)"):
            with self.subTest(tail=tail):  # More than a stage direction stands behind this quotation.
                self.assertEqual([], _get_labels(f"{first}\n\nRin: “The name is strange” {tail}"))

    def test_a_long_script_of_doubtful_cues_is_read_in_linear_time(self):
        # Counts the searched characters, so a slow machine cannot fail it.
        import lara_single_quote_marks as marks
        searched, real = [], marks._PRINTED_CUE

        class Spy:
            def finditer(self, text, start, end):
                searched.append(min(end, len(text)) - start)
                return real.finditer(text, start, end)

        source = "\n\n".join(f"Tomas: “The Lamp That Wept {word}!”" for word in ("Twice", "Again", "Once") * 100)
        with mock.patch.object(marks, "_PRINTED_CUE", Spy()):
            self.assertEqual([], _get_labels(source))
        self.assertEqual(300, len(searched))
        # 600 characters on each side, the quotation, and the line and speech that reach into the first 600.
        self.assertLess(max(searched), 1500)


class DashNameTests(unittest.TestCase):
    def test_the_dash_behind_a_printed_name_is_no_part_of_the_speaker(self):
        for dash in ("—", "–", "―", "-", "--", "---", "——", "—:", ":—", "：—"):
            for name, speaker in (("Tomas", "TOMAS"), ("Mary-Ann", "MARY-ANN"), ("The Old Guard", "THE OLD GUARD"),
                                  ("Beverly", "BEVERLY")):
                for marks in ("“”", '""', "「」"):
                    with self.subTest(dash=dash, name=name, marks=marks):
                        source = f"{BEFORE}\n\n{name}{dash} {marks[0]}I left it here.{marks[1]}"
                        self.assertEqual(speaker, _get_speaker(source, "I left it here."))

    def test_a_public_domain_line_names_the_emperor(self):
        source = "They stood in the garden.\n\nThe Emperor--“Then what the devil did you come for?”"
        self.assertEqual((["The Emperor--"], "THE EMPEROR"), (
            _get_labels(source), _get_speaker(source, "Then what the devil did you come for?")))

    def test_a_label_with_nothing_but_dashes_or_question_marks_is_an_unknown_speaker(self):
        for label in ("???", "???—", "—", "--"):
            with self.subTest(label):
                self.assertEqual("UNKNOWN", tp.get_deterministic_named_entry(
                    {"type": "SPOKEN", "text": "Go.", "source_label": label})["speaker"])

    @given(name=st.sampled_from(["Tomas", "Mary-Ann", "Old Tomas", "Zoë", "O’Dell"]),
           tail=st.text("—–―-", max_size=3), colon=st.booleans())
    @example(name="Tomas", tail="—", colon=False)  # #4695
    @example(name="Tomas", tail="--", colon=False)
    def test_a_dash_never_changes_who_speaks(self, name, tail, colon):
        source = f"{BEFORE}\n\n{name}{tail}{':' * colon} “I left it here.”"
        self.assertEqual(name.upper(), _get_speaker(source, "I left it here."))


def _get_reply(chunk):
    """A reply for `chunk` that keeps every word: the split at the quote marks."""
    return tp.split_outer_quote_regions(chunk) or [{"type": "NARRATOR", "text": chunk}]


def _get_plans(lead, speech, rest):
    source = _get_source(lead, speech, rest)
    line = source[len(BEFORE) + 2:-len(AFTER) - 2]
    return {"one": [source], "edge": [f"{BEFORE}\n\n{line}", AFTER], "own": [BEFORE, line, AFTER]}


def _get_resume_checks(chunks, mode, rows, counts, labels):
    params, now = _get_params(mode), [label for _, label, _ in tp.get_step1_quote_decisions(chunks, _get_params(mode))]
    options = dict(auto_quote_roles=tp.get_segment_auto_quote_policy(params))
    gate = dict(options, segment_controls=params, quote_resolutions=now)
    checks = {
        "exact": options,
        "counted": dict(gate, resolutions=labels, segment_chunk_counts=counts),
        "recovery": dict(gate, resolutions=labels),
        "without labels": dict(gate, resolutions=tp.get_missing_resolutions(now), segment_chunk_counts=counts),
        "without labels or counts": dict(gate, resolutions=tp.get_missing_resolutions(now))}
    return {name: pq.is_completed_prefix_matching(rows, chunks, len(chunks), **check) for name, check in checks.items()}


class ResumeTests(unittest.TestCase):
    def test_each_run_of_this_version_resumes(self):
        for lead, speech, rest in (*THOUGHTS[:2], *PROSE[:4], PROSE[8], PROSE[11], *CUES[:6], ("Tomas—", "Go on.", "")):
            for plan, chunks in _get_plans(lead, speech, rest).items():
                for mode in MODES:
                    rows, counts, labels = [], [], []
                    for chunk, (part, label, _) in zip(
                            chunks, tp.get_step1_quote_decisions(chunks, _get_params(mode)), strict=True):
                        part = _get_reply(chunk) if part is None else part
                        rows, counts, labels = [*rows, *part], [*counts, len(part)], [*labels, label or "clean"]
                    with self.subTest(lead=lead, plan=plan, mode=mode):
                        checks = _get_resume_checks(chunks, mode, rows, counts, labels)
                        self.assertEqual({name: True for name in checks}, checks)

    def test_an_older_run_with_a_printed_name_resumes(self):
        # The rows that the version before #4693 saved. It kept the dash in the label too.
        for lead, label in (("Coroner:", "Coroner"), ("The Judge:\n\n", "The Judge"), ("???", "???"),
                            ("Tomas—", "Tomas—"), ("The Emperor--", "The Emperor--")):
            speech = "Nobody leaves this room."
            chunk = _get_source(lead, speech, "")
            rows = [{"type": "NARRATOR", "text": "Mara counted the lanterns."}, {"type": "SPOKEN", "text": "That makes seven,"},
                    {"type": "NARRATOR", "text": "she said."}, {"type": "SPOKEN", "text": speech, "source_label": label},
                    {"type": "NARRATOR", "text": "The rain had stopped by morning."}, {"type": "SPOKEN", "text": "Come in,"},
                    {"type": "NARRATOR", "text": "Tomas called."}]
            for mode, saved in (("auto", "quote_presegmented"), ("quotes", "quote_forced"), ("lexical", "quote_lexical")):
                with self.subTest(label=label, mode=mode):
                    checks = _get_resume_checks([chunk], mode, rows, [len(rows)], [saved])
                    self.assertEqual({name: True for name in checks}, checks)

    def test_retry_goes_on_from_a_real_failed_run(self):
        filler = "Then the watch walked on past the gate and the lamps burned low. " * 5
        for line, labels in (("Side Story: “The Lamp That Wept!”", []), ("Huh? “I left it here.”", []),
                             ("Tomas— “I left it here.”", ["Tomas—"]), ("Coroner: “I left it here.”", ["Coroner"])):
            with self.subTest(line):
                source = f"{_NON_CARRIED_OPEN[:380]}.\n\n{line}\n\n{filler}\n\nMIRA: “Go home.”"
                _, _, _, checkpoint = _prepare_failed_chunk2(self, "auto", source)
                rows = checkpoint["segmented"]
                self.assertEqual(labels, [row["source_label"] for row in rows if row.get("source_label")])
                if not labels:
                    self.assertIn(re.split(r" “", line)[0], " ".join(row["text"] for row in rows if row["type"] == "NARRATOR"))
                with TestClient(_make_app()) as client:
                    response = client.post("/api/generate_script/retry")
                self.assertEqual(200, response.status_code, response.text)


if __name__ == "__main__":
    unittest.main()
