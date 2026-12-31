"""A run that was saved before #4693 and #4696 still resumes, also where its rows hold a name that is none. Synthetic text."""
import contextlib
import io
import itertools
import json
import random
import re
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import compact_pass1
import pass_quality as pq
import roxy_checkpoint_prefix as prefix
import roxy_quote_regions as regions
import three_pass_generate as tp
from tests.test_admitted_speech_cuts import TIGHT
from tests.test_issue_4328_skip_source_label import _NON_CARRIED_OPEN, _prepare_failed_chunk2
from tests.test_issue_4693_4695_4696_source_labels import (
    BEFORE, MODES, PROSE, THOUGHTS, _get_params, _get_plans, _get_reply, _get_resume_checks)
from tests.test_recovery_validation_matrix import _factory, _payloads

FALSE_NAMES = [("Side Story: “The Lamp That Wept!”", "Side Story"), ("Huh? “I left it here.”", "Huh?"),
               ("Rank Nine Guard: “Iron Heron” Tomas Vell (Threat: High)", "Rank Nine Guard")]
# Each of these lines ends in a speech that the next chunk goes on with.
CUT_LEADS = [("So: ", "So"), ("Finally: ", "Finally"), ("Q: Tomas: ", "Q: Tomas"), ("Quoth Tomas: ", "Quoth Tomas"), ("Tomas:\n", "Tomas")]
LINES = [*(line for line, _ in FALSE_NAMES), "But… “Nobody is there.”", "Moreover—“We go on.”", 'Side Story: "The Lamp That Wept!"',
         "Side Story: ‘The Lamp That Wept!’", "Finally: “The lamps go out at ten.” She sat down.", "Tomas:\n\n“Nobody leaves until",
         "MIRA: “Go home.”", "TOMAS—“Go on, then.”", "The word “lamp” was on the wall.", "“Go home,” she said. “It is late.”",
         "‘Go home,’ said Rin. ‘It’s late.’", "—Go on, said Rin.", "“Stay out along the road until dawn", "the bell rings.” She nodded.",
         '"Ready?"" said Rin.', "Mara left."]
LONG_SPEECH = "I even got the old lamp back from the harbour, and after all these years I would say it still burns as well as ever."

HUH = 'Huh? "I left it here."" She sat down.'
UNCLOSED = '"Go on!" "Wait," said Rin. "No.\n\nMoreover: "Nobody leaves this room until\n\nSide Story: "The Lamp That Wept!"'
# The checks that take a save: with its labels, and without them.
ALL, LABELLED, UNLABELLED, NONE = (True, True), (True, False), (False, True), (False, False)
MARKS, CARRIED, FORCED, SKIPPED = "quote_presegmented", "quote_presegmented_continuation", "quote_forced", "narrated_as_is"
# Saves that each need one rule: the chunks, the rows of each chunk, the labels and the checks. A "+" starts a speech, behind
# its name if it has one, and a "-" starts narration.
SAVES = [
    # An older chunk beside one with the split from before #2928, and the split of this version there.
    ("quotes", [HUH, "He read, “Go home, all of you,” and left."],
     [["Huh?+I left it here.", "+She sat down."], ["+He read, Go home, all of you,", "-and left."]], [CARRIED, MARKS], ALL),
    ("quotes", ["Moreover: “We go on,” said Rin.\n\nMoreover— “We go on.”", f"{HUH}\n\nMara left."],
     [["Moreover+We go on,", "-said Rin.", "Moreover—+We go on."],
      ["-Huh?", "+I left it here.", "+She sat down.", "+Mara left."]], [MARKS, MARKS], ALL),
    # Only the reading from before #3215 has this name.
    ("auto", [UNCLOSED], [["+Go on!", "+Wait,", "-said Rin.", "+No.", "+Moreover:", "-Nobody leaves this room until",
                          "Side Story+The Lamp That Wept!"]], [MARKS], ALL),
    # A reply lost the name in the first chunk. A label tells of a reply, and without one the marks have to agree.
    ("lexical", [f"{HUH}\n\nTomas? “He left an hour ago.”", "‘Wait here\n\nHuh? “What do you mean by that?”"],
     [["+I left it here.", "+She sat down.", "+Tomas?", "+He left an hour ago."], ["-‘Wait here", "Huh?+What do you mean by that?"]],
     ["clean", MARKS], LABELLED),
    # Without labels, a chunk that lost a name has the older decision, and one that keeps it has its own or the one of today.
    ("quotes", ["“Stay out until dawn\n\nHuh? “What do you mean by that?”", "Side Story: “The Lamp That"],
     [["+Stay out until dawn", "Huh?+What do you mean by that?"], ["Side Story+The Lamp That"]], [FORCED, FORCED], ALL),
    ("lexical", [HUH, "Side Story: “The Lamp, Again.”\n\nHe asked “why"],
     [["-Huh?", "+I left it here.", "-She sat down."], ["-Side Story:", "+The Lamp, Again.", "-He asked", "+why"]],
     ["clean", "clean"], ALL),
    # Two replies, and only the first one kept each name. Without row counts, the rows are not told apart.
    ("lexical", ["Q： Tomas： “Go on.”\n\nTomas:\n“Go on.”", f"Moreover—“{LONG_SPEECH}”"],
     [["-Q： Tomas：", "+Go on.", "-Tomas:", "+Go on."], [f"+{LONG_SPEECH}"]], ["clean", "clean"], ALL),
    # The marks settled these chunks once, and the model is asked about them now.
    ("auto", ["Said Tomas: “Nobody leaves.”\n\nFinally:\n\n“The lamps go out at ten.”"],
     [["-Said Tomas:", "+Nobody leaves.", "Finally+The lamps go out at ten."]], [MARKS], LABELLED),
    ("auto", ["Tomas:\n“Go on.”"], [["Tomas+Go on."]], [MARKS], ALL),
    # The label of a skipped chunk does not vouch for a split that the marks do not settle, nor for a reply.
    ("lexical", ["TOMAS—“Go on, then.”\n\nSide Story: “The Lamp, Again.”"],
     [["TOMAS—+Go on, then.", "-Side Story:", "+The Lamp, Again."]], [SKIPPED], UNLABELLED),
    ("lexical", ["‘I know,’ said Rin. ‘It’s the dogs’ gate,’ he said.\n\nFinally: “The lamps go out at ten.”” She sat down.\n\n"
                 "MIRA: “Go home.\n\n“And stay there.”"],
     [["+I know,", "-said Rin. ‘It’s the dogs’ gate,’ he said.", "-Finally:", "+The lamps go out at ten.", "-She sat down.",
       "-MIRA:", "+Go home.", "+And stay there."]], [SKIPPED], NONE),
]


def _narration(text):
    return {"type": "NARRATOR", "text": text}


def _speech(text, name=None):
    return {"type": "SPOKEN", "text": text, **({"source_label": name} if name else {})}


def _older_labels():
    """Read the marks as the version before #4693 did."""
    real = regions._is_source_label
    return mock.patch.object(regions, "_is_source_label", lambda *cue, before_label_doubts=False: real(
        *cue, before_label_doubts=True))


def _get_save(chunks, mode):
    rows, counts, labels = [], [], []
    for chunk, (part, label, _) in zip(chunks, tp.get_step1_quote_decisions(chunks, _get_params(mode)), strict=True):
        part = _get_reply(chunk) if part is None else part
        rows, counts, labels = [*rows, *part], [*counts, len(part)], [*labels, label or "clean"]
    return rows, counts, labels


def _get_rows(parts):
    rows = []
    for name, kind, text in (re.fullmatch(r"([^+-]*)([+-])(.*)", row, re.DOTALL).groups() for part in parts for row in part):
        rows.append(_speech(text, name) if kind == "+" else _narration(text))
    return rows


def _get_answers(mode, chunks, parts, labels):
    """-> does the save resume with its labels, with and without row counts, and the same without labels?"""
    checks = _get_resume_checks(chunks, mode, _get_rows(parts), [len(part) for part in parts], labels)
    return checks["counted"], checks["recovery"], checks["without labels"], checks["without labels or counts"]


class OlderSourceLabelResumeTests(unittest.TestCase):
    def test_a_save_with_a_false_name_resumes(self):
        tried = 0
        cuts = [("", "", "", {"cut": [f"Mara left.\n\n{lead}“Nobody leaves this room.", "“And nobody comes in.” She sat down."]})
                for lead, _ in CUT_LEADS]
        for lead, _, rest, plans in [*((*line, _get_plans(*line)) for line in THOUGHTS + PROSE), *cuts]:
            for plan, chunks in plans.items():
                for mode in MODES:
                    with _older_labels():
                        rows, counts, labels = _get_save(chunks, mode)
                    if "clean" in labels or not any(row.get("source_label") for row in rows):
                        continue  # the model decided the chunk, or the older version narrated it too (`Nevertheless:`)
                    tried += 1
                    with self.subTest(lead=lead, rest=rest, plan=plan, mode=mode):
                        checks = _get_resume_checks(chunks, mode, rows, counts, labels)
                        self.assertEqual({name: True for name in checks}, checks)
        self.assertGreater(tried, 90)

    def test_each_rule_for_an_older_save_is_needed(self):
        for mode, chunks, parts, labels, (labelled, unlabelled) in SAVES:
            with self.subTest(mode=mode, chunks=chunks, labels=labels):
                self.assertEqual((labelled, labelled, unlabelled, unlabelled), _get_answers(mode, chunks, parts, labels))

    def test_the_chunks_that_an_older_version_can_have_saved(self):
        line, title = "Tomas:\n“Go on.”", FALSE_NAMES[0][0]
        lost, kept = ["Tomas+Go on."], ["-Tomas:", "+Go on."]
        for chunks, parts, has_counts, choices in (
                ([line, line], [lost, kept], True, [{0: True}, {0: True, 1: False}]),
                ([line, line], [kept, kept], True, [{0: False, 1: False}]),
                ([line], [kept], False, [{0: False}]),
                # The speech holds the word too, but not the one before the colon.
                (["Finally: “Finally we go on.”"], [["+Finally we go on."]], True, [{0: True}]),
                # The rows do not tell which chunk lost the title. The second chunk holds a name that they keep, too.
                ([title, f"{HUH}\n\n{title}"], [["Side Story+The Lamp That Wept!"], [
                    "-Huh?", "+I left it here.", "-She sat down.\n\nSide Story:", "+The Lamp That Wept!"]], False, [{0: True, 1: True}]),
                # No version read these in another way.
                (["Mara left.", "MIRA: “Go home.”"], [["-Mara left."], ["MIRA+Go home."]], True, [])):
            with self.subTest(chunks=chunks, parts=parts):
                self.assertEqual(choices, list(prefix._iter_older_name_choices(
                    _get_rows(parts), chunks, len(chunks), [len(part) for part in parts] if has_counts else None,
                    auto_quote_roles=False, style="")))

    def test_the_older_reading_is_the_one_of_that_version(self):
        # The last four plans hold a speech that a chunk edge cuts at a pause or that a new paragraph opens again.
        cry = "“...?” he said. I copied the warning “Turn back!” twice."
        plans = [[line] for line in LINES] + [["He asked “why", "But… “Nobody is there.”\n\nSide Story: “The Lamp, Again.”"],
                 ["«…", "?»\n\nThen ‘Stay quiet.\n\n‘Meet me", "by the stairs!’\n\nMoreover— “We go on.”"],
                 ["«…", "?»\n\nQ： Tomas： “Go on.”\n\nThen ‘Stay quiet.\n\n‘Meet me", "by the stairs!’ Quoth Tomas: “Nobody leaves.”"],
                 ["‘…", f"?’\n\nQ： Tomas： “Go on.”\n\n{cry}"]]
        for chunks, policy in itertools.product(plans, (True, False)):
            options = dict(auto_quote_roles=policy, style="")
            with _older_labels():
                before = list(tp.iter_chunk_quote_analyses(chunks, **options))
            for then, now in zip(before, tp.iter_chunk_quote_analyses(
                    chunks, earlier_reading=regions.BEFORE_LABEL_DOUBTS, **options), strict=True):
                with self.subTest(chunks=chunks, policy=policy):
                    # The context names the reading, and only a reading of today holds the ones before it.
                    keys = {*then, *now} - {"chunk_quote_context", "older_quote_analysis", "last_quote_analysis"}
                    self.assertEqual({key: then.get(key) for key in keys}, {key: now.get(key) for key in keys})

    def test_a_quotes_run_where_a_speech_lost_its_closing_mark_resumes(self):
        # Such a chunk has a second split, and the name stands in that one only.
        for line, name in FALSE_NAMES:
            for start in ("MIRA: “Stay out until dawn", '"Stay out until dawn', '"Go on!" "Wait," said Rin. "No.'):
                line = re.sub("[“”]", '"', line)
                chunks = [f"{start}\n\n{line}\n\nMara left.", "“Go home,” she said."]
                with _older_labels():
                    older = _get_save(chunks, "quotes")
                self.assertEqual("quote_forced", older[2][0])
                self.assertEqual(name, [row["source_label"] for row in older[0] if "source_label" in row][-1])
                for version, (rows, counts, labels) in (("older", older), ("now", _get_save(chunks, "quotes"))):
                    wrong = [dict(row, source_label="Rin") if row["text"] == rows[0]["text"] else row for row in rows]
                    for saved, resumes in ((rows, True), (wrong, False)):
                        with self.subTest(start=start, line=line, version=version, resumes=resumes):
                            checks = _get_resume_checks(chunks, "quotes", saved, counts, labels)
                            checks.pop("exact")  # it has the rows of the first split
                            self.assertEqual({check: resumes for check in checks}, checks)

    def test_a_run_without_labels_and_row_counts_goes_on(self):
        # Such a run gets the labels of today's decisions when it goes on, and no row counts.
        chunks = [FALSE_NAMES[1][0], FALSE_NAMES[2][0], FALSE_NAMES[0][0], "Mara left."]
        for mode in ("auto", "lexical"):
            with _older_labels():
                rows, counts, first_labels = _get_save(chunks[:2], mode)
            self.assertEqual("clean", first_labels[0])  # the model read this chunk, because it has only one speech
            rows[:1] = [{"type": "NARRATOR", "text": "Huh?"}, {"type": "SPOKEN", "text": "I left it here."}]
            counts[0] = 2
            self.assertEqual(["Rank Nine Guard"], [row["source_label"] for row in rows if "source_label" in row])
            more, more_counts, labels = _get_save(chunks[2:], mode)
            now = [label for _, label, _ in tp.get_step1_quote_decisions(chunks, _get_params(mode))]
            labels = [*tp.get_missing_resolutions(now)[:2], *labels]
            for saved, resumes in (([*rows, *more], True), ([*rows[:-1], dict(rows[-1], text="Tomas Vell"), *more], False)):
                with self.subTest(mode=mode, resumes=resumes):
                    checks = _get_resume_checks(chunks, mode, saved, [*counts, *more_counts], labels)
                    checks.pop("exact")
                    self.assertEqual({name: resumes for name in checks}, checks)

    def test_an_older_save_gets_the_answer_of_its_own_version(self):
        # Also for a save that was old already: from before the rules for later and for damaged marks.
        def get_answers(saves):
            return [_get_resume_checks(chunks, mode, rows, counts, labels) for chunks, mode, rows, counts, labels in saves]

        pick, saves, damaged = random.Random(4693), [], []
        for number in range(72):
            mode = ("auto", "lexical", "quotes", "llm")[number % 4]
            chunks = ["\n\n".join(pick.sample(LINES, pick.randint(1, 3))) for _ in range(pick.randint(1, 3))]
            params, rows, counts, labels = _get_params(mode), [], [], []
            with _older_labels():
                options = dict(auto_quote_roles=tp.get_segment_auto_quote_policy(params), style="")
                older = pick.choice(["", "", regions.BEFORE_LATER_MARKS, regions.BEFORE_DAMAGED_MARKS])
                for chunk, analysis in zip(chunks, tp.iter_chunk_quote_analyses(chunks, earlier_reading=older or False, **options), strict=True):
                    part, label = tp.quote_regions_decision(mode, chunk, analysis, True, True, auto_quote_roles=True, model_system=False)
                    part = part or [dict(row, type=row["type"]) for row in _get_reply(chunk)]
                    rows, counts, labels = [*rows, *part], [*counts, len(part)], [*labels, label or "clean"]
            if pick.random() < .3:
                labels[pick.randrange(len(labels))] = pick.choice(["narrated_as_is", "resumed", "clean"])
            saves.append((chunks, mode, rows, counts, labels))
            at = pick.randrange(len(rows))
            change = pick.choice([{"source_label": "Rin"}, {"source_label": None}, {"text": rows[at]["text"] + " Rin"},
                                  {"type": "NARRATOR" if rows[at]["type"] == "SPOKEN" else "SPOKEN"}])
            damaged.append((chunks, mode, [dict(row, **change) if i == at else row for i, row in enumerate(rows)], counts, labels))
        with _older_labels():
            older_answers, older_damaged = get_answers(saves), get_answers(damaged)
        with mock.patch.object(prefix, "_iter_older_name_choices", return_value=()):
            now_answers, now_damaged = get_answers(saves), get_answers(damaged)
        helped = 0
        for kind, cases, older, now in (("genuine", saves, older_answers, now_answers), ("damaged", damaged, older_damaged, now_damaged)):
            for case, answers, before, alone in zip(cases, get_answers(cases), older, now, strict=True):
                with self.subTest(kind=kind, case=case):
                    # Neither version refuses what it took, and the two together take nothing that both refuse.
                    self.assertEqual({name: before[name] or alone[name] for name in before}, answers)
                helped += sum(before[name] and not alone[name] for name in before)
        self.assertGreater(helped, 60)

    def test_the_cuts_of_a_saved_book_do_not_depend_on_a_doubtful_name(self):
        line = FALSE_NAMES[0][0]
        book = "\n\n".join([f"Mara walked on past gate {n} and the lamps burned low there for a long while." for n in range(9)] + [line] + [
            f"The watch counted lamp {n} on the wall and went on along the quay." for n in range(9)])
        chunk = f"Mara left.\n\n{line}"
        asked = next(iter(tp.iter_chunk_quote_analyses([chunk])))
        limits = [limit for limit in range(4000, 12000, 250)]

        def get_cuts(limit):
            try:
                return [record["text"] for record in tp.get_segment_chunk_records(
                    book, 600, replace(TIGHT, max_input_tokens=limit), relocate_source_cuts=True)]
            except tp.TokenBudgetError:
                return None

        def get_asked(mode):
            """The length of a chunk counts where the reading for the cuts leaves it to the model."""
            policy = tp.get_segment_auto_quote_policy(_get_params(mode))
            return {(*plan, chunk): tp.quote_regions_decision(mode, chunk, analysis)[0] is None for plan in plans for chunk, analysis in zip(
                plan, tp.iter_chunk_quote_analyses(plan, auto_quote_roles=policy, earlier_reading=True), strict=True)}

        plans = [["\n\n".join(filter(None, pair))] for pair in itertools.product(("", *LINES), LINES)]
        # The last one was no name before #4696 either.
        plans += [["Side Story: “The Lamp That", "Mara left."], [f'{HUH}\n\nMoreover: "Nobody leaves until', "Mara left."],
                  ["Nevertheless: “The lamps go out at ten.” She sat down."]]
        cuts, asked_now = [get_cuts(limit) for limit in limits], {mode: get_asked(mode) for mode in ("auto", "lexical")}
        with _older_labels():
            self.assertEqual([get_cuts(limit) for limit in limits], cuts)
            asked_before = {mode: get_asked(mode) for mode in asked_now}
        self.assertTrue(any(cuts))
        self.assertEqual(asked_before["auto"], asked_now["auto"])
        # Lexical does not ask about a chunk that is only such a name and its speech. Its length counted before.
        self.assertEqual([], [plan for plan, was_asked in asked_before["lexical"].items() if was_asked != asked_now["lexical"][plan]
                              and not (was_asked and plan[-1] in (*LINES, "Side Story: “The Lamp That"))])
        # The model cannot be asked about a chunk that is too long for its request, so the marks settle it, without the name.
        from sylphiette_segment_step import _get_unasked_marks_split
        self.assertEqual([], _get_unasked_marks_split(chunk, asked, replace(TIGHT, max_input_tokens=32000)))
        self.assertEqual([("NARRATOR", "Mara left.\n\nSide Story:", None), ("SPOKEN", "The Lamp That Wept!", None)], [
            (row["type"], row["text"], row.get("source_label"))
            for row in _get_unasked_marks_split(chunk, asked, replace(TIGHT, max_input_tokens=300))])

    def test_a_save_goes_on_with_the_rows_of_this_version_and_a_skipped_chunk(self):
        for lead, speech, rest in (THOUGHTS[0], PROSE[0], PROSE[2], PROSE[-1]):
            chunk = _get_plans(lead, speech, rest)["one"][0]
            chunks = [chunk, chunk + "\n\nMara left.", "The watch walked on.\n\nMIRA: “Go home.”"]
            for mode in MODES:
                with _older_labels():
                    older = _get_save(chunks[:1], mode)
                rows, counts, labels = (
                    [*before, *now] for before, now in zip(older, _get_save(chunks[1:], mode), strict=True))
                self.assertEqual(2, sum(bool(row.get("source_label")) for row in rows))
                for last in (labels[-1], "narrated_as_is"):
                    with self.subTest(lead=lead, mode=mode, last=last):
                        checks = _get_resume_checks(chunks, mode, rows, counts, [*labels[:-1], last])
                        self.assertEqual((True, True), (checks["counted"], checks["recovery"]))

    def test_a_false_name_beside_a_quotation_that_was_read_differently_resumes(self):
        # Before #2928 the marks settled the motto in Auto. In Lexical the model failed, so the run kept the marks' split.
        motto = ["His motto was “work, and wait” all year.\n\nHuh? “I left it here.”\n\nThe rain had stopped."]
        word = ["The word “lamp” was on the wall.\n\nHuh? “I left it here.”\n\nThe rain had stopped. “Stay out until dawn."]
        for mode, label, chunks, first, last in (
                ("auto", "quote_presegmented", motto, [_narration("His motto was"), _speech("work, and wait"), _narration("all year.")],
                 [_narration("The rain had stopped.")]),
                ("lexical", "quote_continuation_fallback", word,
                 [_narration("The word"), _speech("lamp"), _narration("was on the wall.")],
                 [_narration("The rain had stopped."), _speech("Stay out until dawn.")])):
            for name, resumes in (("Huh?", True), ("Rin", False)):
                rows = [*first, _speech("I left it here.", name), *last]
                with self.subTest(mode=mode, name=name):
                    checks = _get_resume_checks(chunks, mode, rows, [len(rows)], [label])
                    self.assertEqual((resumes, resumes), (checks["counted"], checks["recovery"]))

    def test_a_speech_that_stands_twice_in_a_chunk_resumes(self):
        # Only the first title stands beside another turn, so only that one still has a name.
        line, far = FALSE_NAMES[0][0], "The lamps burned low along the narrow street. " * 16
        near = f"MIRA: “Go.”\n\n{line}\n\n{far}\n\n{line}"
        cut = f"Tomas:\n\n“Nobody leaves until\n\nMoreover: \"Nobody leaves until\n\n{line}\n\n[Side Story]: “The Lamp That Wept!”"
        for mode in ("auto", "lexical", "quotes"):
            with self.subTest(mode=mode), _older_labels():
                rows, counts, labels = _get_save([near], mode)
                self.assertEqual(["MIRA", "Side Story", "Side Story"], [row["source_label"] for row in rows if "source_label" in row])
            with self.subTest(mode=mode):
                checks = _get_resume_checks([near], mode, rows, counts, labels)
                self.assertEqual({check: True for check in checks}, checks)
        with _older_labels():
            older = _get_save([FALSE_NAMES[1][0]], "quotes")
        rows, counts, labels = ([*before, *now] for before, now in zip(older, _get_save([cut], "quotes"), strict=True))
        checks = _get_resume_checks([FALSE_NAMES[1][0], cut], "quotes", rows, counts, labels)
        self.assertEqual((True, True), (checks["counted"], checks["recovery"]))

    def test_a_save_that_lost_the_name_is_refused_without_labels(self):
        # The marks settled this chunk in the older version, so no reply can have left the name out.
        rest = "The watch walked on past the gate, and Mara did not follow them along the narrow street beside the river until dawn."
        for lead in ("Huh? ", "So: ", "Moreover—", "Coroner: "):
            chunk = f"{lead}“{LONG_SPEECH}”\n\n{rest}"
            for name, resumes in ((lead.strip(" :"), True), (None, False)):
                for mode in ("auto", "lexical", "quotes"):
                    with self.subTest(lead=lead, mode=mode, name=name):
                        checks = _get_resume_checks(
                            [chunk], mode, [_speech(LONG_SPEECH, name), _narration(rest)], [2], ["quote_presegmented"])
                        self.assertEqual({check: resumes for check in checks}, checks)

    def test_a_narrated_name_does_not_turn_into_a_speech(self):
        chunks = ["??? “Who is there?”\n\nMoreover—“We go on.”", "Q: Tomas: “Go on.”"]
        with _older_labels():
            older = _get_save(chunks[:1], "quotes")
        rows, counts, labels = ([*before, *now] for before, now in zip(older, _get_save(chunks[1:], "quotes"), strict=True))
        self.assertEqual(_narration("Q: Tomas:"), rows[2])
        for kind in ("NARRATOR", "SPOKEN"):
            with self.subTest(kind=kind):
                checks = _get_resume_checks(chunks, "quotes", [*rows[:2], dict(rows[2], type=kind), rows[3]], counts, labels)
                self.assertEqual((kind == "NARRATOR",) * 2, (checks["counted"], checks["recovery"]))

    def test_a_chunk_with_the_names_of_this_version_is_not_an_older_one(self):
        # This version's reading names `Side Story` here, because a real cue line follows. The one before took `Tomas` too.
        chunks = [f"Moreover—“{LONG_SPEECH}”", 'Side Story: “The Lamp That Wept!”\n\n"Ready?"" said Rin.\n\n'
                  "Tomas:\n\n“Nobody leaves this room until the bell rings.", "Mara left."]
        with _older_labels():
            older = _get_save(chunks, "quotes")
        now = _get_save(chunks, "quotes")
        self.assertEqual((["Moreover—", "Side Story", "Tomas"], ["Side Story"]), tuple(
            [row["source_label"] for row in rows if "source_label" in row] for rows, _, _ in (older, now)))
        for cut in range(4):
            parts = [[*before[:end], *after[start:]] for before, after, end, start in zip(
                older, now, (sum(older[1][:cut]), cut, cut), (sum(now[1][:cut]), cut, cut), strict=True)]
            with self.subTest(cut=cut):
                checks = _get_resume_checks(chunks, "quotes", *parts)
                self.assertEqual({name: True for name in checks}, checks)

    def test_rows_that_keep_each_name_resume_with_any_label(self):
        # An even older version asked the model where the marks settle both chunks, and a reply keeps `MIRA:` too.
        chunks = ["Huh? “I left it here.”\n\n“Come in.”", "Mara left.\n\nMIRA: “Go home.”"]
        rows = [_narration("Huh?"), _speech("I left it here."), _speech("Come in."),
                _narration("Mara left."), _narration("MIRA:"), _speech("Go home.")]
        for mode in ("auto", "lexical"):
            with _older_labels():
                self.assertEqual(["quote_presegmented"] * 2, _get_save(chunks, mode)[2])
            for labels in itertools.product(("clean", "quote_presegmented"), repeat=2):
                for saved, resumes in ((rows, True), ([dict(rows[0], text="Hush?"), *rows[1:]], False)):
                    with self.subTest(mode=mode, labels=labels, resumes=resumes):
                        checks = _get_resume_checks(chunks, mode, saved, [3, 3], list(labels))
                        self.assertEqual({name: resumes for name in checks}, checks)

    def test_a_reply_that_left_out_a_false_name_resumes(self):
        # The live gate lets one lost word go in a long speech, so no saved row tells of the name.
        for lead in ("Huh? ", "Finally: ", "Moreover—"):
            chunks = [BEFORE, f"{lead}“{LONG_SPEECH}”", "Mara left."]
            for mode in ("auto", "lexical", "llm"):
                params = _get_params(mode)
                with _older_labels():
                    analyses = list(tp.iter_chunk_quote_analyses(
                        chunks, auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
                    self.assertEqual([lead.strip(" :—")], [
                        row["source_label"].strip(" :—") for row in analyses[1]["regions"] if row.get("source_label")])
                    rows, counts, labels = _get_save(chunks, mode)
                    rows = [{"type": row["type"], "text": row["text"]} for row in rows]
                    reply = rows[counts[0]:counts[0] + counts[1]]
                    self.assertTrue(pq.get_segment_chunk_quality(chunks[1], reply, analyses[1], vars(params))["passed"])
                self.assertEqual("clean", labels[1])
                for saved, resumes in ((rows, True), ([*rows[:-2], dict(reply[0], text=LONG_SPEECH[:40]), rows[-1]], False)):
                    with self.subTest(lead=lead, mode=mode, resumes=resumes):
                        checks = _get_resume_checks(chunks, mode, saved, counts, labels)
                        checks.pop("exact")  # without run controls no version took such a reply
                        self.assertEqual({name: resumes for name in checks}, checks)

    def test_a_compact_reply_that_left_out_a_false_name_resumes(self):
        params = replace(_get_params("llm"), pass1_format="compact")

        def create(**request):
            units = [line for line in request["messages"][-1]["content"].splitlines() if re.match(r"N\d+: ", line)]
            rows = [{"n": n, "type": "SPOKEN" if "“" in unit else "NARRATOR"} for n, unit in enumerate(units, 1)]
            return SimpleNamespace(usage=None, choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(rows)), finish_reason="stop")])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        for lead in ("Side Story: ", "Finally: ", "Q: Tomas: ", "Quoth Tomas: "):
            chunk = f"{lead}“{LONG_SPEECH}” She turned the lamp down."
            with _older_labels(), contextlib.redirect_stdout(io.StringIO()):
                rows = compact_pass1.segment_chunk_compact(
                    client, "m", chunk, params, quote_analysis=next(iter(tp.iter_chunk_quote_analyses([chunk]))))
            damaged = [*rows[:-1], dict(rows[-1], text=rows[-1]["text"] + " Rin")]
            self.assertEqual([LONG_SPEECH, "She turned the lamp down."], [row["text"] for row in rows])
            for saved, resumes in ((rows, True), (damaged, False)):
                for counts in ([len(rows)], None):
                    with self.subTest(lead=lead, resumes=resumes, counts=counts):
                        self.assertEqual(resumes, pq.is_completed_prefix_matching(
                            saved, [chunk], 1, auto_quote_roles=tp.get_segment_auto_quote_policy(params), segment_controls=params,
                            quote_resolutions=[None], resolutions=["compact"], segment_chunk_counts=counts))

    def test_a_damaged_save_is_still_refused(self):
        for lead, speech, rest in (THOUGHTS[0], PROSE[0], PROSE[2], PROSE[-1]):
            chunks = _get_plans(lead, speech, rest)["edge"]
            for mode in MODES:
                with _older_labels():
                    rows, counts, labels = _get_save(chunks, mode)
                at = next(i for i, row in enumerate(rows) if row.get("source_label"))
                for change in ({"source_label": "Rin"}, {"source_label": None}, {"source_label": [lead]}, {"type": "NARRATOR"},
                               {"text": speech.split(" ", 1)[1]}, {"text": None}):
                    damaged = [dict(row, **change) if i == at else row for i, row in enumerate(rows)]
                    with self.subTest(lead=lead, mode=mode, change=change):
                        checks = _get_resume_checks(chunks, mode, damaged, counts, labels)
                        self.assertEqual({name: False for name in checks}, checks)

    def _save_a_failed_run(self, line, mode="auto", version=_older_labels, chunk_size=600):
        """A run that saved `line` in its first chunk and failed at the second one. An older run by default."""
        filler = "Then the watch walked on past the gate and the lamps burned low. " * 5
        source = (f"{_NON_CARRIED_OPEN[:380]}.\n\n{line}\n\n{filler}\n\nMIRA: “Go home.”" if chunk_size == 600 else
                  f"The rain had stopped by morning.\n\n{line}“{filler}\n\n“{filler}”\n\nMIRA: “Go home.”")
        with version():
            harness, _, path, checkpoint = _prepare_failed_chunk2(self, mode, source, chunk_size=chunk_size)
        return harness, path, checkpoint["segmented"]

    def _assert_run_goes_on(self, harness, path, saved, skip):
        if skip:
            response = harness.api("post", "/api/generate_script/skip", {"chunk": 2})
            self.assertEqual((200, True), (response.status_code, response.json().get("accepted")), response.text)
        response = harness.api("post", "/api/generate_script/retry", {})
        self.assertEqual(200, response.status_code, response.text)
        calls = []
        harness.worker(harness.scheduled[-1][4], _factory(_payloads(), fail=("attribute",), calls=calls), policy="fail")
        self.assertNotIn("segment", calls)
        resumed = tp.load_generation_delta_checkpoint(str(path))["segmented"]
        self.assertEqual([*saved, "MIRA"], [*resumed[:len(saved)], resumed[-1].get("source_label")])

    def test_retry_and_skip_go_on_from_a_failed_run_with_a_false_name(self):
        # Skip leaves rows of both versions behind, and the run goes on from them too.
        for mode, (line, label) in zip(("auto", "lexical", "auto"), FALSE_NAMES, strict=True):
            for skip in (False, True):
                with self.subTest(line=line, mode=mode, skip=skip):
                    harness, path, saved = self._save_a_failed_run(line, mode)
                    self.assertIn(label, [row.get("source_label") for row in saved])
                    self._assert_run_goes_on(harness, path, saved, skip)

    def test_retry_and_skip_go_on_where_the_chunk_edge_cuts_the_speech(self):
        for mode, (line, label) in zip(("auto", "lexical", "quotes"), (CUT_LEADS[0], CUT_LEADS[-1], CUT_LEADS[2]), strict=True):
            for skip in (False, True):
                with self.subTest(line=line, mode=mode, skip=skip):
                    harness, _, saved = self._save_a_failed_run(line, mode, chunk_size=500)
                    self.assertEqual([None, label], [row.get("source_label") for row in saved])
                    if skip:
                        response = harness.api("post", "/api/generate_script/skip", {"chunk": 2})
                        self.assertEqual(200, response.status_code, response.text)
                    response = harness.api("post", "/api/generate_script/retry", {})
                    self.assertEqual(200, response.status_code, response.text)

    def test_retry_and_skip_go_on_from_a_run_of_this_version(self):
        # `Nevertheless:` was no name before #4696 either, and a Lexical run with it could not go on after Skip.
        for mode, line in (("auto", FALSE_NAMES[0][0]), ("lexical", "Nevertheless: “The lamps go out at ten.”")):
            for skip in (False, True):
                with self.subTest(line=line, mode=mode, skip=skip):
                    harness, path, saved = self._save_a_failed_run(line, mode, contextlib.nullcontext)
                    self.assertFalse(any(row.get("source_label") for row in saved))
                    self._assert_run_goes_on(harness, path, saved, skip)

    def test_the_rows_of_a_skipped_chunk_are_the_split_of_the_marks(self):
        chunks = ["Mara counted the lanterns.\n\nSide Story: “The Lamp That Wept!”", "The watch walked on.\n\nMIRA: “Go home.”"]
        rows, counts, labels = _get_save(chunks, "lexical")
        self.assertEqual(["clean", "quote_presegmented"], labels)
        for change in ({}, {"source_label": "Rin"}, {"source_label": None}, {"type": "NARRATOR"}, {"text": "Go"}):
            with self.subTest(change=change):
                checks = _get_resume_checks(
                    chunks, "lexical", [*rows[:-1], dict(rows[-1], **change)], counts, ["clean", "narrated_as_is"])
                self.assertEqual((not change,) * 2, (checks["counted"], checks["recovery"]))
        # An even older split under this label passes the check for a reply, as before.
        chunk = ("He was the so-called “king, of lamps” there.\nThe coast:\n\n「Go home」 Tomas Vell (Threat: High)\n"
                 "Tomas? 「The lamps go out at ten.」 — the coast north of the river.\n‘Go home,’ said Rin. ‘It’s late.’")
        rows = [_narration("He was the so-called"), _speech("king, of lamps"), _narration("there.\nThe coast:"), _speech("Go home"),
                _narration("Tomas Vell (Threat: High)\nTomas?"), _speech("The lamps go out at ten."),
                _narration("— the coast north of the river."), _speech("Go home,"), _narration("said Rin. ‘It’s late.’")]
        params = replace(_get_params("lexical"), unquoted_must_be_narrator=False)
        with mock.patch("tests.test_issue_4693_4695_4696_source_labels._get_params", return_value=params):
            checks = _get_resume_checks([chunk], "lexical", rows, [9], ["narrated_as_is"])
        self.assertEqual((True, True), (checks["counted"], checks["recovery"]))

    def test_retry_and_skip_refuse_a_damaged_run_with_a_false_name(self):
        line, label = FALSE_NAMES[0]
        for change in ({"source_label": "Rin"}, {"source_label": None}, {"type": "NARRATOR"}, {"text": "The Lamp"}):
            harness, path, saved = self._save_a_failed_run(line)
            at = next(i for i, row in enumerate(saved) if row.get("source_label") == label)
            checkpoint = json.loads(path.read_text(encoding="utf-8"))
            checkpoint["segmented"][at].update(change)
            path.write_text(json.dumps(checkpoint), encoding="utf-8")
            for route, payload in (("retry", {}), ("skip", {"chunk": 2})):
                with self.subTest(change=change, route=route):
                    response = harness.api("post", f"/api/generate_script/{route}", payload)
                    self.assertEqual(409, response.status_code, response.text)

    def test_the_older_reading_is_never_the_reading_of_a_new_run(self):
        for lead, speech, rest in THOUGHTS + PROSE:
            chunk = _get_plans(lead, speech, rest)["one"][0]
            with self.subTest(lead=lead, rest=rest):
                self.assertFalse(any(row.get("source_label") for row in pq.split_outer_quote_regions(chunk)))


if __name__ == "__main__":
    unittest.main()
