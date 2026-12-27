"""#2700: Skip must not save a quote split the quote decision cannot vouch for.

`POST /api/generate_script/skip` saves a failed chunk split at its quote marks.
When the chunk holds single-quoted speech the analysis did not adopt, or a
single-quote range it could not resolve, Auto and lexical abstain and "quotes"
mode keeps the split `quote_forced`. Skip saved that split anyway: on the #2700
source the narration became SPOKEN and the next speech NARRATOR, with HTTP 200.
Skip now refuses with a finding and leaves the failed checkpoint as it was,
whatever the quote controls say. A chunk that opens inside a quotation is read
with the depth the run carried into it, or refused when there is none.
All text is synthetic.
"""
import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from pass_quality import analyze_outer_quote_regions
from routers import script
from three_pass_generate import (is_marks_split_unvouched, is_single_quote_split_unvouched,
                                 quote_regions_decision, three_pass_checkpoint_path)
from tests import test_recovery_validation_matrix as matrix
from tests.test_recovery_validation_matrix import _Harness, _config, _factory
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY

HEAD = "‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces."
ISSUE_SOURCE = HEAD + " Mara yelled ‘Run!’ and left."
# The chunk opens inside a quotation that no earlier chunk opened, so the marks
# drop its closer and call the speech before it narration.
OPEN_CONTINUATION = "and that was all,” she said. He left."
REFUSAL = [{"code": "unvouched_quote_split", "entry_number": 1,
            "message": "The quote marks do not settle which text is speech."}]
QUOTE_CONTROLS = ("three_pass_quoted_must_be_spoken", "three_pass_unquoted_must_be_narrator")
# The quote gate runs before Skip's own check. Where the marks do not settle
# which `s’` closes the speech, the gate refuses the marks' split first (#2852).
UNRESOLVED_REFUSAL = [{"code": "mixed_quote_region", "entry_number": 1, "rule": "unresolved_single_boundary",
                       "message": "The source does not establish where the single-quoted speech ends."}]
UNVOUCHED_SOURCES = {
    "2569 clipped": HEAD + " She said the password ‘Silver birch’ from the old manual",
    "2569 completed": HEAD + " She said the password ‘Silver birch’ from the old manual.",
    # Only `uncertain_single_quoted_speech` is set: no sibling speech is left out.
    "uncertain only": "‘Yes’ she said, raising 'Exhibit «Q»' to the jurors’ faces. Mara left.",
    # Only `unadopted_single_quote_spans` is set: `‘Then go,’` would be NARRATOR.
    "unadopted only": "‘He said “run”,’ she said. ‘Then go,’ he said.",
    "open continuation": OPEN_CONTINUATION,
    # #2709: the walkers record a mark whose two readings both fit.
    "2709 exhibit": "‘Yes’ she said, holding up ‘Exhibit «Q»’ to the jurors’ faces. Mara left.",
    "2709 elision": "‘He said “run” an’ went ’ome,’ she said.",
    # #2709 review: an elision before the nested quote, and the no-comma form.
    "2709 elision before the nested quote": "‘He was shoutin’ “Fire!” all night,’ she said.",
    "2709 elision, no comma": "‘He said “run” an’ went ’ome’ she said.",
    # #2709 review 2: one, two and three elisions before the nested quote,
    # with and without a comma before the real closer.
    "2709 one elision, no comma": "‘I was goin’ “home” then’ she said.",
    "2709 two elisions": "‘I was goin’ an’ “home” he said,’ she said.",
    "2709 two elisions, no comma": "‘I was goin’ an’ “home” he said’ she said.",
    "2709 three elisions": "‘We was comin’ an’ singin’ “Jerusalem”,’ she said.",
    "2709 three elisions, no comma": "‘We was comin’ an’ singin’ “Jerusalem” all night’ she said.",
    # #2708: the same doubt with a double-quoted speech outside the span.
    "2708": HEAD + " “Run!” Mara yelled.",
    # #2709 review 3: a term in narration before a later unlisted elision in
    # narration fits a British speech too, so Skip still refuses it.
    "2709 term in narration, later unlisted elision": (
        "Pap called it ‘courtin’. “Git,” he says, so I went on whittlin’."),
    # #2571: the chunk ends where a destination may be cut, even when it ends
    # the book, so the display does not settle the later speech.
    "2571a clipped": HEAD + " Mara yelled ‘Run!’ (her sole warning) and dashed past the Rev.",
    "2571b clipped": HEAD + " Mara yelled ‘Run!’ (her sole warning) and ran across the flooded.",
    # #2852 review: words after a lead-in can be a title, whatever they end
    # on, so they settle nothing.
    "lead-in title": HEAD + " The clerk said ‘Hamlet’ was sold out and left.",
    "lead-in title ending ?": HEAD + " Mara said ‘Who Goes There?’ was sold out.",
    "lead-in title ending ,": HEAD + " Mara said ‘Hamlet,’ the play, was sold out.",
    "lead-in title ending !": HEAD + " Mara said ‘Oklahoma!’ was sold out.",
    # Owner decision 2026-12-11: so a lead-in speech settles nothing either.
    # Round 2 saved these rows (#2700 and the #2571 completed controls); main
    # and this branch refuse them.
    "2700": ISSUE_SOURCE,
    "2571a completed": HEAD + " Mara yelled ‘Run!’ (her sole warning) and dashed past the Rev. Green.",
    "2571b completed": HEAD + " Mara yelled ‘Run!’ (her sole warning) and ran across the flooded road.",
    # #2852 known limit: a truthful nested speech that ends on a plural `s’`.
    "nested speech ending s’": "‘We fixed the Smiths’ fence and shouted “Done!” for the Joneses’ she said. Mara left.",
}
# The sources whose possessive-shaped closer the marks do not settle (#2852).
UNRESOLVED_SOURCES = frozenset({"2569 clipped", "2569 completed", "uncertain only", "2709 exhibit",
                                "2571a clipped", "2571b clipped", "lead-in title", "lead-in title ending ?",
                                "lead-in title ending ,", "lead-in title ending !", "2700", "2571a completed",
                                "2571b completed", "nested speech ending s’",
                                # #2903: the span the analysis did not adopt opens the
                                # sentence and its closer is unsettled too.
                                "2708"})

# Correct Skips main saves; the rows are main's. Titles, nicknames, scare
# quotes, elisions and dialect in double-quote dialogue, and nested speech
# whose other single marks are elisions or a second nested speech.
CORRECT_SKIPS = {
    "balanced double quotes": (
        "“Come here,” she said. He waited by the door. “Now,” she added.",
        [("SPOKEN", "Come here,"), ("NARRATOR", "she said. He waited by the door."),
         ("SPOKEN", "Now,"), ("NARRATOR", "she added.")]),
    # Forced but right: the gate pins this exact displayed-object partition.
    "displayed exhibit": (
        HEAD, [("SPOKEN", "Yes"),
               ("NARRATOR", "she said, holding up 'Exhibit «Q»' to the jurors’ faces.")]),
    # #2852: a later speech that its own closing tag follows. A speech after a
    # lead-in tag is refused (`UNVOUCHED_SOURCES`, owner decision 2026-12-11).
    "speech tagged after": (HEAD + " ‘Run!’ Mara shouted.", [
        ("SPOKEN", "Yes"), ("NARRATOR", "she said, holding up 'Exhibit «Q»' to the jurors’ faces."),
        ("SPOKEN", "Run!"), ("NARRATOR", "Mara shouted.")]),
    "dq+title narr": (
        "“Come here,” she said. Later she read ‘Hamlet’ aloud to him.",
        [("SPOKEN", "Come here,"),
         ("NARRATOR", "she said. Later she read ‘Hamlet’ aloud to him.")]),
    "dq+title in speech": (
        "“Have you read ‘Hamlet’?” she asked. He shook his head.",
        [("SPOKEN", "Have you read ‘Hamlet’?"),
         ("NARRATOR", "she asked. He shook his head.")]),
    "dq+nickname narr": (
        "“Hello,” said Tom, whom everyone called ‘Bricks’ at school.",
        [("SPOKEN", "Hello,"),
         ("NARRATOR", "said Tom, whom everyone called ‘Bricks’ at school.")]),
    "dq+scare in speech": (
        "“Your ‘friend’ called again,” she said. He sighed.",
        [("SPOKEN", "Your ‘friend’ called again,"),
         ("NARRATOR", "she said. He sighed.")]),
    "dq+elision em": (
        "“Get ’em out,” he said. They left at once.",
        [("SPOKEN", "Get ’em out,"),
         ("NARRATOR", "he said. They left at once.")]),
    "dq+tis": (
        "“’Tis late,” she said. He nodded.",
        [("SPOKEN", "’Tis late,"),
         ("NARRATOR", "she said. He nodded.")]),
    "dq+rocknroll narr": (
        "“Play it,” he said. The band played rock ’n’ roll all night.",
        [("SPOKEN", "Play it,"),
         ("NARRATOR", "he said. The band played rock ’n’ roll all night.")]),
    "dq+dialect speech": (
        "“I ’ad me tea an’ went ’ome,” said the old man. Nobody answered.",
        [("SPOKEN", "I ’ad me tea an’ went ’ome,"),
         ("NARRATOR", "said the old man. Nobody answered.")]),
    "dq with sq inner speech": (
        "“He told me ‘run’ and I ran,” said Anna. Ben left.",
        [("SPOKEN", "He told me ‘run’ and I ran,"),
         ("NARRATOR", "said Anna. Ben left.")]),
    "nest+elision em narr": (
        "‘He said “run” and left,’ she said. He got ’em out at once.",
        [("SPOKEN", "He said run and left,"),
         ("NARRATOR", "she said. He got ’em out at once.")]),
    "nest+dialect narr": (
        "‘He said “run” and left,’ she said. Ol’ Tom went ’ome.",
        [("SPOKEN", "He said run and left,"),
         ("NARRATOR", "she said. Ol’ Tom went ’ome.")]),
    "nest+possessive pl narr": (
        "‘He said “run” and left,’ she said. The boys’ bikes were gone.",
        [("SPOKEN", "He said run and left,"),
         ("NARRATOR", "she said. The boys’ bikes were gone.")]),
    "nest+title in speech": (
        "‘He said “run” after reading ‘Hamlet’,’ she said.",
        [("SPOKEN", "He said run after reading ‘Hamlet’,"),
         ("NARRATOR", "she said.")]),
    "nest+elision in speech": (
        "‘He said “run” and got ’em out,’ she said.",
        [("SPOKEN", "He said run and got ’em out,"),
         ("NARRATOR", "she said.")]),
    # #2709 controls: the walkers settle these, so no doubt is recorded.
    "nest+closed quotation": (
        "‘The dogs’ ‘game “fetch”’ is fun,’ she said.",
        [("SPOKEN", "The dogs’ ‘game fetch’ is fun,"), ("NARRATOR", "she said.")]),
    "nest+pairless label after a possessive": (
        "‘We heard “fetch” in the dogs’ ‘game’ at the players’ park,’ she said.",
        [("SPOKEN", "We heard fetch in the dogs’ ‘game’ at the players’ park,"),
         ("NARRATOR", "she said.")]),
    "nest+possessive after a name": (
        "‘He said “run” and Tom’ she said, and the boys’ bikes were gone.",
        [("SPOKEN", "He said run and Tom"),
         ("NARRATOR", "she said, and the boys’ bikes were gone.")]),
    # #2709 review 2: a double-quoted book keeps its analysis. `cabin’` closes
    # its term, and the elision reading of `courtin’` cannot end inside the
    # double-quoted speech that holds the later `goin’`.
    "dq+term in -in, later elision": (
        "He had always called the shed ‘the cabin’. “Come in,” he said. "
        "“I was just goin’ to make tea.”",
        [("NARRATOR", "He had always called the shed ‘the cabin’."), ("SPOKEN", "Come in,"),
         ("NARRATOR", "he said."), ("SPOKEN", "I was just goin’ to make tea.")]),
    "dq+elided term, later elision": (
        "Ma called it ‘courtin’. “Come in,” he said. “I was just goin’ to make tea.”",
        [("NARRATOR", "Ma called it ‘courtin’."), ("SPOKEN", "Come in,"),
         ("NARRATOR", "he said."), ("SPOKEN", "I was just goin’ to make tea.")]),
    # #2709 review 3: the elision reading of a term inside a speech cannot
    # cross that speech's closer, and a function word (`ol’`) is never the
    # closer of a British reading.
    "dq+elided term inside a speech, later ol’": (
        "“They call it ‘courtin’,” Ma said. “Fine,” said the ol’ man.",
        [("SPOKEN", "They call it ‘courtin’,"), ("NARRATOR", "Ma said."),
         ("SPOKEN", "Fine,"), ("NARRATOR", "said the ol’ man.")]),
    "dq+elided term inside a speech, straight quotes": (
        "\"They call it 'courtin',\" Ma said. \"Fine,\" said the ol' man.",
        [("SPOKEN", "They call it 'courtin',"), ("NARRATOR", "Ma said."),
         ("SPOKEN", "Fine,"), ("NARRATOR", "said the ol' man.")]),
    # #2709 review 4: a straight speech glued to the narration before it
    # encloses its term, and a third-level quote leaves the speech that holds
    # the term open.
    "dq+elided term inside a straight speech after a dash": (
        "Ma turned—\"They call it 'courtin',\" she said. \"Fine,\" Pa said, still whittlin'.",
        [("NARRATOR", "Ma turned—"), ("SPOKEN", "They call it 'courtin',"),
         ("NARRATOR", "she said."), ("SPOKEN", "Fine,"),
         ("NARRATOR", "Pa said, still whittlin'.")]),
    "dq+three levels, elided term": (
        "“Ma told me, ‘Your Pa said “git” an’ I got,’ an’ that was that,” Jem said. "
        "Pa kept whittlin’.",
        [("SPOKEN", "Ma told me, ‘Your Pa said git an’ I got,’ an’ that was that,"),
         ("NARRATOR", "Jem said. Pa kept whittlin’.")]),
    "dq+term holding an’, later ol’": (
        "She ordered ‘fish an’ chips’ and said “thanks” to the ol’ man.",
        [("NARRATOR", "She ordered ‘fish an’ chips’ and said"), ("SPOKEN", "thanks"),
         ("NARRATOR", "to the ol’ man.")]),
    "dq+term ending O’, later ol’": (
        "The hymn began ‘Abide with me, O’ and stopped. “Sing,” she said to the ol’ dog.",
        [("NARRATOR", "The hymn began ‘Abide with me, O’ and stopped."), ("SPOKEN", "Sing,"),
         ("NARRATOR", "she said to the ol’ dog.")]),
    "dq+elided term, comma, later ol’": (
        "He wrote ‘courtin’, then said “go” to the ol’ man.",
        [("NARRATOR", "He wrote ‘courtin’, then said"), ("SPOKEN", "go"),
         ("NARRATOR", "to the ol’ man.")]),
    "nest+speech ending in -in": (
        "‘They said “stay” in the cabin’, Tom said, an’ left.",
        [("SPOKEN", "They said stay in the cabin"), ("NARRATOR", ", Tom said, an’ left.")]),
    "nest x2": (
        "‘He said “run” and left,’ she said. ‘She said “stop” too,’ he said.",
        [("SPOKEN", "He said run and left,"),
         ("NARRATOR", "she said."),
         ("SPOKEN", "She said stop too,"),
         ("NARRATOR", "he said.")]),
}


class SkipUnvouchedSplitTests(unittest.TestCase):
    def _failed_segment(self, source, *, off=(), chunk_size=None, fail_unless=None, is_auto=False):
        """Fail Pass 1 through the worker. `fail_unless`: only a segment
        request holding that text is answered; every other chunk fails."""
        case = {"case": "issue-2700", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        config = _config(force_segment_llm=not is_auto, custom_chunk=chunk_size)
        for control in off:
            config["generation"][control] = False
        harness = _Harness(case, config=config, source_text=source)
        self.addCleanup(harness.close)
        command, *_ = harness.admit()
        if fail_unless is None:
            factory = _factory({}, fail=("segment", "attribute", "instruct"))
        else:
            real_pick = matrix._pick

            def pick(tag, payloads, fail, calls, text=""):
                if tag == "segment" and fail_unless not in text:
                    raise RuntimeError("deterministic failure: segment")
                return real_pick(tag, payloads, fail, calls, text)
            factory = _factory({}, fail=("attribute", "instruct"))
            patcher = patch.object(matrix, "_pick", side_effect=pick)
            patcher.start()
            self.addCleanup(patcher.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            harness.worker(command, factory, policy="fail")
        path = Path(three_pass_checkpoint_path(str(harness.script_path)))
        checkpoint = json.loads(path.read_text())
        self.assertEqual("segment", checkpoint["failed"]["pass"])
        if fail_unless is None:
            self.assertEqual(source, checkpoint["failed"]["source"])
        return harness, path, checkpoint

    def _skip(self, harness, checkpoint):
        return harness.api("post", "/api/generate_script/skip",
                           {"chunk": checkpoint["failed"]["chunk"]})

    def _assert_refused(self, harness, path, checkpoint, findings=REFUSAL):
        token = script.get_script_recovery_token(checkpoint)
        before = harness.snapshot()
        response = self._skip(harness, checkpoint)
        self.assertEqual(422, response.status_code, response.text)
        detail = response.json()["detail"]
        self.assertIn("paste a segmentation by hand", detail["message"])
        self.assertEqual(findings, detail["findings"])
        after = json.loads(path.read_text())
        self.assertEqual(before, harness.snapshot())
        self.assertEqual(token, script.get_script_recovery_token(after))
        self.assertEqual("segment_failed", after["stage"])
        self.assertEqual(checkpoint.get("chunks_done", 0), after.get("chunks_done", 0))
        self.assertEqual(checkpoint.get("segmented") or [], after.get("segmented") or [])
        info = harness.api("get", "/api/generate_script/recovery/detail").json()
        self.assertTrue(info.get("recoverable"), info)

    def _assert_saved(self, harness, path, checkpoint, rows):
        response = self._skip(harness, checkpoint)
        self.assertEqual(200, response.status_code, response.text)
        after = json.loads(path.read_text())
        saved = after["segmented"][len(checkpoint.get("segmented") or []):]
        self.assertEqual([{"type": kind, "text": text} for kind, text in rows], saved)
        self.assertEqual(checkpoint["failed"]["chunk"], after["chunks_done"])
        self.assertIsNone(after["failed"])

    def test_skip_refuses_an_unvouched_split_and_keeps_the_checkpoint(self):
        for label, source in UNVOUCHED_SOURCES.items():
            with self.subTest(source=label):
                self._assert_refused(*self._failed_segment(source), findings=(
                    UNRESOLVED_REFUSAL if label in UNRESOLVED_SOURCES else REFUSAL))

    def test_skip_refuses_an_end_that_a_plural_possessive_can_be(self):
        # In a British book `boys’` and a closer look the same, so only a reply can say where this speech ends.
        story = "\n\n".join(f"‘The boat is {word},’ said Mara." for word in ("late", "old", "dry", "full", "gone", "here"))
        self._assert_refused(*self._failed_segment(f"{story}\n\n‘Go to the boys’ boat, said Idris. The rain went on.", is_auto=True))
        # A rule calls the motto narration, and the marks alone make it speech. The same book in American marks refuses too.
        self._assert_refused(*self._failed_segment(f"{story}\n\nHe copied the motto ‘We never close.’ in paint.", is_auto=True))
        # Skip still saves a name in the book's marks, and a motto in marks that are no speech marks of the book.
        swedish = story.replace("‘", "”").replace("’", "”")
        for source, rows in (
                (f"{story}\n\nShe saw the ‘Tern’ and went home.",
                 [("NARRATOR", "said Mara.\n\nShe saw the"), ("SPOKEN", "Tern"), ("NARRATOR", "and went home.")]),
                (f"{swedish}\n\nHe copied the motto ‘We never close.’ in paint.",
                 [("NARRATOR", "said Mara.\n\nHe copied the motto ‘We never close.’ in paint.")])):
            with self.subTest(source=source):
                harness, path, checkpoint = self._failed_segment(source, is_auto=True)
                self.assertEqual(200, self._skip(harness, checkpoint).status_code)
                saved = json.loads(path.read_text())["segmented"][-len(rows):]
                self.assertEqual(rows, [(row["type"], row["text"]) for row in saved])

    def test_a_quote_control_turned_off_does_not_license_the_split(self):
        # The controls set what the model's rows are checked against; they do
        # not make the marks' split right. Each control alone, then both.
        for off in ((QUOTE_CONTROLS[0],), (QUOTE_CONTROLS[1],), QUOTE_CONTROLS):
            for label in ("2569 clipped", "uncertain only", "unadopted only", "open continuation"):
                with self.subTest(off=off, source=label):
                    self._assert_refused(*self._failed_segment(UNVOUCHED_SOURCES[label], off=off))

    def test_a_chunk_entered_inside_a_quotation_keeps_the_carried_depth(self):
        # Chunk 2 of 3 ends inside speech. A cut can consume a paragraph
        # break, so only a repeated opener vouches for Skip on chunk 3.
        left = ("He looked up from the table. “I went to the market and the docks and the bakery "
                + "and the mill by the river " * 18)
        tail = "” she said. He left the room."
        for mark, speech in (("", "and the mill by the river " * 4 + "and the church, and that was all,"),
                             ("“", "And the church, and that was all,")):
            for off in ((QUOTE_CONTROLS[0],), (QUOTE_CONTROLS[1],)):
                with self.subTest(mark=mark, off=off):
                    source = (left.rstrip() + "\n\n" if mark else left) + mark + speech + tail
                    harness, path, checkpoint = self._failed_segment(
                        source, off=off, chunk_size=520, fail_unless="He looked up")
                    self.assertEqual(2, checkpoint["failed"]["chunk"])
                    self.assertEqual(200, self._skip(harness, checkpoint).status_code)
                    self.assertEqual(200, harness.api("post", "/api/generate_script/retry", {}).status_code)
                    with contextlib.redirect_stdout(io.StringIO()):
                        harness.worker(harness.scheduled[-1][4], _factory({}, fail=("attribute", "instruct")),
                                       policy="fail")
                    checkpoint = json.loads(path.read_text())
                    self.assertEqual(3, checkpoint["failed"]["chunk"])
                    self.assertEqual(mark + speech + tail, checkpoint["failed"]["source"])
                    rows = [("SPOKEN", speech), ("NARRATOR", "she said. He left the room.")]
                    if mark:
                        self._assert_saved(harness, path, checkpoint, rows)
                    else:
                        self._assert_refused(harness, path, checkpoint)
                        entries = [{"type": kind, "text": text} for kind, text in rows]
                        response = harness.api("post", "/api/generate_script/inject",
                                               {"chunk": 3, "entries": entries})
                        self.assertEqual(200, response.status_code, response.text)
                        self.assertEqual(entries, json.loads(path.read_text())["segmented"][-2:])

    def test_after_the_refusal_a_truthful_paste_is_still_accepted(self):
        # The refusal is Skip's alone: the chunk stays open for the user's own
        # segmentation, which the gate judges as before.
        source = UNVOUCHED_SOURCES["unadopted only"]
        harness, path, checkpoint = self._failed_segment(source)
        self.assertEqual(422, self._skip(harness, checkpoint).status_code)
        rows = [{"type": "SPOKEN", "text": "He said “run”,"},
                {"type": "NARRATOR", "text": "she said."},
                {"type": "SPOKEN", "text": "Then go,"},
                {"type": "NARRATOR", "text": "he said."}]
        response = harness.api("post", "/api/generate_script/inject",
                               {"chunk": checkpoint["failed"]["chunk"], "entries": rows})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(rows, json.loads(path.read_text())["segmented"])

    def test_the_refusal_follows_the_quote_decision(self):
        # One rule (Rule 15): Skip refuses exactly where "quotes" mode keeps
        # the marks' split `quote_forced` for a reason in the marks, and Auto
        # and lexical abstain.
        for label, source in UNVOUCHED_SOURCES.items():
            with self.subTest(source=label):
                analysis = analyze_outer_quote_regions(source)
                self.assertTrue(is_marks_split_unvouched(analysis))
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual((None, None), quote_regions_decision("auto", source, analysis))
                    self.assertEqual((None, None), quote_regions_decision("lexical", source, analysis))
                    _rows, resolution = quote_regions_decision("quotes", source, analysis)
                self.assertEqual("quote_forced", resolution)
        # The #2569 sources are refused for their single-quoted speech.
        self.assertTrue(is_single_quote_split_unvouched(
            analyze_outer_quote_regions(UNVOUCHED_SOURCES["2569 clipped"])))
        self.assertFalse(is_single_quote_split_unvouched(analyze_outer_quote_regions(OPEN_CONTINUATION)))

    def test_a_forced_split_the_marks_settle_is_not_refused(self):
        # "quotes" also forces a chunk that is one whole speech, but nothing
        # in its marks is dropped or unresolved, so Skip saves it.
        source = "“I will go now and never come back to this house.”"
        analysis = analyze_outer_quote_regions(source)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual("quote_forced", quote_regions_decision("quotes", source, analysis)[1])
        self.assertFalse(is_marks_split_unvouched(analysis))
        self._assert_saved(*self._failed_segment(source),
                           [("SPOKEN", "I will go now and never come back to this house.")])

    def test_correct_skips_are_saved_exactly_as_before(self):
        for label, (source, rows) in CORRECT_SKIPS.items():
            with self.subTest(source=label):
                self._assert_saved(*self._failed_segment(source), rows)

    def test_skip_saves_a_tagged_single_speech_beside_a_double_one(self):
        # The gate of the same run asks for this split (#3215), so Skip has to save it.
        self._assert_saved(*self._failed_segment("“Go,” he said. ‘Stop!’ Bob said."),
                           [("SPOKEN", "Go,"), ("NARRATOR", "he said."), ("SPOKEN", "Stop!"), ("NARRATOR", "Bob said.")])

    def test_skip_saves_the_settled_roles_after_a_carried_speech(self):
        # Auto settles the sign and the tagged single quotation there (#3787, #3215), so Skip has to save those roles.
        speech = "“" + ("Stay out of the barn until the rain stops and the horses are quiet again. " * 7).strip()
        start = "\n\n".join([("The gulls cried over the grey harbour. " * 12).strip(), speech, speech, "“And wait there,” she said. "])
        for tail, rows in (("The sign read “Closed”.", [("NARRATOR", "she said. The sign read “Closed”.")]),
                           ("‘Stop!’ Bob said.", [("NARRATOR", "she said."), ("SPOKEN", "Stop!"), ("NARRATOR", "Bob said.")]),
                           ("‘He heard “Go home,” she said.",
                            [("NARRATOR", "she said. ‘He heard"), ("SPOKEN", "Go home,"), ("NARRATOR", "she said.")]),
                           ("‘Twas late. “Go home,” he said.", [
                               ("NARRATOR", "she said. ‘Twas late."), ("SPOKEN", "Go home,"), ("NARRATOR", "he said.")])):
            with self.subTest(tail=tail), patch_family(THREE_PASS_FAMILY, "_get_marks_split", return_value=[]):
                harness, path, checkpoint = self._failed_segment(start + tail, chunk_size=620, fail_unless="gulls", is_auto=True)
                self.assertTrue(checkpoint["failed"]["source"].endswith(tail))
                self.assertEqual(200, self._skip(harness, checkpoint).status_code)
                saved = json.loads(path.read_text())["segmented"][-len(rows) - 1:]
                self.assertEqual([("SPOKEN", "And wait there,"), *rows], [(row["type"], row["text"]) for row in saved])

    def test_skip_saves_what_quotes_mode_certifies(self):
        # Where "quotes" mode certifies the marks' split, Skip saves it, and
        # where it does not, Skip refuses, so a fix to the analysis fixes both.
        # The first two were certified until #2709: the analysis closed the
        # single-quoted speech at a closer it read as a possessive, or at a
        # dialect elision. The walkers now record that doubt. Leftover, filed
        # separately: in the last every decision certifies the split the
        # dropped closer leaves, the same as a chunk whose marks give a boundary.
        for source, certified in (
                ("‘Yes’ she said, holding up ‘Exhibit «Q»’ to the jurors’ faces. Mara left.",
                 "quote_forced"),
                ("‘He said “run” an’ went ’ome,’ she said.", "quote_forced"),
                # A tag splits this chunk, but its stray closer still leaves a speech in narration (#3215).
                ("He was tired.” ‘Stop!’ Bob said. ‘Come here.’ The dog ran.", "quote_forced"),
                (OPEN_CONTINUATION + " “Go,” he said.", "quote_presegmented_repaired")):
            with self.subTest(source=source):
                analysis = analyze_outer_quote_regions(source)
                with contextlib.redirect_stdout(io.StringIO()):
                    rows, resolution = quote_regions_decision("quotes", source, analysis)
                self.assertEqual(certified, resolution)
                if resolution == "quote_forced":
                    self.assertTrue(is_marks_split_unvouched(analysis))
                    self._assert_refused(*self._failed_segment(source), findings=(
                        UNRESOLVED_REFUSAL if analysis.get("unresolved_single_boundary") else REFUSAL))
                else:
                    self.assertFalse(is_marks_split_unvouched(analysis))
                    self._assert_saved(*self._failed_segment(source),
                                       [(row["type"], row["text"]) for row in rows])

    def test_a_chunk_without_dialogue_keeps_its_gate_refusal(self):
        # Owner decision A on #3267 saves the original unmarked prose on Skip.
        # A word-final apostrophe keeps this no-regions refusal test meaningful.
        harness, path, checkpoint = self._failed_segment(
            "He waited by the door for an hour. Then he left the Smiths'.")
        token = script.get_script_recovery_token(checkpoint)
        response = self._skip(harness, checkpoint)
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(["missing_entries"],
                         [finding["code"] for finding in response.json()["detail"]["findings"]])
        self.assertEqual(token, script.get_script_recovery_token(json.loads(path.read_text())))


if __name__ == "__main__":
    unittest.main()
