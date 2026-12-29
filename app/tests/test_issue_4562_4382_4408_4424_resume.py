"""Step 1 resume keeps what an earlier build saved, and refuses roles that no build gave (#4562, #4382, #4408, #4424)."""
import itertools
import unittest

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

import compact_pass1 as cp1
import generate_script as gs
import pass_quality as pq
import roxy_checkpoint_prefix as cp
import three_pass_generate as tp
from routers import script
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile

MARKS = "quote_presegmented"


def _rows(*rows):
    kinds = {"S": "SPOKEN", "N": "NARRATOR", "Y": "SYSTEM"}
    return [dict(type=kinds[kind], text=text) for kind, text in rows]


def _title(text):
    return dict(type="NARRATOR", text=text, quote_role="LEXICAL_QUOTE")


def _params(mode, **settings):
    return gs.LLMGenParams(**{"segmentation": mode, "quoted_must_be_spoken": True, "unquoted_must_be_narrator": True, **settings})


def _checkpoint(batches, labels, counted=True):
    saved = dict(stage="segment", chunks_done=len(batches), segmented=[row for rows in batches for row in rows])
    if labels is not None:
        saved["resolutions"] = labels
    if counted:
        saved["segment_chunk_counts"] = [len(rows) for rows in batches]
    return saved


def _retries(chunks, saved, params):
    """Does Retry go on from `saved`? Only its own 409 answer counts as a refusal."""
    records = [{"text": chunk} for chunk in chunks]
    spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
    try:
        script._get_verified_checkpoint_cut(saved, records, spec)
    except HTTPException as error:
        if error.status_code != 409:
            raise
        return False
    return True


def _restarts(chunks, saved, params):
    """Does the native worker go on from `saved` where every chunk ends at a paragraph?"""
    records = [dict(text=chunk, continues_paragraph_to_next=False) for chunk in (*chunks, "The night was quiet.")]
    try:
        cut = tp.get_interrupted_checkpoint_cut(records, saved, vars(params))
    except ValueError as error:
        if "interrupted source prefix" not in str(error):
            raise
        return False
    assert cut is None, cut
    return True


def _passes_gate(chunk, rows, params):
    return tp.validate_segment_for_params(chunk, rows, params, tp.get_segment_analysis(chunk, params))["passed"]


def _flips(rows):
    for i, row in enumerate(rows):
        yield [*rows[:i], dict(row, type="NARRATOR" if row["type"] == "SPOKEN" else "SPOKEN"), *rows[i + 1:]]


def _drops(rows):
    """Lose the last word of each row that has more than one."""
    for i, row in enumerate(rows):
        if len(row["text"].split()) > 1:
            yield [*rows[:i], dict(row, text=row["text"].rsplit(None, 1)[0]), *rows[i + 1:]]


def _joins(rows):
    """Join each speech with the words of narration beside it, once in each role."""
    for i, (row, after) in enumerate(itertools.pairwise(rows)):
        if row["type"] != after["type"] and all(any(map(str.isalnum, r["text"])) for r in (row, after)):
            for kind in (row["type"], after["type"]):
                yield [*rows[:i], dict(type=kind, text=row["text"] + " " + after["text"]), *rows[i + 2:]]


class SystemRowResumeTests(unittest.TestCase):
    """#4382: a run whose model can label SYSTEM rows keeps the roles of the quote marks."""

    def test_speech_and_its_tag_keep_their_own_rows(self):
        cases = (("“Run now!” she shouted.", _rows(("S", "Run now!"), ("N", "she shouted."))),
                 ('"Stay," he said.', _rows(("S", "Stay,"), ("N", "he said."))),
                 ("[Level up!]\n\n“Run now!” she shouted.",
                  _rows(("Y", "[Level up!]"), ("S", "Run now!"), ("N", "she shouted."))))
        labels = (MARKS, "clean", "adaptive_split", "near_miss")
        for (chunk, rows), mode, system, label, counted in itertools.product(
                cases, ("auto", "lexical", "llm"), (True, False), labels, (True, False)):
            if rows[0]["type"] == "SYSTEM" and not system:
                continue
            params = _params(mode, model_system=system)
            with self.subTest(chunk=chunk, mode=mode, system=system, label=label, counted=counted):
                settled = tp.get_step1_quote_resolutions([chunk], vars(params), 1)[0]
                if settled == label or (settled is None and label != MARKS):
                    self.assertTrue(_retries([chunk], _checkpoint([rows], [label], counted), params))
                for edited in (*_flips(rows[-2:]), *_joins(rows[-2:])):
                    edited = rows[:-2] + edited
                    self.assertFalse(_passes_gate(chunk, edited, params), edited)
                    self.assertFalse(_retries([chunk], _checkpoint([edited], [label], counted), params), edited)

    def test_no_speech_takes_the_tag_beside_a_pause(self):
        # An earlier build could narrate a speech beside a pause (#3214), but the tag is never spoken.
        chunk, rows = "“…” she whispered. “Run now!”", _rows(("S", "…"), ("N", "she whispered."), ("S", "Run now!"))
        for mode, system, counted in itertools.product(("auto", "lexical", "llm"), (True, False), (True, False)):
            params = _params(mode, model_system=system)
            with self.subTest(mode=mode, system=system, counted=counted):
                self.assertTrue(_retries([chunk], _checkpoint([rows], ["clean" if mode == "llm" else MARKS], counted), params))
                for edited in (_rows(("S", "…"), ("S", "she whispered."), ("S", "Run now!")),
                               _rows(("S", "…"), ("S", "she whispered. Run now!"))):
                    for label in (MARKS, "clean", "near_miss"):
                        self.assertFalse(_retries([chunk], _checkpoint([edited], [label], counted), params), edited)

    def test_a_lexical_title_keeps_its_role(self):
        chunk, params = "It was named “Go!”\nPaul told her “Go home.” Then he left.", _params("lexical", model_system=True)
        rows = [*_rows(("N", "It was named")), _title("Go!"),
                *_rows(("N", "Paul told her"), ("S", "Go home."), ("N", "Then he left."))]
        spoken = [rows[0], *_rows(("S", "Go!")), *rows[2:]]
        for counted in (True, False):
            self.assertTrue(_retries([chunk], _checkpoint([rows], [MARKS], counted), params))
            self.assertFalse(_retries([chunk], _checkpoint([spoken], [MARKS], counted), params))

    def test_a_flipped_tag_is_refused_with_the_default_llm_controls(self):
        params = gs.LLMGenParams(segmentation="llm")
        chunk, rows = '"Stay," he said.', _rows(("S", "Stay,"), ("S", "he said."))
        self.assertFalse(_passes_gate(chunk, rows, params))
        for label, counted in itertools.product(("clean", "near_miss"), (True, False)):
            self.assertFalse(_retries([chunk], _checkpoint([rows], [label], counted), params))

    @given(marks=st.sampled_from(("“”", '""', "«»", "「」")), speech=st.sampled_from(("Run now!", "Stay,", "Is it over?", "…")),
           tag=st.sampled_from(("she shouted.", "he said. Then he left.", "Mira asked.")),
           lead=st.sampled_from(("", "It rained.", "[Level up!]")), mode=st.sampled_from(("auto", "lexical", "llm")),
           system=st.booleans(), label=st.sampled_from((MARKS, "clean", "near_miss")), counted=st.booleans())
    @example(marks="“”", speech="Run now!", tag="she shouted.", lead="", mode="auto", system=True, label=MARKS, counted=True)
    @example(marks="“”", speech="…", tag="she shouted.", lead="", mode="lexical", system=True, label="clean", counted=False)
    def test_resume_never_takes_a_role_that_the_live_gate_refuses(self, marks, speech, tag, lead, mode, system, label, counted):
        chunk = (lead + "\n\n" if lead else "") + f"{marks[0]}{speech}{marks[1]} {tag}"
        rows = _rows(*([("Y" if system and lead[0] == "[" else "N", lead)] if lead else []), ("S", speech), ("N", tag))
        params = _params(mode, model_system=system)
        for edited in (*_flips(rows), *_joins(rows)):
            if not _passes_gate(chunk, edited, params):
                self.assertFalse(_retries([chunk], _checkpoint([edited], [label], counted), params), edited)


class EarlierQuoteSplitResumeTests(unittest.TestCase):
    """#4408: a split that an earlier build got from the quote marks resumes if it keeps every role known today."""

    # The rows are the output of the December 11 build. The last text is from The Pickwick Papers, chapter 1.
    SAVES = (
        ('Tom sang "Autumn 1797", "The Heart" ("Songs 12", she said.',
         _rows(("N", "Tom sang"), ("S", "Autumn 1797"), ("N", ","), ("S", "The Heart"), ("N", "("), ("S", "Songs 12"),
               ("N", ", she said."))),
        ('6, "Autumn" Lena: "Come home"',
         [*_rows(("N", "6,"), ("S", "Autumn")), dict(type="SPOKEN", text="Come home", source_label="Lena")]),
        # The mark in front of `The Heart` closes nowhere, so it can open a speech today.
        ('She read \'The Heart.\n\n6, "Autumn" Lena: "Come home"',
         [*_rows(("N", "She read 'The Heart.\n\n6,"), ("S", "Autumn")), dict(type="SPOKEN", text="Come home", source_label="Lena")]),
        ('6, "Autumn" Lena: "Come home"\nShe read \'The Heart.',
         [*_rows(("N", "6,"), ("S", "Autumn")), dict(type="SPOKEN", text="Come home", source_label="Lena"),
          *_rows(("N", "She read 'The Heart."))]),
        ('"Stop!" she cried.\n6, "Autumn" Lena: "Come home"',
         [*_rows(("S", "Stop!"), ("N", "she cried.\n6,"), ("S", "Autumn")),
          dict(type="SPOKEN", text="Come home", source_label="Lena")]),
        ("(Cries of “Order,” “Chair,” “Yes,” “No,” “Go on,” “Leave off,” etc.)\n\n‘MR. PICKWICK would not put up to be put "
         "down by clamour. He had alluded to the honourable gentleman. (Great excitement.)\n\n‘MR. BLOTTON would only say "
         "then, that he repelled the hon. gent.’s false and scurrilous accusation, with profound contempt. (Great "
         "cheering.) The hon. gent. was a humbug. (Immense confusion, and loud cries of “Chair,” and “Order.”)",
         _rows(("N", "(Cries of"), ("S", "Order,"), ("S", "Chair,"), ("S", "Yes,"), ("S", "No,"), ("S", "Go on,"),
               ("S", "Leave off,"),
               ("N", "etc.)\n\n‘MR. PICKWICK would not put up to be put down by clamour. He had alluded to the honourable "
                     "gentleman. (Great excitement.)\n\n‘MR. BLOTTON would only say then, that he repelled the hon. gent.’s "
                     "false and scurrilous accusation, with profound contempt. (Great cheering.) The hon. gent. was a "
                     "humbug. (Immense confusion, and loud cries of"),
               ("S", "Chair,"), ("N", "and"), ("S", "Order."), ("N", ")"))),
    )

    def test_the_split_of_an_earlier_build_resumes_and_an_edited_one_does_not(self):
        params = _params("auto")
        for (chunk, rows), counted in itertools.product(self.SAVES, (True, False)):
            with self.subTest(chunk=chunk[:40], counted=counted):
                self.assertTrue(_retries([chunk], _checkpoint([rows], [MARKS], counted), params))
                for edited in (*_flips(rows), *_drops(rows), *_joins(rows)):
                    self.assertFalse(_retries([chunk], _checkpoint([edited], [MARKS], counted), params), edited)

    def test_a_split_with_other_words_than_the_chunk_is_refused(self):
        self.assertTrue(cp._speaks_known_narration("It rained.", _rows(("N", "It snowed.")), []))
        self.assertFalse(cp._speaks_known_narration("It rained.", _rows(("N", "It rained.")), []))


class EarlierDashSingleResumeTests(unittest.TestCase):
    """#4562: lexical runs from before #4466 kept the single quotes of a dash line in its narration."""

    DASHES = ("—He left. 'Go!'—said Paul.", "—He left. ‘Go!’—said Paul.")
    BOB = "‘Hello!’ Bob said."
    ANN = "“Stop!” she cried."

    def check(self, chunks, batches, params, labels, older=()):
        """The saved rows resume and an edited copy does not. An earlier build could give the rows in `older` either role."""
        for saved_labels, counted in itertools.product((labels, None), (True, False)):
            with self.subTest(chunks=chunks, labels=saved_labels, counted=counted):
                self.assertTrue(_retries(chunks, _checkpoint(batches, saved_labels, counted), params))
                for i, rows in enumerate(batches):
                    flips = [(row["text"] in older, edited) for row, edited in zip(rows, _flips(rows), strict=True)]
                    for taken, edited in (*flips, *((False, edited) for edited in _drops(rows))):
                        saved = _checkpoint([*batches[:i], edited, *batches[i + 1:]], saved_labels, counted)
                        self.assertEqual(taken, _retries(chunks, saved, params), edited)

    def test_a_reply_that_narrates_the_dash_line_resumes_beside_double_quotes(self):
        for dash, settings in itertools.product(self.DASHES, (dict(model_system=True), dict(unquoted_must_be_narrator=False))):
            params = _params("lexical", **settings)
            for chunk, rows in (
                    (f"{dash}\n{self.BOB}\n{self.ANN}", _rows(
                        ("N", dash), ("S", "Hello!"), ("N", "Bob said."), ("S", "Stop!"), ("N", "she cried."))),
                    (f"{self.ANN}\n{self.BOB}\n{dash}", _rows(
                        ("S", "Stop!"), ("N", "she cried."), ("S", "Hello!"), ("N", "Bob said.\n" + dash)))):
                if "model_system" in settings:
                    self.check([chunk], [rows], params, ["clean"], older=("Hello!",))
                else:
                    self.assertTrue(_retries([chunk], _checkpoint([rows], None), params))

    def test_a_save_without_labels_resumes_after_a_chunk_with_a_dash_line(self):
        dash = self.DASHES[1]
        chunks = [dash, "He asked her “Ready?” She nodded.\n" + self.BOB]
        batches = [_rows(("N", dash)), _rows(("N", "He asked her"), ("S", "Ready?"), ("N", "She nodded."), ("S", "Hello!"),
                                            ("N", "Bob said."))]
        # An earlier build could give the dash line either role.
        self.check(chunks, batches, _params("lexical"), ["clean", MARKS], older=(dash, "Ready?"))

    def test_the_label_of_the_quote_marks_does_not_allow_the_narrated_dash_line(self):
        dash, params = self.DASHES[0], _params("lexical", model_system=True)
        chunk = f"{dash}\n{self.BOB}\n{self.ANN}"
        rows = _rows(("N", dash), ("S", "Hello!"), ("N", "Bob said."), ("S", "Stop!"), ("N", "she cried."))
        for counted in (True, False):
            self.assertFalse(_retries([chunk], _checkpoint([rows], [MARKS], counted), params))

    def test_a_repeated_word_does_not_take_the_role_of_the_title(self):
        nested = "—He left. 'She yelled \"Go!\"'—said Paul."
        turn, title, bob = _rows(("S", "He left. 'She yelled \"Go!\"'"), ("N", "said Paul.")), _title("Go!"), self.BOB
        for lines, rows in (
                (("It was named “Go!”", nested, bob, "“Go!” she said."),
                 [*_rows(("N", "It was named")), title, *turn, *_rows(("N", bob), ("S", "Go!"), ("N", "she said."))]),
                (("It was named “Go!”", "“Go!” she said.", bob, nested),
                 [*_rows(("N", "It was named")), title, *_rows(("S", "Go!"), ("N", "she said.\n" + bob)), *turn]),
                ((bob, "It was named “Go!”", "“Go!” she said.", nested),
                 [*_rows(("N", bob + "\nIt was named")), title, *_rows(("S", "Go!"), ("N", "she said.")), *turn]),
                (("It was named “Go!”", nested, bob, "He asked her “Go!”"),
                 [*_rows(("N", "It was named")), title, *turn, *_rows(("N", bob + "\nHe asked her"), ("S", "Go!"))])):
            self.check(["\n".join(lines)], [rows], _params("lexical"), [MARKS])

    @given(pair=st.sampled_from(("‘’", "''")), speech=st.sampled_from(("Go!", "Wait,", "Is it over?")),
           tag=st.sampled_from(("—said Paul.", "—cried Mrs. Brown.")), first=st.booleans(), counted=st.booleans(),
           labels=st.sampled_from((["clean"], None)))
    @example(pair="''", speech="Go!", tag="—said Paul.", first=True, counted=True, labels=["clean"])
    @example(pair="‘’", speech="Go!", tag="—said Paul.", first=False, counted=False, labels=None)
    def test_the_narrated_dash_line_keeps_its_words_and_its_marks(self, pair, speech, tag, first, counted, labels):
        dash = f"—He left. {pair[0]}{speech}{pair[1]}{tag}"
        if first:
            chunk = f"{dash}\n{self.BOB}\n{self.ANN}"
            rows = _rows(("N", dash), ("S", "Hello!"), ("N", "Bob said."), ("S", "Stop!"), ("N", "she cried."))
        else:
            chunk = f"{self.ANN}\n{self.BOB}\n{dash}"
            rows = _rows(("S", "Stop!"), ("N", "she cried."), ("S", "Hello!"), ("N", "Bob said.\n" + dash))
        params = _params("lexical", model_system=True)
        self.assertTrue(_retries([chunk], _checkpoint([rows], labels, counted), params))
        at = 0 if first else 3
        for changed in (dash.replace(speech, speech[:-1] + " now" + speech[-1]), dash.replace(tag, "—said."),
                        dash.replace(pair[0] + speech + pair[1], "")):
            edited = [*rows[:at], dict(rows[at], text=rows[at]["text"].replace(dash, changed)), *rows[at + 1:]]
            self.assertFalse(_retries([chunk], _checkpoint([edited], labels, counted), params), edited)


class CompactUnitResumeTests(unittest.TestCase):
    """#4424: Retry and an interrupted worker refuse compact rows that no labels could give."""

    DASH = "Il sourit. — Va, dit-il."

    def get_reply_rows(self, chunk, labels, params):
        analysis = tp.get_segment_analysis(chunk, params)
        units, _ = cp1.get_compact_units(chunk, analysis)
        found = cp1.get_compact_entries([dict(n=i + 1, type=label) for i, label in enumerate(labels)], units,
                                        pq.analyze_outer_quote_regions, params=params)
        self.assertEqual([], found["unresolved"])
        return found["entries"]

    def test_a_dash_turn_inside_a_paragraph_keeps_the_roles_of_its_unit(self):
        good = (_rows(("N", "Il sourit."), ("S", "Va,"), ("N", "dit-il.")),
                _rows(("S", "Il sourit."), ("S", "Va,"), ("N", "dit-il.")))
        # A build that knew no dash dialogue kept the line whole.
        older = (_rows(("N", self.DASH)), _rows(("N", "Il sourit."), ("S", "— Va, dit-il.")))
        bad = (_rows(("N", "Il sourit."), ("S", "Va, dit-il.")), _rows(("N", "Il sourit. Va,"), ("S", "dit-il.")),
               _rows(("N", "Il"), ("S", "sourit."), ("S", "Va,"), ("N", "dit-il.")),
               _rows(("N", "Il sourit."), ("N", "Va,"), ("S", "dit-il.")), _rows(("N", "Il sourit."), ("S", "Va,"), ("N", "dit.")))
        for mode in ("llm", "lexical", "auto"):
            params = _params(mode, pass1_format="compact")
            for rows in good + older:
                with self.subTest(mode=mode, rows=rows):
                    self.assertTrue(_restarts([self.DASH], _checkpoint([rows], ["compact"]), params))
            for rows in good:
                for counted in (True, False):
                    self.assertTrue(_retries([self.DASH], _checkpoint([rows], ["compact"], counted), params), (mode, rows))
            for rows in bad:
                with self.subTest(mode=mode, bad=rows):
                    self.assertFalse(_retries([self.DASH], _checkpoint([rows], ["compact"]), params))
                    self.assertFalse(_retries([self.DASH], _checkpoint([rows], ["compact"], False), params))
                    self.assertFalse(_restarts([self.DASH], _checkpoint([rows], ["compact"]), params))

    def test_a_clean_restart_checks_each_compact_chunk_and_no_other(self):
        params = _params("llm", pass1_format="compact")
        plain, bad = "It rained.", _rows(("N", "It"), ("S", "rained."))
        good = _rows(("N", "Il sourit."), ("S", "Va,"), ("N", "dit-il."))
        for chunks, batches in (([self.DASH, plain], [good, bad]), ([plain, self.DASH], [bad, good])):
            labels = ["compact"] * 2
            self.assertFalse(_restarts(chunks, _checkpoint(batches, labels), params))
            self.assertFalse(_retries(chunks, _checkpoint(batches, labels), params))
            # Only the counts tell which rows belong to a chunk, and only this label means compact units.
            self.assertTrue(_restarts(chunks, _checkpoint(batches, labels, False), params))
            labels[batches.index(bad)] = "clean"
            self.assertTrue(_restarts(chunks, _checkpoint(batches, labels), params))
            self.assertTrue(_restarts(chunks, _checkpoint(batches, ["compact"] * 2), _params("llm")))

    def test_a_clean_restart_goes_on_from_older_rows_that_retry_refuses(self):
        # A November build read no dash turn here. It gave the whole chunk one label.
        chunk = "— Va, dit-il.\nTOM: Run!"
        saved, params = _checkpoint([_rows(("N", "— Va, dit-il. TOM: Run!"))], ["compact"]), _params("auto", pass1_format="compact")
        self.assertFalse(_retries([chunk], saved, params))
        self.assertTrue(_restarts([chunk], saved, params))

    def test_a_failed_chunk_leaves_the_saved_prefix_to_the_check(self):
        params = _params("llm", pass1_format="compact")
        records = [dict(text=text, continues_paragraph_to_next=False) for text in (self.DASH, "It rained.", "Snow fell.")]
        for rows, taken in ((_rows(("N", "Il sourit."), ("S", "Va,"), ("N", "dit-il.")), True),
                            (_rows(("N", "Il sourit."), ("S", "Va, dit-il.")), False)):
            later = _rows(("N", "Snow fell."))
            saved = dict(stage="segment_incomplete", chunks_done=3, segmented=rows + later, resolutions=["compact", "failed", "compact"],
                         segment_chunk_counts=[len(rows), 0, 1], diagnostic_failures=[{"pass": "segment", "chunk": 2}],
                         diagnostic_segment_resume=dict(chunks_done=1, segmented_entries=len(rows)))
            if taken:
                self.assertIsNone(tp.get_interrupted_checkpoint_cut(records, saved, vars(params)))
            else:
                with self.assertRaisesRegex(ValueError, "interrupted source prefix"):
                    tp.get_interrupted_checkpoint_cut(records, saved, vars(params))

    def test_rows_of_the_bracket_choice_and_a_printed_label_resume(self):
        system = dict(type="NARRATOR", bracket_role="system")
        for chunk, rows, settings in (
                ("[Level up!]\n\nIt rained.", [dict(system, text="[Level up!]"), *_rows(("N", "It rained."))],
                 dict(bracket_roles={"square": "system"})),
                ("<br/>\nIt rained.", _rows(("N", "<br/>"), ("S", "It rained.")), dict(bracket_roles={"angle": "system"})),
                ("— Va, dit-il. It rained.", [dict(system, text="Va,"), dict(system, text="dit-il."), *_rows(("S", "It rained."))],
                 dict(model_system=True)),
                ("“Stay,” he said.", _rows(("Y", "Stay,"), ("Y", "he said.")), dict(model_system=True)),
                ("TOM: “Go,” he said.", _rows(("N", "TOM:"), ("S", "Go,"), ("N", "he said.")), {})):
            params = _params("llm", pass1_format="compact", **settings)
            with self.subTest(chunk=chunk):
                self.assertTrue(_restarts([chunk], _checkpoint([rows], ["compact"]), params))
                self.assertFalse(_restarts([chunk], _checkpoint([[*rows, *_rows(("N", "Extra words."))]], ["compact"]), params))

    def test_an_unclosed_quote_gives_its_unit_no_fixed_role(self):
        chunk = "“Unclosed speech here\n\"Stay,\" he said. It rained."
        rows = _rows(("S", "Unclosed speech here"), ("N", "Stay,"), ("S", "he said. It rained."))
        for mode in ("auto", "llm"):
            self.assertTrue(_restarts([chunk], _checkpoint([rows], ["compact"]), _params(mode, pass1_format="compact")))

    @given(parts=st.lists(st.sampled_from(("Il sourit.", "— Va, dit-il.", "“Run now!” she shouted.", "It rained.", "She ran.")),
                          min_size=1, max_size=4), gap=st.sampled_from((" ", "\n", "\n\n")),
           mode=st.sampled_from(("llm", "lexical")), data=st.data())
    @example(parts=["Il sourit.", "— Va, dit-il."], gap=" ", mode="llm", data=None)
    def test_every_labelling_resumes_and_no_label_splits_a_plain_unit(self, parts, gap, mode, data):
        chunk, params = gap.join(parts), _params(mode, pass1_format="compact")
        analysis = tp.get_segment_analysis(chunk, params)
        units, _ = cp1.get_compact_units(chunk, analysis)
        labels = [data.draw(st.sampled_from(("SPOKEN", "NARRATOR"))) for _ in units] if data else ["NARRATOR", "SPOKEN"]
        rows = self.get_reply_rows(chunk, labels, params)
        settled = tp.get_step1_quote_resolutions([chunk], vars(params), 1)[0]
        self.assertTrue(_restarts([chunk], _checkpoint([rows], ["compact"]), params))
        if settled is None and _passes_gate(chunk, rows, params):
            self.assertTrue(_retries([chunk], _checkpoint([rows], ["compact"]), params))
        # Give the last word of a unit without quote marks the other role.
        for i, row in enumerate(rows):
            if any(row["text"] == unit and len(unit.split()) == 2 for unit in units):
                head, last = row["text"].split()
                other = "NARRATOR" if row["type"] == "SPOKEN" else "SPOKEN"
                edited = [*rows[:i], dict(row, text=head), dict(type=other, text=last), *rows[i + 1:]]
                saved = _checkpoint([edited], ["compact"])
                self.assertFalse(_retries([chunk], saved, params), edited)
                self.assertFalse(_restarts([chunk], saved, params), edited)


if __name__ == "__main__":
    unittest.main()
