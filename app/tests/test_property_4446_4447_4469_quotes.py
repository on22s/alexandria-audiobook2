"""Step 1 keeps the words of a speech together and its tag separate. All examples are synthetic."""
import unittest

from hypothesis import example, given, strategies as st

import compact_pass1 as compact
import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests import hypothesis_profile  # noqa: F401 - register the shared profile
from tests.test_issue_2928_comma_quotes import get_client
from tests.test_property_british_replies import SWALLOW, TOLD, get_continued, get_rows, run_step1, straighten


class EnglishQuoteTests(unittest.TestCase):
    @example(word="‘cause", owner="boys", marks="“”", term=False)
    @example(word="'phone", owner="girls", marks='""', term=True)
    @given(word=st.sampled_from(("‘cause", "‘em", "‘tis", "‘90s", "‘round", "‘ouse", "'ere", "rock ‘n’ roll")),
           owner=st.sampled_from(("boys", "girls", "sailors")), marks=st.sampled_from(("“”", '""')), term=st.booleans())
    def test_an_american_speech_keeps_its_elision(self, word, owner, marks, term):
        possessive = owner + ("'" if word.startswith("'") else "’")
        first, last = f"I went {word} home,", f"The {possessive} boat is gone."
        text = f"{marks[0]}{first}{marks[1]} he said. {marks[0]}{last}{marks[1]}"
        cases = [(text, [("SPOKEN", first), ("NARRATOR", "he said."), ("SPOKEN", last)])]
        if term:
            title = "The “Swallow” was an old boat."
            cases.append((title, [("NARRATOR", title)]))
            text += "\n\n" + title
        analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=True))
        self.assertFalse(analysis.get("auto_quote_unverified"))
        self.assertEqual(get_rows(cases), run_step1(cases, get_rows(cases)))

    @example(word="ouse", typed=False, neighbors=0, ending="again")
    @example(word="phone", typed=True, neighbors=2, ending="near the girls’ hut")
    @given(word=st.sampled_from(("ouse", "im", "ere", "phone", "ave", "orse", "elp", "appen")),
           typed=st.booleans(), neighbors=st.integers(0, 2), ending=st.sampled_from(("again", "near the girls’ hut")))
    def test_a_british_speech_reopens_after_a_possessive(self, word, typed, neighbors, ending):
        speech = get_continued("We need a boat", "Now go", "I saw the boys’ boat", f"Find the ‘{word} {ending}")
        cases = ([TOLD] if neighbors else []) + [speech] + ([SWALLOW] if neighbors == 2 else [])
        spell = straighten if typed else str
        rows = get_rows(cases)
        right = [(role, spell(text)) for role, text in rows]
        self.assertEqual(right, run_step1(cases, rows, spell))
        tag = rows.index(("NARRATOR", "he went on."))
        wrong = [*rows[:tag], ("SPOKEN", rows[tag][1]), *rows[tag + 1:]]
        self.assertIn(run_step1(cases, wrong, spell), (None, right))

    @example(marks="''", tag="said poor Mina.", system=True)
    @example(marks="‘’", tag="asked young Tom.", system=False)
    @given(marks=st.sampled_from(("‘’", "''")), system=st.booleans(),
           tag=st.sampled_from(("said poor Mina.", "cried little Nell.", "replied old Ben.", "asked pale Anne Lee.")))
    def test_a_tag_keeps_the_speech_out_of_narration_in_both_formats(self, marks, tag, system):
        quote = f"{marks[0]}Look here!{marks[1]}"
        text = f"{quote} {tag}"
        params = LLMGenParams(segmentation="llm", pass1_format="compact", model_system=system)
        merged = [dict(type="NARRATOR", text=text)]
        split = [dict(type="SPOKEN", text="Look here!"), dict(type="NARRATOR", text=tag)]
        labels = [dict(n=i + 1, type="NARRATOR") for i in range(len(compact.split_units(text)))]
        self.assertEqual([], worker.segment_chunk(get_client(merged), "m", text, params, max_retries=0))
        self.assertEqual([], compact.segment_chunk_compact(get_client(labels), "m", text, params))
        self.assertEqual(split, worker.segment_chunk(get_client(split), "m", text, params, max_retries=0))
        spoken = [dict(n=1, type="SPOKEN"), dict(n=2, type="NARRATOR")]
        self.assertEqual([dict(type="SPOKEN", text=quote), split[1]],
                         compact.segment_chunk_compact(get_client(spoken), "m", text, params))
        self.assertEqual([(0, len(quote) - 1, "SPOKEN")], next(pq.iter_chunk_quote_analyses(
            [text], auto_quote_roles=True))["auto_quote_spans"])

    def test_ordinary_narration_still_passes_in_both_formats(self):
        params = LLMGenParams(segmentation="llm", pass1_format="compact", model_system=True)
        for text in ("The word ‘poor’ puzzled Mina.", "The sign ‘Go!’ startled young Tom.",
                     "The report 'Floods' said poor Mina was safe.", "'News' said old maps were wrong."):
            with self.subTest(text):
                rows = [dict(type="NARRATOR", text=text)]
                self.assertEqual(rows, worker.segment_chunk(get_client(rows), "m", text, params, max_retries=0))
                labels = [dict(n=i + 1, type="NARRATOR") for i in range(len(compact.split_units(text)))]
                self.assertEqual(rows, compact.segment_chunk_compact(get_client(labels), "m", text, params))
