"""The marks of two speeches cannot supply each other's apostrophes. All examples are synthetic."""
import contextlib
import io
import unittest
from unittest.mock import patch

import compact_pass1 as compact
import lara_single_turns as single_turns
import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from lara_auto_quote_rows import _get_auto_quote_reading
from lara_auto_role_readings import _get_grounded_auto_quote_role
from lara_single_quote_scan import _scan_single_quoted_speech_spans
from lara_single_turns import _get_single_turns
from roxy_quote_vocabulary import GROUNDED_AUTO_QUOTE_ROLES, NAME_TITLE_PREFIXES
from tests.test_issue_2928_comma_quotes import get_client


def read_quotes(text, policy=True, **options):
    singles = _scan_single_quoted_speech_spans(text)[0]
    return _get_auto_quote_reading(text, singles, policy, "", "", **options)


class QuoteReadingTests(unittest.TestCase):
    def test_an_elision_and_a_possessive_belong_to_separate_speeches(self):
        for word in ("‘cause", "‘Tis", "‘90s", "‘ouse", "rock ‘n’ roll", "'phone"):
            for marks in ("“”", '""'):
                with self.subTest(word=word, marks=marks):
                    possessive = "boys'" if word.startswith("'") else "boys’"
                    text = f"{marks[0]}I went {word} home,{marks[1]} he said. {marks[0]}The {possessive} boat is gone.{marks[1]}"
                    self.assertFalse(read_quotes(text).get("auto_quote_unverified"))
        for text in (
                "“I went ‘cause home,” he said. “That boat is the boys’.”",
                "“I went ‘cause home,” he said. “That boat is the boys’,” she added.",
                "“I went ‘cause home,” he said. “I was runnin’.”",
                "“I went ‘cause home,” he said. “Faith, an’ I’d go.”",
                "“I went ‘cause home,” he said. “The boys’ Cabin is gone.”",
                '"I \'ave one," she said. "Faith, an\' I\'d go."',
                '"Dat \'uz her idea," she said. "Ask Mis\'\n\'Liza."',
        ):
            with self.subTest(text):
                self.assertFalse(read_quotes(text).get("auto_quote_unverified"))
        text = "At dusk, “I went ‘cause home,” he said. “The boys’ boat is gone.”"
        self.assertFalse(read_quotes(text).get("auto_quote_unverified"))
        self.assertTrue(read_quotes(text, soft_marks=False).get("auto_quote_unverified"))
        self.assertTrue(read_quotes(text, policy=GROUNDED_AUTO_QUOTE_ROLES).get("auto_quote_unverified"))

    def test_an_elision_and_a_possessive_in_one_speech_stay_a_term(self):
        # Only a mark in a later speech makes the pair apostrophes. These two can still be ‘em the boys’.
        self.assertEqual({}, read_quotes('"Give ‘em the boys’ boat," he said. "Go."'))

    def test_a_genuine_crossing_stays_unverified(self):
        for text in ("“I called ‘Mara home,” he said. “The boys’ boat is gone.”",
                     "“I called ‘wait,” he said. “Come back’ before dark.”",
                     "“I called ‘wait,” he said. “Come back’.”",
                     "He called ‘wait. “The boys’ boat is gone.”",
                     "“I called ‘wait,” he said. The boys’ boat is gone.",
                     "“Hi,” she said. “I called ‘wait,” he said. The boys’ boat is gone.",
                     "“I heard ‘wait,” he said. “The boys’ she said.”",
                     "“I heard ‘wait,” he said. “The boys’ Idris said.”",
                     "“I called ‘wait,” he said. “The boys’ are coming.”",
                     "«I went ‘cause home,» he said. «The boys’ boat is gone.»"):
            with self.subTest(text):
                self.assertTrue(read_quotes(text).get("auto_quote_unverified"))

    def test_a_reopened_turn_can_end_after_an_unlisted_elision(self):
        for word in ("‘ouse", "‘im", "‘ere", "‘phone", "‘ave", "‘orse", "‘elp ‘im", "‘im near the girls’ hut"):
            text = f"‘Go,’ he said. ‘The boys’ boat sank.\n\n‘Find {word} now.’"
            for chunk in (text, text.replace("‘", "'").replace("’", "'")):
                with self.subTest(chunk):
                    turns = _get_single_turns([chunk], scanned={})
                    self.assertEqual(len(chunk) - 1, turns[1][2])
                    self.assertEqual(chunk.index(" boat") - 1, _get_single_turns([chunk])[1][2])
        with_earlier = "‘Go,’ he said. ‘The boys’ boat sank.\n\n‘We took the girls’ hut and found ‘im now.’"
        for chunk in (with_earlier, with_earlier.replace("‘", "'").replace("’", "'")):
            with self.subTest(chunk):
                self.assertEqual(len(chunk) - 1, _get_single_turns([chunk], scanned={})[1][2])
                self.assertEqual(chunk.index(" hut") - 1, _get_single_turns([chunk])[1][2])
        for first in ("The boys’ boat sank.", "It was the sailors’, or the boys’ boat."):
            text = f"She cried, ‘{first}\n\n‘Take care.\n\n‘Look over ‘ere.’"
            with self.subTest(first):
                self.assertEqual(len(text) - 1, _get_single_turns([text], scanned={})[0][2])

    def test_repeated_elisions_do_not_rescan_every_possessive(self):
        count = 32
        text = ("‘Go,’ he said. ‘The boys’ boat sank.\n\n‘We passed "
                + "the girls’ hut and " * count + "found " + "‘im and " * count + "Beth.’")
        with patch.object(single_turns, "_is_apostrophe_before_word", wraps=single_turns._is_apostrophe_before_word) as check:
            self.assertEqual(len(text) - 1, _get_single_turns([text], scanned={})[1][2])
        self.assertLessEqual(check.call_count, 2 * count)

    def test_a_real_closer_or_tag_keeps_its_opener(self):
        for term in ("The word ‘boys’ is plural.", "They called the team ‘the boys’ twice."):
            chunk = term + "\n\n‘Find ‘im now.’"
            self.assertEqual(term.index("’"), _get_single_turns([chunk], scanned={})[0][2])
        for text in ("‘Go,’ he said. ‘The boys’ she replied.\n\n‘Find ‘im now.’",
                     "‘Go,’ he said. ‘The boys’ is the title.\n\n‘Find ‘im now.’",
                     "'Go,' he said. 'The boys' boat sank.\n\n'Find 'Mara now.'",
                     "‘Go,’ he said. ‘The boys’ boat sank.\n\n‘Find ‘Mara now.’"):
            with self.subTest(text):
                self.assertEqual(text.index("boys") + 4, _get_single_turns([text], scanned={})[1][2])
        for inner in ("Write ‘yes’ twice.", "Say ‘yes!’ he said."):
            text = f"‘Go,’ he said. ‘The boys’ boat sank.\n\n‘{inner}’"
            self.assertEqual((text.index("boys") + 4, len(text) - 1, False),
                             _get_single_turns([text], scanned={})[1][1:])
        later = "‘Go,’ he said. ‘The boys’ boat sank.\n\n‘Find ‘im now.’ She turned. ‘look!’"
        turns = _get_single_turns([later], scanned={})
        self.assertEqual(later.index(" She") - 1, turns[1][2])
        self.assertEqual(later.index("‘look"), turns[2][0])
        # The mark that starts a chunk opens a speech there. It is no elision of the earlier turn.
        for word in ("‘look!’ he said.", "‘im now.’"):
            chunks = ["‘Go,’ he said. ‘The boys’ boat sank.\n\n‘We found", word]
            with self.subTest(chunks):
                self.assertEqual((15, chunks[0].index("boys") + 4), _get_single_turns(chunks, scanned={})[1][:3:2])
        carried = "The boys’ boat sank.\n\n‘Look over ‘ere.’"
        self.assertEqual(carried.index("‘Look"), _get_single_turns([carried], scanned={}, opener="‘")[1][0])

    def test_an_inverted_tag_can_describe_the_named_speaker(self):
        for tag in ("said poor Mina.", "asked little Nell.", "replied old Ben quietly.",
                    "whispered tired Anne Lee.", "cried young Émile.",
                    "said poor Mr. Tupman.", "said little Mrs. Cluppins.", "said poor Mr. K.",
                    "said poor Mr. Harker quietly.", "said old Dr. J. Smith.", "said little Mrs. Brown.",
                    # These names end like an adverb. The lowercase adverb still stays outside the name.
                    "said little Em’ly.", "said little Em'ly.", "said little\nEm’ly.", "cried poor Emily quietly.", "said poor Emily Kelly.",
                    "said poor Aunt Polly.", "said old Uncle Billy sadly.", "said young Émily.",
                    "said poor Mother.", "said old Captain.", "said little Ed. He left.", "said old Max. He left.",
                    "said poor Al. He left.", "said little Min. He left.",
                    "said old Captain John Smith.", "said poor Mina ’ardly."):
            with self.subTest(tag):
                self.assertEqual("SPOKEN", _get_grounded_auto_quote_role("", "Look here!", " " + tag, False, True))
        for tag in ("said poor Mina with a sigh.", "said little Em’ly with a sigh.", "said poor Mina at last.", "said poor Mr. Harker with a faint smile."):
            text = f"‘Look here!’ {tag}"
            with self.subTest(adjunct=tag):
                analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=False))
                self.assertEqual([(1, 11, "SPOKEN")], analysis.get("single_quote_roles"))

    def test_a_surname_that_is_also_a_title_leaves_the_adverb_to_the_tag(self):
        # "King" is the surname in "Tom King quietly", just as "Brown" is in "Tom Brown quietly".
        for title in sorted(NAME_TITLE_PREFIXES - {"the", "his", "her"}):
            for ending, role in (("quietly.", "SPOKEN"), ("was late.", None)):
                tag = f"said Tom {title.capitalize()} {ending}"
                with self.subTest(tag):
                    self.assertEqual(role, _get_grounded_auto_quote_role("", "Look here!", " " + tag, False, True))

    def test_step_1_refuses_a_narrator_row_that_holds_a_speech_and_its_tag(self):
        for tag in ("said Tom King quietly.", "said Mary Lord quietly.", "said John Major sadly.", "said Tom Prince quietly.",
                    "said Anne Duke softly.", "said Ruth Bishop quietly.", "said Gray Brother anxiously.",
                    "said poor Father quietly.", "said Dr. King quietly.", "said Aunt Polly quietly."):
            for marks in ("‘’", "''"):
                quote = f"{marks[0]}Look here!{marks[1]}"
                text, narration = f"{quote} {tag}", dict(type="NARRATOR", text=tag)
                split = [dict(type="SPOKEN", text="Look here!"), narration]
                with self.subTest(text):
                    self.assertEqual([[]] * 5, self.get_step1_rows(text, [dict(type="NARRATOR", text=text)], "NARRATOR"))
                    self.assertEqual([split] * 3 + [[dict(type="SPOKEN", text=quote), narration]] * 2,
                                     self.get_step1_rows(text, split, "SPOKEN"))

    def get_step1_rows(self, text, rows, first):
        """-> what Step 1 keeps of `rows`: Auto, two LLM modes, then two compact modes whose first unit is `first`"""
        analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=True))
        labels = [dict(n=i + 1, type="NARRATOR" if i else first) for i in range(len(compact.split_units(text)))]
        modes = [LLMGenParams(segmentation="llm", pass1_format="compact", model_system=system) for system in (True, False)]
        with contextlib.redirect_stdout(io.StringIO()):
            return [worker.segment_chunk(get_client(rows), "m", text, LLMGenParams(segmentation="auto"), max_retries=0,
                                         quote_analysis=analysis),
                    *(worker.segment_chunk(get_client(rows), "m", text, params, max_retries=0) for params in modes),
                    *(compact.segment_chunk_compact(get_client(labels), "m", text, params) for params in modes)]

    def test_the_modified_name_does_not_turn_a_term_or_clause_into_a_speech(self):
        for prefix, tail in (("", " said poor Mina was late."), ("", " said poor Mr. Harker was late."),
                             ("", " said poor Dr. J. Smith was late."), ("", " said old Mrs. K. Harker was late."),
                             ("", " said old St. Louis was flooded."), ("", " said old U.S. ships sank."),
                             ("", " said poor J. Smith was late."), ("", " said old Co. bonds fell."),
                             ("", " said poor Mina's note."), ("", " said poor weather."), ("", " said old Sign."),
                             ("", " said poor Times."), ("", " said that Mina."), ("", " said to Mina."),
                             ("", " said that Mr. Harker."), ("", " said to Mrs. Brown."), ("", " said poor Mr!"),
                             ("", " said old Plan B."), ("", " said old Model T."), ("", " said old Grade A."),
                             ("", " said old K."), ("", " said poor I."), ("", " said poor Mr."),
                             ("", " said poor Emily was late."), ("", " said poor Aunt Polly was late."),
                             ("", " said poor Emily's note."), ("", " said little."), ("", " said poor quietly Emily."), ("", " the sign said."),
                             ("", " said that Emily."), ("", " said major Delays."),
                             ("", " said old Jan. Brown was late."), ("", " said poor Emily Surely."),
                             ("", " said poor Father was late."), ("", " said poor Mr quietly."),
                             ("The sign said ", " in red.")):
            with self.subTest(prefix=prefix, tail=tail):
                self.assertNotEqual("SPOKEN", _get_grounded_auto_quote_role(prefix, "Stop!", tail, False, True))
        for text in ("The report 'Floods' said poor Mr. Harker was safe.",
                     "The report 'Floods' said old Dr. Seward was safe.",
                     "The report 'Floods' said poor Dr. J. Smith was late.",
                     "The report 'Floods' said old St. Louis was flooded.",
                     "The report 'Floods' said old U.S. ships sank.",
                     "The report 'Floods' said poor J. Smith was late.",
                     "The article 'Debt' said old Co. bonds fell.",
                     "The article 'Debt' said old Co. Bonds fell.",
                     "The article 'Debt' said old Inc. Shares fell.",
                     "The report 'Floods' said old Mt. Hood was covered.",
                     "The report 'Floods' said poor Jr. Harker was late.",
                     "The report 'Floods' said poor Emily was safe.",
                     "The report 'Floods' said poor Aunt Polly was safe."):
            with self.subTest(report=text):
                spans = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=True)).get("auto_quote_spans")
                self.assertEqual("NARRATOR", spans[0][2])
        for options in ({"earlier_reading": True}, {"before_asked_her": True}):
            self.assertIsNone(_get_grounded_auto_quote_role("", "Look here!", " said poor Mina.", False, True, **options))
